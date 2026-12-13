"""Feature-selection building blocks for the 90-day repeat-purchase project.

`FeatureSelectionStrategy` is a *step*, not a list of columns. It is fitted 
on whatever training rows it is given (one outer training fold, or all labelled 
rows at deployment) and then only masks columns.

The strategy is:

  filters
    constant - no spread in the training rows -> drop
    redundant - a near-duplicate of a more relevant column -> drop the weaker copy
    relevant - association with the target -> one vote (not a gate)
  model     
    wrappers (RFECV, forward SFS) and embedded methods (L1, elastic net),
    run on the columns that survive the first two checks, each one vote
  vote      
    a column is kept when it has more votes in favour than against
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, spearmanr
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import RFE, RFECV, SequentialFeatureSelector
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler

import project_setup as pp

N_JOBS = -1 # wrappers and grid searches use every core
INNER_SPLITS = 4 # inner time-ordered folds used to choose widths and penalties
MIN_INNER_TRAIN = 100 # an inner fold needs at least this many training rows (after its purge)
NEAR_CONSTANT = 0.005 # homework threshold on the min-max scaled variance (information only)
VOTERS = ("relevance", "rfecv", "sfs", "l1", "enet")

# --------------------------------------------------------------------------
# Matrices that carry their dates, and the inner time-ordered folds
# --------------------------------------------------------------------------

def matrix_with_dates(df):
    """`project_setup.to_matrix` with the purchase dates as the index.

    The selector needs the dates to build its inner purged folds; a model that
    does not care about the index is not affected by it.
    """
    X = pp.to_matrix(df)
    X.index = pd.DatetimeIndex(df[pp.DATE])
    return X


def inner_splits(X, y, n_splits=INNER_SPLITS, purge_days=pp.PURGE_DAYS, min_train=MIN_INNER_TRAIN):
    """Purged, expanding-window folds inside the rows the selector was given.

    Folds whose training part is too small after the purge, or that miss one of
    the two classes, are left out. The first fold of a small training set is
    usually one of them.
    """
    if not isinstance(X.index, pd.DatetimeIndex):
        raise TypeError("the predictor matrix must carry purchase dates as its index: use matrix_with_dates()")
    y = np.asarray(y)
    splits = [(tr, va) for tr, va in pp.PurgedTimeSeriesSplit(X.index, n_splits, purge_days).split(X)
              if len(tr) >= min_train and len(np.unique(y[tr])) == 2 and len(np.unique(y[va])) == 2]
    if len(splits) < 2:
        raise ValueError("not enough rows for an inner time-ordered validation")
    return splits

def _minmax(X):
    """Median-imputed, min-max scaled copy: the common scale every model-based check reads."""
    pipe = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", MinMaxScaler())]).set_output(transform="pandas")
    return pipe.fit_transform(X)

min_max_scaled = _minmax # public name: the scale every model-based check reads

def _is_binary(s):
    return set(pd.unique(s.dropna())) <= {0, 1, 0.0, 1.0}

# --------------------------------------------------------------------------
# Filters: three separate checks
# --------------------------------------------------------------------------

def check_constant(X, near=NEAR_CONSTANT):
    """Check 1. Is the column constant in the training rows?

    `constant` (one distinct value) is a hard drop. `near_constant` (min-max scaled
    variance below `near`) is shown for information only: little spread is not
    the same as no information, and the later stages can still judge those columns.
    """
    # ddof=0 (population variance): this describes the spread of the training rows
    # themselves against a fixed threshold; we are not estimating a wider population
    # (unlike pp.sem, which uses ddof=1 on a handful of fold scores). With this many
    # rows the two differ by a factor of (n-1)/n, which is negligible anyway.
    scaled = _minmax(X)
    return pd.DataFrame({"n_unique": X.nunique(), "scaled_variance": scaled.var(ddof=0),
                         "constant": X.nunique() <= 1,
                         "near_constant": scaled.var(ddof=0) < near})


def check_relevant(X, y, min_strength=0.10, alpha=0.05):
    """Check 3. Does the column carry an association with the target?

    A measurement is judged by |Spearman rho| >= `min_strength`; a 0/1 column by
    a chi-square test (p < `alpha`) and Cramer's V. `strength` is |rho| or V, so
    the two kinds can be ranked together; it is also what decides which copy of
    a redundant pair survives.
    """
    y = np.asarray(y)
    rows = {}
    for col in X.columns:
        x = X[col].to_numpy()
        if X[col].nunique() <= 1:
            rows[col] = {"kind": "constant", "strength": 0.0, "p_value": 1.0, "relevant": False}
        elif _is_binary(X[col]):
            table = pd.crosstab(x, y)
            chi2, p, _, _ = chi2_contingency(table, correction=False)
            v = float(np.sqrt(chi2 / table.to_numpy().sum()))
            rows[col] = {"kind": "0/1", "strength": v, "p_value": p, "relevant": bool(p < alpha)}
        else:
            rho, p = spearmanr(x, y)
            rows[col] = {"kind": "measurement", "strength": abs(rho), "p_value": p,
                         "relevant": bool(abs(rho) >= min_strength)}
    return pd.DataFrame.from_dict(rows, orient="index")


def check_redundant(X, strength, threshold=0.90, candidates=None):
    """Check 2. Is the column a near-duplicate of a more relevant one?

    Pairs are taken from the most to the least correlated (|Spearman| >= `threshold`);
    in each pair the column with the lower `strength` is the redundant one. A column
    that has already been dropped no longer takes part in later pairs. `copy_of` is the
    partner of the pair in which the column lost; `represented_by` is the column that
    finally stands for it once chains of pairs are followed.
    """
    cols = list(X.columns if candidates is None else candidates)
    corr = X[cols].corr(method="spearman").abs()
    pairs = [(corr.loc[a, b], a, b) for i, a in enumerate(cols) for b in cols[i + 1:]
             if pd.notna(corr.loc[a, b]) and corr.loc[a, b] >= threshold]
    out = pd.DataFrame({"redundant": False, "copy_of": "", "rho_with_copy": np.nan}, index=X.columns)
    for rho, a, b in sorted(pairs, reverse=True):
        if out.loc[a, "redundant"] or out.loc[b, "redundant"]:
            continue
        weaker, stronger = (a, b) if strength[a] < strength[b] else (b, a)
        out.loc[weaker, ["redundant", "copy_of", "rho_with_copy"]] = [True, stronger, rho]
    # a column's partner can itself be dropped later (a chain): name the column that finally represents it
    out["represented_by"] = ""
    for col in out.index[out["redundant"]]:
        rep = out.loc[col, "copy_of"]
        while out.loc[rep, "redundant"]:
            rep = out.loc[rep, "copy_of"]
        out.loc[col, "represented_by"] = rep
    return out


# --------------------------------------------------------------------------
# Model-based stages (all read the min-max scaled matrix and the inner folds)
# --------------------------------------------------------------------------

def _logreg():
    return LogisticRegression(max_iter=pp.LOGREG_MAX_ITER, random_state=pp.RANDOM_STATE)


def one_se_pick(scores, order=None):
    """Position of the simplest candidate within one paired SE of the best.

    `scores` is (candidates x inner folds). `order` ranks candidates from the
    simplest to the most complex (default: row order). The standard error is that
    of the fold-by-fold difference to the best candidate, so the folds that are
    hard for everybody cancel.
    """
    scores = np.asarray(scores, dtype=float)
    order = np.arange(len(scores)) if order is None else np.asarray(order)
    best = int(np.argmax(scores.mean(axis=1)))
    for pos in order:
        diff = scores[best] - scores[pos]
        se = diff.std(ddof=1) / np.sqrt(len(diff)) if pos != best else 0.0
        if scores[best].mean() - scores[pos].mean() <= se:
            return int(pos)
    return best


def stage_rfecv(Xs, y, cv, width_rule="one-se"):
    """Wrapper 1: recursive feature elimination, width chosen by RFECV.

    `width_rule`: "one-se" takes the narrowest width within one paired SE of the best;
    "best" takes the width with the best mean inner score. The standard error of the
    one-SE rule is computed from the inner folds, so with only two to four of them it
    is itself unreliable.
    """
    rfecv = RFECV(_logreg(), step=1, cv=cv, scoring="roc_auc", min_features_to_select=1, n_jobs=N_JOBS).fit(Xs, y)
    widths = np.asarray(rfecv.cv_results_["n_features"])
    folds = np.column_stack([rfecv.cv_results_[f"split{i}_test_score"] for i in range(len(cv))])
    if width_rule == "one-se":
        width = int(widths[one_se_pick(folds, order=np.argsort(widths))])
    elif width_rule == "best":
        width = int(rfecv.n_features_)
    else:
        raise ValueError(f"unknown width_rule: {width_rule!r}")
    support = RFE(_logreg(), n_features_to_select=width, step=1).fit(Xs, y).support_
    return {"support": support, "width": width, "best_width": int(rfecv.n_features_), "widths": widths, "fold_scores": folds}


def stage_sfs(Xs, y, cv, width):
    """Wrapper 2: forward sequential selection to the width RFECV chose (same budget, other path)."""
    sfs = SequentialFeatureSelector(_logreg(), n_features_to_select=width, direction="forward",
                                    scoring="roc_auc", cv=cv, n_jobs=N_JOBS).fit(Xs, y)
    return {"support": sfs.get_support()}


def stage_l1(Xs, y, cv, grid=tuple(np.logspace(-2, 1, 7))):
    """Embedded 1: L1-penalised logistic regression; the strongest penalty within one SE of the best."""
    search = GridSearchCV(LogisticRegression(l1_ratio=1, solver="liblinear", max_iter=pp.LOGREG_MAX_ITER,
                                             random_state=pp.RANDOM_STATE),
                          {"C": list(grid)}, scoring="roc_auc", cv=cv, n_jobs=N_JOBS).fit(Xs, y)
    folds = np.column_stack([search.cv_results_[f"split{i}_test_score"] for i in range(len(cv))])
    pos = one_se_pick(folds, order=np.argsort(search.cv_results_["param_C"].astype(float)))
    C = float(search.cv_results_["param_C"][pos])
    model = LogisticRegression(l1_ratio=1, solver="liblinear", C=C, max_iter=pp.LOGREG_MAX_ITER,
                               random_state=pp.RANDOM_STATE).fit(Xs, y)
    return {"support": np.abs(model.coef_[0]) > 1e-8, "C": C, "grid": list(grid), "fold_scores": folds}


def stage_enet(Xs, y, cv, Cs=(0.01, 0.03, 0.1, 0.3, 1.0), l1_ratios=(0.3, 0.7)):
    """Embedded 2: elastic-net logistic regression; the strongest penalty within one SE of the best."""
    search = GridSearchCV(LogisticRegression(solver="saga", max_iter=pp.LOGREG_MAX_ITER, tol=1e-4,
                                             random_state=pp.RANDOM_STATE),
                          {"C": list(Cs), "l1_ratio": list(l1_ratios)}, scoring="roc_auc", cv=cv, n_jobs=N_JOBS).fit(Xs, y)
    folds = np.column_stack([search.cv_results_[f"split{i}_test_score"] for i in range(len(cv))])
    C_all = search.cv_results_["param_C"].astype(float)
    r_all = search.cv_results_["param_l1_ratio"].astype(float)
    pos = one_se_pick(folds, order=np.lexsort((-r_all, C_all)))
    model = LogisticRegression(solver="saga", C=C_all[pos], l1_ratio=r_all[pos], max_iter=pp.LOGREG_MAX_ITER,
                               tol=1e-4, random_state=pp.RANDOM_STATE).fit(Xs, y)
    return {"support": np.abs(model.coef_[0]) > 1e-8, "C": float(C_all[pos]), "l1_ratio": float(r_all[pos])}


# --------------------------------------------------------------------------
# The strategy: one step that is fitted on whatever rows it is given
# --------------------------------------------------------------------------

class FeatureSelectionStrategy(BaseEstimator, TransformerMixin):
    """Constant -> redundant -> (relevance, wrappers, embedded) vote, as a scikit-learn step.

    Parameters are the rule (thresholds, voters, how many votes a column needs),
    never columns. After `fit`:
      `checks_` one row per column with the three filter checks side by side
      `votes_` +1 / -1 per voter for the columns that reached the vote (NaN: dropped before)
      `support_` boolean mask of the kept columns (what `transform` applies)
      `details_` widths, penalties and curves of the model-based stages
    """

    def __init__(self, redundancy=0.90, min_relevance=0.10, alpha=0.05, near_constant=NEAR_CONSTANT,
                 voters=VOTERS, min_net_vote=1, inner_splits=INNER_SPLITS, width_rule="one-se"):
        self.redundancy = redundancy
        self.min_relevance = min_relevance
        self.alpha = alpha
        self.near_constant = near_constant
        self.voters = voters
        self.min_net_vote = min_net_vote
        self.inner_splits = inner_splits
        self.width_rule = width_rule

    def fit(self, X, y):
        X = pd.DataFrame(X)
        y = np.asarray(y)
        original = list(X.columns)
        self.feature_names_in_ = np.asarray(original)
        X = X[sorted(original)]       # canonical order: ties in RFE, SFS and the redundancy walk must not depend on how the columns arrive
        cv = inner_splits(X, y, self.inner_splits)
        Xs = _minmax(X)

        # the three filter checks, side by side, each on the whole training matrix
        constant = check_constant(X, self.near_constant)
        relevant = check_relevant(X, y, self.min_relevance, self.alpha)
        redundant = check_redundant(X, relevant["strength"], self.redundancy,
                                    candidates=constant.index[~constant["constant"]])
        self.checks_ = constant.join(redundant).join(relevant[["kind", "strength", "p_value", "relevant"]])
        survivors = (~self.checks_["constant"]) & (~self.checks_["redundant"])

        # model-based stages see only the survivors
        cols = list(X.columns[survivors.to_numpy()])
        details, votes = {}, pd.DataFrame(np.nan, index=X.columns, columns=list(self.voters))
        if "relevance" in self.voters:
            votes.loc[cols, "relevance"] = np.where(self.checks_.loc[cols, "relevant"], 1.0, -1.0)
        model_voters = [v for v in self.voters if v != "relevance"]
        if model_voters:
            Xm = Xs[cols]
            if "rfecv" in model_voters or "sfs" in model_voters:
                details["rfecv"] = stage_rfecv(Xm, y, cv, self.width_rule)
            for name in model_voters:
                if name == "rfecv":
                    out = details["rfecv"]
                elif name == "sfs":
                    out = stage_sfs(Xm, y, cv, details["rfecv"]["width"])
                elif name == "l1":
                    out = stage_l1(Xm, y, cv)
                elif name == "enet":
                    out = stage_enet(Xm, y, cv)
                else:
                    raise ValueError(f"unknown voter: {name!r}")
                details[name] = out
                votes.loc[cols, name] = np.where(out["support"], 1.0, -1.0)
        net_vote = votes.sum(axis=1)
        support = survivors & (net_vote >= self.min_net_vote)
        if not support.any():
            raise ValueError("no column reached the required net vote")
        # everything is reported in the order the columns were given
        self.checks_ = self.checks_.reindex(original)
        self.votes_ = votes.reindex(original)
        self.net_vote_ = net_vote.reindex(original)
        self.support_ = support.reindex(original).to_numpy()
        self.details_ = details
        self.n_inner_splits_ = len(cv)
        return self

    def get_support(self):
        return self.support_.copy()

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_[self.support_]

    def transform(self, X):
        X = pd.DataFrame(X)
        return X.loc[:, self.support_]

    def decisions(self):
        """Every column with its checks, its votes and whether it was kept."""
        return self.checks_.join(self.votes_).assign(net_vote=self.net_vote_, kept=self.support_)

    def arm_support(self, arm):
        """Mask of a SUB-strategy, read from the same fit (nothing is refitted).

        Used to measure what each stage contributes: "all", "not constant",
        "not constant, not redundant", "relevance gate" (a hard filter), one voter alone,
        or the vote with another threshold ("net>=3").
        """
        c = self.checks_
        survivors = (~c["constant"]) & (~c["redundant"])
        if arm == "all":
            return np.ones(len(c), dtype=bool)
        if arm == "not constant":
            return (~c["constant"]).to_numpy()
        if arm == "not constant, not redundant":
            return survivors.to_numpy()
        if arm == "relevance gate":
            return (survivors & c["relevant"]).to_numpy()
        if arm == "vote":
            return self.support_.copy()
        if arm.startswith("net>="):          # the same votes with another threshold, e.g. "net>=3"
            return (survivors & (self.net_vote_ >= int(arm[5:]))).to_numpy()
        if arm in self.votes_.columns:
            return (self.votes_[arm] == 1).to_numpy()
        raise KeyError(arm)

    def spec(self):
        """The rule, as plain JSON-able values: what notebooks 04 to 06 load."""
        p = self.get_params()
        p["voters"] = list(p["voters"])
        return p


def build_strategy(spec):
    """Rebuild the strategy from `spec()` (the columns are never stored)."""
    spec = dict(spec)
    spec["voters"] = tuple(spec.get("voters", VOTERS))
    return FeatureSelectionStrategy(**spec)


# --------------------------------------------------------------------------
# Models with the selector inside, and the evaluation of sub-strategies
# --------------------------------------------------------------------------

def logreg_with_selection(strategy, scaler="minmax"):
    """The notebook-02 logistic regression with the selector between the scaler and the model."""
    steps = list(pp.make_logreg(scaler).steps)
    steps.insert(len(steps) - 1, ("select", strategy))
    return Pipeline(steps)


def hgb_with_selection(strategy):
    return Pipeline([("select", strategy), ("hgb", pp.make_hgb())])


def score_arms(fitted, arms, X_tr, y_tr, X_va, y_va, scaler="minmax"):
    """Score every arm of one fold with both instruments from one fitted strategy.

    Returns {arm: {"LogReg": (F1, AUC), "HistGB": (F1, AUC), "n_features": k}}.
    """
    from sklearn.metrics import f1_score, roc_auc_score
    out = {}
    for arm in arms:
        mask = fitted.arm_support(arm)
        cols = list(X_tr.columns[mask])
        row = {"n_features": len(cols)}
        for name, model in (("LogReg", pp.make_logreg(scaler)), ("HistGB", pp.make_hgb())):
            model.fit(X_tr[cols], y_tr)
            p = model.predict_proba(X_va[cols])[:, 1]
            row[name] = (f1_score(y_va, p >= 0.5), roc_auc_score(y_va, p))
        out[arm] = row
    return out


def prepare_fold_data(folds, clients_df, config):
    """Preprocess every time-ordered fold once (fitted on its training rows only) and keep the matrices.

    Every section of the notebook reuses these, so all of them are scored on the same rows.
    """
    data = []
    for fold in folds:
        tr, ap = pp.preprocess(fold["train"], fold["val"], fold["history"], clients_df, config)
        data.append({"id": fold["id"], "X_tr": matrix_with_dates(tr), "y_tr": tr[pp.TARGET],
                     "X_va": matrix_with_dates(ap), "y_va": ap[pp.TARGET]})
    return data


def select_fold_data(fold_data, strategy):
    """`fold_data` with only the columns `strategy` keeps, the strategy fitted once on each outer training fold.

    This is the selection step of the shared pipeline (selection -> scaler -> model,
    `tuning_setup.make_pipeline`), done once per outer fold instead of inside every fit. The strategy is
    fitted on the same training rows as it would be inside the pipeline, so a model fitted on these columns
    gives the same outer-fold scores as the whole pipeline (the scaler works column by column, so choosing
    the columns first changes none of its values). Inner folds (grid searches, thresholds, calibration)
    reuse the columns chosen on the whole outer training fold.
    Each fold also keeps its fitted strategy (`strategy`) and the kept columns (`columns`).
    """
    from sklearn.base import clone
    out = []
    for d in fold_data:
        fitted = clone(strategy).fit(d["X_tr"], d["y_tr"])
        cols = list(fitted.get_feature_names_out())
        out.append({**d, "X_tr": d["X_tr"][cols], "X_va": d["X_va"][cols], "columns": cols, "strategy": fitted})
    return out


def _new_results(arms):
    return {a: {"F1": {"LogReg": [], "HistGB": []}, "AUC": {"LogReg": [], "HistGB": []}, "widths": []} for a in arms}


def _finish(results):
    for res in results.values():
        for m in ("F1", "AUC"):
            res[m] = {inst: np.array(v) for inst, v in res[m].items()}
        res["widths"] = np.array(res["widths"])
        res["n_features"] = int(round(res["widths"].mean()))
    return results


def run_selection(fold_data, arms, make_strategy=FeatureSelectionStrategy, scaler="minmax"):
    """Fit the strategy on the training rows of every fold and score every arm on the validation block.

    One strategy fit per fold: the arms are read from it (`arm_support`), so what each
    stage contributes is measured on the very same fit. Returns `results` in the layout
    of `project_setup.paired_board` / `plot_paired` and the list of fitted strategies.
    """
    results, fitted = _new_results(arms), []
    for d in fold_data:
        strategy = make_strategy().fit(d["X_tr"], d["y_tr"])
        fitted.append(strategy)
        for arm, row in score_arms(strategy, arms, d["X_tr"], d["y_tr"], d["X_va"], d["y_va"], scaler).items():
            for inst in ("LogReg", "HistGB"):
                results[arm]["F1"][inst].append(row[inst][0])
                results[arm]["AUC"][inst].append(row[inst][1])
            results[arm]["widths"].append(row["n_features"])
    return _finish(results), fitted


def run_column_arms(fold_data, arms, scaler="minmax"):
    """Score arms that are plain rules `(X_train, y_train) -> list of columns` (no strategy fit needed)."""
    from sklearn.metrics import f1_score, roc_auc_score
    results = _new_results(arms)
    for d in fold_data:
        for arm, rule in arms.items():
            cols = list(rule(d["X_tr"], d["y_tr"]))
            for name, model in (("LogReg", pp.make_logreg(scaler)), ("HistGB", pp.make_hgb())):
                model.fit(d["X_tr"][cols], d["y_tr"])
                p = model.predict_proba(d["X_va"][cols])[:, 1]
                results[arm]["F1"][name].append(f1_score(d["y_va"], p >= 0.5))
                results[arm]["AUC"][name].append(roc_auc_score(d["y_va"], p))
            results[arm]["widths"].append(len(cols))
    return _finish(results)


def selection_verdict(results, reference="all", z=2.0):
    """What each arm does to the score, against the reference, in paired SEM.

    A selection step is acceptable when it loses no more than `z` paired SEM on any
    metric for either instrument; a gain of `z` SEM is reported but not required,
    because the purpose of selection is a narrower model, not a better one.
    """
    rows = {}
    for arm, res in results.items():
        if arm == reference:
            continue
        gains, losses = [], []
        for inst in res["F1"]:
            for m in ("F1", "AUC"):
                d = res[m][inst] - results[reference][m][inst]
                s = pp.sem(d)
                zz = d.mean() / s if s > 0 else 0.0
                if zz >= z:
                    gains.append(f"{inst} {m} {zz:+.1f}")
                if zz <= -z:
                    losses.append(f"{inst} {m} {zz:+.1f}")
        rows[arm] = {"columns (mean)": res["widths"].mean(), "gains >= 2 SEM": "; ".join(gains) or "-",
                     "losses >= 2 SEM": "; ".join(losses) or "-", "acceptable": not losses}
    return pd.DataFrame.from_dict(rows, orient="index")


def write_selection_log(path, strategy, decisions):
    """Save the strategy (its rule, never its columns) and the decisions behind it as JSON."""
    for d in decisions:
        if not str(d.get("reason", "")).strip():
            raise ValueError(f"decision {d.get('decision')!r} has no stated reason")
    payload = {"strategy": strategy.spec(),
               "decisions": [{**d, "columns_left": round(float(d["columns_left"]), 1)} for d in decisions]}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_strategy(path):
    """The unfitted `FeatureSelectionStrategy` saved by `write_selection_log`."""
    return build_strategy(json.loads(Path(path).read_text(encoding="utf-8"))["strategy"])