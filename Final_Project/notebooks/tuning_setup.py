"""Tuning building blocks for notebook 04."""
import hashlib
import inspect
import json
import pickle
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import sklearn
from scipy.stats import loguniform, uniform
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier, GradientBoostingClassifier,
                              HistGradientBoostingClassifier)
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, brier_score_loss, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, ParameterSampler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

import project_setup as pp
import selection_setup as ss


def score_fold(model, d, threshold=0.5):
    """`project_setup.score_fit` plus training F1 and balanced accuracy, for one outer fold."""
    model.fit(d["X_tr"], d["y_tr"])
    p_tr = model.predict_proba(d["X_tr"])[:, 1]
    p_va = model.predict_proba(d["X_va"])[:, 1]
    return {"fold": d["id"] + 1,
            "train F1": f1_score(d["y_tr"], p_tr >= threshold),
            "F1": f1_score(d["y_va"], p_va >= threshold),
            "AUC": roc_auc_score(d["y_va"], p_va),
            "balanced accuracy": balanced_accuracy_score(d["y_va"], p_va >= threshold)}


def score_folds(make_model, fold_data, threshold=0.5):
    """One row per outer fold; `make_model` returns a fresh, unfitted model."""
    return pd.DataFrame([score_fold(make_model(), d, threshold) for d in fold_data]).set_index("fold")


def as_results(table, instrument="LogReg"):
    """Per-fold scores in the layout of `project_setup.paired_board` and `decide`."""
    return {"F1": {instrument: table["F1"].to_numpy()}, "AUC": {instrument: table["AUC"].to_numpy()}}


# --------------------------------------------------------------------------
# 2.1.2: one hyperparameter at a time
# --------------------------------------------------------------------------
C_VALUES = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
PENALTIES = {  # l1_ratio: 0 = L2, 1 = L1, in between = elastic net; saga is the solver that handles L1
    "L2": {"l1_ratio": 0.0},
    "L1": {"solver": "saga", "l1_ratio": 1.0},
    "elastic net": {"solver": "saga", "l1_ratio": 0.5},
}


def logreg(scaler="minmax", **params):
    """`project_setup.make_logreg` with some settings of the LogisticRegression changed."""
    return pp.make_logreg(scaler).set_params(**{f"lr__{k}": v for k, v in params.items()})


def sweep(fold_data, settings, scaler="minmax", threshold=0.5):
    """Score every setting on every outer fold. `settings` maps a label to LogisticRegression parameters.

    Returns the mean per setting (with recall and precision) and the per-fold tables.
    """
    return sweep_model(fold_data, lambda **params: logreg(scaler, **params), settings, threshold)


def _sweep_row(model, d, threshold):
    row = score_fold(model, d, threshold)
    p_va = model.predict_proba(d["X_va"])[:, 1]
    row["recall"] = recall_score(d["y_va"], p_va >= threshold)
    row["precision"] = precision_score(d["y_va"], p_va >= threshold, zero_division=0)  # 0 when nobody is predicted 1
    return row


def sweep_model(fold_data, make_model, settings, threshold=0.5, n_jobs=None):
    """`sweep` for any model: `make_model(**params)` returns a fresh, unfitted model for one setting.

    `n_jobs` fits the (setting, fold) pairs in parallel (None: one after another, as for the bagging,
    whose trees already use every core)."""
    from sklearn.utils.parallel import Parallel, delayed  # carries the warning filters into the workers
    pairs = [(label, d) for label in settings for d in fold_data]
    rows = Parallel(n_jobs=n_jobs)(delayed(_sweep_row)(make_model(**settings[label]), d, threshold)
                                   for label, d in pairs)
    tables = {label: pd.DataFrame([r for (l, _), r in zip(pairs, rows) if l == label]).set_index("fold")
              for label in settings}
    summary = pd.DataFrame({label: t.mean() for label, t in tables.items()}).T
    return summary, tables
# --------------------------------------------------------------------------
# 2.1.3: the grid of the nested search (`logreg_search`, the choice rule of every model)
# --------------------------------------------------------------------------
GRID_C = [0.1, 0.3, 1.0, 3.0, 10.0]
LOGREG_GRID = [  # the values kept after 2.1.2; class_weight=None and fit_intercept=True stay at their defaults
    {"lr__l1_ratio": [0.0], "lr__C": GRID_C},                               # L2 (default solver)
    {"lr__solver": ["saga"], "lr__l1_ratio": [1.0, 0.5], "lr__C": GRID_C},  # L1 and elastic net
]
# the cut-offs of every search: used to rank the combinations (`best_f1`) AND to choose the threshold of the winner
THRESHOLD_GRID = np.round(np.arange(0.20, 0.81, 0.01), 2)  # one step moves about 1.5% of the customers


def _fit_predict(model, X, y, tr, va):
    return model.fit(X.iloc[tr], y.iloc[tr]).predict_proba(X.iloc[va])[:, 1]


def inner_probabilities(model, X, y, cv, n_jobs=None):
    """Validation probabilities of every inner fold (each inner validation row appears once).

    `n_jobs` fits the inner folds in parallel (None: one after another)."""
    from sklearn.utils.parallel import Parallel, delayed  # carries the warning filters into the workers
    probs = Parallel(n_jobs=n_jobs)(delayed(_fit_predict)(clone(model), X, y, tr, va) for tr, va in cv)
    return np.concatenate([va for _, va in cv]), np.concatenate(probs)


def best_threshold(y_true, proba, thresholds=THRESHOLD_GRID):
    """The cut-off with the highest F1 on the given probabilities (ties: the lowest cut-off)."""
    scores = [f1_score(y_true, proba >= t) for t in thresholds]
    return float(thresholds[int(np.argmax(scores))])


# --------------------------------------------------------------------------
# 2.1.4: probability calibration (calibrator fitted on the inner folds only)
# --------------------------------------------------------------------------
CALIBRATIONS = ["none", "sigmoid", "isotonic"]


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def fit_calibrator(method, proba, y):
    """Map raw probabilities to calibrated ones: 'sigmoid' (Platt scaling) or 'isotonic'."""
    if method == "none":
        return lambda p: p
    if method == "sigmoid":
        platt = LogisticRegression(C=np.inf).fit(_logit(proba), y)
        if platt.coef_[0, 0] <= 0:  # a decreasing fit would reverse the ranking (the rows it learned from were
            return lambda p: p      # ranked no better than chance): keep the probabilities as they are
        return lambda p: platt.predict_proba(_logit(p))[:, 1]
    if method == "isotonic":
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(proba, y)
        return iso.predict
    raise ValueError(f"unknown calibration: {method!r}")


def calibration_folds(fold_data, make_model, methods=CALIBRATIONS):
    """For each outer fold: fit the calibrator on the inner validation probabilities, refit the
    model on all outer training rows, and score the calibrated probabilities on the validation block.

    Returns one row per (fold, method) and the validation labels and probabilities of every method
    (all folds together), for the reliability curve."""
    rows, pooled = [], {m: ([], []) for m in methods}
    for d in fold_data:
        X_tr, y_tr, X_va, y_va = d["X_tr"], d["y_tr"], d["X_va"], d["y_va"]
        cv = ss.inner_splits(X_tr, y_tr)
        rows_in, p_in = inner_probabilities(make_model(), X_tr, y_tr, cv)
        p_raw = make_model().fit(X_tr, y_tr).predict_proba(X_va)[:, 1]
        for m in methods:
            p = fit_calibrator(m, p_in, y_tr.iloc[rows_in].to_numpy())(p_raw)
            rows.append({"fold": d["id"] + 1, "calibration": m,
                         "F1": f1_score(y_va, p >= 0.5),
                         "accuracy": accuracy_score(y_va, p >= 0.5),
                         "confidence": np.maximum(p, 1 - p).mean(),  # probability given to the predicted label
                         "Brier": brier_score_loss(y_va, p),
                         "AUC": roc_auc_score(y_va, p),
                         "mean predicted": p.mean(), "observed rate": y_va.mean()})
            pooled[m][0].append(y_va.to_numpy())
            pooled[m][1].append(p)
    pooled = {m: (np.concatenate(y), np.concatenate(p)) for m, (y, p) in pooled.items()}
    return pd.DataFrame(rows), pooled


def calibration_compare(table, reference="none"):
    """Each calibration of `calibration_folds` against `reference`, paired by outer fold (a diagnostic): the mean
    change of F1 at 0.5 and of the Brier score (lower is better), their SEM, and the folds where the Brier score
    is lower."""
    by_fold = {column: table.pivot(index="fold", columns="calibration", values=column) for column in ("F1", "Brier")}
    rows = {}
    for method in table["calibration"].unique():
        if method == reference:
            continue
        d_f1, d_brier = (by_fold[c][method] - by_fold[c][reference] for c in ("F1", "Brier"))
        rows[method] = {"dF1": d_f1.mean(), "SEM F1": pp.sem(d_f1.to_numpy()), "dBrier": d_brier.mean(),
                        "SEM Brier": pp.sem(d_brier.to_numpy()),
                        "folds with lower Brier": f"{int((d_brier < 0).sum())}/{len(d_brier)}"}
    return pd.DataFrame(rows).T.infer_objects()

# --------------------------------------------------------------------------
# 2.1.6: the decision log read by notebooks 05 and 06
# --------------------------------------------------------------------------
def write_tuning_log(path, model, decisions, scores):
    """Save the final model settings, the decisions (each with a stated reason) and its scores as JSON.

    `model` is the pipeline description made by `model_spec` (the same keys for every algorithm),
    which notebook 06 turns back into the pipeline with `pipeline_from_spec`.
    """
    missing = [k for k in SPEC_KEYS if k not in model]
    if missing:
        raise ValueError(f"the model description lacks {missing}: build it with model_spec()")
    for d in decisions:
        if not str(d.get("reason", "")).strip():
            raise ValueError(f"decision {d.get('decision')!r} has no stated reason")
    payload = {"model": model, "decisions": decisions,
               "scores": {k: round(float(v), 4) for k, v in scores.items()}}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_tuning_log(path):
    """The dictionary saved by `write_tuning_log`."""
    return json.loads(Path(path).read_text(encoding="utf-8"))

#-------------------------------
# 2.2: KNN
# --------------------------------
KNN_GRID = {
    # up to 151: the search chose 61 when it was the largest value; the smallest inner training set has 198 rows
    "n_neighbors": [1, 3, 5, 9, 15, 21, 31, 41, 61, 81, 101, 151],
    "weights": ["uniform", "distance"],
    "p": [1, 2, 3]
}
KNN_SPACE = {f"model__{name}": values for name, values in KNN_GRID.items()}  # the same grid, for the pipeline


def make_knn(scaler="minmax", **params):
    """The shared pipeline for KNN: scaler on the non-binary columns -> KNeighborsClassifier.

    The scaler is fitted inside every fit, so in a search it is fitted on the inner training rows only.
    In a search the settings take the `model__` prefix of the pipeline step (e.g. `model__n_neighbors`)."""
    return make_pipeline(KNeighborsClassifier(**params), scaler)



# --------------------------------------------------------------------------
# 2.3: bagging (nested_search and search_table work for any model with predict_proba)
# --------------------------------------------------------------------------
BAG_N_ESTIMATORS = 100  # fixed after the n_estimators sweep of 2.3.2 (the curve is flat from here on)
BAG_SWEEPS = {  # one hyperparameter at a time (2.3.2); `estimator__` = a setting of each tree
    "n_estimators": [10, 25, 50, 100, 200, 400],
    "max_samples": [0.1, 0.25, 0.5, 0.75, 1.0],
    "max_features": [0.25, 0.5, 0.75, 1.0],
    "estimator__max_depth": [3, 5, 8, 12, None],
    "estimator__min_samples_leaf": [1, 5, 10, 25, 50, 100],
}
BAG_CANDIDATE = {"n_estimators": BAG_N_ESTIMATORS, "estimator__min_samples_leaf": 25}  # best single change of 2.3.2

# 2.3.2: settings of the tree itself, one at a time on top of BAG_CANDIDATE.
# `estimator__max_features` is left out on purpose: drawing the columns again at every split is what
# turns bagged trees into a random forest. Bagging's own `max_features` draws them once per tree.
BAG_TREE_SWEEPS = {  # the defaults (gini, no class weights, no other limit) are BAG_CANDIDATE itself
    "estimator__criterion": ["entropy"],
    "estimator__class_weight": ["balanced"],
    "estimator__max_leaf_nodes": [16, 32, 64],
    "estimator__min_samples_split": [100, 200],  # below 2 x 25 it changes nothing: each side of a split needs 25 rows
    "estimator__min_impurity_decrease": [0.0005, 0.001],
    "estimator__ccp_alpha": [0.001, 0.002],
}

# 2.3.3: the space of the wide randomized search (lists are sampled uniformly; a value listed
# several times is drawn more often). Again no `estimator__max_features`, so it stays bagging.
BAG_SPACE = {
    "n_estimators": [100, 200, 300],
    "max_samples": uniform(0.05, 0.95),           # 5% to 100% of the rows for each tree
    "max_features": uniform(0.2, 0.8),            # 20% to 100% of the columns for each tree
    "bootstrap": [True, False],                   # False with max_samples < 1 is "pasting"
    "bootstrap_features": [False, True],
    "estimator__criterion": ["gini", "entropy"],
    "estimator__min_samples_leaf": [1, 3, 5, 10, 15, 20, 25, 35, 50, 75, 100],
    "estimator__max_depth": [None, 3, 4, 6, 8, 12],
    "estimator__max_leaf_nodes": [None, 16, 32, 64, 128],
    "estimator__min_impurity_decrease": [0.0, 0.0, 0.0, 1e-4, 5e-4],
    "estimator__ccp_alpha": [0.0, 0.0, 0.0, 1e-4, 5e-4, 1e-3],
    "estimator__class_weight": [None, None, "balanced"],
}
BAG_N_ITER = 250  # combinations tried in each outer fold (x 2 to 4 inner folds x 8 outer folds)


def make_bagging(n_jobs=-1, **params):
    """Bagged decision trees, with no preprocessing step of their own.

    It is the model step of the shared pipeline (`make_pipeline`, scaler="none"): fitted on the columns
    of `selection_setup.select_fold_data`, the feature selection has already been applied.
    No scaler: a tree only compares values inside one column, so scaling changes nothing.
    `params` use the BaggingClassifier names; a setting of the trees starts with `estimator__`
    (e.g. `estimator__min_samples_leaf=10`). With no params it is scikit-learn's default bagging.
    `n_jobs` spreads the trees of ONE fit over the cores: -1 when fits run one after another,
    1 inside a grid search that already runs one fit per core.
    """
    bag = BaggingClassifier(DecisionTreeClassifier(), random_state=pp.RANDOM_STATE, n_jobs=n_jobs)
    return bag.set_params(**params)


def short_name(param):
    """'estimator__min_samples_leaf' (or 'lr__C') -> 'min_samples_leaf' (or 'C')."""
    return param.split("__")[-1]


def setting_label(name, value):
    return f"{short_name(name)}={value}"


def one_at_a_time(sweeps, base=None):
    """{label: params} for every value of every hyperparameter, the others at `base` (or the defaults)."""
    base = base or {}
    return {setting_label(name, v): {**base, name: v} for name, values in sweeps.items() for v in values}


# --------------------------------------------------------------------------
# ONE choice rule, `inner_choice`, is used twice:
#   - in every outer fold of the nested cross-validation (`nested_search`): the estimate;
#   - once on all the training rows (`final_search`): the logged model.
# It sees only the rows it is given, through their inner time-ordered folds (`selection_setup.inner_splits`).
# --------------------------------------------------------------------------
CALIBRATION_CHOICES = ("none", "sigmoid", "isotonic")  # chosen on the inner folds, like the settings and the threshold


def _f1_over_thresholds(y, proba, thresholds=THRESHOLD_GRID):
    """F1 of `proba >= t` for every t, in one pass (0 when nobody is predicted 1 and nobody is 1)."""
    y = np.asarray(y).astype(bool)
    pred = np.asarray(proba)[None, :] >= np.asarray(thresholds)[:, None]   # one row per threshold
    tp = (pred & y).sum(axis=1)
    fp = (pred & ~y).sum(axis=1)
    fn = y.sum() - tp
    return 2 * tp / np.maximum(2 * tp + fp + fn, 1)


def best_f1(estimator, X, y, thresholds=THRESHOLD_GRID):
    """The scorer of every search of 2.2 to 2.5: the highest F1 of the model over the thresholds, on one inner fold.

    scoring="f1" scores every model at 0.5, where a model that says "yes" to almost everyone already gets
    the F1 of the always-positive baseline. Here every combination is scored at its own best threshold, as the
    chosen model will be (its threshold is tuned too), so it is judged by the top of its precision-recall curve."""
    return float(_f1_over_thresholds(y, estimator.predict_proba(X)[:, 1], thresholds).max())


def sampled_candidates(space, n_iter, random_state=pp.RANDOM_STATE):
    """The combinations `RandomizedSearchCV(space, n_iter=n_iter, random_state=random_state)` tries, in its order."""
    return list(ParameterSampler(space, n_iter, random_state=random_state))


def as_grid(candidates):
    """A list of combinations as a `param_grid` with which GridSearchCV tries exactly those, in that order."""
    return [{k: [v] for k, v in c.items()} for c in candidates]


def search_space(param_grid, n_iter=None, random_state=pp.RANDOM_STATE):
    """The combinations a search tries: the whole grid (`n_iter=None`) or the `n_iter` combinations a randomized
    search would sample from the space. Returned as a GridSearchCV `param_grid`."""
    if n_iter is None:
        return list(param_grid) if isinstance(param_grid, (list, tuple)) else [param_grid]
    return as_grid(sampled_candidates(param_grid, n_iter, random_state))


def make_search(model, param_grid, cv, n_iter=None, scoring=best_f1, n_jobs=-1, random_state=pp.RANDOM_STATE):
    """The search of the protocol. With `n_iter` it tries the same combinations as a RandomizedSearchCV with the
    same space and seed, so the sampled candidates are identical in every call."""
    return GridSearchCV(model, search_space(param_grid, n_iter, random_state),
                        scoring=scoring, cv=cv, n_jobs=n_jobs)


def forward_calibrated(method, y_in, p_in, blocks):
    """The inner out-of-fold probabilities calibrated forward in time. `blocks` numbers the inner validation blocks
    in time order; the calibrator of each block is fitted on the earlier blocks only, as the logged calibrator
    (fitted on all of them) is applied to later rows. No row is scored by a calibrator fitted on it or on later
    rows. The first block has no earlier one and keeps its raw probabilities."""
    p = p_in.copy()
    if method != "none":
        for b in np.unique(blocks)[1:]:
            earlier, held = blocks < b, blocks == b
            p[held] = fit_calibrator(method, p_in[earlier], y_in[earlier])(p_in[held])
    return p


def choose_calibration(y_in, p_in, blocks, methods=CALIBRATION_CHOICES, thresholds=THRESHOLD_GRID):
    """The calibration whose probabilities reach the highest F1 over the thresholds on the inner validation rows,
    each block calibrated on the earlier ones (`forward_calibrated`). A calibration only moves probabilities
    monotonically, so it changes F1 through the threshold; it wins only if it beats every method listed before it,
    and a tie goes to the first one listed ("none", the simplest). Returns the method and the inner F1 of every method."""
    scores = {m: float(_f1_over_thresholds(y_in, forward_calibrated(m, y_in, p_in, blocks), thresholds).max())
              for m in methods}
    return max(methods, key=lambda m: scores[m]), scores   # max keeps the first of equal scores


def inner_choice(X, y, model, param_grid, n_iter=None, scoring=best_f1,
                 calibration=CALIBRATION_CHOICES, n_jobs=-1, random_state=pp.RANDOM_STATE):
    """Everything the procedure chooses, on the inner time-ordered folds of (X, y) only:

    1. the settings: the search ranks every combination by `scoring` (`best_f1`: its best F1 over THRESHOLD_GRID,
       averaged over the inner folds) and keeps the best one;
    2. the calibration (one of `calibration`, or the one given): `choose_calibration` on the inner out-of-fold
       probabilities of the winner, each block calibrated on the earlier ones; the calibrator applied to later
       rows is then fitted on all of them;
    3. the threshold: the one of THRESHOLD_GRID with the best F1 on the same forward-calibrated inner
       probabilities, so it is never chosen on rows its calibrator was fitted on.

    The three steps read the same THRESHOLD_GRID (it is not an argument), so the search cannot rank the combinations
    over one set of cut-offs and then choose the threshold from another.

    The winner is refitted on all of (X, y) (`refit=True`). Returns a dict with the search, the fitted model, its
    settings, the calibration (name and fitted function), the threshold and the inner scores.
    `n_jobs` runs the search one fit per core; the model itself should then use one core
    (e.g. `make_bagging(n_jobs=1)`), otherwise the two levels compete for the same cores.
    """
    cv = ss.inner_splits(X, y)
    search = make_search(model, param_grid, cv, n_iter, scoring, n_jobs, random_state).fit(X, y)
    rows_in, p_in = inner_probabilities(search.best_estimator_, X, y, cv, n_jobs=n_jobs)
    y_in = np.asarray(y)[rows_in]
    blocks = np.repeat(np.arange(len(cv)), [len(va) for _, va in cv])
    methods = (calibration,) if isinstance(calibration, str) else tuple(calibration)
    method, calibration_f1 = choose_calibration(y_in, p_in, blocks, methods)
    calibrate = fit_calibrator(method, p_in, y_in)  # for the rows after the inner folds
    p_forward = forward_calibrated(method, y_in, p_in, blocks)
    threshold = best_threshold(y_in, p_forward)
    return {"search": search, "model": search.best_estimator_, "params": search.best_params_,
            "calibration": method, "calibrate": calibrate, "threshold": threshold,
            "inner score": search.best_score_, "inner F1": f1_score(y_in, p_forward >= threshold),
            "inner F1 by calibration": calibration_f1, "inner folds": len(cv),
            "candidates": len(search.cv_results_["params"])}


def _shown(value):
    """A setting as a table shows it: an estimator by its class name, a float rounded."""
    value = _plain(value)
    if hasattr(value, "get_params"):
        return type(value).__name__
    return round(value, 4) if isinstance(value, float) else value


def settings_of(params):
    """{short name: value} of the chosen settings, for a table."""
    return {short_name(k): _shown(v) for k, v in params.items()}


def nested_search(fold_data, model, param_grid, calibration=CALIBRATION_CHOICES, n_jobs=-1,
                  n_iter=None, scoring=best_f1, random_state=pp.RANDOM_STATE):
    """Step 2 of the protocol, the estimate: `inner_choice` in each outer fold, scored once on its validation block.

    In each outer fold, using the inner folds of its training rows only, `inner_choice` chooses the settings,
    the calibration and the threshold; the chosen model, refitted on all the outer training rows, is scored once
    on the outer validation block, which took no part in any choice. The mean over the outer folds estimates the
    whole procedure, selection included. `final_search` with the same arguments makes the same choice once on all
    the training rows; that is the logged model.

    With `n_iter`, `param_grid` is a space to sample from (lists and scipy distributions) and the search tries the
    `n_iter` combinations a randomized search with `random_state` draws, in every outer fold the same ones.
    `scoring` ranks the combinations (default `best_f1`).
    Returns one row per outer fold and the fitted searches (one per outer fold).
    """
    rows, searches = [], []
    label = "inner F1" if scoring == "f1" else f"inner {getattr(scoring, '__name__', scoring)}"
    for d in fold_data:
        X_tr, y_tr, X_va, y_va = d["X_tr"], d["y_tr"], d["X_va"], d["y_va"]
        choice = inner_choice(X_tr, y_tr, model, param_grid, n_iter, scoring, calibration, n_jobs, random_state)
        searches.append(choice["search"])
        best, calibrate, t = choice["model"], choice["calibrate"], choice["threshold"]  # best: refitted on X_tr
        p_tr = calibrate(best.predict_proba(X_tr)[:, 1])
        p_va = calibrate(best.predict_proba(X_va)[:, 1])
        rows.append({
            "fold": d["id"] + 1,
            "inner folds": choice["inner folds"],
            **settings_of(choice["params"]),
            "calibration": choice["calibration"],
            "threshold": t,
            label: choice["inner score"],
            "train F1": f1_score(y_tr, p_tr >= t),
            "F1 (0.5)": f1_score(y_va, p_va >= 0.5),
            "F1": f1_score(y_va, p_va >= t),
            "AUC": roc_auc_score(y_va, p_va),
            "balanced accuracy (0.5)": balanced_accuracy_score(y_va, p_va >= 0.5),
            "balanced accuracy": balanced_accuracy_score(y_va, p_va >= t),
            "Brier": brier_score_loss(y_va, p_va),
        })
    return pd.DataFrame(rows).set_index("fold"), searches


def final_search(X, y, model, param_grid, calibration=CALIBRATION_CHOICES, n_jobs=-1,
                 n_iter=None, scoring=best_f1, random_state=pp.RANDOM_STATE):
    """Step 1 of the protocol, the final choice: `inner_choice` once, on all the training rows (X, y).

    The same rule, space, scorer, `n_iter` and seed as `nested_search`, so the nested estimate is the estimate of
    this very choice. Its fitted model, settings, calibration and threshold are what the tuning log stores; no
    outer validation block takes part (they are inside X). Returns the dict of `inner_choice`."""
    return inner_choice(X, y, model, param_grid, n_iter, scoring, calibration, n_jobs, random_state)


def choice_table(choice):
    """One-row summary of a `final_search`: the chosen settings, calibration and threshold, and the inner scores."""
    row = {**settings_of(choice["params"]), "calibration": choice["calibration"], "threshold": choice["threshold"],
           "inner score (ranking)": choice["inner score"], "inner F1 at the threshold": choice["inner F1"],
           "inner folds": choice["inner folds"], "candidates": choice["candidates"]}
    return pd.DataFrame([row], index=["final search (all training rows)"])


def threshold_check(fold_data, make_model, thresholds=THRESHOLD_GRID):
    """The threshold of ONE fixed model, chosen as in `nested_search` but without the search (no calibration).

    In each outer fold the threshold with the best F1 is chosen on the inner validation probabilities;
    the model is refitted on all outer training rows and scored once at 0.5 and once at that threshold.
    Returns one row per outer fold and the F1 at every threshold (folds x thresholds), "inner" (where
    the threshold is chosen) and "outer" (only to see the shape of the curve: nothing is chosen on it).
    The settings are fixed, so for settings that were picked by looking at the outer blocks, this is not the
    estimate of a selection procedure: it leaves out the step that picked them.
    """
    rows, inner, outer = [], {}, {}
    for d in fold_data:
        X_tr, y_tr, X_va, y_va = d["X_tr"], d["y_tr"], d["X_va"], d["y_va"]
        fold = d["id"] + 1
        rows_in, p_in = inner_probabilities(make_model(), X_tr, y_tr, ss.inner_splits(X_tr, y_tr))
        y_in = y_tr.iloc[rows_in]
        t = best_threshold(y_in, p_in, thresholds)
        p_va = make_model().fit(X_tr, y_tr).predict_proba(X_va)[:, 1]
        inner[fold] = [f1_score(y_in, p_in >= s) for s in thresholds]
        outer[fold] = [f1_score(y_va, p_va >= s) for s in thresholds]
        rows.append({"fold": fold, "threshold": t,
                     "inner F1 (0.5)": f1_score(y_in, p_in >= 0.5), "inner F1": max(inner[fold]),
                     "F1 (0.5)": f1_score(y_va, p_va >= 0.5), "F1": f1_score(y_va, p_va >= t),
                     "balanced accuracy (0.5)": balanced_accuracy_score(y_va, p_va >= 0.5),
                     "balanced accuracy": balanced_accuracy_score(y_va, p_va >= t),
                     "AUC": roc_auc_score(y_va, p_va)})
    curves = {name: pd.DataFrame(c, index=thresholds).T.rename_axis("fold")
              for name, c in (("inner", inner), ("outer", outer))}
    return pd.DataFrame(rows).set_index("fold"), curves


def inner_threshold(X, y, model, thresholds=THRESHOLD_GRID, n_jobs=None):
    """The threshold of ONE fixed model on the rows (X, y), chosen as `inner_choice` chooses it (no search, no
    calibration): the cut-off with the best F1 on the inner out-of-fold probabilities. No outer block is read."""
    rows_in, p_in = inner_probabilities(model, X, y, ss.inner_splits(X, y), n_jobs=n_jobs)
    return best_threshold(np.asarray(y)[rows_in], p_in, thresholds)


def inner_calibration(X, y, model, methods=CALIBRATION_CHOICES, thresholds=THRESHOLD_GRID, n_jobs=None):
    """The calibration of ONE fixed model on the rows (X, y), chosen as `inner_choice` chooses it: `choose_calibration`
    on the inner out-of-fold probabilities (each block calibrated on the earlier ones). No outer block is read.
    Returns the method and the inner F1 of every method."""
    cv = ss.inner_splits(X, y)
    rows_in, p_in = inner_probabilities(model, X, y, cv, n_jobs=n_jobs)
    blocks = np.repeat(np.arange(len(cv)), [len(va) for _, va in cv])
    return choose_calibration(np.asarray(y)[rows_in], p_in, blocks, methods, thresholds)


def fixed_choice(X, y, model, methods=CALIBRATION_CHOICES, thresholds=THRESHOLD_GRID, n_jobs=None):
    """Steps 2 and 3 of `inner_choice` for ONE fixed model (no search): the calibration, then the threshold on the
    forward-calibrated inner probabilities. No outer block is read. Returns the calibration, the threshold, the inner
    F1 at that threshold and the inner F1 of every calibration."""
    cv = ss.inner_splits(X, y)
    rows_in, p_in = inner_probabilities(model, X, y, cv, n_jobs=n_jobs)
    y_in = np.asarray(y)[rows_in]
    blocks = np.repeat(np.arange(len(cv)), [len(va) for _, va in cv])
    method, by_method = choose_calibration(y_in, p_in, blocks, methods, thresholds)
    p_forward = forward_calibrated(method, y_in, p_in, blocks)
    threshold = best_threshold(y_in, p_forward, thresholds)
    return {"calibration": method, "threshold": threshold, "inner F1": f1_score(y_in, p_forward >= threshold),
            "inner F1 by calibration": by_method}

def paired_gap(table, reference, column="F1"):
    """Mean paired difference (table - reference) of one score over the outer folds, its SEM and the folds won."""
    d = (table[column] - reference[column]).to_numpy()
    return {f"d{column}": d.mean(), f"SEM d{column}": pp.sem(d), f"d{column} / SEM": d.mean() / pp.sem(d) if pp.sem(d) > 0 else 0.0,
            "folds better": f"{int((d > 0).sum())}/{len(d)}"}


# --------------------------------------------------------------------------
# 2.3.4: the threshold swept on the out-of-time predictions (ROC rule: Youden's J; precision-recall rule: F1)
# --------------------------------------------------------------------------
def threshold_scores(y_true, proba, t):
    """F1, precision, recall, specificity, Youden's J and balanced accuracy of the predictions proba >= t."""
    y_true = np.asarray(y_true).astype(int)
    pred = (np.asarray(proba) >= t).astype(int)
    tp, fp = int(((pred == 1) & (y_true == 1)).sum()), int(((pred == 1) & (y_true == 0)).sum())
    fn, tn = int(((pred == 0) & (y_true == 1)).sum()), int(((pred == 0) & (y_true == 0)).sum())
    recall, specificity = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    precision = tp / max(tp + fp, 1)
    return {"F1": f1_score(y_true, pred), "precision": precision, "recall": recall, "specificity": specificity,
            "Youden's J": recall + specificity - 1, "balanced accuracy": (recall + specificity) / 2,
            "share predicted 1": pred.mean()}


def out_of_time_probabilities(fold_data, make_model):
    """Fit on the training rows of each outer fold and predict its validation block (the next period).

    Returns one (labels, probabilities) pair per outer fold: every validation row is predicted once,
    by a model that has seen only earlier periods, as the final model will predict the test period."""
    return [(d["y_va"].to_numpy(), make_model().fit(d["X_tr"], d["y_tr"]).predict_proba(d["X_va"])[:, 1])
            for d in fold_data]


def threshold_sweep(fold_probs, thresholds=THRESHOLD_GRID):
    """`threshold_scores` of every threshold on every validation block: one row per (fold, threshold)."""
    return pd.DataFrame([{"fold": k + 1, "threshold": t, **threshold_scores(y, p, t)}
                         for k, (y, p) in enumerate(fold_probs) for t in thresholds])


def best_cut(sweep, metric):
    """The threshold of `threshold_sweep` with the highest mean of `metric` over the folds.

    The sweep is read on the outer validation blocks, so this is a diagnostic only: never use it to choose the
    threshold of a model that is scored or logged (`inner_choice`, `threshold_check`, `inner_threshold` do that)."""
    return float(sweep.groupby("threshold")[metric].mean().idxmax())


def threshold_diagnostics(fold_probs, logged=None, window=0.05):
    """The threshold diagnostic of every model (2.1.4, 2.2.4, 2.3.4, 2.4.4, 2.5.4), on its out-of-time predictions.

    Returns the sweep of every threshold on every block (`threshold_sweep`), the best threshold of each rule (ROC:
    Youden's J; precision-recall: F1, `best_cut`) and a table of the mean scores at the thresholds within `window`
    of the best F1, at 0.5, at the best Youden's J and at the `logged` one, each paired by fold against the best
    F1 (mean and SEM) and against 0.5 (mean, and the folds where it is better). Read on the outer blocks, so it
    chooses nothing."""
    sweep = threshold_sweep(fold_probs)
    best = {"ROC (Youden's J)": best_cut(sweep, "Youden's J"), "PR (best F1)": best_cut(sweep, "F1")}
    f1 = sweep.pivot(index="fold", columns="threshold", values="F1")
    centre = best["PR (best F1)"]
    near = {t for t in np.round(np.arange(centre - window, centre + window + 0.001, 0.01), 2) if t in f1.columns}
    shown = sorted(near | {0.5, *best.values()} | ({logged} if logged is not None else set()))
    vs_best, vs_05 = f1.sub(f1[centre], axis=0), f1.sub(f1[0.5], axis=0)
    table = sweep.drop(columns=["fold", "specificity"]).groupby("threshold").mean().loc[shown]
    table.insert(1, "F1 vs best", vs_best.mean())
    table.insert(2, "SEM", vs_best.apply(pp.sem))
    table.insert(3, "F1 vs 0.5", vs_05.mean())
    table.insert(4, "folds better than 0.5", (vs_05 > 0).sum())
    return sweep, best, table


def search_table(search, top=5, label="inner F1"):
    """The best combinations of one search, by its mean inner score
    (`label` names that score: F1 unless the search was ranked by another one)."""
    res = search.cv_results_
    table = pd.DataFrame([settings_of(p) for p in res["params"]])
    table["inner F1"], table["inner F1 sd"] = res["mean_test_score"], res["std_test_score"]
    return table.nlargest(top, "inner F1").reset_index(drop=True)


# 2.3.6: bagging the final logistic regression of 2.1.6 (L2, C = 1); each setting changes how the rows
# or columns of each model are drawn, the number of models stays at BAG_N_ESTIMATORS
BAGLR_SETTINGS = {
    "bootstrap of all rows": {},
    "max_samples=0.5": {"max_samples": 0.5},
    "max_samples=0.2": {"max_samples": 0.2},
    "max_features=0.75": {"max_features": 0.75},
    "max_features=0.5": {"max_features": 0.5},
    "max_features=0.35": {"max_features": 0.35},
    "max_samples=0.5, max_features=0.5": {"max_samples": 0.5, "max_features": 0.5},
}


def make_bagged_logreg(scaler="minmax", n_jobs=-1, **params):
    """Scaler on the non-binary columns -> BaggingClassifier of default logistic regressions.

    The scaler is fitted once on the training rows, outside the bagging, as in `project_setup.make_logreg`.
    `params` use the BaggingClassifier names (e.g. `max_features=0.5`)."""
    lr = LogisticRegression(max_iter=pp.LOGREG_MAX_ITER, random_state=pp.RANDOM_STATE)
    bag = BaggingClassifier(lr, n_estimators=BAG_N_ESTIMATORS, random_state=pp.RANDOM_STATE, n_jobs=n_jobs)
    return make_pipeline(bag.set_params(**params), scaler)


# --------------------------------------------------------------------------
# 2.3.6: feature selection for the bagging
# --------------------------------------------------------------------------
BAG_SELECTION_K = [5, 10, 15, 20, 25, 30]  # columns kept by the tree-importance selector (38 = all columns)


def bagging_importances(bag, columns):
    """Mean impurity importance of a fitted BaggingClassifier of trees, one value per column.

    Each tree may see only some columns (`max_features`); its importances are mapped back to them,
    and a column a tree did not see counts as 0 for that tree."""
    imp = np.zeros(len(columns))
    for tree, feats in zip(bag.estimators_, bag.estimators_features_):
        imp[feats] += tree.feature_importances_
    return pd.Series(imp / len(bag.estimators_), index=columns)


class TreeImportanceSelector(BaseEstimator, TransformerMixin):
    """Keep the `k` columns with the highest impurity importance in a bagging of trees.

    The importance is measured by `make_bagging(**params)` fitted inside `fit`, on the rows it is given
    (one training fold), so the selection is part of the pipeline and never sees the validation block.
    The selection of notebook 03 votes with logistic-regression wrappers; this one asks the trees.
    `k=None` keeps every column."""

    def __init__(self, k=20, params=None, n_jobs=-1):
        self.k = k
        self.params = params
        self.n_jobs = n_jobs

    def fit(self, X, y):
        X = pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(X.columns)
        bag = make_bagging(self.n_jobs, **(self.params if self.params is not None else BAG_CANDIDATE)).fit(X, y)
        self.importances_ = bagging_importances(bag, X.columns).sort_values(ascending=False)
        k = len(X.columns) if self.k is None else min(int(self.k), len(X.columns))
        keep = set(self.importances_.index[:k])
        self.support_ = np.array([c in keep for c in X.columns])
        return self

    def get_support(self):
        return self.support_.copy()

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_[self.support_]

    def transform(self, X):
        return pd.DataFrame(X).loc[:, self.support_]

    def spec(self):
        """The rule as plain JSON values, for `model_spec`; `pipeline_from_spec` rebuilds it."""
        return {"method": "tree_importance", "k": self.k,
                "params": dict(self.params if self.params is not None else BAG_CANDIDATE)}


def bagging_with_importance_selection(k=20, n_jobs=-1, **params):
    """Tree-importance selection -> bagging (the shared pipeline, no scaler); `params` as in `make_bagging`."""
    params = {**BAG_CANDIDATE, **params}
    return make_pipeline(make_bagging(n_jobs=n_jobs, **params), "none",
                         select=TreeImportanceSelector(k=k, params=params, n_jobs=n_jobs))

# --------------------------------------------------------------------------
# 2.4: boosting
# --------------------------------------------------------------------------

ADA_SWEEPS = {
    "n_estimators": [1, 5, 10, 30, 50, 70, 90, 110, 130, 150],
    "learning_rate": [0.1, 0.5, 1.0]
}

GB_SWEEPS = {
    "n_estimators": [1, 5, 10, 30, 50, 70, 90, 110, 130, 150],
    "learning_rate": [0.03, 0.1, 0.3],
    "max_depth": [1, 3, 5],
    "subsample": [0.6, 0.8, 1.0],
    "loss": ["log_loss", "exponential"]
}

HIST_SWEEPS = {
    "max_iter": [1, 5, 10, 30, 50, 70, 90, 110, 130, 150],
    "learning_rate": [0.03, 0.1, 0.3],
    # fewer than 7 leaves and a penalty above 10: the search had chosen 7 and 10, the edges of the earlier values
    "max_leaf_nodes": [3, 5, 7, 15, 31],
    "l2_regularization": [0.0, 1.0, 10.0, 30.0, 100.0],
    "max_bins": [63, 127, 255]
}


BOOST_N_ITER = 60  # combinations sampled from the space of each family (2.4.3), the same ones in every search;
                   # AdaBoost's space has only 30, so all of them are tried


def make_boosting(model, **params):
    """The shared pipeline (`make_pipeline`) for a boosting model: no scaler, all columns."""
    return make_pipeline(clone(model).set_params(**params), scaler="none")


def staged_f1_curves(fold_data, family, rates, stage_param, n_stages):
    """Validation F1 after every stage of one boosting family, mean over the outer folds: one column per learning
    rate, one row per stage (2.4.2, diagnostic). Each rate is fitted once per fold with `n_stages` stages
    (`stage_param`: "n_estimators", or "max_iter" for HistGB) and `staged_predict` gives the prediction after each
    stage. AdaBoost can stop before `n_stages`, so each curve is cut to its shortest fold."""
    curves = {}
    for rate in rates:
        per_fold = []
        for d in fold_data:
            fitted = make_boosting(family, learning_rate=rate, **{stage_param: n_stages}).fit(d["X_tr"], d["y_tr"])
            # no step before the booster (no scaler, all columns), so its staged_predict reads X_va directly.
            # AdaBoost's staged_predict checks X, turns it into an array, then checks that array again without the
            # column names and warns "X does not have valid feature names": a scikit-learn quirk (same columns, same
            # order), so that one warning is silenced here only
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="X does not have valid feature names", category=UserWarning)
                per_fold.append([f1_score(d["y_va"], p) for p in fitted["model"].staged_predict(d["X_va"])])
        stages = min(map(len, per_fold))
        curves[rate] = pd.Series(np.mean([c[:stages] for c in per_fold], axis=0), index=np.arange(1, stages + 1))
    return pd.DataFrame(curves).rename_axis(index="stage", columns="learning_rate")


def boosting_candidates(families, spaces, n_iter=BOOST_N_ITER, random_state=pp.RANDOM_STATE):
    """The candidates of the boosting search (2.4.3): for each family, the `n_iter` combinations a randomized search
    with `random_state` samples from its space (as the earlier search of each family did), each carrying the
    estimator of its family in the pipeline step `model`. One search over all of them ranks the three families
    together, so the family is chosen like any other setting: by the best inner score."""
    return [{"model": estimator, **c} for name, estimator in families.items()
            for c in sampled_candidates(spaces[name], n_iter, random_state)]


# --------------------------------------------------------------------------
# 2.5: neural network (multilayer perceptron)
# --------------------------------------------------------------------------
MLP_SWEEPS = {  # one hyperparameter at a time on scikit-learn's default network (2.5.2); values from weeks 12 and 13
    "hidden_layer_sizes": [(4,), (8,), (16,), (32,), (64,), (100,), (16, 16), (64, 32), (32, 64, 32)],
    "activation": ["identity", "logistic", "tanh", "relu"],
    "alpha": [1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0],
    "learning_rate_init": [1e-4, 3e-4, 1e-3, 3e-3, 1e-2],
    "batch_size": [32, 64, 200, 512],
    "max_iter": [25, 50, 100, 200, 500],
    "early_stopping": [False, True],
    "solver": ["adam", "sgd", "lbfgs"],
}
MLP_SCALERS = ["minmax", "standard", "robust"]  # the scaler step of the pipeline (min-max is the preprocessing log's)
MLP_LBFGS_ALPHAS = [1e-4, 0.01, 0.1, 1.0, 3.0, 10.0, 30.0, 100.0]  # the penalty again, with solver="lbfgs" (2.5.2)
MLP_CANDIDATE = {"solver": "lbfgs", "alpha": 10.0}  # the best single change of 2.5.2
MLP_CANDIDATE_SWEEPS = {  # the network itself, one at a time on top of MLP_CANDIDATE (its defaults: (100,), relu, 200)
    "hidden_layer_sizes": [(4,), (8,), (16,), (32,), (64,), (16, 16)],
    "activation": ["identity", "logistic", "tanh"],
    "max_iter": [50, 100, 500],
}

# 2.5.3: the space of the nested randomized search. A list of two spaces: each draw first picks one of them,
# so L-BFGS and Adam get half of the draws each, and the settings of Adam's mini-batches go only with Adam.
# Left out after the outer-block scores of 2.5.2 (so the nested estimate of the MLP can be slightly optimistic,
# see 1.2): SGD (it underfits), L-BFGS with alpha below 0.1 (it overfits), batches of 32, max_iter of 25 (both
# solvers) and of 500 (Adam), and the (32, 64, 32) network. The identity activation is left out because the
# network is then a logistic regression, already tuned in 2.1.
MLP_LAYERS = [(4,), (8,), (16,), (32,), (64,), (100,), (16, 16), (32, 16), (64, 32)]
MLP_SPACE = [
    {"model__solver": ["lbfgs"],
     "model__alpha": loguniform(0.1, 100),
     "model__hidden_layer_sizes": MLP_LAYERS,
     "model__activation": ["relu", "tanh", "logistic"],
     "model__max_iter": [50, 100, 200, 500]},
    {"model__solver": ["adam"],
     "model__alpha": loguniform(1e-4, 10),
     "model__hidden_layer_sizes": MLP_LAYERS,
     "model__activation": ["relu", "tanh", "logistic"],
     "model__learning_rate_init": loguniform(1e-4, 1e-2),
     "model__batch_size": [64, 200, 512],
     "model__max_iter": [50, 100, 200],
     "model__early_stopping": [False, True]},
]
MLP_N_ITER = 150  # combinations tried in each outer fold (x 2 to 4 inner folds x 8 outer folds)


def make_mlp(scaler="minmax", **params):
    """The shared pipeline for the MLP: scaler on the non-binary columns -> MLPClassifier.

    The network is fitted by gradient steps, so, like the logistic regression, it gets the columns on one
    scale (the min-max scaler of the preprocessing log). `params` use the MLPClassifier names (e.g.
    `alpha=0.1`); with no params it is scikit-learn's default network. In a search the names take the
    `model__` prefix of the pipeline step (e.g. `model__alpha`)."""
    return make_pipeline(MLPClassifier(random_state=pp.RANDOM_STATE).set_params(**params), scaler)


def _train_validation_row(model, d, threshold):
    model.fit(d["X_tr"], d["y_tr"])
    p_tr, p_va = model.predict_proba(d["X_tr"])[:, 1], model.predict_proba(d["X_va"])[:, 1]
    return {"fold": d["id"] + 1,
            "train F1": f1_score(d["y_tr"], p_tr >= threshold), "F1": f1_score(d["y_va"], p_va >= threshold),
            "train AUC": roc_auc_score(d["y_tr"], p_tr), "AUC": roc_auc_score(d["y_va"], p_va)}


def train_validation(fold_data, models, n_jobs=None):
    """2.5.6: F1 and ROC-AUC of each model on the training rows it is fitted on and on the validation block.

    `models` maps a label to (make_model, threshold). The fits run in parallel, as in `sweep_model`.
    Returns the mean of each model over the outer folds, with the training - validation gaps, and the
    fold-by-fold tables."""
    from sklearn.utils.parallel import Parallel, delayed  # carries the warning filters into the workers
    jobs = [(label, d) for label in models for d in fold_data]
    rows = Parallel(n_jobs=n_jobs)(delayed(_train_validation_row)(models[label][0](), d, models[label][1])
                                   for label, d in jobs)
    tables = {label: pd.DataFrame([r for (l, _), r in zip(jobs, rows) if l == label]).set_index("fold")
              for label in models}
    summary = pd.DataFrame({label: t.mean() for label, t in tables.items()}).T
    summary["F1 gap"] = summary["train F1"] - summary["F1"]
    summary["AUC gap"] = summary["train AUC"] - summary["AUC"]
    return summary, tables


# --------------------------------------------------------------------------
# The shared pipeline of every model, and how a tuning log describes it (read by notebook 06)
# --------------------------------------------------------------------------
SPEC_KEYS = ("estimator", "params", "feature_selection", "scaler", "threshold", "calibration")
ESTIMATORS = {cls.__name__: cls for cls in (
    LogisticRegression, KNeighborsClassifier, DecisionTreeClassifier, BaggingClassifier,
    AdaBoostClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier, MLPClassifier)}


def make_pipeline(estimator=None, scaler="none", select=None):
    """The pipeline of every model, as agreed in notebooks 02 and 03:

        feature selection (optional) -> scaler on the non-binary columns (optional) -> estimator

    `select`  a `FeatureSelectionStrategy`, fitted inside `fit` on the training rows (deployment), or None:
              no selection, or the columns were already chosen on the same training rows
              (`selection_setup.select_fold_data`, used in notebook 04 so the strategy is fitted once per fold).
    `scaler`  a name of `project_setup.SCALERS`: the preprocessing log's scaler for scale-sensitive models,
              "none" for trees (a tree compares values inside one column, so scaling changes nothing).
    No imputer: the preprocessing leaves no missing value (preprocessing log), so none is filled silently.
    With `estimator=None` it is only the preprocessing steps (used to transform the KNN folds once).
    """
    steps = []
    if select is not None:
        steps.append(("select", select))
    scale = pp.scale_step(scaler)
    if scale is not None:
        steps.append(("scale", scale))
    if estimator is not None:
        steps.append(("model", estimator))
    return Pipeline(steps)


def _plain(value):
    return value.item() if isinstance(value, np.generic) else value


def _same(a, b):
    """Equal settings (True is not 1; two NaN are equal)."""
    a, b = _plain(a), _plain(b)
    if a is b:
        return True
    if isinstance(a, bool) or isinstance(b, bool):
        return False
    try:
        return bool(a == b) or (a != a and b != b)
    except (TypeError, ValueError):
        return False


def _changed_params(est):
    """The settings of `est` that differ from the defaults of its class; a nested estimator (e.g. the trees
    of a bagging) is stored by its class name and its own changed settings as `name__setting`."""
    defaults = type(est)().get_params(deep=False)
    out = {}
    for name, value in est.get_params(deep=False).items():
        if hasattr(value, "get_params"):
            out[name] = type(value).__name__
            out.update({f"{name}__{k}": v for k, v in _changed_params(value).items()})
        elif not _same(value, defaults.get(name)):
            out[name] = _plain(value)
    return out


def make_estimator(name, params):
    """The estimator `model_spec` described: class name + changed settings (nested ones as `name__setting`)."""
    top = {k: v for k, v in params.items() if "__" not in k}
    for k, v in top.items():
        if k.endswith("estimator") and isinstance(v, str) and v in ESTIMATORS:
            top[k] = ESTIMATORS[v]()
    return ESTIMATORS[name](**top).set_params(**{k: v for k, v in params.items() if "__" in k})


def model_spec(estimator, *, scaler, feature_selection=None, threshold=0.5, calibration="none"):
    """The "model" part of a tuning log: the pipeline of `make_pipeline` as plain JSON values.

    `estimator`          the unfitted scikit-learn model that was scored; only the settings that differ
                         from the defaults of its class are stored
    `scaler`             "minmax" (preprocessing log) or "none" (trees)
    `feature_selection`  the strategy of the selection log (`FeatureSelectionStrategy` or its `spec()`), or None
    `threshold`, `calibration`  how its probabilities become 0/1 predictions
    Every log has the same keys (`SPEC_KEYS`), so notebook 06 rebuilds any model with `pipeline_from_spec`.
    The description is checked here: rebuilding the estimator from it must give the very same settings.
    """
    if hasattr(feature_selection, "spec"):
        feature_selection = feature_selection.spec()
    spec = {"estimator": type(estimator).__name__, "params": _changed_params(estimator),
            "feature_selection": None if feature_selection is None else dict(feature_selection),
            "scaler": scaler, "threshold": float(threshold), "calibration": calibration}
    json.dumps(spec)  # plain JSON values only
    rebuilt = make_estimator(spec["estimator"], spec["params"]).get_params(deep=True)
    for k, v in estimator.get_params(deep=True).items():
        if not hasattr(v, "get_params") and not _same(v, rebuilt[k]):
            raise ValueError(f"{k}: the description rebuilds {rebuilt[k]!r} instead of {v!r}")
    return spec


def pipeline_from_spec(spec, preselected=False):
    """The pipeline a tuning log describes (`model_spec`), unfitted.

    With `preselected=True` the selection step is left out, for data whose columns were already chosen
    on the same training rows (`selection_setup.select_fold_data`).
    """
    select = None
    if spec["feature_selection"] and not preselected:
        fs = dict(spec["feature_selection"])
        if fs.get("method") == "tree_importance":   # the selector of 2.3.6
            select = TreeImportanceSelector(k=fs["k"], params=fs["params"])
        else:                                        # the strategy of notebook 03
            select = ss.build_strategy(fs)
    return make_pipeline(make_estimator(spec["estimator"], spec["params"]), spec["scaler"], select)


# --------------------------------------------------------------------------
# 2.2 to 2.5: one search = the final choice (step 1) and the nested estimate (step 2), with the same arguments
# --------------------------------------------------------------------------
TUNING_CACHE = Path(__file__).resolve().with_name("tuning_cache")  # delete the folder to recompute every run

BOOST_FAMILIES = {  # the three families of 2.4, with the settings of their default models in 2.4.1
    "AdaBoost": AdaBoostClassifier(random_state=pp.RANDOM_STATE),
    "Gradient Boosting": GradientBoostingClassifier(random_state=pp.RANDOM_STATE),
    "Histogram Gradient Boosting": HistGradientBoostingClassifier(random_state=pp.RANDOM_STATE, early_stopping=False),
}
BOOST_SPACES = {  # the one-at-a-time values of 2.4.2, as the space of each family in the pipeline
    "AdaBoost": {f"model__{k}": v for k, v in ADA_SWEEPS.items()},
    "Gradient Boosting": {f"model__{k}": v for k, v in GB_SWEEPS.items()},
    "Histogram Gradient Boosting": {f"model__{k}": v for k, v in HIST_SWEEPS.items()},
}


def _describe(value):
    """A description of a value that is the same in every session (no memory address, no global random state)."""
    value = _plain(value)
    if isinstance(value, (pd.DataFrame, pd.Series)):
        cols = tuple(map(str, value.columns)) if isinstance(value, pd.DataFrame) else (str(value.name),)
        return ("pandas", cols, hashlib.sha256(pd.util.hash_pandas_object(value, index=True).to_numpy().tobytes()).hexdigest())
    if isinstance(value, np.ndarray):
        return ("array", value.dtype.str, value.shape, hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest())
    if hasattr(value, "get_params"):  # an estimator: its class and every setting
        return (type(value).__name__, tuple(sorted((k, _describe(v)) for k, v in value.get_params(deep=False).items())))
    if hasattr(value, "dist") and hasattr(value, "args"):  # a frozen scipy distribution
        return ("distribution", value.dist.name, _describe(list(value.args)), _describe(dict(value.kwds)))
    if isinstance(value, dict):
        return ("dict", tuple(sorted((str(k), _describe(v)) for k, v in value.items())))
    if isinstance(value, (list, tuple)):
        return (type(value).__name__, tuple(_describe(v) for v in value))
    if callable(value):
        return ("callable", getattr(value, "__module__", ""), getattr(value, "__qualname__", repr(value)))
    return repr(value)


def _choice_code():
    """The source of every function the choice depends on: changing one of them invalidates the cache."""
    functions = (inner_choice, nested_search, final_search, make_search, search_space, sampled_candidates,
                 choose_calibration, forward_calibrated, fit_calibrator, best_threshold, best_f1, _f1_over_thresholds,
                 inner_probabilities, _fit_predict, ss.inner_splits, pp.PurgedTimeSeriesSplit, pp._non_binary)
    return [inspect.getsource(f) for f in functions]


def _choice_settings():
    """The values the source above only names (the defaults of `ss.inner_splits`: INNER_SPLITS, PURGE_DAYS,
    MIN_INNER_TRAIN), and the library that fits every model: changing one of them also invalidates the cache."""
    defaults = {name: p.default for name, p in inspect.signature(ss.inner_splits).parameters.items()
                if p.default is not inspect.Parameter.empty}
    return {"inner_splits defaults": defaults, "scikit-learn": sklearn.__version__}


def _record(search):
    """What a table needs from a fitted search (its fitted models are not kept): the scores of every combination."""
    res = search.cv_results_
    kept = {k: res[k] for k in ("params", "mean_test_score", "std_test_score", "rank_test_score")}
    kept.update({k: v for k, v in res.items() if k.startswith("split") and k.endswith("_test_score")})
    return SimpleNamespace(cv_results_=kept, best_params_=search.best_params_, best_score_=float(search.best_score_),
                           best_index_=int(search.best_index_))


def run_procedure(name, fold_data, X_all, y_all, model, param_grid, *, n_iter=None, scoring=best_f1,
                  calibration=CALIBRATION_CHOICES, n_jobs=-1, random_state=pp.RANDOM_STATE, cache=True):
    """One selection procedure, run twice with the same arguments (`inner_choice` both times):

    - the nested estimate (`nested_search` on the outer folds): one row per outer fold, scored once on its block;
    - the final choice (`final_search` on all the training rows X_all, y_all): the settings, calibration and
      threshold that the tuning log stores.

    With `cache`, the result is saved in TUNING_CACHE under a key made of the data, every argument, the source
    of the functions of the choice, the constants they read and the scikit-learn version, and read back when the same procedure runs again (in the notebook or in a
    script); anything that changes the result changes the key. The fitted models are not kept: the log stores the
    settings and notebook 06 refits them. Returns a dict with "nested" (table), "searches" (the scores of every
    combination in each outer fold), "final" (the choice on all rows; "search" holds its scores), "procedure"
    (the size of the search) and "seconds" (the time it took when it was computed)."""
    args = dict(model=model, param_grid=param_grid, calibration=calibration, thresholds=THRESHOLD_GRID, n_iter=n_iter,
                scoring=scoring, random_state=random_state)
    key = hashlib.sha256(repr(_describe({"data": [{k: d[k] for k in ("id", "X_tr", "y_tr", "X_va", "y_va")}
                                                   for d in fold_data],
                                          "all": (X_all, y_all), "args": args, "code": _choice_code(),
                                          "settings": _choice_settings()})).encode())
    path = TUNING_CACHE / f"{name.split(':')[0].strip().replace(' ', '_')}-{key.hexdigest()[:20]}.pkl"
    if cache and path.exists():
        return pickle.loads(path.read_bytes())

    start = time.perf_counter()
    nested, searches = nested_search(fold_data, model, param_grid, calibration, n_jobs, n_iter, scoring, random_state)
    choice = final_search(X_all, y_all, model, param_grid, calibration, n_jobs, n_iter, scoring, random_state)
    methods = (calibration,) if isinstance(calibration, str) else tuple(calibration)
    result = {
        "name": name, "nested": nested, "searches": [_record(s) for s in searches],
        "final": {**{k: v for k, v in choice.items() if k not in ("search", "model", "calibrate")},
                  "search": _record(choice["search"])},
        "procedure": {"candidates": choice["candidates"], "calibrations": methods, "n_iter": n_iter,
                      "scoring": getattr(scoring, "__name__", scoring)},
        "seconds": time.perf_counter() - start,
    }
    if cache:
        TUNING_CACHE.mkdir(exist_ok=True)
        (TUNING_CACHE / ".gitignore").write_text("# results of tuning_setup.run_procedure, rebuilt by notebook 04\n*\n")
        path.write_bytes(pickle.dumps(result))
    return result


def chosen_model(model, params):
    """The unfitted model a search chose: `model` with the chosen settings."""
    return clone(model).set_params(**clone(params, safe=False))


def boosting_grid(n_iter=BOOST_N_ITER, families=None):
    """The combined space of the three families as a list of combinations (`boosting_candidates`), in grid form."""
    families = families or list(BOOST_FAMILIES)
    return as_grid(boosting_candidates({f: BOOST_FAMILIES[f] for f in families},
                                       {f: BOOST_SPACES[f] for f in families}, n_iter))


# --------------------------------------------------------------------------
# The search of each model in 2.1 to 2.5 (the arguments of `run_procedure`): its model and its space
# --------------------------------------------------------------------------
def logreg_search(scaler="minmax"):
    """The whole grid of 2.1.3: 15 combinations (three penalties x five values of C)."""
    return dict(model=pp.make_logreg(scaler), param_grid=LOGREG_GRID)


def knn_search(scaler="minmax"):
    """The whole grid of 2.2.3: 72 combinations."""
    return dict(model=make_knn(scaler), param_grid=KNN_SPACE)


def bagging_search():
    """250 combinations sampled from the space of 2.3.3. The search fits one combination per core, so each bagging
    uses a single core (`n_jobs=1`)."""
    return dict(model=make_bagging(n_jobs=1), param_grid=BAG_SPACE, n_iter=BAG_N_ITER)


def boosting_search():
    """One combined space of the three families (2.4.3): 60 sampled combinations of Gradient Boosting and of HistGB,
    and all 30 of AdaBoost."""
    return dict(model=make_boosting(BOOST_FAMILIES["AdaBoost"]), param_grid=boosting_grid())


def mlp_search(scaler="minmax"):
    """150 combinations sampled from the space of 2.5.3."""
    return dict(model=make_mlp(scaler), param_grid=MLP_SPACE, n_iter=MLP_N_ITER)


def versus_defaults(nested, defaults, instrument, z=2.0):
    """Step 3 of the protocol, the rule of 2.1.3: the tuned model (its nested estimate) against each default model of
    its section at threshold 0.5, paired by outer fold (`pp.paired_board` and `pp.decide`). The tuned model is kept
    only if it passes against every default: a gain of at least z paired SEM in F1 or in ROC-AUC, and no loss of
    z SEM in either. Returns one row per default."""
    rows = {}
    for name, table in defaults.items():
        pair = {name: as_results(table, instrument), "tuned (nested)": as_results(nested, instrument)}
        board = pp.paired_board(pair, instrument, name, z).loc["tuned (nested)"]
        rows[name] = {"default F1": table["F1"].mean(), "tuned F1": board["F1"], "dF1": board["dF1"],
                      "SEM F1": board["SEM F1"], "wins F1": board["wins F1"],
                      "default AUC": table["AUC"].mean(), "tuned AUC": board["AUC"], "dAUC": board["dAUC"],
                      "SEM AUC": board["SEM AUC"], "wins AUC": board["wins AUC"],
                      "passes the rule": bool(pp.decide(pair, name, z).loc["tuned (nested)", "passes the rule"])}
    return pd.DataFrame.from_dict(rows, orient="index")


def versus_defaults_text(table):
    """The sentence of a tuning log about step 3 (`versus_defaults`)."""
    gaps = "; ".join(f"against the {name} (F1 {r['default F1']:.4f}, ROC-AUC {r['default AUC']:.4f}): F1 "
                     f"{r['dF1']:+.4f} (SEM {r['SEM F1']:.4f}), ROC-AUC {r['dAUC']:+.4f} (SEM {r['SEM AUC']:.4f})"
                     for name, r in table.iterrows())
    verdict = ("it passes the rule of 2.1.3 (a gain of 2 SEM in F1 or ROC-AUC, no loss of 2 SEM), so the tuned model "
               "is logged" if table["passes the rule"].all()
               else "it does not pass the rule of 2.1.3, so the default should be kept")
    return (f"nested F1 {table['tuned F1'].iloc[0]:.4f}, ROC-AUC {table['tuned AUC'].iloc[0]:.4f}; "
            f"{gaps}: {verdict}")


def selection_check(fold_data, fold_data_selected, make_model):
    """The feature selection of notebook 03 for one fixed model: the model on all the columns and on the columns the
    strategy keeps (fitted on each outer training fold), each with its threshold chosen on the inner folds
    (`threshold_check`). Returns the paired differences (selection - all columns) in F1 and ROC-AUC, and both tables."""
    all_columns, _ = threshold_check(fold_data, make_model)
    selected, _ = threshold_check(fold_data_selected, make_model)
    gap = {**paired_gap(selected, all_columns, "F1"), **paired_gap(selected, all_columns, "AUC")}
    gap.pop("folds better")  # the AUC entry overwrote the F1 one: both are recomputed below
    gap["folds better F1"] = f"{int((selected['F1'] > all_columns['F1']).sum())}/{len(selected)}"
    gap["folds better AUC"] = f"{int((selected['AUC'] > all_columns['AUC']).sum())}/{len(selected)}"
    return gap, all_columns, selected
