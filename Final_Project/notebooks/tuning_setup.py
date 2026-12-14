"""Tuning building blocks for notebook 04."""
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV
from tqdm.auto import tqdm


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
import project_setup as pp
from sklearn.metrics import precision_score, recall_score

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
# 2.1.3: nested cross-validation (grid search + threshold inside each outer fold)
# --------------------------------------------------------------------------
import selection_setup as ss
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

GRID_C = [0.1, 0.3, 1.0, 3.0, 10.0]
LOGREG_GRID = [  # the values kept after 2.1.2; class_weight=None and fit_intercept=True stay at their defaults
    {"lr__l1_ratio": [0.0], "lr__C": GRID_C},                               # L2 (default solver)
    {"lr__solver": ["saga"], "lr__l1_ratio": [1.0, 0.5], "lr__C": GRID_C},  # L1 and elastic net
]
THRESHOLDS = np.round(np.arange(0.30, 0.71, 0.02), 2)
PENALTY_NAMES = {0.0: "L2", 1.0: "L1", 0.5: "elastic net"}


def _fit_predict(model, X, y, tr, va):
    return model.fit(X.iloc[tr], y.iloc[tr]).predict_proba(X.iloc[va])[:, 1]


def inner_probabilities(model, X, y, cv, n_jobs=None):
    """Validation probabilities of every inner fold (each inner validation row appears once).

    `n_jobs` fits the inner folds in parallel (None: one after another)."""
    from sklearn.utils.parallel import Parallel, delayed  # carries the warning filters into the workers
    probs = Parallel(n_jobs=n_jobs)(delayed(_fit_predict)(clone(model), X, y, tr, va) for tr, va in cv)
    return np.concatenate([va for _, va in cv]), np.concatenate(probs)


def best_threshold(y_true, proba, thresholds=THRESHOLDS):
    """The cut-off with the highest F1 on the given probabilities."""
    scores = [f1_score(y_true, proba >= t) for t in thresholds]
    return float(thresholds[int(np.argmax(scores))])


def nested_logreg(fold_data, param_grid=LOGREG_GRID, scaler="minmax", thresholds=THRESHOLDS):
    """Nested CV: in each outer fold, choose the settings AND the threshold on the inner folds only,
    refit on the whole outer training set, then score once on the outer validation block.

    Returns one row per outer fold and the fitted grid searches (one per outer fold)."""
    rows, searches = [], []
    for d in fold_data:
        X_tr, y_tr, X_va, y_va = d["X_tr"], d["y_tr"], d["X_va"], d["y_va"]
        cv = ss.inner_splits(X_tr, y_tr)
        search = GridSearchCV(pp.make_logreg(scaler), param_grid, scoring="f1", cv=cv, n_jobs=-1).fit(X_tr, y_tr)
        searches.append(search)
        rows_in, p_in = inner_probabilities(search.best_estimator_, X_tr, y_tr, cv)
        t = best_threshold(y_tr.iloc[rows_in], p_in, thresholds)
        model = search.best_estimator_                     # refitted on all outer training rows
        p_tr, p_va = model.predict_proba(X_tr)[:, 1], model.predict_proba(X_va)[:, 1]
        best = search.best_params_
        rows.append({
            "fold": d["id"] + 1,
            "inner folds": len(cv),
            "penalty": PENALTY_NAMES[best["lr__l1_ratio"]],
            "C": best["lr__C"],
            "threshold": t,
            "inner F1": search.best_score_,
            "train F1": f1_score(y_tr, p_tr >= t),
            "F1 (0.5)": f1_score(y_va, p_va >= 0.5),
            "F1": f1_score(y_va, p_va >= t),
            "AUC": roc_auc_score(y_va, p_va),
            "balanced accuracy": balanced_accuracy_score(y_va, p_va >= t),
        })
    return pd.DataFrame(rows).set_index("fold"), searches


def search_ranking(search, top=5):
    """The best combinations of one grid search, by mean inner F1."""
    res = search.cv_results_
    return pd.DataFrame({
        "penalty": [PENALTY_NAMES[p["lr__l1_ratio"]] for p in res["params"]],
        "C": [p["lr__C"] for p in res["params"]],
        "inner F1": res["mean_test_score"],
        "inner F1 sd": res["std_test_score"],
    }).nlargest(top, "inner F1").reset_index(drop=True)


# --------------------------------------------------------------------------
# 2.1.4: probability calibration (calibrator fitted on the inner folds only)
# --------------------------------------------------------------------------
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss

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


def paired_vs(table, column, reference, method, by="calibration"):
    """Mean paired difference (method - reference) of one score over the folds, its SEM,
    and in how many folds the method is lower than the reference. `by` is the column that names the methods."""
    a = table[table[by] == method].set_index("fold")[column]
    b = table[table[by] == reference].set_index("fold")[column]
    d = (a - b).to_numpy()
    return d.mean(), pp.sem(d), int((d < 0).sum())

# --------------------------------------------------------------------------
# 2.1.6: the decision log read by notebooks 05 and 06
# --------------------------------------------------------------------------
import json
from pathlib import Path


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
    "n_neighbors": [1, 3, 5, 9, 15, 21, 31, 41, 61],
    "weights": ["uniform", "distance"],
    "p": [1, 2, 3]
}



# --------------------------------------------------------------------------
# 2.3: bagging (nested_search and search_table work for any model with predict_proba)
# --------------------------------------------------------------------------
from sklearn.ensemble import BaggingClassifier
from sklearn.tree import DecisionTreeClassifier

BAG_N_ESTIMATORS = 100  # fixed after the n_estimators sweep of 2.3.2 (the curve is flat from here on)
BAG_SWEEPS = {  # one hyperparameter at a time (2.3.2); `estimator__` = a setting of each tree
    "n_estimators": [10, 25, 50, 100, 200, 400],
    "max_samples": [0.1, 0.25, 0.5, 0.75, 1.0],
    "max_features": [0.25, 0.5, 0.75, 1.0],
    "estimator__max_depth": [3, 5, 8, 12, None],
    "estimator__min_samples_leaf": [1, 5, 10, 25, 50, 100],
}
BAG_GRID = {  # the values kept after 2.3.2 (36 combinations); n_estimators is fixed, not searched
    "max_samples": [0.1, 0.25, 0.5, 1.0],
    "max_features": [0.25, 0.5, 1.0],
    "estimator__min_samples_leaf": [10, 25, 50],  # max_depth is left out: it limits the same thing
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

# 2.3.5: the space of the wide randomized search (lists are sampled uniformly; a value listed
# several times is drawn more often). Again no `estimator__max_features`, so it stays bagging.
from scipy.stats import uniform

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


def nested_search(fold_data, model, param_grid, calibration="none", thresholds=THRESHOLDS, n_jobs=-1,
                  n_iter=None, scoring="f1"):
    """`nested_logreg` for any model, with a probability calibration inside the procedure.

    With `n_iter`, `param_grid` is a space to sample from (lists and scipy distributions) and a
    randomized search tries `n_iter` combinations of it in each outer fold instead of the whole grid.
    `scoring` is what the inner search ranks the combinations by (scikit-learn scorer name).

    In each outer fold, using the inner folds only: the grid search chooses the settings, the
    calibrator (`fit_calibrator`) is fitted on the inner validation probabilities of those settings,
    and the threshold with the best F1 is chosen on the calibrated inner probabilities. The chosen
    model is refitted on all outer training rows and scored once on the outer validation block.

    `n_jobs` runs the grid search one fit per core; the model itself should then use one core
    (e.g. `make_bagging(n_jobs=1)`), otherwise the two levels compete for the same cores.
    Returns one row per outer fold and the fitted grid searches (one per outer fold).
    """
    rows, searches = [], []
    for d in fold_data:
        X_tr, y_tr, X_va, y_va = d["X_tr"], d["y_tr"], d["X_va"], d["y_va"]
        cv = ss.inner_splits(X_tr, y_tr)
        if n_iter is None:
            search = GridSearchCV(model, param_grid, scoring=scoring, cv=cv, n_jobs=n_jobs)
        else:
            search = RandomizedSearchCV(model, param_grid, n_iter=n_iter, scoring=scoring, cv=cv,
                                        n_jobs=n_jobs, random_state=pp.RANDOM_STATE)
        search.fit(X_tr, y_tr)
        searches.append(search)
        rows_in, p_in = inner_probabilities(search.best_estimator_, X_tr, y_tr, cv, n_jobs=n_jobs)
        y_in = y_tr.iloc[rows_in].to_numpy()
        calibrate = fit_calibrator(calibration, p_in, y_in)
        t = best_threshold(y_in, calibrate(p_in), thresholds)
        best = search.best_estimator_                      # refitted on all outer training rows
        p_tr = calibrate(best.predict_proba(X_tr)[:, 1])
        p_va = calibrate(best.predict_proba(X_va)[:, 1])
        rows.append({
            "fold": d["id"] + 1,
            "inner folds": len(cv),
            **{short_name(k): (round(v, 3) if isinstance(v, float) else v) for k, v in search.best_params_.items()},
            "threshold": t,
            ("inner F1" if scoring == "f1" else f"inner {getattr(scoring, '__name__', scoring)}"): search.best_score_,
            "train F1": f1_score(y_tr, p_tr >= t),
            "F1 (0.5)": f1_score(y_va, p_va >= 0.5),
            "F1": f1_score(y_va, p_va >= t),
            "AUC": roc_auc_score(y_va, p_va),
            "balanced accuracy (0.5)": balanced_accuracy_score(y_va, p_va >= 0.5),
            "balanced accuracy": balanced_accuracy_score(y_va, p_va >= t),
            "Brier": brier_score_loss(y_va, p_va),
        })
    return pd.DataFrame(rows).set_index("fold"), searches


def threshold_check(fold_data, make_model, thresholds=THRESHOLDS):
    """The threshold of ONE fixed model, chosen as in `nested_search` but without the grid search.

    In each outer fold the threshold with the best F1 is chosen on the inner validation probabilities;
    the model is refitted on all outer training rows and scored once at 0.5 and once at that threshold.
    Returns one row per outer fold and the F1 at every threshold (folds x thresholds), "inner" (where
    the threshold is chosen) and "outer" (only to see the shape of the curve: nothing is chosen on it).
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


# --------------------------------------------------------------------------
# 2.3.3: the threshold swept on the out-of-time predictions (ROC rule: Youden's J; precision-recall rule: F1)
# --------------------------------------------------------------------------
THRESHOLD_GRID = np.round(np.arange(0.20, 0.81, 0.01), 2)  # one step moves about 1.5% of the customers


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
    """The threshold of `threshold_sweep` with the highest mean of `metric` over the folds."""
    return float(sweep.groupby("threshold")[metric].mean().idxmax())


def best_f1(estimator, X, y, thresholds=THRESHOLD_GRID):
    """A scorer for a search (2.3.5): the highest F1 of the model over the thresholds, on one inner fold.

    scoring="f1" scores every model at 0.5, where a model that says "yes" to almost everyone already gets
    the F1 of the always-positive baseline. Here every model is scored at its own best threshold, as the
    final model will be (2.3.3), so it is judged by the top of its precision-recall curve."""
    proba = estimator.predict_proba(X)[:, 1]
    y = np.asarray(y).astype(bool)
    pred = proba[None, :] >= np.asarray(thresholds)[:, None]   # one row per threshold
    tp = (pred & y).sum(axis=1)
    fp = (pred & ~y).sum(axis=1)
    fn = y.sum() - tp
    return float((2 * tp / np.maximum(2 * tp + fp + fn, 1)).max())


def search_table(search, top=5, label="inner F1"):
    """`search_ranking` for any grid: the best combinations of one search, by its mean inner score
    (`label` names that score: F1 unless the search was ranked by another one)."""
    res = search.cv_results_
    table = pd.DataFrame([{short_name(k): v for k, v in p.items()} for p in res["params"]])
    table["inner F1"], table["inner F1 sd"] = res["mean_test_score"], res["std_test_score"]
    return table.nlargest(top, "inner F1").reset_index(drop=True)


# 2.3.7: bagging the final logistic regression of 2.1.6 (L2, C = 1); each setting changes how the rows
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
# 2.3.8: feature selection for the bagging
# --------------------------------------------------------------------------
from sklearn.base import BaseEstimator, TransformerMixin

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
    "max_leaf_nodes": [7, 15, 31],
    "l2_regularization": [0.0, 1.0, 10.0],
    "max_bins": [63, 127, 255]
}


def nested_random_search(
    fold_data, model, param_grid,
    calibration="none", thresholds=THRESHOLDS,
    n_jobs=-1, n_iter=20, random_state=None
):
    """Nested cross-validation using randomized hyperparameter search.
    
    Based on nested_search

    Hyperparameters, calibration and classification threshold are
    determined using the inner folds only. The selected model is
    evaluated on the outer validation fold.
    """

    rows, searches = [], []

    for d in fold_data:
        X_tr, y_tr, X_va, y_va = ( d["X_tr"], d["y_tr"], d["X_va"], d["y_va"])

        cv = ss.inner_splits(X_tr, y_tr)

        search = RandomizedSearchCV(
            model,
            param_distributions=param_grid,
            n_iter=n_iter,
            scoring="f1",
            cv=cv,
            n_jobs=n_jobs,
            random_state=random_state
        ).fit(X_tr, y_tr)

        searches.append(search)

        rows_in, p_in = inner_probabilities(search.best_estimator_, X_tr, y_tr, cv, n_jobs=n_jobs)

        y_in = y_tr.iloc[rows_in].to_numpy()
        calibrate = fit_calibrator(calibration, p_in, y_in)
        t = best_threshold(y_in, calibrate(p_in), thresholds)

        best = search.best_estimator_
        p_tr = calibrate(best.predict_proba(X_tr)[:, 1])
        p_va = calibrate(best.predict_proba(X_va)[:, 1])

        rows.append({
            "fold": d["id"] + 1,
            "inner folds": len(cv),
            **{short_name(k): v for k, v in search.best_params_.items()},
            "threshold": t,
            "inner F1": search.best_score_,
            "train F1": f1_score(y_tr, p_tr >= t),
            "F1 (0.5)": f1_score(y_va, p_va >= 0.5),
            "F1": f1_score(y_va, p_va >= t),
            "AUC": roc_auc_score(y_va, p_va),
            "balanced accuracy (0.5)": balanced_accuracy_score(
                y_va, p_va >= 0.5
            ),
            "balanced accuracy": balanced_accuracy_score(y_va, p_va >= t),
            "Brier": brier_score_loss(y_va, p_va),
        })

    return pd.DataFrame(rows).set_index("fold"), searches

# --------------------------------------------------------------------------
# 2.5: neural network (multilayer perceptron)
# --------------------------------------------------------------------------
from sklearn.neural_network import MLPClassifier
from scipy.stats import loguniform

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

# 2.5.4: the space of the nested randomized search. A list of two spaces: each draw first picks one of them,
# so L-BFGS and Adam get half of the draws each, and the settings of Adam's mini-batches go only with Adam.
# SGD is left out (it underfits in 2.5.2) and so is the identity activation (the network is then a logistic
# regression, already tuned in 2.1).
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
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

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
    if pp.SCALERS[scaler] is not None:
        steps.append(("scale", ColumnTransformer([("s", pp.SCALERS[scaler](), pp._non_binary)],
                                                 remainder="passthrough",
                                                 verbose_feature_names_out=False).set_output(transform="pandas")))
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
        if fs.get("method") == "tree_importance":   # the selector of 2.3.8
            select = TreeImportanceSelector(k=fs["k"], params=fs["params"])
        else:                                        # the strategy of notebook 03
            select = ss.build_strategy(fs)
    return make_pipeline(make_estimator(spec["estimator"], spec["params"]), spec["scaler"], select)
