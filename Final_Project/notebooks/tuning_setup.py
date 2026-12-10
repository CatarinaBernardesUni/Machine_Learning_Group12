"""Tuning building blocks for notebook 04 (Group 12)."""
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score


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
    tables = {}
    for label, params in settings.items():
        rows = []
        for d in fold_data:
            model = logreg(scaler, **params)
            row = score_fold(model, d, threshold)
            p_va = model.predict_proba(d["X_va"])[:, 1]
            row["recall"] = recall_score(d["y_va"], p_va >= threshold)
            row["precision"] = precision_score(d["y_va"], p_va >= threshold)
            rows.append(row)
        tables[label] = pd.DataFrame(rows).set_index("fold")
    summary = pd.DataFrame({label: t.mean() for label, t in tables.items()}).T
    return summary, tables
# --------------------------------------------------------------------------
# 2.1.3: nested cross-validation (grid search + threshold inside each outer fold)
# --------------------------------------------------------------------------
import selection_setup as ss
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV

GRID_C = [0.1, 0.3, 1.0, 3.0, 10.0]
LOGREG_GRID = [  # the values kept after 2.1.2; class_weight=None and fit_intercept=True stay at their defaults
    {"lr__l1_ratio": [0.0], "lr__C": GRID_C},                               # L2 (default solver)
    {"lr__solver": ["saga"], "lr__l1_ratio": [1.0, 0.5], "lr__C": GRID_C},  # L1 and elastic net
]
THRESHOLDS = np.round(np.arange(0.30, 0.71, 0.02), 2)
PENALTY_NAMES = {0.0: "L2", 1.0: "L1", 0.5: "elastic net"}


def inner_probabilities(model, X, y, cv):
    """Validation probabilities of every inner fold (each inner validation row appears once)."""
    rows, probs = [], []
    for tr, va in cv:
        fitted = clone(model).fit(X.iloc[tr], y.iloc[tr])
        rows.append(va)
        probs.append(fitted.predict_proba(X.iloc[va])[:, 1])
    return np.concatenate(rows), np.concatenate(probs)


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


def paired_vs(table, column, reference, method):
    """Mean paired difference (method - reference) of one score over the folds, its SEM,
    and in how many folds the method is lower than the reference."""
    a = table[table["calibration"] == method].set_index("fold")[column]
    b = table[table["calibration"] == reference].set_index("fold")[column]
    d = (a - b).to_numpy()
    return d.mean(), pp.sem(d), int((d < 0).sum())

# --------------------------------------------------------------------------
# 2.1.6: the decision log read by notebooks 05 and 06
# --------------------------------------------------------------------------
import json
from pathlib import Path


def write_tuning_log(path, model, decisions, scores):
    """Save the final model settings, the decisions (each with a stated reason) and its scores as JSON."""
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
    