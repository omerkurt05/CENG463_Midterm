"""Shared tuning and evaluation utilities (same protocol for every classifier).

* Tuning: 5-fold stratified CV on the TRAINING set only; selection metric = macro-F1.
* Every (parameter setting, fold) pair is fitted in parallel with joblib.
* Validation-set evaluation: fit on the full training set, score once on validation.
"""
from __future__ import annotations

import itertools
import json
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_recall_fscore_support, roc_auc_score)
from sklearn.model_selection import StratifiedKFold

from config import ROOT, SEED

CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
SELECTION_METRIC = "macro_f1"
TUNED_DIR = ROOT / "results" / "tuned"
TUNED_DIR.mkdir(parents=True, exist_ok=True)


def expand_grid(grid: dict | list[dict]) -> list[dict]:
    """{'a': [1, 2], 'b': [3]} -> [{'a': 1, 'b': 3}, {'a': 2, 'b': 3}]; a list of grids is concatenated."""
    grids = grid if isinstance(grid, list) else [grid]
    out = []
    for g in grids:
        keys = list(g)
        out += [dict(zip(keys, values)) for values in itertools.product(*(g[k] for k in keys))]
    return out


def score_predictions(y_true, y_pred, proba) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
    }


def _fit_score_fold(builder, params, X, y, tr, te, train_score):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = builder(**params)
        t0 = time.perf_counter()
        model.fit(X.iloc[tr], y.iloc[tr])
        fit_time = time.perf_counter() - t0
        out = score_predictions(y.iloc[te], model.predict(X.iloc[te]),
                                model.predict_proba(X.iloc[te])[:, 1])
        out["fit_time"] = fit_time
        if train_score:
            out["train_macro_f1"] = f1_score(y.iloc[tr], model.predict(X.iloc[tr]), average="macro")
    return out


def tune(builder, grid, X, y, train_score: bool = False, n_jobs: int = -1) -> pd.DataFrame:
    """Evaluate every parameter setting with 5-fold CV on (X, y).

    Returns one row per setting with mean and std of each metric, sorted by the
    selection metric (best first).
    """
    settings = expand_grid(grid)
    folds = list(CV.split(X, y))
    jobs = [(i, f) for i in range(len(settings)) for f in range(len(folds))]
    results = Parallel(n_jobs=n_jobs)(
        delayed(_fit_score_fold)(builder, settings[i], X, y, *folds[f], train_score)
        for i, f in jobs)
    rows = []
    for i, params in enumerate(settings):
        fold_scores = pd.DataFrame([r for (j, _), r in zip(jobs, results) if j == i])
        shown = {k: ("None" if v is None else v) for k, v in params.items()}
        row = {"params": json.dumps(params), **shown}
        for col in fold_scores:
            row[f"cv_{col}"] = fold_scores[col].mean()
            row[f"cv_{col}_sd"] = fold_scores[col].std(ddof=1)
        rows.append(row)
    table = pd.DataFrame(rows).sort_values(f"cv_{SELECTION_METRIC}", ascending=False)
    return table.reset_index(drop=True)


def best_params(table: pd.DataFrame) -> dict:
    return json.loads(table.loc[0, "params"])


def cv_fold_scores(model, X, y) -> pd.DataFrame:
    """Per-fold scores of one fixed model (used in Q5a)."""
    folds = list(CV.split(X, y))
    builder = lambda: clone(model)  # noqa: E731
    res = Parallel(n_jobs=-1)(delayed(_fit_score_fold)(builder, {}, X, y, tr, te, False)
                              for tr, te in folds)
    return pd.DataFrame(res).assign(fold=range(1, len(folds) + 1))


def fit_and_evaluate(model, X_train, y_train, X_eval, y_eval) -> tuple[dict, object, np.ndarray]:
    """Fit on the full training set, score once on (X_eval, y_eval). Returns (metrics, model, proba)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        fit_time = time.perf_counter() - t0
        t0 = time.perf_counter()
        pred = model.predict(X_eval)
        proba = model.predict_proba(X_eval)[:, 1]
        infer_time = time.perf_counter() - t0
    metrics = score_predictions(y_eval, pred, proba)
    p, r, f, s = precision_recall_fscore_support(y_eval, pred, labels=[0, 1], zero_division=0)
    metrics.update({"precision_no": p[0], "recall_no": r[0], "f1_no": f[0],
                    "precision_yes": p[1], "recall_yes": r[1], "f1_yes": f[1],
                    "train_time_s": fit_time, "inference_time_s": infer_time})
    return metrics, model, proba


def save_tuned(name: str, params: dict, cv_table: pd.DataFrame | None = None, note: str = "") -> None:
    payload = {"model": name, "params": params, "selection_metric": SELECTION_METRIC, "note": note}
    if cv_table is not None:
        payload["cv_macro_f1"] = float(cv_table.loc[0, "cv_macro_f1"])
        payload["cv_macro_f1_sd"] = float(cv_table.loc[0, "cv_macro_f1_sd"])
    (TUNED_DIR / f"{name}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_tuned(name: str) -> dict:
    return json.loads((TUNED_DIR / f"{name}.json").read_text(encoding="utf-8"))["params"]
