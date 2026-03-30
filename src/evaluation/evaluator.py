

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_validate,
)
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from config.config import (
    CV_FOLDS,
    CV_SCORING,
    MINORITY_CLASS,
    N_JOBS,
    RANDOM_STATE,
    REPORT_DIR,
)
from src.utils.logger import get_logger

log = get_logger(__name__)


# Cross-validation baseline

def run_cv_baseline(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_name: str,
    n_splits: int = CV_FOLDS,
) -> dict:
   
    log.info("[%s] Running %d-fold CV baseline …", model_name, n_splits)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)

    t0 = time.perf_counter()
    results = cross_validate(
        pipeline,
        X_train, y_train,
        cv=cv,
        scoring={
            "precision": "precision",
            "recall":    "recall",
            "f1":        "f1",
        },
        n_jobs=N_JOBS,
        return_train_score=False,
    )
    elapsed = time.perf_counter() - t0

    summary = {
        "model":    model_name,
        "n_folds":  n_splits,
        "elapsed_s": round(elapsed, 2),
    }
    for metric in ["precision", "recall", "f1"]:
        key   = f"test_{metric}"
        vals  = results[key]
        summary[f"{metric}_per_fold"] = [round(v, 4) for v in vals]
        summary[f"{metric}_mean"]     = round(float(np.mean(vals)), 4)
        summary[f"{metric}_std"]      = round(float(np.std(vals)),  4)

    log.info(
        "[%s] CV  F1=%.4f ± %.4f  P=%.4f  R=%.4f",
        model_name,
        summary["f1_mean"],      summary["f1_std"],
        summary["precision_mean"], summary["recall_mean"],
    )
    return summary


# Grid Search

def run_grid_search(
    pipeline: Pipeline,
    param_grid: dict,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_name: str,
    n_splits: int = CV_FOLDS,
    scoring: str = CV_SCORING,
) -> GridSearchCV:
   
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)

    n_combinations = _count_combinations(param_grid)
    log.info(
        "[%s] Grid search  |  %d combinations × %d folds = %d fits",
        model_name, n_combinations, n_splits, n_combinations * n_splits,
    )

    gs = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=cv,
        scoring=scoring,
        n_jobs=N_JOBS,
        refit=True,
        verbose=0,
        return_train_score=True,
    )

    t0 = time.perf_counter()
    gs.fit(X_train, y_train)
    elapsed = time.perf_counter() - t0

    log.info(
        "[%s] Best CV %s = %.4f  |  params = %s  |  %.1f s",
        model_name, scoring, gs.best_score_, gs.best_params_, elapsed,
    )
    return gs


# Test-set evaluation

def evaluate_on_test(
    estimator: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str,
) -> dict:
    
    log.info("[%s] Evaluating on test set …", model_name)

    y_pred  = estimator.predict(X_test)
    y_proba = estimator.predict_proba(X_test)[:, 1]

    cm  = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    report_dict = classification_report(
        y_test, y_pred,
        target_names=["Legitimate", "Fraud"],
        output_dict=True,
        digits=4,
    )
    report_str = classification_report(
        y_test, y_pred,
        target_names=["Legitimate", "Fraud"],
        digits=4,
    )

    result = dict(
        model           = model_name,
        # minority-class metrics
        precision       = round(precision_score(y_test, y_pred), 4),
        recall          = round(recall_score(y_test, y_pred), 4),
        f1              = round(f1_score(y_test, y_pred), 4),
        # overall
        accuracy        = round(float((y_pred == y_test).mean()), 4),
        roc_auc         = round(roc_auc_score(y_test, y_proba), 4),
        avg_precision   = round(average_precision_score(y_test, y_proba), 4),
        # confusion matrix
        TP              = int(tp),
        TN              = int(tn),
        FP              = int(fp),
        FN              = int(fn),
        # full report
        report_dict     = report_dict,
        report_str      = report_str,
        # probability scores for PR/ROC curves
        y_proba         = y_proba,
        y_pred          = y_pred,
    )

    log.info(
        "[%s] Test  |  P=%.4f  R=%.4f  F1=%.4f  AUC=%.4f  AP=%.4f",
        model_name,
        result["precision"], result["recall"],
        result["f1"],        result["roc_auc"],
        result["avg_precision"],
    )
    log.info("[%s] Confusion matrix  TP=%d  TN=%d  FP=%d  FN=%d",
             model_name, tp, tn, fp, fn)
    return result


# Report saving

def save_results(
    baseline_results: list[dict],
    gs_objects: dict,           # model_name -> GridSearchCV
    test_results: list[dict],
    feature_importances: dict | None = None,
) -> None:
    """Save all result tables to CSV and JSON in outputs/reports/."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # --- Baseline CV summary ---
    _save_cv_summary(baseline_results)

    # --- Grid search best params & CV score ---
    _save_gs_summary(gs_objects)

    # --- Test set metrics ---
    _save_test_summary(test_results)

    # --- Feature importances ---
    if feature_importances:
        _save_feature_importances(feature_importances)

    log.info("All result tables saved to %s", REPORT_DIR)


# Printing helpers

def print_full_report(test_results: list[dict]) -> None:
    """Pretty-print all test-set classification reports to stdout."""
    sep = "=" * 68
    for res in test_results:
        print(f"\n{sep}")
        print(f"  TEST SET RESULTS – {res['model'].upper()}")
        print(sep)
        print(res["report_str"])
        print(f"  ROC-AUC         : {res['roc_auc']}")
        print(f"  Avg Precision   : {res['avg_precision']}")
        print(f"  Confusion Matrix: TP={res['TP']}  TN={res['TN']}  "
              f"FP={res['FP']}  FN={res['FN']}")
    print()


def print_comparison_table(test_results: list[dict]) -> None:
    """Print a compact side-by-side comparison table."""
    rows = []
    for res in test_results:
        rows.append({
            "Model":     res["model"],
            "Precision": res["precision"],
            "Recall":    res["recall"],
            "F1":        res["f1"],
            "Accuracy":  res["accuracy"],
            "ROC-AUC":   res["roc_auc"],
            "Avg-P":     res["avg_precision"],
            "FP":        res["FP"],
            "FN":        res["FN"],
        })
    df = pd.DataFrame(rows).set_index("Model")
    sep = "─" * 78
    print(f"\n{'COMPARATIVE SUMMARY (FRAUD CLASS)':^78}")
    print(sep)
    print(df.to_string())
    print(sep + "\n")


# Private helpers

def _count_combinations(param_grid: dict) -> int:
    n = 1
    for v in param_grid.values():
        n *= len(v)
    return n


def _save_cv_summary(baseline_results: list[dict]) -> None:
    rows = []
    for r in baseline_results:
        rows.append({
            "Model":      r["model"],
            "P_mean":     r["precision_mean"],
            "P_std":      r["precision_std"],
            "R_mean":     r["recall_mean"],
            "R_std":      r["recall_std"],
            "F1_mean":    r["f1_mean"],
            "F1_std":     r["f1_std"],
            "Elapsed_s":  r["elapsed_s"],
        })
    pd.DataFrame(rows).to_csv(REPORT_DIR / "cv_baseline_results.csv", index=False)
    log.info("Saved cv_baseline_results.csv")


def _save_gs_summary(gs_objects: dict) -> None:
    rows = []
    for name, gs in gs_objects.items():
        row = {"Model": name, "Best_CV_F1": round(gs.best_score_, 4)}
        row.update(gs.best_params_)
        rows.append(row)
    pd.DataFrame(rows).to_csv(REPORT_DIR / "gridsearch_best_params.csv", index=False)
    log.info("Saved gridsearch_best_params.csv")


def _save_test_summary(test_results: list[dict]) -> None:
    safe = [
        {k: v for k, v in r.items()
         if k not in ("report_dict", "report_str", "y_proba", "y_pred")}
        for r in test_results
    ]
    pd.DataFrame(safe).to_csv(REPORT_DIR / "test_set_results.csv", index=False)
    # also save full classification reports as text
    for r in test_results:
        fname = REPORT_DIR / f"classification_report_{r['model'].replace(' ','_')}.txt"
        fname.write_text(r["report_str"])
    log.info("Saved test_set_results.csv and classification reports.")


def _save_feature_importances(feature_importances: dict) -> None:
    for model_name, ranked in feature_importances.items():
        rows = [{"rank": i + 1, "feature": f, "importance": round(imp, 6)}
                for i, (f, imp) in enumerate(ranked)]
        fname = REPORT_DIR / f"feature_importance_{model_name.replace(' ','_')}.csv"
        pd.DataFrame(rows).to_csv(fname, index=False)
    log.info("Saved feature importance CSVs.")


# Randomized Search (Fix 4: alternative to Grid Search)

def run_randomized_search(
    pipeline: Pipeline,
    param_distributions: dict,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_name: str,
    n_iter: int = 20,
    n_splits: int = CV_FOLDS,
    scoring: str = CV_SCORING,
):
    
    from sklearn.model_selection import RandomizedSearchCV

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)

    log.info(
        "[%s] Randomized search  |  %d iters × %d folds = %d fits",
        model_name, n_iter, n_splits, n_iter * n_splits,
    )

    rs = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_distributions,
        n_iter=n_iter,
        cv=cv,
        scoring=scoring,
        n_jobs=N_JOBS,
        refit=True,
        random_state=RANDOM_STATE,
        verbose=0,
        return_train_score=True,
    )

    t0 = time.perf_counter()
    rs.fit(X_train, y_train)
    elapsed = time.perf_counter() - t0

    log.info(
        "[%s] Best CV %s = %.4f  |  params = %s  |  %.1f s",
        model_name, scoring, rs.best_score_, rs.best_params_, elapsed,
    )
    return rs


def print_results_table(test_results: list[dict]) -> None:
    """
    Fix 6: Print ALL results as formatted tables to stdout.
    Task requirement: 'Always present results in tables.'
    """
    import textwrap
    sep = "=" * 76

    # ── Per-model classification reports ─────────────────────────────────────
    for res in test_results:
        print(f"\n{sep}")
        print(f"  CLASSIFICATION REPORT  |  {res['model'].upper()}")
        print(sep)
        print(res["report_str"])

    # ── Confusion matrix table ────────────────────────────────────────────────
    print(f"\n{sep}")
    print("  CONFUSION MATRIX SUMMARY")
    print(sep)
    header = f"  {'Model':<25} {'TP':>6} {'TN':>8} {'FP':>6} {'FN':>6}"
    print(header)
    print("  " + "─" * 52)
    for r in test_results:
        print(f"  {r['model']:<25} {r['TP']:>6} {r['TN']:>8} {r['FP']:>6} {r['FN']:>6}")

    # ── Full metric comparison table ──────────────────────────────────────────
    print(f"\n{sep}")
    print("  METRIC COMPARISON TABLE  (Fraud Class — Minority Class)")
    print(sep)
    cols = ["Model", "Precision", "Recall", "F1", "Accuracy", "ROC-AUC", "Avg-P", "FP", "FN"]
    rows = []
    for r in test_results:
        rows.append({
            "Model":     r["model"],
            "Precision": r["precision"],
            "Recall":    r["recall"],
            "F1":        r["f1"],
            "Accuracy":  r["accuracy"],
            "ROC-AUC":   r["roc_auc"],
            "Avg-P":     r["avg_precision"],
            "FP":        r["FP"],
            "FN":        r["FN"],
        })
    df = pd.DataFrame(rows).set_index("Model")
    print(df.to_string())
    print(sep + "\n")
