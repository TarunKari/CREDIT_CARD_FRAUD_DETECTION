

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")   
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
    auc,
)

from config.config import (
    COLOR_FRAUD,
    COLOR_LEGIT,
    FIGURE_DPI,
    FIGURE_EXT,
    FIG_DIR,
    PALETTE,
)
from src.utils.logger import get_logger

log = get_logger(__name__)
FIG_DIR.mkdir(parents=True, exist_ok=True)


sns.set_theme(style="whitegrid", palette="muted", font_scale=1.05)


# Helper

def _save(fig: plt.Figure, name: str) -> Path:
    path = FIG_DIR / f"{name}.{FIGURE_EXT}"
    fig.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved figure: %s", path.name)
    return path


# 1 – Class distribution

def plot_class_distribution(y: pd.Series) -> Path:
    """Bar chart showing the severe class imbalance."""
    counts = y.value_counts().sort_index()
    labels = ["Legitimate", "Fraud"]
    colors = [COLOR_LEGIT, COLOR_FRAUD]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Absolute counts
    axes[0].bar(labels, counts.values, color=colors, edgecolor="white", width=0.5)
    axes[0].set_title("Absolute Transaction Counts", fontweight="bold")
    axes[0].set_ylabel("Number of Transactions")
    for i, v in enumerate(counts.values):
        axes[0].text(i, v + counts.max() * 0.01, f"{v:,}", ha="center", fontsize=10)

    # Percentage
    pcts = 100 * counts / counts.sum()
    axes[1].bar(labels, pcts.values, color=colors, edgecolor="white", width=0.5)
    axes[1].set_title("Class Distribution (%)", fontweight="bold")
    axes[1].set_ylabel("Percentage (%)")
    for i, v in enumerate(pcts.values):
        axes[1].text(i, v + 0.3, f"{v:.3f}%", ha="center", fontsize=10)

    fig.suptitle(
        "Fig. 1  –  Credit Card Fraud Dataset: Class Imbalance",
        fontsize=13, fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    return _save(fig, "01_class_distribution")


# 2 – Amount distribution per class

def plot_amount_distribution(df: pd.DataFrame) -> Path:
    """Log-scale histogram of transaction amounts split by class."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4), sharey=False)

    for ax, cls, label, color in zip(
        axes, [0, 1], ["Legitimate", "Fraud"], [COLOR_LEGIT, COLOR_FRAUD]
    ):
        data = df.loc[df["Class"] == cls, "Amount"]
        ax.hist(
            data, bins=60, color=color, alpha=0.85, edgecolor="white", log=True
        )
        ax.set_title(f"{label} Transactions\n(n={len(data):,})", fontweight="bold")
        ax.set_xlabel("Amount (EUR)")
        ax.set_ylabel("Count (log scale)")
        ax.axvline(data.mean(),   color="black",  ls="--", lw=1.5, label=f"Mean  {data.mean():.1f}")
        ax.axvline(data.median(), color="grey",   ls=":",  lw=1.5, label=f"Median {data.median():.1f}")
        ax.legend(fontsize=9)

    fig.suptitle(
        "Fig. 2  –  Transaction Amount Distribution by Class",
        fontsize=13, fontweight="bold",
    )
    fig.tight_layout()
    return _save(fig, "02_amount_distribution")


# 3 – Top feature distributions (V14 & V17)

def plot_top_feature_distributions(df: pd.DataFrame) -> Path:
    """KDE plots for the two most discriminative PCA features."""
    top_feats = ["V14", "V17", "V12", "V10"]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))

    for ax, feat in zip(axes, top_feats):
        for cls, label, color in [(0, "Legitimate", COLOR_LEGIT), (1, "Fraud", COLOR_FRAUD)]:
            data = df.loc[df["Class"] == cls, feat]
            ax.hist(data, bins=50, density=True, alpha=0.55,
                    color=color, edgecolor="none", label=label)
            try:
                from scipy.stats import gaussian_kde
                kde = gaussian_kde(data)
                xs  = np.linspace(data.min(), data.max(), 300)
                ax.plot(xs, kde(xs), color=color, lw=2)
            except Exception:
                pass
        ax.set_title(feat, fontweight="bold")
        ax.set_xlabel("Value")
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)

    fig.suptitle(
        "Fig. 3  –  Distribution of Top Discriminative Features by Class",
        fontsize=13, fontweight="bold",
    )
    fig.tight_layout()
    return _save(fig, "03_top_feature_distributions")


# 4 – Correlation heatmap (top features vs target)

def plot_correlation_heatmap(df: pd.DataFrame, top_n: int = 16) -> Path:
    """Heatmap of absolute correlations between features and the target."""
    corr = df.corrwith(df["Class"]).abs().sort_values(ascending=False)
    top_features = corr.index[:top_n].tolist()
    sub_df = df[top_features + ["Class"]]

    fig, ax = plt.subplots(figsize=(12, 9))
    mask = np.zeros_like(sub_df.corr(), dtype=bool)
    sns.heatmap(
        sub_df.corr(),
        ax=ax,
        annot=True, fmt=".2f",
        cmap="RdBu_r",
        center=0,
        linewidths=0.4,
        annot_kws={"size": 8},
        cbar_kws={"shrink": 0.7},
    )
    ax.set_title(
        f"Fig. 4  –  Correlation Heatmap (Top {top_n} Features + Target)",
        fontsize=13, fontweight="bold", pad=14,
    )
    fig.tight_layout()
    return _save(fig, "04_correlation_heatmap")


# 5 – CV baseline comparison (bar chart with error bars)

def plot_cv_baseline_comparison(baseline_results: list[dict]) -> Path:
    """Grouped bar chart comparing CV Precision / Recall / F1 baselines."""
    metrics = ["precision", "recall", "f1"]
    x       = np.arange(len(baseline_results))
    width   = 0.22
    colors  = [COLOR_FRAUD, "#2B4590", "#2ECC71"]

    fig, ax = plt.subplots(figsize=(10, 5))

    for i, (metric, color) in enumerate(zip(metrics, colors)):
        means  = [r[f"{metric}_mean"] for r in baseline_results]
        stds   = [r[f"{metric}_std"]  for r in baseline_results]
        offset = (i - 1) * width
        bars   = ax.bar(
            x + offset, means, width,
            label=metric.capitalize(),
            color=color, alpha=0.85, edgecolor="white",
            yerr=stds, capsize=4, error_kw={"elinewidth": 1.5},
        )
        for bar, mean in zip(bars, means):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.015,
                f"{mean:.3f}", ha="center", va="bottom", fontsize=8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([r.get("model", r.get("Model","")) for r in baseline_results], fontsize=10)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title(
        "Fig. 5  –  CV Baseline: Precision / Recall / F1 (Fraud Class, Mean ± Std)",
        fontsize=12, fontweight="bold",
    )
    ax.legend(fontsize=10)
    fig.tight_layout()
    return _save(fig, "05_cv_baseline_comparison")


# 6 – Optimised test-set comparison

def plot_test_comparison(test_results: list[dict]) -> Path:
    """Grouped bar chart for optimised test-set P / R / F1."""
    metrics = ["precision", "recall", "f1"]
    x       = np.arange(len(test_results))
    width   = 0.22
    colors  = [COLOR_FRAUD, "#2B4590", "#2ECC71"]

    fig, ax = plt.subplots(figsize=(10, 5))

    for i, (metric, color) in enumerate(zip(metrics, colors)):
        vals   = [r[metric] for r in test_results]
        offset = (i - 1) * width
        bars   = ax.bar(
            x + offset, vals, width,
            label=metric.capitalize(),
            color=color, alpha=0.85, edgecolor="white",
        )
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.012,
                f"{v:.3f}", ha="center", va="bottom", fontsize=8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([r.get("model",r.get("Model","")) for r in test_results], fontsize=10)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title(
        "Fig. 6  –  Test Set: Precision / Recall / F1 (Optimised, Fraud Class)",
        fontsize=12, fontweight="bold",
    )
    ax.legend(fontsize=10)
    fig.tight_layout()
    return _save(fig, "06_test_comparison")


# 7 – Confusion matrices (side by side)

def plot_confusion_matrices(test_results: list[dict], y_test: pd.Series) -> Path:
    """Side-by-side confusion matrices for all models."""
    n = len(test_results)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
    if n == 1:
        axes = [axes]

    for ax, res in zip(axes, test_results):
        cm = confusion_matrix(y_test, res["y_pred"])
        disp = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=["Legitimate", "Fraud"],
        )
        disp.plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(res.get("model", res.get("Model","")), fontweight="bold", fontsize=11)
        ax.tick_params(axis="x", labelrotation=15)

    fig.suptitle(
        "Fig. 7  –  Confusion Matrices (Optimised Models, Test Set)",
        fontsize=13, fontweight="bold",
    )
    fig.tight_layout()
    return _save(fig, "07_confusion_matrices")


# 8 – Precision-Recall curves

def plot_precision_recall_curves(test_results: list[dict], y_test: pd.Series) -> Path:
    """Overlaid Precision-Recall curves for all models."""
    fig, ax = plt.subplots(figsize=(8, 6))

    colors = PALETTE
    for res, color in zip(test_results, colors):
        prec, rec, _ = precision_recall_curve(y_test, res["y_proba"])
        ap = res.get("avg_precision", res.get("avg_prec", 0.0))
        ax.plot(rec, prec, lw=2, color=color,
                label=f"{res.get('model',res.get('Model',''))}  (AP = {ap:.4f})")

    # Baseline (random classifier)
    fraud_rate = y_test.mean()
    ax.axhline(fraud_rate, ls="--", color="grey", lw=1.2, label=f"Baseline (={fraud_rate:.4f})")

    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])
    ax.set_title(
        "Fig. 8  –  Precision-Recall Curves (Test Set)",
        fontsize=13, fontweight="bold",
    )
    ax.legend(fontsize=10, loc="upper right")
    fig.tight_layout()
    return _save(fig, "08_precision_recall_curves")


# 9 – ROC curves


def plot_roc_curves(test_results: list[dict], y_test: pd.Series) -> Path:
    """Overlaid ROC curves for all models."""
    fig, ax = plt.subplots(figsize=(8, 6))

    colors = PALETTE
    for res, color in zip(test_results, colors):
        fpr, tpr, _ = roc_curve(y_test, res["y_proba"])
        roc_auc_val = res["roc_auc"]
        ax.plot(fpr, tpr, lw=2, color=color,
                label=f"{res.get('model',res.get('Model',''))}  (AUC = {roc_auc_val:.4f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Random (AUC = 0.5)")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])
    ax.set_title(
        "Fig. 9  –  ROC Curves (Test Set)",
        fontsize=13, fontweight="bold",
    )
    ax.legend(fontsize=10, loc="lower right")
    fig.tight_layout()
    return _save(fig, "09_roc_curves")


# 10 – Feature importance (RF)

def plot_feature_importance(
    ranked: list[tuple],
    model_name: str,
    top_n: int = 15,
) -> Path:
    """Horizontal bar chart of top-N feature importances."""
    top    = ranked[:top_n]
    feats  = [t[0] for t in top][::-1]
    imps   = [t[1] for t in top][::-1]
    cumsum = np.cumsum(imps[::-1])

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Left: importances
    bars = axes[0].barh(feats, imps, color=COLOR_FRAUD, alpha=0.85, edgecolor="white")
    axes[0].set_xlabel("Mean Decrease in Impurity")
    axes[0].set_title(f"Top {top_n} Feature Importances\n({model_name})",
                      fontweight="bold")
    for bar, imp in zip(bars, imps):
        axes[0].text(imp + 0.001, bar.get_y() + bar.get_height() / 2,
                     f"{imp:.4f}", va="center", fontsize=8)

    # Right: cumulative importance
    axes[1].bar(range(1, top_n + 1), cumsum * 100,
                color=COLOR_LEGIT, alpha=0.75, edgecolor="white")
    axes[1].axhline(80, ls="--", color="red", lw=1.5, label="80% threshold")
    axes[1].set_xlabel("Number of Features")
    axes[1].set_ylabel("Cumulative Importance (%)")
    axes[1].set_title("Cumulative Feature Importance", fontweight="bold")
    axes[1].legend()

    fig.suptitle(
        f"Fig. 10  –  Feature Importance Analysis ({model_name})",
        fontsize=13, fontweight="bold",
    )
    fig.tight_layout()
    safe = model_name.replace(" ", "_").lower()
    return _save(fig, f"10_feature_importance_{safe}")



# 11 – Grid search heatmap (RF: n_estimators vs max_depth, mean F1)

def plot_gridsearch_heatmap(gs: Any, model_name: str) -> Path:
    """
    Heatmap of grid-search CV scores for the two most important
    hyperparameters of the given model.
    """
    cv_results = pd.DataFrame(gs.cv_results_)

    # Detect which param columns exist
    param_cols = [c for c in cv_results.columns if c.startswith("param_")]
    if len(param_cols) < 2:
        log.warning("Not enough param columns for heatmap – skipping.")
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.text(0.5, 0.5, "Heatmap N/A", ha="center", va="center")
        return _save(fig, f"11_gridsearch_heatmap_{model_name.replace(' ','_').lower()}")

    # Pick first two param columns
    p1, p2 = param_cols[0], param_cols[1]
    pivot   = cv_results.pivot_table(
        values="mean_test_score",
        index=p1,
        columns=p2,
        aggfunc="max",
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.heatmap(
        pivot,
        ax=ax,
        annot=True,
        fmt=".4f",
        cmap="YlOrRd",
        linewidths=0.5,
        cbar_kws={"label": "CV F1 Score"},
    )
    ax.set_title(
        f"Fig. 11  –  Grid Search CV F1 Heatmap ({model_name})\n"
        f"{p1.replace('param_','')} vs {p2.replace('param_','')}",
        fontsize=12, fontweight="bold",
    )
    fig.tight_layout()
    safe = model_name.replace(" ", "_").lower()
    return _save(fig, f"11_gridsearch_heatmap_{safe}")



# 12 – CV fold-level F1 stability

def plot_cv_fold_stability(baseline_results: list[dict]) -> Path:
    """Line plot showing F1 score per CV fold for each model."""
    fig, ax = plt.subplots(figsize=(9, 5))

    colors = PALETTE
    for res, color in zip(baseline_results, colors):
        folds  = res.get("f1_per_fold", res.get("f1_folds", []))
        name   = res.get("model", res.get("Model", ""))
        n      = len(folds)
        xs     = list(range(1, n + 1))
        ax.plot(xs, folds, "o-", color=color, lw=2,
                label=f"{name}  (mean={res['f1_mean']:.4f})")
        ax.fill_between(
            xs,
            [res["f1_mean"] - res["f1_std"]] * n,
            [res["f1_mean"] + res["f1_std"]] * n,
            alpha=0.12, color=color,
        )

    ax.set_xticks(range(1, len(baseline_results[0].get("f1_per_fold", baseline_results[0].get("f1_folds", []))) + 1))
    ax.set_xlabel("CV Fold", fontsize=12)
    ax.set_ylabel("F1 Score (Fraud Class)", fontsize=12)
    ax.set_ylim(0, 1.05)
    ax.set_title(
        "Fig. 12  –  CV Fold-Level F1 Stability",
        fontsize=13, fontweight="bold",
    )
    ax.legend(fontsize=10)
    fig.tight_layout()
    return _save(fig, "12_cv_fold_stability")
