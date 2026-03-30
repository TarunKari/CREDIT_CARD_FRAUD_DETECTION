

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config.config import TARGET_COL, TEST_SIZE, RANDOM_STATE
from src.utils.logger import get_logger

log = get_logger(__name__)


# Public API

def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Separate feature matrix X from target vector y."""
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    log.info("Features: %d  |  Target: %s", X.shape[1], TARGET_COL)
    return X, y


def make_train_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
  
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,          # preserve class ratio in both splits
    )
    log.info(
        "Split  |  train=%d (fraud=%d)  |  test=%d (fraud=%d)",
        len(X_train), y_train.sum(),
        len(X_test),  y_test.sum(),
    )
    return X_train, X_test, y_train, y_test


def get_eda_summary(df: pd.DataFrame) -> dict:
   
    n_total = len(df)
    n_fraud = int(df[TARGET_COL].sum())
    n_legit = n_total - n_fraud

    # Descriptive stats per class for Amount
    amount_stats = (
        df.groupby(TARGET_COL)["Amount"]
        .describe()
        .rename(index={0: "Legitimate", 1: "Fraud"})
        .to_dict()
    )

    # Time stats per class
    time_stats = (
        df.groupby(TARGET_COL)["Time"]
        .describe()
        .rename(index={0: "Legitimate", 1: "Fraud"})
        .to_dict()
    )

    # Point-biserial correlation of each feature with target
    X = df.drop(columns=[TARGET_COL])
    corr_with_target = (
        X.corrwith(df[TARGET_COL])
        .abs()
        .sort_values(ascending=False)
        .round(4)
        .to_dict()
    )

    summary = dict(
        shape=df.shape,
        n_total=n_total,
        n_fraud=n_fraud,
        n_legit=n_legit,
        fraud_rate_pct=round(100 * n_fraud / n_total, 4),
        imbalance_ratio=round(n_legit / n_fraud, 1),
        missing_values=int(df.isnull().sum().sum()),
        amount_stats=amount_stats,
        time_stats=time_stats,
        top10_corr_with_target=dict(
            list(corr_with_target.items())[:10]
        ),
    )
    log.info("EDA summary computed.")
    return summary


def print_eda_report(summary: dict) -> None:
    """Pretty-print the EDA summary to stdout."""
    sep = "=" * 64
    print(f"\n{sep}")
    print("  EXPLORATORY DATA ANALYSIS REPORT")
    print(sep)
    print(f"  Dataset shape      : {summary['shape']}")
    print(f"  Total transactions : {summary['n_total']:,}")
    print(f"  Legitimate         : {summary['n_legit']:,}")
    print(f"  Fraudulent         : {summary['n_fraud']:,}")
    print(f"  Fraud rate         : {summary['fraud_rate_pct']:.4f} %")
    print(f"  Imbalance ratio    : {summary['imbalance_ratio']:,.0f} : 1")
    print(f"  Missing values     : {summary['missing_values']}")

    print(f"\n  {'─'*60}")
    print("  Amount statistics by class:")
    for stat, vals in summary["amount_stats"].items():
        row = "  ".join(f"{k}: {v:.2f}" for k, v in vals.items())
        print(f"    {stat:<8} {row}")

    print(f"\n  {'─'*60}")
    print("  Top-10 features correlated with fraud:")
    for feat, corr in summary["top10_corr_with_target"].items():
        bar = "#" * int(corr * 30)
        print(f"    {feat:<8} {corr:.4f}  {bar}")
    print(sep + "\n")
