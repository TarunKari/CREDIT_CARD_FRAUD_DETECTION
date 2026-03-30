

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.logger import get_logger
from config.config import DATASET_PATH, TARGET_COL, RANDOM_STATE

log = get_logger(__name__)

# Public API

def load_dataset(
    path: Path = DATASET_PATH,
    synthetic_fallback: bool = True,
    synthetic_n_samples: int = 50_000,
) -> pd.DataFrame:
  
    if path.exists():
        log.info("Loading dataset from %s", path)
        df = _load_csv(path)
    elif synthetic_fallback:
        warnings.warn(
            f"{path} not found. Generating synthetic dataset "
            f"({synthetic_n_samples:,} rows) for demonstration.",
            UserWarning,
            stacklevel=2,
        )
        log.warning("Real dataset not found – using SYNTHETIC data.")
        df = _generate_synthetic(n_samples=synthetic_n_samples)
    else:
        raise FileNotFoundError(
            f"Dataset not found at {path}. "
            "Download creditcard.csv from https://www.kaggle.com/mlg-ulb/creditcardfraud"
        )

    _validate(df)
    _log_summary(df)
    return df


# Private helpers

def _load_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    log.info("Loaded %d rows, %d columns.", *df.shape)
    return df


def _generate_synthetic(
    n_samples: int = 50_000,
    fraud_rate: float = 0.00172,
    n_pca_features: int = 28,
) -> pd.DataFrame:
   
    rng = np.random.default_rng(RANDOM_STATE)

    n_fraud = max(1, int(n_samples * fraud_rate))
    n_legit = n_samples - n_fraud


    # PCA features V1..V28

    def make_pca(n: int, means: np.ndarray, std: float = 1.0) -> np.ndarray:
        return rng.normal(loc=means, scale=std, size=(n, n_pca_features))

    legit_means = np.zeros(n_pca_features)
    fraud_means = np.zeros(n_pca_features)
    # V14 and V17 are the most discriminative (literature)
    fraud_means[13] = -4.8   # V14
    fraud_means[16] = -5.2   # V17
    fraud_means[11] = -3.1   # V12
    fraud_means[9]  = -3.5   # V10
    fraud_means[3]  =  2.6   # V4

    pca_legit = make_pca(n_legit, legit_means)
    pca_fraud = make_pca(n_fraud, fraud_means)

    # Amount & Time
    amount_legit = np.clip(rng.lognormal(3.0, 1.5, n_legit), 0.01, 25_000)
    amount_fraud = np.clip(rng.lognormal(2.5, 1.8, n_fraud), 0.01, 2_500)
    time_all     = rng.uniform(0, 172_792, n_samples)


    # Assemble
    pca_cols = [f"V{i}" for i in range(1, n_pca_features + 1)]

    legit_df = pd.DataFrame(pca_legit, columns=pca_cols)
    legit_df["Amount"] = amount_legit
    legit_df[TARGET_COL] = 0

    fraud_df = pd.DataFrame(pca_fraud, columns=pca_cols)
    fraud_df["Amount"] = amount_fraud
    fraud_df[TARGET_COL] = 1

    df = pd.concat([legit_df, fraud_df], ignore_index=True)
    df.insert(0, "Time", time_all)

    # Shuffle
    df = df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
    log.info("Synthetic dataset created: %d rows.", len(df))
    return df


def _validate(df: pd.DataFrame) -> None:
    """Basic integrity checks."""
    assert TARGET_COL in df.columns, f"Missing target column '{TARGET_COL}'."
    missing = df.isnull().sum().sum()
    if missing:
        log.warning("Dataset contains %d missing values.", missing)
    else:
        log.info("No missing values found.")

    classes = df[TARGET_COL].unique()
    assert set(classes) == {0, 1}, f"Unexpected class values: {classes}"


def _log_summary(df: pd.DataFrame) -> None:
    n_total  = len(df)
    n_fraud  = df[TARGET_COL].sum()
    n_legit  = n_total - n_fraud
    rate     = 100 * n_fraud / n_total
    log.info(
        "Class distribution  |  total=%d  legit=%d  fraud=%d  fraud_rate=%.4f%%",
        n_total, n_legit, n_fraud, rate,
    )
