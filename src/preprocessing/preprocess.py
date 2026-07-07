"""
Preprocessing Module
────────────────────
Cleans raw data, applies feature engineering,
encodes targets, and splits into train/test sets.
"""

import logging
import os
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

RAW_DATA_PATH = Path(os.getenv("DATA_RAW_PATH", "data/raw"))
PROCESSED_DATA_PATH = Path(os.getenv("DATA_PROCESSED_PATH", "data/processed"))

FEATURE_COLS = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
TARGET_COL = "target"
TEST_SIZE = 0.2
RANDOM_STATE = 42


# ─── Cleaning ─────────────────────────────────────────────────────────────────

def load_latest_raw() -> pd.DataFrame:
    """Load the most recently ingested raw CSV."""
    files = sorted(RAW_DATA_PATH.glob("raw_data_*.csv"))
    if not files:
        raise FileNotFoundError(f"No raw data files found in {RAW_DATA_PATH}")
    latest = files[-1]
    logger.info(f"Loading raw file: {latest}")
    return pd.read_csv(latest)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicates, fill/drop nulls, clip outliers."""
    original_len = len(df)
    df = df.drop_duplicates()
    df = df.dropna(subset=FEATURE_COLS + [TARGET_COL])

    # Clip outliers at 1st/99th percentile per feature
    for col in FEATURE_COLS:
        lo, hi = df[col].quantile(0.01), df[col].quantile(0.99)
        df[col] = df[col].clip(lo, hi)

    logger.info(f"Cleaning: {original_len} → {len(df)} rows (dropped {original_len - len(df)})")
    return df.reset_index(drop=True)


# ─── Feature Engineering ──────────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived features."""
    df = df.copy()
    df["sepal_area"] = df["sepal_length"] * df["sepal_width"]
    df["petal_area"] = df["petal_length"] * df["petal_width"]
    df["petal_sepal_ratio"] = df["petal_area"] / (df["sepal_area"] + 1e-8)
    logger.info(f"Feature engineering done. Columns: {list(df.columns)}")
    return df


# ─── Splitting & Scaling ──────────────────────────────────────────────────────

def split_and_scale(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Train/test split + StandardScaler fit on train only."""
    feature_cols = FEATURE_COLS + ["sepal_area", "petal_area", "petal_sepal_ratio"]

    X = df[feature_cols]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train), columns=feature_cols, index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test), columns=feature_cols, index=X_test.index
    )

    logger.info(f"Train: {len(X_train_scaled)}, Test: {len(X_test_scaled)}")
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


# ─── Save Artifacts ───────────────────────────────────────────────────────────

def save_processed(
    X_train, X_test, y_train, y_test, scaler
) -> Path:
    PROCESSED_DATA_PATH.mkdir(parents=True, exist_ok=True)

    X_train.assign(target=y_train.values).to_csv(
        PROCESSED_DATA_PATH / "train.csv", index=False
    )
    X_test.assign(target=y_test.values).to_csv(
        PROCESSED_DATA_PATH / "test.csv", index=False
    )
    scaler_path = PROCESSED_DATA_PATH / "scaler.pkl"
    joblib.dump(scaler, scaler_path)

    logger.info(f"Saved train/test CSVs and scaler → {PROCESSED_DATA_PATH}")
    return PROCESSED_DATA_PATH


# ─── Entry Point ──────────────────────────────────────────────────────────────

def run() -> Path:
    logger.info("=" * 50)
    logger.info("STEP 2: PREPROCESSING")
    logger.info("=" * 50)

    df = load_latest_raw()
    df = clean(df)
    df = engineer_features(df)
    X_train, X_test, y_train, y_test, scaler = split_and_scale(df)
    out = save_processed(X_train, X_test, y_train, y_test, scaler)

    logger.info("Preprocessing complete ✅")
    return out


if __name__ == "__main__":
    run()
