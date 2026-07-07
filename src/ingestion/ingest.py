"""
Data Ingestion Module
─────────────────────
Fetches raw data from a source (CSV, database, API, etc.),
validates its schema, and saves it to the raw data directory.
"""

import logging
import os
from pathlib import Path
from datetime import datetime
from typing import Optional

import pandas as pd
from sklearn.datasets import load_iris

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

RAW_DATA_PATH = Path(os.getenv("DATA_RAW_PATH", "data/raw"))


# ─── Schema Definition ────────────────────────────────────────────────────────

EXPECTED_COLUMNS = {
    "sepal_length": float,
    "sepal_width": float,
    "petal_length": float,
    "petal_width": float,
    "target": int,
}


# ─── Ingestion ────────────────────────────────────────────────────────────────

def fetch_data(source: str = "sklearn") -> pd.DataFrame:
    """
    Fetch raw data from the specified source.
    Supported sources: 'sklearn' (demo), 'csv:<path>', 'url:<endpoint>'
    """
    logger.info(f"Fetching data from source: {source}")

    if source == "sklearn":
        iris = load_iris(as_frame=True)
        df = iris.frame.copy()
        df.columns = [c.replace(" (cm)", "").replace(" ", "_") for c in df.columns]
        logger.info(f"Loaded iris dataset: {df.shape[0]} rows, {df.shape[1]} columns")
        return df

    elif source.startswith("csv:"):
        path = source.split("csv:", 1)[1]
        df = pd.read_csv(path)
        logger.info(f"Loaded CSV from {path}: {df.shape}")
        return df

    elif source.startswith("url:"):
        url = source.split("url:", 1)[1]
        df = pd.read_csv(url)
        logger.info(f"Fetched URL {url}: {df.shape}")
        return df

    else:
        raise ValueError(f"Unknown source: {source!r}. Use 'sklearn', 'csv:<path>', or 'url:<url>'")


def validate_schema(df: pd.DataFrame) -> bool:
    """Validate that the dataframe matches the expected schema."""
    missing = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    for col, dtype in EXPECTED_COLUMNS.items():
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise TypeError(f"Column '{col}' expected numeric, got {df[col].dtype}")

    null_counts = df[list(EXPECTED_COLUMNS)].isnull().sum()
    if null_counts.any():
        logger.warning(f"Null values detected:\n{null_counts[null_counts > 0]}")

    logger.info("✅ Schema validation passed")
    return True


def save_raw(df: pd.DataFrame, filename: Optional[str] = None) -> Path:
    """Save the raw dataframe with a timestamp suffix."""
    RAW_DATA_PATH.mkdir(parents=True, exist_ok=True)
    if filename is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"raw_data_{ts}.csv"
    out_path = RAW_DATA_PATH / filename
    df.to_csv(out_path, index=False)
    logger.info(f"Raw data saved → {out_path}")
    return out_path


# ─── Entry Point ──────────────────────────────────────────────────────────────

def run(source: str = "sklearn") -> Path:
    logger.info("=" * 50)
    logger.info("STEP 1: DATA INGESTION")
    logger.info("=" * 50)

    df = fetch_data(source)
    validate_schema(df)
    path = save_raw(df)

    logger.info(f"Ingestion complete. Rows: {len(df)}, Cols: {len(df.columns)}")
    return path


if __name__ == "__main__":
    run()
