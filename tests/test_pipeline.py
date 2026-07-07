"""
Pipeline Tests
──────────────
Unit tests for ingestion, preprocessing, and training modules.
Run with: pytest tests/ -v
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))


# ─── Ingestion Tests ──────────────────────────────────────────────────────────

class TestIngestion:
    def test_fetch_sklearn(self):
        from src.ingestion.ingest import fetch_data
        df = fetch_data("sklearn")
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 150
        assert "target" in df.columns

    def test_validate_schema_passes(self):
        from src.ingestion.ingest import validate_schema, fetch_data
        df = fetch_data("sklearn")
        assert validate_schema(df) is True

    def test_validate_schema_fails_missing_col(self):
        from src.ingestion.ingest import validate_schema
        df = pd.DataFrame({"sepal_length": [1.0], "target": [0]})  # missing cols
        with pytest.raises(ValueError):
            validate_schema(df)

    def test_invalid_source_raises(self):
        from src.ingestion.ingest import fetch_data
        with pytest.raises(ValueError):
            fetch_data("unknown_source")


# ─── Preprocessing Tests ──────────────────────────────────────────────────────

class TestPreprocessing:
    @pytest.fixture
    def raw_df(self):
        from src.ingestion.ingest import fetch_data
        return fetch_data("sklearn")

    def test_clean_removes_duplicates(self, raw_df):
        from src.preprocessing.preprocess import clean
        df_duped = pd.concat([raw_df, raw_df.iloc[:5]])
        cleaned = clean(df_duped)
        assert len(cleaned) == len(raw_df)

    def test_engineer_features_adds_cols(self, raw_df):
        from src.preprocessing.preprocess import engineer_features, clean
        df = clean(raw_df)
        df_eng = engineer_features(df)
        assert "sepal_area" in df_eng.columns
        assert "petal_area" in df_eng.columns
        assert "petal_sepal_ratio" in df_eng.columns

    def test_split_and_scale_shapes(self, raw_df):
        from src.preprocessing.preprocess import clean, engineer_features, split_and_scale
        df = engineer_features(clean(raw_df))
        X_train, X_test, y_train, y_test, scaler = split_and_scale(df)
        assert len(X_train) + len(X_test) == len(df)
        assert X_train.shape[1] == X_test.shape[1]

    def test_scaler_is_fitted(self, raw_df):
        from src.preprocessing.preprocess import clean, engineer_features, split_and_scale
        from sklearn.preprocessing import StandardScaler
        df = engineer_features(clean(raw_df))
        _, _, _, _, scaler = split_and_scale(df)
        assert hasattr(scaler, "mean_")


# ─── Training Tests ───────────────────────────────────────────────────────────

class TestTraining:
    @pytest.fixture
    def datasets(self):
        from src.ingestion.ingest import fetch_data
        from src.preprocessing.preprocess import clean, engineer_features, split_and_scale
        df = engineer_features(clean(fetch_data("sklearn")))
        return split_and_scale(df)

    def test_compute_metrics(self):
        from src.training.train import compute_metrics
        y_true = [0, 1, 2, 0, 1]
        y_pred = [0, 1, 2, 0, 2]
        m = compute_metrics(y_true, y_pred)
        assert "accuracy" in m
        assert 0 <= m["accuracy"] <= 1

    def test_model_config_structure(self):
        from src.training.train import MODEL_CONFIGS
        for cfg in MODEL_CONFIGS:
            assert "name" in cfg
            assert "model" in cfg
            assert "params" in cfg
            assert hasattr(cfg["model"], "fit")


# ─── Schema Tests ─────────────────────────────────────────────────────────────

class TestSchemas:
    def test_predict_request_valid(self):
        from src.serving.schemas import PredictRequest
        req = PredictRequest(sepal_length=5.1, sepal_width=3.5, petal_length=1.4, petal_width=0.2)
        assert req.sepal_length == 5.1

    def test_predict_request_invalid(self):
        from src.serving.schemas import PredictRequest
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            PredictRequest(sepal_length=-1, sepal_width=3.5, petal_length=1.4, petal_width=0.2)

    def test_batch_request(self):
        from src.serving.schemas import BatchPredictRequest, PredictRequest
        req = BatchPredictRequest(samples=[
            PredictRequest(sepal_length=5.1, sepal_width=3.5, petal_length=1.4, petal_width=0.2)
        ])
        assert len(req.samples) == 1
