"""
API Tests
─────────
Integration tests for FastAPI endpoints using TestClient.
These mock the model so no MLflow server is needed.
"""

import pytest
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))


@pytest.fixture
def mock_model():
    model = MagicMock()
    model.predict.return_value = np.array([0])
    model.predict_proba.return_value = np.array([[0.9, 0.07, 0.03]])
    return model


@pytest.fixture
def client(mock_model):
    """Create a TestClient with a pre-loaded mock model."""
    from fastapi.testclient import TestClient
    import src.serving.app as app_module

    app_module.state["model"] = mock_model
    app_module.state["model_loaded"] = True
    app_module.state["model_version"] = "1"
    app_module.state["scaler"] = None

    from src.serving.app import app
    return TestClient(app)


class TestHealthEndpoint:
    def test_health_ok(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["model_loaded"] is True


class TestPredictEndpoint:
    def test_predict_valid(self, client):
        payload = {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}
        resp = client.post("/predict", json=payload)
        assert resp.status_code == 200
        data = resp.json()
        assert "class_id" in data
        assert "class_name" in data
        assert "probabilities" in data
        assert data["class_name"] == "setosa"  # class 0

    def test_predict_invalid_negative(self, client):
        payload = {"sepal_length": -1.0, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}
        resp = client.post("/predict", json=payload)
        assert resp.status_code == 422

    def test_predict_missing_field(self, client):
        payload = {"sepal_length": 5.1, "sepal_width": 3.5}
        resp = client.post("/predict", json=payload)
        assert resp.status_code == 422


class TestBatchPredictEndpoint:
    def test_batch_predict(self, client):
        payload = {
            "samples": [
                {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2},
                {"sepal_length": 6.7, "sepal_width": 3.0, "petal_length": 5.2, "petal_width": 2.3},
            ]
        }
        resp = client.post("/predict/batch", json=payload)
        assert resp.status_code == 200
        data = resp.json()
        assert data["count"] == 2
        assert len(data["predictions"]) == 2
