"""
FastAPI Model Serving
─────────────────────
Loads the Production model from MLflow Registry and exposes
prediction, health, model-info, and pipeline-trigger endpoints.
"""

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import joblib
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.serving.schemas import (
    PredictRequest,
    PredictResponse,
    BatchPredictRequest,
    BatchPredictResponse,
    HealthResponse,
    ModelInfoResponse,
    PipelineRunResponse,
    CLASS_NAMES,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MODEL_NAME = os.getenv("MODEL_NAME", "iris-classifier")
MODEL_STAGE = os.getenv("MODEL_STAGE", "Production")
PROCESSED_DATA_PATH = Path(os.getenv("DATA_PROCESSED_PATH", "data/processed"))

# ─── Global State ─────────────────────────────────────────────────────────────

state = {
    "model": None,
    "scaler": None,
    "model_version": None,
    "run_id": None,
    "model_loaded": False,
}


# ─── Model Loading ────────────────────────────────────────────────────────────

def load_model():
    """Load Production model from MLflow Registry."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    model_uri = f"models:/{MODEL_NAME}/{MODEL_STAGE}"
    logger.info(f"Loading model from: {model_uri}")

    try:
        model = mlflow.sklearn.load_model(model_uri)
        state["model"] = model
        state["model_loaded"] = True

        # Fetch version metadata
        client = mlflow.tracking.MlflowClient()
        versions = client.get_latest_versions(MODEL_NAME, stages=[MODEL_STAGE])
        if versions:
            v = versions[0]
            state["model_version"] = v.version
            state["run_id"] = v.run_id
            logger.info(f"✅ Loaded model v{v.version} (run {v.run_id[:8]})")

    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        state["model_loaded"] = False

    # Load scaler if available
    scaler_path = PROCESSED_DATA_PATH / "scaler.pkl"
    if scaler_path.exists():
        state["scaler"] = joblib.load(scaler_path)
        logger.info("✅ Scaler loaded")


# ─── Feature Engineering (must mirror preprocess.py) ─────────────────────────

def prepare_features(req: PredictRequest) -> pd.DataFrame:
    row = {
        "sepal_length": req.sepal_length,
        "sepal_width": req.sepal_width,
        "petal_length": req.petal_length,
        "petal_width": req.petal_width,
    }
    df = pd.DataFrame([row])
    df["sepal_area"] = df["sepal_length"] * df["sepal_width"]
    df["petal_area"] = df["petal_length"] * df["petal_width"]
    df["petal_sepal_ratio"] = df["petal_area"] / (df["sepal_area"] + 1e-8)

    if state["scaler"] is not None:
        df = pd.DataFrame(
            state["scaler"].transform(df), columns=df.columns
        )
    return df


# ─── Lifespan ─────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("🚀 Starting ML API — loading model...")
    load_model()
    yield
    logger.info("Shutting down ML API")


# ─── App ──────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="MLOps Prediction API",
    description="Production ML model serving via FastAPI + MLflow",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["System"])
def health():
    """Liveness + readiness probe."""
    return HealthResponse(
        status="ok" if state["model_loaded"] else "degraded",
        model_loaded=state["model_loaded"],
        model_name=MODEL_NAME,
        model_version=str(state["model_version"]) if state["model_version"] else None,
    )


@app.get("/model/info", response_model=ModelInfoResponse, tags=["System"])
def model_info():
    """Return metadata about the currently loaded model."""
    if not state["model_loaded"]:
        raise HTTPException(status_code=503, detail="Model not loaded")

    metrics = {}
    if state["run_id"]:
        try:
            client = mlflow.tracking.MlflowClient()
            run = client.get_run(state["run_id"])
            metrics = run.data.metrics
        except Exception:
            pass

    return ModelInfoResponse(
        model_name=MODEL_NAME,
        model_version=str(state["model_version"]),
        stage=MODEL_STAGE,
        run_id=state["run_id"],
        metrics=metrics,
    )


@app.post("/predict", response_model=PredictResponse, tags=["Inference"])
def predict(req: PredictRequest):
    """Single-sample prediction endpoint."""
    if not state["model_loaded"]:
        raise HTTPException(status_code=503, detail="Model not loaded. Try again shortly.")

    X = prepare_features(req)
    model = state["model"]

    class_id = int(model.predict(X)[0])
    proba = model.predict_proba(X)[0]
    probabilities = {CLASS_NAMES[i]: round(float(p), 4) for i, p in enumerate(proba)}

    return PredictResponse(
        class_id=class_id,
        class_name=CLASS_NAMES[class_id],
        probabilities=probabilities,
        model_version=str(state["model_version"]),
    )


@app.post("/predict/batch", response_model=BatchPredictResponse, tags=["Inference"])
def predict_batch(req: BatchPredictRequest):
    """Batch prediction endpoint (up to 1000 samples)."""
    if not state["model_loaded"]:
        raise HTTPException(status_code=503, detail="Model not loaded")

    predictions = []
    for sample in req.samples:
        X = prepare_features(sample)
        class_id = int(state["model"].predict(X)[0])
        proba = state["model"].predict_proba(X)[0]
        probabilities = {CLASS_NAMES[i]: round(float(p), 4) for i, p in enumerate(proba)}
        predictions.append(
            PredictResponse(
                class_id=class_id,
                class_name=CLASS_NAMES[class_id],
                probabilities=probabilities,
                model_version=str(state["model_version"]),
            )
        )

    return BatchPredictResponse(predictions=predictions, count=len(predictions))


@app.post("/pipeline/run", response_model=PipelineRunResponse, tags=["Pipeline"])
def trigger_pipeline(background_tasks: BackgroundTasks):
    """
    Trigger a full pipeline re-run (ingest → preprocess → train).
    Runs in the background; call /model/info to see when new model is live.
    """

    def run_pipeline():
        try:
            from src.ingestion.ingest import run as ingest
            from src.preprocessing.preprocess import run as preprocess
            from src.training.train import run as train

            logger.info("🔄 Background pipeline triggered")
            ingest()
            preprocess()
            run_id = train()
            logger.info(f"Pipeline complete. New run_id: {run_id}")
            load_model()  # hot-reload best model
        except Exception as e:
            logger.error(f"Pipeline failed: {e}")

    background_tasks.add_task(run_pipeline)
    return PipelineRunResponse(
        status="accepted",
        message="Pipeline running in background. Model will reload on completion.",
    )


@app.post("/model/reload", tags=["System"])
def reload_model():
    """Force-reload the Production model from MLflow Registry."""
    load_model()
    return {"status": "ok", "model_version": state["model_version"], "loaded": state["model_loaded"]}
