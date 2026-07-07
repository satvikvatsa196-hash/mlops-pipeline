"""
Training Module
───────────────
Trains a classifier, logs all params/metrics/artifacts to MLflow,
and registers the best model to the MLflow Model Registry.
"""

import logging
import os
from pathlib import Path
from typing import Dict, Any

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import cross_val_score

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

PROCESSED_DATA_PATH = Path(os.getenv("DATA_PROCESSED_PATH", "data/processed"))
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MODEL_NAME = os.getenv("MODEL_NAME", "iris-classifier")
EXPERIMENT_NAME = "iris-classification"


# ─── Model Candidates ─────────────────────────────────────────────────────────

MODEL_CONFIGS = [
    {
        "name": "random_forest",
        "model": RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42),
        "params": {"n_estimators": 100, "max_depth": 5},
    },
    {
        "name": "gradient_boosting",
        "model": GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, random_state=42),
        "params": {"n_estimators": 100, "learning_rate": 0.1},
    },
    {
        "name": "logistic_regression",
        "model": LogisticRegression(max_iter=500, C=1.0, random_state=42),
        "params": {"max_iter": 500, "C": 1.0},
    },
]


# ─── Metrics ──────────────────────────────────────────────────────────────────

def compute_metrics(y_true, y_pred) -> Dict[str, float]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "precision_macro": precision_score(y_true, y_pred, average="macro"),
        "recall_macro": recall_score(y_true, y_pred, average="macro"),
    }


# ─── Single Training Run ──────────────────────────────────────────────────────

def train_model(config: Dict, X_train, X_test, y_train, y_test) -> Dict[str, Any]:
    """Train one model, log to MLflow, return run info."""
    model = config["model"]
    run_name = config["name"]

    with mlflow.start_run(run_name=run_name) as run:
        # Log hyperparameters
        mlflow.log_params(config["params"])
        mlflow.log_param("model_type", run_name)
        mlflow.log_param("train_size", len(X_train))
        mlflow.log_param("test_size", len(X_test))
        mlflow.log_param("n_features", X_train.shape[1])

        # Train
        model.fit(X_train, y_train)

        # Cross-validation on train set
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy")
        mlflow.log_metric("cv_accuracy_mean", cv_scores.mean())
        mlflow.log_metric("cv_accuracy_std", cv_scores.std())

        # Test metrics
        y_pred = model.predict(X_test)
        metrics = compute_metrics(y_test, y_pred)
        mlflow.log_metrics(metrics)

        logger.info(
            f"[{run_name}] accuracy={metrics['accuracy']:.4f} "
            f"f1={metrics['f1_macro']:.4f} "
            f"cv={cv_scores.mean():.4f}±{cv_scores.std():.4f}"
        )

        # Log model to MLflow
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            registered_model_name=MODEL_NAME,
            input_example=X_test.iloc[:3],
        )

        # Log classification report as artifact
        report = classification_report(y_test, y_pred)
        report_path = Path("/tmp") / f"{run_name}_report.txt"
        report_path.write_text(report)
        mlflow.log_artifact(str(report_path), artifact_path="reports")

        return {
            "run_id": run.info.run_id,
            "model_name": run_name,
            "metrics": metrics,
            "cv_mean": cv_scores.mean(),
            "model": model,
        }


# ─── Model Registration ───────────────────────────────────────────────────────

def promote_best_model(best_run_id: str):
    """Transition the best run's model version to Production."""
    client = mlflow.tracking.MlflowClient()
    versions = client.get_latest_versions(MODEL_NAME, stages=["None"])
    if not versions:
        logger.warning("No model versions found to promote.")
        return

    # Find the version matching the best run
    for v in client.search_model_versions(f"name='{MODEL_NAME}'"):
        if v.run_id == best_run_id:
            client.transition_model_version_stage(
                name=MODEL_NAME,
                version=v.version,
                stage="Production",
            )
            logger.info(f"✅ Promoted model v{v.version} (run {best_run_id[:8]}) → Production")
            return

    logger.warning("Best run not matched; promoting latest version.")
    latest = versions[0]
    client.transition_model_version_stage(
        name=MODEL_NAME, version=latest.version, stage="Production"
    )


# ─── Entry Point ──────────────────────────────────────────────────────────────

def run() -> str:
    logger.info("=" * 50)
    logger.info("STEP 3: TRAINING & EXPERIMENT TRACKING")
    logger.info("=" * 50)

    # Setup MLflow
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    # Load processed data
    train_df = pd.read_csv(PROCESSED_DATA_PATH / "train.csv")
    test_df = pd.read_csv(PROCESSED_DATA_PATH / "test.csv")

    feature_cols = [c for c in train_df.columns if c != "target"]
    X_train = train_df[feature_cols]
    y_train = train_df["target"]
    X_test = test_df[feature_cols]
    y_test = test_df["target"]

    logger.info(f"Training with {len(X_train)} samples, {len(feature_cols)} features")

    # Train all candidates
    results = []
    for config in MODEL_CONFIGS:
        result = train_model(config, X_train, X_test, y_train, y_test)
        results.append(result)

    # Pick best by test accuracy
    best = max(results, key=lambda r: r["metrics"]["accuracy"])
    logger.info(
        f"\n🏆 Best model: {best['model_name']} "
        f"(accuracy={best['metrics']['accuracy']:.4f})"
    )

    # Promote to Production
    promote_best_model(best["run_id"])

    return best["run_id"]


if __name__ == "__main__":
    run()
