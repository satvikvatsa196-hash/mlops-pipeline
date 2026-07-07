"""
Pipeline Runner
───────────────
Orchestrates the full ML pipeline:
  1. Data Ingestion
  2. Preprocessing
  3. Model Training & Registration
"""

import logging
import sys
import time
import os
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("pipeline")

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ingestion.ingest import run as ingest
from src.preprocessing.preprocess import run as preprocess
from src.training.train import run as train


def wait_for_mlflow(uri: str, retries: int = 10, delay: int = 5):
    """Poll MLflow until it's reachable."""
    import requests

    for i in range(retries):
        try:
            r = requests.get(f"{uri}/health", timeout=5)
            if r.status_code == 200:
                logger.info(f"✅ MLflow is ready at {uri}")
                return True
        except Exception:
            pass
        logger.info(f"Waiting for MLflow... ({i+1}/{retries})")
        time.sleep(delay)
    raise RuntimeError(f"MLflow at {uri} did not become ready in time.")


def run_pipeline():
    logger.info("╔══════════════════════════════════════════════════╗")
    logger.info("║          END-TO-END ML PIPELINE START            ║")
    logger.info("╚══════════════════════════════════════════════════╝")
    start = time.time()

    mlflow_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    wait_for_mlflow(mlflow_uri)

    steps = [
        ("Data Ingestion", ingest, {"source": "sklearn"}),
        ("Preprocessing", preprocess, {}),
        ("Training", train, {}),
    ]

    for step_name, fn, kwargs in steps:
        step_start = time.time()
        logger.info(f"\n{'─'*50}")
        logger.info(f"▶  {step_name}")
        logger.info(f"{'─'*50}")
        try:
            result = fn(**kwargs)
            elapsed = time.time() - step_start
            logger.info(f"✅ {step_name} complete in {elapsed:.1f}s → {result}")
        except Exception as e:
            logger.error(f"❌ {step_name} FAILED: {e}", exc_info=True)
            sys.exit(1)

    total = time.time() - start
    logger.info(f"\n{'═'*50}")
    logger.info(f"🎉 PIPELINE COMPLETE in {total:.1f}s")
    logger.info(f"{'═'*50}")
    logger.info(f"   MLflow UI:  {mlflow_uri}")
    logger.info(f"   API Docs:   http://localhost:8000/docs")


if __name__ == "__main__":
    run_pipeline()
