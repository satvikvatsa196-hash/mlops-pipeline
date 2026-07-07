#!/usr/bin/env python3
"""
Local Quickstart — No Docker Required
──────────────────────────────────────
Runs the full pipeline end-to-end using a local MLflow server.
Requires: mlflow, scikit-learn, pandas, fastapi, uvicorn

Usage:
    python run_local.py          # full pipeline + serve
    python run_local.py --train  # pipeline only (no API)
"""

import argparse
import os
import subprocess
import sys
import time
import threading
from pathlib import Path

ROOT = Path(__file__).parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

MLFLOW_PORT = 5000
API_PORT = 8000

os.environ.setdefault("MLFLOW_TRACKING_URI", f"http://localhost:{MLFLOW_PORT}")
os.environ.setdefault("DATA_RAW_PATH", str(ROOT / "data" / "raw"))
os.environ.setdefault("DATA_PROCESSED_PATH", str(ROOT / "data" / "processed"))
os.environ.setdefault("MODEL_NAME", "iris-classifier")
os.environ.setdefault("MODEL_STAGE", "Production")


def start_mlflow():
    """Start MLflow tracking server in background."""
    (ROOT / "mlflow_server").mkdir(exist_ok=True)
    cmd = [
        sys.executable, "-m", "mlflow", "server",
        "--backend-store-uri", f"sqlite:///{ROOT}/mlflow_server/mlflow.db",
        "--default-artifact-root", str(ROOT / "mlflow_server" / "artifacts"),
        "--host", "0.0.0.0",
        "--port", str(MLFLOW_PORT),
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"  MLflow PID {proc.pid} — waiting for startup...")
    time.sleep(5)
    return proc


def wait_for_service(url: str, name: str, timeout: int = 30):
    import urllib.request
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            urllib.request.urlopen(url, timeout=2)
            print(f"  ✅ {name} ready at {url}")
            return True
        except Exception:
            time.sleep(1)
    raise RuntimeError(f"{name} did not start within {timeout}s")


def run_pipeline():
    print("\n" + "═" * 55)
    print("  RUNNING ML PIPELINE")
    print("═" * 55)

    from src.ingestion.ingest import run as ingest
    from src.preprocessing.preprocess import run as preprocess
    from src.training.train import run as train

    print("\n▶  Step 1: Data Ingestion")
    ingest(source="sklearn")

    print("\n▶  Step 2: Preprocessing")
    preprocess()

    print("\n▶  Step 3: Training & MLflow Tracking")
    run_id = train()
    print(f"\n  Best run_id: {run_id}")
    return run_id


def start_api():
    cmd = [
        sys.executable, "-m", "uvicorn",
        "src.serving.app:app",
        "--host", "0.0.0.0",
        "--port", str(API_PORT),
        "--reload",
    ]
    return subprocess.Popen(cmd)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true", help="Run pipeline only, no API")
    args = parser.parse_args()

    print("\n🚀 MLOps Pipeline — Local Quickstart")
    print("─" * 55)

    # Start MLflow
    print("\n[1/3] Starting MLflow server...")
    mlflow_proc = start_mlflow()
    wait_for_service(f"http://localhost:{MLFLOW_PORT}/health", "MLflow")

    try:
        # Run pipeline
        print("\n[2/3] Running pipeline...")
        run_pipeline()

        if args.train:
            print(f"\n✅ Done! Open MLflow UI: http://localhost:{MLFLOW_PORT}")
            input("\nPress Enter to stop MLflow server...\n")
            return

        # Start API
        print("\n[3/3] Starting FastAPI server...")
        api_proc = start_api()
        wait_for_service(f"http://localhost:{API_PORT}/health", "FastAPI")

        print("\n" + "═" * 55)
        print("  ALL SERVICES RUNNING")
        print("═" * 55)
        print(f"  FastAPI docs:  http://localhost:{API_PORT}/docs")
        print(f"  MLflow UI:     http://localhost:{MLFLOW_PORT}")
        print(f"  Health check:  http://localhost:{API_PORT}/health")
        print("\n  Example prediction:")
        print('  curl -X POST http://localhost:8000/predict \\')
        print('    -H "Content-Type: application/json" \\')
        print('    -d \'{"sepal_length":5.1,"sepal_width":3.5,"petal_length":1.4,"petal_width":0.2}\'')
        print("\n  Press Ctrl+C to stop all services\n")

        api_proc.wait()

    except KeyboardInterrupt:
        print("\n\nShutting down...")
    finally:
        try:
            api_proc.terminate()
        except Exception:
            pass
        mlflow_proc.terminate()
        print("Stopped. Goodbye! 👋")


if __name__ == "__main__":
    main()
