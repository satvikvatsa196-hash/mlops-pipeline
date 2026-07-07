# End-to-End MLOps Pipeline

A production-ready ML pipeline that covers data ingestion, preprocessing, model training, MLflow experiment tracking, model registry promotion, and FastAPI deployment.

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        A[Raw Data Source] -->|fetch| B[Ingestion Service]
    end

    subgraph Processing
        B --> C[Preprocessing Service]
        C --> D[Processed Data]
    end

    subgraph Training
        D --> E[Training Service]
        E --> F[MLflow Tracking Server]
        F --> G[Model Registry]
    end

    subgraph Serving
        G --> H[FastAPI Model API]
        H --> I[Client / Consumer]
    end

    style A fill:#f9f,stroke:#333,stroke-width:1px
    style B fill:#bbf,stroke:#333,stroke-width:1px
    style C fill:#bbf,stroke:#333,stroke-width:1px
    style D fill:#efe,stroke:#333,stroke-width:1px
    style E fill:#fbf,stroke:#333,stroke-width:1px
    style F fill:#ffd,stroke:#333,stroke-width:1px
    style G fill:#ffd,stroke:#333,stroke-width:1px
    style H fill:#bfb,stroke:#333,stroke-width:1px
    style I fill:#fff,stroke:#333,stroke-width:1px
```

## Workflow Diagrams

### Pipeline Execution Flow

```mermaid
sequenceDiagram
    participant Dev as Developer / Orchestrator
    participant Ingest as Ingestion
    participant Prep as Preprocessing
    participant Train as Training
    participant MLflow as MLflow

    Dev->>Ingest: run ingest(source="sklearn")
    Ingest-->>Dev: raw CSV saved to data/raw
    Dev->>Prep: run preprocess()
    Prep-->>Dev: processed train/test + scaler saved to data/processed
    Dev->>Train: run train()
    Train->>MLflow: log params, metrics, artifacts
    Train->>MLflow: register & promote best model
    MLflow-->>Dev: model version in Production
```

### Inference Request Flow

```mermaid
sequenceDiagram
    participant Client as Client
    participant API as FastAPI
    participant Model as MLflow Model Registry

    Client->>API: POST /predict
    API->>Model: load Production model
    API->>API: prepare_features(req)
    API->>Model: predict(X)
    API-->>Client: prediction response
```

## Stack
- **FastAPI** — model serving + REST API
- **MLflow** — experiment tracking + model registry
- **Docker** — service orchestration
- **scikit-learn** — model training / candidates
- **pandas / numpy** — data processing

## Quick Start

### Docker Compose

```bash
cd MLOps_project
docker compose up --build
```

Then open:

- FastAPI docs: `http://localhost:8000/docs`
- MLflow UI: `http://localhost:5000`

### Local Python Quickstart

```bash
python run_local.py --train
```

This starts a local MLflow server, runs ingestion/preprocessing/training, and then optionally starts the API with `python run_local.py`.

## Pipeline Steps

| Step | Script | Description |
|------|--------|-------------|
| Ingest | `src/ingestion/ingest.py` | Load raw Iris data, validate schema, save raw CSV |
| Preprocess | `src/preprocessing/preprocess.py` | Clean data, engineer features, scale, split train/test |
| Train | `src/training/train.py` | Train candidate models, log to MLflow, promote best model |
| Serve | `src/serving/app.py` | Load Production model from MLflow and expose prediction API |

## API Endpoints

- `GET /health` — health and readiness information
- `GET /model/info` — current model metadata
- `POST /predict` — single-sample inference
- `POST /predict/batch` — batch inference
- `POST /pipeline/run` — trigger background pipeline rerun

## Project Structure

```text
MLOps_project/
├── docker-compose.yml
├── docker/
│   ├── Dockerfile.api
│   ├── Dockerfile.pipeline
│   └── Dockerfile.mlflow
├── mlflow_server/
│   ├── artifacts/
│   └── mlflow.db
├── data/
│   ├── processed/
│   └── raw/
├── requirements.api.txt
├── requirements.pipeline.txt
├── run_local.py
├── src/
│   ├── ingestion/ingest.py
│   ├── preprocessing/preprocess.py
│   ├── training/train.py
│   └── serving/
│       ├── app.py
│       └── schemas.py
└── tests/
    ├── test_api.py
    └── test_pipeline.py
```
