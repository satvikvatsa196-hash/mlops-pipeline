"""
API Schemas
───────────
Pydantic v2 request/response models for the prediction API.
"""

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field, field_validator


# ─── Request Models ───────────────────────────────────────────────────────────

class PredictRequest(BaseModel):
    """Single-sample or batch prediction request."""

    sepal_length: float = Field(..., gt=0, le=20, description="Sepal length in cm", example=5.1)
    sepal_width: float = Field(..., gt=0, le=20, description="Sepal width in cm", example=3.5)
    petal_length: float = Field(..., gt=0, le=20, description="Petal length in cm", example=1.4)
    petal_width: float = Field(..., gt=0, le=20, description="Petal width in cm", example=0.2)

    model_config = {
        "json_schema_extra": {
            "example": {
                "sepal_length": 5.1,
                "sepal_width": 3.5,
                "petal_length": 1.4,
                "petal_width": 0.2,
            }
        }
    }


class BatchPredictRequest(BaseModel):
    samples: List[PredictRequest] = Field(..., min_length=1, max_length=1000)

    model_config = {
        "json_schema_extra": {
            "example": {
                "samples": [
                    {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2},
                    {"sepal_length": 6.7, "sepal_width": 3.0, "petal_length": 5.2, "petal_width": 2.3},
                ]
            }
        }
    }


# ─── Response Models ──────────────────────────────────────────────────────────

CLASS_NAMES = {0: "setosa", 1: "versicolor", 2: "virginica"}


class PredictResponse(BaseModel):
    class_id: int
    class_name: str
    probabilities: Dict[str, float]
    model_version: Optional[str] = None


class BatchPredictResponse(BaseModel):
    predictions: List[PredictResponse]
    count: int


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: Optional[str] = None
    model_version: Optional[str] = None


class ModelInfoResponse(BaseModel):
    model_name: str
    model_version: Optional[str]
    stage: str
    run_id: Optional[str]
    metrics: Optional[Dict[str, Any]] = None


class PipelineRunResponse(BaseModel):
    status: str
    message: str
    run_id: Optional[str] = None
