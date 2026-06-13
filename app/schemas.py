"""Pydantic request/response models for the prediction endpoint.

Field names are snake_case versions of the Iris feature columns. Using a typed
request model means malformed or out-of-range payloads are rejected by FastAPI
with a 422 before they ever reach the model.
"""
from __future__ import annotations

from pydantic import BaseModel, Field


class IrisFeatures(BaseModel):
    """One Iris flower measurement, in centimeters.

    All four measurements are required and must be positive. The example below
    is a textbook *setosa* sample and is what the API docs render in the
    "Try it out" panel.
    """

    sepal_length_cm: float = Field(..., gt=0, le=20, description="Sepal length in cm")
    sepal_width_cm: float = Field(..., gt=0, le=20, description="Sepal width in cm")
    petal_length_cm: float = Field(..., gt=0, le=20, description="Petal length in cm")
    petal_width_cm: float = Field(..., gt=0, le=20, description="Petal width in cm")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "sepal_length_cm": 5.1,
                    "sepal_width_cm": 3.5,
                    "petal_length_cm": 1.4,
                    "petal_width_cm": 0.2,
                }
            ]
        }
    }


class PredictionResponse(BaseModel):
    predicted_class: str = Field(..., description="Predicted Iris species")
    predicted_index: int = Field(..., description="Class index used by the model")
    probabilities: dict[str, float] = Field(
        ..., description="Per-class probability, keyed by species name"
    )


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    sklearn_version: str | None = None
