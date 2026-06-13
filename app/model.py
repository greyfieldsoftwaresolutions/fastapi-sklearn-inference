"""Artifact loading and prediction.

Loads the serialized StandardScaler + LogisticRegression pipeline and runs
predictions for the API.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np

from .schemas import IrisFeatures

ARTIFACT_PATH = Path(__file__).parent.parent / "models" / "iris_pipeline.joblib"


class ModelNotLoadedError(RuntimeError):
    """Raised when a prediction is attempted but no artifact is loaded."""


class IrisModel:
    """Wraps the serialized pipeline and exposes a typed ``predict`` method."""

    def __init__(self) -> None:
        self._pipeline: Any = None
        self.feature_names: list[str] = []
        self.target_names: list[str] = []
        self.sklearn_version: str | None = None

    @property
    def is_loaded(self) -> bool:
        return self._pipeline is not None

    def load(self, path: Path = ARTIFACT_PATH) -> None:
        if not path.exists():
            raise FileNotFoundError(
                f"Model artifact not found at {path}. Run `python train.py` first."
            )
        artifact = joblib.load(path)
        self._pipeline = artifact["pipeline"]
        self.feature_names = artifact["feature_names"]
        self.target_names = artifact["target_names"]
        self.sklearn_version = artifact.get("sklearn_version")

    def predict(self, features: IrisFeatures) -> dict[str, Any]:
        if not self.is_loaded:
            raise ModelNotLoadedError("Model artifact is not loaded.")

        # Build the feature vector from the request and hand it to the pipeline.
        x = np.array(
            [
                [
                    features.petal_length_cm,
                    features.petal_width_cm,
                    features.sepal_length_cm,
                    features.sepal_width_cm,
                ]
            ]
        )
        index = int(self._pipeline.predict(x)[0])
        proba = self._pipeline.predict_proba(x)[0]
        probabilities = {
            name: round(float(p), 4)
            for name, p in zip(self.target_names, proba)
        }
        return {
            "predicted_class": self.target_names[index],
            "predicted_index": index,
            "probabilities": probabilities,
        }


# Module-level singleton, loaded on application startup.
model = IrisModel()
