"""Artifact loading and prediction.

This module contains the fix for the classic feature-mismatch bug. The model was
trained on a pandas DataFrame whose columns are, in order:

    ['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)']

At inference time we must hand the pipeline data in *that same order and shape*.
We do it by building a one-row DataFrame with the persisted ``feature_names`` as
columns, mapping each API field to its training column explicitly. Because we
build the frame from a name->value dict and then select ``feature_names``, the
column order is correct no matter how the JSON keys were ordered.

The buggy version of this file (see the ``buggy`` branch) instead passed a bare
``numpy`` array in a hardcoded order that did not match training, so the scaler
and classifier received features in the wrong slots and returned confident but
wrong predictions. The README walks through both.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from .schemas import IrisFeatures

ARTIFACT_PATH = Path(__file__).parent.parent / "models" / "iris_pipeline.joblib"

# Maps API request fields -> the exact column names the model was trained on.
# Keeping this mapping explicit is what prevents silent feature misalignment.
FIELD_TO_TRAINING_COLUMN = {
    "sepal_length_cm": "sepal length (cm)",
    "sepal_width_cm": "sepal width (cm)",
    "petal_length_cm": "petal length (cm)",
    "petal_width_cm": "petal width (cm)",
}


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

    def _to_frame(self, features: IrisFeatures) -> pd.DataFrame:
        """Build a one-row DataFrame in the model's training feature order.

        Selecting ``self.feature_names`` at the end guarantees the columns line
        up with training even if the mapping dict were reordered.
        """
        row = {
            training_col: getattr(features, field)
            for field, training_col in FIELD_TO_TRAINING_COLUMN.items()
        }
        return pd.DataFrame([row])[self.feature_names]

    def predict(self, features: IrisFeatures) -> dict[str, Any]:
        if not self.is_loaded:
            raise ModelNotLoadedError("Model artifact is not loaded.")

        X = self._to_frame(features)
        index = int(self._pipeline.predict(X)[0])
        proba = self._pipeline.predict_proba(X)[0]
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
