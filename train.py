"""Train an Iris classifier and serialize the full preprocessing + model pipeline.

The key detail for serving: we persist the *entire* scikit-learn Pipeline
(scaler + classifier) as one artifact, along with the exact feature order the
model was trained on. Saving the column order next to the model is what lets the
prediction service rebuild inputs in the right shape — see app/model.py and the
README section on the feature-mismatch failure mode.

Run once before starting the API:

    python train.py
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import sklearn
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ARTIFACT_DIR = Path(__file__).parent / "models"
ARTIFACT_PATH = ARTIFACT_DIR / "iris_pipeline.joblib"


def train() -> None:
    bunch = load_iris(as_frame=True)
    X = bunch.data  # DataFrame with named columns
    y = bunch.target

    feature_names = list(X.columns)
    target_names = list(bunch.target_names)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )
    pipeline.fit(X_train, y_train)

    accuracy = pipeline.score(X_test, y_test)
    print(f"Hold-out accuracy: {accuracy:.3f}")

    # Persist the pipeline together with the metadata the API needs to
    # reconstruct inputs identically to training time.
    artifact = {
        "pipeline": pipeline,
        "feature_names": feature_names,
        "target_names": target_names,
        "sklearn_version": sklearn.__version__,
    }

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, ARTIFACT_PATH)
    print(f"Saved artifact -> {ARTIFACT_PATH}")

    # A human-readable sidecar so you can inspect the contract without
    # unpickling the model.
    (ARTIFACT_DIR / "metadata.json").write_text(
        json.dumps(
            {
                "feature_names": feature_names,
                "target_names": target_names,
                "sklearn_version": sklearn.__version__,
                "holdout_accuracy": round(float(accuracy), 4),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    train()
