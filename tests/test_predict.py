"""Endpoint tests for the prediction API.

These tests train the model on the fly (via a session fixture) so the suite is
self-contained: `pytest` works on a fresh clone without a manual train step.
The payloads are real, well-separated Iris samples, so the assertions on the
predicted species are stable.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).parent.parent


@pytest.fixture(scope="session", autouse=True)
def trained_artifact() -> None:
    """Ensure the model artifact exists before the app loads it."""
    artifact = ROOT / "models" / "iris_pipeline.joblib"
    if not artifact.exists():
        subprocess.run([sys.executable, "train.py"], cwd=ROOT, check=True)


@pytest.fixture()
def client() -> TestClient:
    # Imported here so the artifact fixture runs first.
    from app.main import app

    with TestClient(app) as test_client:
        yield test_client


# (payload, expected species) — three clearly separated samples, one per class.
SAMPLES = [
    (
        {
            "sepal_length_cm": 5.1,
            "sepal_width_cm": 3.5,
            "petal_length_cm": 1.4,
            "petal_width_cm": 0.2,
        },
        "setosa",
    ),
    (
        {
            "sepal_length_cm": 6.0,
            "sepal_width_cm": 2.7,
            "petal_length_cm": 4.2,
            "petal_width_cm": 1.3,
        },
        "versicolor",
    ),
    (
        {
            "sepal_length_cm": 6.9,
            "sepal_width_cm": 3.1,
            "petal_length_cm": 5.4,
            "petal_width_cm": 2.1,
        },
        "virginica",
    ),
]


def test_health(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


@pytest.mark.parametrize("payload,expected", SAMPLES)
def test_predict_known_samples(client: TestClient, payload: dict, expected: str) -> None:
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["predicted_class"] == expected
    # Probabilities form a valid distribution over the three classes.
    assert set(body["probabilities"]) == {"setosa", "versicolor", "virginica"}
    # Probabilities are rounded to 4 dp, so allow a small tolerance.
    assert abs(sum(body["probabilities"].values()) - 1.0) < 1e-3
    # The model should be confident on these well-separated samples.
    assert body["probabilities"][expected] > 0.5


def test_predict_rejects_negative_values(client: TestClient) -> None:
    bad = {
        "sepal_length_cm": -1.0,
        "sepal_width_cm": 3.5,
        "petal_length_cm": 1.4,
        "petal_width_cm": 0.2,
    }
    resp = client.post("/predict", json=bad)
    assert resp.status_code == 422  # rejected by Pydantic validation


def test_predict_rejects_missing_field(client: TestClient) -> None:
    incomplete = {"sepal_length_cm": 5.1, "sepal_width_cm": 3.5}
    resp = client.post("/predict", json=incomplete)
    assert resp.status_code == 422


def test_field_order_does_not_change_prediction(client: TestClient) -> None:
    """Regression test for the feature-mismatch bug.

    JSON object key order must not affect the result: the service maps fields to
    named training columns, so a reordered payload predicts identically.
    """
    payload, expected = SAMPLES[2]
    reordered = {
        "petal_width_cm": payload["petal_width_cm"],
        "petal_length_cm": payload["petal_length_cm"],
        "sepal_width_cm": payload["sepal_width_cm"],
        "sepal_length_cm": payload["sepal_length_cm"],
    }
    resp = client.post("/predict", json=reordered)
    assert resp.status_code == 200
    assert resp.json()["predicted_class"] == expected
