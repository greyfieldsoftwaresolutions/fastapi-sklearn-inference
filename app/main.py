"""FastAPI application exposing the Iris model behind a /predict endpoint."""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from .model import ModelNotLoadedError, model
from .schemas import HealthResponse, IrisFeatures, PredictionResponse


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the artifact once at startup rather than per-request. If the artifact
    # is missing we don't crash the whole app — /health will report it and
    # /predict will return a clear 503.
    try:
        model.load()
    except FileNotFoundError as exc:
        print(f"WARNING: {exc}")
    yield


app = FastAPI(
    title="Iris Inference API",
    version="1.0.0",
    description=(
        "A minimal scikit-learn inference service. Loads a serialized "
        "StandardScaler + LogisticRegression pipeline and serves predictions "
        "over JSON."
    ),
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        model_loaded=model.is_loaded,
        sklearn_version=model.sklearn_version,
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(features: IrisFeatures) -> PredictionResponse:
    try:
        result = model.predict(features)
    except ModelNotLoadedError:
        raise HTTPException(
            status_code=503,
            detail="Model artifact not loaded. Run `python train.py` and restart.",
        )
    return PredictionResponse(**result)
