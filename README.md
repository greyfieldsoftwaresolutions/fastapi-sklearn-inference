# FastAPI scikit-learn Inference Service

A small, production-shaped inference API: train a scikit-learn pipeline, persist
it with `joblib`, and serve predictions over a typed FastAPI `/predict` endpoint.

The repository also documents — and fixes — the single most common bug when
moving a scikit-learn model into a web service: **feature mismatch between
training and inference.** The bug lives on the [`buggy`](../../tree/buggy) branch;
`main` contains the fix.

## Why this exists

A model that scores well in a notebook can return confident, wrong answers in
production if the serving code feeds it features in a different order or shape
than it was trained on. scikit-learn often won't error — it just silently
misaligns the columns. This repo shows the failure and the fix side by side, and
wraps the model in the kind of API you'd actually deploy: input validation,
a health check, and tests.

## What it does

- Trains a `StandardScaler` + `LogisticRegression` pipeline on the Iris dataset.
- Serializes the **whole pipeline** (scaler and model together) to a single
  `joblib` artifact, alongside the exact feature order used in training.
- Serves `/predict` with a Pydantic request model that validates and rejects
  bad input before it reaches the model.
- Exposes `/health` so you can confirm the artifact loaded.
- Ships a `pytest` suite that trains the model and exercises the endpoint.

## Project layout

```
fastapi-sklearn-inference/
├── train.py              # trains the pipeline, writes models/iris_pipeline.joblib
├── app/
│   ├── main.py           # FastAPI app: /predict and /health
│   ├── model.py          # artifact loading + the feature-order fix
│   └── schemas.py        # Pydantic request/response models
├── tests/
│   └── test_predict.py   # endpoint tests, incl. a feature-order regression test
├── models/               # generated artifact (gitignored)
└── requirements.txt
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

**1. Train the model** (writes `models/iris_pipeline.joblib`):

```bash
python train.py
# Hold-out accuracy: 0.933
# Saved artifact -> .../models/iris_pipeline.joblib
```

**2. Start the API:**

```bash
uvicorn app.main:app --reload
```

Interactive docs are then at `http://127.0.0.1:8000/docs`.

**3. Make a prediction:**

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"sepal_length_cm": 6.9, "sepal_width_cm": 3.1, "petal_length_cm": 5.4, "petal_width_cm": 2.1}'
```

Response:

```json
{
  "predicted_class": "virginica",
  "predicted_index": 2,
  "probabilities": {
    "setosa": 0.0001,
    "versicolor": 0.0825,
    "virginica": 0.9173
  }
}
```

Health check:

```bash
curl http://127.0.0.1:8000/health
# {"status":"ok","model_loaded":true,"sklearn_version":"1.9.0"}
```

## The feature-mismatch bug

The model is trained on a pandas DataFrame whose columns are, in order:

```
['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)']
```

**The bug (`buggy` branch).** The endpoint builds a bare NumPy array from the
request in a hardcoded order that does *not* match training:

```python
# buggy: order is assumed, not enforced — and the columns are wrong
x = np.array([[
    features.petal_length_cm,
    features.petal_width_cm,
    features.sepal_length_cm,
    features.sepal_width_cm,
]])
pipeline.predict(x)
```

The `StandardScaler` subtracts the wrong column means and the classifier reads
the wrong features. With this particular ordering, a *setosa* sample — which has
tiny petals and is normally the easiest class to call — comes back as
*virginica*. Because the array still has four columns, nothing raises; you just
get confident, wrong answers.

**The fix (`main` branch).** Map each request field to its training column name
and build a one-row DataFrame in the persisted feature order, so the columns
line up no matter how the JSON keys were ordered:

```python
FIELD_TO_TRAINING_COLUMN = {
    "sepal_length_cm": "sepal length (cm)",
    # ...
}
row = {col: getattr(features, field)
       for field, col in FIELD_TO_TRAINING_COLUMN.items()}
X = pd.DataFrame([row])[self.feature_names]   # exact training order
pipeline.predict(X)
```

The general lesson: **persist the feature contract with the model** (column
names and order), and reconstruct inputs against that contract at inference —
don't rely on positional arrays or on dict ordering.

`tests/test_predict.py::test_field_order_does_not_change_prediction` is a
regression test that locks this in: it sends a payload with reordered keys and
asserts the prediction is unchanged.

## Running the tests

```bash
pytest -q
# 7 passed
```

The suite trains the artifact on first run, so it works on a fresh clone with no
manual steps.

## Tech

Python · scikit-learn · pandas · FastAPI · Pydantic · joblib · pytest
