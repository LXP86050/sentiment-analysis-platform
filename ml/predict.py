"""Load the trained pipeline and expose a simple ``predict`` API.

The model is loaded lazily and cached, so importing this module is cheap and
the .pkl is only read on first use (matching how the Django app loads it once
per worker process).
"""
from __future__ import annotations

import os
from functools import lru_cache
from typing import Optional

import joblib

from ml.preprocess import preprocess

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.environ.get(
    "SENTIMENT_MODEL_PATH",
    os.path.join(os.path.dirname(HERE), "artifacts", "sentiment_model.pkl"),
)


class ModelNotTrained(RuntimeError):
    """Raised when no model artifact exists yet."""


@lru_cache(maxsize=1)
def _load():
    if not os.path.exists(MODEL_PATH):
        raise ModelNotTrained(
            f"No model at {MODEL_PATH}. Train one first:  python -m ml.train"
        )
    return joblib.load(MODEL_PATH)


def model_info() -> dict:
    bundle = _load()
    return {
        "model_name": bundle.get("model_name"),
        "accuracy": bundle.get("accuracy"),
        "classes": bundle.get("classes"),
    }


def predict(text: str) -> dict:
    """Return the predicted sentiment and a confidence score for one review."""
    bundle = _load()
    pipeline = bundle["pipeline"]
    cleaned = preprocess(text)
    label = pipeline.predict([cleaned])[0]

    confidence: Optional[float] = None
    if hasattr(pipeline, "predict_proba"):
        proba = pipeline.predict_proba([cleaned])[0]
        confidence = float(max(proba))
    elif hasattr(pipeline, "decision_function"):
        # LinearSVC path: squash the margin into a rough [0,1] confidence.
        import numpy as np

        scores = np.atleast_2d(pipeline.decision_function([cleaned]))[0]
        confidence = float(1.0 / (1.0 + np.exp(-abs(scores).max())))

    return {"sentiment": str(label), "confidence": confidence}


if __name__ == "__main__":
    import sys

    text = " ".join(sys.argv[1:]) or "This is the best thing I have ever bought!"
    print(f"info : {model_info()}")
    print(f"input: {text!r}")
    print(f"pred : {predict(text)}")
