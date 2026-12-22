"""Shared inference path with a fixed training schema and segment fallback."""
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from src.common import MODELS, OUT
from src.features import build_features
from src.train import design_matrix

RISK_THRESHOLD = 0.2
MODEL_VERSION = "v2"


@lru_cache(maxsize=2)
def load_model(version=MODEL_VERSION):
    if version not in ("v1", "v2"):
        raise ValueError("Expected v1 or v2")
    return joblib.load(MODELS / f"model_{version}.pkl")


@lru_cache(maxsize=1)
def _segments():
    return pd.read_csv(OUT / "customer_segments.csv").set_index("customer_id").segment


def _score(clean):
    if clean.empty:
        raise ValueError("No orders supplied")
    d = build_features(clean.drop(columns=["refund_requested"], errors="ignore"))
    d["segment"] = d.customer_id.map(_segments())
    missing = d.segment.isna()
    if missing.any():
        artifact = joblib.load(MODELS / "segmenter.pkl")
        x = artifact["scaler"].transform(d.loc[missing, artifact["fields"]])
        d.loc[missing, "segment"] = [artifact["names"][k] for k in artifact["kmeans"].predict(x)]
    model = load_model(MODEL_VERSION)
    matrix = design_matrix(d)
    expected = list(model.feature_names_in_)
    absent = [c for c in expected if c not in matrix and not c.startswith(("segment_", "distance_band_"))]
    if absent:
        raise ValueError(f"Missing numeric order fields {absent}")
    matrix = matrix.reindex(columns=expected, fill_value=0)
    if not np.isfinite(matrix).all().all():
        raise ValueError("All model inputs must be finite")
    return model.predict_proba(matrix)[:, 1].astype(float)


def predict_one(order_dict):
    """Return P(refund request) for one cleaned order without the label."""
    return float(_score(pd.DataFrame([order_dict]))[0])


def predict_batch(input_csv, output_csv):
    """Score in memory, write IDs, probabilities and flags, then return unrounded results."""
    d = pd.read_csv(input_csv, float_precision="round_trip")
    prob = _score(d)
    result = pd.DataFrame({"order_id": d.order_id, "risk_probability": prob,
                           "is_risky": prob >= RISK_THRESHOLD})
    result.to_csv(output_csv, index=False)
    return result
