"""Plain, read-only tools. Risk predictions never grant or reject a refund."""
import re
from functools import lru_cache

import pandas as pd

from src.common import OUT
from src.predict import RISK_THRESHOLD, predict_one
from src.rag import retrieve

ORDER_ID = re.compile(r"ORD[0-9]{6}")


@lru_cache(maxsize=1)
def _orders():
    return pd.read_csv(OUT / "orders_clean.csv", float_precision="round_trip").set_index(
        "order_id", drop=False, verify_integrity=True)


def _row(order_id):
    if not isinstance(order_id, str) or not ORDER_ID.fullmatch(order_id):
        return {"error": "Malformed order ID. Please use ORD followed by six digits."}
    if order_id not in _orders().index:
        return {"error": "Order not found. Please check the six digits and try again."}
    return _orders().loc[order_id].drop("refund_requested").to_dict()


def get_order_details(order_id):
    """Return the requested order's public fields and signed delay, or an error."""
    row = _row(order_id)
    if "error" in row:
        return row
    details = {key: row[key] for key in ("order_id", "city", "payment_mode", "promised_eta_min",
               "actual_delivery_min", "order_value_inr", "membership_level")}
    details["delay_min"] = row["actual_delivery_min"] - row["promised_eta_min"]
    return details


def check_delay_compensation(order_id):
    """Compute the P01 wallet credit in INR at the inclusive 30 and 60 minute boundaries."""
    row = _row(order_id)
    if "error" in row:
        return row
    delay = row["actual_delivery_min"] - row["promised_eta_min"]
    amount = 100 if delay >= 60 else 50 if delay >= 30 else 0
    return {"order_id": order_id, "delay_min": delay, "compensation_inr": amount, "policy_id": "P01"}


def predict_refund_risk(order_id):
    """Apply the v2 feature and inference pipeline, retaining its operational threshold."""
    row = _row(order_id)
    if "error" in row:
        return row
    p = predict_one(row)
    return {"risk_probability": p, "threshold": RISK_THRESHOLD, "is_risky": p >= RISK_THRESHOLD}


def search_policy(query):
    """Return the three highest-scoring handbook sections, complete with citations."""
    return {"results": retrieve(query, k=3)}
