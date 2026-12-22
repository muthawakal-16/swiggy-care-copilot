"""Feature definitions shared by file preparation, single orders and batches."""
import numpy as np
import pandas as pd

from src.common import OUT

MEMBERSHIP = {"Basic": 0, "Silver": 1, "Gold": 2}
NOMINAL = {
    "city_tier": ["Metro", "Tier-2"],
    "cuisine_category": ["North Indian", "South Indian", "Biryani", "Fast Food", "Desserts", "Chinese"],
    "payment_mode": ["UPI", "Card", "Cash on Delivery", "Wallet"],
    "weather": ["Clear", "Rain"],
}
BANDS = ["short", "medium", "long", "extended"]


def build_features(df):
    d = df.copy()
    d["order_date"] = pd.to_datetime(d.order_date, format="ISO8601")
    d["order_month"] = d.order_date.dt.month
    d["order_dayofweek"] = d.order_date.dt.dayofweek
    d["is_weekend"] = d.order_dayofweek >= 5
    if (d.promised_eta_min <= 0).any() or (d.items_count <= 0).any():
        raise ValueError("ETA and item count must be positive")
    d["delay_min"] = d.actual_delivery_min - d.promised_eta_min
    d["delay_ratio"] = d.delay_min / d.promised_eta_min
    d["value_per_item"] = d.order_value_inr / d.items_count
    d["distance_band"] = pd.cut(d.delivery_distance_km, [0, 3, 6, 10, np.inf],
                                labels=BANDS, include_lowest=True)
    d["membership_level_code"] = d.membership_level.map(MEMBERSHIP)
    for field, levels in NOMINAL.items():
        d[field] = pd.Categorical(d[field], categories=levels)
    if d[list(NOMINAL) + ["membership_level_code", "distance_band"]].isna().any().any():
        raise ValueError("Unknown category or invalid distance")
    return pd.get_dummies(d, columns=list(NOMINAL), dtype=int)


if __name__ == "__main__":
    features = build_features(pd.read_csv(OUT / "orders_clean.csv"))
    print(features.shape, features.distance_band.value_counts())
    features.to_csv(OUT / "orders_features.csv", index=False)
