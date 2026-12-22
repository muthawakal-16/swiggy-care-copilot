"""Train with a locked stratified hold-out. All estimator choices use training CV."""
from datetime import date

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV, StratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from src.common import DOCS, MODELS, OUT, SEED, report, table

CV = StratifiedKFold(5, shuffle=True, random_state=SEED)
TARGET = "refund_requested"


def design_matrix(d):
    """IDs and free text stay out. Keep the encoded membership, tier and date parts."""
    numeric = d.drop(columns=[TARGET], errors="ignore").select_dtypes(include=["number", "bool"])
    encoded = pd.get_dummies(d[["segment", "distance_band"]], dtype=int)
    return pd.concat([numeric, encoded], axis=1).astype(float)


def split_orders():
    orders = pd.read_csv(OUT / "orders_model.csv", float_precision="round_trip")
    x, y = design_matrix(orders), orders[TARGET]
    return train_test_split(x, y, test_size=.2, random_state=SEED, stratify=y)


def split_text(y_train, y_test):
    rows = [[name, len(y), (y == 0).sum(), y.sum(), f"{y.mean():.3%}"]
            for name, y in [("train", y_train), ("test", y_test)]]
    return f"""
## Stratified order split

{table(pd.DataFrame(rows, columns=['set', 'size', 'no refund', 'refund', 'positive rate']))}

Seed 42. IDs and raw strings are excluded. Segment and distance band are one-hot encoded. Age and city tier remain available for this educational comparison. Customers can occur in both splits.

Always predicting no refund gives **{1-y_test.mean():.3%}** test accuracy. A dominant negative class makes accuracy look strong even with zero recall. This strategy misses every refund request and leaves all preventable costs untouched.
"""


if __name__ == "__main__":
    _, _, ytr, yte = split_orders()
    print(split_text(ytr, yte))
