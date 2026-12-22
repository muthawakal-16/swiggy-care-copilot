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



def logistic(l1_ratio=0):
    return make_pipeline(StandardScaler(), LogisticRegression(
        C=1.0, l1_ratio=l1_ratio, solver="liblinear", max_iter=3000, random_state=SEED))


def baselines():
    return {
        "Logistic": logistic(),
        "Forest": RandomForestClassifier(n_estimators=100, oob_score=True,
                                         random_state=SEED, n_jobs=1),
        "XGBoost": XGBClassifier(n_estimators=100, eval_metric="logloss", tree_method="hist",
                                  random_state=SEED, n_jobs=1),
    }


def counts(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    return dict(TN=tn, FP=fp, FN=fn, TP=tp, precision=p, recall=r, F1=f)


def evaluate(model, x, y):
    probs = model.predict_proba(x)[:, 1]
    return {**counts(y, probs >= .5), "test AUC": roc_auc_score(y, probs)}


def fit_baselines(x, y):
    models = baselines()
    scores = {}
    for name, model in models.items():
        folds = cross_val_score(model, x, y, scoring="roc_auc", cv=CV)
        scores[name] = (folds.mean(), folds.std())
        model.fit(x, y)
    return models, scores


def comparisons(models, scores, x, test, y, truth):
    rows, notes, matrices = [], [], []
    for name, model in models.items():
        cv, sd = scores[name]
        train_auc = roc_auc_score(y, model.predict_proba(x)[:, 1])
        gap = train_auc - cv
        metrics = evaluate(model, test, truth)
        rows.append({"model": name, **metrics, "train AUC": train_auc, "CV AUC": cv,
                     "CV SD": sd, "gap": gap})
        label = "substantial overfitting" if gap > .05 else "limited evidence of overfitting"
        notes.append(f"* {name} has a train-minus-CV AUC gap of {gap:+.5f}, suggesting {label}.")
        matrix = pd.DataFrame([[metrics["TN"], metrics["FP"]], [metrics["FN"], metrics["TP"]]],
                              columns=["predict 0", "predict 1"], index=["actual 0", "actual 1"])
        matrices.append(f"### {name}\n\n{table(matrix, index=True)}")
    return f"""
## Comparison at probability 0.5

Five shuffled stratified folds use the training set only. Train AUC is measured after refitting on that full partition. CV SD is the population standard deviation of fold AUCs. ROC AUC compares ranking across thresholds while treating positive and negative examples separately. Precision, recall and cost describe the operating point.

{table(pd.DataFrame(rows))}

{chr(10).join(notes)}

A gap above 0.05 is a diagnostic heuristic. For the tuned rows, the same folds selected the settings, so their estimates can be optimistic.

## Confusion matrices

{(chr(10)*2).join(matrices)}
"""


if __name__ == "__main__":
    x, test, y, truth = split_orders()
    models, scores = fit_baselines(x, y)
    report(DOCS / "modelling_report.md", (OUT / "segments.md").read_text() +
           split_text(y, truth) + comparisons(models, scores, x, test, y, truth))
