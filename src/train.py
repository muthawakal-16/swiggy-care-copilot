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



def tune(x, y):
    defaults = baselines()
    grid = GridSearchCV(defaults["Forest"],
                        {"max_depth": [4, 8, None], "min_samples_leaf": [1, 5, 15]},
                        scoring="roc_auc", cv=CV, error_score="raise")
    random = RandomizedSearchCV(
        defaults["XGBoost"],
        {"max_depth": [2, 3, 4, 6], "learning_rate": [.03, .07, .15],
         "n_estimators": [60, 100, 160], "min_child_weight": [1, 5, 10],
         "subsample": [.8, 1.]},
        n_iter=12, scoring="roc_auc", cv=CV, random_state=SEED, error_score="raise")
    return {"Forest tuned": grid.fit(x, y), "XGBoost tuned": random.fit(x, y)}


def select(x, y):
    models, scores = fit_baselines(x, y)
    baseline = max(scores, key=lambda k: scores[k][0])
    searches = tune(x, y)
    notes = []
    for name, search in searches.items():
        models[name] = search.best_estimator_
        sd = search.cv_results_["std_test_score"][search.best_index_]
        scores[name] = (search.best_score_, sd)
        notes.append([name, len(search.cv_results_["params"]), str(search.best_params_), search.best_score_])
    champion = max(scores, key=lambda k: scores[k][0])
    tuning = f"""
## Search and selection

The forest grid evaluates three depths × three leaf sizes. Randomized search samples 12 of 216 XGBoost configurations without replacement. Both refit their best estimator on training data. The comparison above evaluates those exact estimators.

{table(pd.DataFrame(notes, columns=['model','combinations','best_params_','CV AUC']))}

**{baseline}** wins among untuned models. **{champion}** wins across all five by mean training CV ROC AUC. Selection receives only the training partition. A baseline can retain the lead after tuning, in which case both version files intentionally preserve it.
"""
    return models, scores, baseline, champion, tuning


def threshold_report(truth, prob):
    rows = []
    for t in [.2, .3, .4, .5]:
        row = counts(truth, prob >= t)
        rows.append({"threshold": t, **row, "cost INR": 15 * row["FP"] + 120 * row["FN"]})
    chosen = min(rows, key=lambda row: row["cost INR"])
    return chosen["threshold"], f"""
## Cost of sending orders to review

An unnecessary check costs INR 15 and a missed request costs INR 120. Total cost in INR = 15 × FP + 120 × FN.

{table(pd.DataFrame(rows))}

The cheapest tested threshold is **{chosen['threshold']}** at **INR {chosen['cost INR']}**. Choosing it on the test set as required makes its cost optimistic, so it needs confirmation on a fresh time window.
"""

def interpretation(models, x, y, test, truth):
    zero = {}
    for ratio, label in [(0, "L2"), (1, "L1")]:
        coef = logistic(ratio).fit(x, y)[-1].coef_[0]
        zero[label] = list(x.columns[coef == 0])
    forest = models["Forest"]
    ranking = pd.Series(forest.feature_importances_, index=x.columns).nlargest(10)
    perm = permutation_importance(forest, test, truth, scoring="roc_auc",
                                  n_repeats=10, random_state=SEED, n_jobs=1)
    p = pd.DataFrame({"mean AUC drop": perm.importances_mean, "SD": perm.importances_std},
                     index=x.columns).loc[ranking.index]
    p.index.name = ranking.index.name = "feature"
    weak = p.index[p["mean AUC drop"] <= p.SD].tolist()
    return f"""
## Regularisation and explanations

Both logistic fits use training-only standardisation, liblinear and C = 1.0. In this scikit-learn version l1_ratio of 0 gives L2 and 1 gives L1. Exact zero counts are L2 **{len(zero['L2'])}** and L1 **{len(zero['L1'])}** out of {x.shape[1]}. L1 removes {', '.join(zero['L1']) or 'no features'}. Correlated encodings can substitute for each other.

The untuned forest's OOB accuracy is **{forest.oob_score_:.5f}**. This is an accuracy measure and has the same imbalance caveat as the majority baseline.

### Forest impurity importance

{table(ranking.rename('importance').to_frame(), index=True, digits=6)}

Delay and its ratio measure how far the service missed its promise, so large values plausibly trigger complaints. Restaurant rating can reflect quality, while continuous price and history fields also offer trees many opportunities for spurious splits.

### Permutation importance on the same ten fields

{table(p, index=True, digits=6)}

Mean decrease in test ROC AUC over ten seeded shuffles, for reporting only. No clear independent signal by a descriptive rule (mean drop no larger than one repeat SD) for {', '.join(weak) or 'none'}. This does not prove a zero effect, since correlated predictors can mask one another and repeat SD is not sampling uncertainty.
"""


def fairness(test, truth, prob, threshold):
    rows = []
    for group in ("Metro", "Tier-2"):
        mask = test[f"city_tier_{group}"].eq(1).to_numpy()
        pred = prob[mask] >= threshold
        stats = counts(truth[mask], pred)
        rows.append([group, mask.sum(), truth[mask].sum(), pred.mean(), stats["recall"],
                     stats["precision"], stats["FP"] / (stats["FP"] + stats["TN"])])
    cols = ["tier", "n", "positives", "risk share", "recall", "precision", "FPR"]
    frame = pd.DataFrame(rows, columns=cols)
    gaps = (frame.iloc[0, 3:] - frame.iloc[1, 3:]).abs()
    frame.loc[2] = ["absolute gap", "—", "—", *gaps]
    comments = []
    for metric, gap in gaps.items():
        decision = "provisionally acceptable" if gap <= .05 else "above tolerance"
        comments.append(f"* {metric} differs by {100*gap:.2f} percentage points, {decision}.")
    return f"""
## City-tier check at {threshold}

{table(frame)}

Risk share measures demographic parity. Equalized odds concerns recall and false positive rate (FPR). Precision is also reported as a separate predictive parity check. A five percentage point tolerance is an illustrative review trigger.

{chr(10).join(comments)}

These gaps are indicative only. Tier-2 has only {rows[1][2]} positives and a single additional correct alert changes recall by {100/rows[1][2]:.2f} points. Collect a larger later Tier-2 sample and evaluate group-balanced training weights under a shared threshold using validation data. Retain human review while investigating.
"""

def save_versions(models, base, champ, test, truth):
    rows = []
    for version, name in [("v1", base), ("v2", champ)]:
        model = models[name]
        file = f"model_{version}.pkl"
        joblib.dump(model, MODELS / file, compress=3)
        stats = evaluate(model, test, truth)
        if name == "Logistic":
            params = "StandardScaler, C=1, L2, liblinear"
        else:
            fields = ("n_estimators", "max_depth", "min_samples_leaf", "min_child_weight",
                      "learning_rate", "subsample", "oob_score")
            params = ", ".join(f"{k}={v}" for k, v in model.get_params().items() if k in fields)
        rows.append([file, "data/processed/orders_model.csv", name, params,
                     stats["test AUC"], stats["F1"], date.today().isoformat()])
    cols = ["file", "training source", "estimator", "key settings", "test ROC AUC", "F1 at 0.5", "date"]
    report(MODELS / "model_registry.md", "# Risk model registry\n\n" +
           table(pd.DataFrame(rows, columns=cols)) +
           "\n\nBoth use the 80% training rows and seed 42. See the operating point in docs/modelling_report.md.")


def main():
    x, test, y, truth = split_orders()
    models, scores, baseline, champion, tuning = select(x, y)
    prob = models[champion].predict_proba(test)[:, 1]
    threshold, costs = threshold_report(truth, prob)
    sections = [(OUT / "segments.md").read_text(), split_text(y, truth),
                comparisons(models, scores, x, test, y, truth), tuning, costs,
                interpretation(models, x, y, test, truth), fairness(test, truth, prob, threshold)]
    report(DOCS / "modelling_report.md", "\n".join(sections))
    save_versions(models, baseline, champion, test, truth)
    from src.predict import RISK_THRESHOLD
    if threshold != RISK_THRESHOLD:
        raise RuntimeError(f"Review the cost table and update RISK_THRESHOLD to {threshold}")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
