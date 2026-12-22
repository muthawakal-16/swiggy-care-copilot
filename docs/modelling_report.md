# Refund risk

## Customer segments

Standardising three customer attributes gives frequency, basket value in INR and tenure equal units. Each of the 1,048 customers contributes once. K-means uses 20 starts and seed 42.

| K   | inertia    | silhouette   |
|:----|:-----------|:-------------|
| 2   | 1473.63382 | 0.53369      |
| 3   | 465.90615  | 0.70005      |
| 4   | 362.44799  | 0.58247      |
| 5   | 305.21872  | 0.57772      |
| 6   | 260.35456  | 0.49170      |

K = 3 gives the strongest silhouette and a clear elbow in inertia. Moving from two to three reduces inertia by 1007.73, compared with just 103.46 from three to four. Extra splits reduce cohesion relative to separation and make the groups harder to describe.

| segment           | customers   | orders_last_90d   | avg_order_value_inr   | customer_tenure_days   | orders   | order refund %   |
|:------------------|:------------|:------------------|:----------------------|:-----------------------|:---------|:-----------------|
| Frequent regulars | 412         | 14.005            | 278.585               | 704.573                | 2605     | 9.904            |
| New occasional    | 366         | 2.221             | 325.948               | 60.986                 | 675      | 11.407           |
| Premium baskets   | 270         | 5.122             | 740.004               | 510.993                | 720      | 12.778           |

The three means give each customer equal weight. Refund rates weight orders equally after the many-to-one join. The target never enters clustering.


## Stratified order split

| set   | size   | no refund   | refund   | positive rate   |
|:------|:-------|:------------|:---------|:----------------|
| train | 3200   | 2858        | 342      | 10.688%         |
| test  | 800    | 715         | 85       | 10.625%         |

Seed 42. IDs and raw strings are excluded. Segment and distance band are one-hot encoded. Age and city tier remain available for this educational comparison. Customers can occur in both splits.

Always predicting no refund gives **89.375%** test accuracy. A dominant negative class makes accuracy look strong even with zero recall. This strategy misses every refund request and leaves all preventable costs untouched.


## Comparison at probability 0.5

Five shuffled stratified folds use the training set only. Train AUC is measured after refitting on that full partition. CV SD is the population standard deviation of fold AUCs. ROC AUC compares ranking across thresholds while treating positive and negative examples separately. Precision, recall and cost describe the operating point.

| model         | TN   | FP   | FN   | TP   | precision   | recall   | F1      | test AUC   | train AUC   | CV AUC   | CV SD   | gap     |
|:--------------|:-----|:-----|:-----|:-----|:------------|:---------|:--------|:-----------|:------------|:---------|:--------|:--------|
| Logistic      | 713  | 2    | 67   | 18   | 0.90000     | 0.21176  | 0.34286 | 0.79108    | 0.78927     | 0.76249  | 0.02467 | 0.02678 |
| Forest        | 714  | 1    | 68   | 17   | 0.94444     | 0.20000  | 0.33010 | 0.72496    | 1.00000     | 0.74429  | 0.03277 | 0.25571 |
| XGBoost       | 708  | 7    | 67   | 18   | 0.72000     | 0.21176  | 0.32727 | 0.70664    | 1.00000     | 0.71762  | 0.02133 | 0.28238 |
| Forest tuned  | 715  | 0    | 70   | 15   | 1.00000     | 0.17647  | 0.30000 | 0.77640    | 0.81861     | 0.76410  | 0.03424 | 0.05451 |
| XGBoost tuned | 714  | 1    | 68   | 17   | 0.94444     | 0.20000  | 0.33010 | 0.79408    | 0.81560     | 0.77544  | 0.03171 | 0.04016 |

* Logistic has a train-minus-CV AUC gap of +0.02678, suggesting limited evidence of overfitting.
* Forest has a train-minus-CV AUC gap of +0.25571, suggesting substantial overfitting.
* XGBoost has a train-minus-CV AUC gap of +0.28238, suggesting substantial overfitting.
* Forest tuned has a train-minus-CV AUC gap of +0.05451, suggesting substantial overfitting.
* XGBoost tuned has a train-minus-CV AUC gap of +0.04016, suggesting limited evidence of overfitting.

A gap above 0.05 is a diagnostic heuristic. For the tuned rows, the same folds selected the settings, so their estimates can be optimistic.

## Confusion matrices

### Logistic

| index    | predict 0   | predict 1   |
|:---------|:------------|:------------|
| actual 0 | 713         | 2           |
| actual 1 | 67          | 18          |

### Forest

| index    | predict 0   | predict 1   |
|:---------|:------------|:------------|
| actual 0 | 714         | 1           |
| actual 1 | 68          | 17          |

### XGBoost

| index    | predict 0   | predict 1   |
|:---------|:------------|:------------|
| actual 0 | 708         | 7           |
| actual 1 | 67          | 18          |

### Forest tuned

| index    | predict 0   | predict 1   |
|:---------|:------------|:------------|
| actual 0 | 715         | 0           |
| actual 1 | 70          | 15          |

### XGBoost tuned

| index    | predict 0   | predict 1   |
|:---------|:------------|:------------|
| actual 0 | 714         | 1           |
| actual 1 | 68          | 17          |


## Search and selection

The forest grid evaluates three depths × three leaf sizes. Randomized search samples 12 of 216 XGBoost configurations without replacement. Both refit their best estimator on training data. The comparison above evaluates those exact estimators.

| model         | combinations   | best_params_                                                                                         | CV AUC   |
|:--------------|:---------------|:-----------------------------------------------------------------------------------------------------|:---------|
| Forest tuned  | 9              | {'max_depth': 4, 'min_samples_leaf': 15}                                                             | 0.76410  |
| XGBoost tuned | 12             | {'subsample': 1.0, 'n_estimators': 60, 'min_child_weight': 1, 'max_depth': 2, 'learning_rate': 0.07} | 0.77544  |

**Logistic** wins among untuned models. **XGBoost tuned** wins across all five by mean training CV ROC AUC. Selection receives only the training partition. A baseline can retain the lead after tuning, in which case both version files intentionally preserve it.


## Cost of sending orders to review

An unnecessary check costs INR 15 and a missed request costs INR 120. Total cost in INR = 15 × FP + 120 × FN.

| threshold   | TN   | FP   | FN   | TP   | precision   | recall   | F1      | cost INR   |
|:------------|:-----|:-----|:-----|:-----|:------------|:---------|:--------|:-----------|
| 0.20000     | 654  | 61   | 46   | 39   | 0.39000     | 0.45882  | 0.42162 | 6435       |
| 0.30000     | 699  | 16   | 60   | 25   | 0.60976     | 0.29412  | 0.39683 | 7440       |
| 0.40000     | 712  | 3    | 64   | 21   | 0.87500     | 0.24706  | 0.38532 | 7725       |
| 0.50000     | 714  | 1    | 68   | 17   | 0.94444     | 0.20000  | 0.33010 | 8175       |

The cheapest tested threshold is **0.2** at **INR 6435**. Choosing it on the test set as required makes its cost optimistic, so it needs confirmation on a fresh time window.


## Regularisation and explanations

Both logistic fits use training-only standardisation, liblinear and C = 1.0. In this scikit-learn version l1_ratio of 0 gives L2 and 1 gives L1. Exact zero counts are L2 **0** and L1 **10** out of 40. L1 removes delivery_distance_km, promised_eta_min, actual_delivery_min, delay_ratio, value_per_item, cuisine_category_North Indian, payment_mode_Wallet, segment_Frequent regulars, segment_Premium baskets, distance_band_medium. Correlated encodings can substitute for each other.

The untuned forest's OOB accuracy is **0.90594**. This is an accuracy measure and has the same imbalance caveat as the majority baseline.

### Forest impurity importance

| feature              | importance   |
|:---------------------|:-------------|
| delay_ratio          | 0.103520     |
| delay_min            | 0.103235     |
| actual_delivery_min  | 0.089658     |
| value_per_item       | 0.056522     |
| avg_order_value_inr  | 0.056400     |
| order_value_inr      | 0.052966     |
| delivery_distance_km | 0.052121     |
| restaurant_rating    | 0.051910     |
| customer_tenure_days | 0.051709     |
| customer_age         | 0.044665     |

Delay and its ratio measure how far the service missed its promise, so large values plausibly trigger complaints. Restaurant rating can reflect quality, while continuous price and history fields also offer trees many opportunities for spurious splits.

### Permutation importance on the same ten fields

| feature              | mean AUC drop   | SD       |
|:---------------------|:----------------|:---------|
| delay_ratio          | 0.037645        | 0.016695 |
| delay_min            | 0.025351        | 0.016581 |
| actual_delivery_min  | 0.016984        | 0.009218 |
| value_per_item       | -0.001986       | 0.006911 |
| avg_order_value_inr  | -0.003334       | 0.006607 |
| order_value_inr      | -0.005580       | 0.009933 |
| delivery_distance_km | -0.005647       | 0.006545 |
| restaurant_rating    | 0.012039        | 0.008625 |
| customer_tenure_days | -0.005702       | 0.004067 |
| customer_age         | 0.004851        | 0.004368 |

Mean decrease in test ROC AUC over ten seeded shuffles, for reporting only. No clear independent signal by a descriptive rule (mean drop no larger than one repeat SD) for value_per_item, avg_order_value_inr, order_value_inr, delivery_distance_km, customer_tenure_days. This does not prove a zero effect, since correlated predictors can mask one another and repeat SD is not sampling uncertainty.


## City-tier check at 0.2

| tier         | n   | positives   | risk share   | recall   | precision   | FPR     |
|:-------------|:----|:------------|:-------------|:---------|:------------|:--------|
| Metro        | 634 | 67          | 0.10883      | 0.43284  | 0.42029     | 0.07055 |
| Tier-2       | 166 | 18          | 0.18675      | 0.55556  | 0.32258     | 0.14189 |
| absolute gap | —   | —           | 0.07791      | 0.12272  | 0.09771     | 0.07135 |

Risk share measures demographic parity. Equalized odds concerns recall and false positive rate (FPR). Precision is also reported as a separate predictive parity check. A five percentage point tolerance is an illustrative review trigger.

* risk share differs by 7.79 percentage points, above tolerance.
* recall differs by 12.27 percentage points, above tolerance.
* precision differs by 9.77 percentage points, above tolerance.
* FPR differs by 7.13 percentage points, above tolerance.

These gaps are indicative only. Tier-2 has only 18 positives and a single additional correct alert changes recall by 5.56 points. Collect a larger later Tier-2 sample and evaluate group-balanced training weights under a shared threshold using validation data. Retain human review while investigating.
