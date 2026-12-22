# Refund risk

## Customer segments

Standardising three customer attributes gives frequency, basket value in INR and tenure equal units. Each of the 1,048 customers contributes once. K-means uses 20 starts and seed 42.

|       K |    inertia |   silhouette |
|--------:|-----------:|-------------:|
| 2.00000 | 1473.63382 |      0.53369 |
| 3.00000 |  465.90615 |      0.70005 |
| 4.00000 |  362.44799 |      0.58247 |
| 5.00000 |  305.21872 |      0.57772 |
| 6.00000 |  260.35456 |      0.49170 |

K = 3 gives the strongest silhouette and a clear elbow in inertia. Moving from two to three reduces inertia by 1007.73, compared with just 103.46 from three to four. Extra splits reduce cohesion relative to separation and make the groups harder to describe.

| segment           |   customers |   orders_last_90d |   avg_order_value_inr |   customer_tenure_days |   orders |   order refund % |
|:------------------|------------:|------------------:|----------------------:|-----------------------:|---------:|-----------------:|
| Frequent regulars |     412.000 |            14.005 |               278.585 |                704.573 | 2605.000 |            9.904 |
| New occasional    |     366.000 |             2.221 |               325.948 |                 60.986 |  675.000 |           11.407 |
| Premium baskets   |     270.000 |             5.122 |               740.004 |                510.993 |  720.000 |           12.778 |

The three means give each customer equal weight. Refund rates weight orders equally after the many-to-one join. The target never enters clustering.

## Stratified order split

| set   |   size |   no refund |   refund | positive rate   |
|:------|-------:|------------:|---------:|:----------------|
| train |   3200 |        2858 |      342 | 10.688%         |
| test  |    800 |         715 |       85 | 10.625%         |

Seed 42. IDs and raw strings are excluded. Segment and distance band are one-hot encoded. Age and city tier remain available for this educational comparison. Customers can occur in both splits.

Always predicting no refund gives **89.375%** test accuracy. A dominant negative class makes accuracy look strong even with zero recall. This strategy misses every refund request and leaves all preventable costs untouched.

## Comparison at probability 0.5

Five shuffled stratified folds use the training set only. Train AUC is measured after refitting on that full partition. CV SD is the population standard deviation of fold AUCs. ROC AUC compares ranking across thresholds while treating positive and negative examples separately. Precision, recall and cost describe the operating point.

| model    |   TN |   FP |   FN |   TP |   precision |   recall |      F1 |   test AUC |   train AUC |   CV AUC |   CV SD |     gap |
|:---------|-----:|-----:|-----:|-----:|------------:|---------:|--------:|-----------:|------------:|---------:|--------:|--------:|
| Logistic |  713 |    2 |   67 |   18 |     0.90000 |  0.21176 | 0.34286 |    0.79108 |     0.78927 |  0.76249 | 0.02467 | 0.02678 |
| Forest   |  714 |    1 |   68 |   17 |     0.94444 |  0.20000 | 0.33010 |    0.72496 |     1.00000 |  0.74429 | 0.03277 | 0.25571 |
| XGBoost  |  708 |    7 |   67 |   18 |     0.72000 |  0.21176 | 0.32727 |    0.70664 |     1.00000 |  0.71762 | 0.02133 | 0.28238 |

* Logistic has a train-minus-CV AUC gap of +0.02678, suggesting limited evidence of overfitting.
* Forest has a train-minus-CV AUC gap of +0.25571, suggesting substantial overfitting.
* XGBoost has a train-minus-CV AUC gap of +0.28238, suggesting substantial overfitting.

A gap above 0.05 is a diagnostic heuristic. For the tuned rows, the same folds selected the settings, so their estimates can be optimistic.

## Confusion matrices

### Logistic

|          |   predict 0 |   predict 1 |
|:---------|------------:|------------:|
| actual 0 |   713.00000 |     2.00000 |
| actual 1 |    67.00000 |    18.00000 |

### Forest

|          |   predict 0 |   predict 1 |
|:---------|------------:|------------:|
| actual 0 |   714.00000 |     1.00000 |
| actual 1 |    68.00000 |    17.00000 |

### XGBoost

|          |   predict 0 |   predict 1 |
|:---------|------------:|------------:|
| actual 0 |   708.00000 |     7.00000 |
| actual 1 |    67.00000 |    18.00000 |
