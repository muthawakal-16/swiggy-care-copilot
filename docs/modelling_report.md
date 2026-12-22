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
