# Order exploration

One row per order gives each delivery the same weight. Missing cells are excluded per statistic before imputation. The strict fences are Q1 − 1.5 × IQR and Q3 + 1.5 × IQR. Distances use km, time uses minutes and amounts use INR.

## Unique orders (4,000)

### Five-number summaries and outliers

| index                | min    | Q1      | median   | Q3      | max      | skew   | lower   | upper   | outliers   |
|:---------------------|:-------|:--------|:---------|:--------|:---------|:-------|:--------|:--------|:-----------|
| order_value_inr      | 95.000 | 245.000 | 311.000  | 429.000 | 8874.000 | 12.594 | -31.000 | 705.000 | 410        |
| delivery_distance_km | 0.400  | 2.400   | 3.700    | 5.400   | 14.000   | 1.065  | -2.100  | 9.900   | 105        |
| actual_delivery_min  | 13.000 | 39.000  | 49.000   | 59.000  | 290.000  | 2.599  | 9.000   | 89.000  | 105        |
| restaurant_rating    | 2.500  | 3.700   | 4.100    | 4.400   | 5.000    | -0.137 | 2.650   | 5.450   | 12         |

The largest absolute sample skew belongs to order_value_inr.
The high-value tail stretches from Q3 of INR 429 to a maximum of INR 8874, far beyond the median.

### Correlations with refund_requested

| index                | Pearson r   |
|:---------------------|:------------|
| refund_requested     | 1.00000     |
| actual_delivery_min  | 0.33225     |
| restaurant_rating    | -0.12260    |
| order_hour           | 0.07837     |
| items_count          | 0.05033     |
| avg_order_value_inr  | 0.03662     |
| orders_last_90d      | -0.03641    |
| customer_tenure_days | -0.01752    |
| delivery_distance_km | 0.01606     |
| promised_eta_min     | 0.01432     |
| customer_age         | -0.00740    |
| order_value_inr      | 0.00317     |

The target's own correlation is included for completeness. Associations are descriptive and do not establish cause.

### Refund rates

| field        | group            | orders   | refunds   | refund %   |
|:-------------|:-----------------|:---------|:----------|:-----------|
| city_tier    | Metro            | 3183     | 320       | 10.053     |
| city_tier    | Tier-2           | 817      | 107       | 13.097     |
| payment_mode | Card             | 743      | 80        | 10.767     |
| payment_mode | Cash on Delivery | 694      | 84        | 12.104     |
| payment_mode | UPI              | 2157     | 217       | 10.060     |
| payment_mode | Wallet           | 406      | 46        | 11.330     |
| weather      | Clear            | 3230     | 314       | 9.721      |
| weather      | Rain             | 770      | 113       | 14.675     |

Rain has a refund rate of 14.675% compared with 9.721% in clear weather.

## Sensitivity to duplicate rows (all 4,080 raw rows)

### Five-number summaries and outliers

| index                | min    | Q1      | median   | Q3      | max      | skew   | lower   | upper   | outliers   |
|:---------------------|:-------|:--------|:---------|:--------|:---------|:-------|:--------|:--------|:-----------|
| order_value_inr      | 95.000 | 244.750 | 312.000  | 430.000 | 8874.000 | 12.342 | -33.125 | 707.875 | 421        |
| delivery_distance_km | 0.400  | 2.400   | 3.700    | 5.400   | 14.000   | 1.059  | -2.100  | 9.900   | 106        |
| actual_delivery_min  | 13.000 | 39.000  | 49.000   | 59.000  | 290.000  | 2.629  | 9.000   | 89.000  | 108        |
| restaurant_rating    | 2.500  | 3.700   | 4.100    | 4.400   | 5.000    | -0.139 | 2.650   | 5.450   | 13         |

The largest absolute sample skew belongs to order_value_inr.
The high-value tail stretches from Q3 of INR 430 to a maximum of INR 8874, far beyond the median.

### Correlations with refund_requested

| index                | Pearson r   |
|:---------------------|:------------|
| refund_requested     | 1.00000     |
| actual_delivery_min  | 0.33432     |
| restaurant_rating    | -0.12036    |
| order_hour           | 0.07692     |
| items_count          | 0.05116     |
| orders_last_90d      | -0.03367    |
| avg_order_value_inr  | 0.03337     |
| delivery_distance_km | 0.01971     |
| promised_eta_min     | 0.01701     |
| customer_tenure_days | -0.01539    |
| customer_age         | -0.00618    |
| order_value_inr      | 0.00041     |

The target's own correlation is included for completeness. Associations are descriptive and do not establish cause.

### Refund rates

| field        | group            | orders   | refunds   | refund %   |
|:-------------|:-----------------|:---------|:----------|:-----------|
| city_tier    | Metro            | 3242     | 326       | 10.056     |
| city_tier    | Tier-2           | 838      | 110       | 13.126     |
| payment_mode | Card             | 758      | 83        | 10.950     |
| payment_mode | Cash on Delivery | 696      | 84        | 12.069     |
| payment_mode | UPI              | 2208     | 221       | 10.009     |
| payment_mode | Wallet           | 418      | 48        | 11.483     |
| weather      | Clear            | 3299     | 323       | 9.791      |
| weather      | Rain             | 781      | 113       | 14.469     |
