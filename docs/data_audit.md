# Order audit

Python 3.12.16, NumPy 2.3.5, pandas 2.2.3. All monetary amounts use INR.

Raw shape **(4080, 21)** with **80** fully duplicated rows.
Keeping one copy leaves 4,000 orders from 1,048 customers.
There are 427 refund requests (10.675%).
The ticket file has 900 rows.

## Raw columns

| field                | type    |   missing |
|:---------------------|:--------|----------:|
| order_id             | object  |         0 |
| customer_id          | object  |         0 |
| order_date           | object  |         0 |
| order_hour           | int64   |         0 |
| city                 | object  |         0 |
| city_tier            | object  |         0 |
| cuisine_category     | object  |         0 |
| membership_level     | object  |         0 |
| payment_mode         | object  |         0 |
| weather              | object  |         0 |
| items_count          | int64   |         0 |
| order_value_inr      | int64   |         0 |
| delivery_distance_km | float64 |         0 |
| promised_eta_min     | int64   |         0 |
| actual_delivery_min  | int64   |         0 |
| restaurant_rating    | float64 |       169 |
| customer_age         | float64 |       195 |
| customer_tenure_days | int64   |         0 |
| orders_last_90d      | int64   |         0 |
| avg_order_value_inr  | int64   |         0 |
| refund_requested     | int64   |         0 |

## Raw numeric describe, transposed

| field                |      count |      mean |       std |       min |       25% |       50% |       75% |        max |
|:---------------------|-----------:|----------:|----------:|----------:|----------:|----------:|----------:|-----------:|
| order_hour           | 4080.00000 |  17.28333 |   3.78039 |  10.00000 |  14.00000 |  18.00000 |  20.00000 |   23.00000 |
| items_count          | 4080.00000 |   3.58922 |   1.58362 |   1.00000 |   2.00000 |   3.00000 |   5.00000 |    9.00000 |
| order_value_inr      | 4080.00000 | 397.34387 | 370.39971 |  95.00000 | 244.75000 | 312.00000 | 430.00000 | 8874.00000 |
| delivery_distance_km | 4080.00000 |   4.13203 |   2.36874 |   0.40000 |   2.40000 |   3.70000 |   5.40000 |   14.00000 |
| promised_eta_min     | 4080.00000 |  36.51225 |   9.91718 |  15.00000 |  29.00000 |  35.00000 |  42.00000 |   80.00000 |
| actual_delivery_min  | 4080.00000 |  50.95833 |  18.83966 |  13.00000 |  39.00000 |  49.00000 |  59.00000 |  290.00000 |
| restaurant_rating    | 3911.00000 |   4.08405 |   0.49188 |   2.50000 |   3.70000 |   4.10000 |   4.40000 |    5.00000 |
| customer_age         | 3885.00000 |  40.79768 |  13.88869 |  18.00000 |  28.00000 |  41.00000 |  53.00000 |   65.00000 |
| customer_tenure_days | 4080.00000 | 557.57353 | 293.42154 |   3.00000 | 417.75000 | 588.00000 | 755.00000 | 1309.00000 |
| orders_last_90d      | 4080.00000 |  10.91299 |   5.77506 |   1.00000 |   5.00000 |  13.00000 |  15.00000 |   22.00000 |
| avg_order_value_inr  | 4080.00000 | 370.72034 | 184.17425 | 156.00000 | 262.00000 | 298.50000 | 355.00000 |  963.00000 |
| refund_requested     | 4080.00000 |   0.10686 |   0.30898 |   0.00000 |   0.00000 |   0.00000 |   0.00000 |    1.00000 |

## Cleaning decisions

* Keep the first copy of each exact row so repeated exports cannot overweight a customer. Parse day-month-year with the explicit format %d-%m-%Y to prevent month/day swaps.
* Fill the 165 missing ratings with the observed median of 4.1. It is robust to unusual low reviews and lies on the rating scale.
* Fill the 189 missing ages with the median of 41 years. It represents a typical adult without assuming that missing ages mean zero. Both imputations reduce variation and may conceal subgroup differences.
* The IQR fences are INR -31 and INR 705. Flag 410 rows strictly outside those bounds, including 8 in the injected range. Deletion would discard many ordinary premium baskets and bias the sample toward cheaper orders. Synthetic policy violations remain observations.
* Final shape (4000, 22), 0 missing cells and 0 repeated IDs.

## Feature contract

Distance in km uses [0, 3], (3, 6], (6, 10] and (10, infinity) for short, medium, long and extended. Monday is day 0 and weekend means Saturday or Sunday. Signed delay retains early arrival.

Membership maps Basic → 0, Silver → 1, Gold → 2. Alphabetical codes put Gold below Silver. This reverses the benefit progression and gives a linear model a misleading direction.

The feature table is unscaled. A modelling pipeline learns means and scales from each training fold only, keeping validation and test distributions out of that fit. As a specified simplification, imputation, IQR statistics and unsupervised customer segmentation use all orders before splitting. A deployment study should fit those transforms inside training and use a later time period for evaluation.
