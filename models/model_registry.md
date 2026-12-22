# Risk model registry

| file         | training source                 | estimator     | key settings                                                                        | test ROC AUC   | F1 at 0.5   | date       |
|:-------------|:--------------------------------|:--------------|:------------------------------------------------------------------------------------|:---------------|:------------|:-----------|
| model_v1.pkl | data/processed/orders_model.csv | Logistic      | StandardScaler, C=1, L2, liblinear                                                  | 0.79108        | 0.34286     | 2026-12-22 |
| model_v2.pkl | data/processed/orders_model.csv | XGBoost tuned | learning_rate=0.07, max_depth=2, min_child_weight=1, n_estimators=60, subsample=1.0 | 0.79408        | 0.33010     | 2026-12-22 |

Both use the 80% training rows and seed 42. See the operating point in docs/modelling_report.md.
