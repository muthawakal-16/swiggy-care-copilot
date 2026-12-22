"""Use one observation per order for operational rates. Also show raw sensitivity."""
import pandas as pd

from src.common import DOCS, report, table

FIELDS = ["order_value_inr", "delivery_distance_km", "actual_delivery_min", "restaurant_rating"]


def fences(s):
    q1, q3 = s.quantile([.25, .75])
    return q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)


def explore(frame):
    x = frame[FIELDS]
    stats = x.quantile([0, .25, .5, .75, 1]).T
    stats.columns = ["min", "Q1", "median", "Q3", "max"]
    stats["skew"] = x.skew()
    for col in FIELDS:
        lo, hi = fences(x[col])
        stats.loc[col, ["lower", "upper", "outliers"]] = [lo, hi, ((x[col] < lo) | (x[col] > hi)).sum()]
    stats["outliers"] = stats.outliers.astype(int)
    corr = frame.select_dtypes("number").corr()["refund_requested"].sort_values(
        key=lambda s: s.abs(), ascending=False).rename("Pearson r").to_frame()
    rates = []
    for col in ["city_tier", "payment_mode", "weather"]:
        g = frame.groupby(col).refund_requested.agg(["size", "sum", "mean"])
        g["refund %"] = 100 * g.pop("mean")
        rates.append(g.rename_axis("group").reset_index().assign(field=col))
    return f"""### Five-number summaries and outliers

{table(stats, index=True, digits=3)}

The largest absolute sample skew belongs to {stats['skew'].abs().idxmax()}.
The high-value tail stretches from Q3 of INR {stats.loc['order_value_inr','Q3']:g} to a maximum of INR {stats.loc['order_value_inr','max']:g}, far beyond the median.

### Correlations with refund_requested

{table(corr, index=True)}

The target's own correlation is included for completeness. Associations are descriptive and do not establish cause.

### Refund rates

{table(pd.concat(rates)[['field','group','size','sum','refund %']].rename(columns={'size':'orders','sum':'refunds'}), digits=3)}
"""


def write_eda(raw):
    main = raw.drop_duplicates()
    rates = main.groupby("weather").refund_requested.mean()
    report(DOCS / "eda_findings.md", f"""# Order exploration

One row per order gives each delivery the same weight. Missing cells are excluded per statistic before imputation. The strict fences are Q1 − 1.5 × IQR and Q3 + 1.5 × IQR. Distances use km, time uses minutes and amounts use INR.

## Unique orders ({len(main):,})

{explore(main)}
Rain has a refund rate of {rates['Rain']:.3%} compared with {rates['Clear']:.3%} in clear weather.

## Sensitivity to duplicate rows (all {len(raw):,} raw rows)

{explore(raw)}""")
