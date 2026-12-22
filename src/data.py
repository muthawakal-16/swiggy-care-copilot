"""Audit raw files, then create a separate table of unique orders."""
import platform

import numpy as np
import pandas as pd

from src.common import DOCS, RAW, OUT, report, table
from src.eda import fences, write_eda


def read_orders(path=RAW / "orders.csv"):
    return pd.read_csv(path)


def read_tickets(path=RAW / "tickets.csv"):
    return pd.read_csv(path)


def audit_orders(df):
    return dict(shape=df.shape, dtypes=df.dtypes.astype(str), missing=df.isna().sum(),
                duplicates=int(df.duplicated().sum()), describe=df.describe())


def audit_text(df):
    a = audit_orders(df)
    fields = pd.DataFrame({"type": a["dtypes"], "missing": a["missing"]})
    unique = df.drop_duplicates()
    return f"""# Order audit

Python {platform.python_version()}, NumPy {np.__version__}, pandas {pd.__version__}. All monetary amounts use INR.

Raw shape **{a['shape']}** with **{a['duplicates']}** fully duplicated rows.
Keeping one copy leaves {len(unique):,} orders from {unique.customer_id.nunique():,} customers.
There are {unique.refund_requested.sum()} refund requests ({unique.refund_requested.mean():.3%}).
The ticket file has {len(read_tickets())} rows.

## Raw columns

{table(fields.rename_axis('field'), index=True)}

## Raw numeric describe, transposed

{table(a['describe'].T.rename_axis('field'), index=True)}
"""


def clean_orders(df):
    """Preserve the first copy, including rare high-value orders."""
    d = df.drop_duplicates(keep="first").copy().reset_index(drop=True)
    d["order_date"] = pd.to_datetime(d.order_date, format="%d-%m-%Y")
    for field in ("restaurant_rating", "customer_age"):
        d[field] = d[field].fillna(d[field].median())
    low, high = fences(d.order_value_inr)
    d["is_high_value_order"] = ~d.order_value_inr.between(low, high)
    if d.isna().any().any() or not d.order_id.is_unique:
        raise ValueError("Incomplete rows or conflicting order IDs after cleaning")
    return d


def main():
    raw = read_orders()
    write_eda(raw)
    d = clean_orders(raw)
    assert len(d) == 4000
    d.to_csv(OUT / "orders_clean.csv", index=False)
    unfilled = raw.drop_duplicates()
    low, high = fences(d.order_value_inr)
    report(DOCS / "data_audit.md", audit_text(raw) + f"""
## Cleaning decisions

* Keep the first copy of each exact row so repeated exports cannot overweight a customer. Parse day-month-year with the explicit format %d-%m-%Y to prevent month/day swaps.
* Fill the {unfilled.restaurant_rating.isna().sum()} missing ratings with the observed median of {d.restaurant_rating.median():g}. It is robust to unusual low reviews and lies on the rating scale.
* Fill the {unfilled.customer_age.isna().sum()} missing ages with the median of {d.customer_age.median():g} years. It represents a typical adult without assuming that missing ages mean zero. Both imputations reduce variation and may conceal subgroup differences.
* The IQR fences are INR {low:g} and INR {high:g}. Flag {d.is_high_value_order.sum()} rows strictly outside those bounds, including {d.order_value_inr.between(4500,9000).sum()} in the injected range. Deletion would discard many ordinary premium baskets and bias the sample toward cheaper orders. Synthetic policy violations remain observations.
* Final shape {d.shape}, {d.isna().sum().sum()} missing cells and {d.order_id.duplicated().sum()} repeated IDs.

## Feature contract

Distance in km uses [0, 3], (3, 6], (6, 10] and (10, infinity) for short, medium, long and extended. Monday is day 0 and weekend means Saturday or Sunday. Signed delay retains early arrival.

Membership maps Basic → 0, Silver → 1, Gold → 2. Alphabetical codes put Gold below Silver. This reverses the benefit progression and gives a linear model a misleading direction.

The feature table is unscaled. A modelling pipeline learns means and scales from each training fold only, keeping validation and test distributions out of that fit. As a specified simplification, imputation, IQR statistics and unsupervised customer segmentation use all orders before splitting. A deployment study should fit those transforms inside training and use a later time period for evaluation.
""")


if __name__ == "__main__":
    main()
