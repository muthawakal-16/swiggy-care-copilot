"""Audit raw files, then create a separate table of unique orders."""
import platform

import numpy as np
import pandas as pd

from src.common import DOCS, RAW, OUT, report, table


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


if __name__ == "__main__":
    report(DOCS / "data_audit.md", audit_text(read_orders()))
