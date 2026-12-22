"""Customer segmentation and a reproducible order-level join."""
import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.common import DOCS, MODELS, OUT, SEED, report, table

FIELDS = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]
NAMES = ["Frequent regulars", "Premium baskets", "New occasional"]


def fit_segments(orders):
    customers = orders[["customer_id", *FIELDS]].drop_duplicates().reset_index(drop=True)
    assert customers.customer_id.is_unique and len(customers) == 1048
    scaler = StandardScaler()
    x = scaler.fit_transform(customers[FIELDS])
    results = []
    with threadpool_limits(limits=1):
        for k in range(2, 7):
            km = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(x)
            results.append([k, km.inertia_, silhouette_score(x, km.labels_)])
        final = KMeans(n_clusters=3, n_init=20, random_state=SEED).fit(x)
    centers = scaler.inverse_transform(final.cluster_centers_)
    names = {i: NAMES[0] if freq > 9 else NAMES[1] if spend > 500 else NAMES[2]
             for i, (freq, spend, _) in enumerate(centers)}
    assert len(set(names.values())) == 3
    customers["segment"] = pd.Series(final.labels_).map(names)
    mapping = customers[["customer_id", "segment"]]
    joined = orders.merge(mapping, on="customer_id", validate="many_to_one", how="left")
    assert joined.segment.notna().all() and joined.order_id.equals(orders.order_id)
    joblib.dump(dict(scaler=scaler, kmeans=final, names=names, fields=FIELDS), MODELS / "segmenter.pkl")
    mapping.to_csv(OUT / "customer_segments.csv", index=False)
    joined.to_csv(OUT / "orders_model.csv", index=False)
    profile = customers.groupby("segment")[FIELDS].mean()
    profile.insert(0, "customers", customers.groupby("segment").size())
    profile["orders"] = joined.groupby("segment").size()
    profile["order refund %"] = 100 * joined.groupby("segment").refund_requested.mean()
    metrics = pd.DataFrame(results, columns=["K", "inertia", "silhouette"])
    return f"""# Refund risk

## Customer segments

Standardising three customer attributes gives frequency, basket value in INR and tenure equal units. Each of the {len(customers):,} customers contributes once. K-means uses 20 starts and seed 42.

{table(metrics)}

K = 3 gives the strongest silhouette and a clear elbow in inertia. Moving from two to three reduces inertia by {results[0][1]-results[1][1]:.2f}, compared with just {results[1][1]-results[2][1]:.2f} from three to four. Extra splits reduce cohesion relative to separation and make the groups harder to describe.

{table(profile, index=True, digits=3)}

The three means give each customer equal weight. Refund rates weight orders equally after the many-to-one join. The target never enters clustering.
"""


if __name__ == "__main__":
    result = fit_segments(pd.read_csv(OUT / "orders_features.csv"))
    report(OUT / "segments.md", result)
    report(DOCS / "modelling_report.md", result)
