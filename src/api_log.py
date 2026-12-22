"""Collect real localhost HTTP responses and a separate in-process scoring benchmark."""
from http.client import HTTPConnection
import json
from time import perf_counter

import numpy as np
import pandas as pd

from src.common import DOCS, OUT, report, table
from src.predict import predict_batch, predict_one


def request(path, payload=None, expected=200):
    connection = HTTPConnection("127.0.0.1", 8000, timeout=180)
    try:
        sent = json.dumps(payload, indent=2, ensure_ascii=False)
        start = perf_counter()
        if payload is None:
            connection.request("GET", path)
        else:
            connection.request("POST", path, body=sent.encode(), headers={"Content-Type": "application/json"})
        response = connection.getresponse()
        data = response.read()
        latency = 1000 * (perf_counter() - start)
        body = json.loads(data)
        assert response.status == expected, (response.status, path, body)
        return body, (f"### {path} · HTTP {response.status} · {latency:.3f} ms\n\n"
                      + (f"Request\n\n```json\n{sent}\n```\n\n" if payload is not None else "")
                      + f"Response\n\n```json\n{json.dumps(body, indent=2, ensure_ascii=False)}\n```")
    finally:
        connection.close()


def benchmark(orders):
    examples = orders.sample(n=100, random_state=42).to_dict("records")
    predict_one(examples[0])  # warm caches outside the timer
    start = perf_counter()
    online = np.array([predict_one(record) for record in examples])
    single_ms = (perf_counter() - start) * 1000
    start = perf_counter()
    result = predict_batch(OUT / "orders_clean.csv", OUT / "risk_predictions.csv")
    batch_ms = (perf_counter() - start) * 1000
    ids = [row["order_id"] for row in examples]
    memory = result.set_index("order_id").loc[ids].risk_probability.to_numpy()
    maximum = float(np.max(np.abs(memory - online)))
    saved = pd.read_csv(OUT / "risk_predictions.csv")
    disk_error = float((saved.risk_probability - result.risk_probability).abs().max())
    assert maximum <= 1e-9 and disk_error <= 1e-6
    speed = pd.DataFrame([["predict_one", 100, single_ms, single_ms/100],
                          ["predict_batch", len(result), batch_ms, batch_ms/len(result)]],
                         columns=["call", "orders", "total ms", "ms per order"])
    return f"""## In-process benchmark

One warm-up precedes 100 single calls. Batch timing includes reading the input and writing probabilities and flags. Neither timing includes HTTP.

{table(speed, digits=6)}

The average single call takes {single_ms / 100:.6f} ms. Maximum absolute difference on the 100 seeded records using full-precision in-memory outputs is {maximum:.3g}. The CSV round trip differs by at most {disk_error:.3g} across all {len(result):,} rows.

* A live care chat needs an immediate result for a single verified order.
* The single path avoids waiting for other deliveries to finish.
* A nightly review list can score all completed deliveries in one batch.
* Shared feature creation amortises parsing and model overhead, reducing time per order.
"""


def main():
    orders = pd.read_csv(OUT / "orders_clean.csv", float_precision="round_trip").drop(columns="refund_requested")
    def order(key):
        return orders[orders.order_id == key].iloc[0].to_dict()

    checks = [
        ("/health", None, 200),
        ("/predict-risk", order("ORD000266"), 200),
        ("/predict-risk", order("ORD000002"), 200),
        ("/predict-risk", dict(order("ORD000001"), items_count=0), 422),
        ("/triage", {"text": "my order has not arrived and it is late"}, 200),
        ("/triage", {"text": "my payment failed twice and money was deducted"}, 200),
        ("/triage", {"text": "   "}, 422),
        ("/ask", {"message": "My order ORD000266 was very late.", "session_id": "demo"}, 200),
        ("/ask", {"message": "Will I get any compensation for it?", "session_id": "demo"}, 200),
        ("/ask", {"message": "How long does a card refund take?", "session_id": "separate"}, 200),
        ("/ask", {"message": "Where is ORD00026?", "session_id": "invalid"}, 422),
        ("/ask", {"message": "ORD999999 never reached me", "session_id": "unknown"}, 404),
        ("/ask", {"message": "  ", "session_id": "blank"}, 422),
    ]
    entries = []
    for path, payload, expected in checks:
        body, entry = request(path, payload, expected)
        entries.append(entry)
        if path == "/predict-risk" and expected == 200:
            assert abs(body["risk_probability"] - predict_one(payload)) <= 1e-9
        if path == "/ask" and expected == 200:
            assert ("INR 100" in body["answer"] if payload["session_id"] == "demo"
                    else body["answer"].endswith("[P02]"))
    report(DOCS / "api_log.md", """# Local API verification

Start from the repository root in the activated environment.

```sh
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Run `python -m src.api_log` in another activated shell. The elapsed times include a fresh loopback connection and the full response body. The first text request includes local encoder initialization. These are individual observations on a CPU, not latency guarantees.

""" + "\n\n".join(entries) + "\n\n" + benchmark(orders))


if __name__ == "__main__":
    main()
