# Local API verification

Start from the repository root in the activated environment.

```sh
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Run `python -m src.api_log` in another activated shell. The elapsed times include a fresh loopback connection and the full response body. The first text request includes local encoder initialization. These are individual observations on a CPU, not latency guarantees.

### /health · HTTP 200 · 3.677 ms

Response

```json
{
  "status": "ok",
  "model_version": "v2"
}
```

### /predict-risk · HTTP 200 · 25.847 ms

Request

```json
{
  "order_id": "ORD000266",
  "customer_id": "C0861",
  "order_date": "2026-05-08",
  "order_hour": 22,
  "city": "Bengaluru",
  "city_tier": "Metro",
  "cuisine_category": "North Indian",
  "membership_level": "Gold",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 2,
  "order_value_inr": 406,
  "delivery_distance_km": 2.5,
  "promised_eta_min": 30,
  "actual_delivery_min": 134,
  "restaurant_rating": 3.7,
  "customer_age": 35.0,
  "customer_tenure_days": 899,
  "orders_last_90d": 15,
  "avg_order_value_inr": 338,
  "is_high_value_order": false
}
```

Response

```json
{
  "risk_probability": 0.8013577461242676,
  "threshold": 0.2,
  "is_risky": true
}
```

### /predict-risk · HTTP 200 · 15.242 ms

Request

```json
{
  "order_id": "ORD000002",
  "customer_id": "C0973",
  "order_date": "2026-06-02",
  "order_hour": 16,
  "city": "Hyderabad",
  "city_tier": "Metro",
  "cuisine_category": "Fast Food",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Rain",
  "items_count": 6,
  "order_value_inr": 688,
  "delivery_distance_km": 3.5,
  "promised_eta_min": 29,
  "actual_delivery_min": 37,
  "restaurant_rating": 3.2,
  "customer_age": 26.0,
  "customer_tenure_days": 347,
  "orders_last_90d": 8,
  "avg_order_value_inr": 811,
  "is_high_value_order": false
}
```

Response

```json
{
  "risk_probability": 0.0777181014418602,
  "threshold": 0.2,
  "is_risky": false
}
```

### /predict-risk · HTTP 422 · 1.922 ms

Request

```json
{
  "order_id": "ORD000001",
  "customer_id": "C0304",
  "order_date": "2026-02-15",
  "order_hour": 21,
  "city": "Bengaluru",
  "city_tier": "Metro",
  "cuisine_category": "Biryani",
  "membership_level": "Gold",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 0,
  "order_value_inr": 334,
  "delivery_distance_km": 2.4,
  "promised_eta_min": 31,
  "actual_delivery_min": 60,
  "restaurant_rating": 3.8,
  "customer_age": 30.0,
  "customer_tenure_days": 978,
  "orders_last_90d": 18,
  "avg_order_value_inr": 283,
  "is_high_value_order": false
}
```

Response

```json
{
  "detail": [
    {
      "type": "greater_than",
      "loc": [
        "body",
        "items_count"
      ],
      "msg": "Input should be greater than 0",
      "input": 0,
      "ctx": {
        "gt": 0
      }
    }
  ]
}
```

### /triage · HTTP 200 · 120.814 ms

Request

```json
{
  "text": "my order has not arrived and it is late"
}
```

Response

```json
{
  "category": "late_delivery",
  "confidence": 0.9991400241851807
}
```

### /triage · HTTP 200 · 14.216 ms

Request

```json
{
  "text": "my payment failed twice and money was deducted"
}
```

Response

```json
{
  "category": "payment_failure",
  "confidence": 0.9966578483581543
}
```

### /triage · HTTP 422 · 1.272 ms

Request

```json
{
  "text": "   "
}
```

Response

```json
{
  "detail": [
    {
      "type": "string_too_short",
      "loc": [
        "body",
        "text"
      ],
      "msg": "String should have at least 1 character",
      "input": "   ",
      "ctx": {
        "min_length": 1
      }
    }
  ]
}
```

### /ask · HTTP 200 · 52.864 ms

Request

```json
{
  "message": "My order ORD000266 was very late.",
  "session_id": "demo"
}
```

Response

```json
{
  "answer": "Order ORD000266 had a delay of 104 minutes (promised 30, actual 134). The wallet credit is INR 100. [P01]",
  "trace": [
    {
      "thought": "Verify the order before any other tool.",
      "action": "get_order_details",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "city": "Bengaluru",
        "payment_mode": "UPI",
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "order_value_inr": 406,
        "membership_level": "Gold",
        "delay_min": 104
      }
    },
    {
      "thought": "Apply the delay bands in P01.",
      "action": "check_delay_compensation",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "delay_min": 104,
        "compensation_inr": 100,
        "policy_id": "P01"
      }
    },
    {
      "thought": "Flag the order for review if needed.",
      "action": "predict_refund_risk",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "risk_probability": 0.8013577461242676,
        "threshold": 0.2,
        "is_risky": true
      }
    }
  ]
}
```

### /ask · HTTP 200 · 38.676 ms

Request

```json
{
  "message": "Will I get any compensation for it?",
  "session_id": "demo"
}
```

Response

```json
{
  "answer": "Order ORD000266 had a delay of 104 minutes (promised 30, actual 134). The wallet credit is INR 100. [P01]",
  "trace": [
    {
      "thought": "Verify the order before any other tool.",
      "action": "get_order_details",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "city": "Bengaluru",
        "payment_mode": "UPI",
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "order_value_inr": 406,
        "membership_level": "Gold",
        "delay_min": 104
      }
    },
    {
      "thought": "Apply the delay bands in P01.",
      "action": "check_delay_compensation",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "delay_min": 104,
        "compensation_inr": 100,
        "policy_id": "P01"
      }
    },
    {
      "thought": "Flag the order for review if needed.",
      "action": "predict_refund_risk",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "risk_probability": 0.8013577461242676,
        "threshold": 0.2,
        "is_risky": true
      }
    }
  ]
}
```

### /ask · HTTP 200 · 29.012 ms

Request

```json
{
  "message": "How long does a card refund take?",
  "session_id": "separate"
}
```

Response

```json
{
  "answer": "Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]",
  "trace": [
    {
      "thought": "Look up the handbook for the refund_status queue.",
      "action": "search_policy",
      "action_input": {
        "query": "How long does a card refund take?"
      },
      "observation": {
        "results": [
          {
            "id": "P02",
            "text": "## P02 - Refund Timelines\nApproved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed.",
            "score": 0.7221833777851444
          },
          {
            "id": "P01",
            "text": "## P01 - Late Delivery Compensation\nWhen an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.",
            "score": 0.37895635890836366
          },
          {
            "id": "P05",
            "text": "## P05 - Failed Payments with Amount Deducted\nIf money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference.",
            "score": 0.372387802133574
          }
        ]
      }
    }
  ]
}
```

### /ask · HTTP 422 · 25.429 ms

Request

```json
{
  "message": "Where is ORD00026?",
  "session_id": "invalid"
}
```

Response

```json
{
  "detail": {
    "answer": "Please use ORD followed by exactly six digits for your order ID.",
    "trace": []
  }
}
```

### /ask · HTTP 404 · 25.889 ms

Request

```json
{
  "message": "ORD999999 never reached me",
  "session_id": "unknown"
}
```

Response

```json
{
  "detail": {
    "answer": "Sorry, order not found. Please check the six digits and try again.",
    "trace": [
      {
        "thought": "Verify the order before any other tool.",
        "action": "get_order_details",
        "action_input": {
          "order_id": "ORD999999"
        },
        "observation": {
          "error": "Order not found. Please check the six digits and try again."
        }
      }
    ]
  }
}
```

### /ask · HTTP 422 · 1.096 ms

Request

```json
{
  "message": "  ",
  "session_id": "blank"
}
```

Response

```json
{
  "detail": [
    {
      "type": "string_too_short",
      "loc": [
        "body",
        "message"
      ],
      "msg": "String should have at least 1 character",
      "input": "  ",
      "ctx": {
        "min_length": 1
      }
    }
  ]
}
```

## In-process benchmark

One warm-up precedes 100 single calls. Batch timing includes reading the input and writing probabilities and flags. Neither timing includes HTTP.

| call          | orders   | total ms    | ms per order   |
|:--------------|:---------|:------------|:---------------|
| predict_one   | 100      | 1057.853672 | 10.578537      |
| predict_batch | 4000     | 38.568965   | 0.009642       |

The average single call takes 10.578537 ms. Maximum absolute difference on the 100 seeded records using full-precision in-memory outputs is 0. The CSV round trip differs by at most 9.71e-17 across all 4,000 rows.

* A live care chat needs an immediate result for a single verified order.
* The single path avoids waiting for other deliveries to finish.
* A nightly review list can score all completed deliveries in one batch.
* Shared feature creation amortises parsing and model overhead, reducing time per order.
