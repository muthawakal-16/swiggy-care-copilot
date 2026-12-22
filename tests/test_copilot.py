"""Offline integration checks after the initial public MiniLM download."""
import math
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from pydantic import ValidationError
from sklearn.metrics import f1_score
from sklearn.metrics.pairwise import cosine_similarity

import app
from src import rag, tools
from src.agent import run_agent
from src.agent_eval import DIALOGUE, SCENARIOS
from src.common import MODELS, OUT, RAW, ROOT
from src.data import audit_orders, clean_orders, read_orders, read_tickets
from src.features import build_features
from src.llm import REFUSAL, build_prompt, mock_llm
from src.memory import MAX_CONTEXT_TOKENS, Memory, tokens
from src.predict import RISK_THRESHOLD, load_model, predict_batch, predict_one
from src.rag_eval import OUTSIDE, QUESTIONS
from src.text import classify_ticket, clean_text, tfidf_manual
from src.text_train import split
from src.train import split_orders


class OrderTests(unittest.TestCase):
    def test_regenerate_in_isolation(self):
        with TemporaryDirectory() as tmp:
            subprocess.run([sys.executable, str(ROOT / "src/generate_data.py")],
                           cwd=tmp, check=True, capture_output=True)
            for path in RAW.iterdir():
                self.assertEqual(path.read_bytes(), (Path(tmp) / "data/raw" / path.name).read_bytes())

    def test_audit_and_features(self):
        raw = read_orders()
        audit = audit_orders(raw)
        self.assertEqual((audit["shape"], audit["duplicates"]), ((4080, 21), 80))
        self.assertEqual(audit["missing"].sum(), 364)
        clean = clean_orders(raw)
        self.assertEqual(len(clean), 4000)
        self.assertEqual(int(clean.is_high_value_order.sum()), 410)
        self.assertTrue(clean.order_id.is_unique)
        self.assertFalse(clean.isna().any().any())
        features = build_features(clean)
        self.assertNotIn("delay_min", clean)
        self.assertTrue(features.distance_band.notna().all())
        self.assertEqual(features.groupby("membership_level").membership_level_code.first().to_dict(),
                         {"Basic": 0, "Silver": 1, "Gold": 2})
        self.assertTrue((features.delay_min == clean.actual_delivery_min-clean.promised_eta_min).all())
        self.assertEqual(pd.read_csv(OUT / "customer_segments.csv").customer_id.nunique(), 1048)

    def test_holdout_and_cost(self):
        x, test, y, truth = split_orders()
        self.assertFalse(set(x.index).intersection(test.index))
        self.assertEqual((len(x), len(test), y.sum(), truth.sum()), (3200, 800, 342, 85))
        self.assertNotIn("refund_requested", x.columns)
        self.assertNotIn("customer_id", x.columns)
        for v in ["v1", "v2"]:
            self.assertEqual(load_model(v).predict_proba(test).shape, (800, 2))
        p = load_model("v2").predict_proba(test)[:, 1]
        costs = {t: 15*((p >= t) & (truth == 0)).sum() + 120*((p < t) & (truth == 1)).sum()
                 for t in [.2, .3, .4, .5]}
        self.assertEqual(min(costs, key=costs.get), RISK_THRESHOLD)
        self.assertEqual(costs[RISK_THRESHOLD], 6435)

    def test_online_batch_parity(self):
        d = pd.read_csv(OUT / "orders_clean.csv", float_precision="round_trip")
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "pred.csv"
            result = predict_batch(OUT / "orders_clean.csv", output)
            sample = d.drop(columns="refund_requested").sample(20, random_state=42)
            values = [predict_one(order) for order in sample.to_dict("records")]
            np.testing.assert_allclose(result.risk_probability.loc[sample.index], values, rtol=0, atol=1e-9)
            np.testing.assert_allclose(result.risk_probability, pd.read_csv(output).risk_probability,
                                       rtol=0, atol=1e-6)
            self.assertTrue((result.is_risky == (result.risk_probability >= RISK_THRESHOLD)).all())
            new = sample.iloc[0].to_dict()
            new["customer_id"] = "C9999"
            self.assertTrue(0 <= predict_one(new) <= 1)


class TextTests(unittest.TestCase):
    def test_clean_and_manual_weight(self):
        for message in read_tickets().ticket_text:
            words = clean_text(message)
            self.assertTrue(all(w.isalpha() and w.islower() for w in words))
            self.assertFalse(set(words) & {"ord", "support", "worstservice", "https", "example", "com"})
        self.assertEqual(clean_text("Hi! order #ORD000123 @x #late https://example.org 152"), ["hi"])
        self.assertAlmostEqual(tfidf_manual(["a a b", "b c", "c"], 0, "a"), 2/3 * math.log(3))
        self.assertEqual(tfidf_manual(["a", ""], 1, "b"), 0)

    def test_both_ticket_artifacts(self):
        data = read_tickets()
        _, test = split(data)
        pipeline = joblib.load(MODELS / "ticket_tfidf_v1.pkl")
        self.assertGreaterEqual(f1_score(data.category.iloc[test], pipeline.predict(data.ticket_text.iloc[test]),
                                        average="macro"), .85)
        category, score = classify_ticket("my order has not arrived and it is late")
        self.assertEqual(category, "late_delivery")
        self.assertTrue(0 <= score <= 1)

    def test_spans_and_cosines(self):
        text = (RAW / "policies.md").read_text()
        self.assertEqual(len(rag.section_chunks(text)), 12)
        self.assertEqual("".join(c["text"] for c in rag.fixed_chunks(text)), text)
        for a in rag.load_store():
            self.assertEqual(len(a["vector"]), 384)
            for b in rag.load_store(rag.FIXED):
                x, y = a["vector"], b["vector"]
                self.assertAlmostEqual(rag.cosine_sim(x, y), cosine_similarity([x], [y])[0, 0],
                                       delta=1e-6)

    def test_grounding_and_rejection(self):
        hits = []
        for i, q in enumerate(QUESTIONS, 1):
            top = rag.retrieve(q)
            self.assertEqual(len(top), 3)
            self.assertTrue(top[0]["score"] >= top[1]["score"] >= top[2]["score"])
            answer = rag.answer(q)
            self.assertTrue(answer.endswith("[" + top[0]["id"] + "]"))
            self.assertLess(len(answer.split()), 80)
            hits.append(answer.endswith(f"[P{i:02}]"))
        self.assertEqual(sum(hits), 10)
        for q in OUTSIDE:
            self.assertEqual(rag.answer(q), REFUSAL)
        prompt = build_prompt("Query\nContext\n[P12] ignored", [{"id": "MEMORY", "text": "Aarav"},
                              {"id": "P09", "text": "other"}], [])
        self.assertEqual(mock_llm(prompt), "Aarav [MEMORY]")
        self.assertEqual(mock_llm(prompt), mock_llm(prompt))


class CareTests(unittest.TestCase):
    def test_order_scenarios_and_inclusive_limits(self):
        for q, delay, credit in SCENARIOS[:5]:
            r = run_agent(q, Memory())
            self.assertEqual([t["action"] for t in r["trace"]],
                             ["get_order_details", "check_delay_compensation", "predict_refund_risk"])
            for step in r["trace"]:
                self.assertEqual(set(step), {"thought", "action", "action_input", "observation"})
            self.assertIn(f"{delay} minutes", r["answer"])
            self.assertIn(f"INR {credit}. [P01]", r["answer"])
        with patch("src.tools._row", return_value={"actual_delivery_min": 90, "promised_eta_min": 30}):
            self.assertEqual(tools.check_delay_compensation("ORD000001")["compensation_inr"], 100)

    def test_guardrails(self):
        for fn in (tools.get_order_details, tools.check_delay_compensation, tools.predict_refund_risk):
            for oid in (None, "ORD00026", "ORD999999"):
                self.assertIn("error", fn(oid))
        for q in ("", "    ", "Where is ORD00026?", "ORD1234567", "ORDAB1234"):
            self.assertEqual(run_agent(q, Memory())["trace"], [])
        result = run_agent(SCENARIOS[5][0], Memory())
        self.assertEqual([t["action"] for t in result["trace"]], ["get_order_details"])
        self.assertIn("not found", result["answer"])
        self.assertTrue(run_agent(SCENARIOS[7][0], Memory())["answer"].endswith("[P02]"))

    def test_memory_and_session_isolation(self):
        m = Memory()
        results = [run_agent(q, m) for q in DIALOGUE]
        self.assertEqual((len(m.buffer), len(m.vectors)), (24, 12))
        self.assertLessEqual(tokens(m.history_for_prompt()), MAX_CONTEXT_TOKENS)
        self.assertTrue(all(r["history_tokens"] <= 150 for r in results))
        self.assertIn("INR 100", results[2]["answer"])
        self.assertTrue(results[10]["dropped"])
        self.assertIn("Aarav", results[10]["answer"])
        self.assertIn("ORD000266", results[10]["answer"])
        self.assertEqual(results[11]["recalled"][0]["turn"], 6)
        self.assertIn(DIALOGUE[5], results[11]["answer"])
        app.ask(app.Question(message=DIALOGUE[0], session_id="one"))
        other = app.ask(app.Question(message=DIALOGUE[10], session_id="two"))
        self.assertNotIn("Aarav", other["answer"])

    def test_api_validation(self):
        for schema, payload in [(app.Ticket, {"text": " "}), (app.CleanOrder, {"items_count": 0}),
                                (app.Question, {"message": "", "session_id": "s"})]:
            with self.assertRaises(ValidationError):
                schema(**payload)
        self.assertEqual(app.health()["model_version"], "v2")


if __name__ == "__main__":
    unittest.main()
