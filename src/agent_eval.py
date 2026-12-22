"""One continuous dialogue, eight independent sessions and a blank validation check."""
from src.agent import run_agent
from src.memory import Memory

DIALOGUE = [
    "Hi, I am Aarav from Pune.",
    "My order ORD000266 was very late.",
    "Will I get any compensation for it?",
    "Also what is the refund timeline for UPI?",
    "Can I use two promo codes next time?",
    "How do I change my registered mobile number?",
    "Do Gold members get free delivery?",
    "The app freezes on the cart page.",
    "What is the cancellation fee after the restaurant accepts?",
    "Is Cash on Delivery allowed for a 2500 rupee order?",
    "Remind me which order I complained about and what is my name?",
    "What did I ask earlier about changing my number?",
]
SCENARIOS = [
    ("ORD000266 was delivered so late, what do I get?", 104, 100),
    ("Order ORD000047 arrived late", 58, 50),
    ("ORD000009 reached after a long wait", 30, 50),
    ("ORD000001 was a bit late", 29, 0),
    ("ORD000002 was fine, just checking the status", 8, 0),
    ("ORD999999 never reached me", None, None),
    ("Where is ORD00026?", None, None),
    ("How long does a card refund take?", None, None),
]

def evaluate():
    import pandas as pd
    from src.common import DOCS, report, table
    from src.memory import MAX_CONTEXT_TOKENS

    m = Memory()
    transcript, cases, refusals = [], [], []
    for turn, q in enumerate(DIALOGUE, 1):
        r = run_agent(q, m)
        assert r["history_tokens"] <= MAX_CONTEXT_TOKENS
        if turn == 3:
            assert all(t in r["answer"] for t in ("ORD000266", "104 minutes", "INR 100"))
        if turn == 11:
            assert r["dropped"] and "Aarav" in r["answer"] and "ORD000266" in r["answer"]
        if turn == 12:
            assert r["recalled"][0]["turn"] == 6 and DIALOGUE[5] in r["answer"]
        actions = ", ".join(t["action"] for t in r["trace"]) or "none"
        hits = " / ".join(f"turn {h['turn']} ({h['score']:.6f}) “{h['text']}”" for h in r["recalled"])
        transcript.append(f"""### Turn {turn}

**User** — {q}

**Answer** — {r['answer']}

* Predicted queue {r['category']}. Tools used — {actions}.
* Source — {r['source']}. History uses {r['history_tokens']} words. Older entries dropped — {'yes' if r['dropped'] else 'no'}.
* Vector matches — {hits or 'none'}.""")
    assert len(m.buffer) == 24 and len(m.vectors) == 12
    for i, (q, delay, amount) in enumerate(SCENARIOS + [("   ", None, None)], 1):
        r = run_agent(q, Memory())
        calls = [s["action"] for s in r["trace"]]
        obs = [s["observation"] for s in r["trace"]]
        got_delay = got_amount = "—"
        if delay is not None:
            got_delay = obs[1]["delay_min"]
            got_amount = obs[1]["compensation_inr"]
            ok = ((got_delay, got_amount) == (delay, amount) and obs[1]["policy_id"] == "P01"
                  and r["answer"].endswith("[P01]") and f"INR {amount}." in r["answer"])
        elif i == 6:
            ok = calls == ["get_order_details"] and "not found" in obs[0]["error"]
        elif i == 8:
            ok = calls == ["search_policy"] and r["answer"].endswith("[P02]")
        else:
            ok = not calls and r["source"] == "validation"
        if i in (6, 7, 9):
            refusals.append([q.strip() or "three spaces", ", ".join(calls) or "none", r["answer"]])
        if i <= 8:
            cases.append([i, q, ", ".join(calls) or "none", got_delay, got_amount, r["answer"], ok])
        assert ok, (q, r)
    report(DOCS / "agent_report.md", f"""# Care agent evaluation

## Rules in priority order

| Condition | Action and response |
|---|---|
| Empty text or any malformed ORD reference | Decline politely with no order or policy tool call. |
| Explicit valid ID, independent of predicted class | Use the last reference. Call get_order_details first and stop immediately on an error. |
| Request to remember an earlier question | Use the top past vector match with its turn number as the first MEMORY chunk. |
| Request for name, city or last order | Read the key facts with defaults and put them first. |
| Late delivery or compensation follow-up with a known order | Resolve the ID from facts and follow the same order lookup rule. |
| Successful order lookup | Run check_delay_compensation and predict_refund_risk. Present P01 credit, never decide a refund. A separate non-delay policy topic also triggers search_policy and a sufficient policy takes priority. |
| Simple introduction | Save name and city and acknowledge via MEMORY. |
| Remaining question or complaint in any predicted queue | Use search_policy on the original text. Require the same minimum similarity as the policy assistant. |

A trace entry records the public rule label, action, input and observation. Classification is a perception step. The classifier never vetoes a valid order. Validation refusals bypass generation. For a valid request the first context line supplies the answer and the history contains facts, the recent view and two prior vector matches.

## One session

History counts whitespace-separated words in the prompt's buffer view before recording the current exchange. The cap is {MAX_CONTEXT_TOKENS}. Retrieval searches earlier user turns only. Turn 3 uses the last order, turn 11 reads durable facts and turn 12 uses vector recall. The underlying session still holds all {len(m.buffer)} messages and {len(m.vectors)} user vectors.

{(chr(10)*2).join(transcript)}

## Independent scenarios

{table(pd.DataFrame(cases, columns=['#','message','tools in order','delay min','credit INR','answer','match']))}

## Validation responses

{table(pd.DataFrame(refusals, columns=['input','tools','reply']))}

## Why a single agent

1. One router can enforce ID validation before any lookup or decision.
2. Four read-only tools have a small enough interface to test exhaustively at the key boundaries.
3. A single session owns the last order and avoids conflicting copies of customer facts.
4. Synchronous local calls keep the sequence inspectable and avoid cross-service retries.
5. Separate agents would become useful if payments and logistics needed different access rights or service levels.
6. An intake agent could validate the request and pass only a verified order reference and intent to logistics.
7. Logistics could pass delay and entitlement to a policy agent, which would supply a cited rule.
8. A payments agent could take the verified reference and rule into a human approval queue with an audit ID.
""")
