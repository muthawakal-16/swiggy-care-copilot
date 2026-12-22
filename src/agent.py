"""Deterministic care routing. Trace entries are public rule labels and tool results."""
import re

from src import tools
from src.llm import build_prompt, mock_llm
from src.memory import Memory, tokens
from src.rag import MIN_SCORE
from src.text import classify_ticket

# Keep invalid references for validation. Ordinary words "order" and "orders" are not IDs.
CANDIDATE = re.compile(r"\bORD(?!ers?\b|ered\b|ering\b|inary\b)[\w-]*", re.I)
DELAY = re.compile(r"\b(late|later|lateness|delays?|delayed|compensat\w*|waiting|wait|eta|credit)\b", re.I)
FACTS = re.compile(r"\b(remind me|which order|what (?:is|was) my (?:name|city|order)|who am i)\b", re.I)
RECALL = re.compile(r"\b(ask(?:ed)? earlier|previously|earlier (?:question|message)|last asked)\b", re.I)
INTRO = re.compile(r"^(?:hi[,.! ]*|hello[,.! ]*)?(?:i am |my name is )", re.I)
POLICY = re.compile(r"\b(policy|cancel\w*|refund\w*|promo|coupon\w*|membership|cash on delivery|"
                    r"item|payment|stale|cold|spilled|phone|number|app|discount|complaint)\b", re.I)
QUEUES = {"late_delivery", "wrong_or_missing_item", "food_quality", "payment_failure",
          "refund_status", "app_or_account"}


def perceive(message):
    refs = CANDIDATE.findall(message)
    return {"text": message, "order_id": refs[-1] if refs else None, "references": refs,
            "category": classify_ticket(message)[0] if message.strip() else None}


def decide(data, session):
    text, ref = data["text"], data["order_id"]
    if not text.strip():
        return "invalid", None, "Please enter a message so I can help."
    if any(not tools.ORDER_ID.fullmatch(s) for s in data["references"]):
        return "invalid", None, "Please use ORD followed by exactly six digits for your order ID."
    if ref:
        return "order", ref, None
    if RECALL.search(text):
        return "recall", None, None
    if FACTS.search(text):
        return "facts", None, None
    remembered = session.facts.get("order_id", None)
    if remembered and DELAY.search(text):
        return "order", remembered, None
    if INTRO.search(text) and "?" not in text and not POLICY.search(text):
        return "welcome", None, None
    return "policy", None, None


def run_agent(message, session: Memory):
    """Perceive, validate and select, execute, then answer with the collected evidence."""
    data = perceive(message)
    mode, oid, refusal = decide(data, session)
    trace = []
    history = session.history_for_prompt()
    recalled = session.recall(message) if message.strip() else []

    def finish(answer, source):
        session.record(message, answer)
        return {"answer": answer, "trace": trace, "category": data["category"], "source": source,
                "history_tokens": tokens(history), "dropped": len(history) < len(session.buffer) - 2,
                "recalled": recalled}

    if refusal:
        return finish(refusal, "validation")

    def call(label, fn, **kwargs):
        result = fn(**kwargs)
        trace.append({"thought": label, "action": fn.__name__, "action_input": kwargs,
                      "observation": result})
        return result

    if mode == "order":
        details = call("Verify the order before any other tool.", tools.get_order_details, order_id=oid)
        if "error" in details:
            return finish("Sorry, " + details["error"][0].lower() + details["error"][1:], "validation")
        credit = call("Apply the delay bands in P01.", tools.check_delay_compensation, order_id=oid)
        call("Flag the order for review if needed.", tools.predict_refund_risk, order_id=oid)

    session.update_facts(message, data["order_id"])
    facts = session.facts
    name = facts.get("name", "not provided")
    city = facts.get("city", "not provided")
    reference = facts.get("order_id", "not provided")
    chunks = []
    source = mode
    if mode == "order":
        text = (f"Order {oid} had a delay of {credit['delay_min']} minutes "
                f"(promised {details['promised_eta_min']}, actual {details['actual_delivery_min']}). "
                f"The wallet credit is INR {credit['compensation_inr']}.")
        chunks = [{"id": credit["policy_id"], "text": text}]
        source = "order tools" if data["order_id"] else "key facts + order tools"
    elif mode == "facts":
        chunks = [{"id": "MEMORY", "text": f"Name: {name}. City: {city}. Last order: {reference}."}]
        source = "key facts"
    elif mode == "welcome":
        chunks = [{"id": "MEMORY", "text": f"Welcome, {name}. I have your city as {city}."}]
        source = "key facts"
    elif mode == "recall" and recalled:
        top = recalled[0]
        chunks = [{"id": "MEMORY", "text": f"On turn {top['turn']} you asked “{top['text']}”"}]
        source = "vector memory"
    # An explicit ID always runs the order rules, even for a different predicted queue.
    also_policy = mode == "order" and POLICY.search(message) and not DELAY.search(message)
    if (mode == "policy" and data["category"] in QUEUES) or also_policy:
        policy = call(f"Look up the handbook for the {data['category']} queue.",
                      tools.search_policy, query=message)["results"]
        if policy and policy[0]["score"] >= MIN_SCORE:
            chunks = policy + chunks
            source = "policy"
    if chunks:
        # Keep machine observations behind the user-facing evidence. The mock reads only line one.
        for step in trace:
            if step["action"] != "search_policy":
                chunks.append({"id": "P01", "text": str(step["observation"])})
    context = {"facts": facts, "buffer": history, "recalled": recalled}
    prompt = build_prompt(message, chunks, context)
    return finish(mock_llm(prompt), source)


if __name__ == "__main__":
    from src.agent_eval import evaluate
    evaluate()
