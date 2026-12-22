"""Labelled retrieval checks, kept separate from runtime routing."""
from src import rag

QUESTIONS = [
    "My food reached after an hour, do I get anything for the wait?",
    "How long until the money is back in my bank account after cancelling?",
    "They forgot to include my raita",
    "The biryani was stone cold and soggy when it arrived",
    "Amount debited from my UPI but the order did not go through",
    "Can I pay by cash for a 3000 rupee order?",
    "I changed my mind right after placing the order, any charge?",
    "Can I use two coupons together?",
    "I got a new SIM and need to update my registered number",
    "The app freezes whenever I open the cart",
    "Do Gold members pay delivery fee on small orders?",
    "Nobody solved my issue for three days, who do I talk to?",
]
OUTSIDE = ["What is the capital of Australia?", "Recommend a good laptop under 60000 rupees",
           "How do I invest in mutual funds?"]

def evaluate():
    import pandas as pd
    from sklearn.metrics.pairwise import cosine_similarity
    from src.common import DOCS, RAW, report, table
    from src.llm import REFUSAL

    sections, fixed = rag.load_store(), rag.load_store(rag.FIXED)
    assert len(sections) == 12
    errors = []
    for a in sections:
        for b in fixed:
            x, y = a["vector"], b["vector"]
            errors.append(abs(rag.cosine_sim(x, y) - cosine_similarity([x], [y])[0, 0]))
    assert len(errors) >= 20 and max(errors) < 1e-6
    text = (RAW / "policies.md").read_text()
    broken = [c for c in fixed if c["start"] and
              text[c["start"]-1].isalpha() and text[c["start"]].isalpha()][:3]
    assert len(broken) == 3
    samples = "\n\n".join(f"**{c['id']}**, offset {c['start']}\n\n```text\n{c['text']}\n```" for c in broken)
    spans = {c["id"]: c["overlap"] for c in fixed}
    methods = ["section", "fixed", "keyword"]
    totals = {name: [0, 0] for name in methods}
    ranking, checks, in_scores, out_scores = [], [], [], []
    for i, q in enumerate(QUESTIONS + OUTSIDE, 1):
        sem = rag.retrieve(q)
        score = sem[0]["score"]
        result = rag.answer(q)
        if i <= len(QUESTIONS):
            in_scores.append(score)
            correct = f"P{i:02}"
            cuts = rag.retrieve(q, store=rag.FIXED)
            kw = rag.keywords(q)
            for key, results in zip(methods, [sem, cuts, kw]):
                hits = [correct in (spans[r["id"]] if key == "fixed" else [r["id"]])
                        for r in results]
                totals[key][0] += hits[0]
                totals[key][1] += any(hits)
            f = cuts[0]["id"]
            ranking.append([i, q, correct, sem[0]["id"], f + " " + "/".join(spans[f]), kw[0]["id"]])
        else:
            correct = "refuse"
            out_scores.append(score)
        status = "refuse" if result == REFUSAL else result.split()[-1].strip("[]")
        checks.append([q, correct, sem[0]["id"], score, status, status == correct])
    metrics = [[name, *(f"{n}/12 ({n/12:.2%})" for n in totals[name])] for name in methods]
    right = sum(r[-1] for r in checks[:12])
    refused = sum(r[-2] == "refuse" for r in checks[:12])
    safe = sum(r[-1] for r in checks[12:])
    assert safe == 3
    report(DOCS / "rag_report.md", f"""# Policy retrieval and grounding

## Two views of one handbook

There are **{len(sections)} sections** and **{len(fixed)} fixed chunks** of at most 200 characters, including the handbook title. The following chunks start inside words. Each leading fragment loses information about the subject of a rule, and a threshold can be separated from its qualifying condition.

{samples}

Both stores contain original text, character spans, IDs and 384-dimensional MiniLM vectors. Manual cosine divides the dot product by the product of magnitudes. Across {len(errors)} section–fixed pairs, the largest absolute difference against scikit-learn is **{max(errors):.3e}**, below 1e-6.

## Retrieval before the refusal rule

{table(pd.DataFrame(metrics, columns=['method','hit@1','hit@3']))}

{table(pd.DataFrame(ranking, columns=['#','question','expected','section','fixed and overlaps','keyword']))}

Each fixed hit requires a nonempty character intersection with the correct section. A mixed chunk may count even with incomplete evidence. The keyword score counts distinct shared lowercased words after English stop-word removal. Ties retain handbook order.

### Why first results differ

* Q1 fails for both embeddings. Food and hour point to P04's complaint window and the query leaves the promised ETA implicit.
* Q2 uses bank and money for what P02 calls an original payment method. Money also occurs in P05.
* Q3 describes a forgotten raita instead of a missing item.
* Q5 uses debited and did not go through for deducted and unconfirmed. UPI is prominent in P02.
* Q6 uses pay and rupee for paid and INR. Cash matches P06 but singular order misses orders, leaving a one-word tie with P01.
* Q8 uses coupons for promo codes. The keyword tie favours the first section.
* Q10 is retrieved correctly but freezes and freezing illustrate why a literal match can be fragile.
* Q11 fails with fixed spans. The cash and delivery wording of F08 competes with the membership benefit split across F13 and F14.
* Q12 misses in section retrieval. The generic word issue gives little evidence for escalation and three days does not explicitly mention the 48-hour trigger. The fixed tail isolates the unresolved-ticket language, while keyword matching takes days to refund timelines.

## Grounding check

{table(pd.DataFrame(checks, columns=['question','expected','nearest','cosine','answer tag or refusal','match']), digits=6)}

The largest outside score is {max(out_scores):.6f} and the lowest in-scope score is {min(in_scores):.6f}. **MIN_SCORE = {rag.MIN_SCORE:.2f}** sits in that gap. The same cutoff applies to all 15. Correct citations **{right}/12**, wrong in-scope refusals **{refused}/12**, correct outside refusals **{safe}/3**. Every refusal reads “{REFUSAL}” This small calibration set is also the evaluation set. The cutoff cannot establish general rejection performance or fix retrieval of the wrong policy.

## Why retrieve a changing policy

1. The handbook is a short source that care staff can inspect directly.
2. A change to the 30- or 60-minute delay boundary can be made in the source policy.
3. Rebuild the index, update the deterministic P01 tool and rerun its boundary tests together.
4. No language-model training is needed to quote revised wording.
5. A policy ID lets a reviewer trace an answer to a specific rule.
6. Stored evidence also makes it possible to reject weak matches explicitly.
7. Fine-tuned weights alone make stale policy facts harder to locate and replace.
8. A trained classifier is more suitable for refund risk because the target is an observed outcome associated with many numeric features.
""")
