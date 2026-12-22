"""A local extractive mock. JSON strings keep user newlines inside one prompt line."""
import json
import re

from src.common import ROOT

TEMPLATE = (ROOT / "prompts/system_prompt.md").read_text(encoding="utf-8")
REFUSAL = "No policy found for this question."


def build_prompt(query, chunks, history):
    lines = []
    for c in chunks:
        tag = c.get("id", c.get("source", "")).strip("[]")
        if not re.fullmatch(r"P\d{2}|MEMORY", tag):
            raise ValueError("Invalid source tag")
        lines.append(f"[{tag}] " + json.dumps(c["text"], ensure_ascii=False))
    return TEMPLATE.format(query=json.dumps(query), context="\n".join(lines) or "INSUFFICIENT",
                           history=json.dumps(history, ensure_ascii=False))


def mock_llm(prompt):
    """Read only the first tagged claim in the Context section. Never call a service."""
    block = prompt.partition("\nContext\n")[2].partition("\n\nConstraint\n")[0]
    first = block.split("\n", 1)[0]
    match = re.fullmatch(r"(\[(?:P\d{2}|MEMORY)\]) (.+)", first)
    if not match:
        return REFUSAL
    text = json.loads(match[2])
    body = re.sub(r"^## P\d{2} - [^\n]*\n", "", text)
    words = body.split()[:78]
    return " ".join(words + [match[1]]) if words else REFUSAL
