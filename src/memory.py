"""Session-local facts, complete transcript and long-term semantic recall."""
import re
from dataclasses import dataclass, field

from src.embeddings import embed_one
from src.rag import cosine_sim

MAX_CONTEXT_TOKENS = 150


def tokens(buffer):
    return sum(len(entry["text"].split()) for entry in buffer)


@dataclass
class Memory:
    buffer: list = field(default_factory=list)
    facts: dict = field(default_factory=dict)
    vectors: list = field(default_factory=list)

    def update_facts(self, text, order_id=None):
        # Limit matches to introductions to avoid treating "from my bank" as a city.
        name = re.search(r"\b(?:I am|My name is)\s+([A-Za-z][A-Za-z'-]*)", text, re.I)
        city = re.search(r"\bfrom\s+([A-Za-z][A-Za-z'-]*)", text, re.I)
        if name and name[1].lower() not in {"from", "waiting", "still", "having", "very", "a"}:
            self.facts["name"] = name[1]
        if city and city[1].lower() not in {"my", "the", "a", "this", "your", "an"}:
            self.facts["city"] = city[1]
        if order_id:
            self.facts["order_id"] = order_id

    def record(self, text, answer):
        self.buffer.extend([{"role": "user", "text": text}, {"role": "AI", "text": answer}])
        self.vectors.append({"turn": len(self.vectors) + 1, "text": text, "vector": embed_one(text)})

    def history_for_prompt(self):
        view = []
        used = 0
        for entry in reversed(self.buffer):
            size = len(entry["text"].split())
            if used + size > MAX_CONTEXT_TOKENS:
                break
            view.append(entry.copy())
            used += size
        return view[::-1]

    def recall(self, query, k=2):
        if not self.vectors or k <= 0:
            return []
        q = embed_one(query)
        hits = [{"turn": v["turn"], "text": v["text"], "score": cosine_sim(q, v["vector"])}
                for v in self.vectors]
        return sorted(hits, key=lambda v: -v["score"])[:k]
