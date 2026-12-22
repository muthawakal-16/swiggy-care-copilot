"""Exact span tracking, small JSON vector stores and exhaustive cosine retrieval."""
import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from src.common import OUT, RAW
from src.embeddings import embed, embed_one

STORE = OUT / "policies.json"
FIXED = OUT / "policies_200.json"


def section_chunks(text):
    headings = list(re.finditer(r"^## (P\d{2}) - ", text, re.M))
    sections = []
    for i, m in enumerate(headings):
        end = headings[i + 1].start() if i + 1 < len(headings) else len(text)
        original = text[m.start():end].rstrip()
        sections.append({"id": m[1], "text": original, "start": m.start(),
                         "end": m.start() + len(original)})
    return sections


def fixed_chunks(text, size=200):
    if size < 1:
        raise ValueError("Chunk size must be positive")
    sections = section_chunks(text)
    result = []
    for i, start in enumerate(range(0, len(text), size), 1):
        end = min(start + size, len(text))
        overlaps = [s["id"] for s in sections if s["start"] < end and s["end"] > start]
        result.append({"id": f"F{i:02}", "text": text[start:end], "start": start,
                       "end": end, "overlap": overlaps})
    return result


def cosine_sim(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    denominator = np.sqrt(a @ a) * np.sqrt(b @ b)
    return float((a @ b) / denominator) if denominator else 0.0


def build_stores():
    text = (RAW / "policies.md").read_text(encoding="utf-8")
    for path, chunks in [(STORE, section_chunks(text)), (FIXED, fixed_chunks(text))]:
        vectors = embed([c["text"] for c in chunks])
        assert vectors.shape == (len(chunks), 384)
        for chunk, v in zip(chunks, vectors):
            chunk["vector"] = v.tolist()
        path.write_text(json.dumps(chunks, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    load_store.cache_clear()


@lru_cache(maxsize=2)
def load_store(path=STORE):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def retrieve(query, k=3, store=STORE):
    chunks = load_store(store) if isinstance(store, (str, Path)) else store
    q = embed_one(query)
    results = [{"id": c["id"], "text": c["text"], "score": cosine_sim(q, c["vector"])}
               for c in chunks]
    return sorted(results, key=lambda r: -r["score"])[:max(0, k)]


def keywords(query, k=3):
    def words(s):
        return set(re.findall(r"[a-z0-9]+", s.lower())) - ENGLISH_STOP_WORDS
    terms = words(query)
    scored = [{"id": c["id"], "score": len(terms & words(c["text"]))} for c in load_store()]
    return sorted(scored, key=lambda r: -r["score"])[:k]

# Between the highest out-of-domain score and the lowest in-domain score.
MIN_SCORE = 0.20


def answer(query):
    from src.llm import build_prompt, mock_llm
    chunks = retrieve(query)
    if not chunks or chunks[0]["score"] < MIN_SCORE:
        chunks = []
    return mock_llm(build_prompt(query, chunks, []))


if __name__ == "__main__":
    from src.rag_eval import evaluate
    build_stores()
    evaluate()
