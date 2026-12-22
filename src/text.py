"""Ticket preparation, manual term weighting and the routing interface."""
import math
import re
from functools import lru_cache

import joblib
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from src.common import MODELS

STEMMER = PorterStemmer()


def clean_text(s):
    """Return alphabetic tokens, removing the entire reference before stripping #tags."""
    s = s.lower()
    s = re.sub(r"(?:https?://|www\.)\S+", " ", s)
    s = re.sub(r"\b(?:order\s*)?#?ord\d+\b", " ", s)
    s = re.sub(r"[@#]\w+", " ", s)
    return re.findall(r"[a-z]+", s)


def preprocess(s):
    return " ".join(STEMMER.stem(t) for t in clean_text(s) if t not in ENGLISH_STOP_WORDS)


def tfidf_manual(corpus, doc_index, term):
    """Accept whitespace-delimited strings or lists of tokens. Absent terms score zero."""
    docs = [doc.split() if isinstance(doc, str) else list(doc) for doc in corpus]
    tokens = docs[doc_index]
    if term not in tokens:
        return 0.0
    df = sum(term in doc for doc in docs)
    return tokens.count(term) / len(tokens) * math.log(len(docs) / df)

def network(classes):
    from torch import nn
    return nn.Sequential(nn.Linear(384, 96), nn.ReLU(), nn.Dropout(.25), nn.Linear(96, classes))


@lru_cache(maxsize=1)
def _router():
    choice = (MODELS / "ticket_router.txt").read_text().strip()
    if choice == "TF-IDF":
        return choice, joblib.load(MODELS / "ticket_tfidf_v1.pkl"), None
    if choice != "MiniLM MLP":
        raise ValueError("Unrecognized routing artifact")
    import torch
    state = torch.load(MODELS / "ticket_mlp_v1.pt", weights_only=True, map_location="cpu")
    model = network(len(state["labels"]))
    model.load_state_dict(state["weights"])
    return choice, model.eval(), state["labels"]


def classify_ticket(text):
    """Return the selected queue and the winning model's probability."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("A ticket is required")
    kind, model, labels = _router()
    if kind == "TF-IDF":
        probs = model.predict_proba([text])[0]
        labels = model.classes_
    else:
        import torch
        from src.embeddings import embed_one
        with torch.inference_mode():
            vector = embed_one(" ".join(clean_text(text)))
            probs = model(torch.from_numpy(vector)).softmax(0).numpy()
    i = int(probs.argmax())
    return str(labels[i]), float(probs[i])


if __name__ == "__main__":
    from src.text_train import main
    main()
