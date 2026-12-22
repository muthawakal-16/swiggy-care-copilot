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
