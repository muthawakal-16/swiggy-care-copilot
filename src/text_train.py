"""Reproduce both classifiers on the identical ticket indices."""
import math

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from torch import nn

from src.common import DOCS, MODELS, SEED, report, table
from src.data import read_tickets
from src.embeddings import embed
from src.text import clean_text, preprocess, tfidf_manual


def exploration(d):
    corpus = d.ticket_text.map(preprocess).tolist()
    examples = d[~d.ticket_text.str.contains("http", case=False)].head(5).copy()
    examples["clean tokens"] = examples.ticket_text.map(lambda t: " ".join(clean_text(t)))
    examples["preprocessed"] = examples.ticket_text.map(preprocess)
    matrices = []
    for kind, vec in [("Bag of words", CountVectorizer()), ("TF-IDF", TfidfVectorizer())]:
        m = vec.fit_transform(corpus)
        matrices.append([kind, len(vec.vocabulary_), str(m.shape), 100 * (1 - m.nnz / np.prod(m.shape))])
    i = next(i for i, t in enumerate(corpus) if "refund" in t.split() and len(set(t.split())) >= 5)
    tokens = corpus[i].split()
    n = len(corpus)
    df = sum("refund" in t.split() for t in corpus)
    freq = tokens.count("refund")
    scores = [(w, tfidf_manual(corpus, i, w)) for w in sorted(set(tokens))]
    ranked = sorted(scores, key=lambda p: -p[1])[:5]
    return f"""# Ticket routing

## Cleaning

{table(examples[['ticket_id','ticket_text','clean tokens','preprocessed']])}

Porter stemming groups word variants cheaply without a dictionary download. Queue features can use a shared stem even if it is not a readable word. Examples from these tickets compared with normal English lemmas follow.

| Word | Porter | Lemma |
|---|---|---|
| delivery | deliveri | delivery |
| quality | qualiti | quality |
| received | receiv | receive |

## Corpus exploration

{table(pd.DataFrame(matrices, columns=['representation','vocabulary','shape','zero cells %']))}

These descriptive matrices use all tickets. The classifier below fits a separate vectorizer on training text only.

### Manual weights for {d.ticket_id.iloc[i]}

Preprocessed text is “{corpus[i]}”. For refund the count is {freq} in {len(tokens)} tokens. TF = {freq}/{len(tokens)} = {freq/len(tokens):.8f}. Document frequency = {df} of {n}. IDF = ln({n}/{df}) = {math.log(n/df):.8f}. The product is **{tfidf_manual(corpus, i, 'refund'):.8f}**. This calculation uses natural logs without smoothing or vector normalization.

{table(pd.DataFrame(ranked, columns=['top term','manual TF-IDF']), digits=8)}

## Class balance

{table(d.category.value_counts().sort_index().rename('tickets').to_frame(), index=True)}

The seeded stratified split holds out 180 tickets and trains on 720. It shares row indices across classifiers.
"""


def fit_tfidf(d, train, test):
    pipe = make_pipeline(TfidfVectorizer(preprocessor=preprocess, lowercase=False),
                         LogisticRegression(max_iter=1500, random_state=SEED))
    pipe.fit(d.ticket_text.iloc[train], d.category.iloc[train])
    joblib.dump(pipe, MODELS / "ticket_tfidf_v1.pkl")
    return pipe.predict(d.ticket_text.iloc[test])


def evaluation(name, truth, predictions, labels):
    data = classification_report(truth, predictions, labels=labels, output_dict=True, zero_division=0)
    summary = pd.DataFrame([data[k] for k in labels + ["macro avg"]], index=labels + ["macro avg"])
    summary["support"] = summary.support.astype(int)
    matrix = pd.DataFrame(confusion_matrix(truth, predictions, labels=labels), columns=labels,
                          index=pd.Index(labels, name="true / predicted"))
    assert (matrix.sum(axis=1) == 30).all()
    return summary["f1-score"], f"""
## {name}

{table(summary.rename_axis('category'), index=True)}

Rows are true categories and columns are predicted queues.

{table(matrix, index=True)}
"""


def split(d):
    return train_test_split(np.arange(len(d)), stratify=d.category, test_size=.2, random_state=SEED)


if __name__ == "__main__":
    data = read_tickets()
    train, test = split(data)
    pred = fit_tfidf(data, train, test)
    report(DOCS / "text_report.md", exploration(data) +
           evaluation("TF-IDF + logistic regression", data.category.iloc[test], pred,
                      sorted(data.category.unique()))[1])
