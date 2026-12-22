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



def fit_mlp(d, train, test, labels):
    from src.text import network
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    raw = [" ".join(clean_text(t)) for t in d.ticket_text]
    vectors = embed(raw)
    assert vectors.shape == (len(d), 384)
    x = torch.from_numpy(vectors)
    y = torch.tensor([labels.index(c) for c in d.category], dtype=torch.long)
    model = network(len(labels))
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.005, weight_decay=.01)
    loss_log = []
    model.train()
    for epoch in range(1, 101):
        optimizer.zero_grad()
        logits = model(x[train])
        loss = criterion(logits, y[train])
        loss.backward()
        optimizer.step()
        if epoch % 10 == 0:
            loss_log.append([epoch, loss.item()])
    model.eval()
    with torch.inference_mode():
        pred = np.array(labels)[model(x).argmax(dim=1).numpy()]
    torch.save({"weights": model.state_dict(), "labels": labels}, MODELS / "ticket_mlp_v1.pt")
    train_f1 = f1_score(d.category.iloc[train], pred[train], average="macro")
    test_f1 = f1_score(d.category.iloc[test], pred[test], average="macro")
    return pred[test], f"""
## Neural training

Frozen all-MiniLM-L6-v2 encodes lowercased alphabetic tokens without stemming or stop-word removal. The matrix is {vectors.shape}. Full-batch training uses 384 → 96 → ReLU → dropout 0.25 → 6 raw logits, integer class indices, cross-entropy and AdamW (learning rate 0.005, weight decay 0.01). Dropout discourages reliance on any single hidden unit and weight decay constrains growing weights on repeated templates. Seed 42, CPU, 100 epochs.

{table(pd.DataFrame(loss_log, columns=['epoch','training loss']), digits=7)}

Loss moves from {loss_log[0][1]:.6f} at epoch 10 to {loss_log[-1][1]:.6f} at epoch 100 as the model fits the training templates. Evaluation with dropout disabled and no gradients gives training macro-F1 {train_f1:.5f} and test macro-F1 {test_f1:.5f}, a gap of {train_f1-test_f1:.5f} compatible with some overfitting despite regularisation. Similar templates on both sides may hide much worse performance on unfamiliar language.
"""


def error_table(d, test, predictions, winner):
    rows, seen = [], set()
    for key in [winner] + [k for k in predictions if k != winner]:
        for index, guess in zip(test, predictions[key]):
            ticket = d.iloc[index]
            text = ticket.ticket_text
            if ticket.category == guess or index in seen or "http" in text.lower():
                continue
            seen.add(index)
            parts = text.lower().split(", also ", 1)
            if len(parts) > 1:
                reason = f'The extra clause “{parts[1].split(",")[0]}” competes with the first complaint.'
            else:
                reason = f'Shared terms such as “{preprocess(text).split()[0]}” can blur the queue boundary.'
            rows.append([key, ticket.ticket_id, text, ticket.category, guess, reason])
            if len(rows) >= 5:
                break
        if len(rows) >= 5:
            break
    assert len(rows) >= 5
    return table(pd.DataFrame(rows, columns=["model","ID","ticket","true","predicted","likely cause"]))


def main():
    d = read_tickets()
    labels = sorted(d.category.unique().tolist())
    train, test = split(d)
    truth = d.category.iloc[test]
    lr = fit_tfidf(d, train, test)
    mlp, log = fit_mlp(d, train, test, labels)
    predictions = {"TF-IDF": lr, "MiniLM MLP": mlp}
    scores, details = {}, {}
    for name, pred in predictions.items():
        scores[name], details[name] = evaluation(name, truth, pred, labels)
    assert scores["TF-IDF"]["macro avg"] >= .85
    winner = max(scores, key=lambda k: scores[k]["macro avg"])
    (MODELS / "ticket_router.txt").write_text(winner + "\n")
    results = f"""
## Routing choice

{table(pd.DataFrame(scores).rename_axis('F1'), index=True)}

Select **{winner}** by higher macro-F1, giving equal weight to each queue. This choice uses the held-out results as the brief specifies, so its evaluation is optimistic and should be repeated on independent traffic. Confidence is a model probability and has not been calibrated.

## Distinct test mistakes, starting with the selected route

{error_table(d, test, predictions, winner)}
"""
    report(DOCS / "text_report.md", exploration(d) + details["TF-IDF"] + log +
           details["MiniLM MLP"] + results)
