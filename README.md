# Swiggy Care Copilot

## Overview

This local Python system prioritises completed deliveries for care review, routes incoming tickets to six queues and quotes a synthetic policy handbook. It keeps conversation history per session. The data and rules are synthetic. This is an educational project with no connection to a live ordering or payments system.

For example, ORD000266 was promised in 30 minutes and arrived in 134. The agent looks up the 104-minute delay and returns an INR 100 wallet credit under P01. A separate classifier estimates the chance of a refund request. The probability cannot change that credit.

## Setup

Use Python 3.12 on a CPU. The tested system is Linux x86-64. On an Apple Silicon Mac, run `brew install libomp` first. The pinned PyTorch build targets current platforms and excludes Intel macOS. Use a Linux x86-64 environment on an Intel Mac for the exact pins.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -c "from src.embeddings import embed; print(embed(['ready']).shape)"
```

For a smaller Linux installation, install the PyTorch 2.8.0 CPU wheel in the environment before the requirements step. The normal PyTorch wheel also runs on CPU. Both training and inference explicitly use CPU for MiniLM. The first encoding downloads the free, public all-MiniLM-L6-v2 snapshot and prints `(1, 384)`. No API key, external LLM or separate NLTK corpus is needed. After caching, set `export HF_HUB_OFFLINE=1`. An existing local copy of the same snapshot can be selected with `CARE_EMBED_MODEL`.

### Run the committed system

From the repository root in the activated shell, run the tests or start the API directly.

```sh
python -m unittest discover -s tests -v
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Use one worker. The API holds sessions in process memory. Stop the server with Ctrl+C before retraining and restart it to pick up new artifacts.

| Method and path | Input | Output |
|---|---|---|
| GET /health | No payload | Status and risk version |
| POST /predict-risk | One cleaned order with ISO date and no target | Probability, threshold and risk flag |
| POST /triage | Text field `text` | Queue and confidence |
| POST /ask | Fields `message` and `session_id` | Grounded answer and tool trace |

See `docs/api_log.md` for complete request and response bodies. The three POST routes reject invalid inputs. An unknown, correctly formatted order returns HTTP 404. Reuse a session ID only within one conversation.

## How to reproduce

The following sequence rebuilds the derived files, fitted models, reports and API log. All Python commands run from the project root. The first command regenerates only the three raw inputs. Every other step treats those inputs as read-only. The static prompt, code and this README are maintained as source text.

```sh
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
python src/generate_data.py
python -m src.data
python -m src.features
python -m src.segments
python -m src.train
python -m src.text
python -m src.rag
python -m src.agent
python -m unittest discover -s tests -v
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Leave that server open. From a second terminal in the same directory, run the following commands to issue real requests, time the two prediction modes and write `data/processed/risk_predictions.csv`.

```sh
source .venv/bin/activate
python -m src.api_log
```

Model registry dates and request timings reflect the actual run. Floating-point results can vary slightly across CPUs. If training on a different data version changes the minimum-cost threshold, training stops with a message to review the operating point before serving it.

## Repository layout

| Path | Purpose |
|---|---|
| `data/raw/` | Generated orders, tickets and the 12-policy handbook |
| `data/processed/` | Clean orders, features, customer segments, JSON policy indexes and batch scores |
| `src/data.py`, `src/eda.py`, `src/features.py` | Read, audit, describe and transform one raw source |
| `src/segments.py`, `src/train.py`, `src/predict.py` | Segment, fit, tune, evaluate and score |
| `src/text.py`, `src/text_train.py`, `src/embeddings.py` | Clean text, train the two routes and share the local encoder |
| `src/rag.py`, `src/llm.py`, `prompts/` | Retrieve evidence and extract a cited answer |
| `src/tools.py`, `src/memory.py`, `src/agent.py` | Validate, call tools and retain session context |
| `app.py`, `src/api_log.py` | Serve and exercise the localhost API |
| `models/` | Segmenter, risk versions, registry, ticket models and routing selection |
| `docs/` | Audit, exploration, modelling, text, policy, agent and HTTP evidence |
| `tests/`, `notebooks/` | Automated checks and optional exploration space |

## Versions used

Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, XGBoost CPU 3.1.3, PyTorch 2.8.0+cpu, sentence-transformers 5.2.0 and FastAPI 0.141.1. Exact direct dependencies are in `requirements.txt`. MiniLM uses revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`.

The generator uses seed 2604. The pasted brief contained Markdown escapes and rendered a plain ticket URL as a link with two integer placeholders. The runnable source restores the Python syntax and one URL placeholder. No sampling, label or policy logic was changed. Splits, clustering and stochastic learners use 42.

| Check | Observed |
|---|---|
| Raw orders | 4,080 × 21, 80 exact duplicates |
| Unique orders and customers | 4,000 and 1,048 |
| Missing ratings and ages | 169 and 195 raw, 165 and 189 after deduplication |
| Refund requests | 427 of 4,000 (10.675%) |
| High-value flag | 410 orders including eight injected extremes |
| Tickets | 900, with 150 in each category |

## Results summary

| Component | Evaluation | Result |
|---|---|---|
| Tuned XGBoost v2 | Five training folds, ROC AUC | 0.77544 ± 0.03171 |
| Tuned XGBoost v2 | Test ROC AUC | 0.79408 |
| Tuned XGBoost v2 at 0.5 | Precision / recall / F1 | 0.94444 / 0.20000 / 0.33010 |
| Review flag at 0.2 | Precision / recall / F1 | 0.39000 / 0.45882 / 0.42162 |
| Review flag at 0.2 | Test cost, INR 15 per FP and INR 120 per FN | INR 6,435 |
| TF-IDF logistic regression | Test macro-F1 | 0.95005 |
| MiniLM MLP, selected | Test macro-F1 | 0.98342 |
| Policy sections | Hit@1 / hit@3 | 10/12 (83.33%) / 11/12 (91.67%) |
| Fixed spans | Hit@1 / hit@3 | 10/12 (83.33%) / 11/12 (91.67%) |
| Keyword baseline | Hit@1 / hit@3 | 5/12 (41.67%) / 8/12 (66.67%) |
| Section answers | Correct citations / outside refusals | 10/12 and 3/3 |
| Agent | Independent scenarios | 8/8 |

## Model card

**Intended use.** Care staff can prioritise follow-up after delivery and before a complaint. Actual delivery minutes must be known. The target is a request for a refund. Eligibility, fraud and successful prevention are different outcomes.

**Data and evaluation.** The generator simulates ten cities over the first half of 2026. The order hold-out contains 800 orders and 85 positives. The ticket hold-out contains 180 messages. The results table separates threshold-free discrimination from review outcomes. At the selected threshold, staff review 100 orders, reaching 39 requests and missing 46. The cost calculation assumes every caught request could be prevented. No intervention effect was measured.

**Fairness.** The city-tier check in `docs/modelling_report.md` found the following differences at 0.2.

| Group | Test orders | Positives | Flag rate | Recall | Precision | False positive rate |
|---|---|---|---|---|---|---|
| Metro | 634 | 67 | 10.883% | 43.284% | 42.029% | 7.055% |
| Tier-2 | 166 | 18 | 18.675% | 55.556% | 32.258% | 14.189% |
| Absolute gap in percentage points | — | — | 7.79 | 12.27 | 9.77 | 7.13 |

All four gaps exceed the illustrative five-point review tolerance. Eighteen Tier-2 positives make the estimates unstable. Assess group-balanced training on later data, audit age and city intersections and retain human review.

**Limitations.** The synthetic orders can violate handbook caps. Whole-dataset cleaning and segmentation and returning customers across splits can inflate generalisation estimates. The risk model was selected by training CV, but the specified cost threshold and ticket router were selected on their respective test sets. The small retrieval evaluation also informed its cutoff. The mock quotes the first chunk, so a correct quotation can still answer the wrong question. The agent has a 150-word history view, retains all session turns locally and loses them when the process exits. It has no authentication or production privacy controls. Use synthetic inputs only.

**Oversight.** A human must review a high-risk order before any rejection, as required by P12. Route disputed eligibility, uncertain matches and conflicting evidence to care staff. The tools cannot reject claims, initiate transfers or issue credits.

## Monitoring and retraining

These are proposed operational triggers. Compare with an approved reference period and investigate data faults before retraining.

| Weekly signal | Trigger | Response |
|---|---|---|
| Mature refund-request rate | More than 2 percentage points away from 10.675% for two weeks | Retrain the risk model on recent labelled deliveries and re-estimate costs on validation data |
| Delay distribution | Median delay shifts by more than 5 minutes for two weeks | Check ETA instrumentation, then retrain risk features and the estimator if the shift is genuine |
| Ticket category mix | Any category moves by over 8 percentage points from the reference for two weeks | Label a recent sample and retrain both ticket routes |
| City-tier recall | Gap exceeds 5 percentage points with at least 100 positives per tier | Audit errors and evaluate reweighting before approving a new model |
| Handbook changes | Any policy text or threshold changes | Rebuild the index, reconcile P01 with the tool and rerun retrieval and boundary tests |

Keep the previous model available until a later untouched hold-out and human review confirm the new version.

## Versioning

The single `main` branch tracks code, requirements, tests, the static prompt, synthetic raw and processed data, small trained models and text reports together. The public encoder is downloaded once at the specified revision. Load serialized files only from a trusted checkout.

In a larger project, Git would track source, schemas, configuration, reports and DVC manifests. DVC would track immutable datasets, embeddings, mapping tables and model binaries by content. A different set of rows, ordering or imputation statistics changes the split and fitted parameters even with the same code and seed. Record the data digest, encoder revision, environment, threshold and validation results for every release.

## Responsible AI checklist

| Item | Status | Evidence or outstanding work |
|---|---|---|
| Data representativeness | not met | Generated templates and city weights have no external validation on live traffic |
| Missing data and outliers handled | met | `docs/data_audit.md` documents imputation, fences and retained records |
| Bias evaluated on all groups | not met | `docs/modelling_report.md` covers city tier only, with limited Tier-2 support |
| Stability under cross-validation | met | Five training folds and their dispersion are in `docs/modelling_report.md` |
| Explainability | met | Forest permutation and impurity results in `docs/modelling_report.md` and policy citations in `docs/rag_report.md`. Forest rankings do not explain individual XGBoost decisions |
| Privacy | met | Synthetic-only data, local inference and isolated sessions for this demo. Production retention and access controls are absent |
| Human oversight for high-risk decisions | met | Model card and P12 require human review. The agent only flags cases and has no rejection action |
| Continuous monitoring | not met | Thresholds and proposed responses are specified above. No live telemetry or automated retraining is running |
