# Swiggy Care Copilot

## Overview

A local Python project for synthetic order risk, ticket triage and policy lookup. It contains no actual customer records. Amounts use INR.

## Setup

Use Python 3.12 in a fresh virtual environment. On Apple Silicon install libomp with Homebrew first. On Linux install the CPU wheel of torch 2.8.0 before installing requirements.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## How to reproduce

Run from the repository root in this order.

```sh
python src/generate_data.py
python -m src.data
python -m src.features
python -m src.segments
python -m src.train
python -m src.text
python -m src.rag
python -m src.agent
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

With the server running, in a second activated terminal run `python -m src.api_log`.

## Repository layout

Raw inputs are in `data/raw`. Derived tables and indexes are in `data/processed`. See `src` for reusable code, `models` for fitted artifacts, `prompts` for instructions, `docs` for results, `tests` for checks and `notebooks` for optional exploration. The localhost entry point is `app.py`.

## Versions used

Python 3.12.16, NumPy 2.3.5, pandas 2.2.3. The supplied generator is restored from pasted Markdown, including the single plain URL format string for a ticket. Its seed is 2604. Splits and model seeds use 42.
