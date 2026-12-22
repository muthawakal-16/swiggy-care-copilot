"""Paths, reporting and reproducibility conventions shared by the six parts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
OUT = ROOT / "data/processed"
DOCS = ROOT / "docs"
MODELS = ROOT / "models"
SEED = 42
for directory in (OUT, DOCS, MODELS):
    directory.mkdir(parents=True, exist_ok=True)


def table(df, *, index=False, digits=5):
    return df.to_markdown(index=index, floatfmt=f".{digits}f")


def report(path, content):
    text = content.strip() + "\n"
    path.write_text(text, encoding="utf-8")
    print(text)
