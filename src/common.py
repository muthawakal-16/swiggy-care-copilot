"""Paths, reporting and reproducibility conventions shared by the six parts."""
from pathlib import Path
from numbers import Real, Integral

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
OUT = ROOT / "data/processed"
DOCS = ROOT / "docs"
MODELS = ROOT / "models"
SEED = 42
for directory in (OUT, DOCS, MODELS):
    directory.mkdir(parents=True, exist_ok=True)


def table(df, *, index=False, digits=5):
    def display(v):
        if isinstance(v, Real) and not isinstance(v, Integral):
            return f"{v:.{digits}f}"
        return str(v).replace("|", "&#124;").replace("\n", " ")
    frame = df.reset_index() if index else df
    return frame.map(display).to_markdown(index=False, disable_numparse=True)


def report(path, content):
    text = content.strip() + "\n"
    path.write_text(text, encoding="utf-8")
    print(text)
