"""Paths and settings shared by every script in this package.

This package lives next to the event-study pipeline so that it can reuse its
helpers (``pipeline/utils.py``), its data and its chronological split.
Nothing here writes into ``pipeline/``: everything is written below ``sequence_llm_kg/``.
"""

import sys
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parents[1]          # .../news-impact-analysis/sequence_llm_kg
REPO_DIR = PKG_DIR.parent                               # .../news-impact-analysis
PIPELINE_DIR = REPO_DIR / "pipeline"                   # pipeline scripts and utils.py
PIPELINE_DATA_DIR = PIPELINE_DIR / "datasets"                # news.csv, historical_impacts_values.csv, manifests
PIPELINE_OUT_DIR = PIPELINE_DIR / "outputs"                  # pipeline events.csv, metrics, predictions

# Large or derived local data (git-ignored, never committed).
DATA_DIR = PKG_DIR / "data"
EVENTS_FILE = DATA_DIR / "top10_events.parquet"        # one row per company-day event (the sample unit)
HEADLINES_FILE = DATA_DIR / "top10_headlines.parquet"  # one row per headline (RAG retrieval corpus)
CACHE_DIR = PKG_DIR / "cache"                           # LLM responses, embeddings, fetched articles

# Small result files (committed).
OUT_DIR = PKG_DIR / "outputs"
METRICS_DIR = OUT_DIR / "metrics"
PRED_DIR = OUT_DIR / "predictions"
FIG_DIR = OUT_DIR / "figures"
LOG_DIR = OUT_DIR / "logs"
QA_DIR = OUT_DIR / "qa_runs"
KG_DIR = PKG_DIR / "kg"

SEED = 42
IIS_CLASSES = list(range(-3, 4))  # the Information Impact Score, -3 .. +3
CLASS_OFFSET = 3                  # IIS -3 .. +3 <-> class index 0 .. 6
SPLITS = ["train", "val", "test"]
PARTITION_TO_SPLIT = {"inner_train": "train", "validation": "val", "test": "test"}

# Make the pipeline helpers importable as ``utils`` (clean_text, map_to_event_date, build_mlp, ...).
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))
if str(PKG_DIR) not in sys.path:
    sys.path.insert(0, str(PKG_DIR))


def ensure_dirs():
    for d in (DATA_DIR, CACHE_DIR, METRICS_DIR, PRED_DIR, FIG_DIR, LOG_DIR, QA_DIR):
        d.mkdir(parents=True, exist_ok=True)
