"""Central configuration: paths, constants, design tokens."""
from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[2]

DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_SAMPLES = ROOT / "data" / "samples"

MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
METRICS = REPORTS / "metrics"
FIGURES = REPORTS / "figures"
ASSETS = ROOT / "assets"

TRAIN_PARQUET = DATA_RAW / "train-00000-of-00001.parquet"
TEST_PARQUET = DATA_RAW / "test-00000-of-00001.parquet"

PROCESSED_TRAIN = DATA_PROCESSED / "train_processed.parquet"
PROCESSED_TEST = DATA_PROCESSED / "test_processed.parquet"
QUERY_INDEX = DATA_PROCESSED / "query_index.parquet"

for _d in (DATA_PROCESSED, DATA_SAMPLES, MODELS, METRICS, FIGURES, ASSETS):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- columns
COLUMNS = [
    "BlockName", "Category", "CreatedOn", "Crop", "DistrictName", "KCCCallID",
    "KccAns", "QueryText", "QueryType", "Season", "Sector", "StateName",
    "day", "month", "year", "KccAns_eng",
]

SENTINELS = {"", "na", "n/a", "null", "none", "0", "9999", "nan", "others", "other"}

# ---------------------------------------------------------------- modelling
RANDOM_STATE = 42

# QueryType classes with at least this many rows are kept as-is; the rest
# collapse into a single "Other" class. Chosen from the observed support
# distribution so that macro-F1 is meaningful rather than noise.
MIN_CLASS_SUPPORT = 150

# Retrieval
TFIDF_MAX_FEATURES = 60_000
CHAR_MAX_FEATURES = 60_000

# Embedding model (multilingual, small). Used for semantic + hybrid retrieval.
EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
EMBED_BATCH = 32
EMBED_DIM = 384

# Hybrid weighting
HYBRID_W_TFIDF = 0.4
HYBRID_W_SEMANTIC = 0.6

# ---------------------------------------------------------------- design tokens
PALETTE = {
    "bg": "#F1F7E8",
    "surface": "#FFFFFF",
    "deep": "#123D26",
    "deep_2": "#1B5E35",
    "green": "#4C9A2A",
    "green_soft": "#DDEBD5",
    "gold": "#D6AA38",
    "gold_soft": "#F6EED6",
    "ink": "#233629",
    "muted": "#647765",
    "line": "#D5DFD7",
    "danger": "#B4472F",
    "warn": "#B8860B",
}

DISCLAIMER = (
    "Historical KCC information — not a verified current recommendation. "
    "Answers are retrieved from past Kisan Call Centre records and may be "
    "outdated, region-specific, or superseded by current advisories."
)


def env_flag(name: str, default: bool = False) -> bool:
    v = os.environ.get(name)
    if v is None:
        return default
    return v.strip().lower() in {"1", "true", "yes", "on"}
