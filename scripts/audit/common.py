"""Shared read-only loaders for the audit. Never writes to data/raw."""
from __future__ import annotations

import os

import pandas as pd

RAW = {
    "train": "data/raw/train-00000-of-00001.parquet",
    "test": "data/raw/test-00000-of-00001.parquet",
}


def load(split: str) -> pd.DataFrame:
    path = RAW[split]
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    df = pd.read_parquet(path, engine="pyarrow")
    # keep string columns as object-ish python strings, do not mutate source
    return df


def text_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if df[c].dtype == object or str(df[c].dtype).startswith("str")]
