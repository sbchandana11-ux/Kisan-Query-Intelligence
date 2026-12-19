"""Dataset loading, cleaning to a processed cache, and query indexing."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.utils.config import (PROCESSED_TEST, PROCESSED_TRAIN, QUERY_INDEX,
                              SENTINELS, TEST_PARQUET, TRAIN_PARQUET)
from src.utils.text import clean_text, normalize_text

# ------------------------------------------------------------------ template
# "Farmer asked query on Weather" / "Farmer asked query on Mandi details"
TEMPLATE_RE = re.compile(
    r"^\s*farmer\s+asked\s+query\s+on\s+(?P<val>.+?)\s*$", re.IGNORECASE
)


def mask_template(text: str) -> tuple[str, str | None]:
    """Return (masked_text, template_value_or_None).

    The template value is a direct leak of QueryType, so it is removed from the
    modelling text but preserved in its own column for analysis.
    """
    if not isinstance(text, str):
        return "", None
    m = TEMPLATE_RE.match(text)
    if not m:
        return text, None
    val = m.group("val").strip()
    # Keep the value as a weak hint but strip the boilerplate wrapper.
    return f"template {val}", val


def _is_sentinel(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.strip().str.lower()
    return s.isin(SENTINELS)


def _clean_category(series: pd.Series) -> pd.Series:
    """Strip whitespace, collapse internal spaces, and map sentinels to NA."""
    s = series.astype(str).map(clean_text)
    s = s.str.replace(r"\s+", " ", regex=True).str.strip()
    s = s.where(~_is_sentinel(s), pd.NA)
    return s


def load_raw(split: str) -> pd.DataFrame:
    path = TRAIN_PARQUET if split == "train" else TEST_PARQUET
    if not path.exists():
        raise FileNotFoundError(f"Missing dataset file: {path}")
    return pd.read_parquet(path, engine="pyarrow")


def build_processed(df: pd.DataFrame, split: str) -> pd.DataFrame:
    """Add cleaned/normalised columns and typed date fields."""
    out = df.copy()

    # ---- text fields
    out["query_clean"] = out["QueryText"].map(clean_text)
    out["answer_clean"] = out["KccAns"].map(clean_text)
    out["answer_en_clean"] = out["KccAns_eng"].map(clean_text)

    masked = out["query_clean"].map(mask_template)
    out["query_masked"] = [m[0] for m in masked]
    out["template_value"] = [m[1] for m in masked]
    out["is_template"] = out["template_value"].notna()

    out["query_norm"] = out["query_masked"].map(normalize_text)
    # Rows whose text was destroyed into '?' runs are flagged, not repaired.
    q = out["query_clean"]
    qratio = q.str.count(r"\?").div(
        (q.str.count(r"\?").add(q.str.replace(r"\?", "", regex=True).str.len())).replace(0, 1)
    )
    out["query_corrupt"] = (qratio > 0.5) | (out["query_norm"].str.len() < 3)

    # ---- categoricals: whitespace + sentinel handling
    for col in ("BlockName", "Category", "Crop", "DistrictName", "QueryType",
                "Season", "Sector", "StateName"):
        out[f"{col}_clean"] = _clean_category(out[col])

    # ---- dates
    dt = pd.to_datetime(out["CreatedOn"], errors="coerce", format="mixed")
    out["created_dt"] = dt
    out["year_i"] = dt.dt.year.astype("Int64")
    out["month_i"] = dt.dt.month.astype("Int64")
    out["ym"] = dt.dt.to_period("M").astype(str).where(dt.notna(), pd.NA)

    # ---- answer quality flag
    a = out["answer_clean"].str.lower()
    out["answer_missing"] = a.isin({"", "na", "n/a", "nil", "none"})

    keep = [
        "KCCCallID", "QueryText", "KccAns", "KccAns_eng",
        "query_clean", "answer_clean", "answer_en_clean",
        "query_masked", "template_value", "is_template",
        "query_norm", "query_corrupt",
        "BlockName_clean", "Category_clean", "Crop_clean", "DistrictName_clean",
        "QueryType_clean", "Season_clean", "Sector_clean", "StateName_clean",
        "created_dt", "year_i", "month_i", "ym",
        "answer_missing",
    ]
    return out[keep]


def ensure_processed(split: str, force: bool = False) -> pd.DataFrame:
    """Load processed cache, building it from raw if absent."""
    path = PROCESSED_TRAIN if split == "train" else PROCESSED_TEST
    if path.exists() and not force:
        return pd.read_parquet(path, engine="pyarrow")
    df = build_processed(load_raw(split), split)
    df.to_parquet(path, index=False, compression="snappy")
    return df


# ------------------------------------------------------------------ index
def build_query_index(train: pd.DataFrame) -> pd.DataFrame:
    """One row per distinct normalised query.

    Each distinct query keeps its most frequent answer plus the modal metadata,
    so retrieval never returns the same normalised query twice.
    """
    usable = train[
        (~train["query_corrupt"])
        & (train["query_norm"].str.len() > 0)
        & (~train["answer_missing"])
    ].copy()

    agg = (
        usable.groupby("query_norm", sort=False)
        .agg(
            n_rows=("query_norm", "size"),
            query_display=("query_clean", "first"),
            answer=("answer_clean", lambda s: s.value_counts().index[0]),
            answer_en=("answer_en_clean", lambda s: next(
                (v for v in s if isinstance(v, str) and v.strip()), "")),
            crop=("Crop_clean", lambda s: _mode_or_na(s)),
            category=("Category_clean", lambda s: _mode_or_na(s)),
            query_type=("QueryType_clean", lambda s: _mode_or_na(s)),
            state=("StateName_clean", lambda s: _mode_or_na(s)),
            district=("DistrictName_clean", lambda s: _mode_or_na(s)),
            season=("Season_clean", lambda s: _mode_or_na(s)),
            year=("year_i", lambda s: _mode_or_na(s)),
        )
        .reset_index()
    )
    agg["doc_id"] = range(len(agg))
    return agg


def _mode_or_na(s: pd.Series):
    v = s.dropna()
    if v.empty:
        return pd.NA
    m = v.mode()
    return m.iloc[0] if not m.empty else pd.NA


def ensure_query_index(train: pd.DataFrame, force: bool = False) -> pd.DataFrame:
    if QUERY_INDEX.exists() and not force:
        return pd.read_parquet(QUERY_INDEX, engine="pyarrow")
    idx = build_query_index(train)
    idx.to_parquet(QUERY_INDEX, index=False, compression="snappy")
    return idx
