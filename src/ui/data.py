"""Cached data access for the Streamlit UI.

Everything heavy is loaded once per process and shared across pages.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.data.loader import ensure_processed, ensure_query_index
from src.utils.config import METRICS, MODELS


@st.cache_data(show_spinner="Loading dataset…")
def train_df() -> pd.DataFrame:
    return ensure_processed("train")


@st.cache_data(show_spinner=False)
def test_df() -> pd.DataFrame:
    return ensure_processed("test")


@st.cache_data(show_spinner="Preparing query index…")
def query_index() -> pd.DataFrame:
    return ensure_query_index(train_df())


@st.cache_resource(show_spinner="Loading retrieval index…")
def engine():
    from src.retrieval.engine import RetrievalEngine
    return RetrievalEngine(query_index(), use_semantic=True)


@st.cache_resource(show_spinner=False)
def crops():
    from src.entities.gazetteer import build_crop_gazetteer
    return build_crop_gazetteer(train_df()["Crop_clean"].dropna())


@st.cache_data(show_spinner=False)
def metrics() -> dict:
    p = METRICS / "evaluation.json"
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def validation() -> dict:
    p = METRICS / "dataset_validation.json"
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def model_meta(name: str) -> dict:
    p = MODELS / name
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


@st.cache_resource(show_spinner=False)
def lda_bundle():
    from src.topics.lda_model import load
    return load()


def artifacts_ready() -> dict:
    return {
        "classifier": (MODELS / "classifier.joblib").exists(),
        "tfidf": (MODELS / "tfidf_index.joblib").exists(),
        "lda": (MODELS / "lda.joblib").exists(),
        "embeddings": (MODELS / "embeddings.npy").exists(),
        "evaluation": (METRICS / "evaluation.json").exists(),
    }


def topic_keywords() -> dict[int, list[str]]:
    meta = model_meta("lda_meta.json")
    return {t["id"]: t["keywords"] for t in meta.get("topics", [])}
