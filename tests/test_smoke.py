"""Smoke tests for Kisan Query Intelligence."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import pytest

from src.data.loader import ensure_processed
from src.entities.gazetteer import build_crop_gazetteer, extract_entities, entity_summary
from src.preprocessing.pipeline import preprocess
from src.utils.text import clean_text, normalize_text, mask_pii


def test_dataset_loads():
    tr = ensure_processed("train")
    te = ensure_processed("test")
    assert len(tr) == 109500
    assert len(te) == 500
    assert tr.shape[1] == 25


def test_cleaning_pipeline():
    out = preprocess("  Farmer asked query on Weather  ", keep_template_value=False)
    assert out.is_template is True
    assert out.model_text == "template" or out.model_text.startswith("template")
    assert "weather" not in out.normalised
    out2 = preprocess("My tomato plants have Yellow Leaves and insects. What should I do?")
    assert "tomato" in out2.normalised
    assert out2.cleaned == "My tomato plants have Yellow Leaves and insects. What should I do?"


def test_template_masking_leak():
    # The template payload must NOT survive into the classification model text.
    out = preprocess("Farmer asked query on Weather", keep_template_value=False)
    assert out.model_text == "template" or out.model_text.startswith("template")


def test_entity_extraction():
    tr = ensure_processed("train")
    crops = build_crop_gazetteer(tr["Crop_clean"].dropna())
    ents = extract_entities("white fly attack in cotton leaves turning yellow", crops)
    s = entity_summary(ents)
    assert "crop" in s and "Cotton (Kapas)" in s["crop"]
    assert "pest" in s and "Whitefly" in s["pest"]


def test_pii_masking():
    text = "call me on 9876543210 or email a@b.com visit http://x.com"
    masked = mask_pii(text)
    assert "98765XXXXX" in masked
    assert "<EMAIL>" in masked
    assert "<URL>" in masked


def test_no_raw_test_leakage():
    # The test split is never imported by any pipeline module.
    import src.classification.model as m
    import src.retrieval.tfidf_index as r
    import src.topics.lda_model as t
    for mod in (m, r, t):
        src = Path(mod.__file__).read_text(encoding="utf-8")
        assert "test_processed" not in src
        assert 'ensure_processed("test")' not in src


def test_processed_columns():
    tr = ensure_processed("train")
    for c in ("query_clean", "query_norm", "query_masked", "is_template",
              "query_corrupt", "answer_missing", "created_dt"):
        assert c in tr.columns


def test_spelling_fixes():
    out = preprocess("informetion about gehu crop forcast")
    assert "information" in out.normalised
    assert "forecast" in out.normalised
    assert any(a == "informetion" for a, _ in out.spelling_fixes)


def test_normalization_preserves_original():
    raw = "  TELL ME ABOUT WEATHER INFORMATION ?  "
    out = preprocess(raw)
    assert out.original == raw
    assert out.cleaned == "TELL ME ABOUT WEATHER INFORMATION ?"


def test_analytics_overview():
    from src.analytics import aggregate as agg
    tr = ensure_processed("train")
    o = agg.overview(tr)
    assert o["total_queries"] == 109500
    assert o["unique_queries"] > 30000
    assert 0 < o["duplicate_rate"] < 1


def test_model_artifacts_exist():
    from src.utils.config import MODELS
    assert (MODELS / "classifier.joblib").exists()
    assert (MODELS / "tfidf_index.joblib").exists()
    assert (MODELS / "lda.joblib").exists()
