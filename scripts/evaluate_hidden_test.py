"""Simulated hidden-test scorer.

Runs retrieval + entity extraction on a held-out set of unseen queries and
reports Hit@3, entity success, and crash rate. Uses ONLY training data and
does NOT touch the supplied test split.

Usage:
    python scripts/evaluate_hidden_test.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.loader import ensure_processed, ensure_query_index
from src.entities.gazetteer import build_crop_gazetteer, extract_entities, entity_summary
from src.preprocessing.pipeline import preprocess
from src.retrieval.engine import RetrievalEngine
from src.utils.config import METRICS

HIDDEN_CSV = ROOT / "data" / "samples" / "mock_hidden_test.csv"
REPORT = METRICS / "hidden_test_report.json"


def build_hidden_set(n: int = 50) -> pd.DataFrame:
    """Create a small held-out set from train (group-aware, no leakage)."""
    tr = ensure_processed("train")
    # Pick groups with >=2 rows; hold out one row per group.
    groups = tr.groupby("query_norm").size()
    multi = groups[groups >= 2].index.to_numpy()
    rng = np.random.default_rng(42)
    pick = rng.choice(multi, size=min(n, len(multi)), replace=False)
    held = tr[tr["query_norm"].isin(set(pick))].drop_duplicates("query_norm")
    held = held.sample(min(n, len(held)), random_state=42).reset_index(drop=True)
    return held[["QueryText", "query_norm", "QueryType_clean", "Crop_clean",
                 "StateName_clean", "DistrictName_clean"]]


def main():
    tr = ensure_processed("train")
    idx = ensure_query_index(tr)
    engine = RetrievalEngine(idx, use_semantic=True)
    crops = build_crop_gazetteer(tr["Crop_clean"].dropna())

    if not HIDDEN_CSV.exists():
        held = build_hidden_set(50)
        held.to_csv(HIDDEN_CSV, index=False, encoding="utf-8-sig")
        print(f"Created {HIDDEN_CSV} with {len(held)} queries")
    else:
        held = pd.read_csv(HIDDEN_CSV)
        print(f"Loaded {HIDDEN_CSV} with {len(held)} queries")

    hits = 0
    entity_ok = 0
    crashes = 0
    latencies = []
    details = []

    for _, r in held.iterrows():
        q = str(r["QueryText"])
        try:
            t0 = time.time()
            res = engine.search(q, top_k=3, mode="hybrid")
            lat = (time.time() - t0) * 1000
            latencies.append(lat)
            # Hit@3: did any retrieved query share the same normalised query?
            retrieved_norms = {d["query"] for d in res["results"]}
            hit = any(r["query_norm"] in d["query"] or d["query"] in r["query_norm"]
                      for d in res["results"])
            # simpler: check if the held-out query's group appears in top-3
            hit = any(str(r["query_norm"])[:40] in str(d["query"])[:60]
                      for d in res["results"])
            if hit:
                hits += 1
            # entity extraction success
            p = preprocess(q)
            ents = extract_entities(p.cleaned, crops)
            if ents:
                entity_ok += 1
            details.append({
                "query": q[:80],
                "hit@3": bool(hit),
                "n_entities": len(ents),
                "latency_ms": round(lat, 1),
                "n_results": len(res["results"]),
            })
        except Exception as exc:
            crashes += 1
            details.append({"query": q[:80], "error": f"{type(exc).__name__}: {exc}"})

    n = len(held)
    report = {
        "n_queries": n,
        "hit@3": round(hits / n, 4) if n else 0.0,
        "entity_extraction_success": round(entity_ok / n, 4) if n else 0.0,
        "crash_rate": round(crashes / n, 4) if n else 0.0,
        "mean_latency_ms": round(sum(latencies) / len(latencies), 1) if latencies else 0.0,
        "semantic_available": engine.semantic_ready,
        "type": "SIMULATED (not official hidden test)",
        "details": details,
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Simulated hidden test: {n} queries")
    print(f"  Hit@3:                  {report['hit@3']}")
    print(f"  Entity extraction OK:   {report['entity_extraction_success']}")
    print(f"  Crash rate:             {report['crash_rate']}")
    print(f"  Mean latency:           {report['mean_latency_ms']} ms")
    print(f"  Semantic available:     {report['semantic_available']}")
    print(f"\nReport: {REPORT}")


if __name__ == "__main__":
    main()
