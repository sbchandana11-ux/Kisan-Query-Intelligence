"""Unified retrieval engine: TF-IDF, semantic, and weighted hybrid."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.preprocessing.pipeline import STOPWORDS
from src.retrieval import semantic_index
from src.retrieval.tfidf_index import TfidfRetriever
from src.utils.config import HYBRID_W_SEMANTIC, HYBRID_W_TFIDF
from src.utils.text import truncate, word_tokens

MODES = ("hybrid", "tfidf", "semantic")


class RetrievalEngine:
    def __init__(self, index_df: pd.DataFrame, use_semantic: bool = True):
        self.df = index_df.reset_index(drop=True)
        self.tfidf = TfidfRetriever(self.df)
        self.semantic = None
        self.semantic_error = None
        if use_semantic:
            try:
                if semantic_index.available():
                    self.semantic = semantic_index.SemanticRetriever(self.df)
                else:
                    self.semantic_error = "Embeddings not built."
            except Exception as exc:
                self.semantic_error = f"{type(exc).__name__}: {exc}"

    @property
    def semantic_ready(self) -> bool:
        return self.semantic is not None

    # ------------------------------------------------------------ helpers
    @staticmethod
    def _keywords(text: str) -> set[str]:
        return {t for t in word_tokens(text) if t not in STOPWORDS and len(t) > 2}

    def _explain(self, query: str, doc_text: str, tfidf_score: float,
                 sem_score: float | None) -> dict:
        qk, dk = self._keywords(query), self._keywords(doc_text)
        shared = sorted(qk & dk)
        reasons = []
        if shared:
            reasons.append("shared terms: " + ", ".join(shared[:6]))
        if tfidf_score >= 0.35:
            reasons.append(f"strong lexical overlap ({tfidf_score:.2f})")
        elif tfidf_score >= 0.15:
            reasons.append(f"moderate lexical overlap ({tfidf_score:.2f})")
        if sem_score is not None:
            if sem_score >= 0.80:
                reasons.append(f"very close in embedding space ({sem_score:.2f})")
            elif sem_score >= 0.60:
                reasons.append(f"semantically related ({sem_score:.2f})")
        if not reasons:
            reasons.append("weak match on both signals")
        return {"shared_terms": shared, "reasons": reasons}

    def _row(self, i: int) -> dict:
        r = self.df.iloc[i]
        return {
            "doc_id": int(r["doc_id"]),
            "query": truncate(r["query_display"], 300),
            "answer": truncate(r["answer"], 900),
            "answer_en": truncate(r["answer_en"], 600) if isinstance(r["answer_en"], str) else "",
            "crop": None if pd.isna(r["crop"]) else str(r["crop"]),
            "query_type": None if pd.isna(r["query_type"]) else str(r["query_type"]),
            "state": None if pd.isna(r["state"]) else str(r["state"]),
            "district": None if pd.isna(r["district"]) else str(r["district"]),
            "season": None if pd.isna(r["season"]) else str(r["season"]),
            "year": None if pd.isna(r["year"]) else int(r["year"]),
            "n_rows": int(r["n_rows"]),
        }

    # ------------------------------------------------------------ search
    def search(self, query: str, top_k: int = 5, mode: str = "hybrid",
               w_tfidf: float = HYBRID_W_TFIDF,
               w_semantic: float = HYBRID_W_SEMANTIC,
               pool: int = 60) -> dict:
        """Return ranked results with per-retriever ranks and scores."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        use_sem = mode in ("hybrid", "semantic")
        if use_sem and not self.semantic_ready:
            if mode == "semantic":
                raise RuntimeError(
                    "Semantic retrieval unavailable: "
                    + (self.semantic_error or "unknown")
                )
            use_sem = False

        tf_idx, tf_sc, tf_ms = self.tfidf.search(query, top_k=pool)

        sem_idx = sem_sc = None
        sem_ms = None
        if use_sem:
            sem_idx, sem_sc, sem_ms = self.semantic.search(query, top_k=pool)

        # rank maps
        tf_rank = {int(d): r + 1 for r, d in enumerate(tf_idx)}
        sem_rank = ({int(d): r + 1 for r, d in enumerate(sem_idx)}
                    if sem_idx is not None else {})
        tf_score = {int(d): float(s) for d, s in zip(tf_idx, tf_sc)}
        sem_score = ({int(d): float(s) for d, s in zip(sem_idx, sem_sc)}
                     if sem_idx is not None else {})

        cand = set(tf_score) | set(sem_score)
        total_w = max(w_tfidf + (w_semantic if use_sem else 0.0), 1e-9)

        scored = []
        for d in cand:
            t = tf_score.get(d, 0.0)
            s = sem_score.get(d, 0.0)
            if use_sem:
                h = (w_tfidf * t + w_semantic * s) / total_w
            else:
                h = t
            scored.append((d, t, s, h))

        if mode == "tfidf":
            scored.sort(key=lambda x: -x[1])
        elif mode == "semantic":
            scored.sort(key=lambda x: -x[2])
        else:
            scored.sort(key=lambda x: -x[3])

        results = []
        for d, t, s, h in scored[:top_k]:
            row = self._row(d)
            row.update({
                "tfidf_score": round(t, 4),
                "semantic_score": round(s, 4) if use_sem else None,
                "hybrid_score": round(h, 4),
                "tfidf_rank": tf_rank.get(d),
                "semantic_rank": sem_rank.get(d),
            })
            row["explanation"] = self._explain(query, row["query"], t,
                                               s if use_sem else None)
            results.append(row)

        return {
            "results": results,
            "mode": mode,
            "semantic_used": use_sem,
            "latency_ms": {
                "tfidf": round(tf_ms, 2),
                "semantic": round(sem_ms, 2) if sem_ms is not None else None,
                "total": round((tf_ms or 0) + (sem_ms or 0), 2),
            },
            "weights": {"tfidf": w_tfidf, "semantic": w_semantic if use_sem else 0.0},
        }
