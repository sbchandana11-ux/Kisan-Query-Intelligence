"""Semantic retrieval using a small multilingual sentence-transformer.

Designed to degrade gracefully: if sentence-transformers or the model weights
are unavailable, `available()` returns False and the app falls back to TF-IDF
only. No results are ever faked.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
torch.set_num_threads(8)
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.utils.config import EMBED_BATCH, EMBED_MODEL, MODELS

EMB_PATH = MODELS / "embeddings.npy"
EMB_META = MODELS / "embeddings_meta.json"

_MODEL = None
_MODEL_ERROR: str | None = None


def available() -> bool:
    """True if embeddings exist on disk and the library imports."""
    if not EMB_PATH.exists():
        return False
    try:
        import sentence_transformers  # noqa: F401
        return True
    except Exception:
        return False


def load_model(allow_download: bool = True):
    """Load the sentence-transformer once per process."""
    global _MODEL, _MODEL_ERROR
    if _MODEL is not None:
        return _MODEL
    if not allow_download:
        return None
    try:
        from sentence_transformers import SentenceTransformer
        _MODEL = SentenceTransformer(EMBED_MODEL, device="cpu")
        return _MODEL
    except Exception as exc:  # pragma: no cover - environment dependent
        _MODEL_ERROR = f"{type(exc).__name__}: {exc}"
        return None


def model_error() -> str | None:
    return _MODEL_ERROR


def build(query_index: pd.DataFrame, verbose: bool = True,
          limit: int | None = None) -> dict:
    """Encode all deduplicated queries and persist the matrix."""
    model = load_model()
    if model is None:
        raise RuntimeError(f"Embedding model unavailable: {_MODEL_ERROR}")

    texts = query_index["query_norm"].fillna("").astype(str).tolist()
    if limit:
        texts = texts[:limit]

    t0 = time.time()
    vecs = model.encode(
        texts,
        batch_size=128,
        normalize_embeddings=True,
        show_progress_bar=verbose,
        convert_to_numpy=True,
    ).astype("float32")
    dt = time.time() - t0

    np.save(EMB_PATH, vecs)
    meta = {
        "model": EMBED_MODEL,
        "n_docs": int(vecs.shape[0]),
        "dim": int(vecs.shape[1]),
        "seconds": round(dt, 1),
        "docs_per_second": round(len(texts) / max(dt, 1e-6), 1),
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    EMB_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if verbose:
        print(f"[semantic] {vecs.shape} in {dt:.1f}s "
              f"({meta['docs_per_second']} docs/s) -> {EMB_PATH.name}")
    return meta


class SemanticRetriever:
    def __init__(self, index_df: pd.DataFrame):
        if not EMB_PATH.exists():
            raise FileNotFoundError("Semantic embeddings missing.")
        self.df = index_df.reset_index(drop=True)
        self.E = np.load(EMB_PATH)
        self.meta = json.loads(EMB_META.read_text(encoding="utf-8"))
        if len(self.df) != self.E.shape[0]:
            raise ValueError(
                f"Embedding/doc mismatch: {self.E.shape[0]} vs {len(self.df)}."
            )
        self.model = load_model()
        if self.model is None:
            raise RuntimeError(f"Model unavailable: {_MODEL_ERROR}")

    def encode(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(
            texts, batch_size=128, normalize_embeddings=True,
            show_progress_bar=False, convert_to_numpy=True,
        ).astype("float32")

    def search(self, text: str, top_k: int = 5):
        t0 = time.time()
        q = self.encode([text])[0]
        scores = self.E @ q
        k = min(top_k, scores.shape[0])
        idx = np.argpartition(-scores, k - 1)[:k]
        idx = idx[np.argsort(-scores[idx])]
        return idx, scores[idx], (time.time() - t0) * 1000

    def search_batch(self, texts: list[str], top_k: int = 5):
        t0 = time.time()
        Q = self.encode(texts)
        S = Q @ self.E.T
        out = []
        for row in S:
            k = min(top_k, row.shape[0])
            idx = np.argpartition(-row, k - 1)[:k]
            idx = idx[np.argsort(-row[idx])]
            out.append((idx, row[idx]))
        return out, (time.time() - t0) * 1000


def similarity(text_a: str, text_b: str) -> float | None:
    """Cosine similarity between two strings, or None if model unavailable."""
    model = load_model()
    if model is None:
        return None
    v = model.encode([text_a, text_b], normalize_embeddings=True,
                     show_progress_bar=False, convert_to_numpy=True)
    return float(np.dot(v[0], v[1]))
