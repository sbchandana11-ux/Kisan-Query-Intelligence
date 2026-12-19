"""TF-IDF retrieval over deduplicated queries (classical baseline)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize as l2norm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.utils.config import MODELS, QUERY_INDEX

INDEX_PATH = MODELS / "tfidf_index.joblib"
META_PATH = MODELS / "tfidf_meta.json"


def build(query_index: pd.DataFrame, verbose: bool = True) -> dict:
    """Fit word + char TF-IDF on the deduplicated query index."""
    t0 = time.time()
    texts = query_index["query_norm"].fillna("").astype(str).tolist()

    word = TfidfVectorizer(
        ngram_range=(1, 2), min_df=2, max_df=0.55, sublinear_tf=True,
        lowercase=False, token_pattern=r"(?u)\b\w+\b", max_features=80_000,
    )
    char = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), min_df=3,
        sublinear_tf=True, lowercase=False, max_features=80_000,
    )
    Xw = word.fit_transform(texts)
    Xc = char.fit_transform(texts)
    X = hstack([Xw, Xc]).tocsr()
    X = l2norm(X)
    if verbose:
        print(f"[tfidf] docs={X.shape[0]:,} features={X.shape[1]:,} "
              f"nnz={X.nnz:,} build={time.time()-t0:.1f}s")

    joblib.dump({"word": word, "char": char, "X": X}, INDEX_PATH)
    meta = {
        "n_docs": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "nnz": int(X.nnz),
        "build_seconds": round(time.time() - t0, 2),
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if verbose:
        print(f"[tfidf] saved -> {INDEX_PATH.name}")
    return meta


class TfidfRetriever:
    def __init__(self, index_df: pd.DataFrame):
        if not INDEX_PATH.exists():
            raise FileNotFoundError(
                "TF-IDF index missing. Run: python -m src.pipelines.train_all"
            )
        obj = joblib.load(INDEX_PATH)
        self.word = obj["word"]
        self.char = obj["char"]
        self.X = obj["X"]
        self.df = index_df.reset_index(drop=True)
        self.meta = json.loads(META_PATH.read_text(encoding="utf-8"))
        if len(self.df) != self.X.shape[0]:
            raise ValueError(
                f"Index/doc mismatch: {self.X.shape[0]} vs {len(self.df)}. Rebuild the index."
            )

    def transform(self, text: str):
        Xq = hstack([self.word.transform([text]), self.char.transform([text])]).tocsr()
        return l2norm(Xq)

    def search(self, text: str, top_k: int = 5) -> tuple[np.ndarray, np.ndarray, float]:
        t0 = time.time()
        Xq = self.transform(text)
        scores = (self.X @ Xq.T).toarray().ravel()
        k = min(top_k, scores.shape[0])
        idx = np.argpartition(-scores, k - 1)[:k]
        idx = idx[np.argsort(-scores[idx])]
        return idx, scores[idx], (time.time() - t0) * 1000

    def search_batch(self, texts: list[str], top_k: int = 5):
        t0 = time.time()
        Xq = l2norm(hstack([self.word.transform(texts),
                            self.char.transform(texts)]).tocsr())
        S = (self.X @ Xq.T).toarray()
        out = []
        for row in S:
            k = min(top_k, row.shape[0])
            idx = np.argpartition(-row, k - 1)[:k]
            idx = idx[np.argsort(-row[idx])]
            out.append((idx, row[idx]))
        return out, (time.time() - t0) * 1000
