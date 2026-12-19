"""LDA topic modelling over farmer queries (training data only)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.preprocessing.pipeline import STOPWORDS, batch_model_text, content_tokens
from src.utils.config import MODELS, RANDOM_STATE

LDA_PATH = MODELS / "lda.joblib"
LDA_META = MODELS / "lda_meta.json"

EXTRA_STOP = STOPWORDS | {
    "template", "query", "farmer", "asked", "asking", "ask", "please", "sir",
    "madam", "tell", "give", "need", "want", "know", "information", "info",
    "regarding", "about", "crop", "kisan", "ji", "hai", "ki", "ka", "ke", "ko",
}


def _docs(df: pd.DataFrame):
    """Return (text_series, positional_indices) for usable rows."""
    mask = (~df["is_template"].fillna(False).astype(bool)) & \
           (~df["query_corrupt"].fillna(False).astype(bool))
    usable = df[mask].copy()
    texts = pd.Series(batch_model_text(usable["query_clean"]), index=usable.index)
    texts = texts.map(lambda t: " ".join(
        w for w in content_tokens(t) if w not in EXTRA_STOP and len(w) > 2
    ))
    keep = texts.str.len() > 0
    texts = texts[keep]
    positions = texts.index.to_numpy()
    return texts, positions


def build(df: pd.DataFrame, n_topics: int = 12, max_docs: int = 60_000,
          verbose: bool = True) -> dict:
    t0 = time.time()
    docs, _ = _docs(df)
    docs = docs[docs.str.len() > 0]
    if len(docs) > max_docs:
        docs = docs.sample(max_docs, random_state=RANDOM_STATE)
    if verbose:
        print(f"[lda] docs={len(docs):,} (templates excluded)")

    vec = CountVectorizer(min_df=5, max_df=0.5, max_features=20_000,
                          token_pattern=r"(?u)\b[a-z][a-z]+\b")
    X = vec.fit_transform(docs)
    if verbose:
        print(f"[lda] doc-term={X.shape} build={time.time()-t0:.1f}s")

    lda = LatentDirichletAllocation(
        n_components=n_topics, max_iter=12, learning_method="batch",
        random_state=RANDOM_STATE, n_jobs=-1, doc_topic_prior=0.1,
        topic_word_prior=0.01,
    )
    t1 = time.time()
    doc_topic = lda.fit_transform(X)
    fit_s = time.time() - t1

    vocab = np.array(vec.get_feature_names_out())
    topics = []
    for i, comp in enumerate(lda.components_):
        top = vocab[np.argsort(-comp)[:12]]
        topics.append({"id": i, "keywords": [str(w) for w in top]})

    joblib.dump({"lda": lda, "vectorizer": vec, "topics": topics}, LDA_PATH)

    assign = doc_topic.argmax(axis=1)
    reps: dict[int, list[str]] = {}
    for tid in range(n_topics):
        mask = assign == tid
        if not mask.any():
            reps[tid] = []
            continue
        strength = doc_topic[mask, tid]
        order = np.argsort(-strength)[:5]
        idx = np.where(mask)[0][order]
        reps[tid] = [docs.iloc[int(i)][:160] for i in idx]

    meta = {
        "n_topics": n_topics,
        "n_docs": int(len(docs)),
        "vocab_size": int(len(vocab)),
        "fit_seconds": round(fit_s, 1),
        "total_seconds": round(time.time() - t0, 1),
        "topics": topics,
        "representative": {str(k): v for k, v in reps.items()},
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    LDA_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if verbose:
        print(f"[lda] fit {fit_s:.1f}s -> {LDA_PATH.name}")
        for t in topics[:6]:
            print(f"   topic {t['id']}: {', '.join(t['keywords'][:8])}")
    return meta


# ------------------------------------------------------------------ inference
_CACHE: dict = {}


def load():
    if "obj" in _CACHE:
        return _CACHE["obj"], _CACHE["meta"]
    if not LDA_PATH.exists():
        raise FileNotFoundError("LDA model missing. Run the training pipeline.")
    obj = joblib.load(LDA_PATH)
    meta = json.loads(LDA_META.read_text(encoding="utf-8"))
    _CACHE.update({"obj": obj, "meta": meta})
    return obj, meta


def infer_topic(text: str) -> dict:
    obj, meta = load()
    lda, vec = obj["lda"], obj["vectorizer"]
    cleaned = " ".join(w for w in content_tokens(text) if w not in EXTRA_STOP)
    X = vec.transform([cleaned])
    if X.nnz == 0:
        return {"topic_id": None, "keywords": [], "distribution": []}
    dist = lda.transform(X)[0]
    tid = int(dist.argmax())
    return {
        "topic_id": tid,
        "keywords": meta["topics"][tid]["keywords"],
        "score": float(dist[tid]),
        "distribution": [{"topic": i, "weight": float(w)}
                         for i, w in enumerate(dist)],
    }


def assign_topics(df: pd.DataFrame) -> pd.DataFrame:
    """Attach dominant topic + weight to every row (for trend analysis)."""
    obj, meta = load()
    lda, vec = obj["lda"], obj["vectorizer"]
    df = df.reset_index(drop=True).copy()
    mask = (~df["is_template"].fillna(False).astype(bool)) & \
           (~df["query_corrupt"].fillna(False).astype(bool))
    usable = df[mask].copy()
    texts = pd.Series(batch_model_text(usable["query_clean"]), index=usable.index)
    texts = texts.map(lambda t: " ".join(
        w for w in content_tokens(t) if w not in EXTRA_STOP and len(w) > 2
    ))
    keep = texts.str.len() > 0
    texts = texts[keep]
    positions = list(texts.index.to_numpy())
    X = vec.transform(list(texts))
    dist = lda.transform(X)
    out = df.copy()
    out["topic_id"] = pd.NA
    out["topic_weight"] = pd.NA
    out.iloc[positions, out.columns.get_loc("topic_id")] = dist.argmax(axis=1)
    out.iloc[positions, out.columns.get_loc("topic_weight")] = dist.max(axis=1)
    return out
