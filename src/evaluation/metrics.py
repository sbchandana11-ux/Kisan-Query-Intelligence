"""Evaluation metrics: retrieval, classification, topic coherence."""
from __future__ import annotations

import math
from collections import Counter

import numpy as np


# ------------------------------------------------------------------ retrieval
def retrieval_metrics(ranked_docs: list[list[int]], relevant: list[set[int]],
                      k_values=(1, 3, 5)) -> dict:
    """Compute P@K, Hit@K, Recall@K and MRR for ranked retrieval.

    `relevant[i]` is the set of doc ids judged relevant for query i.
    Relevance here is a PROXY (exact normalised-query match), not human judgement.
    """
    n = len(ranked_docs)
    if n == 0:
        return {}
    out: dict[str, float] = {}
    rr = 0.0
    for k in k_values:
        hits = 0.0
        prec = 0.0
        rec = 0.0
        for docs, rel in zip(ranked_docs, relevant):
            topk = docs[:k]
            found = len(set(topk) & rel)
            hits += 1.0 if found else 0.0
            prec += found / k
            rec += found / max(len(rel), 1)
        out[f"hit@{k}"] = round(hits / n, 4)
        out[f"precision@{k}"] = round(prec / n, 4)
        out[f"recall@{k}"] = round(rec / n, 4)

    for docs, rel in zip(ranked_docs, relevant):
        for rank, d in enumerate(docs, start=1):
            if d in rel:
                rr += 1.0 / rank
                break
    out["mrr"] = round(rr / n, 4)
    out["n_queries"] = n
    return out


def precision_at_k_by_label(ranked_labels: list[list[str]], k: int = 5) -> float:
    """Fraction of top-k results sharing the query's label (weaker proxy)."""
    vals = []
    for labels in ranked_labels:
        if not labels:
            continue
        target = labels[0]
        vals.append(sum(1 for l in labels[1:k] if l == target) / (k - 1))
    return round(float(np.mean(vals)), 4) if vals else 0.0


# ------------------------------------------------------------------ coherence
def npmi_coherence(topic_words: list[list[str]], tokenized_docs: list[list[str]],
                   top_n: int = 10) -> dict:
    """Normalised pointwise mutual information coherence (NPMI).

    Implemented directly so no gensim dependency is needed. Values in [-1, 1];
    higher is better. Uses sliding-window co-occurrence within documents.
    """
    if not topic_words or not tokenized_docs:
        return {"npmi": None, "per_topic": []}

    doc_sets = [set(d) for d in tokenized_docs]
    n_docs = len(doc_sets)
    # document frequency
    df: Counter = Counter()
    for s in doc_sets:
        df.update(s)

    def p(w: str) -> float:
        return (df.get(w, 0) + 1e-9) / n_docs

    # co-document frequency cache
    pair_cache: dict[tuple[str, str], int] = {}

    def pair_df(a: str, b: str) -> int:
        key = (a, b) if a <= b else (b, a)
        if key in pair_cache:
            return pair_cache[key]
        c = sum(1 for s in doc_sets if key[0] in s and key[1] in s)
        pair_cache[key] = c
        return c

    per_topic = []
    for words in topic_words:
        ws = [w for w in words[:top_n] if df.get(w, 0) > 0]
        if len(ws) < 2:
            per_topic.append(None)
            continue
        scores = []
        for i in range(len(ws)):
            for j in range(i + 1, len(ws)):
                a, b = ws[i], ws[j]
                pab = (pair_df(a, b) + 1e-9) / n_docs
                denom = -math.log(max(pab, 1e-12))
                if denom <= 0:
                    continue
                pmi = math.log(max(pab, 1e-12) / (p(a) * p(b)))
                scores.append(pmi / denom)
        per_topic.append(round(float(np.mean(scores)), 4) if scores else None)

    valid = [v for v in per_topic if v is not None]
    return {
        "npmi": round(float(np.mean(valid)), 4) if valid else None,
        "per_topic": per_topic,
        "n_topics_scored": len(valid),
    }


# ------------------------------------------------------------------ misc
def latency_summary(samples_ms: list[float]) -> dict:
    if not samples_ms:
        return {}
    a = np.asarray(samples_ms, dtype=float)
    return {
        "mean_ms": round(float(a.mean()), 2),
        "p50_ms": round(float(np.percentile(a, 50)), 2),
        "p95_ms": round(float(np.percentile(a, 95)), 2),
        "max_ms": round(float(a.max()), 2),
    }
