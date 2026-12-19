"""Evaluation runner.

Two retrieval regimes, both leakage-controlled and both clearly labelled:

  A. SEEN-QUERY regime (exact-match relevance)
     One row per multi-row query group is held out of the index build; the
     remaining rows still produce that group's index document. Relevance is
     exact normalised-query match. This measures *duplicate detection /
     corpus coverage*, NOT human relevance.

  B. UNSEEN-QUERY regime (same-QueryType relevance)
     Entire query groups are held out, so the query text never appears in the
     index. Relevance is "shares the QueryType label". This measures topical
     generalisation and is the more meaningful of the two.

Nothing is fitted on the supplied test split.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.loader import ensure_processed, ensure_query_index
from src.evaluation.metrics import (latency_summary, npmi_coherence,
                                    retrieval_metrics)
from src.utils.config import METRICS, RANDOM_STATE

RNG = np.random.default_rng(RANDOM_STATE)


# ------------------------------------------------------------------ retrieval
def _search_tfidf(tfidf, texts, mask, top_k=10):
    from scipy.sparse import hstack
    from sklearn.preprocessing import normalize as l2norm
    X = tfidf.X[mask]
    Xq = l2norm(hstack([tfidf.word.transform(texts),
                        tfidf.char.transform(texts)]).tocsr())
    S = (Xq @ X.T).toarray()
    order = np.argsort(-S, axis=1)[:, :top_k]
    return order, S


def _search_semantic(E, mask, model, texts, top_k=10):
    X = E[mask]
    Q = model.encode(texts, batch_size=32, normalize_embeddings=True,
                     show_progress_bar=False, convert_to_numpy=True)
    S = Q @ X.T
    order = np.argsort(-S, axis=1)[:, :top_k]
    return order, S


def eval_retrieval(train: pd.DataFrame, sample_a: int = 1200,
                   sample_b: int = 600, verbose: bool = True) -> dict:
    from src.retrieval.tfidf_index import TfidfRetriever

    index = ensure_query_index(train)
    tfidf = TfidfRetriever(index)
    norm2doc = dict(zip(index["query_norm"], index["doc_id"]))
    types = index["query_type"].to_numpy()

    out: dict = {"index_docs": int(len(index))}

    # ---------------- Regime A: exact-match (seen query)
    t0 = time.time()
    groups = train.groupby("query_norm").size()
    multi = groups[groups >= 2].index.to_numpy()
    pick = RNG.choice(multi, size=min(sample_a, len(multi)), replace=False)
    eval_a = train[train["query_norm"].isin(set(pick))].drop_duplicates("query_norm")
    eval_a = eval_a[eval_a["query_norm"].isin(norm2doc)].reset_index(drop=True)
    texts_a = eval_a["query_norm"].tolist()
    rel_a = [{norm2doc[t]} for t in texts_a]
    mask_all = np.ones(len(index), dtype=bool)

    order, _ = _search_tfidf(tfidf, texts_a, mask_all, top_k=10)
    docs_a = [[int(i) for i in row] for row in order]
    out["regime_a_exact_match"] = {
        "relevance": "exact normalised-query match (duplicate-detection proxy)",
        "tfidf": retrieval_metrics(docs_a, rel_a, k_values=(1, 3, 5)),
    }
    if verbose:
        print(f"[eval] regime A tfidf done ({time.time()-t0:.1f}s)")

    # ---------------- Regime B: same-QueryType (unseen query)
    t0 = time.time()
    all_groups = index["query_norm"].to_numpy()
    hold_groups = set(RNG.choice(all_groups,
                                 size=int(0.15 * len(all_groups)), replace=False))
    is_held = index["query_norm"].isin(hold_groups).to_numpy()
    keep_mask = ~is_held
    held = index[is_held].dropna(subset=["query_type"])
    held = held.sample(min(sample_b, len(held)), random_state=RANDOM_STATE)
    texts_b = held["query_norm"].tolist()
    rel_types = held["query_type"].tolist()

    sub_index = index[keep_mask].reset_index(drop=True)
    sub_types = types[keep_mask]

    order_b, _ = _search_tfidf(tfidf, texts_b, keep_mask, top_k=10)
    # map positional -> label
    def labels(rows):
        return [[str(sub_types[i]) for i in row] for row in rows]

    lab_b = labels(order_b)
    out["regime_b_unseen_type"] = {
        "relevance": "shares QueryType label (topical proxy, unseen query text)",
        "n_queries": len(texts_b),
        "tfidf": _type_metrics(lab_b, rel_types),
    }

    # semantic on the same subset (subset rows of the cached matrix)
    try:
        from src.retrieval import semantic_index
        if semantic_index.available():
            model = semantic_index.load_model()
            E = np.load(semantic_index.EMB_PATH)
            if E.shape[0] == len(index) and model is not None:
                order_s, _ = _search_semantic(E, keep_mask, model, texts_b, top_k=10)
                out["regime_b_unseen_type"]["semantic"] = _type_metrics(
                    labels(order_s), rel_types)
                if verbose:
                    print("[eval] regime B semantic done")
    except Exception as exc:
        out["regime_b_unseen_type"]["semantic_error"] = f"{type(exc).__name__}: {exc}"

    # ---------------- latency
    sample_texts = texts_b[:50]
    lat = []
    for t in sample_texts:
        _, _, ms = tfidf.search(t, top_k=5)
        lat.append(ms)
    out["latency_tfidf"] = latency_summary(lat)
    if verbose:
        print(f"[eval] regime B done ({time.time()-t0:.1f}s)")
    return out


def _type_metrics(ranked_labels: list[list[str]], targets: list[str]) -> dict:
    """P@K / Hit@K / MRR when relevance is 'same QueryType'."""
    ks = (1, 3, 5)
    n = len(ranked_labels)
    if n == 0:
        return {}
    res: dict[str, float] = {"n_queries": n}
    for k in ks:
        p, h = 0.0, 0.0
        for labs, tgt in zip(ranked_labels, targets):
            top = labs[:k]
            m = sum(1 for l in top if l == tgt)
            p += m / k
            h += 1.0 if m else 0.0
        res[f"precision@{k}"] = round(p / n, 4)
        res[f"hit@{k}"] = round(h / n, 4)
    rr = 0.0
    for labs, tgt in zip(ranked_labels, targets):
        for rank, l in enumerate(labs, start=1):
            if l == tgt:
                rr += 1.0 / rank
                break
    res["mrr"] = round(rr / n, 4)
    return res


# ------------------------------------------------------------------ topics
def eval_topics(train: pd.DataFrame, verbose: bool = True) -> dict:
    from src.topics.lda_model import load
    from src.preprocessing.pipeline import batch_model_text, content_tokens
    from src.topics.lda_model import EXTRA_STOP

    obj, meta = load()
    sample = train.sample(min(6000, len(train)), random_state=RANDOM_STATE)
    texts = batch_model_text(sample["query_clean"])
    tokenized = [[w for w in content_tokens(t) if w not in EXTRA_STOP]
                 for t in texts]
    tokenized = [t for t in tokenized if t]
    words = [t["keywords"] for t in meta["topics"]]
    coh = npmi_coherence(words, tokenized, top_n=10)
    if verbose:
        print(f"[eval] NPMI coherence = {coh['npmi']} over {coh['n_topics_scored']} topics")
    return {
        "n_topics": meta["n_topics"],
        "vocab_size": meta["vocab_size"],
        "fit_seconds": meta["fit_seconds"],
        "coherence_npmi": coh["npmi"],
        "per_topic_npmi": coh["per_topic"],
        "n_docs_scored": len(tokenized),
    }


# ------------------------------------------------------------------ main
def main():
    t0 = time.time()
    train = ensure_processed("train")
    print(f"[eval] train loaded {train.shape}")

    results: dict = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S")}

    # classification metrics come from the training run
    clf_meta_path = Path("models/classifier_meta.json")
    if clf_meta_path.exists():
        results["classification"] = json.loads(
            clf_meta_path.read_text(encoding="utf-8"))
    else:
        print("[eval] classifier meta missing - run training first")

    results["retrieval"] = eval_retrieval(train)
    results["topics"] = eval_topics(train)

    out = METRICS / "evaluation.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[eval] wrote {out} ({time.time()-t0:.1f}s)")
    return results


if __name__ == "__main__":
    main()
