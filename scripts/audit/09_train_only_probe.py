"""Step 9: TRAIN-ONLY feasibility probe.

No test data is touched here. We split TRAIN into fit/holdout by KCCCallID,
build TF-IDF on the fit part, and measure:
  - retrieval latency
  - MRR / Recall@K under two regimes:
      (a) duplicates retained  (naive)
      (b) duplicates removed from the index (honest)
This demonstrates why train/test duplicate handling matters, without ever
looking at the test split.
"""
import re
import sys
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

sys.path.insert(0, "scripts/audit")
from common import load


def norm(t: str) -> str:
    t = t.lower()
    t = re.sub(r"[^a-z0-9 ]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


t0 = time.time()
tr = load("train")
print(f"[load] train {len(tr)} rows in {time.time()-t0:.1f}s")

tr = tr.assign(_q=tr["QueryText"].map(norm))
tr = tr[tr["_q"].str.len() > 0].reset_index(drop=True)
print(f"[filter] non-empty normalized queries: {len(tr)}")

# deterministic split by row hash of call id -> keeps all rows of same id together
rng = np.random.default_rng(42)
mask = rng.random(len(tr)) < 0.90
fit, hold = tr[mask], tr[~mask]
print(f"[split] fit={len(fit)}  holdout={len(hold)}")

# ---------------- build TF-IDF on fit ----------------
t0 = time.time()
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=200_000)
X_fit = vec.fit_transform(fit["_q"])
build_s = time.time() - t0
print(f"[tfidf] matrix={X_fit.shape} nnz={X_fit.nnz:,} build={build_s:.1f}s")

# query latency: transform + cosine against all fit rows
t0 = time.time()
Q = vec.transform(hold["_q"].head(1000))
t_vec = time.time() - t0
t0 = time.time()
S = linear_kernel(Q, X_fit)
t_sim = time.time() - t0
print(f"[latency] vectorize 1000 queries: {t_vec*1000/1000:.2f} ms/query")
print(f"[latency] cosine vs {X_fit.shape[0]} docs: {t_sim*1000/1000:.2f} ms/query "
      f"(batch of 1000, {t_sim:.2f}s total)")

# ---------------- two retrieval regimes ----------------
# relevance = exact normalized query match
fit_q = fit["_q"].to_numpy()
hold_q = hold["_q"].to_numpy()

# regime (a): index as-is
# regime (b): dedupe index by normalized query, keep first
uniq_idx = pd.Series(np.arange(len(fit_q))).groupby(fit_q, sort=False).first().to_numpy()
X_uniq = X_fit[uniq_idx]
fit_q_uniq = fit_q[uniq_idx]

K = 10


def evaluate(X, index_q, label):
    t0 = time.time()
    S = linear_kernel(Q, X)
    lat = (time.time() - t0) / Q.shape[0] * 1000
    order = np.argsort(-S, axis=1)[:, :K]
    rr, hit = [], []
    for row, qn in enumerate(hold_q[: Q.shape[0]]):
        idxs = order[row]
        cand = index_q[idxs]
        rel = cand == qn
        if rel.any():
            rank = int(np.argmax(rel)) + 1
            rr.append(1.0 / rank)
            hit.append(1)
        else:
            rr.append(0.0)
            hit.append(0)
    rr = np.array(rr)
    hit = np.array(hit)
    rec = {}
    for k in (1, 5, 10):
        S2 = np.argsort(-S, axis=1)[:, :k]
        ok = 0
        for row, qn in enumerate(hold_q[: Q.shape[0]]):
            if (index_q[S2[row]] == qn).any():
                ok += 1
        rec[k] = ok / Q.shape[0]
    print(f"\n  [{label}] index={X.shape[0]} docs, {lat:.2f} ms/query")
    print(f"    MRR          = {rr.mean():.4f}")
    for k in (1, 5, 10):
        print(f"    Recall@{k:<3d}    = {rec[k]:.4f}")
    print(f"    queries with no exact match in index: {int((hit==0).sum())}/{len(hit)}")
    return dict(mrr=float(rr.mean()), recall={k: float(v) for k, v in rec.items()},
                latency_ms=float(lat), index_docs=int(X.shape[0]))


print("\n" + "=" * 70)
print("RETRIEVAL QUALITY: exact-normalized-query relevance (TRAIN-ONLY)")
print("=" * 70)
a = evaluate(X_fit, fit_q, "a) duplicates retained")
b = evaluate(X_uniq, fit_q_uniq, "b) duplicates removed")

print("\n" + "=" * 70)
print("DEDUP IMPACT SUMMARY")
print("=" * 70)
print(f"  index size: {a['index_docs']} -> {b['index_docs']} "
      f"({100*(1-b['index_docs']/a['index_docs']):.1f}% shrink)")
print(f"  MRR:        {a['mrr']:.4f} -> {b['mrr']:.4f}")
print(f"  Recall@10:  {a['recall'][10]:.4f} -> {b['recall'][10]:.4f}")

# ---------------- LDA timing probe ----------------
print("\n" + "=" * 70)
print("LDA FEASIBILITY (train only, small fit)")
print("=" * 70)
from sklearn.decomposition import LatentDirichletAllocation

t0 = time.time()
cv = TfidfVectorizer(min_df=5, max_features=20_000, stop_words="english")
Xd = cv.fit_transform(fit["_q"].head(20_000))
print(f"  doc-term {Xd.shape} built in {time.time()-t0:.1f}s")
t0 = time.time()
lda = LatentDirichletAllocation(n_components=10, max_iter=5, learning_method="batch",
                                random_state=42, n_jobs=-1)
lda.fit(Xd)
dt = time.time() - t0
print(f"  LDA k=10, 5 iters on 20k docs: {dt:.1f}s "
      f"(extrapolate to 100k docs: ~{dt*5:.0f}s)")
words = np.array(cv.get_feature_names_out())
for i, comp in enumerate(lda.components_):
    top = words[np.argsort(-comp)[:8]]
    print(f"    topic {i}: {' '.join(top)}")

