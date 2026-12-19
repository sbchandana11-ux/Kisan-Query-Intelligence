"""Page 4 — Semantic Search & Retrieval: TF-IDF vs semantic vs hybrid."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src.preprocessing.pipeline import preprocess
from src.ui import components as C
from src.ui.data import engine, query_index


def render() -> None:
    C.header("Semantic Search & Retrieval",
             "Compare lexical, embedding-based, and hybrid retrieval over deduplicated queries")

    eng = engine()
    idx = query_index()

    C.section("Index status")
    C.kpi_grid([
        ("Indexed queries", f"{len(idx):,}", "deduplicated", True),
        ("TF-IDF features", f"{eng.tfidf.meta['n_features']:,}",
         f"built in {eng.tfidf.meta['build_seconds']}s"),
        ("Semantic model", "ready" if eng.semantic_ready else "unavailable",
         "multilingual MiniLM" if eng.semantic_ready else (eng.semantic_error or "")[:38]),
        ("Hybrid weights", "0.4 / 0.6", "lexical / semantic"),
    ])

    if not eng.semantic_ready:
        C.notice(
            "Semantic embeddings are not built, so only TF-IDF retrieval is active. "
            "Build them with: python scripts/build_all.py --with-embeddings",
            "warn")

    C.section("Search")
    default = "white fly attack in cotton leaves turning yellow"
    q = st.text_input("Query", value=default, key="srch_q",
                      label_visibility="collapsed")

    c1, c2, c3 = st.columns([1.1, 1, 1.4])
    mode = c1.selectbox("Mode", ["hybrid", "tfidf", "semantic"]
                        if eng.semantic_ready else ["tfidf", "hybrid"],
                        key="srch_mode")
    top_k = c2.selectbox("Results", [5, 8, 10], key="srch_k")
    w = c3.slider("Semantic weight", 0.0, 1.0, 0.6, 0.1, key="srch_w",
                  disabled=not eng.semantic_ready,
                  help="Hybrid score = (1-w)·TF-IDF + w·semantic")

    if not q.strip():
        C.empty_state("Enter a query to search.")
        return

    try:
        res = eng.search(q, top_k=top_k, mode=mode,
                         w_tfidf=1 - w, w_semantic=w)
    except Exception as exc:
        C.notice(f"{type(exc).__name__}: {exc}", "alert")
        return

    p = preprocess(q)
    st.caption(f"Normalised query: `{p.normalised}` · "
               f"{res['latency_ms']['total']:.1f} ms total")

    lat = res["latency_ms"]
    C.kpi_grid([
        ("TF-IDF latency", f"{lat['tfidf']} ms", "cosine over sparse matrix"),
        ("Semantic latency", f"{lat['semantic']} ms" if lat["semantic"] else "—",
         "384-dim dense cosine"),
        ("Results", len(res["results"]), f"mode: {mode}"),
        ("Semantic active", "yes" if res["semantic_used"] else "no", ""),
    ])

    C.disclaimer()

    # ---------------------------------------------------------------- results
    for i, r in enumerate(res["results"], start=1):
        meta = []
        if r["tfidf_rank"]:
            meta.append(f"TF-IDF rank {r['tfidf_rank']} ({r['tfidf_score']:.3f})")
        if r["semantic_rank"]:
            meta.append(f"semantic rank {r['semantic_rank']} ({r['semantic_score']:.3f})")
        for k, lbl in (("crop", "Crop"), ("query_type", "Type"),
                       ("state", "State"), ("year", "Year")):
            if r.get(k):
                meta.append(f"{lbl}: {r[k]}")
        C.result_row(
            rank=i, query=r["query"], answer=r["answer"],
            meta=meta, score=r["hybrid_score"], score_label="hybrid score",
            reasons=r["explanation"]["reasons"],
            extra_badges=[b for b in [r["season"], f"seen {r['n_rows']}×"] if b],
        )

    # ---------------------------------------------------------------- comparison
    if eng.semantic_ready:
        C.section("Side-by-side comparison", "same query, three retrieval strategies")
        rows = []
        for m in ("tfidf", "semantic", "hybrid"):
            try:
                rr = eng.search(q, top_k=3, mode=m, w_tfidf=1 - w, w_semantic=w)
                for rank, item in enumerate(rr["results"], start=1):
                    rows.append({
                        "Mode": m, "Rank": rank,
                        "Query": item["query"][:80],
                        "Score": round(item["hybrid_score"], 3),
                    })
            except Exception:
                continue
        if rows:
            df = pd.DataFrame(rows)
            piv = df.pivot_table(index="Query", columns="Mode", values="Score",
                                 aggfunc="first")
            st.dataframe(piv.style.format("{:.3f}").background_gradient(
                cmap="Greens", axis=None), use_container_width=True)

    with st.expander("Why retrieval results are trustworthy here — and where they are not"):
        st.markdown(
            f"""
- The index contains **{len(idx):,} deduplicated normalised queries**. Each
  normalised query appears exactly once, so the Top-5 never shows the same query twice.
- The index was built from **training data only**.
- Hybrid score = `(1 − w) × TF-IDF cosine + w × embedding cosine`, with
  `w = {w}` currently.
- **Caveat:** the corpus is 62% duplicate queries, so many "similar" results are
  genuine repeats rather than paraphrases. Exact-match retrieval metrics are
  therefore a *duplicate-detection* proxy, not human relevance. See the
  Evaluation Lab for the honest numbers.
            """)
