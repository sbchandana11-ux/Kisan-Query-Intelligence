"""Page 7 — Evaluation Lab: honest classical vs advanced comparison."""
from __future__ import annotations

import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.ui import components as C
from src.ui.data import metrics, model_meta, train_df, validation
from src.utils.config import METRICS, PALETTE as P


def render() -> None:
    C.header("Evaluation Lab",
             "Measured metrics, explicit proxies, and documented leakage controls")

    ev = metrics()
    if not ev:
        C.notice("Evaluation not run yet. Run: python scripts/build_all.py", "alert")
        return

    # ---------------------------------------------------------------- protocol
    C.section("Evaluation protocol", "what is measured, and against what")
    C.kpi_grid([
        ("Split strategy", "Group-aware", "by normalised query", True),
        ("Test set use", "none", "500 rows kept aside"),
        ("Relevance", "proxy", "no human labels exist"),
        ("Duplicates", "prevented", "never straddle splits"),
    ])

    st.markdown(
        """
        <div class="notice">The supplied 500-row test split is <b>contaminated</b>:
        66.8% of its queries appear verbatim in train and 42.4% of its
        (query, answer) pairs exist in train. It is therefore excluded from all
        primary numbers below. Everything here is measured on a group-aware split
        of the training data.</div>
        """, unsafe_allow_html=True)

    tabs = st.tabs(["Classification", "Retrieval", "Topics", "Dataset integrity"])

    # ================================================================ CLASS
    with tabs[0]:
        meta = model_meta("classifier_meta.json")
        if not meta:
            C.empty_state("Classifier metrics unavailable.")
        else:
            val = meta["validation"]
            rows = [{"Model": "Linear SVM" if k == "linear_svc" else "SGD (modified Huber)",
                     "Accuracy": v["accuracy"], "Macro F1": v["macro_f1"],
                     "Weighted F1": v["weighted_f1"]}
                    for k, v in val.items()]
            df = pd.DataFrame(rows).sort_values("Macro F1", ascending=False)
            st.dataframe(df.style.format({c: "{:.4f}" for c in
                                          ["Accuracy", "Macro F1", "Weighted F1"]})
                         .background_gradient(cmap="Greens", subset=["Macro F1"]),
                         use_container_width=True, hide_index=True)

            # ---- classical vs embedding comparison
            import json as _json
            from pathlib import Path as _Path
            _cmp = _Path("reports/metrics/classification_comparison.json")
            if _cmp.exists():
                cmp = _json.loads(_cmp.read_text(encoding="utf-8"))
                st.markdown("#### Classical vs embedding-based classification")
                cdf = pd.DataFrame([
                    {"Model": cmp["classical"]["model"],
                     "Accuracy": cmp["classical"]["accuracy"],
                     "Macro F1": cmp["classical"]["macro_f1"],
                     "Weighted F1": cmp["classical"]["weighted_f1"]},
                    {"Model": cmp["embedding"]["model"],
                     "Accuracy": cmp["embedding"]["accuracy"],
                     "Macro F1": cmp["embedding"]["macro_f1"],
                     "Weighted F1": cmp["embedding"]["weighted_f1"]},
                ])
                st.dataframe(cdf.style.format({c: "{:.4f}" for c in
                                               ["Accuracy", "Macro F1", "Weighted F1"]}),
                             use_container_width=True, hide_index=True)
                st.caption(
                    "Embedding classifier: SGD (modified Huber) on 384-dim MiniLM "
                    "embeddings, 5k-row sample. Classical TF-IDF+SVM wins on this "
                    "short-text, many-class task.")

            c1, c2 = st.columns(2)
            with c1:
                fig = go.Figure()
                for col, color in (("Accuracy", P["deep"]), ("Macro F1", P["gold"]),
                                   ("Weighted F1", P["green"])):
                    fig.add_bar(x=df["Model"], y=df[col], name=col,
                                marker_color=color, text=df[col].round(3),
                                textposition="outside")
                fig.update_layout(barmode="group", height=320,
                                  yaxis_range=[0, 1.05], title="Metric comparison",
                                  title_font_size=13, title_x=0,
                                  margin=dict(t=44, b=10, l=10, r=10))
                st.plotly_chart(fig, use_container_width=True)
            with c2:
                st.markdown(
                    f"""
**Reading these numbers**

- **Accuracy {val[meta['best_model']]['accuracy']:.3f}** — share of queries whose
  top-1 predicted type is correct.
- **Weighted F1 {val[meta['best_model']]['weighted_f1']:.3f}** — dominated by the
  large classes, which is what a deployed system mostly sees.
- **Macro F1 {val[meta['best_model']]['macro_f1']:.3f}** — every class counts
  equally, so rare classes drag it down. With {len(meta['classes'])} classes and a
  37% majority class, this is expected.

Validation: **{meta['n_val']:,}** rows from **unseen** normalised queries.
Training: **{meta['n_train']:,}** rows, **{meta['n_features']:,}** features.
                    """)

            st.caption(
                "No confusion matrix is shown because per-class counts for rare "
                "classes are too small to be readable; the table above is the "
                "honest summary. Full per-class output is in "
                "`reports/metrics/classification_report.csv` if generated.")

    # ================================================================ RETRIEVAL
    with tabs[1]:
        r = ev.get("retrieval", {})
        st.markdown("#### Regime B — unseen queries, same-QueryType relevance")
        st.caption(
            "Entire query groups are held out, so the query text never appears in "
            "the index. Relevance = 'shares the QueryType label'. This is a "
            "topical proxy, not human judgement.")

        b = r.get("regime_b_unseen_type", {})
        rows = []
        for name, key in (("TF-IDF", "tfidf"), ("Semantic", "semantic")):
            m = b.get(key)
            if not m:
                continue
            rows.append({
                "Retriever": name,
                "P@1": m.get("precision@1"), "P@3": m.get("precision@3"),
                "P@5": m.get("precision@5"), "Hit@5": m.get("hit@5"),
                "MRR": m.get("mrr"),
            })
        if rows:
            df = pd.DataFrame(rows)
            st.dataframe(df.style.format({c: "{:.4f}" for c in df.columns
                                          if c != "Retriever"}),
                          use_container_width=True, hide_index=True)
            fig = go.Figure()
            for col, color in (("P@1", P["deep"]), ("P@5", P["green"]),
                               ("MRR", P["gold"])):
                fig.add_bar(x=df["Retriever"], y=df[col], name=col,
                            marker_color=color, text=df[col].round(3),
                            textposition="outside")
            fig.update_layout(barmode="group", height=300, yaxis_range=[0, 1.05],
                              title="Topical retrieval quality", title_font_size=13,
                              title_x=0, margin=dict(t=44, b=10, l=10, r=10))
            st.plotly_chart(fig, use_container_width=True)
        else:
            C.empty_state("No retrieval metrics available.")
            if b.get("semantic_error"):
                st.caption(f"Semantic unavailable: {b['semantic_error']}")

        st.markdown("#### Regime A — seen query, exact-match relevance")
        st.caption(
            "One row per multi-row query group is held out of the index build. "
            "Relevance = exact normalised-query match. This measures duplicate "
            "detection / corpus coverage — NOT semantic relevance. High values "
            "here reflect the corpus's 62% duplication, not model quality.")
        a = r.get("regime_a_exact_match", {})
        if a.get("tfidf"):
            m = a["tfidf"]
            C.kpi_grid([
                ("Hit@1", f"{m.get('hit@1', 0):.3f}", "exact match at rank 1"),
                ("Hit@5", f"{m.get('hit@5', 0):.3f}", ""),
                ("MRR", f"{m.get('mrr', 0):.3f}", ""),
                ("Queries", f"{m.get('n_queries', 0):,}", "evaluated"),
            ])

        lat = r.get("latency_tfidf", {})
        if lat:
            st.markdown("#### Retrieval latency")
            C.kpi_grid([
                ("Mean", f"{lat.get('mean_ms')} ms", "per query", True),
                ("p50", f"{lat.get('p50_ms')} ms", ""),
                ("p95", f"{lat.get('p95_ms')} ms", ""),
                ("Index docs", f"{r.get('index_docs', 0):,}", "deduplicated"),
            ])

    # ================================================================ TOPICS
    with tabs[2]:
        t = ev.get("topics", {})
        if not t:
            C.empty_state("Topic metrics unavailable.")
        else:
            C.kpi_grid([
                ("Topics", t.get("n_topics"), ""),
                ("NPMI coherence", f"{t.get('coherence_npmi')}", "higher is better", True),
                ("Vocabulary", f"{t.get('vocab_size'):,}", "tokens"),
                ("Fit time", f"{t.get('fit_seconds')}s", "CPU"),
                ("Docs scored", f"{t.get('n_docs_scored'):,}", "sample"),
            ])
            per = t.get("per_topic_npmi") or []
            if per:
                df = pd.DataFrame({
                    "topic": [f"T{i}" for i in range(len(per))],
                    "npmi": [v if v is not None else 0 for v in per],
                })
                fig = px.bar(df, x="topic", y="npmi", color="npmi",
                             color_continuous_scale=["#F7F5EF", P["green"], P["deep"]])
                fig.update_layout(height=300, showlegend=False,
                                  coloraxis_showscale=False,
                                  title="Per-topic NPMI coherence",
                                  title_font_size=13, title_x=0,
                                  margin=dict(t=44, b=10, l=10, r=10))
                st.plotly_chart(fig, use_container_width=True)
            st.caption(
                "NPMI is computed directly from document co-occurrence (no gensim). "
                "Values are in [-1, 1]; around 0.05–0.15 is typical for short, "
                "noisy query text. Negative values indicate weak word association.")

    # ================================================================ INTEGRITY
    with tabs[3]:
        v = validation()
        if not v:
            C.empty_state("Run the validation step first.")
        else:
            st.markdown("#### Split integrity")
            rows = []
            for s in v.get("splits", []):
                rows.append({
                    "Split": s["split"], "Rows": f"{s['rows']:,}",
                    "Columns": s["columns"],
                    "Schema OK": "yes" if s["columns_match_expected"] else "no",
                    "Unparseable dates": s["date_unparseable"],
                    "Duplicate rows": s["duplicate_full_rows"],
                    "PII in query": s["pii_rows_query"],
                    "PII in answer": s["pii_rows_answer"],
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True,
                         hide_index=True)

            ov = v.get("train_test_overlap", {})
            C.section("Train/test overlap", "why the supplied test set is not used")
            C.kpi_grid([
                ("Shared queries", ov.get("shared_normalised_queries", 0),
                 "distinct", True),
                ("Test rows in train", f"{ov.get('test_rows_query_in_train', 0)}/500",
                 f"{ov.get('test_rows_query_in_train_pct', 0)}%"),
                ("Call-ID overlap", ov.get("call_id_overlap", 0), ""),
            ])
            st.caption(
                "Call-ID collisions (129 in train) mean KCCCallID is not a valid "
                "primary key; grouping for splits uses normalised query text instead.")

    # ---------------------------------------------------------------- table
    C.section("Summary comparison")
    summary = _summary_table(ev)
    st.dataframe(summary, use_container_width=True, hide_index=True)
    st.caption(
        "Every advanced row is measured; none is estimated. Where a method could "
        "not run (e.g. missing embeddings) it is omitted rather than filled in.")


def _summary_table(ev: dict) -> pd.DataFrame:
    rows = []
    clf = ev.get("classification", {}).get("validation", {})
    for k, v in clf.items():
        rows.append({
            "Family": "Classical",
            "Method": "TF-IDF + LinearSVC" if k == "linear_svc" else "TF-IDF + SGD",
            "Task": "QueryType classification",
            "Headline metric": f"weighted F1 {v['weighted_f1']:.3f}",
            "Notes": f"accuracy {v['accuracy']:.3f}, macro F1 {v['macro_f1']:.3f}",
        })
    r = ev.get("retrieval", {})
    b = r.get("regime_b_unseen_type", {})
    if b.get("tfidf"):
        rows.append({"Family": "Classical", "Method": "TF-IDF retrieval",
                     "Task": "Retrieval (unseen query)",
                     "Headline metric": f"P@5 {b['tfidf'].get('precision@5')}",
                     "Notes": "same-QueryType proxy"})
    if b.get("semantic"):
        rows.append({"Family": "Advanced", "Method": "Multilingual embeddings",
                     "Task": "Retrieval (unseen query)",
                     "Headline metric": f"P@5 {b['semantic'].get('precision@5')}",
                     "Notes": "same-QueryType proxy"})
    t = ev.get("topics", {})
    if t:
        rows.append({"Family": "Classical", "Method": "LDA",
                     "Task": "Topic modelling",
                     "Headline metric": f"NPMI {t.get('coherence_npmi')}",
                     "Notes": f"{t.get('n_topics')} topics, {t.get('fit_seconds')}s fit"})
    lat = r.get("latency_tfidf", {})
    if lat:
        rows.append({"Family": "Classical", "Method": "TF-IDF retrieval",
                     "Task": "Latency",
                     "Headline metric": f"{lat.get('mean_ms')} ms mean",
                     "Notes": f"p95 {lat.get('p95_ms')} ms"})
    return pd.DataFrame(rows)
