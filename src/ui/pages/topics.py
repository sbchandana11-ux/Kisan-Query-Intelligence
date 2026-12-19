"""Page 5 — Topic Modelling (LDA)."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.ui import components as C
from src.ui.data import lda_bundle, model_meta, train_df
from src.utils.config import PALETTE as P


def _topic_sample_v2(n: int = 20000) -> pd.DataFrame:
    """Assign dominant LDA topic to a sample for frequency/trend charts."""
    from src.topics.lda_model import assign_topics
    df = train_df()
    sample = df.sample(min(n, len(df)), random_state=42)
    out = assign_topics(sample)
    return out[["topic_id", "topic_weight", "year_i", "QueryType_clean"]]


def render() -> None:
    C.header("Topic Modelling",
             "Unsupervised discovery of what farmers actually ask about")

    meta = model_meta("lda_meta.json")
    if not meta:
        C.notice("LDA model not built. Run: python scripts/build_all.py", "alert")
        return

    C.section("Model summary")
    C.kpi_grid([
        ("Topics", meta["n_topics"], "Latent Dirichlet Allocation", True),
        ("Documents", f"{meta['n_docs']:,}", "template rows excluded"),
        ("Vocabulary", f"{meta['vocab_size']:,}", "min_df 5, max_df 0.5"),
        ("Fit time", f"{meta['fit_seconds']}s", "CPU, batch learning"),
    ])

    st.caption(
        "Template rows ('Farmer asked query on …') are excluded from fitting, "
        "otherwise a single boilerplate phrase would dominate every topic.")

    topics = meta["topics"]

    # Human-readable topic labels (auto-generated from keywords; review recommended)
    import json as _json
    from pathlib import Path as _Path
    _labels_path = _Path("models/topic_labels.json")
    topic_labels = {}
    if _labels_path.exists():
        topic_labels = _json.loads(_labels_path.read_text(encoding="utf-8"))

    C.section("Discovered topics")
    for t in topics:
        label = topic_labels.get(str(t["id"]), f"Topic {t['id']}")
        st.markdown(
            f'<div class="card" style="padding:13px 16px">'
            f'<span class="badge gold">{label}</span> '
            + "".join(f'<span class="badge">{w}</span>' for w in t["keywords"])
            + "</div>", unsafe_allow_html=True)

    # ---------------------------------------------------------------- weights
    C.section("Topic prevalence", "dominant topic per query on a 20k sample")
    # Compute topic prevalence on a sample.
    from src.topics.lda_model import assign_topics
    try:
        df = train_df()
        sample = df.sample(min(20000, len(df)), random_state=42)
        samp = assign_topics(sample)
        samp = samp[["topic_id", "topic_weight", "year_i", "QueryType_clean"]]
    except Exception as e:
        import traceback
        st.error(f"{type(e).__name__}: {e}")
        st.code(traceback.format_exc())
        st.stop()
    counts = samp["topic_id"].value_counts().sort_index()
    kw = {t["id"]: " · ".join(t["keywords"][:4]) for t in topics}


    df = pd.DataFrame({
        "topic": [f"T{i}" for i in counts.index],
        "count": counts.values,
        "keywords": [kw.get(i, "") for i in counts.index],
    })
    df["pct"] = (df["count"] / df["count"].sum() * 100).round(1)

    fig = px.bar(df, x="topic", y="pct", color="pct",
                 color_continuous_scale=["#E4EFE8", P["green"], P["deep"]],
                 text="pct", hover_data=["keywords"])
    fig.update_traces(texttemplate="%{text}%", textposition="outside")
    fig.update_layout(height=330, showlegend=False, coloraxis_showscale=False,
                      title="Share of queries per dominant topic",
                      title_font_size=13, title_x=0,
                      margin=dict(t=44, b=10, l=10, r=10))
    st.plotly_chart(fig, use_container_width=True)

    # ---------------------------------------------------------------- reps
    C.section("Representative queries")
    sel = st.selectbox("Topic", [t["id"] for t in topics],
                       format_func=lambda i: topic_labels.get(str(i), f"Topic {i}"))
    reps = meta.get("representative", {}).get(str(sel), [])
    if reps:
        for i, q in enumerate(reps, start=1):
            st.markdown(
                f'<div class="res"><span class="res-rank">{i}</span>'
                f'<span class="res-q">{q}</span></div>',
                unsafe_allow_html=True)
    else:
        C.empty_state("No representative queries stored for this topic.")

    # ---------------------------------------------------------------- trend
    C.section("Topic trend over time", "dominant-topic share by year (20k sample)")
    if samp["year_i"].notna().any():
        trend = (samp.dropna(subset=["year_i"])
                 .assign(year=lambda d: d["year_i"].astype(int))
                 .groupby(["year", "topic_id"]).size().unstack(fill_value=0))
        trend = trend.div(trend.sum(axis=1), axis=0) * 100
        top_topics = counts.head(6).index.tolist()
        trend = trend[[c for c in top_topics if c in trend.columns]]
        trend.columns = [f"T{c}" for c in trend.columns]
        fig = go.Figure()
        for i, col in enumerate(trend.columns):
            fig.add_scatter(x=trend.index, y=trend[col], name=col,
                            mode="lines+markers",
                            line=dict(width=2))
        fig.update_layout(height=340, title="Share of queries (%) by year",
                          title_font_size=13, title_x=0,
                          yaxis_title="% of year's queries",
                          margin=dict(t=44, b=10, l=10, r=10))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Only the six largest topics are shown for legibility.")

    # ---------------------------------------------------------------- infer
    C.section("Assign a topic to your own query")
    q = st.text_input("Query", "white fly control in cotton", key="lda_q",
                      label_visibility="collapsed")
    if q.strip():
        from src.topics.lda_model import infer_topic
        try:
            r = infer_topic(q)
            if r["topic_id"] is None:
                C.notice("No known vocabulary matched — topic cannot be assigned.", "warn")
            else:
                st.markdown(
                    f'<div class="card"><span class="badge gold">Topic '
                    f'{r["topic_id"]}</span> '
                    + "".join(f'<span class="badge">{w}</span>'
                              for w in r["keywords"])
                    + f'<div class="res-meta">topic weight {r["score"]:.3f}</div></div>',
                    unsafe_allow_html=True)
                dist = pd.DataFrame(r["distribution"]).sort_values(
                    "weight", ascending=False).head(5)
                dist["topic"] = dist["topic"].map(lambda i: f"T{i}")
                fig = px.bar(dist, x="weight", y="topic", orientation="h",
                             color_discrete_sequence=[P["green"]])
                fig.update_layout(height=220, showlegend=False,
                                  title="Top topic weights", title_font_size=12,
                                  title_x=0, margin=dict(t=40, b=10, l=10, r=10))
                fig.update_yaxes(autorange="reversed")
                st.plotly_chart(fig, use_container_width=True)
        except Exception as exc:
            C.notice(f"{type(exc).__name__}: {exc}", "alert")
