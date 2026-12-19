"""Page 3 — Query Classification: genuine model with real metrics."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.ui import components as C
from src.ui.data import model_meta
from src.utils.config import PALETTE as P


def render() -> None:
    C.header("Query Classification",
             "Predict the QueryType of a farmer query from its text alone")

    meta = model_meta("classifier_meta.json")
    if not meta:
        C.notice("Classifier not trained yet. Run: python scripts/build_all.py", "alert")
        return

    val = meta["validation"]
    best = meta["best_model"]

    C.section("Model card")
    C.kpi_grid([
        ("Algorithm", "Linear SVM" if best == "linear_svc" else "Logistic Regression",
         "TF-IDF word + char", True),
        ("Classes", len(meta["classes"]), f"min support {meta['min_class_support']}"),
        ("Features", f"{meta['n_features']:,}", "sparse n-grams"),
        ("Train rows", f"{meta['n_train']:,}", "group-aware split"),
        ("Validation rows", f"{meta['n_val']:,}", "unseen queries"),
        ("Weighted F1", f"{val[best]['weighted_f1']:.3f}", "held-out", ),
    ])

    C.section("Try it")
    default = "My tomato plants have yellow leaves and insects. What should I do?"
    text = st.text_area("Query text", value=default, height=88,
                        key="clf_input", label_visibility="collapsed")

    if st.button("Classify", type="primary", key="clf_run"):
        if not text.strip():
            C.notice("Enter a query.", "alert")
        else:
            from src.classification.model import predict
            try:
                r = predict(text, top_k=5)
            except Exception as exc:
                C.notice(f"Prediction failed: {type(exc).__name__}: {exc}", "alert")
                return

            conf = r["confidence"]
            label = "calibrated probability" if r["calibrated"] else "decision score (softmax of margins)"

            left, right = st.columns([1, 1.3])
            with left:
                st.markdown(
                    f"""
                    <div class="card">
                      <div class="card-sub">Predicted query type</div>
                      <div style="font-family:Fraunces,serif;font-size:1.7rem;
                           font-weight:700;color:#0E3B2E">{r['label']}</div>
                      <div class="scorebar"><div style="width:{conf*100:.1f}%"></div></div>
                      <div class="res-meta">{label}: {conf:.3f}</div>
                    </div>""", unsafe_allow_html=True)
                if conf < 0.35:
                    C.notice("Low confidence — the query may be ambiguous, very "
                             "short, or outside the training distribution.", "warn")
                st.caption(f"Model input: `{r['model_text']}`")
            with right:
                df = pd.DataFrame(r["top"])
                fig = px.bar(df, x="score", y="label", orientation="h",
                             color="score", color_continuous_scale=[
                                 "#E4EFE8", P["green"], P["deep"]])
                fig.update_layout(height=250, showlegend=False,
                                  coloraxis_showscale=False,
                                  title="Top-5 classes", title_font_size=13,
                                  title_x=0, margin=dict(t=40, b=10, l=10, r=10))
                fig.update_yaxes(autorange="reversed")
                st.plotly_chart(fig, use_container_width=True)

    # ---------------------------------------------------------------- metrics
    C.section("Measured performance", "group-aware validation split from training data only")
    rows = []
    for name, m in val.items():
        rows.append({
            "Model": "Linear SVM" if name == "linear_svc" else "Logistic Regression",
            "Accuracy": m["accuracy"],
            "Macro F1": m["macro_f1"],
            "Weighted F1": m["weighted_f1"],
        })
    mdf = pd.DataFrame(rows).sort_values("Macro F1", ascending=False)
    c1, c2 = st.columns([1, 1.3])
    with c1:
        st.dataframe(
            mdf.style.format({"Accuracy": "{:.4f}", "Macro F1": "{:.4f}",
                              "Weighted F1": "{:.4f}"}),
            use_container_width=True, hide_index=True)
        st.caption(
            f"Trained in {meta['train_seconds']}s on {meta['n_train']:,} rows. "
            f"Macro F1 is low relative to weighted F1 because {len(meta['classes'])} "
            f"classes are highly imbalanced — the majority class alone is 37% of data.")
    with c2:
        fig = go.Figure()
        for col, color in (("Accuracy", P["deep"]), ("Macro F1", P["gold"]),
                           ("Weighted F1", P["green"])):
            fig.add_bar(x=mdf["Model"], y=mdf[col], name=col,
                        marker_color=color, text=mdf[col].round(3),
                        textposition="outside")
        fig.update_layout(barmode="group", height=280, title="Classical model comparison",
                          title_font_size=13, title_x=0, yaxis_range=[0, 1.05],
                          margin=dict(t=44, b=10, l=10, r=10))
        st.plotly_chart(fig, use_container_width=True)

    # ---------------------------------------------------------------- leakage note
    with st.expander("Leakage controls applied to this model"):
        st.markdown(
            """
- **Template masked.** 12,587 rows (11.5%) start with `Farmer asked query on <X>`;
  in 90.2% of those `<X>` equals the `QueryType` label. The payload is removed
  before vectorisation, so the model cannot read the answer off the question.
- **Group-aware split.** Splitting is done on distinct normalised queries, so a
  duplicate query can never appear in both train and validation.
- **Numeric junk labels dropped.** Values like `187`, `3`, `5` are data-entry
  codes, not semantic classes, and are excluded from the target.
- **Text-only features.** `Crop`, `StateName`, `DistrictName`, `KccAns` and every
  other metadata column are never used as inputs.
- **The supplied 500-row test set was not used** for training, tuning, or
  vocabulary building.
            """)
