"""Page 8 — Word Sense Disambiguation: Lesk vs contextual similarity."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.ui import components as C
from src.utils.config import PALETTE as P
from src.wsd.disambiguate import LEXICON, disambiguate

EXAMPLES = [
    ("rust", "wheat leaves have orange powdery pustules, is it rust disease?"),
    ("blast", "the blast in my paddy field has dried the leaf tips after fog"),
    ("borer", "stem borer larva is inside the sugarcane stem"),
    ("rot", "fruit rot in tomato, the fruits are becoming soft and black"),
    ("scale", "there is a scale on the mango branch, small brown shells"),
    ("mildew", "white powder on the leaves of my pea crop, powdery mildew?"),
]


def render() -> None:
    C.header("Word Sense Disambiguation",
             "Lesk-style overlap vs contextual embeddings on genuinely ambiguous farm terms")

    C.section("Why this matters")
    st.markdown(
        """
        <div class="card">
        <div class="card-a" style="font-size:.88rem;line-height:1.6;color:#33443D">
        Agricultural queries are full of words that also mean something else.
        <b>Rust</b> is a wheat disease, not corroded metal. <b>Blast</b> is a rice
        disease, not an explosion. <b>Scale</b> is an insect, not a measuring
        instrument. A retriever that ignores sense will happily return an answer
        about metal corrosion.
        </div></div>
        """, unsafe_allow_html=True)

    C.section("Try a context")
    # Example selector is rendered FIRST so that selecting one can update the
    # text area's value in the same run (Streamlit forbids modifying a widget's
    # key after it has been instantiated).
    default = EXAMPLES[0][1]
    pending = st.session_state.pop("wsd_pending", None)
    if pending is not None:
        st.session_state["wsd_text"] = pending
    if "wsd_text" not in st.session_state:
        st.session_state["wsd_text"] = default

    st.caption("Examples")
    ecols = st.columns(len(EXAMPLES))
    for col, (term, ex) in zip(ecols, EXAMPLES):
        if col.button(term, key=f"wsd_{term}", use_container_width=True):
            st.session_state["wsd_pending"] = ex
            st.rerun()

    ctx = st.text_area("Context", key="wsd_text", height=80,
                       label_visibility="collapsed")

    if not ctx.strip():
        C.empty_state("Enter a sentence containing an ambiguous term.")
        return

    try:
        res = disambiguate(ctx)
    except Exception as exc:
        C.notice(f"{type(exc).__name__}: {exc}", "alert")
        return

    if not res["terms"]:
        C.notice("No known ambiguous agricultural term found in this context. "
                 f"Known terms: {', '.join(sorted(LEXICON))}.", "warn")
        return

    st.caption(f"Contextual method: **{res['contextual_method']}**")

    for t in res["terms"]:
        st.markdown(f"### `{t['term']}`")
        agree = t["agree"]
        badge = ('<span class="badge">methods agree</span>' if agree
                 else '<span class="badge warn">methods disagree</span>')
        st.markdown(badge, unsafe_allow_html=True)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Lesk-style overlap**")
            if t["lesk_ranking"]:
                for r in t["lesk_ranking"]:
                    cls = "badge gold" if r["sense"] == t["lesk_best"] else "badge ghost"
                    st.markdown(
                        f'<div class="card" style="padding:11px 14px;margin-bottom:8px">'
                        f'<span class="{cls}">{r["sense"]}</span>'
                        f'<div class="res-meta" style="margin-top:6px">'
                        f'score {r["score"]:.3f}'
                        f'{" · overlap: " + ", ".join(r["overlap"]) if r.get("overlap") else ""}'
                        f'</div>'
                        f'<div style="font-size:.8rem;color:#5F6F68;margin-top:5px">'
                        f'{r["gloss"]}</div></div>', unsafe_allow_html=True)
            else:
                st.caption("No candidates.")
        with c2:
            st.markdown("**Contextual similarity**")
            if t["contextual_ranking"]:
                for r in t["contextual_ranking"]:
                    cls = "badge gold" if r["sense"] == t["contextual_best"] else "badge ghost"
                    st.markdown(
                        f'<div class="card" style="padding:11px 14px;margin-bottom:8px">'
                        f'<span class="{cls}">{r["sense"]}</span>'
                        f'<div class="res-meta" style="margin-top:6px">'
                        f'cosine {r["score"]:.3f}</div>'
                        f'<div style="font-size:.8rem;color:#5F6F68;margin-top:5px">'
                        f'{r["gloss"]}</div></div>', unsafe_allow_html=True)
            else:
                st.caption("No candidates.")

    # ---------------------------------------------------------------- chart
    C.section("Score comparison")
    rows = []
    for t in res["terms"]:
        for r in t["lesk_ranking"]:
            rows.append({"term": t["term"], "sense": r["sense"], "method": "Lesk",
                         "score": r["score"]})
        for r in t["contextual_ranking"]:
            rows.append({"term": t["term"], "sense": r["sense"],
                         "method": "Contextual", "score": r["score"]})
    if rows:
        df = pd.DataFrame(rows)
        fig = go.Figure()
        for method, color in (("Lesk", P["deep"]), ("Contextual", P["gold"])):
            d = df[df["method"] == method]
            fig.add_bar(x=[f"{a} · {b}" for a, b in zip(d["term"], d["sense"])],
                        y=d["score"], name=method, marker_color=color)
        fig.update_layout(barmode="group", height=340,
                          title="Sense scores by method", title_font_size=13,
                          title_x=0, xaxis_tickangle=-30,
                          margin=dict(t=44, b=10, l=10, r=10))
        st.plotly_chart(fig, use_container_width=True)

    # ---------------------------------------------------------------- honesty
    C.section("What this can and cannot claim")
    st.markdown(
        f"""
        <div class="notice">
        <b>No WSD accuracy is reported from the corpus.</b> The dataset has no
        sense-annotated gold data, so any percentage would be invented.
        {'The two methods agree on <b>%.0f%%</b> of the terms in this context, which '
         'is an agreement rate — not an accuracy.' % (res['agreement']*100)
         if res['agreement'] is not None else ''}
        A small author-annotated sample exists at
        <code>data/samples/wsd_annotated.csv</code> for a directional sanity check
        only; it is too small to be a benchmark and is labelled as such.
        </div>
        """, unsafe_allow_html=True)

    with st.expander("Method details"):
        st.markdown(
            """
**Lesk-style (classical)**
1. Tokenise the context, drop stopwords.
2. For each candidate sense, intersect context tokens with the sense gloss.
3. Normalise by `sqrt(gloss length)` so long glosses are not favoured.
4. Add a small domain bonus when the context contains farm vocabulary
   (crop, spray, leaf, dose…). This is a *domain-aware* Lesk, not textbook Lesk.

**Contextual (advanced)**
1. Encode the context and every sense gloss with the multilingual MiniLM encoder.
2. Score each sense by cosine similarity.
3. Falls back to character TF-IDF cosine when the model is unavailable, and says so.

**Known limitation:** the sense inventory is hand-curated (12 terms). It is a
demonstration of the ambiguity problem, not a general-purpose WSD system.
            """)
