"""Page 2 — Smart Query Intelligence: the main interactive analyzer."""
from __future__ import annotations

import time

import streamlit as st

from src.entities.gazetteer import entity_summary, extract_entities
from src.preprocessing.pipeline import preprocess
from src.ui import components as C
from src.ui.data import crops, engine

DEMO_QUERIES = [
    "My tomato plants have yellow leaves and insects. What should I do?",
    "white fly attack in cotton, leaves turning yellow",
    "gehu me rust rog ka upchar batao",
    "paddy stem borer control dose per acre",
    "pm kisan samman nidhi beneficiary status kaise check kare",
    "weather forecast for my block next 5 days",
]

ENTITY_LABELS = {
    "crop": "Crop",
    "pest": "Pest",
    "disease": "Disease",
    "fertilizer": "Input / Fertilizer",
    "symptom": "Symptom",
    "stage": "Growth stage",
}


def render() -> None:
    C.header("Smart Query Intelligence",
             "Understand a farmer query, extract entities, and retrieve past KCC answers")

    if "q_input" not in st.session_state:
        st.session_state.q_input = DEMO_QUERIES[0]

    st.markdown("#### Ask a farmer query")
    st.caption("Type any English or romanised-Hindi query. Try a demo query below.")

    cols = st.columns(len(DEMO_QUERIES))
    for col, q in zip(cols, DEMO_QUERIES):
        short = q if len(q) < 22 else q[:20] + "…"
        if col.button(short, key=f"demo_{q[:12]}", use_container_width=True):
            st.session_state.q_input = q

    text = st.text_area("Query", key="q_input", height=92,
                        label_visibility="collapsed",
                        placeholder="e.g. My tomato plants have yellow leaves and insects. What should I do?")

    c1, c2, c3 = st.columns([1, 1, 3])
    run = c1.button("Analyse query", type="primary", use_container_width=True)
    top_k = c2.selectbox("Results", [3, 5, 8], index=1, label_visibility="collapsed")

    if not run:
        st.markdown(
            '<div class="notice soft">Enter a query and press '
            '<b>Analyse query</b> to see classification, entity extraction, and '
            'retrieved historical answers.</div>', unsafe_allow_html=True)
        return

    if not text or not text.strip():
        C.notice("Please enter a query first.", "alert")
        return

    t0 = time.time()
    p = preprocess(text)
    crop_map = crops()

    # ---------------------------------------------------------------- classify
    clf_result = None
    clf_error = None
    try:
        from src.classification.model import predict
        clf_result = predict(text, top_k=3)
    except Exception as exc:
        clf_error = f"{type(exc).__name__}: {exc}"

    # ---------------------------------------------------------------- entities
    ents = extract_entities(p.cleaned, crop_map)
    summary = entity_summary(ents)

    # ---------------------------------------------------------------- retrieve
    eng = engine()
    try:
        res = eng.search(text, top_k=top_k, mode="hybrid")
    except Exception as exc:
        res = {"results": [], "error": f"{type(exc).__name__}: {exc}",
               "semantic_used": False, "latency_ms": {}}

    elapsed = (time.time() - t0) * 1000

    # ---------------------------------------------------------------- header
    C.section("Query understanding")

    left, right = st.columns([1.25, 1])
    with left:
        st.markdown(
            f"""
            <div class="card">
              <div class="card-title">Original</div>
              <div class="res-a" style="margin-bottom:12px">{text}</div>
              <div class="card-title">Cleaned</div>
              <div class="res-a" style="margin-bottom:12px">{p.cleaned or '—'}</div>
              <div class="card-title">Normalised (model input)</div>
              <div class="res-a">{p.model_text or '—'}</div>
            </div>
            """, unsafe_allow_html=True)

        bits = [f"Script: {p.script}"]
        if p.is_hinglish:
            bits.append("Romanised Hindi detected")
        if p.is_template:
            bits.append("Boilerplate template removed")
        if p.spelling_fixes:
            bits.append("Spelling fixes: " + ", ".join(
                f"{a}→{b}" for a, b in p.spelling_fixes[:4]))
        if p.is_corrupt:
            bits.append("Text appears corrupted")
        st.markdown(C.badges(bits, "ghost"), unsafe_allow_html=True)

    with right:
        if clf_result:
            conf = clf_result["confidence"]
            label = "calibrated probability" if clf_result["calibrated"] else "decision score"
            st.markdown(
                f"""
                <div class="card">
                  <div class="card-sub">Predicted query type</div>
                  <div style="font-family:Fraunces,serif;font-size:1.5rem;
                       font-weight:700;color:#0E3B2E">{clf_result['label']}</div>
                  <div class="scorebar"><div style="width:{conf*100:.1f}%"></div></div>
                  <div class="res-meta">{label}: {conf:.3f}</div>
                </div>
                """, unsafe_allow_html=True)
            alt = [f"{t['label']} · {t['score']:.2f}" for t in clf_result["top"][1:]]
            if alt:
                st.markdown("**Also plausible:** " + C.badges(alt, "ghost"),
                            unsafe_allow_html=True)
        else:
            C.notice(f"Classifier unavailable: {clf_error}", "alert")

    # ---------------------------------------------------------------- entities
    C.section("Extracted entities", "keyword/gazetteer based — not a supervised NER model")
    if summary:
        rows = []
        for kind, vals in summary.items():
            rows.append(
                f'<div style="margin-bottom:8px"><span class="badge gold">'
                f'{ENTITY_LABELS.get(kind, kind)}</span> '
                + "".join(f'<span class="badge">{v}</span>' for v in vals)
                + "</div>")
        st.markdown("".join(rows), unsafe_allow_html=True)
    else:
        C.notice("No agricultural entities recognised in this query.", "soft")

    if summary.get("crop"):
        st.caption(f"Location and season come from call metadata, not the query "
                   f"text — the audit found district names in only 4.3% of queries.")

    # ---------------------------------------------------------------- results
    C.section("Retrieved historical answers",
              f"hybrid retrieval · {res.get('latency_ms', {}).get('total', elapsed):.0f} ms")
    C.disclaimer()

    lang = st.radio("Answer language", ["Original", "English (where available)"],
                    horizontal=True, key="qi_lang")

    if not res.get("results"):
        C.empty_state(res.get("error", "No similar queries found in the corpus."))
        return

    if not res.get("semantic_used"):
        st.caption("Semantic model unavailable — showing TF-IDF retrieval only.")

    for i, r in enumerate(res["results"], start=1):
        meta = [f"{r['tfidf_score']:.2f} lexical"]
        if r["semantic_score"] is not None:
            meta.append(f"{r['semantic_score']:.2f} semantic")
        for k, lbl in (("crop", "Crop"), ("state", "State"), ("year", "Year")):
            if r.get(k):
                meta.append(f"{lbl}: {r[k]}")
        if r["n_rows"] > 1:
            meta.append(f"seen {r['n_rows']}×")
        ans = r["answer"]
        if lang.startswith("English") and r.get("answer_en"):
            ans = r["answer_en"] + "  [EN]"
        C.result_row(
            rank=i,
            query=r["query"],
            answer=ans or "(no answer recorded)",
            meta=meta,
            score=r["hybrid_score"],
            score_label="hybrid score",
            reasons=r["explanation"]["reasons"],
            extra_badges=[b for b in [r["query_type"], r["season"]] if b],
        )

    with st.expander("How this result was produced"):
        st.markdown(
            f"""
**Pipeline**
1. **Clean** — HTML-unescape, Unicode NFKC, whitespace collapse, template masking.
2. **Normalise** — lowercase, punctuation-light, curated spelling dictionary, romanised-Hindi glossing.
3. **Classify** — TF-IDF word (1–2) + char (3–5) → linear SVM, trained on 100% training data with a group-aware split.
4. **Extract** — gazetteer over {len(crop_map)} crop labels plus pest/disease/fertilizer/symptom lexicons.
5. **Retrieve** — hybrid score = {res['weights']['tfidf']:.1f} × TF-IDF cosine + {res['weights']['semantic']:.1f} × multilingual embedding cosine.

**Latency:** TF-IDF {res['latency_ms'].get('tfidf')} ms
{'· semantic ' + str(res['latency_ms'].get('semantic')) + ' ms' if res['latency_ms'].get('semantic') else ''}
· end-to-end {elapsed:.0f} ms
            """)
