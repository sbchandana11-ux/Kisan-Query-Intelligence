"""Kisan Query Intelligence — Streamlit entry point.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

st.set_page_config(
    page_title="Kisan Query Intelligence",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

from src.ui import components as C          # noqa: E402
from src.ui import theme                     # noqa: E402
    

PAGES = {
    "Overview": ("src.ui.pages.overview", "Corpus dashboard"),
    "Query Intelligence": ("src.ui.pages.query", "Analyse a query"),
    "Classification": ("src.ui.pages.classification", "Predict query type"),
    "Semantic Search": ("src.ui.pages.search", "Retrieval lab"),
    "Topics": ("src.ui.pages.topics", "LDA topics"),
    "Analytics": ("src.ui.pages.analytics", "Agriculture trends"),
    "Evaluation Lab": ("src.ui.pages.evaluation", "Measured metrics"),
    "Word Sense (experimental)": ("src.ui.pages.wsd", "Disambiguation demo"),
}


def main() -> None:
    theme.inject()
    theme.register_plotly_template()

    C.sidebar_brand()
    st.sidebar.markdown(
        '<div style="font-size:.66rem;letter-spacing:.09em;text-transform:uppercase;'
        'color:#8FA79B;padding:2px 0 8px">Navigation</div>',
        unsafe_allow_html=True)

    choice = st.sidebar.radio(
        "Page", list(PAGES), label_visibility="collapsed",
        format_func=lambda k: k,
    )


    st.sidebar.markdown(
        '<div class="side-note">Historical KCC records are shown for research and '
        'decision support. They are not a verified current advisory. '
        'Personal data is masked before display.</div>',
        unsafe_allow_html=True)

    st.sidebar.markdown(
        '<div class="side-note">  Multilingual NLP for Farmer Query '
        'Understanding · 109,500 records · CPU-only</div>',
        unsafe_allow_html=True)


    module_path, _ = PAGES[choice]
    try:
        mod = __import__(module_path, fromlist=["render"])
        mod.render()
    except FileNotFoundError as exc:
        C.header("Setup required", "Some model artifacts are missing")
        C.notice(f"{exc}", "alert")
        st.code("python scripts/build_all.py --with-embeddings", language="bash")
    except Exception as exc:  # keep the app alive and show a real error
        C.header("Something went wrong", choice)
        C.notice(f"{type(exc).__name__}: {exc}", "alert")
        with st.expander("Traceback"):
            import traceback
            st.code(traceback.format_exc(), language="python")


if __name__ == "__main__":
    main()
