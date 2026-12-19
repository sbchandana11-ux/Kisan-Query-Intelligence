"""Design system: CSS injection + Plotly template."""
from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from src.utils.config import PALETTE as P

# Build CSS with proper brace escaping for f-string
_deep = P["deep"]
_deep2 = P["deep_2"]
_green = P["green"]
_gold = P["gold"]
_ink = P["ink"]
_muted = P["muted"]
_line = P["line"]
_bg = P["bg"]
_surface = P["surface"]

CSS = f"""
<style>

/* ================= GLOBAL LIGHT THEME ================= */
.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
.main,
.block-container {{
    background-color: {_bg} !important;
    color: {_ink} !important;
}}

[data-testid="stMain"] {{
    background-color: {_bg} !important;
}}

.block-container {{
    padding-top: 1.5rem !important;
    padding-bottom: 3rem !important;
    max-width: 1450px !important;
}}

/* Remove Streamlit branding / toolbar */
#MainMenu,
footer,
[data-testid="stToolbar"] {{
    visibility: hidden !important;
}}

/* ================= MAIN TEXT ================= */
[data-testid="stMain"] h1,
[data-testid="stMain"] h2,
[data-testid="stMain"] h3,
[data-testid="stMain"] h4 {{
    color: {_deep} !important;
}}

[data-testid="stMain"] p,
[data-testid="stMain"] li,
[data-testid="stMain"] label,
[data-testid="stMain"] small {{
    color: #52685D !important;
}}

[data-testid="stCaptionContainer"] p {{
    color: {_muted} !important;
}}

/* ================= HEADER ================= */
.kqi-header {{
    background: linear-gradient(
        118deg,
        {_deep} 0%,
        {_deep2} 55%,
        #1A6B52 100%
    ) !important;
    border-radius: 18px !important;
    padding: 26px 30px !important;
    margin-bottom: 22px !important;
    box-shadow: 0 10px 30px rgba(14,59,46,0.15) !important;
}}

.kqi-title {{
    color: #F7F5EF !important;
    font-size: 1.85rem !important;
    font-weight: 700 !important;
}}

.kqi-sub {{
    color: #D5E6DD !important;
    font-size: 0.92rem !important;
}}

/* Hide PS4 / NLP badge */
.kqi-tag {{
    display: none !important;
}}

/* ================= SIDEBAR ================= */
section[data-testid="stSidebar"] {{
    background: linear-gradient(
        180deg,
        {_deep} 0%,
        #0B3227 100%
    ) !important;
    border-right: 1px solid #0A2C22 !important;
}}

section[data-testid="stSidebar"] * {{
    color: #D9E6DF !important;
}}

section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {{
    color: #F7F5EF !important;
}}

section[data-testid="stSidebar"] .stRadio label {{
    color: #D9E6DF !important;
}}

.side-brand .n {{
    color: #F7F5EF !important;
}}

.side-brand .s {{
    color: {_gold} !important;
}}

.side-note {{
    color: #A8C0B4 !important;
}}

/* ================= INPUTS ================= */
.stTextArea textarea,
.stTextInput input,
[data-testid="stNumberInput"] input {{
    background-color: #FFFFFF !important;
    color: #263B32 !important;
    border: 1px solid #D5DFD7 !important;
    border-radius: 10px !important;
}}

.stTextArea textarea::placeholder,
.stTextInput input::placeholder {{
    color: #829188 !important;
    opacity: 1 !important;
}}

.stTextArea textarea:focus,
.stTextInput input:focus {{
    border-color: #247A58 !important;
    box-shadow: 0 0 0 2px rgba(36,122,88,0.15) !important;
}}

/* ================= BUTTONS ================= */
.stButton > button {{
    background-color: {_deep} !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.55rem 1.15rem !important;
    font-weight: 600 !important;
}}

.stButton > button p,
.stButton > button span,
.stButton > button div {{
    color: #FFFFFF !important;
}}

.stButton > button:hover {{
    background-color: {_green} !important;
}}

.stButton > button:focus {{
    outline: 2px solid {_gold} !important;
}}

/* ================= CARDS ================= */
.kpi,
.card,
.res {{
    background-color: #FFFFFF !important;
    color: #263B32 !important;
    border: 1px solid #E0E6DF !important;
    border-radius: 14px !important;
}}

.kpi .label {{
    color: #718278 !important;
}}

.kpi .value {{
    color: #173F32 !important;
}}

.card-title {{
    color: #173F32 !important;
}}

.card-sub {{
    color: #718278 !important;
}}

/* ================= EXPANDERS ================= */
[data-testid="stExpander"] {{
    background-color: #FFFFFF !important;
    border: 1px solid #E0E6DF !important;
    border-radius: 12px !important;
}}

[data-testid="stExpander"] summary {{
    color: #173F32 !important;
}}

[data-testid="stExpander"] p,
[data-testid="stExpander"] li,
[data-testid="stExpander"] span {{
    color: #263B32 !important;
}}

/* ================= TABS ================= */
.stTabs [data-baseweb="tab-list"] {{
    gap: 5px !important;
}}

.stTabs [data-baseweb="tab"] {{
    color: #52685D !important;
    border-radius: 8px 8px 0 0 !important;
}}

.stTabs [aria-selected="true"] {{
    color: #173F32 !important;
}}

/* ================= DATA TABLES ================= */
.stDataFrame {{
    border: 1px solid #E0E6DF !important;
    border-radius: 10px !important;
    overflow: hidden !important;
}}

/* ================= METRICS ================= */
[data-testid="stMetricValue"] {{
    color: #173F32 !important;
}}

[data-testid="stMetricLabel"] {{
    color: #718278 !important;
}}

/* ================= ALERTS ================= */
[data-testid="stAlert"] {{
    border-radius: 10px !important;
}}

[data-testid="stAlert"] p {{
    color: #263B32 !important;
}}

/* ================= DIVIDERS ================= */
hr {{
    border-color: #E0E6DF !important;
}}

</style>
"""

def inject() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def register_plotly_template() -> None:
    pio.templates["kqi"] = go.layout.Template(
        layout=go.Layout(
            font=dict(family="Inter, Segoe UI, sans-serif", size=12,
                      color=_ink),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            colorway=[_deep, _green, _gold, "#7FA88F", "#B08D3F",
                      "#4E7A66", "#D9C27A", "#94B3A2"],
            margin=dict(l=10, r=10, t=40, b=10),
            xaxis=dict(gridcolor="#EBEEE8", linecolor=_line,
                       zeroline=False, title=None),
            yaxis=dict(gridcolor="#EBEEE8", linecolor=_line,
                       zeroline=False, title=None),
            legend=dict(orientation="h", yanchor="bottom", y=1.02,
                        xanchor="left", x=0, font=dict(size=11)),
            hoverlabel=dict(bgcolor="white", font_size=12,
                            bordercolor=_line),
        )
    )
    pio.templates.default = "kqi"
    
