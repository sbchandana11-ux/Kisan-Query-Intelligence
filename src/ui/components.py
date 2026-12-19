"""Reusable HTML/Streamlit components."""
from __future__ import annotations

import html as _html

import streamlit as st

from src.utils.config import DISCLAIMER, PALETTE as P

LOGO_SVG = f"""
<svg width="46" height="46" viewBox="0 0 48 48" fill="none" xmlns="http://www.w3.org/2000/svg">
  <rect x="1" y="1" width="46" height="46" rx="13" fill="rgba(201,162,39,0.14)" stroke="{P['gold']}" stroke-width="1.2"/>
  <path d="M33.5 13.5c-9 .4-14.6 4.6-15.4 12.4-.2 2 .3 3.9 1.2 5.5 4.4-6.7 9.4-9.9 14.2-11.2-4.2 2.3-8.6 5.8-12.3 12.6"
        stroke="#F7F5EF" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"/>
  <circle cx="30" cy="30" r="6.2" stroke="{P['gold']}" stroke-width="2.1"/>
  <path d="M34.6 34.6 39 39" stroke="{P['gold']}" stroke-width="2.1" stroke-linecap="round"/>
</svg>
"""


def header(title: str, subtitle: str, tag: str = "") -> None:
    st.markdown(
        f"""
        <div class="kqi-header">
            <div class="kqi-header-content">
                <div class="kqi-title">{_html.escape(title)}</div>
                <div class="kqi-sub">{_html.escape(subtitle)}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def sidebar_brand() -> None:
    st.sidebar.markdown(
        f"""
        <div class="side-brand">
          <div style="transform:scale(.82);transform-origin:left center">{LOGO_SVG}</div>
          <div>
            <div class="n">Kisan Query<br/>Intelligence</div>
            <div class="s">Agricultural NLP</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def kpi(label: str, value, foot: str = "", accent: bool = False,
        small: bool = False) -> str:
    cls = "kpi accent" if accent else "kpi"
    vcls = "value small" if small else "value"
    foot_html = f'<div class="foot">{_html.escape(str(foot))}</div>' if foot else ""
    return (f'<div class="{cls}"><div class="label">{_html.escape(label)}</div>'
            f'<div class="{vcls}">{_html.escape(str(value))}</div>{foot_html}</div>')


def kpi_grid(items: list[tuple]) -> None:
    """items: list of (label, value, foot) or (label, value, foot, accent)."""
    cards = []
    for it in items:
        label, value = it[0], it[1]
        foot = it[2] if len(it) > 2 else ""
        accent = it[3] if len(it) > 3 else False
        cards.append(kpi(label, value, foot, accent))
    st.markdown(f'<div class="kpi-grid">{"".join(cards)}</div>',
                unsafe_allow_html=True)


def section(title: str, note: str = "") -> None:
    note_html = f"<span>{_html.escape(note)}</span>" if note else ""
    st.markdown(
        f'<div class="sec-head"><h3>{_html.escape(title)}</h3>{note_html}</div>',
        unsafe_allow_html=True)


def card(title: str, sub: str = "") -> None:
    sub_html = f'<div class="card-sub">{_html.escape(sub)}</div>' if sub else ""
    st.markdown(
        f'<div class="card"><div class="card-title">{_html.escape(title)}</div>'
        f'{sub_html}</div>', unsafe_allow_html=True)


def badges(items: list[str], style: str = "") -> str:
    cls = f"badge {style}".strip()
    return "".join(f'<span class="{cls}">{_html.escape(str(i))}</span>'
                   for i in items if i)


def disclaimer(kind: str = "warn") -> None:
    cls = "notice" if kind == "warn" else f"notice {kind}"
    st.markdown(f'<div class="{cls}">{_html.escape(DISCLAIMER)}</div>',
                unsafe_allow_html=True)


def notice(text: str, kind: str = "soft") -> None:
    cls = "notice" if kind == "soft" else f"notice {kind}"
    st.markdown(f'<div class="{cls}">{_html.escape(text)}</div>',
                unsafe_allow_html=True)


def result_row(rank: int, query: str, answer: str, meta: list[str],
               score: float | None = None, score_label: str = "score",
               reasons: list[str] | None = None,
               extra_badges: list[str] | None = None) -> None:
    score_html = ""
    if score is not None:
        pct = max(0.0, min(1.0, float(score))) * 100
        score_html = (
            f'<div class="scorebar"><div style="width:{pct:.1f}%"></div></div>'
            f'<div class="res-meta">{_html.escape(score_label)}: {score:.3f}</div>'
        )
    meta_html = " · ".join(_html.escape(str(m)) for m in meta if m)
    badges_html = badges(extra_badges or [], "ghost")
    reasons_html = ""
    if reasons:
        reasons_html = (f'<div class="res-meta">Why: '
                        f'{_html.escape("; ".join(reasons))}</div>')
    st.markdown(
        f"""
        <div class="res">
          <div><span class="res-rank">{rank}</span>
            <span class="res-q">{_html.escape(query)}</span></div>
          <div class="res-a">{_html.escape(answer)}</div>
          {score_html}
          <div class="res-meta">{meta_html}</div>
          <div style="margin-top:6px">{badges_html}</div>
          {reasons_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def empty_state(text: str) -> None:
    st.markdown(
        f'<div class="card" style="text-align:center;padding:34px;color:{P["muted"]}">'
        f'{_html.escape(text)}</div>', unsafe_allow_html=True)
