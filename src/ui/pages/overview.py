"""Page 1 â€” Overview: executive dashboard from real dataset values."""
from __future__ import annotations

import plotly.express as px
import streamlit as st

from src.analytics import aggregate as agg
from src.ui import components as C
from src.ui.data import train_df
from src.utils.config import PALETTE as P


def _bar(df, x, y, title, color=P["green"], height=300, horiz=False):
    if df.empty:
        C.empty_state("No data for this selection.")
        return
    if horiz:
        fig = px.bar(df, x=y, y=x, orientation="h", title=title,
                     color_discrete_sequence=[color], text=y)
        fig.update_traces(texttemplate="%{text:,}", textposition="outside",
                          cliponaxis=False)
        fig.update_layout(yaxis=dict(autorange="reversed"), height=height)
    else:
        fig = px.bar(df, x=x, y=y, title=title,
                     color_discrete_sequence=[color], text=y)
        fig.update_traces(texttemplate="%{text:,}", textposition="outside",
                          cliponaxis=False)
        fig.update_layout(height=height)
    fig.update_layout(title_font_size=13, title_x=0, showlegend=False,
                      margin=dict(t=44, b=10, l=10, r=20))
    st.plotly_chart(fig, use_container_width=True)



def render():
    C.header(
    "Kisan Query Intelligence",
    "AI-powered agricultural query understanding and knowledge discovery"
)

    df = train_df()

   
    

    o = agg.overview(df)

    C.section("Corpus at a glance")
    C.kpi_grid([
        ("Total queries", f"{o['total_queries']:,}", "training records", True),
        ("Unique queries", f"{o['unique_queries']:,}",
         f"{o['duplicate_rate']*100:.1f}% duplicate rate"),
        ("States", o["states"], f"{o['districts']:,} districts"),
        ("Query types", o["query_types"], "after cleaning"),
        ("Crops", o["crops"], "labelled values"),
        ("Time span", f"{o['date_min'].year}-{o['date_max'].year}",
         f"{o['date_min']:%b %Y} â†’ {o['date_max']:%b %Y}"),
    ])

    C.section("Filters", "applies to every chart on this page")
    c1, c2, c3, c4 = st.columns(4)

    states = ["All"] + agg.options(df, "state", 40)
    state = c1.selectbox("State", states, key="ov_state_sel")
    sub = df if state == "All" else df[df["StateName_clean"] == state]

    crops_l = ["All"] + agg.options(sub, "crop", 40)
    crop = c2.selectbox("Crop", crops_l, key="ov_crop_sel")
    if crop != "All":
        sub = sub[sub["Crop_clean"] == crop]

    years = ["All"] + sorted(
        df["year_i"].dropna().astype(int).unique().tolist()
    )
    year = c3.selectbox("Year", years, key="ov_year_sel")
    if year != "All":
        sub = sub[sub["year_i"] == int(year)]

    seasons = ["All"] + agg.options(df, "season", 10)
    season = c4.selectbox("Season", seasons, key="ov_season_sel")
    if season != "All":
        sub = sub[sub["Season_clean"] == season]

    st.caption(f"Showing **{len(sub):,}** of {len(df):,} records")

    C.section("Volume and composition")
    left, right = st.columns([1.45, 1])

    with left:
        freq = st.radio(
            "Time granularity", ["Year", "Month"],
            horizontal=True,
            label_visibility="collapsed"
        )
        vol = agg.volume_over_time(
            sub, "year" if freq == "Year" else "month"
        )
        if not vol.empty:
            fig = px.area(vol, x="period", y="count",
                          title=f"Query volume by {freq.lower()}")
            fig.update_traces(
                line=dict(color=P["deep"], width=2),
                fillcolor="rgba(31,122,92,0.16)"
            )
            fig.update_layout(
                height=320, title_font_size=13, title_x=0,
                margin=dict(t=44, b=10, l=10, r=10)
            )
            st.plotly_chart(fig, use_container_width=True)

    with right:
        qt = agg.top_counts(sub, "query_type", 9)
        _bar(qt, "label", "count", "Top query types",
             P["deep"], 320, horiz=True)

    c1, c2 = st.columns(2)
    with c1:
        _bar(agg.top_counts(sub, "crop", 10), "label", "count",
             "Top crops", P["green"], 330, horiz=True)
    with c2:
        _bar(agg.top_counts(sub, "state", 10), "label", "count",
             "Top states", P["gold"], 330, horiz=True)

    C.section("Distribution mix")
    c1, c2, c3 = st.columns(3)

    with c1:
        sd = agg.season_distribution(sub)
        if not sd.empty:
            fig = px.pie(
                sd, names="season", values="count", hole=0.58,
                title="Season",
                color_discrete_sequence=[
                    P["deep"], P["green"], P["gold"], "#94B3A2"
                ]
            )
            fig.update_layout(
                height=300, title_font_size=13,
                margin=dict(t=40, b=0, l=0, r=0)
            )
            st.plotly_chart(fig, use_container_width=True)

    with c2:
        sec = agg.top_counts(sub, "sector", 6)
        if not sec.empty:
            fig = px.pie(
                sec, names="label", values="count", hole=0.58,
                title="Sector",
                color_discrete_sequence=[
                    P["green"], P["deep"], P["gold"], "#7FA88F",
                    "#B08D3F", "#4E7A66"
                ]
            )
            fig.update_layout(
                height=300, title_font_size=13,
                margin=dict(t=40, b=0, l=0, r=0)
            )
            st.plotly_chart(fig, use_container_width=True)

    with c3:
        cat = agg.top_counts(sub, "category", 8)
        _bar(cat, "label", "count", "Category",
             P["deep"], 300, horiz=True)

    C.section("Data quality signals",
              "why the corpus needs cleaning before modelling")

    q = [
        ("Boilerplate template", f"{o['template_share']*100:.1f}%",
         "queries starting 'Farmer asked query on â€¦'"),
        ("Missing answers", f"{o['answers_missing']:,}",
         "empty or 'NA' agent responses"),
        ("Duplicate queries", f"{o['duplicate_rate']*100:.1f}%",
         f"only {o['unique_queries']:,} distinct queries"),
        ("Corrupt text", f"{int(df['query_corrupt'].sum()):,}",
         "non-ASCII destroyed into '?' runs"),
        ("Crop = 'Others'", f"{(df['Crop_clean'] == 'Others').mean()*100:.1f}%",
         "no specific crop label"),
        ("Season missing", f"{df['Season_clean'].isna().mean()*100:.1f}%",
         "NA or sentinel"),
    ]

    C.kpi_grid(q)

    st.caption(
        "Sentinels (0, 9999, NA, NULL) and whitespace-padded labels are "
        "excluded from every chart, so 'missing' is never plotted as "
        "a real category."
    )
