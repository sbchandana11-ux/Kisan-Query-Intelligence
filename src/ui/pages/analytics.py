"""Page 6 — Agricultural Analytics with interactive filters."""
from __future__ import annotations

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.analytics import aggregate as agg
from src.ui import components as C
from src.ui.data import train_df
from src.utils.config import PALETTE as P


def render() -> None:
    C.header("Agricultural Analytics",
             "Where, when, and about what Indian farmers ask the Kisan Call Centre")

    df = train_df()

    C.section("Filters")
    c1, c2, c3 = st.columns(3)
    state = c1.selectbox("State", ["All"] + agg.options(df, "state", 40), key="an_state")
    sub = df if state == "All" else df[df["StateName_clean"] == state]

    district = c2.selectbox("District", ["All"] + agg.options(sub, "district", 120),
                            key="an_district")
    if district != "All":
        sub = sub[sub["DistrictName_clean"] == district]

    qtype = c3.selectbox("Query type", ["All"] + agg.options(df, "query_type", 60),
                         key="an_qtype")
    if qtype != "All":
        sub = sub[sub["QueryType_clean"] == qtype]

    c4, c5, c6 = st.columns(3)
    crop = c4.selectbox("Crop", ["All"] + agg.options(df, "crop", 60), key="an_crop")
    if crop != "All":
        sub = sub[sub["Crop_clean"] == crop]
    season = c5.selectbox("Season", ["All"] + agg.options(df, "season", 6), key="an_season")
    if season != "All":
        sub = sub[sub["Season_clean"] == season]
    years = sorted(df["year_i"].dropna().astype(int).unique().tolist())
    yr = c6.selectbox("Year", ["All"] + years, key="an_year")
    if yr != "All":
        sub = sub[sub["year_i"] == int(yr)]

    st.caption(f"**{len(sub):,}** records match · {len(sub)/len(df)*100:.1f}% of corpus")

    if sub.empty:
        C.empty_state("No records match this filter combination.")
        return

    o = agg.overview(sub)
    C.kpi_grid([
        ("Records", f"{o['total_queries']:,}", ""),
        ("States", o["states"], ""),
        ("Districts", o["districts"], ""),
        ("Crops", o["crops"], ""),
        ("Query types", o["query_types"], ""),
        ("Missing answers", f"{o['answers_missing']:,}", ""),
    ])

    # ---------------------------------------------------------------- trends
    C.section("Query volume over time")
    freq = st.radio("Granularity", ["Year", "Month"], horizontal=True,
                    key="an_freq", label_visibility="collapsed")
    vol = agg.volume_over_time(sub, "year" if freq == "Year" else "month")
    if not vol.empty:
        fig = px.area(vol, x="period", y="count")
        fig.update_traces(line=dict(color=P["deep"], width=2),
                          fillcolor="rgba(31,122,92,0.15)")
        fig.update_layout(height=300, title_font_size=13, title_x=0,
                          margin=dict(t=20, b=10, l=10, r=10))
        st.plotly_chart(fig, use_container_width=True)

    # ---------------------------------------------------------------- geo
    C.section("Geographic distribution")
    c1, c2 = st.columns(2)
    with c1:
        top = agg.top_counts(sub, "state", 12)
        fig = px.bar(top, x="count", y="label", orientation="h",
                     color="count", color_continuous_scale=["#E4EFE8", P["green"], P["deep"]],
                     text="count")
        fig.update_traces(texttemplate="%{text:,}", textposition="outside",
                          cliponaxis=False)
        fig.update_layout(height=380, showlegend=False, coloraxis_showscale=False,
                          title="Top states", title_font_size=13, title_x=0,
                          yaxis=dict(autorange="reversed"),
                          margin=dict(t=44, b=10, l=10, r=20))
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        topd = agg.top_counts(sub, "district", 12)
        fig = px.bar(topd, x="count", y="label", orientation="h",
                     color="count", color_continuous_scale=["#F6EED6", P["gold"], "#8A6D12"],
                     text="count")
        fig.update_traces(texttemplate="%{text:,}", textposition="outside",
                          cliponaxis=False)
        fig.update_layout(height=380, showlegend=False, coloraxis_showscale=False,
                          title="Top districts", title_font_size=13, title_x=0,
                          yaxis=dict(autorange="reversed"),
                          margin=dict(t=44, b=10, l=10, r=20))
        st.plotly_chart(fig, use_container_width=True)

    # ---------------------------------------------------------------- matrix
    C.section("Crop × Query type matrix", "what farmers ask about each crop")
    mat = agg.crosstab_matrix(sub, "crop", "query_type", top_rows=12, top_cols=9)
    if not mat.empty:
        fig = px.imshow(mat.values, x=mat.columns, y=mat.index,
                        color_continuous_scale=["#F7F5EF", "#9CC3AE", P["deep"]],
                        aspect="auto", text_auto=True)
        fig.update_layout(height=430, title_font_size=13, title_x=0,
                          xaxis_title=None, yaxis_title=None,
                          margin=dict(t=30, b=10, l=10, r=10))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Counts of records; sentinel labels excluded.")
    else:
        C.empty_state("Not enough data for a matrix with this filter.")

    # ---------------------------------------------------------------- concerns
    C.section("Top agricultural concerns")
    c1, c2 = st.columns(2)
    with c1:
        qt = agg.top_counts(sub, "query_type", 12)
        fig = px.bar(qt, x="label", y="count",
                     color_discrete_sequence=[P["deep"]])
        fig.update_layout(height=340, title="Query types", title_font_size=13,
                          title_x=0, xaxis_tickangle=-35,
                          margin=dict(t=44, b=10, l=10, r=10))
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        cr = agg.top_counts(sub, "crop", 12)
        fig = px.bar(cr, x="label", y="count",
                     color_discrete_sequence=[P["green"]])
        fig.update_layout(height=340, title="Crops", title_font_size=13,
                          title_x=0, xaxis_tickangle=-35,
                          margin=dict(t=44, b=10, l=10, r=10))
        st.plotly_chart(fig, use_container_width=True)

    # ---------------------------------------------------------------- season
    C.section("Seasonality")
    c1, c2 = st.columns([1, 1.4])
    with c1:
        sd = agg.season_distribution(sub)
        if not sd.empty:
            fig = px.pie(sd, names="season", values="count", hole=0.55,
                         color_discrete_sequence=[P["deep"], P["green"],
                                                  P["gold"], "#94B3A2"])
            fig.update_layout(height=310, title="Season split",
                              title_font_size=13, margin=dict(t=40, b=0, l=0, r=0))
            st.plotly_chart(fig, use_container_width=True)
            st.caption(f"{(sub['Season_clean'].isna().mean()*100):.1f}% of these "
                       f"records have no usable season label.")
    with c2:
        if sub["month_i"].notna().any():
            m = (sub.dropna(subset=["month_i"])
                 .assign(month=lambda d: d["month_i"].astype(int))
                 .groupby("month").size().reindex(range(1, 13), fill_value=0))
            fig = go.Figure(go.Bar(x=[f"{i:02d}" for i in m.index], y=m.values,
                                   marker_color=P["green"]))
            fig.update_layout(height=310, title="Queries by month of year",
                              title_font_size=13, title_x=0,
                              xaxis_title="Month", yaxis_title="Records",
                              margin=dict(t=44, b=10, l=10, r=10))
            st.plotly_chart(fig, use_container_width=True)

    # ---------------------------------------------------------------- table
    with st.expander("Raw aggregate table"):
        t = agg.top_counts(sub, "district", 25)
        st.dataframe(t, use_container_width=True, hide_index=True)
