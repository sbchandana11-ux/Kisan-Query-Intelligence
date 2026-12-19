p = "src/ui/pages/overview.py"
s = open(p, encoding="utf-8").read()
old = '''    # ---------------------------------------------------------------- filters
    C.section("Filters", "applies to every chart on this page")
    c1, c2, c3, c4 = st.columns(4)
    states = ["All"] + agg.options(df, "state", 40)
    state = c1.selectbox("State", states, key="ov_state_sel")
    sub = df if state == "All" else df[df["StateName_clean"] == state]
    crops_l = ["All"] + agg.options(sub, "crop", 40)
    crop = c2.selectbox("Crop", crops_l, key="ov_crop_sel")
    if crop != "All":
        sub = sub[sub["Crop_clean"] == crop]
    years = ["All"] + sorted(df["year_i"].dropna().astype(int).unique().tolist())
    year = c3.selectbox("Year", years, key="ov_year_sel")
    if year != "All":
        sub = sub[sub["year_i"] == int(year)]
    seasons = ["All"] + agg.options(df, "season", 10)
    season = c4.selectbox("Season", seasons, key="ov_season_sel")
    if season != "All":
        sub = sub[sub["Season_clean"] == season]

    st.caption(f"Showing **{len(sub):,}** of {len(df):,} records")
'''
new = ""
assert old in s, "pattern not found"
s = s.replace(old, new, 1)
open(p, "w", encoding="utf-8").write(s)
print("done")
PY