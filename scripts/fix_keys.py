p = "src/ui/pages/overview.py"
s = open(p, encoding="utf-8").read()
s = s.replace('key="ov_state"', 'key="ov_state_sel"')
s = s.replace('key="ov_crop"', 'key="ov_crop_sel"')
s = s.replace('key="ov_year"', 'key="ov_year_sel"')
s = s.replace('key="ov_season"', 'key="ov_season_sel"')
open(p, "w", encoding="utf-8").write(s)
print("done")
PY