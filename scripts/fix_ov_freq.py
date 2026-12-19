p = "src/ui/pages/overview.py"
s = open(p, encoding="utf-8").read()
s = s.replace('key="ov_freq", label_visibility="collapsed"', 'label_visibility="collapsed"')
s = s.replace('horizontal=True, key="ov_freq",\n            label_visibility="collapsed"', 'horizontal=True,\n            label_visibility="collapsed"')
open(p, "w", encoding="utf-8").write(s)
print("done")
PY