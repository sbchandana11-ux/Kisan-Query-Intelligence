p = "scripts/error_analysis.py"
lines = open(p, encoding="utf-8").read().splitlines()
for i, l in enumerate(lines):
    if "Error Analysis" in l:
        lines[i] = '        "# Error Analysis - Kisan Query Intelligence",'
open(p, "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("fixed")
PY