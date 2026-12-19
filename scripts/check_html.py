import glob
for f in glob.glob("src/ui/pages/*.py"):
    src = open(f, encoding="utf-8").read()
    lines = src.splitlines()
    for i, line in enumerate(lines, 1):
        stripped = line.strip()
        if stripped == "</div>":
            print(f"{f}:{i}: STRAY DIV")
        if "</div>" in stripped and "markdown" not in stripped and "f\"" not in stripped and "f'" not in stripped and "html" not in stripped:
            print(f"{f}:{i}: SUSPECT: {stripped[:80]}")
PY