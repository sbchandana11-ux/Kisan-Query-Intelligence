src = open("src/ui/theme.py").read()
lines = src.splitlines()
count = 0
for i, line in enumerate(lines, 1):
    cleaned = line.replace("{{", "").replace("}}", "")
    if "{" in cleaned or "}" in cleaned:
        if 'f"""' not in line and "P[" not in line and "LOGO_SVG" not in line:
            print(f"{i}: {line.strip()[:90]}")
            count += 1
            if count > 60:
                break
PY