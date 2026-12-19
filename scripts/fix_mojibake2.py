p = "src/ui/pages/overview.py"
data = open(p, "rb").read()
data = data.replace(b"\xe2\x80\x93", b"-")
open(p, "wb").write(data)
print("done")
PY