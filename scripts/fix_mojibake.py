p = "src/ui/pages/overview.py"
data = open(p, "rb").read()
# Fix mojibake in Time span KPI
import re
data = data.replace(b'\xc3\xa2\xe2\x80\x93', b'-')
open(p, "wb").write(data)
print("done")
PY