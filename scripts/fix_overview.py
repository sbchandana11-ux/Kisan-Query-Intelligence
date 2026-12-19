p = "src/ui/pages/overview.py"
data = open(p, "rb").read()
data = data.replace(b'    "dYO_ Kisan Query Intelligence",', b'    "Kisan Query Intelligence",')
data = data.replace(b'    "dYO\xc3\x9f AI-powered agricultural query understanding and knowledge discovery"', b'    "AI-powered agricultural query understanding and knowledge discovery"')
open(p, "wb").write(data)
print("done")
PY