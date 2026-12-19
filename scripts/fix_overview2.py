p = "src/ui/pages/overview.py"
data = open(p, "rb").read()
data = data.replace(b'    "\xf0\x9f\x8c\xbe Kisan Query Intelligence",', b'    "Kisan Query Intelligence",')
data = data.replace(b'    "\xf0\x9f\x8c\xb1 AI-powered agricultural query understanding and knowledge discovery"', b'    "AI-powered agricultural query understanding and knowledge discovery"')
open(p, "wb").write(data)
print("done")
PY