import json
m = json.load(open("models/lda_meta.json", encoding="utf-8"))
for t in m["topics"]:
    print("Topic %d: %s" % (t["id"], ", ".join(t["keywords"][:10])))
PY