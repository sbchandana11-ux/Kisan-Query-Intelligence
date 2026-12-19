p = "src/ui/pages/topics.py"
s = open(p, encoding="utf-8").read()

# Move the topic_labels loading block before "Discovered topics"
old_block = '''    # Human-readable topic labels (auto-generated from keywords; review recommended)
    import json as _json
    from pathlib import Path as _Path
    _labels_path = _Path("models/topic_labels.json")
    topic_labels = {}
    if _labels_path.exists():
        topic_labels = _json.loads(_labels_path.read_text(encoding="utf-8"))
'''
# Remove the old block
s = s.replace(old_block, "")

# Insert before "C.section(\"Discovered topics\")"
insert = '''    # Human-readable topic labels (auto-generated from keywords; review recommended)
    import json as _json
    from pathlib import Path as _Path
    _labels_path = _Path("models/topic_labels.json")
    topic_labels = {}
    if _labels_path.exists():
        topic_labels = _json.loads(_labels_path.read_text(encoding="utf-8"))

'''
s = s.replace('    C.section("Discovered topics")', insert + '    C.section("Discovered topics")', 1)

open(p, "w", encoding="utf-8").write(s)
print("done")
PY