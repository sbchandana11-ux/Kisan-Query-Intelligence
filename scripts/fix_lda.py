"""Fix duplicate assign_topics in lda_model.py."""
p = "src/topics/lda_model.py"
s = open(p, encoding="utf-8").read()
marker = "\n\ndef assign_topics(df: pd.DataFrame) -> pd.DataFrame:"
idx = s.find(marker)
head = s[:idx]
clean = '''
def assign_topics(df: pd.DataFrame) -> pd.DataFrame:
    """Attach dominant topic + weight to every row (for trend analysis)."""
    obj, meta = load()
    lda, vec = obj["lda"], obj["vectorizer"]
    df = df.reset_index(drop=True).copy()
    docs, positions = _docs(df)
    X = vec.transform(list(docs))
    dist = lda.transform(X)
    out = df.copy()
    out["topic_id"] = pd.NA
    out["topic_weight"] = pd.NA
    out.loc[positions, "topic_id"] = dist.argmax(axis=1)
    out.loc[positions, "topic_weight"] = dist.max(axis=1)
    return out
'''
open(p, "w", encoding="utf-8").write(head + clean)
print("assign_topics count:", s.count("def assign_topics"))
print("new count:", open(p).read().count("def assign_topics"))
PY