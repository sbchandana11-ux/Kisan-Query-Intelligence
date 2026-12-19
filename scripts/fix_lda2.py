"""Rewrite the tail of lda_model.py: remove duplicate assign_topics, fix index handling."""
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
    mask = (~df["is_template"].fillna(False).astype(bool)) & \\
           (~df["query_corrupt"].fillna(False).astype(bool))
    usable = df[mask].copy()
    texts = pd.Series(batch_model_text(usable["query_clean"]), index=usable.index)
    texts = texts.map(lambda t: " ".join(
        w for w in content_tokens(t) if w not in EXTRA_STOP and len(w) > 2
    ))
    keep = texts.str.len() > 0
    texts = texts[keep]
    positions = list(texts.index.to_numpy())
    X = vec.transform(list(texts))
    dist = lda.transform(X)
    out = df.copy()
    out["topic_id"] = pd.NA
    out["topic_weight"] = pd.NA
    out.iloc[positions, out.columns.get_loc("topic_id")] = dist.argmax(axis=1)
    out.iloc[positions, out.columns.get_loc("topic_weight")] = dist.max(axis=1)
    return out
'''
open(p, "w", encoding="utf-8").write(head + clean)
print("assign_topics count:", open(p).read().count("def assign_topics"))
PY