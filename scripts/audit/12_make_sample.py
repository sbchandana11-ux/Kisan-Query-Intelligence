"""Step 12: build a small SANITIZED sample from TRAIN only.

- stratified by QueryType (top classes) so every major topic appears
- PII masked: phone numbers, emails, URLs, Aadhaar-like ids
- test split is NOT sampled (kept untouched)
"""
import json
import re
import sys

import pandas as pd

sys.path.insert(0, "scripts/audit")
from common import load

N = 200
tr = load("train")

MASK = {
    "phone10": (re.compile(r"(?<!\d)([6-9]\d{4})\d{5}(?!\d)"), r"\1XXXXX"),
    "phone91": (re.compile(r"(\+?91[-\s]?)([6-9]\d{4})\d{5}(?!\d)"), r"\1\2XXXXX"),
    "email": (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "<EMAIL>"),
    "url": (re.compile(r"https?://\S+|www\.\S+"), "<URL>"),
    "aadhaar": (re.compile(r"(?<!\d)\d{4}\s?\d{4}\s?\d{4}(?!\d)"), "<ID-12DIGIT>"),
}


def sanitize(t: str) -> str:
    if not isinstance(t, str):
        return t
    for _, (pat, rep) in MASK.items():
        t = pat.sub(rep, t)
    return t


def clean(s: pd.Series) -> pd.Series:
    x = s.astype(str)
    x = x.str.replace("[\t\r\n\u00a0]+", " ", regex=True)
    return x.str.replace(r"\s+", " ", regex=True).str.strip()


# stratify on QueryType (top 10 classes + "other")
qt = clean(tr["QueryType"])
top = qt.value_counts().head(10).index
stratum = qt.where(qt.isin(top), "__other__")

parts = []
per = max(1, N // (len(top) + 1))
for key, g in tr.groupby(stratum, observed=True):
    parts.append(g.sample(min(per, len(g)), random_state=42))
sample = pd.concat(parts).sample(frac=1, random_state=42).head(N).reset_index(drop=True)

out = pd.DataFrame({
    "row_id": sample.index,
    "kcc_call_id": sample["KCCCallID"],
    "state": clean(sample["StateName"]),
    "district": clean(sample["DistrictName"]),
    "block": clean(sample["BlockName"]),
    "crop": clean(sample["Crop"]),
    "category": clean(sample["Category"]),
    "query_type": clean(sample["QueryType"]),
    "season": clean(sample["Season"]),
    "sector": clean(sample["Sector"]),
    "query_text": clean(sample["QueryText"]).map(sanitize),
    "answer": clean(sample["KccAns"]).map(sanitize),
    "answer_en": clean(sample["KccAns_eng"]).map(sanitize),
    "created_on": sample["CreatedOn"],
})

out.to_csv("data/samples/sample_train_sanitized.csv", index=False, encoding="utf-8-sig")
out.to_json("data/samples/sample_train_sanitized.jsonl", orient="records",
            lines=True, force_ascii=False)

# quick verification
chk = pd.read_csv("data/samples/sample_train_sanitized.csv")
left = 0
for col in ("query_text", "answer"):
    s = chk[col].fillna("")
    left += int(s.str.contains(r"(?<!\d)[6-9]\d{9}(?!\d)", regex=True).sum())
    left += int(s.str.contains(r"[\w.+-]+@[\w-]+\.[\w.]+", regex=True).sum())
print(f"rows written: {len(chk)}")
print(f"residual unmasked PII hits: {left}")
print(f"columns: {list(chk.columns)}")
print(f"\nquery_type spread:\n{chk['query_type'].value_counts().to_string()}")
print(f"\nfile sizes:")
import os
for p in ("data/samples/sample_train_sanitized.csv",
          "data/samples/sample_train_sanitized.jsonl"):
    print(f"  {p}: {os.path.getsize(p)/1024:.1f} KB")
