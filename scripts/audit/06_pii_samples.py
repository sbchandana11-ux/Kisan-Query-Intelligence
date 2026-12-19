"""Step 6: PII scan, representative samples, fuzzy spelling variants."""
import json
import random
import re
import sys
from difflib import SequenceMatcher

import pandas as pd

sys.path.insert(0, "scripts/audit")
from common import load

random.seed(42)
tr = load("train")
te = load("test")
res = {}

# ---------------- PII scan ----------------
print("=" * 80)
print("PII / SENSITIVE PATTERN SCAN (QueryText, KccAns)")
print("=" * 80)
PATS = {
    "10digit_mobile": r"(?<!\d)[6-9]\d{9}(?!\d)",
    "phone_with_91": r"(?:\+?91[-\s]?)?[6-9]\d{9}",
    "email": r"[\w.+-]+@[\w-]+\.[\w.]+",
    "aadhaar_like_12": r"(?<!\d)\d{4}\s?\d{4}\s?\d{4}(?!\d)",
    "landline": r"\b0\d{2,4}[-\s]?\d{6,8}\b",
    "url": r"https?://\S+|www\.\S+",
}
pii = {}
for col in ("QueryText", "KccAns"):
    s = tr[col].fillna("").astype(str)
    pii[col] = {}
    for name, pat in PATS.items():
        n = int(s.str.contains(pat, regex=True).sum())
        pii[col][name] = n
        print(f"  {col:10s} {name:18s} {n:6d}")
res["pii_train"] = pii
te_pii = {}
for col in ("QueryText", "KccAns"):
    s = te[col].fillna("").astype(str)
    te_pii[col] = {name: int(s.str.contains(pat, regex=True).sum()) for name, pat in PATS.items()}
print("  TEST:", te_pii)
res["pii_test"] = te_pii

# show a couple of masked examples of 10-digit hits
s = tr["QueryText"].fillna("").astype(str)
hits = s[s.str.contains(PATS["10digit_mobile"], regex=True)]
print(f"\n  sample rows containing 10-digit-like numbers ({len(hits)}):")
for t in hits.head(5):
    print("    -", re.sub(r"(?<!\d)([6-9]\d{4})\d{5}(?!\d)", r"\1XXXXX", t)[:140])

# ---------------- samples ----------------
print("\n" + "=" * 80)
print("RANDOM SAMPLE RECORDS (train)")
print("=" * 80)
cols = ["KCCCallID", "StateName", "DistrictName", "Crop", "Category", "QueryType",
        "Season", "QueryText", "KccAns", "CreatedOn"]
idx = random.sample(range(len(tr)), 8)
samples = []
for i in idx:
    row = tr.iloc[i]
    rec = {c: (None if pd.isna(row[c]) else str(row[c])) for c in cols}
    samples.append(rec)
    print("\n--- row", i, "---")
    for c in cols:
        v = rec[c]
        if v is None:
            continue
        print(f"  {c:14s}: {v[:300]!r}")
res["samples"] = samples

# ---------------- templated query detection ----------------
print("\n" + "=" * 80)
print("TEMPLATE / BOILERPLATE QUERY PATTERNS")
print("=" * 80)
s = tr["QueryText"].fillna("").astype(str)
tpl = {
    "Farmer asked query on ...": int(s.str.match(r"(?i)^farmer asked query on").sum()),
    "starts with 'asked about'": int(s.str.match(r"(?i)^asked about").sum()),
    "ends with '?'": int(s.str.strip().str.endswith("?").sum()),
    "all caps": int(s.str.isupper().sum()),
    "len<=3 chars": int((s.str.len() <= 3).sum()),
    "pure digits": int(s.str.match(r"^\d+$").sum()),
}
for k, v in tpl.items():
    print(f"  {k:28s} {v:7d}  ({100*v/len(tr):5.2f}%)")
res["templates"] = tpl
print("\n  top 15 exact QueryText values:")
for k, v in s.value_counts().head(15).items():
    print(f"    {v:7d}  {k[:100]!r}")

# ---------------- fuzzy spelling variants ----------------
print("\n" + "=" * 80)
print("NEAR-DUPLICATE SPELLINGS (difflib ratio >= 0.90, canonical keys)")
print("=" * 80)
fuzzy = {}
for col in ("DistrictName", "StateName", "Crop"):
    vals = tr[col].astype(str).str.strip().str.upper().value_counts()
    vals = vals[vals >= 20]           # only reasonably frequent, keeps it cheap
    keys = list(vals.index)
    pairs = []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = keys[i], keys[j]
            if abs(len(a) - len(b)) > 4:
                continue
            r = SequenceMatcher(None, a, b).ratio()
            if r >= 0.90 and a != b:
                pairs.append((round(r, 3), a, int(vals[a]), b, int(vals[b])))
    pairs.sort(reverse=True)
    fuzzy[col] = pairs[:25]
    print(f"\n  {col}: {len(pairs)} near-duplicate pairs among {len(keys)} frequent values")
    for p in pairs[:15]:
        print(f"    {p[0]}  {p[1]!r}({p[2]})  ~  {p[3]!r}({p[4]})")
res["fuzzy"] = fuzzy

with open("reports/_audit/pii_samples_fuzzy.json", "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=2)
print("\nwrote reports/_audit/pii_samples_fuzzy.json")
