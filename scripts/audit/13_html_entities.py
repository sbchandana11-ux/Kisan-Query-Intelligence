"""Step 13: HTML entity encoding in answers (missed by mojibake scan)."""
import html
import re
import sys

import pandas as pd

sys.path.insert(0, "scripts/audit")
from common import load

tr = load("train")
te = load("test")

ENT = re.compile(r"&#\d+;|&#x[0-9A-Fa-f]+;|&[a-zA-Z]{2,8};")

print("=" * 78)
print("HTML ENTITY ENCODING")
print("=" * 78)
for name, df in (("train", tr), ("test", te)):
    for col in ("QueryText", "KccAns", "KccAns_eng"):
        s = df[col].fillna("").astype(str)
        n = int(s.str.contains(ENT, regex=True).sum())
        print(f"  {name:5s} {col:10s} rows with HTML entities: {n:6d} ({100*n/len(df):5.2f}%)")

s = tr["KccAns"].fillna("").astype(str)
mask = s.str.contains(ENT, regex=True)
print(f"\n  examples of raw entity text:")
for t in s[mask].head(3):
    print(f"    RAW : {t[:150]!r}")
    print(f"    DEC : {html.unescape(t)[:150]!r}\n")

print("=" * 78)
print("OTHER ANSWER-SIDE ARTIFACTS")
print("=" * 78)
a = tr["KccAns"].fillna("").astype(str)
arts = {
    "empty": (a.str.strip() == "").sum(),
    "'NA' only": (a.str.strip().str.upper() == "NA").sum(),
    "starts with tab": a.str.startswith("\t").sum(),
    "contains http/www": a.str.contains(r"https?://|www\.", regex=True).sum(),
    "contains <br>": a.str.contains(r"<br\s*/?>", regex=True, case=False).sum(),
    "contains any <tag>": a.str.contains(r"<[a-zA-Z/][^>]{0,20}>", regex=True).sum(),
    "contains 'Recommended'": a.str.contains("recommended", case=False).sum(),
    "all caps": a.str.isupper().sum(),
}
for k, v in arts.items():
    print(f"  {k:26s} {int(v):7d} ({100*int(v)/len(tr):5.2f}%)")

print("\n" + "=" * 78)
print("ANSWER REUSE: same answer text used for many queries")
print("=" * 78)
vc = a.value_counts()
print(f"  distinct answers: {len(vc):,}")
print(f"  answers used once: {(vc == 1).sum():,}")
print(f"  top answer covers {100*vc.iloc[0]/len(tr):.2f}% of rows")
print(f"  answers used >=100 times: {(vc >= 100).sum()} covering {100*vc[vc>=100].sum()/len(tr):.1f}% of rows")
print("  top 5 answers:")
for k, v in vc.head(5).items():
    print(f"    {v:6d}  {k[:90]!r}")
