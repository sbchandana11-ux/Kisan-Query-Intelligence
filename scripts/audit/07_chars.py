"""Step 7: precise character-level integrity of QueryText."""
import sys
import unicodedata
from collections import Counter

import pandas as pd

sys.path.insert(0, "scripts/audit")
from common import load

tr = load("train")
s = tr["QueryText"].fillna("").astype(str)

print("=" * 80)
print("NON-ASCII CHARACTERS IN QueryText (train)")
print("=" * 80)
cnt = Counter()
for t in s:
    for ch in t:
        if ord(ch) > 127:
            cnt[ch] += 1
print(f"  distinct non-ASCII chars: {len(cnt)}")
for ch, n in cnt.most_common(25):
    print(f"    U+{ord(ch):04X} {unicodedata.name(ch, '?'):40s} count={n}  sample={ch!r}")

print("\n" + "=" * 80)
print("'?' RUNS IN QueryText  (possible destroyed / masked non-ASCII)")
print("=" * 80)
q = s.str.count(r"\?")
nq = s.str.replace(r"\?", "", regex=True).str.strip().str.len()
ratio = q / (q + nq).replace(0, 1)
print(f"  rows with any '?': {(q > 0).sum()}")
print(f"  rows with '?' ratio > 0.30: {(ratio > 0.30).sum()}")
print(f"  rows with '?' ratio > 0.50: {(ratio > 0.50).sum()}")
print(f"  rows with >=5 consecutive '?': {s.str.contains(r'\?{5,}', regex=True).sum()}")
print("\n  examples (ratio>0.5):")
for i in ratio[ratio > 0.5].index[:6]:
    print(f"    [{i}] {s[i][:160]!r}")

print("\n" + "=" * 80)
print("REPLACEMENT CHAR / CONTROL CHAR TOTALS")
print("=" * 80)
for col in ("QueryText", "KccAns", "DistrictName", "BlockName", "Crop"):
    x = tr[col].fillna("").astype(str)
    print(f"  {col:14s} U+FFFD={x.str.count(chr(0xFFFD)).sum():5d}  "
          f"tab={x.str.count(chr(9)).sum():6d}  CR={x.str.count(chr(13)).sum():6d}  "
          f"LF={x.str.count(chr(10)).sum():6d}  NBSP={x.str.count(chr(0xA0)).sum():5d}")

print("\n" + "=" * 80)
print("KccAns SCRIPT vs STATE (does answer language track state?)")
print("=" * 80)
DEF = set("देवनागरी")


def has_devanagari(t: str) -> bool:
    return any(0x0900 <= ord(c) <= 0x097F for c in t)


tmp = pd.DataFrame({
    "state": tr["StateName"].astype(str),
    "dev": tr["KccAns"].fillna("").map(has_devanagari),
})
tab = tmp.groupby("state")["dev"].agg(["mean", "size"]).sort_values("size", ascending=False).head(12)
for st, row in tab.iterrows():
    print(f"    {st:18s} n={int(row['size']):6d}  devanagari_answers={100*row['mean']:5.1f}%")
