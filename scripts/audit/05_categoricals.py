"""Step 5: categorical distributions + spelling/format inconsistency."""
import json
import re
import sys
from collections import Counter

import pandas as pd

sys.path.insert(0, "scripts/audit")
from common import load

tr = load("train")
te = load("test")
res = {}


def canon(s: pd.Series) -> pd.Series:
    """strip, collapse whitespace, drop non-alnum, uppercase"""
    x = s.fillna("").astype(str)
    x = x.str.replace("[\t\r\n\u00a0]+", " ", regex=True)
    x = x.str.replace(r"\s+", " ", regex=True).str.strip()
    x = x.str.replace(r"[^0-9A-Za-z ]", "", regex=True)
    x = x.str.replace(r"\s+", " ", regex=True).str.strip()
    return x.str.upper()


for col in ("Category", "Season", "Sector", "StateName", "QueryType", "Crop", "DistrictName", "BlockName"):
    print("=" * 84)
    print(f"{col}  (train)")
    print("=" * 84)
    s = tr[col].astype(str)
    raw_u = s.nunique()
    c = canon(s)
    print(f"  raw distinct={raw_u}   after canonicalization={c.nunique()}   "
          f"reduction={raw_u - c.nunique()} ({(raw_u-c.nunique())/raw_u*100:.1f}%)")
    print(f"  rows with lead/trail whitespace: {(s != s.str.strip()).sum()}")
    # groups that collapse
    g = pd.DataFrame({"raw": s, "canon": c}).drop_duplicates()
    collapsed = g.groupby("canon")["raw"].apply(lambda x: sorted(set(x))).loc[
        lambda x: x.apply(len) > 1]
    print(f"  canonical keys with >1 raw spelling: {len(collapsed)}")
    for k, v in list(collapsed.items())[:12]:
        print(f"    {k!r:38s} <- {v[:5]}")
    vc = s.value_counts()
    print(f"  top values ({len(vc)} total distinct):")
    for k, v in vc.head(30).items():
        print(f"    {100*v/len(tr):6.2f}%  {v:7d}  {k[:80]!r}")
    if len(vc) > 30:
        print(f"    ... {len(vc)-30} more")
    print(f"  singleton values: {(vc == 1).sum()}   values with count<10: {(vc < 10).sum()}")
    res[col] = {
        "raw_distinct": int(raw_u),
        "canon_distinct": int(c.nunique()),
        "collapsed_groups": int(len(collapsed)),
        "lead_trail_ws_rows": int((s != s.str.strip()).sum()),
        "singletons": int((vc == 1).sum()),
        "lt10": int((vc < 10).sum()),
        "top": [[str(k), int(v)] for k, v in vc.head(40).items()],
        "collapsed_examples": {str(k): [str(x) for x in v[:5]] for k, v in list(collapsed.items())[:15]},
    }

# ---------------- test-side category coverage ----------------
print("\n" + "=" * 84)
print("TEST COVERAGE OF TRAIN CATEGORIES (unseen labels in test)")
print("=" * 84)
cov = {}
for col in ("Category", "Season", "Sector", "StateName", "QueryType", "Crop", "DistrictName"):
    trs, tes = set(canon(tr[col])), set(canon(te[col]))
    unseen = tes - trs
    rows_unseen = int(canon(te[col]).isin(unseen).sum())
    print(f"  {col:14s} test_distinct={len(tes):4d}  unseen_in_train={len(unseen):4d}  "
          f"test_rows_with_unseen_label={rows_unseen:3d} ({100*rows_unseen/len(te):5.2f}%)")
    if unseen:
        print(f"     e.g. {sorted(unseen)[:8]}")
    cov[col] = dict(test_distinct=len(tes), unseen=len(unseen), rows_unseen=rows_unseen,
                    examples=sorted(unseen)[:10])
res["_test_coverage"] = cov

# ---------------- label sanity: placeholder codes ----------------
print("\n" + "=" * 84)
print("PLACEHOLDER / SENTINEL VALUES")
print("=" * 84)
sent = {}
for col in ("Category", "Crop", "Season", "Sector", "StateName", "DistrictName", "BlockName", "QueryType"):
    s = tr[col].astype(str)
    hits = {}
    for pat, label in [("^0+$", "zeros"), ("^9999$", "9999"), ("^NA$", "NA"),
                       ("^N/A$", "N/A"), ("^NULL$", "NULL"), ("^OTHERS?$", "Others")]:
        m = s.str.strip().str.upper().str.match(pat)
        if m.any():
            hits[label] = int(m.sum())
    sent[col] = hits
    print(f"  {col:14s} {hits}")
res["_sentinels"] = sent

with open("reports/_audit/categoricals.json", "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=2)
print("\nwrote reports/_audit/categoricals.json")
