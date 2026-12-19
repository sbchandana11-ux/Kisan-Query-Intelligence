"""Step 11: KccAns_eng semantics, duplicate-ID conflicts, train/test distribution drift."""
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "scripts/audit")
from common import load

tr = load("train")
te = load("test")
res = {}

print("=" * 80)
print("A. KccAns_eng: what is this column really?")
print("=" * 80)
sub = tr[tr["KccAns_eng"].notna()]
print(f"  non-null rows: {len(sub)} ({100*len(sub)/len(tr):.2f}%)")
print(f"  by year: {sub['year'].value_counts().sort_index().to_dict()}")
print("\n  sample triples (QueryText | KccAns | KccAns_eng):")
for _, r in sub.head(5).iterrows():
    print(f"    Q: {str(r['QueryText'])[:90]!r}")
    print(f"    A: {str(r['KccAns'])[:110]!r}")
    print(f"    E: {str(r['KccAns_eng'])[:110]!r}\n")
# is KccAns_eng == KccAns?
same = (sub["KccAns"].astype(str).str.strip() == sub["KccAns_eng"].astype(str).str.strip()).sum()
print(f"  identical to KccAns: {same}/{len(sub)}")
print(f"  KccAns_eng is Latin-script only: "
      f"{sub['KccAns_eng'].astype(str).str.contains('[A-Za-z]').mean()*100:.1f}%")
res["kccans_eng"] = dict(non_null=int(len(sub)), pct=round(100*len(sub)/len(tr), 2),
                         identical=int(same),
                         years=sorted(int(x) for x in sub["year"].unique()))

print("\n" + "=" * 80)
print("B. DUPLICATE KCCCallID: conflicting records?")
print("=" * 80)
dup_ids = tr["KCCCallID"][tr["KCCCallID"].duplicated()].unique()
print(f"  call IDs appearing >1 time: {len(dup_ids)}")
conflict_q = conflict_a = 0
for cid in dup_ids[:5000]:
    g = tr[tr["KCCCallID"] == cid]
    if g["QueryText"].astype(str).nunique() > 1:
        conflict_q += 1
    if g["KccAns"].astype(str).nunique() > 1:
        conflict_a += 1
print(f"  of those, differing QueryText: {conflict_q}")
print(f"  of those, differing KccAns   : {conflict_a}")
ex = tr[tr["KCCCallID"] == dup_ids[0]]
print(f"  example ID {dup_ids[0]}:")
for _, r in ex.iterrows():
    print(f"    Q={str(r['QueryText'])[:70]!r}  A={str(r['KccAns'])[:60]!r}")
res["dup_ids"] = dict(n=int(len(dup_ids)), conflict_q=conflict_q, conflict_a=conflict_a)

print("\n" + "=" * 80)
print("C. TRAIN vs TEST DISTRIBUTION SIMILARITY (are they the same population?)")
print("=" * 80)
drift = {}
for col in ("Category", "Season", "Sector", "StateName", "QueryType", "Crop", "year"):
    a = tr[col].astype(str).str.strip().value_counts(normalize=True)
    b = te[col].astype(str).str.strip().value_counts(normalize=True)
    keys = sorted(set(a.index) | set(b.index))
    av = np.array([a.get(k, 0.0) for k in keys])
    bv = np.array([b.get(k, 0.0) for k in keys])
    tvd = 0.5 * np.abs(av - bv).sum()
    drift[col] = round(float(tvd), 4)
    print(f"  {col:14s} total-variation distance = {tvd:.4f}  "
          f"(top1 train={a.index[0][:22]!r} {100*a.iloc[0]:.1f}% | "
          f"test={b.index[0][:22]!r} {100*b.iloc[0]:.1f}%)")
res["drift_tvd"] = drift

print("\n" + "=" * 80)
print("D. TEST SET SIZE vs EXPECTED SPLIT")
print("=" * 80)
n_tr, n_te = len(tr), len(te)
print(f"  train={n_tr:,}  test={n_te:,}  test share={100*n_te/(n_tr+n_te):.3f}%")
print(f"  ratio train:test = {n_tr/n_te:.1f} : 1")
print(f"  for a 80/20 split we would expect ~{int(n_tr/4):,} test rows")
res["split"] = dict(train=n_tr, test=n_te, test_share_pct=round(100*n_te/(n_tr+n_te), 3))

print("\n" + "=" * 80)
print("E. WEATHER-DOMINATED BOILERPLATE SHARE")
print("=" * 80)
w = tr["QueryType"].astype(str).str.strip() == "Weather"
print(f"  QueryType=='Weather': {int(w.sum())} ({100*w.mean():.2f}%)")
print(f"  ...of which Crop=='Others': {int((tr.loc[w,'Crop'].astype(str)=='Others').sum())}")
print(f"  ...of which Season=='NA'  : {int((tr.loc[w,'Season'].astype(str)=='NA').sum())}")
print(f"  ...of which KccAns empty/NA: {int(tr.loc[w,'KccAns'].astype(str).str.strip().isin(['','NA']).sum())}")
res["weather"] = dict(n=int(w.sum()), pct=round(100*w.mean(), 2))

with open("reports/_audit/eng_dup_drift.json", "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=2)
print("\nwrote reports/_audit/eng_dup_drift.json")
