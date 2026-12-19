"""Step 4: duplicates, train/test leakage, date integrity."""
import json
import re
import sys

import pandas as pd

sys.path.insert(0, "scripts/audit")
from common import load

tr = load("train")
te = load("test")


def norm(s: pd.Series) -> pd.Series:
    s = s.fillna("").astype(str).str.lower()
    s = s.str.replace(r"[\t\r\n]+", " ", regex=True)
    s = s.str.replace(r"[^\w\s]", " ", regex=True)
    s = s.str.replace(r"\s+", " ", regex=True).str.strip()
    return s


res = {}

print("=" * 80)
print("DUPLICATES")
print("=" * 80)
for name, df in (("train", tr), ("test", te)):
    n = len(df)
    full = int(df.duplicated().sum())
    d_q = int(df["QueryText"].duplicated().sum())
    d_qn = int(norm(df["QueryText"]).duplicated().sum())
    d_qa = int(df.duplicated(subset=["QueryText", "KccAns"]).sum())
    d_qa_n = int(df.assign(_q=norm(df["QueryText"]), _a=norm(df["KccAns"]))
                 .duplicated(subset=["_q", "_a"]).sum())
    id_dup = int(df["KCCCallID"].duplicated().sum())
    print(f"\n{name}: rows={n}")
    print(f"  exact full-row duplicates        : {full}")
    print(f"  duplicate QueryText (raw)        : {d_q} ({100*d_q/n:.2f}%)")
    print(f"  duplicate QueryText (normalized) : {d_qn} ({100*d_qn/n:.2f}%)")
    print(f"  duplicate (Query,Answer) raw     : {d_qa}")
    print(f"  duplicate (Query,Answer) norm    : {d_qa_n}")
    print(f"  duplicate KCCCallID              : {id_dup}")
    res[name] = dict(rows=n, full=full, q_raw=d_q, q_norm=d_qn, qa_raw=d_qa,
                     qa_norm=d_qa_n, id_dup=id_dup,
                     unique_q_norm=int(norm(df["QueryText"]).nunique()))

print("\n" + "=" * 80)
print("TRAIN / TEST OVERLAP (leakage check)")
print("=" * 80)
tr_q, te_q = norm(tr["QueryText"]), norm(te["QueryText"])
tr_ids, te_ids = set(tr["KCCCallID"]), set(te["KCCCallID"])
overlap_q = len(set(tr_q) & set(te_q))
overlap_ids = len(tr_ids & te_ids)
te_rows_q = int(te_q.isin(set(tr_q)).sum())
te_rows_id = int(te["KCCCallID"].isin(tr_ids).sum())
te_rows_qa = int(te.assign(_q=te_q, _a=norm(te["KccAns"]))
                 .merge(tr.assign(_q=tr_q, _a=norm(tr["KccAns"]))[["_q", "_a"]].drop_duplicates(),
                        on=["_q", "_a"], how="inner").shape[0])

print(f"  distinct normalized queries  train={len(set(tr_q))} test={len(set(te_q))} shared={overlap_q}")
print(f"  test rows whose normalized query appears in train : {te_rows_q}/500 ({100*te_rows_q/500:.2f}%)")
print(f"  KCCCallID overlap distinct: {overlap_ids}")
print(f"  test rows with KCCCallID present in train         : {te_rows_id}/500")
print(f"  test rows whose (query,answer) pair is in train   : {te_rows_qa}/500")
res["overlap"] = dict(shared_queries=overlap_q, te_rows_query_in_train=te_rows_q,
                      id_overlap=overlap_ids, te_rows_id_in_train=te_rows_id,
                      te_rows_pair_in_train=te_rows_qa)

# show a few overlapping examples
shared = sorted(set(tr_q) & set(te_q))
print("\n  sample shared normalized queries:")
for s in shared[:12]:
    print("   -", s[:90])
print(f"  ... total shared = {len(shared)}")

# ---------------- date integrity ----------------
print("\n" + "=" * 80)
print("DATE / TIME INTEGRITY")
print("=" * 80)
date_res = {}
for name, df in (("train", tr), ("test", te)):
    co = df["CreatedOn"].astype(str)
    parsed = pd.to_datetime(co, errors="coerce", format="mixed")
    bad = int(parsed.isna().sum())
    print(f"\n{name}: parsed_ok={len(co)-bad} unparseable={bad}")
    print(f"  min={parsed.min()}  max={parsed.max()}")
    print(f"  years present: {sorted(df['year'].unique())}")
    # consistency: does CreatedOn year/day/month match the separate columns?
    y_mismatch = int((parsed.dt.year != df["year"]).sum())
    m_mismatch = int((parsed.dt.month != df["month"]).sum())
    d_mismatch = int((parsed.dt.day != df["day"]).sum())
    print(f"  mismatch vs year col: {y_mismatch}  month: {m_mismatch}  day: {d_mismatch}")
    print(f"  year distribution: {df['year'].value_counts().sort_index().to_dict()}")
    print(f"  rows per year pct: " + ", ".join(
        f"{y}:{100*c/len(df):.1f}%" for y, c in df['year'].value_counts().sort_index().items()))
    # format variants
    fmt = co.str.len().value_counts().sort_index()
    print(f"  CreatedOn string-length distribution: {fmt.to_dict()}")
    date_res[name] = dict(unparseable=bad, min=str(parsed.min()), max=str(parsed.max()),
                          year_mismatch=y_mismatch, month_mismatch=m_mismatch,
                          day_mismatch=d_mismatch,
                          years=sorted(int(x) for x in df['year'].unique()))
res["dates"] = date_res

with open("reports/_audit/duplicates_dates.json", "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=2)
print("\nwrote reports/_audit/duplicates_dates.json")
