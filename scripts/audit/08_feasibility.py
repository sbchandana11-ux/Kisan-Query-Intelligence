"""Step 8: feasibility probes - entity signal in text, template label leakage, vocabulary size."""
import json
import re
import sys
from collections import Counter

import pandas as pd

sys.path.insert(0, "scripts/audit")
from common import load

tr = load("train")
res = {}
q = tr["QueryText"].fillna("").astype(str).str.lower()
ql = tr["QueryText"].fillna("").astype(str)

# ---------- 1. crop label vs crop mention in text ----------
print("=" * 80)
print("A. CROP LABEL PRESENCE IN QueryText")
print("=" * 80)


def crop_head(label: str) -> str:
    """'Paddy (Dhan)' -> 'paddy'; 'Green Gram (Moong Bean/ Moong)' -> 'green gram'"""
    base = re.split(r"[\(\[]", label)[0]
    base = re.sub(r"[^A-Za-z ]", " ", base).strip().lower()
    base = re.sub(r"\s+", " ", base)
    return base


sub = tr[["Crop"]].copy()
sub["Crop"] = sub["Crop"].astype(str)
sub["head"] = sub["Crop"].map(crop_head)
sub["in_text"] = [h in t for h, t in zip(sub["head"], q)]

known = sub[(sub["head"] != "") & (sub["Crop"].str.upper() != "OTHERS")]
hit = int(known["in_text"].sum())
print(f"  rows with a specific Crop label (not Others): {len(known)} ({100*len(known)/len(tr):.1f}%)")
print(f"  of those, crop head token appears verbatim in QueryText: {hit} ({100*hit/len(known):.1f}%)")
print(f"  rows with Crop == 'Others': {(sub['Crop'].str.upper() == 'OTHERS').sum()}"
      f" ({100*(sub['Crop'].str.upper()=='OTHERS').mean():.1f}%)")
res["crop_mention"] = dict(known_rows=int(len(known)), verbatim_hit=hit,
                           verbatim_pct=round(100*hit/len(known), 2),
                           others_rows=int((sub['Crop'].str.upper() == 'OTHERS').sum()))

# ---------- 2. district / block / state mention ----------
print("\n" + "=" * 80)
print("B. LOCATION LABEL PRESENCE IN QueryText")
print("=" * 80)
for col in ("DistrictName", "BlockName", "StateName"):
    lab = tr[col].astype(str).str.strip().str.lower()
    ok = lab.str.match(r"^[a-z ]{4,}$")
    present = [l in t for l, t, o in zip(lab, q, ok) if o]
    print(f"  {col:14s} usable rows={sum(ok):6d}  label appears in QueryText: "
          f"{sum(present):6d} ({100*sum(present)/max(sum(ok),1):5.2f}%)")
    res.setdefault("loc_mention", {})[col] = dict(
        usable=int(sum(ok)), in_text=int(sum(present)),
        pct=round(100*sum(present)/max(sum(ok), 1), 2))

# ---------- 3. template label leakage ----------
print("\n" + "=" * 80)
print("C. TEMPLATE QUERIES THAT ENCODE THE QueryType LABEL")
print("=" * 80)
m = ql.str.match(r"(?i)^farmer asked query on\s+(.+)$")
cap = ql[m].str.replace(r"(?i)^farmer asked query on\s+", "", regex=True).str.strip()
qt = tr.loc[m, "QueryType"].astype(str).str.strip()
agree = int((cap.str.lower() == qt.str.lower()).sum())
print(f"  'Farmer asked query on X' rows: {int(m.sum())} ({100*m.sum()/len(tr):.2f}%)")
print(f"  ...where X == QueryType exactly: {agree} ({100*agree/max(int(m.sum()),1):.2f}%)")
print(f"  distinct X values: {cap.str.lower().nunique()}")
for k, v in cap.str.lower().value_counts().head(8).items():
    print(f"    {v:6d}  {k[:60]!r}")
res["template_leak"] = dict(rows=int(m.sum()), agree=agree,
                            pct=round(100*agree/max(int(m.sum()), 1), 2))

# ---------- 4. vocabulary size (for TF-IDF / LDA) ----------
print("\n" + "=" * 80)
print("D. VOCABULARY / CORPUS SIZE (train only)")
print("=" * 80)
tok = Counter()
total_tok = 0
for t in q:
    toks = re.findall(r"[a-z]+", t)
    total_tok += len(toks)
    tok.update(toks)
print(f"  total tokens           : {total_tok:,}")
print(f"  distinct tokens        : {len(tok):,}")
for thr in (1, 2, 3, 5, 10, 20, 50):
    keep = sum(1 for v in tok.values() if v >= thr)
    cov = sum(v for v in tok.values() if v >= thr) / total_tok * 100
    print(f"  tokens with df>={thr:2d}     : {keep:7,}  ({cov:5.2f}% of token mass)")
print(f"  top 20 tokens: {[w for w, _ in tok.most_common(20)]}")
res["vocab"] = dict(total_tokens=total_tok, distinct_tokens=len(tok),
                    df_ge2=sum(1 for v in tok.values() if v >= 2),
                    df_ge5=sum(1 for v in tok.values() if v >= 5),
                    top=[w for w, _ in tok.most_common(20)])

# ---------- 5. pest / disease keyword probe ----------
print("\n" + "=" * 80)
print("E. PEST / DISEASE SIGNAL (heuristic keyword probe - no ground-truth labels)")
print("=" * 80)
PESTS = ["aphid", "thrips", "whitefly", "white fly", "jassid", "bollworm", "armyworm",
         "cutworm", "stem borer", "stemborer", "borer", "caterpillar", "mite", "mealybug",
         "locust", "grasshopper", "weevil", "nematode", "termite", "rat", "rodent",
         "sucking pest", "leaf folder", "hopper", "bug"]
DISEASES = ["blight", "rust", "wilt", "rot", "mildew", "smut", "mosaic", "mould", "mold",
            "fungus", "fungal", "bacterial", "viral", "virus", "leaf spot", "canker",
            "damping off", "yellowing", "chlorosis", "dieback", "anthracnose"]
pest_re = r"\b(" + "|".join(map(re.escape, PESTS)) + r")"
dis_re = r"\b(" + "|".join(map(re.escape, DISEASES)) + r")"
has_pest = q.str.contains(pest_re, regex=True)
has_dis = q.str.contains(dis_re, regex=True)
print(f"  queries with a pest keyword   : {int(has_pest.sum()):6d} ({100*has_pest.mean():5.2f}%)")
print(f"  queries with a disease keyword: {int(has_dis.sum()):6d} ({100*has_dis.mean():5.2f}%)")
print(f"  either                        : {int((has_pest|has_dis).sum()):6d} "
      f"({100*(has_pest|has_dis).mean():5.2f}%)")
pp = tr.loc[has_pest, "QueryType"].astype(str).str.strip()
print(f"  of pest-keyword rows, QueryType=='Plant Protection': "
      f"{int((pp=='Plant Protection').sum())} ({100*(pp=='Plant Protection').mean():.1f}%)")
res["pest_disease_probe"] = dict(pest=int(has_pest.sum()), disease=int(has_dis.sum()),
                                 either=int((has_pest | has_dis).sum()))

# ---------- 6. QueryType -> is it learnable? class balance ----------
print("\n" + "=" * 80)
print("F. QueryType CLASS BALANCE (target for classification)")
print("=" * 80)
vc = tr["QueryType"].astype(str).str.strip().value_counts()
print(f"  classes: {len(vc)}")
print(f"  majority-class share: {100*vc.iloc[0]/len(tr):.2f}%  ({vc.index[0]!r})")
print(f"  classes with >=100 rows: {(vc >= 100).sum()}  covering "
      f"{100*vc[vc>=100].sum()/len(tr):.1f}% of rows")
print(f"  classes with >=500 rows: {(vc >= 500).sum()}  covering "
      f"{100*vc[vc>=500].sum()/len(tr):.1f}% of rows")
print(f"  classes with <10 rows  : {(vc < 10).sum()}")
res["querytype_balance"] = dict(classes=len(vc), majority=vc.index[0],
                                majority_pct=round(100*vc.iloc[0]/len(tr), 2),
                                ge100=int((vc >= 100).sum()), ge500=int((vc >= 500).sum()),
                                lt10=int((vc < 10).sum()))

# ---------- 7. duplicate queries: how repetitive is the corpus ----------
print("\n" + "=" * 80)
print("G. QUERY REPETITION (retrieval feasibility)")
print("=" * 80)
qn = (q.str.replace(r"[^a-z0-9 ]", " ", regex=True).str.replace(r"\s+", " ", regex=True).str.strip())
vcq = qn.value_counts()
print(f"  rows={len(qn)}  distinct normalized queries={len(vcq)}")
print(f"  queries appearing once: {(vcq == 1).sum()} ({(vcq==1).mean()*100:.1f}% of distinct)")
print(f"  top query covers {100*vcq.iloc[0]/len(qn):.2f}% of rows")
cum = vcq.cumsum() / len(qn)
print(f"  top 1% of distinct queries cover {100*cum.iloc[int(len(vcq)*0.01)]:.1f}% of rows")
print(f"  top 10% of distinct queries cover {100*cum.iloc[int(len(vcq)*0.10)]:.1f}% of rows")
res["repetition"] = dict(distinct=int(len(vcq)), once=int((vcq == 1).sum()),
                         top1pct_coverage=round(100*cum.iloc[int(len(vcq)*0.01)], 2))

with open("reports/_audit/feasibility_probes.json", "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=2)
print("\nwrote reports/_audit/feasibility_probes.json")
