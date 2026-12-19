"""Step 10: spelling variance, transliteration, and normalization headroom."""
import re
import sys
from collections import Counter

import pandas as pd

sys.path.insert(0, "scripts/audit")
from common import load

tr = load("train")
q = tr["QueryText"].fillna("").astype(str).str.lower()

tok = Counter()
for t in q:
    tok.update(re.findall(r"[a-z]+", t))
total = sum(tok.values())
print(f"total alpha tokens={total:,}  distinct={len(tok):,}")

freq = {w: c for w, c in tok.items() if c >= 100}
rare = {w: c for w, c in tok.items() if 2 <= c < 100}
print(f"frequent (>=100): {len(freq)}   rare (2..99): {len(rare)}")


def ed1(a: str, b: str) -> bool:
    """cheap edit-distance-1 test"""
    if a == b:
        return False
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        diff = sum(1 for x, y in zip(a, b) if x != y)
        return diff == 1
    if la > lb:
        a, b = b, a
        la, lb = lb, la
    i = j = 0
    skipped = False
    while i < la and j < lb:
        if a[i] == b[j]:
            i += 1
            j += 1
        else:
            if skipped:
                return False
            skipped = True
            j += 1
    return True


print("\n" + "=" * 78)
print("EDIT-DISTANCE-1 CANDIDATE TYPOS (rare token ~ frequent token)")
print("=" * 78)
freq_list = sorted(freq.items(), key=lambda x: -x[1])
pairs = []
for w, c in sorted(rare.items(), key=lambda x: -x[1]):
    if len(w) < 4:
        continue
    for fw, fc in freq_list[:4000]:
        if abs(len(w) - len(fw)) <= 1 and w[0] == fw[0] and ed1(w, fw):
            pairs.append((c, w, fc, fw))
            break
pairs.sort(reverse=True)
print(f"  rare tokens with a distance-1 frequent neighbour: {len(pairs)}")
tot = sum(p[0] for p in pairs)
print(f"  rows affected (upper bound): {tot:,} ({100*tot/total:.2f}% of tokens)")
for c, w, fc, fw in pairs[:35]:
    print(f"    {w:18s}({c:4d})  ->  {fw:18s}({fc})")

print("\n" + "=" * 78)
print("SAME-WORD DIFFERENT SPELLINGS / FORMS (observed examples)")
print("=" * 78)
for w in ("informetion", "information", "informtion", "weathr", "wether",
          "wheather", "mausam", "mausum", "jankari", "jankaree"):
    print(f"    {w:14s} {tok.get(w, 0):6d}")

print("\n" + "=" * 78)
print("ROMANIZED-HINDI / HINGLISH MARKERS (queries are NOT native script)")
print("=" * 78)
HINDI = ["kya", "hai", "hain", "kaise", "kaisa", "kab", "kahan", "ke", "ki", "ka",
         "krna", "karna", "kare", "kar", "aur", "nahi", "nahin", "batao", "bataye",
         "jankari", "mausam", "kheti", "fasal", "rog", "keet", "khad", "beej",
         "sinchai", "upchar", "upay", "labh", "yojana", "sarkari", "mandi", "bhav"]
hits = {w: tok.get(w, 0) for w in HINDI}
present = {w: c for w, c in hits.items() if c > 0}
print(f"  markers found: {len(present)}/{len(HINDI)}")
print("  " + ", ".join(f"{w}={c}" for w, c in sorted(present.items(), key=lambda x: -x[1])))
has_any = q.str.contains(r"\b(" + "|".join(HINDI) + r")\b", regex=True)
print(f"  rows containing >=1 Hindi marker: {int(has_any.sum())} ({100*has_any.mean():.2f}%)")

print("\n" + "=" * 78)
print("STOPWORD / FUNCTION-WORD SHARE (how much text is boilerplate)")
print("=" * 78)
SW = set("""a an the is are was were be been being of in on at to for from by with
about regarding and or not no do does did can could will would should may might
please plz tell me my i we you your what which how when where why info information
query asked asking ask farmer""".split())
sw_cnt = sum(c for w, c in tok.items() if w in SW)
print(f"  stopword tokens: {sw_cnt:,} / {total:,} = {100*sw_cnt/total:.1f}%")
