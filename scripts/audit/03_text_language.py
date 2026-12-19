"""Step 3: text length, script/language mix, encoding anomalies."""
import json
import re
import sys
import unicodedata
from collections import Counter

import pandas as pd

sys.path.insert(0, "scripts/audit")
from common import load

SCRIPT_RANGES = {
    "Devanagari": (0x0900, 0x097F),
    "Bengali": (0x0980, 0x09FF),
    "Gurmukhi": (0x0A00, 0x0A7F),
    "Gujarati": (0x0A80, 0x0AFF),
    "Odia": (0x0B00, 0x0B7F),
    "Tamil": (0x0B80, 0x0BFF),
    "Telugu": (0x0C00, 0x0C7F),
    "Kannada": (0x0C80, 0x0CFF),
    "Malayalam": (0x0D00, 0x0D7F),
    "Arabic": (0x0600, 0x06FF),
    "Latin": (0x0041, 0x024F),
}


def scripts_in(text: str) -> set[str]:
    found = set()
    for ch in text:
        cp = ord(ch)
        for name, (lo, hi) in SCRIPT_RANGES.items():
            if lo <= cp <= hi:
                found.add(name)
                break
    return found


MOJIBAKE = ["Ã", "â€", "à¤", "à¥", "Ã¢", "Â", "\ufffd", "ï»¿"]
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

report = {}

for split in ("train", "test"):
    df = load(split)
    print("=" * 90)
    print(split.upper())
    print("=" * 90)
    r = {}

    for col in ("QueryText", "KccAns", "KccAns_eng"):
        s = df[col].dropna().astype(str)
        chars = s.str.len()
        words = s.str.split().str.len()
        print(f"\n[{col}] n={len(s)}")
        print("  chars  : " + "  ".join(
            f"p{p}={chars.quantile(p/100):.0f}" for p in (50, 75, 90, 95, 99, 99.9)))
        print(f"  chars  : mean={chars.mean():.1f} max={chars.max()} zero_len={(chars == 0).sum()}")
        print("  words  : " + "  ".join(
            f"p{p}={words.quantile(p/100):.0f}" for p in (50, 75, 90, 95, 99)))
        print(f"  words  : mean={words.mean():.1f} max={words.max()}")
        r[col] = {
            "n": int(len(s)),
            "chars_mean": round(float(chars.mean()), 2),
            "chars_p50": int(chars.quantile(.5)),
            "chars_p90": int(chars.quantile(.9)),
            "chars_p99": int(chars.quantile(.99)),
            "chars_max": int(chars.max()),
            "words_mean": round(float(words.mean()), 2),
            "words_p50": int(words.quantile(.5)),
            "words_p90": int(words.quantile(.9)),
            "words_max": int(words.max()),
            "zero_len": int((chars == 0).sum()),
        }

    # ---- script distribution per column ----
    print("\n[script distribution]")
    script_stats = {}
    for col in ("QueryText", "KccAns"):
        s = df[col].fillna("").astype(str)
        cnt = Counter()
        for t in s:
            sc = scripts_in(t)
            if not sc:
                cnt["<none/digits/punct>"] += 1
            elif sc == {"Latin"}:
                cnt["Latin only"] += 1
            elif "Devanagari" in sc and sc <= {"Devanagari", "Latin"}:
                cnt["Devanagari(+Latin)"] += 1
            else:
                cnt["other:" + "+".join(sorted(sc))] += 1
        script_stats[col] = dict(cnt)
        for k, v in cnt.most_common(12):
            print(f"   {col:10s} {k:28s} {v:7d}  ({100*v/len(s):5.2f}%)")
    r["scripts"] = script_stats

    # ---- encoding anomalies ----
    print("\n[encoding anomalies]")
    enc = {}
    for col in ("QueryText", "KccAns", "BlockName", "DistrictName", "StateName", "QueryType", "Crop"):
        s = df[col].fillna("").astype(str)
        moj = {m: int(s.str.contains(re.escape(m), regex=True).sum()) for m in MOJIBAKE}
        ctrl = int(s.str.contains(CONTROL_RE).sum())
        tabs = int(s.str.contains(r"\t").sum())
        nbsp = int(s.str.contains("\u00a0").sum())
        dbl_space = int(s.str.contains(r"  ").sum())
        lead_trail = int((s != s.str.strip()).sum())
        enc[col] = {"mojibake": {k: v for k, v in moj.items() if v},
                    "control_chars": ctrl, "tabs": tabs, "nbsp": nbsp,
                    "double_space": dbl_space, "lead_or_trail_ws": lead_trail}
        print(f"   {col:14s} ctrl={ctrl:5d} tabs={tabs:5d} nbsp={nbsp:4d} "
              f"dblspace={dbl_space:6d} lead/trail_ws={lead_trail:6d} "
              f"mojibake={ {k:v for k,v in moj.items() if v} }")
    r["encoding"] = enc
    report[split] = r

with open("reports/_audit/text_language.json", "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)
print("\nwrote reports/_audit/text_language.json")
