"""Score Lesk vs contextual WSD on the small author-annotated sample.

IMPORTANT LIMITATION: the 25 contexts in data/samples/wsd_annotated.csv were
written by the same author who wrote the sense inventory. This is a directional
sanity check, NOT an independent benchmark. It must never be presented as
general WSD accuracy.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.config import DATA_SAMPLES, METRICS
from src.wsd.disambiguate import disambiguate

SAMPLE = DATA_SAMPLES / "wsd_annotated.csv"


def main() -> dict:
    if not SAMPLE.exists():
        raise FileNotFoundError(SAMPLE)

    rows = list(csv.DictReader(SAMPLE.open(encoding="utf-8")))
    lesk_ok = ctx_ok = agree_ok = 0
    n = 0
    per_term: dict[str, dict] = {}

    for r in rows:
        ctx, gold = r["context"], r["gold_sense"]
        res = disambiguate(ctx)
        term = r["term"]
        match = next((t for t in res["terms"] if t["term"] == term), None)
        if match is None:
            continue
        n += 1
        l_ok = match["lesk_best"] == gold
        c_ok = match["contextual_best"] == gold
        lesk_ok += l_ok
        ctx_ok += c_ok
        agree_ok += match["agree"] and l_ok
        d = per_term.setdefault(term, {"n": 0, "lesk": 0, "contextual": 0})
        d["n"] += 1
        d["lesk"] += l_ok
        d["contextual"] += c_ok

    out = {
        "sample": SAMPLE.name,
        "n_examples": n,
        "lesk_accuracy": round(lesk_ok / n, 4) if n else None,
        "contextual_accuracy": round(ctx_ok / n, 4) if n else None,
        "method_agreement": round(agree_ok / n, 4) if n else None,
        "contextual_method": disambiguate(rows[0]["context"])["contextual_method"],
        "per_term": per_term,
        "limitation": (
            "Author-annotated (25 contexts) by the same author as the sense "
            "inventory. Directional sanity check only; not an independent "
            "benchmark and not general WSD accuracy."
        ),
    }
    METRICS.mkdir(parents=True, exist_ok=True)
    (METRICS / "wsd_eval.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    main()
