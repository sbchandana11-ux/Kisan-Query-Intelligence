"""Score gazetteer entity extraction against a gold-annotated CSV.

Usage:
    python scripts/score_entities.py [--csv path]

The gold columns (Crop_Gold, PestDisease_Gold, Input_Gold, Location_Gold,
Other_Gold) must be filled with semicolon-separated canonical labels.
Empty gold = no entity of that type in the query.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.loader import ensure_processed
from src.entities.gazetteer import build_crop_gazetteer, extract_entities, entity_summary
from src.preprocessing.pipeline import preprocess

DEFAULT_CSV = ROOT / "data" / "samples" / "entity_annotation_sample.csv"


def norm_labels(s: str) -> set[str]:
    return {x.strip().lower() for x in (s or "").split(";") if x.strip()}


def run(csv_path: Path):
    tr = ensure_processed("train")
    crops = build_crop_gazetteer(tr["Crop_clean"].dropna())

    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    # per-class accumulators
    classes = ["crop", "pest", "disease", "fertilizer", "symptom"]
    tp = {c: 0 for c in classes}
    fp = {c: 0 for c in classes}
    fn = {c: 0 for c in classes}

    gold_field = {"crop": "Crop_Gold", "pest": "PestDisease_Gold",
                  "disease": "PestDisease_Gold", "fertilizer": "Input_Gold",
                  "symptom": "Other_Gold"}

    n = 0
    for r in rows:
        q = r["QueryText"]
        p = preprocess(q)
        ents = extract_entities(p.cleaned, crops)
        s = entity_summary(ents)
        n += 1
        for cls in classes:
            pred = {x.lower() for x in s.get(cls, [])}
            gold = norm_labels(r.get(gold_field[cls], ""))
            tp[cls] += len(pred & gold)
            fp[cls] += len(pred - gold)
            fn[cls] += len(gold - pred)

    print(f"Evaluated {n} queries")
    print(f"{'class':12s} {'P':>7s} {'R':>7s} {'F1':>7s} {'TP':>5s} {'FP':>5s} {'FN':>5s}")
    tot_tp = tot_fp = tot_fn = 0
    for cls in classes:
        P = tp[cls] / (tp[cls] + fp[cls]) if (tp[cls] + fp[cls]) else 0.0
        R = tp[cls] / (tp[cls] + fn[cls]) if (tp[cls] + fn[cls]) else 0.0
        F1 = 2 * P * R / (P + R) if (P + R) else 0.0
        print(f"{cls:12s} {P:7.3f} {R:7.3f} {F1:7.3f} {tp[cls]:5d} {fp[cls]:5d} {fn[cls]:5d}")
        tot_tp += tp[cls]; tot_fp += fp[cls]; tot_fn += fn[cls]
    P = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) else 0.0
    R = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) else 0.0
    F1 = 2 * P * R / (P + R) if (P + R) else 0.0
    print(f"{'OVERALL':12s} {P:7.3f} {R:7.3f} {F1:7.3f} {tot_tp:5d} {tot_fp:5d} {tot_fn:5d}")
    print()
    print("NOTE: gold columns are currently EMPTY in the sample CSV, so all")
    print("metrics above are 0 until manual annotation is completed.")
    print("Status: ANNOTATION_READY (not yet ANNOTATED/EVALUATED).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    args = ap.parse_args()
    run(args.csv)
PY