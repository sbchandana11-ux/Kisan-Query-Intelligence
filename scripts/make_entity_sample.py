"""Generate an entity-annotation sample from real dataset queries."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.loader import ensure_processed
from src.entities.gazetteer import build_crop_gazetteer, extract_entities, entity_summary
from src.preprocessing.pipeline import preprocess

N = 100
OUT = ROOT / "data" / "samples" / "entity_annotation_sample.csv"


def main():
    tr = ensure_processed("train")
    crops = build_crop_gazetteer(tr["Crop_clean"].dropna())

    # Stratify: pick queries that contain at least one entity keyword, so the
    # sample is annotation-worthy rather than all-NA.
    usable = tr[~tr["query_corrupt"]].sample(min(5000, len(tr)), random_state=42)
    rows = []
    for _, r in usable.iterrows():
        p = preprocess(str(r["QueryText"]))
        ents = extract_entities(p.cleaned, crops)
        s = entity_summary(ents)
        # prefer queries with at least one recognised entity
        if not s:
            continue
        rows.append((r, p, s))
        if len(rows) >= N:
            break

    records = []
    for i, (r, p, s) in enumerate(rows):
        records.append({
            "query_id": i + 1,
            "QueryText": r["QueryText"],
            "QueryType": r["QueryType_clean"],
            "Crop_Gold": "",
            "PestDisease_Gold": "",
            "Input_Gold": "",
            "Location_Gold": "",
            "Other_Gold": "",
            "auto_crop": "; ".join(s.get("crop", [])),
            "auto_pest": "; ".join(s.get("pest", [])),
            "auto_disease": "; ".join(s.get("disease", [])),
            "auto_input": "; ".join(s.get("fertilizer", [])),
            "auto_symptom": "; ".join(s.get("symptom", [])),
            "status": "ANNOTATION_READY",
            "annotator": "",
            "notes": "",
        })

    df = pd.DataFrame(records)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"Wrote {len(df)} rows to {OUT}")
    print("Gold columns are EMPTY â€” fill them manually, then run scripts/score_entities.py")


if __name__ == "__main__":
    main()
