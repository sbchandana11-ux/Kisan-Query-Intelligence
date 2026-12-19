"""Dataset validation: structural and quality assertions against the raw files."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.utils.config import (METRICS, TEST_PARQUET, TRAIN_PARQUET)
from src.utils.text import mask_pii

EXPECTED_COLUMNS = [
    "BlockName", "Category", "CreatedOn", "Crop", "DistrictName", "KCCCallID",
    "KccAns", "QueryText", "QueryType", "Season", "Sector", "StateName",
    "day", "month", "year", "KccAns_eng",
]


def validate(path: Path, name: str) -> dict:
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_parquet(path, engine="pyarrow")
    rep: dict = {
        "file": path.name,
        "split": name,
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "columns_match_expected": list(df.columns) == EXPECTED_COLUMNS,
        "missing_columns": [c for c in EXPECTED_COLUMNS if c not in df.columns],
        "extra_columns": [c for c in df.columns if c not in EXPECTED_COLUMNS],
        "nulls": {c: int(df[c].isna().sum()) for c in df.columns},
        "empty_query": int((df["QueryText"].astype(str).str.strip() == "").sum()),
        "empty_answer": int((df["KccAns"].astype(str).str.strip() == "").sum()),
        "duplicate_full_rows": int(df.duplicated().sum()),
        "duplicate_call_id": int(df["KCCCallID"].duplicated().sum()),
        "call_id_unique": bool(df["KCCCallID"].is_unique),
        "date_unparseable": int(
            pd.to_datetime(df["CreatedOn"], errors="coerce", format="mixed").isna().sum()
        ),
    }
    # PII exposure
    q = df["QueryText"].astype(str)
    a = df["KccAns"].astype(str)
    rep["pii_rows_query"] = int(q.map(mask_pii).ne(q).sum())
    rep["pii_rows_answer"] = int(a.map(mask_pii).ne(a).sum())
    rep["checks_passed"] = bool(
        rep["columns_match_expected"]
        and rep["date_unparseable"] == 0
        and rep["rows"] > 0
    )
    return rep


def main():
    reports = [validate(TRAIN_PARQUET, "train"), validate(TEST_PARQUET, "test")]

    # cross-split overlap (informational, not a failure)
    tr = pd.read_parquet(TRAIN_PARQUET, columns=["QueryText", "KccAns", "KCCCallID"])
    te = pd.read_parquet(TEST_PARQUET, columns=["QueryText", "KccAns", "KCCCallID"])
    tr["_q"] = tr["QueryText"].str.lower().str.replace(r"[^a-z0-9 ]", " ", regex=True)
    te["_q"] = te["QueryText"].str.lower().str.replace(r"[^a-z0-9 ]", " ", regex=True)
    tr["_q"] = tr["_q"].str.replace(r"\s+", " ", regex=True).str.strip()
    te["_q"] = te["_q"].str.replace(r"\s+", " ", regex=True).str.strip()

    shared = set(tr["_q"]) & set(te["_q"])
    overlap = {
        "shared_normalised_queries": len(shared),
        "test_rows_query_in_train": int(te["_q"].isin(shared).sum()),
        "test_rows_query_in_train_pct": round(
            100 * float(te["_q"].isin(shared).mean()), 2),
        "call_id_overlap": int(len(set(tr["KCCCallID"]) & set(te["KCCCallID"]))),
    }

    out = {"splits": reports, "train_test_overlap": overlap}
    (METRICS / "dataset_validation.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")

    for r in reports:
        status = "PASS" if r["checks_passed"] else "FAIL"
        print(f"[validate] {r['split']:5s} {status}  rows={r['rows']:,} "
              f"cols={r['columns']} schema_ok={r['columns_match_expected']} "
              f"pii_q={r['pii_rows_query']} pii_a={r['pii_rows_answer']}")
    print(f"[validate] overlap: {overlap}")
    return out


if __name__ == "__main__":
    main()
