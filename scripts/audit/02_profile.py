"""Step 2: column-level profile: dtype, nulls, empties, cardinality, top values."""
import json
import sys

import pandas as pd

sys.path.insert(0, "scripts/audit")
from common import load

pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 60)

out = {}

for split in ("train", "test"):
    df = load(split)
    n = len(df)
    print("=" * 90)
    print(f"{split.upper()}  rows={n}  cols={df.shape[1]}")
    print("=" * 90)
    rows = []
    for c in df.columns:
        s = df[c]
        nulls = int(s.isna().sum())
        if s.dtype == object or str(s.dtype).startswith("str"):
            nonnull = s.dropna()
            as_str = nonnull.astype(str)
            empty = int((as_str.str.strip() == "").sum())
            ws_only = int((as_str != "").mul(as_str.str.strip() == "").sum())
            nun = int(as_str.nunique())
            lens = as_str.str.len()
            info = {
                "col": c,
                "dtype": str(s.dtype),
                "nulls": nulls,
                "null_pct": round(100 * nulls / n, 2),
                "empty_or_ws": empty,
                "nunique": nun,
                "min_len": int(lens.min()) if len(lens) else None,
                "median_len": float(lens.median()) if len(lens) else None,
                "max_len": int(lens.max()) if len(lens) else None,
            }
            top = as_str.value_counts().head(6)
            info["top"] = [[str(k)[:70], int(v)] for k, v in top.items()]
        else:
            info = {
                "col": c,
                "dtype": str(s.dtype),
                "nulls": nulls,
                "null_pct": round(100 * nulls / n, 2),
                "empty_or_ws": None,
                "nunique": int(s.nunique()),
                "min_len": None, "median_len": None, "max_len": None,
                "top": [[str(k), int(v)] for k, v in s.value_counts().head(6).items()],
            }
        rows.append(info)
        print(json.dumps(info, ensure_ascii=False, indent=None))
    out[split] = {"rows": n, "cols": df.shape[1], "columns": rows}

with open("reports/_audit/column_profile.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print("\nwrote reports/_audit/column_profile.json")
