"""Step 1: read-only inspection of the two Parquet files (metadata + schema)."""
import json
import pyarrow.parquet as pq

FILES = {
    "train": "data/raw/train-00000-of-00001.parquet",
    "test": "data/raw/test-00000-of-00001.parquet",
}

for split, path in FILES.items():
    pf = pq.ParquetFile(path)
    md = pf.metadata
    print("=" * 78)
    print(f"{split.upper()}  ->  {path}")
    print(f"  rows           : {md.num_rows}")
    print(f"  columns        : {md.num_columns}")
    print(f"  row groups     : {md.num_row_groups}")
    print(f"  created_by     : {md.created_by}")
    print(f"  file size (B)  : {__import__('os').path.getsize(path)}")
    print("  arrow schema:")
    print("   ", pf.schema_arrow)
    print("  parquet schema:")
    for i in range(md.num_columns):
        col = md.schema.column(i)
        print(f"    [{i}] {col.name!r:24s} physical={col.physical_type:10s} "
              f"compression={md.row_group(0).column(i).compression}")
    print("  key-value metadata:")
    kv = md.metadata or {}
    for k, v in kv.items():
        try:
            v = v.decode("utf-8")
        except Exception:
            pass
        if len(str(v)) > 1200:
            v = str(v)[:1200] + " ...<truncated>"
        print(f"    {k!r}: {v}")
    print()
