"""Analytics over cleaned metadata. Every number comes from the dataset."""
from __future__ import annotations

import pandas as pd

from src.utils.config import SENTINELS

CLEAN_COLS = {
    "state": "StateName_clean",
    "district": "DistrictName_clean",
    "block": "BlockName_clean",
    "crop": "Crop_clean",
    "category": "Category_clean",
    "query_type": "QueryType_clean",
    "season": "Season_clean",
    "sector": "Sector_clean",
}


def valid(series: pd.Series) -> pd.Series:
    """Drop NA and sentinel-like values so they are never charted as real."""
    s = series.dropna().astype(str).str.strip()
    s = s[~s.str.lower().isin(SENTINELS)]
    # Also exclude purely numeric junk codes (187, 3, 5, 75, etc.)
    s = s[~s.str.match(r"^\d+$")]
    return s


def overview(df: pd.DataFrame) -> dict:
    n = len(df)
    uniq = int(df["query_norm"].nunique())
    dup_rate = 1 - uniq / n if n else 0.0
    dt = df["created_dt"].dropna()
    return {
        "total_queries": n,
        "unique_queries": uniq,
        "duplicate_rate": dup_rate,
        "states": int(valid(df["StateName_clean"]).nunique()),
        "districts": int(valid(df["DistrictName_clean"]).nunique()),
        "blocks": int(valid(df["BlockName_clean"]).nunique()),
        "query_types": int(valid(df["QueryType_clean"]).nunique()),
        "crops": int(valid(df["Crop_clean"]).nunique()),
        "date_min": dt.min(),
        "date_max": dt.max(),
        "answers_missing": int(df["answer_missing"].sum()),
        "template_share": float(df["is_template"].mean()) if n else 0.0,
        "hinglish_share": None,
    }


def top_counts(df: pd.DataFrame, key: str, n: int = 12,
               normalize: bool = True) -> pd.DataFrame:
    col = CLEAN_COLS.get(key, key)
    s = valid(df[col])
    vc = s.value_counts().head(n)
    out = pd.DataFrame({"label": vc.index, "count": vc.values})
    out["pct"] = (out["count"] / len(df) * 100).round(2) if normalize else None
    return out


def volume_over_time(df: pd.DataFrame, freq: str = "year") -> pd.DataFrame:
    """freq in {'year','month'}."""
    if freq == "year":
        s = df["year_i"].dropna().astype(int)
        vc = s.value_counts().sort_index()
        return pd.DataFrame({"period": vc.index.astype(str), "count": vc.values})
    d = df.dropna(subset=["created_dt"]).copy()
    d["period"] = d["created_dt"].dt.to_period("M").astype(str)
    vc = d["period"].value_counts().sort_index()
    return pd.DataFrame({"period": vc.index, "count": vc.values})


def crosstab_matrix(df: pd.DataFrame, row: str, col: str, top_rows: int = 12,
                    top_cols: int = 10) -> pd.DataFrame:
    r = CLEAN_COLS.get(row, row)
    c = CLEAN_COLS.get(col, col)
    d = df[[r, c]].copy()
    d[r] = d[r].astype(str).str.strip()
    d[c] = d[c].astype(str).str.strip()
    d = d[~d[r].str.lower().isin(SENTINELS) & ~d[c].str.lower().isin(SENTINELS)]
    d = d.dropna()
    if d.empty:
        return pd.DataFrame()
    keep_r = d[r].value_counts().head(top_rows).index
    keep_c = d[c].value_counts().head(top_cols).index
    d = d[d[r].isin(keep_r) & d[c].isin(keep_c)]
    return pd.crosstab(d[r], d[c])


def season_distribution(df: pd.DataFrame) -> pd.DataFrame:
    s = valid(df["Season_clean"])
    vc = s.value_counts()
    out = pd.DataFrame({"season": vc.index, "count": vc.values})
    out["pct"] = (out["count"] / len(df) * 100).round(2)
    return out


def filter_frame(df: pd.DataFrame, state=None, district=None, crop=None,
                 query_type=None, season=None, year=None) -> pd.DataFrame:
    """Apply sidebar filters. None / empty means 'no filter'."""
    out = df
    for key, val in (("StateName_clean", state), ("DistrictName_clean", district),
                     ("Crop_clean", crop), ("QueryType_clean", query_type),
                     ("Season_clean", season)):
        if val:
            out = out[out[key].astype(str) == str(val)]
    if year:
        out = out[out["year_i"] == int(year)]
    return out


def options(df: pd.DataFrame, key: str, limit: int = 400) -> list[str]:
    col = CLEAN_COLS.get(key, key)
    s = valid(df[col])
    return sorted(s.value_counts().head(limit).index.tolist())
