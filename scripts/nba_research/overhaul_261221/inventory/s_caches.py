"""Inventory G: model dataset caches (pickle / json). Read-only.

Describes container type and nested keys, then rows per season, first/last date, rows on or after the
sealed date (count only), and % non-null for market line fields (unsealed rows only).
Never prints values of outcome columns; only names and counts.

Run: PYTHONPATH="src;." OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/Scripts/python.exe scripts/nba_research/overhaul_261221/inventory/s_caches.py <name>
"""

from __future__ import annotations

import collections
import json
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, SEALED_UTC, is_blank, season_of_iso_date, write_part

CACHES = {
    "ml_v13_dataset": ("pkl", "outputs/nba/ml_v13/dataset_cache.pkl"),
    "ml_v13_stage3": ("pkl", "outputs/nba/ml_v13/stage3_rows_cache.pkl"),
    "spread_v13_dataset": ("pkl", "outputs/nba/spread_v13/dataset_cache.pkl"),
    "total_v14_dataset": ("json", "outputs/nba/total_v14/dataset_cache.json"),
    "pure_v14_unified": ("pkl", "outputs/nba/pure_v14/unified_deep_ref_cache.pkl"),
}
LINE_WORDS = (
    "spread",
    "total",
    "line",
    "moneyline",
    "ml_",
    "_ml",
    "odds",
    "close",
    "open",
    "implied",
    "over",
)
DATE_WORDS = ("date", "start", "tip", "utc")


def describe(obj, depth=0, max_depth=3):
    """Short structural description: container types, keys, lengths. No values."""
    if depth > max_depth:
        return "..."
    if isinstance(obj, dict):
        items = list(obj.items())[:60]
        return {"dict_len": len(obj), "keys": {str(k): describe(v, depth + 1, max_depth) for k, v in items}}
    if isinstance(obj, (list, tuple)):
        head = describe(obj[0], depth + 1, max_depth) if obj else None
        return {f"{type(obj).__name__}_len": len(obj), "first_element": head}
    if hasattr(obj, "__dataclass_fields__"):
        from dataclasses import fields

        return {"dataclass": type(obj).__name__, "fields": [f.name for f in fields(obj)]}
    if hasattr(obj, "shape") and hasattr(obj, "dtype"):
        return {"array": type(obj).__name__, "shape": list(obj.shape), "dtype": str(obj.dtype)}
    if hasattr(obj, "columns"):
        return {
            "frame": type(obj).__name__,
            "shape": list(obj.shape),
            "columns": [str(c) for c in obj.columns][:200],
        }
    return {"type": type(obj).__name__}


def to_frame(obj):
    import pandas as pd

    if hasattr(obj, "columns") and hasattr(obj, "shape"):
        return obj
    if isinstance(obj, dict) and obj and all(isinstance(v, list) for v in obj.values()):
        return pd.DataFrame(obj)
    if isinstance(obj, dict):
        for v in obj.values():
            if hasattr(v, "columns"):
                return v
            if isinstance(v, list) and v and isinstance(v[0], dict):
                return pd.DataFrame(v)
    if isinstance(obj, (list, tuple)) and obj:
        if isinstance(obj[0], dict):
            return pd.DataFrame(list(obj))
        if hasattr(obj[0], "__dataclass_fields__"):
            from dataclasses import asdict

            return pd.DataFrame([asdict(x) for x in obj])
    return None


def frame_summary(df):
    import pandas as pd

    cols = [str(c) for c in df.columns]
    date_col = next(
        (
            c
            for c in cols
            if c.lower() in ("date", "game_date", "date_et", "start_utc", "event_start_utc", "tip_utc")
        ),
        None,
    )
    if date_col is None:
        date_col = next((c for c in cols if any(w in c.lower() for w in DATE_WORDS)), None)
    out = {"rows": len(df), "columns": cols, "date_column": date_col}
    if date_col is not None:
        raw = df[date_col].astype(str)
        if raw.str.contains("T").any():
            ts = pd.to_datetime(df[date_col], utc=True, errors="coerce")
            sealed_mask = ts >= SEALED_UTC
            day = ts.dt.strftime("%Y-%m-%d")
        else:
            day = raw.str[:10]
            sealed_mask = day >= "2026-12-04"
        season = day.map(lambda d: season_of_iso_date(d) if isinstance(d, str) and len(d) >= 10 else None)
        out["first_date"] = str(day.min())
        out["last_date_unsealed"] = str(day[~sealed_mask].max()) if (~sealed_mask).any() else None
        out["rows_on_or_after_2026_12_04_count_only"] = int(sealed_mask.sum())
        unsealed = ~sealed_mask
        per_season = collections.OrderedDict()
        for s in sorted(season[unsealed].dropna().unique()):
            per_season[s] = {"rows": int(((season == s) & unsealed).sum())}
        out["rows_per_season_unsealed"] = per_season
        out["sealed_rows_by_season_count_only"] = {
            s: int(((season == s) & sealed_mask).sum()) for s in sorted(season[sealed_mask].dropna().unique())
        }
        line_cols = [
            c
            for c in cols
            if any(w in c.lower() for w in LINE_WORDS)
            and not any(
                x in c.lower()
                for x in (
                    "result",
                    "win",
                    "won",
                    "outcome",
                    "score",
                    "margin",
                    "actual",
                    "hit",
                    "y_",
                    "label",
                    "err",
                    "pnl",
                    "cover",
                )
            )
        ]
        cov = {}
        for c in line_cols:
            col = df[c]
            nn = ~col.map(is_blank) & col.notna()
            cov[c] = {}
            for s in per_season:
                m = (season == s) & unsealed
                n = int(m.sum())
                cov[c][s] = round(float(nn[m].mean()) * 100, 1) if n else None
        out["line_field_pct_nonnull_per_season_unsealed"] = cov
    return out


def load(kind, rel):
    path = ROOT / rel
    if kind == "pkl":
        with path.open("rb") as fh:
            return pickle.load(fh)
    return json.loads(path.read_text(encoding="utf-8"))


def main(name):
    kind, rel = CACHES[name]
    obj = load(kind, rel)
    out = {"name": name, "file": rel, "container": type(obj).__name__, "structure": describe(obj)}
    if isinstance(obj, dict):
        out["top_keys"] = [str(k) for k in list(obj.keys())[:100]]
        frames = {}
        for k, v in obj.items():
            df = to_frame(v)
            if df is not None and len(df):
                frames[str(k)] = frame_summary(df)
        if not frames:
            df = to_frame(obj)
            if df is not None:
                frames["_root"] = frame_summary(df)
        out["frames"] = frames
    else:
        df = to_frame(obj)
        out["frames"] = {"_root": frame_summary(df)} if df is not None else {}
    write_part(f"G_{name}", out)
    print(name, out["container"], list(out.get("frames", {}).keys())[:10])


if __name__ == "__main__":
    main(sys.argv[1])
