"""PIN addendum 1 (post-result, exploratory): the starter ceiling split by switch flag and with the first passer
as the target game's starter. LEAKY BY DESIGN; prior seasons only; stored files only.

Run from the worktree root: python -B scripts/ncaaf_research/total_261204/ncaaf8_first_passer.py
"""

from __future__ import annotations

import gzip
import json
from typing import Any

import lib
import loader as data
import ncaaf8 as n8
import numpy as np

RAW = lib.MAIN / "data" / "research" / "ncaaf_v7" / "raw"
SEASONS = range(2016, lib.LAST_SEASON + 1)  # the current-season folder is never listed or opened


def load_first_passers(wanted: set[str]) -> dict[tuple[str, str], str]:
    out: dict[tuple[str, str], str] = {}
    for season in SEASONS:
        for path in sorted((RAW / str(season)).glob("*.json.gz")):
            event = path.name.split(".")[0]
            if event not in wanted:
                continue
            with gzip.open(path, "rt", encoding="utf-8") as handle:
                record = json.load(handle)
            if not lib.is_allowed(record["season"], record["start_utc"]):
                raise RuntimeError(f"current-season record in {path}")
            body = record["body"]
            body = json.loads(body) if isinstance(body, str) else body
            for team, ident in lib.first_passers(body or {}).items():
                out[(event, team)] = ident
        print(f"season {season} parsed", flush=True)
    return out


def main() -> int:
    df, _ = data.load_games()
    season = df["season"].to_numpy(int)
    wk = df["wk"].to_numpy()
    rows = n8.qb_rows()
    starters = load_first_passers(set(df["event_id"]))
    swapped = [{**r, "starter_id": starters.get((str(r["event_id"]), str(r["team_id"])))} for r in rows]
    top_blocks, top_cohort, top_affected, _ = n8.qb_matrix(df, rows)
    fp_blocks, _, fp_affected, _ = n8.qb_matrix(df, swapped)
    resolved = np.array(
        [
            (e, str(h)) in starters and (e, str(a)) in starters
            for e, h, a in zip(df["event_id"], df["home_id"], df["away_id"], strict=True)
        ]
    )
    cohort = top_cohort & resolved
    top_id = {(str(r["event_id"]), str(r["team_id"])): str(r["qb_id"]) for r in rows}
    agree: list[bool] = []
    for e, h, a, keep in zip(df["event_id"], df["home_id"], df["away_id"], cohort, strict=True):
        if keep:
            agree.extend(starters[(e, str(t))] == top_id[(e, str(t))] for t in (h, a))
    primary = np.isin(season, n8.PRIMARY)
    result: dict[str, Any] = {
        "label": "LEAKY; post-result exploratory sensitivity (PIN addendum 1)",
        "coverage": {
            "games": len(df),
            "cohort": int(cohort.sum()),
            "cohort_primary": int((cohort & primary).sum()),
            "games_primary": int(primary.sum()),
            "cohort_by_season": {str(s): int((cohort & (season == s)).sum()) for s in range(2017, 2026)},
            "team_games_identity_agreement": round(float(np.mean(agree)), 4),
            "affected_primary_top_passer": int((cohort & primary & top_affected).sum()),
            "affected_primary_first_passer": int((cohort & primary & fp_affected).sum()),
        },
        "split_pinned_q1": {},
        "first_passer": {},
    }
    for target in ("margin", "total"):
        y = df[target].to_numpy(float)
        for model in ("v71", "v52"):
            column = (
                {"v71": "v71_mu", "v52": "v5_mu"}
                if target == "margin"
                else {"v71": "v71_tot", "v52": "v5_tot"}
            )
            base = df[column[model]].to_numpy(float)
            key = f"{target}_{model}"
            for label, group, flags, blocks, names in (
                ("split", top_cohort, top_affected, top_blocks, None),
                ("paired", cohort, None, None, None),
            ):
                ys, bs, ss, ws = y[group], base[group], season[group], wk[group]
                ref = bs[:, None]
                a = n8.walk_forward(ref, ys, bs, ss, n8.PRIMARY)
                if label == "split":
                    b = n8.walk_forward(
                        np.column_stack([ref, blocks[f"{target}_Q1"][group]]), ys, bs, ss, n8.PRIMARY
                    )
                    test = np.isfinite(b)
                    out = {}
                    for name, mask in (("flagged", flags[group]), ("rest", ~flags[group])):
                        m = test & mask
                        out[name] = {"n": int(m.sum()), "mae_gain": lib.mae_gain(ys[m], a[m], b[m], ws[m])}
                    result["split_pinned_q1"][key] = out
                    continue
                top = n8.walk_forward(
                    np.column_stack([ref, top_blocks[f"{target}_Q1"][group]]), ys, bs, ss, n8.PRIMARY
                )
                first = n8.walk_forward(
                    np.column_stack([ref, fp_blocks[f"{target}_Q1"][group]]), ys, bs, ss, n8.PRIMARY
                )
                m = np.isfinite(first)
                result["first_passer"][key] = {
                    "n": int(m.sum()),
                    "q1_top_passer_mae_gain": lib.mae_gain(ys[m], a[m], top[m], ws[m]),
                    "q1_first_passer_mae_gain": lib.mae_gain(ys[m], a[m], first[m], ws[m]),
                    "first_minus_top_mae_gain": lib.mae_gain(ys[m], top[m], first[m], ws[m]),
                    "first_passer_rmse_gain": lib.rmse_gain(ys[m], a[m], first[m], ws[m]),
                    "first_passer_by_season": {
                        str(s): round(float((np.abs(ys - a) - np.abs(ys - first))[ss == s].mean()), 4)
                        for s in n8.PRIMARY
                    },
                }
    data.write_json("ncaaf8_first_passer.json", result)
    print(json.dumps(result, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
