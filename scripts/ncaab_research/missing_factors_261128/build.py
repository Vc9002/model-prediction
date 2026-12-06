"""OUTCOME-FREE build for the NCAAB prediction-miss diagnosis (quick 261128-ncaab-missing-factors).

Question: why was the served model's PREDICTION wrong (actual - model) and which pre-game variables did we not use.
Accuracy only: no price, ask, fee, line comparison or PnL anywhere in this task.

One row per (served model, game): the LAST pre-tip flat-tier ledger row (what the ledger grades as served; status
settled, or superseded when only superseded rows exist) and, for the sensitivity, the EARLIEST row. Columns are the
served mean / scale / stated probability, game identity, the phase-1 library at the decision (point in time, history
cut at each decision day, 2026-27 player rows injected) and the train-only ridge adjustments of every pinned candidate
variable (fit on prior seasons only). No score, result, or stored PnL is read.

    python build.py        # writes data/research/ncaab_market/missing_factors_261128/frame.parquet + outputs/.../coverage.json
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import mf_common as lc
import numpy as np
import pandas as pd

fw, fp = lc.fw, lc.fp
MODELS = {"total": ("ncaab-total-v6",), "spread": lc.SPREAD_MODELS, "moneyline": ("ncaab-moneyline-v7m",)}
# Explicit outcome-free columns (never result / pnl_units / settled_at_utc / scores).
_SQL_COLS = (
    "pick_id, ledger_tier, status, model_id, market_type, selection, line, edge, model_probability, units, "
    "created_at_utc, event_id, event_start_utc, model_artifact_hash"
)
REUSE_LIBRARY = "--reuse-library" in sys.argv
PRIMARY = {"total": "ncaab-total-v6", "spread": "ncaab-spread-v7", "moneyline": "ncaab-moneyline-v7m"}


def load_ledger(db: Path = fw.DEFAULT_LEDGER) -> tuple[pd.DataFrame, set[str]]:
    """Flat-tier rows of the scoped models (outcome-free columns) and the archived-collision event ids."""
    models = sorted({m for v in MODELS.values() for m in v})
    marks = ", ".join("?" for _ in models)
    pay = ", ".join(f"json_extract(decision_payload_json, '$.{k}')" for k in fw._PAYLOAD_KEYS)
    feat = ", ".join(
        f"json_extract(json_extract(decision_payload_json, '$.model_input_snapshot_json'), '$.features.\"{k}\"')"
        for k in fw._FEATURE_KEYS
    )
    q = (
        f"SELECT {_SQL_COLS}, {pay}, {feat} FROM ledger_records WHERE sport = 'ncaab' AND ledger_tier = 'flat' "
        f"AND model_id IN ({marks}) AND status IN ('settled', 'superseded')"
    )
    conn = fw._connect_ro(db)
    try:
        rows = conn.execute(q, models).fetchall()
        archived = {
            str(e)
            for (e,) in conn.execute(
                "SELECT DISTINCT event_id FROM ledger_records WHERE sport = 'ncaab' AND status = 'archived' "
                "AND event_id IS NOT NULL"
            )
        }
    finally:
        conn.close()
    cols = [
        *_SQL_COLS.split(", "),
        *fw._PAYLOAD_KEYS,
        *(f"f_{k.replace('.', '_')}" for k in fw._FEATURE_KEYS),
    ]
    df = pd.DataFrame(rows, columns=cols).rename(columns={"model_probability": "stored_p"})
    return df, archived


def select_rows(
    df: pd.DataFrame, archived: set[str], last_day: str, first_day: str = lc.SEASON_FIRST
) -> tuple[pd.DataFrame, Counter]:
    """Pre-tip rows of each model's own market inside the window, archived-collision games dropped."""
    st: Counter = Counter()
    keep = []
    for r in df.to_dict("records"):
        mk = str(r["market_type"]).lower()
        if r["model_id"] not in MODELS.get(mk, ()):
            st["model_market_not_scoped"] += 1
            continue
        if not r.get("event_id") or not r.get("event_start_utc"):
            st["no_event_or_start"] += 1
            continue
        if fw.parse_utc(r["created_at_utc"]) >= fw.parse_utc(r["event_start_utc"]):
            st["created_after_tip"] += 1
            continue
        gd = fw.et_day(r["event_start_utc"])
        if not (first_day <= gd <= last_day):
            st["outside_window"] += 1
            continue
        if str(r["event_id"]) in archived:
            st["archived_identity_collision"] += 1
            continue
        r["game_day"], r["decision_day"] = gd, fw.et_day(r["created_at_utc"])
        keep.append(r)
    st["kept"] = len(keep)
    return pd.DataFrame(keep), st


def pick_game_rows(d: pd.DataFrame) -> pd.DataFrame:
    """One LAST and one FIRST row per (model, market, ledger event); ``role`` marks which. A game seen once is both."""
    d = d.copy()
    d["_ct"] = d["created_at_utc"].map(lambda s: fw.parse_utc(s).timestamp())
    key = ["model_id", "market_type", "event_id"]
    d = d.sort_values([*key, "_ct", "pick_id"])
    d["n_sightings"] = d.groupby(key)["pick_id"].transform("count")
    last = d.groupby(key).tail(1).assign(role="last")
    first = d.groupby(key).head(1).assign(role="first")
    both = first["pick_id"].isin(last["pick_id"])
    last.loc[last["pick_id"].isin(first.loc[both, "pick_id"]), "role"] = "last"
    out = pd.concat([last, first[~both]], ignore_index=True)
    out["is_first_row"] = out["pick_id"].isin(first["pick_id"])
    out["is_last_row"] = out["pick_id"].isin(last["pick_id"])
    return out.drop(columns=["_ct"]).reset_index(drop=True)


def add_served(d: pd.DataFrame) -> pd.DataFrame:
    """Served mean (home margin or total), stated scale, distribution, stated P(home win) for moneyline."""
    import fullcohort as fc

    recs = []
    for r in d.to_dict("records"):
        k = {**r, "selection": str(r["selection"]).lower()}
        fc.served_fields(k)
        recs.append({x: k.get(x) for x in ("mu", "scale", "dist", "p_served", "line_home")})
    o = pd.DataFrame(recs, index=d.index)
    d = pd.concat([d.drop(columns=[c for c in ("p_served",) if c in d]), o], axis=1)
    for col in ("mu", "scale", "line_home"):
        d[col] = pd.to_numeric(d[col], errors="coerce")
    d["engine"] = d["f_margin_engine"].where(d["market_type"].ne("total"), "total_v6")
    # stated P(home win): moneyline rows carry it; spread rows are derived from the margin distribution at 0
    import model

    sp = d["market_type"].isin(["spread"]) & d["mu"].notna() & d["scale"].notna()
    d["p_home_win"] = np.nan
    if sp.any():
        d.loc[sp, "p_home_win"] = model.p_at(
            d.loc[sp, "mu"], d.loc[sp, "scale"], np.zeros(int(sp.sum())), np.full(int(sp.sum()), "t8")
        )
    ml = d["market_type"].eq("moneyline")
    d.loc[ml, "p_home_win"] = pd.to_numeric(d.loc[ml, "p_served"], errors="coerce")
    d["hours_to_tip"] = (
        d["event_start_utc"].map(lambda s: fw.parse_utc(s).timestamp())
        - d["created_at_utc"].map(lambda s: fw.parse_utc(s).timestamp())
    ) / 3600.0
    return d


def map_identity(d: pd.DataFrame) -> pd.DataFrame:
    """ESPN event id, team ids, neutral and conference flags by team identity on the Eastern game day."""
    import frame

    sched = frame.schedule_for(sorted(set(d["game_day"])))
    d = d.copy()
    d["espn_event_id"], d["no_call"] = None, None
    d["espn_reversed"], d["espn_neutral"], d["espn_conference_competition"] = False, False, False
    d["espn_home_team_id"], d["espn_away_team_id"] = None, None
    stats: Counter = Counter()
    for day, g in d.groupby("game_day"):
        rows = [
            {"game_day": day, "home_team": r.home_team, "away_team": r.away_team, "_ix": ix}
            for ix, r in zip(g.index, g.itertuples(), strict=True)
        ]
        stats.update(fw.map_espn(rows, {day: sched[day]}))
        for rr in rows:
            ix = rr["_ix"]
            for col in ("espn_event_id", "no_call", "espn_home_team_id", "espn_away_team_id"):
                d.at[ix, col] = rr.get(col)
            for col in ("espn_reversed", "espn_neutral", "espn_conference_competition"):
                d.at[ix, col] = bool(rr.get(col, False))
    d.attrs["identity_stats"] = dict(stats)
    return d


def library(points: pd.DataFrame) -> pd.DataFrame:
    """Phase-1 library WITH 2026-27 player rows at each decision, history cut at the decision day (the V4 leak guard
    of the focus phase: ``fw.LAST_GAME_DAY`` = the decision day for each group)."""
    import players

    saved_day, saved_data = fw.LAST_GAME_DAY, players.DATA
    players.DATA = lc.DATA  # players.pit_rows_2027 writes a schedule file: keep it inside this task's dir
    lc.DATA.mkdir(parents=True, exist_ok=True)
    try:
        pit = players.pit_rows_2027(lc.LAST_DAY)
        parts = []
        for day, g in points.groupby("decision_day"):
            fw.LAST_GAME_DAY = day
            parts.append(players.library_with_players(g.reset_index(drop=True), pit))
    finally:
        fw.LAST_GAME_DAY, players.DATA = saved_day, saved_data
    lib = pd.concat(parts, ignore_index=True).drop_duplicates("pick_id")
    return lib


def candidate_adjustments(d: pd.DataFrame, rule: dict, joined: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Train-only ridge correction (points) of every pinned a-cell candidate on every row: A = phase-1 train window,
    A_full = every prior season (<= 2025-26). Moneyline rows use the spread specs on the served margin."""
    import model

    ev = fw.ev  # phase-1 library evaluate.py

    meta: dict[str, Any] = {}
    specs = [s for s in fp.candidate_specs() if s["id"].startswith("a:") and s["kind"] == "ridge"]
    import players

    ok_ids = {s["id"] for s in specs if s["buildable"]} | {s["id"] for s in players.player_specs()}
    use = [s for s in specs if s["id"] in ok_ids]
    d = d.copy()
    for spec in use:
        c = fp.cand_obj(spec, rule)
        for arm, window in (("A", "train"), ("Afull", None)):
            hx, hy = fp.hist_xy(c, spec, fp.hist_rows(joined, c, window))
            fit = fp.fit_on(c, spec, hx, hy)
            markets = (c.market, "moneyline") if c.market == "spread" else (c.market,)
            name = spec["id"].replace(":", "_")
            col = f"adj_{arm}_{name}"
            d[col] = np.nan
            for mk in markets:
                m = (d["market_type"] == mk).to_numpy() & d["rated"].fillna(False).to_numpy(bool)
                if not m.any():
                    continue
                sub = model.phase1_layout(d.loc[m].reset_index(drop=True), c.market)
                x, _ = ev.design(sub, c.grids[spec["grid"]], c, c.market)
                d.loc[m, col] = fit.predict(x)
        meta[spec["id"]] = {
            "market": c.market,
            "grid": spec["grid"],
            "alpha": spec["alpha"],
            "unit": spec["unit"],
        }
    return d, meta


def build(
    last_day: str = lc.LAST_DAY, first_day: str = lc.SEASON_FIRST, tag: str = ""
) -> tuple[pd.DataFrame, dict[str, Any]]:
    raw, archived = load_ledger()
    sel, st = select_rows(raw, archived, last_day, first_day)
    d = pick_game_rows(sel)
    d = add_served(d)
    d = map_identity(d)
    ok = d["no_call"].isna() & d["mu"].notna()
    st["unmapped_espn"] = int(d["no_call"].notna().sum())
    st["no_served_mean"] = int((d["no_call"].isna() & d["mu"].isna()).sum())
    pts = d[ok & d["is_last_row"]].reset_index(drop=True)
    cache = lc.DATA / f"library{tag}.parquet"
    if REUSE_LIBRARY and cache.exists():
        lib = pd.read_parquet(cache)
    else:
        lib = library(pts[["pick_id", "game_day", "decision_day", "created_at_utc", "espn_reversed", "espn_event_id",
                           "espn_home_team_id", "espn_away_team_id", "espn_neutral", "espn_conference_competition"]])  # fmt: skip
        lib.to_parquet(cache, index=False)
    keep = [x for x in lib.columns if x == "pick_id" or x not in d.columns]
    d = d.merge(lib[keep], on="pick_id", how="left")
    rule, joined = fw.phase1_joined()
    d, meta = candidate_adjustments(d, rule, joined)
    d["neutral"] = d["espn_neutral"].astype(bool)
    d = d.sort_values(["market_type", "model_id", "game_day", "created_at_utc", "pick_id"]).reset_index(
        drop=True
    )
    return d, {"row_stats": dict(st), "identity": d.attrs.get("identity_stats", {}), "candidates": meta}


def coverage(d: pd.DataFrame, stats: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"outcome_free": True, "last_day": lc.LAST_DAY, **stats, "cohorts": {}}
    for (mk, model_id), g in d.groupby(["market_type", "model_id"]):
        last = g[g["is_last_row"]]
        out["cohorts"][f"{mk}|{model_id}"] = {
            "games_last_row": len(last),
            "last_row_is_settled_status": int(last["status"].eq("settled").sum()),
            "unmapped_espn": int(last["no_call"].notna().sum()),
            "served_mean_available": int(last["mu"].notna().sum()),
            "library_rated": int(last["rated"].fillna(False).astype(bool).sum()),
            "games_first_row_differs": int((~g["is_last_row"]).sum()),
            "game_days": int(last["game_day"].nunique()),
            "multi_sighting_games": int((last["n_sightings"] > 1).sum()),
            "engine": {str(k): int(v) for k, v in last["engine"].fillna("NA").value_counts().items()},
            "calibration_method": {
                str(k): int(v) for k, v in last["calibration_method"].fillna("none").value_counts().items()
            },
        }
    return out


def main() -> int:
    smoke = "--smoke" in sys.argv
    d, stats = build(first_day="2026-11-25", tag="_smoke") if smoke else build()
    lc.DATA.mkdir(parents=True, exist_ok=True)
    out = lc.DATA / "frame_smoke.parquet" if smoke else lc.FRAME
    d.to_parquet(out, index=False)
    cov = coverage(d, stats)
    cov["frame_sha256"] = lc.lf_sha_file(out)
    if not smoke:
        lc.write_json(lc.COVERAGE, cov)
    print(json.dumps(cov, indent=1, default=str)[:6000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
