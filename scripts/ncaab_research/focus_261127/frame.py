"""Outcome-free point-in-time decision frames for the NCAAB research model (quick 261127-ncaab-focus).

One builder for every game day: the served first-sighting keys (earliest archived two-sided BBO row per model /
event / selection, ``forward.first_sightings``), their ESPN identity, the decision-time two-sided Polymarket asks with
the snapshot time, the phase-1 feature row cut at the decision (``forward_pnl.build_features`` / ``forward.pit_cut``)
and, for moneyline, the point-in-time spread v7 line. ``model.predict_frame`` then adds the research model.

Identity source: the outcome-free ESPN ext schedule (``pm_gap_261127``) for the days it covers (<= 2026-11-26), the
local box files' identity fields otherwise (event id, team names / ids, neutral flag; never a score).

The ledger is opened read-only. Nothing is written by this module.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import focus_common as c
import model
import numpy as np
import pandas as pd

fw, fp = c.fw, c.fp


def schedule_for(days: list[str]) -> dict[str, list[dict[str, Any]]]:
    import scoreboard as sb

    ext = fw.load_ext_schedule()
    return {d: (ext[d] if ext.get(d) else sb.schedule_from_boxes(d)[d]) for d in days}


def ledger_neutral(db: Path, picks: list[str]) -> dict[str, Any]:
    """The served row's own model input ``neutral_site`` (pre-tip, written by the forecast at created_at)."""
    if not picks:
        return {}
    conn = fw._connect_ro(db)
    try:
        q = (
            "SELECT pick_id, json_extract(json_extract(decision_payload_json, '$.model_input_snapshot_json'), "
            "'$.features.neutral_site') FROM ledger_records WHERE ledger_tier = 'flat' AND pick_id IN "
            f"({', '.join('?' for _ in picks)})"
        )
        return dict(conn.execute(q, picks).fetchall())
    finally:
        conn.close()


def quotes(points: pd.DataFrame, runtime: Path, at: str = "created_at_utc") -> pd.DataFrame:
    """Both sides' asks from the latest archived BBO snapshot with observed_at <= the row's ``at`` time."""
    slugs = set(points["f_research_quote_join_market_slug"].dropna())
    days = sorted(set(points["game_day"]) | set(points["decision_day"]))
    lo = (date.fromisoformat(min(days)) - timedelta(days=3)).isoformat() if days else "9999"
    hi = max(days) if days else "0000"
    pat = re.compile(r'"market_slug":\s*"([^"]+)"')
    snaps: dict[str, list] = defaultdict(list)
    for f in sorted((runtime / "odds" / "ncaab").glob("*/polymarket_snapshots.jsonl")):
        if not (lo <= f.parent.name <= hi):
            continue
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                m = pat.search(line)
                if m and m.group(1) in slugs:
                    r = json.loads(line)
                    keep = {k: r.get(k) for k in ("team", "long", "short", "line", "market_type")}
                    snaps[r["market_slug"]].append((fw.parse_utc(r["observed_at_utc"]), keep))
    for v in snaps.values():
        v.sort(key=lambda x: x[0])
    out = []
    for r in points.itertuples():
        t = fw.parse_utc(getattr(r, at)) if isinstance(getattr(r, at), str) else getattr(r, at)
        before = [x for x in snaps.get(r.f_research_quote_join_market_slug, []) if x[0] <= t]
        rec: dict[str, Any] = {"pick_id": r.pick_id, "ask_home_over": None, "ask_away_under": None,
                               "quote_observed_utc": None, "quote_age_min": None}  # fmt: skip
        if before:
            ts, snap = before[-1]
            h, a = fp.side_asks(snap, r.market_type, r.home_team, r.away_team)
            rec.update(ask_home_over=h, ask_away_under=a, quote_observed_utc=ts.isoformat(),
                       quote_age_min=(t - ts).total_seconds() / 60.0)  # fmt: skip
        out.append(rec)
    return pd.DataFrame(out)


def features(points: pd.DataFrame, last_day: str) -> pd.DataFrame:
    """Phase-1 library columns per decision point, history cut at the decision (pit_cut)."""
    if not len(points):
        return pd.DataFrame(columns=["pick_id", "rated"])
    saved = fw.LAST_GAME_DAY
    fw.LAST_GAME_DAY = last_day
    try:
        f, _ = fp.build_features(points, True)
    finally:
        fw.LAST_GAME_DAY = saved
    return f


def keys_for(days: list[str], ledger_db: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict]:
    rows, archived = fw.load_ledger_rows(ledger_db)
    saved = fw.LAST_GAME_DAY
    fw.LAST_GAME_DAY = max(days)
    try:
        keys, stats = fw.first_sightings(rows, archived)
    finally:
        fw.LAST_GAME_DAY = saved
    keys = [{**k, "no_call": None} for k in keys if k["game_day"] in set(days)]
    by_day: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for k in keys:
        by_day[k["game_day"]].append(k)
    sched = schedule_for(sorted(by_day))
    for d, ks in by_day.items():
        fw.map_espn(ks, {d: sched[d]})
    for k in keys:
        if not k.get("no_call"):
            fw.served_reproduction(k)
    return keys, rows, stats


def build(
    days: list[str], ledger_db: Path = fw.DEFAULT_LEDGER, runtime: Path = fw.DEFAULT_RUNTIME
) -> pd.DataFrame:
    """Every first-sighting key on ``days`` plus the research model; ``role`` = point (earliest key per event and
    market: the one-bet-per-game-and-market decision) or key (later keys, legacy served-as-served only)."""
    import calib

    keys, rows, _ = keys_for(days, ledger_db)
    df = pd.DataFrame(keys)
    if not len(df):
        return df
    df["no_call"] = df["no_call"].where(df["no_call"].notna(), None)
    neu = ledger_neutral(ledger_db, df["pick_id"].tolist())
    df["ledger_neutral"] = df["pick_id"].map(lambda p: None if neu.get(p) is None else bool(neu.get(p)))
    df["neutral"] = df["espn_neutral"].fillna(False).astype(bool)
    df = df.sort_values(["created_at_utc", "pick_id"]).reset_index(drop=True)
    called0 = df["no_call"].isna()
    first = called0 & ~df[called0].duplicated(["model_id", "event_id", "market_type"], keep="first").reindex(
        df.index, fill_value=True
    )
    df["role"] = np.where(first, "point", np.where(called0, "key", "no_call"))
    st = df[df["market_type"].isin(["spread", "total"]) & df["no_call"].isna()]
    q = quotes(st, runtime) if len(st) else pd.DataFrame(columns=["pick_id"])
    df = df.merge(q, on="pick_id", how="left")
    pts = df[(df["role"] == "point") & df["market_type"].isin(["spread", "total"]) & df["no_call"].isna()]
    # history stops at each decision day: a longer box window leaks into the phase-1 V4 carry-over columns
    # (gate.json pit_history_probe); the model's own columns are unaffected, but the cut is kept strict anyway
    parts = [features(g, day) for day, g in pts.groupby("decision_day")]
    f = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["pick_id", "rated"])
    keep_f = [x for x in f.columns if x != "pick_id" and x not in df.columns]
    df = df.merge(f[["pick_id", *keep_f]], on="pick_id", how="left")
    # moneyline: served margin + point-in-time spread v7 line (latest pre-tip spread row created <= decision)
    lines = calib.pit_spread_lines(rows)
    ml = df["market_type"] == "moneyline"
    df.loc[ml, "mu"] = (
        pd.to_numeric(df.loc[ml, "f_expected_margin"], errors="coerce")
        if "f_expected_margin" in df
        else np.nan
    )
    df.loc[ml, "L"] = [
        calib.pit_line_for(lines, e, t)
        for e, t in zip(df.loc[ml, "event_id"], df.loc[ml, "created_at_utc"], strict=True)
    ]
    ps = pd.to_numeric(df["p_serving"], errors="coerce")
    df["p_served"] = np.where(
        ml,
        np.where(df["selection"].str.lower() == "home", ps, 1 - ps),
        pd.to_numeric(df.get("p_home_or_over_served"), errors="coerce"),
    )
    ex = c.daily._ledger_extras(ledger_db, df["pick_id"].tolist())
    df = df.merge(ex, on="pick_id", how="left")
    df["espn_event_id"] = df["espn_event_id"].astype(str)
    df["ask"] = pd.to_numeric(df["ask"], errors="coerce")
    df["edge"] = pd.to_numeric(df["edge"], errors="coerce")
    df["decision_ts"] = df["created_at_utc"].map(lambda s: fw.parse_utc(s).timestamp())
    df["tip_ts"] = df["event_start_utc"].map(lambda s: fw.parse_utc(s).timestamp())
    called = df["no_call"].isna()
    pr = model.predict_frame(df[called].reset_index(drop=True))
    for col in pr.columns:
        df.loc[called, col] = pr[col].to_numpy()
    df = add_shadow_candidates(df)
    return df


def add_shadow_candidates(df: pd.DataFrame) -> pd.DataFrame:
    """Pinned shadow candidates (all outcome-free): A1 shift (totals), V10 beta, Polymarket-implied centre + k."""
    import ensemble as en

    spec = model.load_spec()
    fits = json.loads(fw.FITS_PATH.read_text(encoding="utf-8"))
    sc = spec["shadow_only_candidates"]["pm_centre_k"]
    df["p_a1"], df["p_v10"], df["mu_centre_k"], df["p_centre_k"] = np.nan, np.nan, np.nan, np.nan
    for m in ("spread", "total"):
        mm = (df["market_type"] == m) & df["no_call"].isna()
        if not mm.any():
            continue
        sub = df.loc[mm]
        b = fits["members"][f"a:{m}:V10"]["beta"]
        df.loc[mm, "p_v10"] = fw.Beta(b["a"], b["b"], b["c"])(sub["p_served"].to_numpy(float))
        if m == "total":
            k0 = json.loads(model.BC_ART["total"].read_text(encoding="utf-8"))["k0_shift_points"]
            df.loc[mm, "p_a1"] = fp.p_home_at(sub, np.full(len(sub), float(k0)))
        dist = en.Dist.from_json(sc["dist"][m])
        ah, aa = sub["ask_home_over"].to_numpy(float), sub["ask_away_under"].to_numpy(float)
        L = sub["line_home"].to_numpy(float)
        fair = np.where(np.isfinite(ah) & np.isfinite(aa), en.market_fair_home(ah, aa), np.nan)
        centre = en.implied_centre(fair, L, dist, np.zeros(len(sub)))
        mu = centre + float(sc["k"][m])
        df.loc[mm, "mu_centre_k"] = mu
        df.loc[mm, "p_centre_k"] = dist.p_above(mu, L, L, np.zeros(len(sub)))
    return df


def last_complete_day(today: str | None = None) -> str | None:
    """Latest Eastern game day strictly before today with a local box directory."""
    today = today or c.et_today()
    ds = sorted(p.name for p in fw.SERVING_BOXES.iterdir() if p.is_dir() and p.name < today)
    return ds[-1] if ds else None


def day_list(first: str, last: str) -> list[str]:
    d0, d1 = date.fromisoformat(first), date.fromisoformat(last)
    return [(d0 + timedelta(n)).isoformat() for n in range((d1 - d0).days + 1)]


_ = datetime
