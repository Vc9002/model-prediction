"""Read-only NCAAB daily scoreboard for the PINNED daily-profit rules (quick 261127-daily-ncaab).

For each completed Eastern game day AFTER the read window (>= 2026-11-27), this scores, without any tuning:
    the pinned picks of addendum ``addendum_daily_261127.json`` (prior_pick:total, prior_pick:moneyline,
    dev_pick:total), their prior-pick portfolio, served-as-served (every first-sighting key) and the live buyer
    cohort bands, on 1U flat and on the edge-scaled chain (core.py), and appends one record per
    (date, rule, sizing) to outputs/ncaab/daily_scoreboard_261127.jsonl. These are the only clean days: every day
    <= 2026-11-26 was read by earlier phases.

Read-only: the ledger is opened ``mode=ro``; snapshots and box files are only read; nothing is written except the
scoreboard JSONL. Not scheduled. Idempotent: a (date, rule, sizing) already in the file is skipped. Refuses days
<= 2026-11-26, days that are not yet over (>= today, Eastern), days without a local box directory, and days where
a scored key has no local final (unless ``--allow-partial``). The walk-forward rule is not scored here (it needs the
feature-library rebuild for bc / feature sources).

    python scripts/ncaab_research/daily_261127/scoreboard.py --day 2026-11-27
    python scripts/ncaab_research/daily_261127/scoreboard.py --through 2026-12-05      # every unscored day
    python scripts/ncaab_research/daily_261127/scoreboard.py --day 2026-11-20 --dry-run  # dev day, prints only
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE.parent
for _p in (
    HERE,
    RES / "forward_261127",
    RES / "feature_lab_261127",
    RES / "challenger_261127",
    RES / "inv_calibration_261127",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import core
import daily

fw, fp = daily.fw, daily.fp
REPO = daily.REPO
SCOREBOARD = REPO / "outputs" / "ncaab" / "daily_scoreboard_261127.jsonl"
FIRST_CLEAN_DAY = "2026-11-27"


def et_today() -> str:
    return datetime.now(ZoneInfo("America/New_York")).date().isoformat()


def schedule_from_boxes(day: str) -> dict[str, list[dict[str, Any]]]:
    """ESPN identity (event id, team names/ids, neutral) for one Eastern day from the local box files."""
    ev_: dict[str, dict[str, Any]] = {}
    for d, kind in ((fw.SERVING_PBOXES / day, "pbox"), (fw.SERVING_BOXES / day, "box")):
        if not d.is_dir():
            continue
        for f in d.glob("*.json"):
            r = json.loads(f.read_bytes())
            e = ev_.setdefault(str(r["event_id"]), {"event_id": str(r["event_id"])})
            e.setdefault("home_team", r["home"]["team_name"])
            e.setdefault("away_team", r["away"]["team_name"])
            e.setdefault("home_team_id", str(r["home"].get("team_id", "")))
            e.setdefault("away_team_id", str(r["away"].get("team_id", "")))
            e.setdefault("conference_competition", False)
            if kind == "pbox":
                e["neutral"] = bool(r.get("neutral"))
            e.setdefault("neutral", False)
    return {day: list(ev_.values())}


def quotes_for(points: pd.DataFrame, runtime: Path, day: str) -> pd.DataFrame:
    """Both sides' asks at each decision from the archived BBO snapshot files (fp.cmd_quotes logic)."""
    slugs = set(points["f_research_quote_join_market_slug"].dropna())
    pat = re.compile(r'"market_slug":\s*"([^"]+)"')
    snaps: dict[str, list] = defaultdict(list)
    lo = (date.fromisoformat(day) - timedelta(days=3)).isoformat()
    for f in sorted((runtime / "odds" / "ncaab").glob("*/polymarket_snapshots.jsonl")):
        if not (lo <= f.parent.name <= day):
            continue
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                m = pat.search(line)
                if m and m.group(1) in slugs:
                    r = json.loads(line)
                    keep = {k: r.get(k) for k in ("team", "long", "short", "line", "market_type")}
                    snaps[r["market_slug"]].append((fw.parse_utc(r["observed_at_utc"]), keep))
    out = []
    for r in points.itertuples():
        s = sorted(snaps.get(r.f_research_quote_join_market_slug, []), key=lambda x: x[0])
        before = [x for x in s if x[0] <= fw.parse_utc(r.created_at_utc)]
        rec = {"pick_id": r.pick_id, "ask_home_over": None, "ask_away_under": None}
        if before:
            h, a = fp.side_asks(before[-1][1], r.market_type, r.home_team, r.away_team)
            rec.update(ask_home_over=h, ask_away_under=a)
        out.append(rec)
    return pd.DataFrame(out)


def build_day(day: str, ledger_db: Path, runtime: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Outcome-free frame for one game day in the daily.py inputs layout (sources served / a1 / v10 / m6)."""
    import calib

    rows, archived = fw.load_ledger_rows(ledger_db)
    saved = fw.LAST_GAME_DAY
    fw.LAST_GAME_DAY = day
    try:
        keys, stats = fw.first_sightings(rows, archived)
    finally:
        fw.LAST_GAME_DAY = saved
    keys = [{**k, "no_call": None} for k in keys if k["game_day"] == day]
    fw.map_espn(keys, schedule_from_boxes(day))
    for k in keys:
        if not k.get("no_call"):
            fw.served_reproduction(k)
    df = pd.DataFrame(keys)
    if not len(df):
        return df, {"keys": 0, "unmatched": 0}
    # identity comes from the same local box files as the outcome: a key whose game has no box yet is unmatched,
    # so it is counted here (and refused by score_day) instead of silently dropping out of the day
    unmatched = int(df["no_call"].isin(["NO_CALL_ESPN_UNMATCHED", "NO_CALL_ESPN_AMBIGUOUS"]).sum())
    df = df[df["no_call"].isna()].reset_index(drop=True)
    add = json.loads(daily.ADD_PATH.read_text(encoding="utf-8"))
    fits = json.loads(fw.FITS_PATH.read_text(encoding="utf-8"))
    k0 = float(
        json.loads((daily.CHAL_OUT / "total_v6_bc_candidate.json").read_text(encoding="utf-8"))[
            "k0_shift_points"
        ]
    )
    st = df[df["market_type"].isin(["spread", "total"])].copy()
    pts = fp.decision_points(st) if len(st) else st
    if len(pts):
        pts = pts.merge(quotes_for(pts, runtime, day), on="pick_id", how="left")
        pts["role"] = "point"
        pts["p_served"] = pts["p_home_or_over_served"].astype(float)
        tot = (pts["market_type"] == "total").to_numpy()
        pts["p_a1"] = np.where(tot, fp.p_home_at(pts, np.full(len(pts), k0)), np.nan)
        for m in ("spread", "total"):
            b = fits["members"][f"a:{m}:V10"]["beta"]
            mm = (pts["market_type"] == m).to_numpy()
            pts.loc[mm, "p_v10"] = fw.Beta(b["a"], b["b"], b["c"])(pts.loc[mm, "p_served"].to_numpy(float))
    keys_st = st.merge(quotes_for(st, runtime, day), on="pick_id", how="left") if len(st) else st
    if len(keys_st):
        keys_st["role"] = "key"
        keys_st["p_served"] = keys_st["p_home_or_over_served"].astype(float)
    ml = df[df["market_type"] == "moneyline"].copy()
    if len(ml):
        ml["role"] = "point"
        by_pick = {r["pick_id"]: r for r in rows}
        lines = calib.pit_spread_lines(rows)
        recs = []
        for r in ml.to_dict("records"):
            mu = fw._float(by_pick[r["pick_id"]].get("f_expected_margin"))
            ps = float(r["p_serving"])
            ph = ps if str(r["selection"]).lower() == "home" else 1 - ps
            recs.append(
                {
                    "pick_id": r["pick_id"],
                    "market_type": "moneyline",
                    "role": "game",
                    "mu": mu,
                    "p_served_home": ph,
                    "L": calib.pit_line_for(lines, r["event_id"], r["created_at_utc"]),
                    "game_day": r["game_day"],
                    "espn_neutral": bool(r.get("espn_neutral")),
                }
            )
        cf = calib.cohort_frame(recs, "moneyline", "game")
        arts = json.loads(calib.ARTIFACTS.read_text(encoding="utf-8"))
        ok = cf["L"].notna() & cf["mu"].notna()
        p6 = np.full(len(cf), np.nan)
        if ok.any():
            p6[ok.to_numpy()] = calib._calib_probs(
                "moneyline",
                cf[ok].reset_index(drop=True),
                arts,
                arts["markets"]["moneyline"]["family_member"],
            )[0]
        ml["p_served"] = [x["p_served_home"] for x in recs]
        ml["p_m6"] = p6
    frame = pd.concat([x for x in (pts, keys_st, ml) if len(x)], ignore_index=True)
    ex = daily._ledger_extras(ledger_db, sorted(set(frame["pick_id"])))
    frame = frame.merge(ex, on="pick_id", how="left")
    frame["espn_event_id"] = frame["espn_event_id"].astype(str)
    frame["edge"] = frame["edge"].astype(float)
    frame["ask"] = frame["ask"].astype(float)
    frame["decision_ts"] = frame["created_at_utc"].map(lambda s: fw.parse_utc(s).timestamp())
    frame["tip_ts"] = frame["event_start_utc"].map(lambda s: fw.parse_utc(s).timestamp())
    return frame, {
        "keys": len(df),
        "unmatched": unmatched,
        "first_sighting_stats": stats,
        "addendum_sha256": daily.add_sha(),
        "pinned_picks": add["pinned_picks"],
    }


def score_day(
    day: str, ledger_db: Path, runtime: Path, allow_partial: bool = False, dry_run: bool = False
) -> list[dict[str, Any]]:
    if dry_run:
        if day > daily.DEV_LAST:
            fw.refuse(f"--dry-run is allowed on development days only (<= {daily.DEV_LAST})")
    else:
        if day < FIRST_CLEAN_DAY:
            fw.refuse(
                f"{day} is inside the read window (<= {daily.LAST_DAY}); the scoreboard starts {FIRST_CLEAN_DAY}"
            )
        if day >= et_today():
            fw.refuse(f"{day} is not over yet (Eastern today {et_today()})")
    if not (fw.SERVING_BOXES / day).is_dir():
        fw.refuse(f"no local box directory for {day}: run the daily ingest first")
    frame, meta = build_day(day, ledger_db, runtime)
    if meta.get("unmatched") and not allow_partial:
        fw.refuse(
            f"{day}: {meta['unmatched']} first-sighting keys have no local ESPN box yet (incomplete day)"
        )
    if not len(frame):
        return [{"date": day, "rule": "_none", "sizing": "-", "bets": 0, "note": "no first-sighting keys"}]
    finals = fw.index_final_scores(day)
    j, js = fw.join_outcomes(frame, finals, True)
    missing = int(np.isnan(j["actual_margin"].to_numpy(float)).sum())
    if missing and not allow_partial:
        fw.refuse(f"{day}: {missing} scored rows have no local final yet (incomplete day); rerun later")
    fr = daily.frames_of(j)
    picks = meta["pinned_picks"]
    out = []
    now = datetime.now(UTC).isoformat(timespec="seconds")

    def rec(rule: str, t: pd.DataFrame, sizing: str, units_col: str = "units_rule") -> dict[str, Any]:
        stake = daily.size(t, sizing, units_col) if len(t) else np.zeros(0)
        graded = ~np.isnan(t["won"].to_numpy(float)) if len(t) else np.zeros(0, bool)
        pnl = stake * t["pnl_unit"].to_numpy(float) if len(t) else np.zeros(0)
        w = t["won"].to_numpy(float) if len(t) else np.zeros(0)
        return {
            "date": day,
            "rule": rule,
            "sizing": sizing,
            "bets": int((stake[graded] > 0).sum()),
            "staked_u": float(stake[graded].sum()),
            "pnl_u": float(pnl[graded].sum()),
            "wins": int((w == 1).sum()),
            "losses": int((w == 0).sum()),
            "addendum_sha256": meta["addendum_sha256"],
            "scored_at_utc": now,
            "unmatched_keys": meta.get("unmatched", 0),
            "missing_finals": missing,
            "dry_run": dry_run,
        }

    tables: dict[str, pd.DataFrame] = {}
    for name, rid in picks.items():
        m = rid.split("|")[0]
        tables[name] = (
            daily.bet_table(fr[m], daily.rule_sides(fr[m], daily._rule_by_id(rid)))
            if len(fr[m])
            else (pd.DataFrame())
        )
    prior = [tables[k] for k in picks if k.startswith("prior_pick:") and len(tables[k])]
    tables["portfolio:prior_picks"] = daily.portfolio(prior) if prior else pd.DataFrame()
    for name, t in tables.items():
        for sz in ("flat", "edge"):
            out.append(rec(name, t, sz))
    for m in daily.MARKETS:
        role = "point" if m == "moneyline" else "key"
        k = j[(j["role"] == role) & (j["market_type"] == m)].reset_index(drop=True)
        if not len(k):
            continue
        edge = k["edge"].to_numpy(float)
        bands = {"every_key": np.ones(len(k), bool)}
        if m == "spread":
            bands["cohort_live_5_12"] = (edge >= 0.05) & (edge < 0.12)
        if m == "total":
            bands["cohort_live_5_8"] = (edge >= 0.05) & (edge < 0.08)
        if m == "moneyline":
            bands["cohort_paper_ge_12"] = edge >= 0.12
        sel = k["selection"].str.lower().to_numpy()
        for bn, mask in bands.items():
            side = np.where(np.isin(sel, ["home", "over"]), 1.0, -1.0) * mask
            t = daily.bet_table(
                k,
                {
                    "side": side,
                    "ask": k["ask"].to_numpy(float),
                    "p_side": np.full(len(k), np.nan),
                    "edge": edge,
                },
            )
            t["units_stored"] = k.set_index("pick_id").loc[t["pick_id"], "units_stored"].to_numpy(float)
            out.append(rec(f"served:{m}:{bn}", t, "flat"))
            out.append(rec(f"served:{m}:{bn}", t, "edge", "units_stored"))
    _ = js, core
    return out


def already(path: Path) -> set[tuple[str, str, str]]:
    if not path.exists():
        return set()
    return {
        (r["date"], r["rule"], r["sizing"])
        for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())
        if not r.get("dry_run")
    }


def append(records: list[dict[str, Any]], path: Path = SCOREBOARD) -> int:
    seen = already(path)
    new = [r for r in records if (r["date"], r["rule"], r["sizing"]) not in seen]
    if new:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8", newline="\n") as fh:
            for r in new:
                fh.write(json.dumps(r, sort_keys=True) + "\n")
    return len(new)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--day")
    g.add_argument("--through")
    p.add_argument("--ledgers-db", default=str(fw.DEFAULT_LEDGER))
    p.add_argument("--runtime-root", default=str(fw.DEFAULT_RUNTIME))
    p.add_argument("--allow-partial", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    if a.day:
        days = [a.day]
    else:
        d0, d1 = date.fromisoformat(FIRST_CLEAN_DAY), date.fromisoformat(a.through)
        done = {d for d, _r, _s in already(SCOREBOARD)}
        days = [(d0 + timedelta(n)).isoformat() for n in range((d1 - d0).days + 1)]
        days = [d for d in days if d not in done and d < et_today() and (fw.SERVING_BOXES / d).is_dir()]
    for day in days:
        recs = score_day(day, Path(a.ledgers_db), Path(a.runtime_root), a.allow_partial, a.dry_run)
        if a.dry_run:
            for r in recs:
                print(json.dumps(r, sort_keys=True))
        else:
            print(day, "appended", append(recs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
