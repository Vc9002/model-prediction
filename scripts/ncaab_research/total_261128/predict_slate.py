"""Read-only ncaab-atlas slate: print the model's predictions for upcoming NCAAB games. Writes NOTHING.

    .venv\\Scripts\\python scripts\\ncaab_research\\total_261128\\predict_slate.py --allow-2027-history
    .venv\\Scripts\\python scripts\\ncaab_research\\total_261128\\predict_slate.py --allow-2027-history --date 2026-11-29
    .venv\\Scripts\\python scripts\\ncaab_research\\total_261128\\predict_slate.py --allow-2027-history \\
        --game "150,2,0,2026-11-29T00:00:00Z,145.5,-3.5"      # home_id,away_id,neutral,start_utc,total,home_spread

Sources (all read-only): upcoming games and lines from the served NCAAB rows in the runtime ledger (opened
``mode=ro`` through ``forward.load_ledger_rows``; nothing is written), or ``--game`` rows given by hand (no ledger at
all). Team identity: ESPN team ids from local box / schedule records. 2026-27 box history before the PIT cut is the
model's input (``--allow-2027-history`` is the explicit opt-in); no target-game outcome is read and nothing is scored.

Spread lines are the expected HOME margin (home favoured by 3.5 -> +3.5). Prices / probabilities print as percent.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import fm_common as c
import fm_features as ff
import fm_model as fmm
import numpy as np
import pandas as pd

fw = c.fw


def team_ids() -> dict[str, set[str]]:
    """ESPN team name -> team ids from every local box / player box / ext schedule record (identity only)."""
    out: dict[str, set[str]] = defaultdict(set)
    for base in (fw.SERVING_BOXES, fw.SERVING_PBOXES):
        for d in sorted(p for p in base.iterdir() if p.is_dir()):
            for f in d.glob("*.json"):
                r = json.loads(f.read_bytes())
                for s in ("home", "away"):
                    tid = str((r.get(s) or {}).get("team_id") or "")
                    if tid:
                        out[fw.norm_name(r[s].get("team_name"))].add(tid)
    for evs in fw.load_ext_schedule().values():
        for e in evs:
            for s in ("home", "away"):
                if e.get(f"{s}_team_id"):
                    out[fw.norm_name(e.get(f"{s}_team"))].add(str(e[f"{s}_team_id"]))
    return out


def ledger_neutral(db: Path, picks: list[str]) -> dict[str, Any]:
    """The served row's own pre-tip model input ``neutral_site`` (read-only)."""
    if not picks:
        return {}
    conn = fw._connect_ro(db)
    try:
        q = ("SELECT pick_id, json_extract(json_extract(decision_payload_json, '$.model_input_snapshot_json'), "
             "'$.features.neutral_site') FROM ledger_records WHERE ledger_tier = 'flat' AND pick_id IN "
             f"({', '.join('?' for _ in picks)})")  # fmt: skip
        return dict(conn.execute(q, picks).fetchall())
    finally:
        conn.close()


def slate_games(t: datetime, day: str | None, db: Path) -> list[dict[str, Any]]:
    """One record per upcoming ledger event (start > t, rows created <= t): latest row per market gives the line."""
    rows, archived = fw.load_ledger_rows(db)
    best: dict[tuple[str, str], dict[str, Any]] = {}
    for r in rows:
        if not r.get("event_id") or not r.get("event_start_utc") or str(r["event_id"]) in archived:
            continue
        ct, st = fw.parse_utc(r["created_at_utc"]), fw.parse_utc(r["event_start_utc"])
        if ct > t or st <= t or (day and fw.et_day(r["event_start_utc"]) != day):
            continue
        k = (str(r["event_id"]), str(r["market_type"]).lower())
        if k not in best or (ct, str(r["pick_id"])) > (
            fw.parse_utc(best[k]["created_at_utc"]),
            str(best[k]["pick_id"]),
        ):
            best[k] = r
    neu = ledger_neutral(db, [r["pick_id"] for r in best.values()])
    ids = team_ids()
    games: dict[str, dict[str, Any]] = {}
    for (eid, mk), r in sorted(best.items()):
        g = games.setdefault(eid, {"event_id": eid, "home_team": r["home_team"], "away_team": r["away_team"],
                                   "start_utc": r["event_start_utc"], "created_at_utc": r["created_at_utc"],
                                   "line_total": None, "line_spread_home": None, "neutral": None, "rows": {}})  # fmt: skip
        g["created_at_utc"] = max(g["created_at_utc"], r["created_at_utc"])
        g["rows"][mk] = {"pick_id": r["pick_id"], "model_id": r["model_id"], "created_at_utc": r["created_at_utc"],
                         "slug": r.get("f_research_quote_join_market_slug")}  # fmt: skip
        line = fw._float(r.get("line"))
        sel = str(r.get("selection") or "").lower()
        if mk == "total" and line is not None:
            g["line_total"] = line
        if mk == "spread" and line is not None and sel in ("home", "away"):
            g["line_spread_home"] = fw.home_line(
                sel, line
            )  # the home margin to exceed (phase-1 line_spread_home)
        if neu.get(r["pick_id"]) is not None:
            g["neutral"] = bool(neu[r["pick_id"]])
    for g in games.values():
        h, a = (ids.get(fw.norm_name(g[s])) or set() for s in ("home_team", "away_team"))
        g["home_id"] = next(iter(h)) if len(h) == 1 else None
        g["away_id"] = next(iter(a)) if len(a) == 1 else None
    return list(games.values())


def predict_games(
    games: list[dict[str, Any]], t: datetime, opt_in: bool, parity: bool = False
) -> pd.DataFrame:
    """Atlas predictions (one row per game x market), fail closed. Outcome-free."""
    spec = fmm.load_spec()
    ok = [g for g in games if g.get("home_id") and g.get("away_id") and g.get("neutral") is not None]
    pts = [{"key": g["event_id"], "decision_utc": t.isoformat(), "game_day": fw.et_day(g["start_utc"]),
            "home_id": g["home_id"], "away_id": g["away_id"], "neutral": g["neutral"]} for g in ok]  # fmt: skip
    feats = ff.build_points(pts, spec, opt_in, parity=parity).set_index("key") if pts else pd.DataFrame()
    recs = []
    for g in games:
        reason = None
        if not (g.get("home_id") and g.get("away_id")):
            reason = "NO_CALL_IDENTITY"
        elif g.get("neutral") is None:
            reason = "NO_CALL_NEUTRAL_UNKNOWN"
        f = feats.loc[g["event_id"]].to_dict() if reason is None else {}
        row = {**{k: f.get(k) for k in ("E_total", "E_margin", "n_min", "neutral", "dso", "month", "rest_h", "rest_a",
                                        "history_cut_day")},
               "event_start_utc": g["start_utc"], "created_at_utc": g.get("created_at_utc"),
               "line_total": g.get("line_total"), "line_spread_home": g.get("line_spread_home")}  # fmt: skip
        pr = fmm.predict(row, t, spec) if reason is None else {m: {"no_call": reason} for m in c.MARKETS}
        for m in c.MARKETS:
            x = pr[m]
            recs.append({"event_id": g["event_id"], "home_team": g["home_team"], "away_team": g["away_team"],
                         "start_utc": g["start_utc"], "market": m,
                         "line": g.get("line_total") if m == "total" else g.get("line_spread_home"),
                         **{k: x.get(k) for k in ("mean", "point", "sd", "prob", "basis", "no_call")},
                         "history_cut_day": f.get("history_cut_day"), "n_min": f.get("n_min"),
                         "rows": g.get("rows", {}).get(m)})  # fmt: skip
    out = pd.DataFrame(recs)
    out.attrs["features"] = (
        feats  # the PIT engine inputs per game (fm_engine_live reuses them; no second engine run)
    )
    return out


def manual_game(s: str) -> dict[str, Any]:
    h, a, neu, start, tot, spr = s.split(",")
    return {"event_id": f"manual-{h}-{a}", "home_team": h, "away_team": a, "home_id": h, "away_id": a,
            "neutral": neu.strip() in ("1", "true", "True"), "start_utc": start,
            "line_total": float(tot) if tot else None, "line_spread_home": float(spr) if spr else None}  # fmt: skip


def fmt(x: Any, pct: bool = False) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "-"
    return f"{100 * x:.1f}%" if pct else f"{x:.1f}"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--date", help="Eastern game day (default: every upcoming game)")
    p.add_argument("--at", help="decision time UTC ISO (default now)")
    p.add_argument("--ledger", default=str(fw.DEFAULT_LEDGER))
    p.add_argument(
        "--game", action="append", default=[], help="home_id,away_id,neutral,start_utc,total,home_spread"
    )
    p.add_argument("--allow-2027-history", action="store_true")
    p.add_argument("--json", action="store_true")
    p.add_argument(
        "--parity", action="store_true", help="also re-run the engine on 200 prior games vs the fit cache"
    )
    a = p.parse_args(argv)
    t = fw.parse_utc(a.at) if a.at else c.utc_now()
    games = [manual_game(s) for s in a.game] if a.game else slate_games(t, a.date, Path(a.ledger))
    if not games:
        print("no upcoming games")
        return 0
    df = predict_games(games, t, a.allow_2027_history, parity=a.parity)
    if a.json:
        print(df.to_json(orient="records", indent=1))
        return 0
    print(f"{c.MODEL_ID} predictions at {t.isoformat(timespec='seconds')} (research only, not served)")
    for eid, g in df.groupby("event_id", sort=False):
        r0 = g.iloc[0]
        print(
            f"\n{r0['away_team']} @ {r0['home_team']}  tip {r0['start_utc']}  history cut {r0['history_cut_day']}"
        )
        for r in g.itertuples():
            what = {"total": "P(over)", "spread": "P(home covers)", "moneyline": "P(home wins)"}[r.market]
            print(
                f"  {r.market:9s} line {fmt(r.line):>6s}  mean {fmt(r.mean):>6s}  point {fmt(r.point):>6s}  "
                f"sd {fmt(r.sd):>5s}  {what} {fmt(r.prob, True):>6s}  {r.basis or ''} {r.no_call or ''}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
