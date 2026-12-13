"""Replay `2026-12-12` and `S27` using the EXACT live/paper auto-buyer settings.

Matches live `auto_buyer_state.json` & `auto_executor.py` semantics:
  - Moneyline: Pure probability side (`selection = home if p_h >= 0.5 else away`),
               evaluated inside `[T-35m, T-3m]`, bought ONLY if `raw_edge >= min_saved_edge`
               (`1.5%` for `nba-ml-v13` new, `5.0%` for `nba-elo-trend-lr-v5` old).
  - Spread:    Scored on the EXACT logged contract lines & timestamps of `v12` live auto-buyer
               (`401910090 .. 401910097`), plus pure-probability `[-0.25, 0.25)` (`no floor`, 1U flat)
               and `raw_edge >= 0%` comparison, plus actual LIVE & PAPER ledger fills.

Percentages (`%`) and cents (`¢`) ONLY. Net P&L deducts `6% * p * (1 - p)` fee at rounded limit price.
"""

from __future__ import annotations

import json
import sys
from datetime import timedelta
from pathlib import Path
from statistics import NormalDist
from typing import Any

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "nba_research"))

from compare_ml_spread_daily import _agg_trades, _score_ml, _score_spread
from compare_today_ml_spread import (
    FEE_COEFF,
    V5_ART,
    _extract_event_outcome,
    _grade_trade,
    _score_spread_v13_today,
)

from model_prediction.data_sources.espn import ESPNClient
from model_prediction.domain import parse_utc
from model_prediction.features.base import FeatureStore
from model_prediction.learned_forward import build_learned_moneyline_slate
from model_prediction.models.nba_ml_v13 import build_nba_ml_v13_slate
from model_prediction.portfolio.auto_executor import load_auto_buyer_state
from model_prediction.runtime_paths import RuntimePaths

NORM = NormalDist()
DAY = "2026-12-12"


def _pm_latest_at(
    snaps: list[dict[str, Any]],
    *,
    market_type: str,
    away: str,
    home: str,
    as_of: Any,
    market_slug: str | None = None,
) -> dict[str, Any] | None:
    """Latest PM quote observed <= `as_of` matching market_slug or teams."""
    cand: list[dict[str, Any]] = []
    for r in snaps:
        if r.get("market_type") != market_type:
            continue
        obs = parse_utc(str(r.get("observed_at_utc") or ""))
        if obs > as_of:
            continue
        if market_slug is not None:
            if r.get("market_slug") == market_slug:
                cand.append(r)
        elif str(r.get("team") or "") in (away, home) or away.split()[-1] in str(r.get("event_title") or ""):
            cand.append(r)
    if not cand:
        return None
    return max(cand, key=lambda x: str(x.get("observed_at_utc") or ""))


def _maj_pick(
    p_home: float,
    ask_home: float,
    ask_away: float,
    home_score: int,
    away_score: int,
    *,
    threshold_home: float = 0.0,
) -> dict[str, Any]:
    """Exact production pure-probability side (`p_home >= 0.5`) + auto-buyer raw/net edge."""
    side = "home" if p_home >= 0.5 else "away"
    p_sel = p_home if side == "home" else 1.0 - p_home
    ask = ask_home if side == "home" else ask_away
    lp = max(0.01, min(0.99, round(ask, 2)))
    raw_edge = p_sel - lp
    fee = FEE_COEFF * lp * (1.0 - lp)
    net_edge = raw_edge - fee
    mark, net_pnl = _grade_trade(side, ask, home_score, away_score, threshold_home=threshold_home)
    return {
        "side": side,
        "p_sel": p_sel,
        "ask": ask,
        "lp": lp,
        "raw_edge": raw_edge,
        "net_edge": net_edge,
        "mark": mark,
        "net_pnl": net_pnl,
    }


def collect_1212_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]], float]:
    import sqlite3

    rt_root = RuntimePaths.resolve(repo_root=REPO).runtime_root
    state = load_auto_buyer_state()
    lookahead_min = float(state.get("max_event_lookahead_hours") or 0.583333) * 60.0

    # Load all PM snapshots for 2026-12-12
    snap_path = rt_root / "odds" / "nba" / DAY / "polymarket_snapshots.jsonl"
    snaps = [json.loads(line) for line in snap_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    # Load actual settled auto_buyer fills + logged ledger snapshots
    def _load_1212_spread_fills(path: Path) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            eid = str(r.get("event_id") or "")
            if "401910090" <= eid <= "401910097" and r.get("market_type") == "spread":
                out[eid] = r
        return out

    live_fills = _load_1212_spread_fills(rt_root / "auto_buyer_ledger.jsonl")
    paper_fills = _load_1212_spread_fills(rt_root / "paper_auto_buyer" / "auto_buyer_ledger.jsonl")

    con = sqlite3.connect(str(rt_root / "ledgers" / "ledgers.db"))
    logged_v12: dict[str, dict[str, Any]] = {}
    for r in con.execute(
        """
        SELECT event_id, selection, line, model_probability, market_probability, edge, result, pnl_units, created_at_utc, decision_payload_json
        FROM ledger_records
        WHERE event_id BETWEEN '401910090' AND '401910097'
          AND market_type='spread' AND model_id='nba-anchor-v12-spread'
          AND ledger_tier='main' AND status != 'superseded'
        ORDER BY event_id
        """
    ).fetchall():
        dp = json.loads(r[9])
        snap_j = json.loads(dp.get("model_input_snapshot_json") or "{}")
        sel = str(r[1])
        ln = float(r[2])
        logged_v12[str(r[0])] = {
            "selection": sel,
            "line": ln,
            "contract_line_away": ln if sel == "away" else -ln,
            "p_sel": float(r[3]),
            "ask": float(snap_j["ask"]),
            "opp_ask": float(snap_j["opp_ask"]),
            "net_edge": float(snap_j["net_edge"]),
            "model_mean": float(snap_j["model_mean"]),
            "result": str(r[6]),
            "pnl_units": float(r[7]),
            "created_at_utc": parse_utc(str(r[8])),
            "market_slug": str(snap_j["market_slug"]),
        }
    con.close()

    client = ESPNClient()
    events = list(client.scoreboard("NBA", DAY).get("events", []))
    events_by_id = {str(e["id"]): e for e in events}
    outcomes = {str(e["id"]): _extract_event_outcome(e) for e in events}
    store = FeatureStore(REPO / "data")

    # === 1. MONEYLINE AUTO-BUYER REPLAY ON 12/12 (T-5m / inside [T-35m, T-3m] window) ===
    ml_replay_rows: list[dict[str, Any]] = []
    for ev in events:
        eid = str(ev["id"])
        tip = parse_utc(str(ev["date"]))
        # Evaluate right inside live auto-buyer window (~10m before tip, matching T-35m lookahead)
        obs = tip - timedelta(minutes=10)
        c13_list, _, _ = build_nba_ml_v13_slate(game_date=DAY, client=client, observed_at=obs)
        c5_list, _, _ = build_learned_moneyline_slate(
            sport="nba",
            game_date=DAY,
            store=store,
            client=client,
            artifact_path=V5_ART,
            observed_at=obs,
            minimum_team_history_games=10,
        )
        c13 = next(c for c in c13_list if c.event_id == eid)
        c5 = next(c for c in c5_list if c.event_id == eid)

        # Match live PM ML ask at obs (inside [T-35m, T-3m])
        outc = outcomes[eid]
        away_t, home_t = outc["away_team"], outc["home_team"]
        q = _pm_latest_at(snaps, market_type="moneyline", away=away_t, home=home_t, as_of=obs)
        assert q is not None, f"Missing ML quote for {eid}"
        long_is_away = (str(q.get("team") or "").split()[-1] == away_t.split()[-1]) or (
            away_t.split()[-1] in str((q.get("long") or {}).get("description") or "")
        )
        ask_a = float((q["long"] if long_is_away else q["short"])["ask"])
        ask_h = float((q["short"] if long_is_away else q["long"])["ask"])
        hs, as_ = int(outc["home_score"]), int(outc["away_score"])

        m5 = _maj_pick(float(c5.home_probability), ask_h, ask_a, hs, as_, threshold_home=0.0)
        m13 = _maj_pick(float(c13.home_probability), ask_h, ask_a, hs, as_, threshold_home=0.0)
        ml_replay_rows.append(
            {
                "eid": eid,
                "away": away_t,
                "home": home_t,
                "score": f"{as_}-{hs}",
                "win_side": "home" if hs > as_ else "away",
                "ask_a": ask_a,
                "ask_h": ask_h,
                "m5": m5,
                "m13": m13,
                "buy_v5_5": 0.05 <= m5["raw_edge"] < 0.25,
                "buy_v13_15": 0.015 <= m13["raw_edge"] < 0.25,
                "buy_v13_5": 0.05 <= m13["raw_edge"] < 0.25,
            }
        )

    # === 2. SPREAD AUTO-BUYER REPLAY ON 12/12 (EXACT LOGGED CONTRACT LINES + TIMESTAMPS) ===
    synthetic_inputs: list[dict[str, Any]] = []
    for ev in events:
        eid = str(ev["id"])
        lv = logged_v12[eid]
        outc = outcomes[eid]
        synthetic_inputs.append(
            {
                "event_id": eid,
                "event_start_utc": str(ev["date"]),
                "away_team": outc["away_team"],
                "home_team": outc["home_team"],
                "market_type": "spread",
                "contract_line": lv["contract_line_away"],
                "season_type": "regular-season",
            }
        )
    # Score nba-spread-v13 once at tip - 10m (exact ledger time) on those exact logged lines
    sp13_at_logged = _score_spread_v13_today(
        DAY, synthetic_inputs, events_by_id, rt_root, parse_utc("2026-12-13T03:00:00Z")
    )

    sp_replay_rows: list[dict[str, Any]] = []
    for ev in events:
        eid = str(ev["id"])
        lv = logged_v12[eid]
        outc = outcomes[eid]
        away_t, home_t = outc["away_team"], outc["home_team"]
        hs, as_ = int(outc["home_score"]), int(outc["away_score"])
        thresh_home = lv["contract_line_away"]

        # Exact live buyer fills use `[T-3m, tip]` ask on that exact slug! Check exact PM ask at T-3m & at logged ts
        tip = parse_utc(str(ev["date"]))
        q_3m = _pm_latest_at(
            snaps,
            market_type="spread",
            away=away_t,
            home=home_t,
            as_of=tip - timedelta(minutes=1),
            market_slug=lv["market_slug"],
        )
        ask_logged_a = lv["opp_ask"] if lv["selection"] == "home" else lv["ask"]
        ask_logged_h = lv["ask"] if lv["selection"] == "home" else lv["opp_ask"]
        if q_3m is not None:
            long_is_away = str(q_3m.get("team") or "").split()[-1] == away_t.split()[-1]
            ask_3m_a = float((q_3m["long"] if long_is_away else q_3m["short"])["ask"])
            ask_3m_h = float((q_3m["short"] if long_is_away else q_3m["long"])["ask"])
        else:
            ask_3m_a, ask_3m_h = ask_logged_a, ask_logged_h

        p13_h = float(sp13_at_logged[eid]["p_v13_home"])
        p10_h = float(NORM.cdf((lv["model_mean"] - thresh_home) / 13.542))

        m10 = _maj_pick(p10_h, ask_3m_h, ask_3m_a, hs, as_, threshold_home=thresh_home)
        m13 = _maj_pick(p13_h, ask_3m_h, ask_3m_a, hs, as_, threshold_home=thresh_home)

        # Also check v12 graded at ledger fill
        m12_mark = "W" if lv["result"] == "win" else "L"
        lf = live_fills.get(eid, {})
        pf = paper_fills.get(eid, {})
        sp_replay_rows.append(
            {
                "eid": eid,
                "away": away_t,
                "home": home_t,
                "score": f"{as_}-{hs}",
                "margin": hs - as_,
                "line_away": thresh_home,
                "line_home": -thresh_home,
                "ask_a": ask_3m_a,
                "ask_h": ask_3m_h,
                "v12_sel": lv["selection"],
                "v12_line": lv["line"],
                "v12_p": lv["p_sel"],
                "v12_mark": m12_mark,
                "v12_ledger_pnl": lv["pnl_units"],
                "v12_live_pnl": float(lf.get("pnl_units") or 0.0),
                "v12_live_line": lf.get("line"),
                "v12_paper_pnl": float(pf.get("pnl_units") or 0.0),
                "m10": m10,
                "m13": m13,
                "v13_raw_ge_0": m13["raw_edge"] >= 0.0,
            }
        )

    return ml_replay_rows, sp_replay_rows, lookahead_min


def main() -> None:
    ml_replay_rows, sp_replay_rows, lookahead_min = collect_1212_rows()
    # Also compute S27 full season with EXACT auto-buyer rules for context
    s27_ml, _ = _score_ml()
    s27_sp, _ = _score_spread()

    def _lbl_ml(g: dict[str, Any], side: str) -> str:
        return g["home"].split()[-1] if side == "home" else g["away"].split()[-1]

    def _lbl_sp(g: dict[str, Any], side: str) -> str:
        ln = g["line_home"] if side == "home" else g["line_away"]
        nm = g["home"].split()[-1] if side == "home" else g["away"].split()[-1]
        return f"{nm} ({ln:+.1f})"

    lines = [
        f"# NBA {DAY} Auto-Buyer Replay (Exact Production & Cohort Rules)",
        "",
        f"- **ML Rule:** Pure probability side (`P >= 50%`, fav only), PM ask inside `[T-35m, T-3m]` (`lookahead={lookahead_min:.0f}m`), flat 1U, bought if `raw_edge in [min_saved_edge, 25%)` (`5.0%` old `v5`, **`1.5%` new `nba-ml-v13`**).",
        "- **Spread Rule:** Scored on the **EXACT same contract lines** logged in [ledgers.db](file:///E:/model-prediction-runtime/ledgers/ledgers.db) (`v12` actual live auto-buyer lines & `[T-3m]` asks), Pure probability side (`P >= 50%`), **`[-0.25, 0.25)` no edge floor**, flat 1U (plus `raw >= 0%` check).",
        "",
        "## 1. `12/12` Moneyline Auto-Buyer (`n=8`)",
        "",
        "| Matchup | Score (Winner) | Old `v5` Fav Side (Buy `>=5%`?) | **New `nba-ml-v13` Fav Side (Buy `[1.5%,25%)`?)** |",
        "|---|---|---|---|",
    ]
    for g in ml_replay_rows:
        m5, m13 = g["m5"], g["m13"]
        w5 = "BUY" if g["buy_v5_5"] else "skip"
        w13 = "**BUY**" if g["buy_v13_15"] else "skip"
        win_lbl = _lbl_ml(g, g["win_side"])
        lines.append(
            f"| {g['away']} @ {g['home']} | {g['score']} (**{win_lbl} W**) "
            f"| {_lbl_ml(g, m5['side'])} {m5['p_sel'] * 100:.1f}% @ {m5['ask'] * 100:.0f}¢ (raw {m5['raw_edge'] * 100:+.1f}%) [{w5}] → **{m5['mark']} {m5['net_pnl']:+.2f}U** "
            f"| **{_lbl_ml(g, m13['side'])} {m13['p_sel'] * 100:.1f}% @ {m13['ask'] * 100:.0f}¢ (raw {m13['raw_edge'] * 100:+.1f}%) [{w13}] → {m13['mark']} {m13['net_pnl']:+.2f}U** |"
        )

    def _agg_ml_sub(rows: list[dict[str, Any]], key: str, flag: str | None) -> str:
        sub = [r[key] for r in rows if (flag is None or r[flag])]
        if not sub:
            return "0-0 (+0.00U)"
        w = sum(1 for x in sub if x["mark"] == "W")
        lo = sum(1 for x in sub if x["mark"] == "L")
        net = sum(x["net_pnl"] for x in sub)
        return f"{w}-{lo} (`{net:+.2f}U`, `{net / len(sub) * 100:+.1f}%`)"

    lines += [
        "",
        f"- **`12/12` ML Auto-Buyer Totals:** Old `v5 [5%,25%)` buys: **{_agg_ml_sub(ml_replay_rows, 'm5', 'buy_v5_5')}** (all-8 favs: {_agg_ml_sub(ml_replay_rows, 'm5', None)}) vs **New `nba-ml-v13 [1.5%,25%)` buys: {_agg_ml_sub(ml_replay_rows, 'm13', 'buy_v13_15')}** *(note: `5%` band had {_agg_ml_sub(ml_replay_rows, 'm13', 'buy_v13_5')}; all-8 favs: {_agg_ml_sub(ml_replay_rows, 'm13', None)})*",
        "",
        "## 2. `12/12` Spread Auto-Buyer — Same Exact Contract Lines (`n=8`, `[-0.25, 0.25)` no edge floor)",
        "",
        "| Matchup | Score (ATS Winner at Live Line) | Logged Line (`A / H`) | Ask `T-3m` (`A/H`) | **Old `v12` Live Actual** | `v10_avail` (`[-25%,25%)`) | **New `nba-spread-v13` (`[-25%,25%)`)** | `v13` Raw >= 0%? |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for g in sp_replay_rows:
        m10, m13 = g["m10"], g["m13"]
        ats_w = "home" if g["margin"] > g["line_away"] else "away"
        ats_lbl = _lbl_sp(g, ats_w)
        v12_lbl = _lbl_sp(g, g["v12_sel"])
        lines.append(
            f"| {g['away']} @ {g['home']} | {g['score']} (`H{g['margin']:+d}` / **{ats_lbl}**) "
            f"| {g['line_away']:+.1f} / {g['line_home']:+.1f} | {g['ask_a'] * 100:.0f}¢ / {g['ask_h'] * 100:.0f}¢ "
            f"| {v12_lbl} ({g['v12_p'] * 100:.1f}%) → **{g['v12_mark']} {g['v12_live_pnl']:+.2f}U** *(ledger {g['v12_ledger_pnl']:+.2f}U)* "
            f"| {_lbl_sp(g, m10['side'])} ({m10['p_sel'] * 100:.1f}%, {m10['mark']} {m10['net_pnl']:+.2f}U) "
            f"| **{_lbl_sp(g, m13['side'])} ({m13['p_sel'] * 100:.1f}%, raw {m13['raw_edge'] * 100:+.1f}%, {m13['mark']} {m13['net_pnl']:+.2f}U)** "
            f"| {'YES' if g['v13_raw_ge_0'] else 'skip'} |"
        )

    def _agg_sp_sub(rows: list[dict[str, Any]], key: str, only_ge0: bool = False) -> str:
        sub = [r[key] for r in rows if (not only_ge0 or r["v13_raw_ge_0"])]
        w = sum(1 for x in sub if x["mark"] == "W")
        lo = sum(1 for x in sub if x["mark"] == "L")
        net = sum(x["net_pnl"] for x in sub)
        return f"{w}-{lo} (`{net:+.2f}U`, `{net / len(sub) * 100:+.1f}%`)"

    v12_live_w = sum(1 for r in sp_replay_rows if r["v12_mark"] == "W")
    v12_live_pnl = sum(r["v12_live_pnl"] for r in sp_replay_rows)
    v12_paper_pnl = sum(r["v12_paper_pnl"] for r in sp_replay_rows)
    v12_ldg_pnl = sum(r["v12_ledger_pnl"] for r in sp_replay_rows)

    lines += [
        "",
        f"- **`12/12` Spread Auto-Buyer Totals (`n=8`):** Live Actual `v12` **{v12_live_w}-{8 - v12_live_w} (`{v12_live_pnl:+.2f}U` actual live fills; paper twin `{v12_paper_pnl:+.2f}U`; ledger hypothetical `{v12_ldg_pnl:+.2f}U`)** | `v10_avail [-25%,25%)` **{_agg_sp_sub(sp_replay_rows, 'm10')}** | **New `nba-spread-v13 [-25%,25%)` {_agg_sp_sub(sp_replay_rows, 'm13')}** | `nba-spread-v13` (`raw >= 0%`) **{_agg_sp_sub(sp_replay_rows, 'm13', True)}**",
        "",
        "## 3. Full `2026-27` S27 Under Exact Auto-Buyer Settings (`10/20 .. 12/11`, `n=295` ML / `n=308` Spread)",
        "",
    ]
    # Exact S27 ML under auto-buyer rule (Maj p>=50% + raw_edge >= threshold)
    s27_v5_ab = _agg_trades([g["maj"]["v5"] for g in s27_ml if 0.05 <= g["maj"]["v5"]["raw_edge"] < 0.25])
    s27_v13_ab = _agg_trades(
        [g["maj"]["nba-ml-v13"] for g in s27_ml if 0.015 <= g["maj"]["nba-ml-v13"]["raw_edge"] < 0.25]
    )
    s27_v13_ab5 = _agg_trades(
        [g["maj"]["nba-ml-v13"] for g in s27_ml if 0.05 <= g["maj"]["nba-ml-v13"]["raw_edge"] < 0.25]
    )
    s27_v12_sp = _agg_trades([g["maj"]["nba-anchor-v12-spread"] for g in s27_sp])
    s27_v10_sp = _agg_trades([g["maj"]["v10_avail"] for g in s27_sp])
    s27_v13_sp = _agg_trades([g["maj"]["nba-spread-v13"] for g in s27_sp])
    s27_v13_sp0 = _agg_trades(
        [g["maj"]["nba-spread-v13"] for g in s27_sp if g["maj"]["nba-spread-v13"]["raw_edge"] >= 0.0]
    )

    lines += [
        f"- **ML Auto-Buyer (`P >= 50%` fav + edge floor):** Old `v5 [5%,25%)` `{s27_v5_ab['w']}-{s27_v5_ab['l']}` (`{s27_v5_ab['net']:+.2f}U`, `{s27_v5_ab['roi'] * 100:+.1f}%`) vs **`nba-ml-v13 [1.5%,25%)` `{s27_v13_ab['w']}-{s27_v13_ab['l']}` (`{s27_v13_ab['net']:+.2f}U`, `{s27_v13_ab['roi'] * 100:+.1f}%`)** *(under old `5%`: `{s27_v13_ab5['w']}-{s27_v13_ab5['l']}`, `{s27_v13_ab5['net']:+.2f}U`)*",
        f"- **Spread Auto-Buyer (`P >= 50%`, `[-0.25,0.25)` no floor):** Old `v12` `{s27_v12_sp['w']}-{s27_v12_sp['l']}` (`{s27_v12_sp['net']:+.2f}U`, `{s27_v12_sp['roi'] * 100:+.1f}%`) | `v10_avail` `{s27_v10_sp['w']}-{s27_v10_sp['l']}` (`{s27_v10_sp['net']:+.2f}U`, `{s27_v10_sp['roi'] * 100:+.1f}%`) | **`nba-spread-v13` `{s27_v13_sp['w']}-{s27_v13_sp['l']}` (`{s27_v13_sp['net']:+.2f}U`, `{s27_v13_sp['roi'] * 100:+.1f}%`)** *(if `raw >= 0%`: `{s27_v13_sp0['w']}-{s27_v13_sp0['l']}`, **`{s27_v13_sp0['net']:+.2f}U`**, **`{s27_v13_sp0['roi'] * 100:+.1f}%`**)*",
    ]

    out_md = REPO / "outputs" / "nba" / "REPLAY_1212_AUTOBUYER.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved {out_md}")


if __name__ == "__main__":
    main()
