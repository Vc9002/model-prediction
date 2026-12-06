"""Read-only same-game comparison on recent NBA slates (12/2 ET, 12/3 ET, 12/5 ET)
comparing v10, v11, v12, v13_steam, v13_drift2, and v13_drift2_liq using frozen parameters.
Never modifies model parameters or runtime ledgers.
"""

from __future__ import annotations

import json
import sqlite3
import sys
from datetime import timedelta
from pathlib import Path
from statistics import NormalDist
from typing import Any
from zoneinfo import ZoneInfo

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "nba_v10"))
sys.path.insert(0, str(REPO / "scripts" / "nba_research"))

from settled_common import attach, decision_book
from tb_settled_replay import ask, finite, grade, load_games, load_snapshots, parse_utc, pnl
from total_v12.run_study import _load_2026_27_total_lines

from model_prediction.features.base import GameRecord
from total_v13.models import (
    compute_pm_drift_from_quotes,
    extract_v91_components,
    pace_scaled_sigma,
    score_v13_steam_decision,
    structural_total_from_components,
)

RUNTIME = Path("E:/model-prediction-runtime")
NORM = NormalDist()
ET = ZoneInfo("America/New_York")


def _phi(z: float) -> float:
    return NORM.cdf(z)


def _load_dec_games() -> dict[str, dict[str, Any]]:
    """Load Dec 2..Dec 5 ET NBA games strictly read-only from ledger + auto_buyer fallback for MEM@POR."""
    lgames = load_games(RUNTIME / "ledgers/ledgers.db")
    # Check auto_buyer_ledger for any settled game missing settled ledger status (e.g., 401909453)
    ab_scores: dict[str, tuple[str, str, int, int, str]] = {}
    for line in (RUNTIME / "auto_buyer_ledger.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        eid = str(d.get("event_id") or "")
        if d.get("away_score") is not None and d.get("home_score") is not None:
            slug = str(d.get("market_slug") or "")
            # e.g. tsc-nba-mem-por-2026-12-05-222pt5 -> nba-mem-por-2026-12-05
            parts = slug.split("-")
            ev_slug = "-".join(parts[1:6]) if len(parts) >= 6 else ""
            ab_scores[eid] = (
                str(d["away_team"]),
                str(d["home_team"]),
                int(d["away_score"]),
                int(d["home_score"]),
                ev_slug,
            )

    conn = sqlite3.connect(f"file:{RUNTIME / 'ledgers/ledgers.db'}?mode=ro", uri=True)
    for eid in ("401909452", "401909453"):
        if eid not in lgames and eid in ab_scores:
            row = conn.execute(
                "SELECT event_start_utc FROM ledger_records WHERE event_id=? LIMIT 1", (eid,)
            ).fetchone()
            if row:
                away, home, ascr, hscr, ev_slug = ab_scores[eid]
                lgames[eid] = {
                    "event_id": eid,
                    "tip": parse_utc(row[0]),
                    "away": away,
                    "home": home,
                    "away_score": float(ascr),
                    "home_score": float(hscr),
                    "slug": ev_slug,
                }
    conn.close()
    return lgames


def _v91_components_with_extras(lgames: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    extras = [
        GameRecord(
            event_id=eid,
            event_start_utc=lg["tip"].isoformat(),
            league="NBA",
            away_team=lg["away"],
            home_team=lg["home"],
            away_score=int(lg["away_score"]),
            home_score=int(lg["home_score"]),
            season_type="regular",
            season_year=2027,
        )
        for eid, lg in lgames.items()
        if lg.get("away_score") is not None and lg.get("home_score") is not None
    ]
    return extract_v91_components(
        REPO / "data",
        REPO / "config/models/research/nba-total-margin-v9-1.json",
        "2026-12-02",
        "2026-12-07",
        extra_games=extras,
    )


def main() -> None:
    lgames = _load_dec_games()
    snaps = load_snapshots(RUNTIME)
    attach(lgames, snaps)

    # Also read raw ledgers.db latest pre-tip feature_payload_json for v9_1 verification
    conn = sqlite3.connect(f"file:{RUNTIME / 'ledgers/ledgers.db'}?mode=ro", uri=True)
    ledger_v91: dict[str, float] = {}
    for eid, lg in lgames.items():
        if lg["tip"].astimezone(ET).date().isoformat() >= "2026-12-02":
            row = conn.execute(
                "SELECT feature_payload_json FROM ledger_records WHERE event_id=? AND market_type='total' ORDER BY created_at_utc DESC LIMIT 1",
                (eid,),
            ).fetchone()
            if row:
                fj = json.loads(row[0] or "{}")
                val = finite((fj.get("features") or {}).get("model_mean"))
                if val is not None:
                    ledger_v91[eid] = val
    conn.close()

    target_eids = [
        eid
        for eid, lg in sorted(lgames.items(), key=lambda kv: kv[1]["tip"])
        if lg["tip"].astimezone(ET).date().isoformat() >= "2026-12-02"
    ]
    comp = _v91_components_with_extras(lgames)
    espn = _load_2026_27_total_lines(RUNTIME, set(target_eids), sigma_ref=17.615)

    # Check if Dec 5 games also have espn_odds in 2026-12-05 dir cleanly
    rows_by_day: dict[str, list[dict[str, Any]]] = {
        "12/2 ET (12/3 UTC)": [],
        "12/3 ET": [],
        "12/4 ET": [],
        "12/5 ET": [],
    }
    for eid in target_eids:
        lg = lgames[eid]
        if lg.get("slug") not in snaps:
            continue
        tip = lg["tip"]
        et_day = tip.astimezone(ET).date().isoformat()
        bucket = {
            "2026-12-02": "12/2 ET (12/3 UTC)",
            "2026-12-03": "12/3 ET",
            "2026-12-04": "12/4 ET",
            "2026-12-05": "12/5 ET",
        }.get(et_day)
        if not bucket:
            continue

        cutoff = tip - timedelta(minutes=5)
        all_tot = [
            x
            for x in snaps[lg["slug"]]
            if x.get("market_type") == "total"
            and finite(x.get("line")) is not None
            and x.get("_obs") <= cutoff
        ]
        book = decision_book(snaps[lg["slug"]], tip)
        tot_q = [q for q in book if q.get("market_type") == "total" and finite(q.get("line")) is not None]
        if not tot_q:
            continue
        el = espn.get(eid)
        is_live = bool(el and el["source"] == "espn_pretip_consensus")
        if is_live:
            q = min(
                tot_q,
                key=lambda r: (abs(float(r["line"]) - float(el["total_line"])), abs(ask(r["long"]) - 0.5)),
            )
            anch = float(el["anchor_total"])
            ref_l = float(el["total_line"])
        else:
            q = min(tot_q, key=lambda r: abs(ask(r["long"]) - 0.5))
            ref_l = float(q["line"])
            anch = ref_l

        c = comp[eid]
        v91 = ledger_v91.get(eid, c["v91_exact"])
        c_l = float(q["line"])
        ao, au = ask(q["long"]), ask(q["short"])
        szo = finite((q.get("long") or {}).get("ask_size")) or 0.0
        szu = finite((q.get("short") or {}).get("ask_size")) or 0.0
        sig = pace_scaled_sigma(18.08, c["poss_hl10"], 98.5, 0.50)

        same_l = sorted(
            [
                x
                for x in all_tot
                if abs(float(x["line"]) - c_l) < 1e-6
                and finite(ask(x["long"])) is not None
                and finite(ask(x["short"])) is not None
            ],
            key=lambda x: x["_obs"],
        )
        pm_drift, pm_drift_pts = (0.0, 0.0)
        p0_str = "-"
        p1 = ao / (ao + au)
        if len(same_l) >= 2:
            a0o, a0u = ask(same_l[0]["long"]), ask(same_l[0]["short"])
            pm_drift, pm_drift_pts = compute_pm_drift_from_quotes(a0o, a0u, ao, au, sig)
            p0_str = f"{100 * (a0o / (a0o + a0u)):.1f}%"

        hl_blend = structural_total_from_components(c, w3=0.10, w10=0.45, w25=0.45, ot_scale=0.0)
        act_tot = int(lg["away_score"] + lg["home_score"])

        # Evaluate each model cleanly
        p_v10 = 1.0 - _phi((c_l - anch) / 17.615)
        po_v10 = (v91 >= c_l) if (abs(p_v10 - 0.5) < 1e-9 and abs(c_l - ref_l) < 1e-6) else (p_v10 > 0.5)
        d_v13 = score_v13_steam_decision(
            line=c_l,
            anchor=anch,
            is_live_espn=is_live,
            sigma=sig,
            pm_drift=pm_drift,
            pm_drift_pts=pm_drift_pts,
            hl_blend=hl_blend,
            ask_over=ao,
            ask_under=au,
            ask_size_over=szo,
            ask_size_under=szu,
        )

        def _score(
            dec: dict[str, Any] | None, *, game: dict[str, Any] = lg, line_val: float = c_l
        ) -> tuple[str, float, float]:
            if dec is None:
                return "NO BET", 0.0, 0.0
            po = bool(dec["pick_over"])
            a = float(dec["ask"])
            fee = 0.06 * a * (1.0 - a)
            res = grade(game, "total", {"team": "over" if po else "under", "line": line_val})
            tag = f"{'O' if po else 'U'} ({res[0].upper()} @{100 * a:.0f}c)"
            return tag, pnl(res, a), pnl(res, min(0.999, a + fee))

        v10_dec = {"pick_over": po_v10, "ask": ao if po_v10 else au}
        t_v10 = _score(v10_dec)
        t_v13 = _score(d_v13)

        rows_by_day[bucket].append(
            {
                "matchup": f"{lg['away'][:3]}@{lg['home'][:3]} ({lg['away_score']:.0f}-{lg['home_score']:.0f}={act_tot})",
                "full_name": f"{lg['away']} @ {lg['home']}",
                "eid": eid,
                "score": f"{int(lg['away_score'])}-{int(lg['home_score'])} ({act_tot})",
                "c_l": c_l,
                "anch": anch,
                "v91": v91,
                "hl_blend": hl_blend,
                "p_open": p0_str,
                "p_tip": f"{100 * p1:.1f}%",
                "pm_drift": pm_drift,
                "szo": szo,
                "szu": szu,
                "v10": t_v10,
                "v13": t_v13,
            }
        )

    for bname, lst in [
        *rows_by_day.items(),
        ("Combined 12/3..12/5 ET", rows_by_day["12/3 ET"] + rows_by_day["12/4 ET"] + rows_by_day["12/5 ET"]),
    ]:
        print(f"\n================ {bname} (n={len(lst)}) ================")
        if bname != "Combined 12/3..12/5 ET":
            for r in lst:
                print(
                    f"  {r['full_name']:42s} | {r['score']:12s} | line={r['c_l']:5.1f} anch={r['anch']:5.1f} "
                    f"v91={r['v91']:5.1f} hl={r['hl_blend']:5.1f} | drift={100 * r['pm_drift']:+5.1f}% (sz={r['szo']:.0f}/{r['szu']:.0f}) | "
                    f"v10={r['v10'][0]:15s} | v13={r['v13'][0]}"
                )
        for mname, key in [("v10", "v10"), ("v13", "v13")]:
            bets = [r[key] for r in lst if r[key][0] != "NO BET"]
            w = sum(1 for t in bets if "(W " in t[0])
            l = sum(1 for t in bets if "(L " in t[0])
            gr = sum(t[1] for t in bets)
            net = sum(t[2] for t in bets)
            n = len(bets)
            wr = f"{100 * w / (w + l):.1f}%" if (w + l) else "-"
            roi = f"{100 * net / n:+.1f}%" if n else "-"
            print(
                f"  TOTAL {mname:15s}: n={n:2d} ({w:2d}-{l:2d}) {wr:>6s} | gr={gr:+6.2f}U | net={net:+6.2f}U ({roi})"
            )


if __name__ == "__main__":
    main()
