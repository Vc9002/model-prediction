"""Strict out-of-sample test of NCAAB v13 (Spread, Total, Dedicated Moneyline) vs v12, v11, v10, v8/v6
ONLY ON CURRENT 2026-27 SEASON GAMES (2026-11-02 .. 2026-12-12 ET).

Reuses the game/quote loader and scorers from ``eval_current_season_v12``. Zero 2026-27 data touched
when fitting v13 models (built strictly <= 2026-06-30). Percentages only (never American odds).
"""

from __future__ import annotations

import csv
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
for _p in (REPO / "src", REPO / "scripts" / "ncaab_research"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import eval_current_season_v12 as e12

from model_prediction.cli.forecast_ncaab_total_challengers import (
    _core_of,
    _extraction_engine,
    _serve_packs,
    extract_variants,
)
from model_prediction.config import PROJECT_ROOT
from model_prediction.domain import parse_utc
from model_prediction.features.base import FeatureStore
from model_prediction.features.ncaab_v13_features import extract_v13_spread_addon
from model_prediction.models.basketball import UpcomingGame
from model_prediction.models.ncaab_moneyline_v13 import V13_MONEYLINE_ARTIFACT_PATH, NCAABMoneylineModelV13
from model_prediction.models.ncaab_spread_v6 import load_verified_artifact
from model_prediction.models.ncaab_spread_v8 import NCAABSpreadModelV8, _et_day_str
from model_prediction.models.ncaab_spread_v10 import V10_SPREAD_ARTIFACT_PATH, NCAABSpreadModelV10
from model_prediction.models.ncaab_spread_v11 import V11_SPREAD_ARTIFACT_PATH, NCAABSpreadModelV11
from model_prediction.models.ncaab_spread_v12 import V12_SPREAD_ARTIFACT_PATH, NCAABSpreadModelV12
from model_prediction.models.ncaab_spread_v13 import V13_SPREAD_ARTIFACT_PATH, NCAABSpreadModelV13
from model_prediction.models.ncaab_total_v6 import ARTIFACT_PATH as V6_TOTAL_ARTIFACT_PATH
from model_prediction.models.ncaab_total_v6 import NCAABTotalModelV6
from model_prediction.models.ncaab_total_v10 import V10_TOTAL_ARTIFACT_PATH, NCAABTotalModelV10
from model_prediction.models.ncaab_total_v11 import V11_TOTAL_ARTIFACT_PATH, NCAABTotalModelV11
from model_prediction.models.ncaab_total_v12 import V12_TOTAL_ARTIFACT_PATH, NCAABTotalModelV12
from model_prediction.models.ncaab_total_v13 import V13_TOTAL_ARTIFACT_PATH, NCAABTotalModelV13
from model_prediction.runtime_paths import RuntimePaths

OUT_DIR = PROJECT_ROOT / "outputs" / "ncaab" / "v13_research"
MD_PATH = OUT_DIR / "CURRENT_SEASON_2026_27_TEST.md"
CSV_PATH = OUT_DIR / "current_season_2026_27_games.csv"


def main() -> None:
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rt = RuntimePaths.resolve().runtime_root
    db_path = rt / "ledgers" / "ledgers.db"
    odds_root = rt / "odds" / "ncaab"

    games = e12._load_current_season_games(db_path, odds_root)
    sp_n = sum(1 for g in games if g.spread_away_line is not None)
    tot_n = sum(1 for g in games if g.total_line is not None)
    print(
        f"[+{time.monotonic() - t0:.1f}s] Loaded {len(games)} current 2026-27 settled events ({sp_n} spread, {tot_n} total)",
        flush=True,
    )

    store = FeatureStore(PROJECT_ROOT / "data")
    full_history = store.games_before("ncaab", "2026-12-14")
    upcoming = [
        UpcomingGame(
            event_id=gc.event_id,
            event_start_utc=gc.event_start_utc,
            away_team=gc.away_team,
            home_team=gc.home_team,
            spread_away_line=gc.spread_away_line,
            total_line=gc.total_line,
            league="NCAAB",
            neutral_site=gc.neutral_site,
        )
        for gc in games
    ]

    v13s = NCAABSpreadModelV13(load_verified_artifact(V13_SPREAD_ARTIFACT_PATH))
    v13ml = NCAABMoneylineModelV13(load_verified_artifact(V13_MONEYLINE_ARTIFACT_PATH))
    v12s = NCAABSpreadModelV12(load_verified_artifact(V12_SPREAD_ARTIFACT_PATH))
    v11s = NCAABSpreadModelV11(load_verified_artifact(V11_SPREAD_ARTIFACT_PATH))
    v10s = NCAABSpreadModelV10(load_verified_artifact(V10_SPREAD_ARTIFACT_PATH))
    v8s = NCAABSpreadModelV8()
    for m in (v13ml, v12s, v11s, v10s, v8s):
        inner = getattr(m, "_v8", m)
        if inner is not v13s._v8:
            inner._feeds = v13s._v8._feeds
            inner._finals_cache = v13s._v8._finals_cache

    v7_overrides = e12._compute_day_causal_v7(v13s._v8._v7_serving, full_history, upcoming)

    # Single-pass V13 + V8 causal extraction reused by v13s, v13ml AND v8..v12
    feats_ext_shared, v7_shared, n_min_shared = extract_v13_spread_addon(
        v13s._v8, full_history, upcoming, v7_overrides=v7_overrides
    )
    feats_v8_shared = {eid: tup[0] for eid, tup in feats_ext_shared.items()}

    v13s.extract_features = (
        lambda _h, _u, v7_overrides=None, _fe=feats_ext_shared, _v=v7_shared, _nm=n_min_shared: (  # type: ignore[method-assign]
            v13s._v8._last_n_min_by_id.update(_nm) or (_fe, _v)
        )
    )
    v13ml.extract_features = (
        lambda _h, _u, v7_overrides=None, _fe=feats_ext_shared, _v=v7_shared, _nm=n_min_shared: (  # type: ignore[method-assign]
            v13ml._v8._last_n_min_by_id.update(_nm) or (_fe, _v)
        )
    )
    for m in (v12s, v11s, v10s, v8s):
        inner = getattr(m, "_v8", m)
        inner.extract_features = (
            lambda _h, _u, v7_overrides=None, _f=feats_v8_shared, _v=v7_shared, _nm=n_min_shared, _inn=inner: (
                _inn._last_n_min_by_id.update(_nm) or (_f, _v)
            )
        )
    print(
        f"[+{time.monotonic() - t0:.1f}s] Causal V8 + V13 spread/ML features extracted ({len(feats_ext_shared)} D1 games)",
        flush=True,
    )

    spread_ml_models: dict[str, Any] = {
        "ncaab-spread-v8": v8s,
        "ncaab-spread-v10": v10s,
        "ncaab-spread-v11": v11s,
        "ncaab-spread-v12": v12s,
        "ncaab-spread-v13": v13s,
        "ncaab-moneyline-v13": v13ml,
    }
    spread_preds = {
        mid: {(str(p.event_id), str(p.market_type)): p for p in m.predict_spreads(full_history, upcoming)}
        for mid, m in spread_ml_models.items()
    }
    print(f"[+{time.monotonic() - t0:.1f}s] All 6 spread/moneyline models scored", flush=True)

    # Totals: share V7 feeds & packs + run V13 Total extract_v13_total_addon directly
    v13t = NCAABTotalModelV13(load_verified_artifact(V13_TOTAL_ARTIFACT_PATH))
    v12t = NCAABTotalModelV12(load_verified_artifact(V12_TOTAL_ARTIFACT_PATH))
    v11t = NCAABTotalModelV11(load_verified_artifact(V11_TOTAL_ARTIFACT_PATH))
    v10t = NCAABTotalModelV10(load_verified_artifact(V10_TOTAL_ARTIFACT_PATH))
    v6t = NCAABTotalModelV6.from_artifact(load_verified_artifact(V6_TOTAL_ARTIFACT_PATH))

    tot_upcoming = [u for u, gc in zip(upcoming, games) if gc.total_line is not None]
    engine = _extraction_engine()
    engine._feeds = v13s._v8._feeds
    engine._prior_finals_cache = v13s._v8._finals_cache
    packs = extract_variants(engine, full_history, tot_upcoming)
    slate_ids = frozenset(str(u.event_id) for u in tot_upcoming)
    v13t._core._feeds = engine._feeds
    v13t._core._prior_finals_cache = engine._prior_finals_cache

    total_preds: dict[str, dict[str, Any]] = {}
    for mid, m in (
        ("ncaab-total-v6", v6t),
        ("ncaab-total-v10", v10t),
        ("ncaab-total-v11", v11t),
        ("ncaab-total-v12", v12t),
        ("ncaab-total-v13", v13t),
    ):
        if mid == "ncaab-total-v6":
            by_day_tot: dict[str, list[UpcomingGame]] = defaultdict(list)
            for u in tot_upcoming:
                by_day_tot[_et_day_str(parse_utc(u.event_start_utc))].append(u)
            preds = []
            for day in sorted(by_day_tot):
                g_day = by_day_tot[day]
                min_s = min(parse_utc(u.event_start_utc) for u in g_day)
                hist_day = [g for g in full_history if g.start < min_s]
                preds.extend(m.predict_totals(hist_day, g_day))
        elif mid == "ncaab-total-v13":
            preds = m.predict_totals(full_history, tot_upcoming)
        else:
            core = _core_of(m)
            core._feeds = engine._feeds
            variant = packs[bool(core.early_prior_anchor)]
            _serve_packs(core, engine, variant, slate_ids)
            eligible = [u for u in tot_upcoming if str(u.event_id) in variant]
            preds = m.predict_totals(full_history, eligible)
        total_preds[mid] = {str(p.event_id): p for p in preds}
        print(f"[+{time.monotonic() - t0:.1f}s] {mid} scored ({len(preds)} preds)", flush=True)

    sp_order = (
        "ncaab-spread-v8",
        "ncaab-spread-v10",
        "ncaab-spread-v11",
        "ncaab-spread-v12",
        "ncaab-spread-v13",
    )
    ml_order = (
        "ncaab-spread-v8",
        "ncaab-spread-v10",
        "ncaab-spread-v11",
        "ncaab-spread-v12",
        "ncaab-spread-v13",
        "ncaab-moneyline-v13",
    )
    tot_order = ("ncaab-total-v6", "ncaab-total-v10", "ncaab-total-v11", "ncaab-total-v12", "ncaab-total-v13")

    sp_sum, ml_from_sp = e12._score_spread_ml(games, spread_preds, sp_order)
    ml_sum = dict(ml_from_sp)
    # Score standalone moneyline model cleanly (has no spread predictions)
    ml_sq: list[float] = []
    ml_ll: list[float] = []
    ml_br: list[float] = []
    ml_hits: list[int] = []
    ml_e5_ask: list[float] = []
    ml_coh_ask: list[float] = []
    for gc in games:
        p_ml = spread_preds["ncaab-moneyline-v13"].get((gc.event_id, "moneyline"))
        if p_ml is not None and gc.away_score != gc.home_score:
            actual_hm = float(gc.home_score - gc.away_score)
            raw_hm = float(p_ml.feature_basis["expected_margin"])
            ya_ml = 1.0 if gc.away_score > gc.home_score else 0.0
            pa_ml = float(p_ml.probabilities["away"])
            ph_ml = float(p_ml.probabilities["home"])
            ml_sq.append((raw_hm - actual_hm) ** 2)
            ml_ll.append(e12._logloss(pa_ml, ya_ml))
            ml_br.append(e12._brier(pa_ml, ya_ml))
            ml_hits.append(int((pa_ml >= ph_ml and ya_ml == 1.0) or (pa_ml < ph_ml and ya_ml == 0.0)))
            if gc.ml_away_ask is not None and gc.ml_home_ask is not None:
                ea = pa_ml - gc.ml_away_ask
                eh = ph_ml - gc.ml_home_ask
                side = "away" if ea >= eh else "home"
                edge = ea if side == "away" else eh
                ask_q = gc.ml_away_ask if side == "away" else gc.ml_home_ask
                won = (side == "away" and ya_ml == 1.0) or (side == "home" and ya_ml == 0.0)
                if edge >= 0.05:
                    ml_e5_ask.append(e12._binary_pnl(won, ask_q))
                if edge >= 0.12:
                    ml_coh_ask.append(e12._binary_pnl(won, ask_q))
    ml_sum["ncaab-moneyline-v13"] = {
        "n": len(ml_hits),
        "hits": sum(ml_hits),
        "hit": sum(ml_hits) / len(ml_hits),
        "rmse": math.sqrt(sum(ml_sq) / len(ml_sq)),
        "ll": sum(ml_ll) / len(ml_ll),
        "brier": sum(ml_br) / len(ml_br),
        "e5_n": len(ml_e5_ask),
        "e5_w": sum(1 for x in ml_e5_ask if x > 0),
        "e5_pnl": sum(ml_e5_ask),
        "coh_n": len(ml_coh_ask),
        "coh_w": sum(1 for x in ml_coh_ask if x > 0),
        "coh_pnl": sum(ml_coh_ask),
    }
    tot_sum = e12._score_totals(games, total_preds, tot_order)

    # Save game-by-game CSV
    csv_rows: list[dict[str, Any]] = []
    for gc in games:
        p13s = spread_preds["ncaab-spread-v13"].get((gc.event_id, "spread"))
        p12s = spread_preds["ncaab-spread-v12"].get((gc.event_id, "spread"))
        p11s = spread_preds["ncaab-spread-v11"].get((gc.event_id, "spread"))
        p13m = spread_preds["ncaab-moneyline-v13"].get((gc.event_id, "moneyline"))
        p12m = spread_preds["ncaab-spread-v12"].get((gc.event_id, "moneyline"))
        p11m = spread_preds["ncaab-spread-v11"].get((gc.event_id, "moneyline"))
        p13t = total_preds["ncaab-total-v13"].get(gc.event_id)
        p12t = total_preds["ncaab-total-v12"].get(gc.event_id)
        p11t = total_preds["ncaab-total-v11"].get(gc.event_id)
        csv_rows.append(
            {
                "et_day": gc.et_day,
                "event_id": gc.event_id,
                "away_team": gc.away_team,
                "home_team": gc.home_team,
                "away_score": gc.away_score,
                "home_score": gc.home_score,
                "spread_away_line": gc.spread_away_line,
                "v11_sp_away_pct": round(float(p11s.probabilities["away"]) * 100, 2) if p11s else None,
                "v12_sp_away_pct": round(float(p12s.probabilities["away"]) * 100, 2) if p12s else None,
                "v13_sp_away_pct": round(float(p13s.probabilities["away"]) * 100, 2) if p13s else None,
                "v11_ml_home_pct": round(float(p11m.probabilities["home"]) * 100, 2) if p11m else None,
                "v12_ml_home_pct": round(float(p12m.probabilities["home"]) * 100, 2) if p12m else None,
                "v13_ml_home_pct": round(float(p13m.probabilities["home"]) * 100, 2) if p13m else None,
                "total_line": gc.total_line,
                "v11_tot_over_pct": round(float(p11t.probabilities["over"]) * 100, 2) if p11t else None,
                "v12_tot_over_pct": round(float(p12t.probabilities["over"]) * 100, 2) if p12t else None,
                "v13_tot_over_pct": round(float(p13t.probabilities["over"]) * 100, 2) if p13t else None,
            }
        )
    with CSV_PATH.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    def _fmt_pnl(w_cnt: int, n_cnt: int, pnl: float) -> str:
        if n_cnt == 0:
            return "0-0 (+0.00u)"
        return f"{w_cnt}-{n_cnt - w_cnt} ({w_cnt / n_cnt * 100:.1f}%, {pnl:+.2f}u)"

    sp_days = sorted(sp_sum["ncaab-spread-v13"]["day_brier"].keys())
    sp_v13_v11_br = sum(
        1
        for d in sp_days
        if sp_sum["ncaab-spread-v13"]["day_brier"][d] < sp_sum["ncaab-spread-v11"]["day_brier"][d]
    )
    sp_v13_v11_rm = sum(
        1
        for d in sp_days
        if sp_sum["ncaab-spread-v13"]["day_rmse"][d] < sp_sum["ncaab-spread-v11"]["day_rmse"][d]
    )
    tot_days = sorted(tot_sum["ncaab-total-v13"]["day_brier"].keys())
    tot_v13_v12_br = sum(
        1
        for d in tot_days
        if tot_sum["ncaab-total-v13"]["day_brier"][d] < tot_sum["ncaab-total-v12"]["day_brier"][d]
    )
    tot_v13_v11_br = sum(
        1
        for d in tot_days
        if tot_sum["ncaab-total-v13"]["day_brier"][d] < tot_sum["ncaab-total-v11"]["day_brier"][d]
    )
    tot_v13_v12_rm = sum(
        1
        for d in tot_days
        if tot_sum["ncaab-total-v13"]["day_rmse"][d] < tot_sum["ncaab-total-v12"]["day_rmse"][d]
    )

    lines = [
        "# NCAAB v13 (Spread, Total, Dedicated Moneyline) — Strict Out-of-Sample Current Season (2026-27) Test",
        "",
        f"- **Test Scope:** Strictly current 2026-27 season (`2026-11-02` .. `2026-12-12` ET, `{len(sp_days)}` spread slates, `{len(tot_days)}` total slates). All `v13` models were trained exclusively on `<= 2026` (`< 2026-07-01`).",
        "- **Percentages / probabilities used exclusively (zero American odds).** Real Polymarket ask P&L uses 1u risk per trade.",
        "",
        f"## 1. Spread — Current 2026-27 Season (`{sp_sum['ncaab-spread-v13']['n_nonpush']}` Non-Push Games)",
        "",
        "| Model | Margin RMSE | MAE | Cover LogLoss | Cover Brier | **All Games Hit%** | `>=3.5%` Ask Trades | Paper `[3.5%, 12%)` Ask | `>=3.5%` @ `52.4%` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for mid in sp_order:
        s = sp_sum[mid]
        lines.append(
            f"| `{mid}` | {s['rmse']:.4f} | {s['mae']:.4f} | {s['ll']:.5f} | {s['brier']:.5f} | "
            f"{s['hit'] * 100:.2f}% ({s['hits']}/{s['n_nonpush']}) | {_fmt_pnl(s['e35_w'], s['e35_n'], s['e35_pnl'])} | "
            f"{_fmt_pnl(s['coh_w'], s['coh_n'], s['coh_pnl'])} | {_fmt_pnl(s['p524_w'], s['p524_n'], s['p524_pnl'])} |"
        )
    lines.extend(
        [
            "",
            f"- **Spread Daily Head-to-Head (`v13` vs `v11` over `{len(sp_days)}` days):** `v13` wins RMSE on **`{sp_v13_v11_rm}/{len(sp_days)}`** days (`{sp_v13_v11_rm / len(sp_days) * 100:.1f}%`) and Brier on **`{sp_v13_v11_br}/{len(sp_days)}`** days (`{sp_v13_v11_br / len(sp_days) * 100:.1f}%`).",
            "",
            f"## 2. Moneyline — Current 2026-27 Season (`{ml_sum['ncaab-moneyline-v13']['n']}` Quoted Games)",
            "",
            "| Model | Raw RMSE | ML LogLoss | ML Brier | **Winner Hit%** | `>=5%` Ask Trades | Cohort `>=12%` Ask |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for mid in ml_order:
        s = ml_sum[mid]
        lines.append(
            f"| `{mid}` | {s['rmse']:.4f} | {s['ll']:.5f} | {s['brier']:.5f} | "
            f"{s['hit'] * 100:.2f}% ({s['hits']}/{s['n']}) | {_fmt_pnl(s['e5_w'], s['e5_n'], s['e5_pnl'])} | "
            f"{_fmt_pnl(s['coh_w'], s['coh_n'], s['coh_pnl'])} |"
        )
    lines.extend(
        [
            "",
            f"## 3. Total — Current 2026-27 Season (`{tot_sum['ncaab-total-v13']['n_nonpush']}` Non-Push Games)",
            "",
            "| Model | Total RMSE | MAE | O/U LogLoss | O/U Brier | **All Games Hit%** | `>0%` Ask Trades | `>=2.0%` Ask Trades | Paper `[0%, 12%)` Ask |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for mid in tot_order:
        s = tot_sum[mid]
        lines.append(
            f"| `{mid}` | {s['rmse']:.4f} | {s['mae']:.4f} | {s['ll']:.5f} | {s['brier']:.5f} | "
            f"{s['hit'] * 100:.2f}% ({s['hits']}/{s['n_nonpush']}) | {_fmt_pnl(s['e0_w'], s['e0_n'], s['e0_pnl'])} | "
            f"{_fmt_pnl(s['e2_w'], s['e2_n'], s['e2_pnl'])} | {_fmt_pnl(s['c12_w'], s['c12_n'], s['c12_pnl'])} |"
        )
    lines.extend(
        [
            "",
            f"- **Total Daily Head-to-Head (`v13` vs `v12` & `v11` over `{len(tot_days)}` days):** `v13` wins Brier on **`{tot_v13_v12_br}/{len(tot_days)}`** days vs `v12` (`{tot_v13_v12_br / len(tot_days) * 100:.1f}%`), **`{tot_v13_v11_br}/{len(tot_days)}`** vs `v11` (`{tot_v13_v11_br / len(tot_days) * 100:.1f}%`), and RMSE on **`{tot_v13_v12_rm}/{len(tot_days)}`** days vs `v12` (`{tot_v13_v12_rm / len(tot_days) * 100:.1f}%`).",
        ]
    )
    report_text = "\n".join(lines) + "\n"
    MD_PATH.write_text(report_text, encoding="utf-8")
    print("\n" + report_text, flush=True)


if __name__ == "__main__":
    main()
