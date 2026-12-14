"""Strict same-game comparison across all active NCAAB models on current 2026-27 games (2026-11-02 .. 2026-12-12).

Evaluates the exact common non-push D1 intersection across EVERY model version in each market:
- Spread:    ncaab-spread-v8, v10, v11, v12, v13
- Moneyline: ncaab-spread-v8, v10, v11, v12, v13, ncaab-moneyline-v13
- Total:     ncaab-total-v6,  v10, v11, v12, v13

Outputs:
- Exact same-game overall metrics & Polymarket ask P&L bands (percentages only, zero American odds)
- Pairwise head-to-head disagreement matrix (where Model A picks side X and Model B picks ~X)
- Day-by-day same-game leaderboard across all slates + full game-by-game CSV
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
MD_PATH = OUT_DIR / "SAME_GAME_COMPARISON_2026_27.md"
CSV_PATH = OUT_DIR / "same_game_comparison_2026_27.csv"


def _fmt_pnl(w: int, n: int, pnl: float) -> str:
    if n == 0:
        return "0-0 (`+0.00u`)"
    return f"`{w}-{n - w}` ({w / n * 100:.1f}%, `{pnl:+.2f}u`)"


def _pairwise_disagreements(
    ids: list[str],
    prob_a_by_mid: dict[str, dict[str, float]],
    y_by_id: dict[str, float],
    order: tuple[str, ...],
    lbl_pos: str,
) -> list[str]:
    lines: list[str] = []
    hdr = "| Row \\ Col | " + " | ".join(f"`{m.split('-')[-1]}`" for m in order) + " |"
    sep = "| :--- | " + " | ".join(":---:" for _ in order) + " |"
    lines.extend([hdr, sep])
    for m1 in order:
        cells = []
        for m2 in order:
            if m1 == m2:
                cells.append("—")
                continue
            w1 = n_dis = 0
            for eid in ids:
                p1 = prob_a_by_mid[m1][eid] >= 0.5
                p2 = prob_a_by_mid[m2][eid] >= 0.5
                if p1 != p2:
                    n_dis += 1
                    if (p1 and y_by_id[eid] == 1.0) or (not p1 and y_by_id[eid] == 0.0):
                        w1 += 1
            if n_dis == 0:
                cells.append("`0-0`")
            else:
                cells.append(f"`{w1}-{n_dis - w1}` ({w1 / n_dis * 100:.1f}%)")
        lines.append(f"| `{m1}` ({lbl_pos}) | " + " | ".join(cells) + " |")
    return lines


def main() -> None:
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rt = RuntimePaths.resolve().runtime_root
    games = e12._load_current_season_games(rt / "ledgers" / "ledgers.db", rt / "odds" / "ncaab")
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
    feats_ext, v7_shared, n_min_shared = extract_v13_spread_addon(
        v13s._v8, full_history, upcoming, v7_overrides=v7_overrides
    )
    feats_v8 = {eid: tup[0] for eid, tup in feats_ext.items()}
    v13s.extract_features = lambda _h, _u, v7_overrides=None: (  # type: ignore[method-assign]
        v13s._v8._last_n_min_by_id.update(n_min_shared) or (feats_ext, v7_shared)
    )
    v13ml.extract_features = lambda _h, _u, v7_overrides=None: (  # type: ignore[method-assign]
        v13ml._v8._last_n_min_by_id.update(n_min_shared) or (feats_ext, v7_shared)
    )
    for m in (v12s, v11s, v10s, v8s):
        inner = getattr(m, "_v8", m)
        inner.extract_features = lambda _h, _u, v7_overrides=None, _inn=inner: (
            _inn._last_n_min_by_id.update(n_min_shared) or (feats_v8, v7_shared)
        )

    sp_order = (
        "ncaab-spread-v8",
        "ncaab-spread-v10",
        "ncaab-spread-v11",
        "ncaab-spread-v12",
        "ncaab-spread-v13",
    )
    ml_order = (*sp_order, "ncaab-moneyline-v13")
    sp_ml_models: dict[str, Any] = {
        "ncaab-spread-v8": v8s,
        "ncaab-spread-v10": v10s,
        "ncaab-spread-v11": v11s,
        "ncaab-spread-v12": v12s,
        "ncaab-spread-v13": v13s,
        "ncaab-moneyline-v13": v13ml,
    }
    sp_ml_preds = {
        mid: {(str(p.event_id), str(p.market_type)): p for p in m.predict_spreads(full_history, upcoming)}
        for mid, m in sp_ml_models.items()
    }
    print(f"[+{time.monotonic() - t0:.1f}s] Spread & Moneyline predictions ready", flush=True)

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

    tot_order = ("ncaab-total-v6", "ncaab-total-v10", "ncaab-total-v11", "ncaab-total-v12", "ncaab-total-v13")
    tot_preds: dict[str, dict[str, Any]] = {}
    for mid, m in zip(tot_order, (v6t, v10t, v11t, v12t, v13t), strict=True):
        if mid == "ncaab-total-v6":
            by_day: dict[str, list[UpcomingGame]] = defaultdict(list)
            for u in tot_upcoming:
                by_day[_et_day_str(parse_utc(u.event_start_utc))].append(u)
            preds = []
            for day in sorted(by_day):
                g_day = by_day[day]
                min_s = min(parse_utc(u.event_start_utc) for u in g_day)
                preds.extend(m.predict_totals([g for g in full_history if g.start < min_s], g_day))
        elif mid == "ncaab-total-v13":
            preds = m.predict_totals(full_history, tot_upcoming)
        else:
            core = _core_of(m)
            core._feeds = engine._feeds
            variant = packs[bool(core.early_prior_anchor)]
            _serve_packs(core, engine, variant, slate_ids)
            preds = m.predict_totals(full_history, [u for u in tot_upcoming if str(u.event_id) in variant])
        tot_preds[mid] = {str(p.event_id): p for p in preds}
    print(f"[+{time.monotonic() - t0:.1f}s] Total predictions ready", flush=True)

    # Strictly identical non-push D1 game intersections (exclude any missing or v6-fallback game!)
    sp_same_games = [
        gc
        for gc in games
        if gc.spread_away_line is not None
        and abs(float(gc.away_score) + float(gc.spread_away_line) - float(gc.home_score)) > 1e-9
        and all((gc.event_id, "spread") in sp_ml_preds[mid] for mid in sp_order)
        and all(
            sp_ml_preds[mid][(gc.event_id, "spread")].feature_basis.get("margin_engine") != "v6"
            for mid in sp_order
        )
    ]
    ml_same_games = [
        gc
        for gc in games
        if gc.away_score != gc.home_score
        and all((gc.event_id, "moneyline") in sp_ml_preds[mid] for mid in ml_order)
        and all(
            sp_ml_preds[mid][(gc.event_id, "moneyline")].feature_basis.get("margin_engine") != "v6"
            for mid in ml_order
        )
    ]
    tot_same_games = [
        gc
        for gc in games
        if gc.total_line is not None
        and abs(float(gc.away_score + gc.home_score) - float(gc.total_line)) > 1e-9
        and all(gc.event_id in tot_preds[mid] for mid in tot_order)
        and all(tot_preds[mid][gc.event_id].model_version == mid for mid in tot_order)
    ]
    print(
        f"Strict D1 Same-Game Intersections: Spread={len(sp_same_games)}, ML={len(ml_same_games)}, Total={len(tot_same_games)}",
        flush=True,
    )

    # Aggregate strict same-game metrics
    sp_sum, _ = e12._score_spread_ml(sp_same_games, sp_ml_preds, sp_order)
    _, ml_sum_sub = e12._score_spread_ml(ml_same_games, sp_ml_preds, sp_order)
    ml_sum = dict(ml_sum_sub)
    # Dedicated ml-v13 exact same-game ML metrics
    m_sq, m_ll, m_br, m_hit, m_e5, m_e12 = [], [], [], [], [], []
    m_day_brier: dict[str, list[float]] = defaultdict(list)
    for gc in ml_same_games:
        p = sp_ml_preds["ncaab-moneyline-v13"][(gc.event_id, "moneyline")]
        hm = float(gc.home_score - gc.away_score)
        ya = 1.0 if gc.away_score > gc.home_score else 0.0
        pa, ph = float(p.probabilities["away"]), float(p.probabilities["home"])
        m_sq.append((float(p.feature_basis["expected_margin"]) - hm) ** 2)
        m_ll.append(e12._logloss(pa, ya))
        br = e12._brier(pa, ya)
        m_br.append(br)
        m_day_brier[gc.et_day].append(br)
        m_hit.append(int((pa >= ph and ya == 1.0) or (pa < ph and ya == 0.0)))
        if gc.ml_away_ask is not None and gc.ml_home_ask is not None:
            ea, eh = pa - gc.ml_away_ask, ph - gc.ml_home_ask
            side = "away" if ea >= eh else "home"
            edge = ea if side == "away" else eh
            ask_q = gc.ml_away_ask if side == "away" else gc.ml_home_ask
            won = (side == "away" and ya == 1.0) or (side == "home" and ya == 0.0)
            if edge >= 0.05:
                m_e5.append(e12._binary_pnl(won, ask_q))
            if edge >= 0.12:
                m_e12.append(e12._binary_pnl(won, ask_q))
    ml_sum["ncaab-moneyline-v13"] = {
        "n": len(m_hit),
        "hits": sum(m_hit),
        "hit": sum(m_hit) / len(m_hit),
        "rmse": math.sqrt(sum(m_sq) / len(m_sq)),
        "ll": sum(m_ll) / len(m_ll),
        "brier": sum(m_br) / len(m_br),
        "e5_n": len(m_e5),
        "e5_w": sum(1 for x in m_e5 if x > 0),
        "e5_pnl": sum(m_e5),
        "coh_n": len(m_e12),
        "coh_w": sum(1 for x in m_e12 if x > 0),
        "coh_pnl": sum(m_e12),
    }
    tot_sum = e12._score_totals(tot_same_games, tot_preds, tot_order)

    # Build pairwise disagreement matrices
    sp_ids = [g.event_id for g in sp_same_games]
    sp_ya = {
        g.event_id: (
            1.0 if float(g.away_score) + float(g.spread_away_line or 0.0) > float(g.home_score) else 0.0
        )
        for g in sp_same_games
    }
    sp_pa = {
        mid: {eid: float(sp_ml_preds[mid][(eid, "spread")].probabilities["away"]) for eid in sp_ids}
        for mid in sp_order
    }

    ml_ids = [g.event_id for g in ml_same_games]
    ml_ya = {g.event_id: (1.0 if g.away_score > g.home_score else 0.0) for g in ml_same_games}
    ml_pa = {
        mid: {eid: float(sp_ml_preds[mid][(eid, "moneyline")].probabilities["away"]) for eid in ml_ids}
        for mid in ml_order
    }

    tot_ids = [g.event_id for g in tot_same_games]
    tot_yo = {
        g.event_id: (1.0 if float(g.away_score + g.home_score) > float(g.total_line or 0.0) else 0.0)
        for g in tot_same_games
    }
    tot_po = {
        mid: {eid: float(tot_preds[mid][eid].probabilities["over"]) for eid in tot_ids} for mid in tot_order
    }

    # Build Day-by-Day breakdown tables (Spread & Total)
    def _daily_rows(
        same_games: list[Any],
        models: tuple[str, ...],
        is_total: bool,
    ) -> list[str]:
        by_d: dict[str, list[Any]] = defaultdict(list)
        for g in same_games:
            by_d[g.et_day].append(g)
        hdr = (
            "| ET Date | Games | "
            + " | ".join(f"`{m.split('-')[-1]}` (RMSE / Hit% / Ask)" for m in models)
            + " |"
        )
        sep = "| :--- | :---: | " + " | ".join(":---:" for _ in models) + " |"
        out_l = [hdr, sep]
        wins_brier: dict[str, int] = dict.fromkeys(models, 0)
        wins_rmse: dict[str, int] = dict.fromkeys(models, 0)
        for day in sorted(by_d):
            dg = by_d[day]
            row_cells = []
            day_r = {}
            day_b = {}
            for mid in models:
                sq, hits, brs, pnls = [], [], [], []
                for g in dg:
                    if is_total:
                        p = tot_preds[mid][g.event_id]
                        act = float(g.away_score + g.home_score)
                        pred = float(p.feature_basis["expected_total"])
                        y_v = 1.0 if act > float(g.total_line or 0.0) else 0.0
                        po, pu = float(p.probabilities["over"]), float(p.probabilities["under"])
                        sq.append((pred - act) ** 2)
                        brs.append(e12._brier(po, y_v))
                        hits.append(int((po >= pu and y_v == 1.0) or (po < pu and y_v == 0.0)))
                        if g.total_over_ask is not None and g.total_under_ask is not None:
                            eo, eu = po - g.total_over_ask, pu - g.total_under_ask
                            sd = "over" if eo >= eu else "under"
                            edg = eo if sd == "over" else eu
                            ak = g.total_over_ask if sd == "over" else g.total_under_ask
                            if 0.0 <= edg < 0.12:
                                pnls.append(
                                    e12._binary_pnl(
                                        (sd == "over" and y_v == 1.0) or (sd == "under" and y_v == 0.0), ak
                                    )
                                )
                    else:
                        p = sp_ml_preds[mid][(g.event_id, "spread")]
                        act = float(g.home_score - g.away_score)
                        pred = float(p.feature_basis["expected_margin"])
                        y_v = (
                            1.0
                            if float(g.away_score) + float(g.spread_away_line or 0.0) > float(g.home_score)
                            else 0.0
                        )
                        pa, ph = float(p.probabilities["away"]), float(p.probabilities["home"])
                        sq.append((pred - act) ** 2)
                        brs.append(e12._brier(pa, y_v))
                        hits.append(int((pa >= ph and y_v == 1.0) or (pa < ph and y_v == 0.0)))
                        if g.spread_away_ask is not None and g.spread_home_ask is not None:
                            ea, eh = pa - g.spread_away_ask, ph - g.spread_home_ask
                            sd = "away" if ea >= eh else "home"
                            edg = ea if sd == "away" else eh
                            ak = g.spread_away_ask if sd == "away" else g.spread_home_ask
                            if 0.035 <= edg < 0.12:
                                pnls.append(
                                    e12._binary_pnl(
                                        (sd == "away" and y_v == 1.0) or (sd == "home" and y_v == 0.0), ak
                                    )
                                )
                rm = math.sqrt(sum(sq) / len(sq))
                ht = sum(hits) / len(hits) * 100.0
                ps = sum(pnls)
                day_r[mid] = rm
                day_b[mid] = sum(brs) / len(brs)
                row_cells.append(f"{rm:.2f} / {ht:.1f}% / {ps:+.1f}u")
            best_r = min(day_r, key=day_r.__getitem__)
            best_b = min(day_b, key=day_b.__getitem__)
            wins_rmse[best_r] += 1
            wins_brier[best_b] += 1
            out_l.append(f"| {day} | {len(dg)} | " + " | ".join(row_cells) + " |")
        summary_r = " | ".join(f"`{m.split('-')[-1]}`: **{wins_rmse[m]}**" for m in models)
        summary_b = " | ".join(f"`{m.split('-')[-1]}`: **{wins_brier[m]}**" for m in models)
        out_l.append(f"\n- **Daily #1 RMSE wins ({len(by_d)} days):** {summary_r}")
        out_l.append(f"- **Daily #1 Brier wins ({len(by_d)} days):** {summary_b}")
        return out_l

    # Save game-by-game CSV across all shared models
    csv_rows: list[dict[str, Any]] = []
    for gc in games:
        row: dict[str, Any] = {
            "et_day": gc.et_day,
            "event_id": gc.event_id,
            "away_team": gc.away_team,
            "home_team": gc.home_team,
            "away_score": gc.away_score,
            "home_score": gc.home_score,
            "actual_margin_home": gc.home_score - gc.away_score,
            "actual_total": gc.away_score + gc.home_score,
            "spread_away_line": gc.spread_away_line,
            "spread_away_ask_pct": round(gc.spread_away_ask * 100, 1) if gc.spread_away_ask else None,
            "spread_home_ask_pct": round(gc.spread_home_ask * 100, 1) if gc.spread_home_ask else None,
            "total_line": gc.total_line,
            "total_over_ask_pct": round(gc.total_over_ask * 100, 1) if gc.total_over_ask else None,
            "total_under_ask_pct": round(gc.total_under_ask * 100, 1) if gc.total_under_ask else None,
        }
        for mid in sp_order:
            tag = mid.split("-")[-1]
            ps = sp_ml_preds[mid].get((gc.event_id, "spread"))
            row[f"sp_{tag}_margin"] = round(float(ps.feature_basis["expected_margin"]), 2) if ps else None
            row[f"sp_{tag}_away_pct"] = round(float(ps.probabilities["away"]) * 100, 2) if ps else None
        for mid in ml_order:
            tag = "ml_" + mid.replace("ncaab-", "").replace("spread-", "")
            pm = sp_ml_preds[mid].get((gc.event_id, "moneyline"))
            row[f"{tag}_home_pct"] = round(float(pm.probabilities["home"]) * 100, 2) if pm else None
        for mid in tot_order:
            tag = mid.split("-")[-1]
            pt = tot_preds[mid].get(gc.event_id)
            row[f"tot_{tag}_mean"] = round(float(pt.feature_basis["expected_total"]), 2) if pt else None
            row[f"tot_{tag}_over_pct"] = round(float(pt.probabilities["over"]) * 100, 2) if pt else None
        csv_rows.append(row)

    with CSV_PATH.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    lines = [
        "# NCAAB Strict Same-Game Comparison Across All Models (`2026-27`: `2026-11-02` .. `2026-12-12` ET)",
        "",
        f"- **Exact Shared Non-Push D1 Intersections (Zero Fallback Games):** Spread = **`{len(sp_same_games)}`** games, Moneyline = **`{len(ml_same_games)}`** games, Total = **`{len(tot_same_games)}`** games.",
        "- **Percentages / probabilities exclusively (zero American odds).** Real Polymarket ask P&L uses 1u risk per trade.",
        "",
        f"## 1. Spread Same-Game Summary (`N = {len(sp_same_games)}` Exact Common D1 Non-Push Games)",
        "",
        "| Model | Margin RMSE | MAE | Cover LogLoss | Cover Brier | All Hit% | `>=3.5%` Ask Trades | Paper `[3.5%, 12%)` Ask | `>=3.5%` @ `52.4%` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for mid in sp_order:
        s = sp_sum[mid]
        lines.append(
            f"| `{mid}` | {s['rmse']:.4f} | {s['mae']:.4f} | {s['ll']:.5f} | {s['brier']:.5f} | "
            f"{s['hit'] * 100:.2f}% (`{s['hits']}/{s['n_nonpush']}`) | {_fmt_pnl(s['e35_w'], s['e35_n'], s['e35_pnl'])} | "
            f"{_fmt_pnl(s['coh_w'], s['coh_n'], s['coh_pnl'])} | {_fmt_pnl(s['p524_w'], s['p524_n'], s['p524_pnl'])} |"
        )
    lines.extend(
        ["", "### Spread Pairwise Disagreement Matrix (Row Pick Win-Loss When Row & Column Disagree)", ""]
    )
    lines.extend(_pairwise_disagreements(sp_ids, sp_pa, sp_ya, sp_order, "SP"))

    lines.extend(
        [
            "",
            f"## 2. Moneyline Same-Game Summary (`N = {len(ml_same_games)}` Exact Common D1 Non-Tie Games)",
            "",
            "| Model | Raw RMSE | ML LogLoss | ML Brier | Winner Hit% | `>=5%` Ask Trades | Cohort `>=12%` Ask |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for mid in ml_order:
        s = ml_sum[mid]
        lines.append(
            f"| `{mid}` | {s['rmse']:.4f} | {s['ll']:.5f} | {s['brier']:.5f} | "
            f"{s['hit'] * 100:.2f}% (`{s['hits']}/{s['n']}`) | {_fmt_pnl(s['e5_w'], s['e5_n'], s['e5_pnl'])} | "
            f"{_fmt_pnl(s['coh_w'], s['coh_n'], s['coh_pnl'])} |"
        )
    lines.extend(
        ["", "### Moneyline Pairwise Disagreement Matrix (Row Pick Win-Loss When Row & Column Disagree)", ""]
    )
    lines.extend(_pairwise_disagreements(ml_ids, ml_pa, ml_ya, ml_order, "ML"))

    lines.extend(
        [
            "",
            f"## 3. Total Same-Game Summary (`N = {len(tot_same_games)}` Exact Common D1 Non-Push Games)",
            "",
            "| Model | Total RMSE | MAE | O/U LogLoss | O/U Brier | All Hit% | `>0%` Ask Trades | `>=2.0%` Ask Trades | Paper `[0%, 12%)` Ask |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for mid in tot_order:
        s = tot_sum[mid]
        lines.append(
            f"| `{mid}` | {s['rmse']:.4f} | {s['mae']:.4f} | {s['ll']:.5f} | {s['brier']:.5f} | "
            f"{s['hit'] * 100:.2f}% (`{s['hits']}/{s['n_nonpush']}`) | {_fmt_pnl(s['e0_w'], s['e0_n'], s['e0_pnl'])} | "
            f"{_fmt_pnl(s['e2_w'], s['e2_n'], s['e2_pnl'])} | {_fmt_pnl(s['c12_w'], s['c12_n'], s['c12_pnl'])} |"
        )
    lines.extend(
        ["", "### Total Pairwise Disagreement Matrix (Row Pick Win-Loss When Row & Column Disagree)", ""]
    )
    lines.extend(_pairwise_disagreements(tot_ids, tot_po, tot_yo, tot_order, "TOT"))

    lines.extend(
        ["", "## 4. Day-by-Day Same-Game Breakdown — Spread (`RMSE / Hit% / Paper [3.5%,12%) P&L`)", ""]
    )
    lines.extend(_daily_rows(sp_same_games, sp_order, False))

    lines.extend(
        ["", "## 5. Day-by-Day Same-Game Breakdown — Total (`RMSE / Hit% / Paper [0%,12%) P&L`)", ""]
    )
    lines.extend(_daily_rows(tot_same_games, tot_order, True))

    report = "\n".join(lines) + "\n"
    MD_PATH.write_text(report, encoding="utf-8")
    print(f"\n[+{time.monotonic() - t0:.1f}s] Saved {MD_PATH} & {CSV_PATH}", flush=True)


if __name__ == "__main__":
    main()
