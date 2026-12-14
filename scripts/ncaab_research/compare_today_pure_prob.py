"""Same-game comparison on a single slate (default 2026-12-13 ET) using PURE EVENT PROBABILITY ONLY.

Selection rule: strictly pick the >50% side for every event (zero edge-chasing of <50% sides).
Compares every served model plus Stage-1 market-free probabilities (`v13-raw`) across:
- Spread:    ncaab-spread-v8, v10, v11, v12, v13, v13-raw (Stage 1 market-free)
- Moneyline: ncaab-spread-v8, v10, v11, v12, v13, ncaab-moneyline-v13
- Total:     ncaab-total-v6,  v10, v11, v12, v13, v13-raw (Stage 1 market-free)

Outputs `TODAY_<date>_PURE_PROB_COMPARISON.md` and `today_<date>_pure_prob.csv` (percentages only).
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
for _p in (REPO / "src", REPO / "scripts" / "ncaab_research"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import compare_today_all_models as cta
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
from model_prediction.models.ncaab_spread_v8 import NCAABSpreadModelV8
from model_prediction.models.ncaab_spread_v9 import cover_probabilities
from model_prediction.models.ncaab_spread_v10 import V10_SPREAD_ARTIFACT_PATH, NCAABSpreadModelV10
from model_prediction.models.ncaab_spread_v11 import V11_SPREAD_ARTIFACT_PATH, NCAABSpreadModelV11
from model_prediction.models.ncaab_spread_v12 import V12_SPREAD_ARTIFACT_PATH, NCAABSpreadModelV12
from model_prediction.models.ncaab_spread_v13 import V13_SPREAD_ARTIFACT_PATH, NCAABSpreadModelV13
from model_prediction.models.ncaab_total_v6 import ARTIFACT_PATH as V6_TOTAL_ARTIFACT_PATH
from model_prediction.models.ncaab_total_v6 import NCAABTotalModelV6
from model_prediction.models.ncaab_total_v9 import over_under_probs
from model_prediction.models.ncaab_total_v10 import V10_TOTAL_ARTIFACT_PATH, NCAABTotalModelV10
from model_prediction.models.ncaab_total_v11 import V11_TOTAL_ARTIFACT_PATH, NCAABTotalModelV11
from model_prediction.models.ncaab_total_v12 import V12_TOTAL_ARTIFACT_PATH, NCAABTotalModelV12
from model_prediction.models.ncaab_total_v13 import V13_TOTAL_ARTIFACT_PATH, NCAABTotalModelV13
from model_prediction.runtime_paths import RuntimePaths


def _short_tag(mid: str) -> str:
    if mid == "ncaab-moneyline-v13":
        return "ml-v13"
    return mid.removeprefix("ncaab-spread-").removeprefix("ncaab-total-")


def _score_pure_market(
    ids: list[str],
    prob_pos: dict[str, dict[str, float]],
    pred_val: dict[str, dict[str, float]],
    y_pos: dict[str, float],
    actual_val: dict[str, float],
    ask_pos: dict[str, float | None],
    ask_neg: dict[str, float | None],
    order: tuple[str, ...],
    tiers: tuple[float, ...],
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for mid in order:
        sq, ll, br, hits = [], [], [], []
        all_ask_pnl: list[float] = []
        pos_ask_pnl: list[float] = []
        tier_stats: dict[float, tuple[int, int, int, int, float]] = {}

        side_probs: list[float] = []
        side_wins: list[int] = []
        side_asks: list[float | None] = []

        for eid in ids:
            p_pos = float(prob_pos[mid][eid])
            y = float(y_pos[eid])
            sq.append((float(pred_val[mid][eid]) - float(actual_val[eid])) ** 2)
            ll.append(e12._logloss(p_pos, y))
            br.append(e12._brier(p_pos, y))

            pick_pos = p_pos >= 0.50
            p_side = p_pos if pick_pos else 1.0 - p_pos
            won = int((pick_pos and y == 1.0) or (not pick_pos and y == 0.0))
            ak = ask_pos[eid] if pick_pos else ask_neg[eid]

            hits.append(won)
            side_probs.append(p_side)
            side_wins.append(won)
            side_asks.append(ak)

            if ak is not None:
                pnl = e12._binary_pnl(bool(won), ak)
                all_ask_pnl.append(pnl)
                if p_side > ak:
                    pos_ask_pnl.append(pnl)

        for thr in tiers:
            tw = tn = tw_a = tn_a = 0
            tpnl = 0.0
            for ps, w, ak in zip(side_probs, side_wins, side_asks, strict=True):
                if ps >= thr:
                    tn += 1
                    tw += w
                    if ak is not None and ps > ak:
                        tn_a += 1
                        pnl = e12._binary_pnl(bool(w), ak)
                        tpnl += pnl
                        if pnl > 0:
                            tw_a += 1
            tier_stats[thr] = (tw, tn, tw_a, tn_a, tpnl)

        n = len(ids)
        out[mid] = {
            "n": n,
            "rmse": math.sqrt(sum(sq) / n) if n else 0.0,
            "ll": sum(ll) / n if n else 0.0,
            "brier": sum(br) / n if n else 0.0,
            "hits": sum(hits),
            "hit": sum(hits) / n if n else 0.0,
            "mean_conf": sum(side_probs) / n if n else 0.5,
            "all_ask_w": sum(1 for x in all_ask_pnl if x > 0),
            "all_ask_n": len(all_ask_pnl),
            "all_ask_pnl": sum(all_ask_pnl),
            "pos_ask_w": sum(1 for x in pos_ask_pnl if x > 0),
            "pos_ask_n": len(pos_ask_pnl),
            "pos_ask_pnl": sum(pos_ask_pnl),
            "tiers": tier_stats,
        }
    return out


def _fmt_wl(w: int, n: int) -> str:
    return "0-0" if n == 0 else f"`{w}-{n - w}` ({w / n * 100:.1f}%)"


def _pairwise_pure(
    ids: list[str],
    prob_pos: dict[str, dict[str, float]],
    y_pos: dict[str, float],
    order: tuple[str, ...],
    lbl: str,
) -> list[str]:
    lines: list[str] = []
    hdr = "| Row \\ Col | " + " | ".join(f"`{_short_tag(m)}`" for m in order) + " |"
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
                p1 = prob_pos[m1][eid] >= 0.50
                p2 = prob_pos[m2][eid] >= 0.50
                if p1 != p2:
                    n_dis += 1
                    if (p1 and y_pos[eid] == 1.0) or (not p1 and y_pos[eid] == 0.0):
                        w1 += 1
            cells.append("`0-0`" if n_dis == 0 else f"`{w1}-{n_dis - w1}` ({w1 / n_dis * 100:.1f}%)")
        lines.append(f"| `{m1}` ({lbl}) | " + " | ".join(cells) + " |")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Today NCAAB comparison using Pure Event Probability (>50% side only)."
    )
    parser.add_argument("--date", default="2026-12-13", help="ET date YYYY-MM-DD (default: 2026-12-13)")
    args = parser.parse_args()
    day_str = str(args.date)
    day_tag = day_str.replace("-", "_")

    t0 = time.monotonic()
    cta.OUT_DIR.mkdir(parents=True, exist_ok=True)
    rt = RuntimePaths.resolve().runtime_root

    games, unsettled = cta._load_day_games(day_str, rt / "ledgers" / "ledgers.db", rt / "odds" / "ncaab")
    store = FeatureStore(PROJECT_ROOT / "data")
    next_day = (date.fromisoformat(day_str) + timedelta(days=1)).isoformat()
    start_bound = parse_utc(cta._et_day_utc_bounds(day_str)[0])
    full_history = [g for g in store.games_before("ncaab", next_day) if g.start < start_bound]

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

    v7_ov = e12._compute_day_causal_v7(v13s._v8._v7_serving, full_history, upcoming)
    feats_ext, v7_shared, n_min_shared = extract_v13_spread_addon(
        v13s._v8, full_history, upcoming, v7_overrides=v7_ov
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

    sp_base_order = (
        "ncaab-spread-v8",
        "ncaab-spread-v10",
        "ncaab-spread-v11",
        "ncaab-spread-v12",
        "ncaab-spread-v13",
    )
    sp_order = (*sp_base_order, "ncaab-spread-v13-raw")
    ml_order = (*sp_base_order, "ncaab-moneyline-v13")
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

    tot_base_order = (
        "ncaab-total-v6",
        "ncaab-total-v10",
        "ncaab-total-v11",
        "ncaab-total-v12",
        "ncaab-total-v13",
    )
    tot_order = (*tot_base_order, "ncaab-total-v13-raw")
    tot_preds: dict[str, dict[str, Any]] = {}
    for mid, m in zip(tot_base_order, (v6t, v10t, v11t, v12t, v13t), strict=True):
        if mid in ("ncaab-total-v6", "ncaab-total-v13"):
            preds = m.predict_totals(full_history, tot_upcoming)
        else:
            core = _core_of(m)
            core._feeds = engine._feeds
            variant = packs[bool(core.early_prior_anchor)]
            _serve_packs(core, engine, variant, slate_ids)
            preds = m.predict_totals(full_history, [u for u in tot_upcoming if str(u.event_id) in variant])
        tot_preds[mid] = {str(p.event_id): p for p in preds}

    sp_same = [
        gc
        for gc in games
        if gc.spread_away_line is not None
        and abs(float(gc.away_score) + float(gc.spread_away_line) - float(gc.home_score)) > 1e-9
        and all((gc.event_id, "spread") in sp_ml_preds[mid] for mid in sp_base_order)
        and all(
            sp_ml_preds[mid][(gc.event_id, "spread")].feature_basis.get("margin_engine") != "v6"
            for mid in sp_base_order
        )
    ]
    ml_same = [
        gc
        for gc in games
        if gc.away_score != gc.home_score
        and all((gc.event_id, "moneyline") in sp_ml_preds[mid] for mid in ml_order)
        and all(
            sp_ml_preds[mid][(gc.event_id, "moneyline")].feature_basis.get("margin_engine") != "v6"
            for mid in ml_order
        )
    ]
    tot_same = [
        gc
        for gc in games
        if gc.total_line is not None
        and abs(float(gc.away_score + gc.home_score) - float(gc.total_line)) > 1e-9
        and all(gc.event_id in tot_preds[mid] for mid in tot_base_order)
        and all(tot_preds[mid][gc.event_id].model_version == mid for mid in tot_base_order)
    ]

    # Build probability & expectation maps (including v13 Stage-1 market-free raw)
    sp_ids = [g.event_id for g in sp_same]
    sp_prob: dict[str, dict[str, float]] = {m: {} for m in sp_order}
    sp_val: dict[str, dict[str, float]] = {m: {} for m in sp_order}
    sp_y = {
        g.event_id: (
            1.0 if float(g.away_score) + float(g.spread_away_line or 0.0) > float(g.home_score) else 0.0
        )
        for g in sp_same
    }
    sp_act = {g.event_id: float(g.home_score - g.away_score) for g in sp_same}
    sp_ak_pos = {g.event_id: g.spread_away_ask for g in sp_same}
    sp_ak_neg = {g.event_id: g.spread_home_ask for g in sp_same}

    for g in sp_same:
        for mid in sp_base_order:
            p = sp_ml_preds[mid][(g.event_id, "spread")]
            sp_prob[mid][g.event_id] = float(p.probabilities["away"])
            sp_val[mid][g.event_id] = float(p.feature_basis["expected_margin"])
        p13 = sp_ml_preds["ncaab-spread-v13"][(g.event_id, "spread")]
        raw_m = float(p13.feature_basis["raw_model_margin"])
        v7_sc = max(float(v7_shared[g.event_id].scale), 3.0)
        free_sc = max(v13s._free_scale_mult * v7_sc, 3.0)
        h_cov, a_cov, _ = cover_probabilities(raw_m, free_sc, float(g.spread_away_line), v13s._df)
        sp_prob["ncaab-spread-v13-raw"][g.event_id] = a_cov / max(a_cov + h_cov, 1e-12)
        sp_val["ncaab-spread-v13-raw"][g.event_id] = raw_m

    ml_ids = [g.event_id for g in ml_same]
    ml_prob: dict[str, dict[str, float]] = {m: {} for m in ml_order}
    ml_val: dict[str, dict[str, float]] = {m: {} for m in ml_order}
    ml_y = {g.event_id: (1.0 if g.away_score > g.home_score else 0.0) for g in ml_same}
    ml_act = {g.event_id: float(g.home_score - g.away_score) for g in ml_same}
    ml_ak_pos = {g.event_id: g.ml_away_ask for g in ml_same}
    ml_ak_neg = {g.event_id: g.ml_home_ask for g in ml_same}
    for g in ml_same:
        for mid in ml_order:
            p = sp_ml_preds[mid][(g.event_id, "moneyline")]
            ml_prob[mid][g.event_id] = float(p.probabilities["away"])
            ml_val[mid][g.event_id] = float(p.feature_basis["expected_margin"])

    tot_ids = [g.event_id for g in tot_same]
    tot_prob: dict[str, dict[str, float]] = {m: {} for m in tot_order}
    tot_val: dict[str, dict[str, float]] = {m: {} for m in tot_order}
    tot_y = {
        g.event_id: (1.0 if float(g.away_score + g.home_score) > float(g.total_line or 0.0) else 0.0)
        for g in tot_same
    }
    tot_act = {g.event_id: float(g.away_score + g.home_score) for g in tot_same}
    tot_ak_pos = {g.event_id: g.total_over_ask for g in tot_same}
    tot_ak_neg = {g.event_id: g.total_under_ask for g in tot_same}
    for g in tot_same:
        for mid in tot_base_order:
            p = tot_preds[mid][g.event_id]
            tot_prob[mid][g.event_id] = float(p.probabilities["over"])
            tot_val[mid][g.event_id] = float(p.feature_basis["expected_total"])
        p13t = tot_preds["ncaab-total-v13"][g.event_id]
        raw_t = float(p13t.feature_basis["raw_model_total"])
        vol_mult = float(p13t.feature_basis["vol_multiplier"])
        free_sc_t = max(v13t._free_scale * vol_mult, 6.0)
        ov, un, _ = over_under_probs(raw_t, free_sc_t, float(g.total_line), df=v13t._df)
        tot_prob["ncaab-total-v13-raw"][g.event_id] = ov / max(ov + un, 1e-12)
        tot_val["ncaab-total-v13-raw"][g.event_id] = raw_t

    sp_tiers = (0.51, 0.52, 0.53, 0.55)
    ml_tiers = (0.55, 0.60, 0.65, 0.70, 0.80)
    tot_tiers = (0.51, 0.52, 0.53, 0.55)

    sp_sum = _score_pure_market(
        sp_ids, sp_prob, sp_val, sp_y, sp_act, sp_ak_pos, sp_ak_neg, sp_order, sp_tiers
    )
    ml_sum = _score_pure_market(
        ml_ids, ml_prob, ml_val, ml_y, ml_act, ml_ak_pos, ml_ak_neg, ml_order, ml_tiers
    )
    tot_sum = _score_pure_market(
        tot_ids, tot_prob, tot_val, tot_y, tot_act, tot_ak_pos, tot_ak_neg, tot_order, tot_tiers
    )

    md_path = cta.OUT_DIR / f"TODAY_{day_tag}_PURE_PROB_COMPARISON.md"
    csv_path = cta.OUT_DIR / f"today_{day_tag}_pure_prob.csv"

    csv_rows: list[dict[str, Any]] = []
    for gc in games:
        eid = gc.event_id
        row: dict[str, Any] = {
            "et_day": gc.et_day,
            "event_id": eid,
            "away_team": gc.away_team,
            "home_team": gc.home_team,
            "away_score": gc.away_score,
            "home_score": gc.home_score,
            "spread_away_line": gc.spread_away_line,
            "total_line": gc.total_line,
        }
        if eid in sp_y:
            for mid in sp_order:
                t = _short_tag(mid)
                pa = sp_prob[mid][eid]
                pk = "AWAY" if pa >= 0.50 else "HOME"
                ps = pa if pa >= 0.50 else 1.0 - pa
                row[f"sp_{t}_pick"] = pk
                row[f"sp_{t}_prob_pct"] = round(ps * 100, 2)
                row[f"sp_{t}_won"] = int(
                    (pk == "AWAY" and sp_y[eid] == 1.0) or (pk == "HOME" and sp_y[eid] == 0.0)
                )
        if eid in ml_y:
            for mid in ml_order:
                t = _short_tag(mid)
                pa = ml_prob[mid][eid]
                pk = "AWAY" if pa >= 0.50 else "HOME"
                ps = pa if pa >= 0.50 else 1.0 - pa
                row[f"ml_{t}_pick"] = pk
                row[f"ml_{t}_prob_pct"] = round(ps * 100, 2)
                row[f"ml_{t}_won"] = int(
                    (pk == "AWAY" and ml_y[eid] == 1.0) or (pk == "HOME" and ml_y[eid] == 0.0)
                )
        if eid in tot_y:
            for mid in tot_order:
                t = _short_tag(mid)
                po = tot_prob[mid][eid]
                pk = "OVER" if po >= 0.50 else "UNDER"
                ps = po if po >= 0.50 else 1.0 - po
                row[f"tot_{t}_pick"] = pk
                row[f"tot_{t}_prob_pct"] = round(ps * 100, 2)
                row[f"tot_{t}_won"] = int(
                    (pk == "OVER" and tot_y[eid] == 1.0) or (pk == "UNDER" and tot_y[eid] == 0.0)
                )
        csv_rows.append(row)

    if csv_rows:
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
            w.writeheader()
            w.writerows(csv_rows)

    lines = [
        f"# NCAAB Today's Pure Event Probability Comparison (`{day_str}` ET — Strictly `>50%` Side Only, Zero Edge-Chasing)",
        "",
        f"- **Completed Games Matched on `{day_str}` ET:** `{len(games)}` (unresolved: `{len(unsettled)}`).",
        f"- **Strict Same-Game Intersections:** Spread = **`{len(sp_same)}`**, Moneyline = **`{len(ml_same)}`**, Total = **`{len(tot_same)}`**.",
        "- **Selection Rule:** On every game, each model strictly picks its **`>50%` event side** (`max(P_side) > 50%`). **Zero `<50%` cheap-ask flips.** Ask columns show real Polymarket ask P&L **only on that `>50%` side** (`All >50%` vs `>50% & ask < P_side`). Percentages only.",
        "",
        f"## 1. Spread Pure `>50%` Event Probability (`N = {len(sp_same)}` Games)",
        "",
        "| Model | RMSE | LogLoss | Brier | Avg Conf | All `>50%` Hit% | All `>50%` Ask | `>50% & ask<P` | `>=51%` | `>=52%` | `>=53%` | `>=55%` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for mid in sp_order:
        s = sp_sum[mid]
        ts = s["tiers"]
        lines.append(
            f"| `{mid}` | {s['rmse']:.4f} | {s['ll']:.5f} | {s['brier']:.5f} | {s['mean_conf'] * 100:.1f}% | "
            f"{s['hit'] * 100:.2f}% (`{s['hits']}/{s['n']}`) | {cta._fmt_pnl(s['all_ask_w'], s['all_ask_n'], s['all_ask_pnl'])} | "
            f"{cta._fmt_pnl(s['pos_ask_w'], s['pos_ask_n'], s['pos_ask_pnl'])} | "
            + " | ".join(_fmt_wl(ts[t][0], ts[t][1]) for t in sp_tiers)
            + " |"
        )
    lines.extend(["", "### Spread Pure `>50%` Pairwise Disagreements", ""])
    lines.extend(_pairwise_pure(sp_ids, sp_prob, sp_y, sp_order, "SP"))

    lines.extend(
        [
            "",
            f"## 2. Moneyline Pure `>50%` Event Probability (`N = {len(ml_same)}` Games; `24` Polymarket Quoted)",
            "",
            "| Model | Raw RMSE | LogLoss | Brier | Avg Conf | All `>50%` Hit% | All `>50%` Ask | `>50% & ask<P` | `>=55%` | `>=60%` | `>=65%` | `>=70%` | `>=80%` |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for mid in ml_order:
        s = ml_sum[mid]
        ts = s["tiers"]
        lines.append(
            f"| `{mid}` | {s['rmse']:.4f} | {s['ll']:.5f} | {s['brier']:.5f} | {s['mean_conf'] * 100:.1f}% | "
            f"{s['hit'] * 100:.2f}% (`{s['hits']}/{s['n']}`) | {cta._fmt_pnl(s['all_ask_w'], s['all_ask_n'], s['all_ask_pnl'])} | "
            f"{cta._fmt_pnl(s['pos_ask_w'], s['pos_ask_n'], s['pos_ask_pnl'])} | "
            + " | ".join(_fmt_wl(ts[t][0], ts[t][1]) for t in ml_tiers)
            + " |"
        )
    lines.extend(["", "### Moneyline Pure `>50%` Pairwise Disagreements", ""])
    lines.extend(_pairwise_pure(ml_ids, ml_prob, ml_y, ml_order, "ML"))

    lines.extend(
        [
            "",
            f"## 3. Total Pure `>50%` Event Probability (`N = {len(tot_same)}` Games)",
            "",
            "| Model | RMSE | LogLoss | Brier | Avg Conf | All `>50%` Hit% | All `>50%` Ask | `>50% & ask<P` | `>=51%` | `>=52%` | `>=53%` | `>=55%` |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for mid in tot_order:
        s = tot_sum[mid]
        ts = s["tiers"]
        lines.append(
            f"| `{mid}` | {s['rmse']:.4f} | {s['ll']:.5f} | {s['brier']:.5f} | {s['mean_conf'] * 100:.1f}% | "
            f"{s['hit'] * 100:.2f}% (`{s['hits']}/{s['n']}`) | {cta._fmt_pnl(s['all_ask_w'], s['all_ask_n'], s['all_ask_pnl'])} | "
            f"{cta._fmt_pnl(s['pos_ask_w'], s['pos_ask_n'], s['pos_ask_pnl'])} | "
            + " | ".join(_fmt_wl(ts[t][0], ts[t][1]) for t in tot_tiers)
            + " |"
        )
    lines.extend(["", "### Total Pure `>50%` Pairwise Disagreements", ""])
    lines.extend(_pairwise_pure(tot_ids, tot_prob, tot_y, tot_order, "TOT"))

    # Game-by-game tables strictly showing >50% side pick + pure prob + ask on that >50% side
    lines.extend(
        [
            "",
            f"## 4. Game-by-Game Pure `>50%` Picks — Spread (`N = {len(sp_same)}`)",
            "",
            "| Matchup (Away @ Home) | Score | Line | Actual | Ask (A/H) | "
            + " | ".join(f"`{_short_tag(m)}`" for m in sp_order)
            + " |",
            "| :--- | :---: | :---: | :---: | :---: | " + " | ".join("---" for _ in sp_order) + " |",
        ]
    )
    for gc in sp_same:
        eid = gc.event_id
        act_s = "A" if sp_y[eid] == 1.0 else "H"
        aks = (
            f"{gc.spread_away_ask * 100:.0f}%/{gc.spread_home_ask * 100:.0f}%"
            if gc.spread_away_ask and gc.spread_home_ask
            else "—"
        )
        cells = []
        for mid in sp_order:
            pa = sp_prob[mid][eid]
            pk = "A" if pa >= 0.50 else "H"
            ps = (pa if pk == "A" else 1.0 - pa) * 100.0
            ak = gc.spread_away_ask if pk == "A" else gc.spread_home_ask
            won = pk == act_s
            ak_tag = "" if ak is None else (" [ask<P]" if ps / 100.0 > ak else " [ask>=P]")
            cells.append(f"{pk} {ps:.1f}% {'W' if won else 'L'}{ak_tag}")
        lines.append(
            f"| {gc.away_team} @ {gc.home_team} | `{gc.away_score}-{gc.home_score}` | `{gc.spread_away_line:+.1f}` | **{act_s}** | {aks} | "
            + " | ".join(cells)
            + " |"
        )

    lines.extend(
        [
            "",
            f"## 5. Game-by-Game Pure `>50%` Picks — Moneyline (`N = {len(ml_same)}`)",
            "",
            "| Matchup (Away @ Home) | Score | Winner | Ask (A/H) | "
            + " | ".join(f"`{_short_tag(m)}`" for m in ml_order)
            + " |",
            "| :--- | :---: | :---: | :---: | " + " | ".join("---" for _ in ml_order) + " |",
        ]
    )
    for gc in ml_same:
        eid = gc.event_id
        act_s = "A" if ml_y[eid] == 1.0 else "H"
        aks = (
            f"{gc.ml_away_ask * 100:.0f}%/{gc.ml_home_ask * 100:.0f}%"
            if gc.ml_away_ask and gc.ml_home_ask
            else "—"
        )
        cells = []
        for mid in ml_order:
            pa = ml_prob[mid][eid]
            pk = "A" if pa >= 0.50 else "H"
            ps = (pa if pk == "A" else 1.0 - pa) * 100.0
            ak = gc.ml_away_ask if pk == "A" else gc.ml_home_ask
            won = pk == act_s
            ak_tag = "" if ak is None else (" [ask<P]" if ps / 100.0 > ak else " [ask>=P]")
            cells.append(f"{pk} {ps:.1f}% {'W' if won else 'L'}{ak_tag}")
        lines.append(
            f"| {gc.away_team} @ {gc.home_team} | `{gc.away_score}-{gc.home_score}` | **{act_s}** | {aks} | "
            + " | ".join(cells)
            + " |"
        )

    lines.extend(
        [
            "",
            f"## 6. Game-by-Game Pure `>50%` Picks — Total (`N = {len(tot_same)}`)",
            "",
            "| Matchup (Away @ Home) | Total (Line) | Actual | Ask (O/U) | "
            + " | ".join(f"`{_short_tag(m)}`" for m in tot_order)
            + " |",
            "| :--- | :---: | :---: | :---: | " + " | ".join("---" for _ in tot_order) + " |",
        ]
    )
    for gc in tot_same:
        eid = gc.event_id
        act_s = "O" if tot_y[eid] == 1.0 else "U"
        aks = (
            f"{gc.total_over_ask * 100:.0f}%/{gc.total_under_ask * 100:.0f}%"
            if gc.total_over_ask and gc.total_under_ask
            else "—"
        )
        cells = []
        for mid in tot_order:
            po = tot_prob[mid][eid]
            pk = "O" if po >= 0.50 else "U"
            ps = (po if pk == "O" else 1.0 - po) * 100.0
            ak = gc.total_over_ask if pk == "O" else gc.total_under_ask
            won = pk == act_s
            ak_tag = "" if ak is None else (" [ask<P]" if ps / 100.0 > ak else " [ask>=P]")
            cells.append(f"{pk} {ps:.1f}% {'W' if won else 'L'}{ak_tag}")
        lines.append(
            f"| {gc.away_team} @ {gc.home_team} | `{gc.away_score + gc.home_score}` (`{gc.total_line:.1f}`) | **{act_s}** | {aks} | "
            + " | ".join(cells)
            + " |"
        )

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[+{time.monotonic() - t0:.1f}s] Saved {md_path} & {csv_path}", flush=True)


if __name__ == "__main__":
    main()
