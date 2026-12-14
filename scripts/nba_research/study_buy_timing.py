"""Empirical buy-timing study (`T-180m` .. `T-3m` pre-tip) on `2026-27` NBA ML & Spread.

Tests identical paired S27 games across horizons `W in (180, 90, 60, 35, 15, 9, 3)` minutes
before tipoff using exact timestamped `polymarket_snapshots.jsonl` and frozen `nba-ml-v13` /
`nba-spread-v13` / `v12_anchor` / `pm_mid` models.

All metrics use percentages (`%`) and cents (`¢`) ONLY. Fee = `0.06 * p * (1 - p)`.
"""

from __future__ import annotations

import json
import pickle
import sys
from collections import defaultdict
from datetime import timedelta
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "nba_research"))

from compare_ml_spread_daily import _agg_trades, _pm_trade, _score_ml, _score_spread

from model_prediction.domain import parse_utc

RT_ROOT = Path("E:/model-prediction-runtime")
NORM = NormalDist()
HORIZONS_MIN = (180, 90, 60, 35, 15, 9, 3)


def _norm_cdf_vec(x: np.ndarray) -> np.ndarray:
    return np.array([NORM.cdf(float(v)) for v in x], float)


def _load_snaps_by_date(dates: set[str]) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Load `(date -> market_type -> list of parsed snapshots with _obs/_tip)`."""
    out: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for d in sorted(dates):
        p = RT_ROOT / "odds" / "nba" / d / "polymarket_snapshots.jsonl"
        if not p.exists():
            continue
        by_mt: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            mt = str(r.get("market_type") or "")
            if mt not in ("moneyline", "spread"):
                continue
            try:
                obs = parse_utc(str(r["observed_at_utc"]))
                tip = parse_utc(str(r["event_start_utc"]))
            except (KeyError, TypeError, ValueError):
                continue
            if obs > tip:
                continue
            r["_obs"] = obs
            r["_tip"] = tip
            by_mt[mt].append(r)
        out[d] = by_mt
    return out


def _ml_quote_at(
    snaps: list[dict[str, Any]],
    away: str,
    home: str,
    tip: Any,
    horizon_min: int,
) -> dict[str, float] | None:
    cutoff = tip - timedelta(minutes=horizon_min)
    away_last, home_last = away.split()[-1].casefold(), home.split()[-1].casefold()
    cands = []
    for r in snaps:
        if abs((r["_tip"] - tip).total_seconds()) > 120:
            continue
        if r["_obs"] > cutoff:
            continue
        t = str(r.get("team") or "").casefold()
        title = str(r.get("event_title") or "").casefold()
        if away_last in t or home_last in t or (away_last in title and home_last in title):
            lg, sh = r.get("long") or {}, r.get("short") or {}
            if lg.get("ask") is not None and sh.get("ask") is not None:
                cands.append(r)
    if not cands:
        return None
    q = max(cands, key=lambda x: x["_obs"])
    lg, sh = q["long"], q["short"]
    long_is_away = (
        away_last in str(q.get("team") or "").casefold()
        or away_last in str(lg.get("description") or "").casefold()
    )
    ask_a = float(lg["ask"] if long_is_away else sh["ask"])
    ask_h = float(sh["ask"] if long_is_away else lg["ask"])
    bid_a = float(lg.get("bid") or ask_a if long_is_away else sh.get("bid") or ask_a)
    bid_h = float(sh.get("bid") or ask_h if long_is_away else lg.get("bid") or ask_h)
    mid_h = float(sh.get("midpoint") if long_is_away else lg.get("midpoint"))
    if not (0.01 <= ask_a <= 0.99 and 0.01 <= ask_h <= 0.99):
        return None
    return {
        "ask_h": ask_h,
        "ask_a": ask_a,
        "mid_h": mid_h,
        "ba_spread": 0.5 * ((ask_h - bid_h) + (ask_a - bid_a)),
        "vig": (ask_h + ask_a - 1.0),
    }


def _sp_quote_at(
    snaps: list[dict[str, Any]],
    away: str,
    home: str,
    tip: Any,
    horizon_min: int,
    target_home_line: float,
) -> dict[str, float] | None:
    """Select the balanced spread rung observed <= `tip - horizon_min` matching market balance."""
    cutoff = tip - timedelta(minutes=horizon_min)
    away_last, home_last = away.split()[-1].casefold(), home.split()[-1].casefold()
    latest_by_slug: dict[str, dict[str, Any]] = {}
    for r in snaps:
        if abs((r["_tip"] - tip).total_seconds()) > 120:
            continue
        if r["_obs"] > cutoff:
            continue
        t = str(r.get("team") or "").casefold()
        if away_last not in t and home_last not in t:
            continue
        if r.get("line") is None:
            continue
        lg, sh = r.get("long") or {}, r.get("short") or {}
        if lg.get("ask") is None or sh.get("ask") is None:
            continue
        slug = str(r.get("market_slug") or "")
        prev = latest_by_slug.get(slug)
        if prev is None or r["_obs"] > prev["_obs"]:
            latest_by_slug[slug] = r
    if not latest_by_slug:
        return None

    # Pick balanced rung closest to 50/50 mid (and close to anchor line)
    def _hm_line(rec: dict[str, Any]) -> float:
        ln = float(rec["line"])
        return ln if home_last in str(rec.get("team") or "").casefold() else -ln

    def _hm_mid(rec: dict[str, Any]) -> float:
        lg, sh = rec["long"], rec["short"]
        h_is_long = home_last in str(rec.get("team") or "").casefold()
        side_d = lg if h_is_long else sh
        if side_d.get("midpoint") is not None:
            return float(side_d["midpoint"])
        return 0.5

    q = min(
        latest_by_slug.values(),
        key=lambda rec: (abs(_hm_mid(rec) - 0.5), abs(_hm_line(rec) - target_home_line)),
    )
    h_is_long = home_last in str(q.get("team") or "").casefold()
    lg, sh = q["long"], q["short"]
    ask_h = float(lg["ask"] if h_is_long else sh["ask"])
    ask_a = float(sh["ask"] if h_is_long else lg["ask"])
    bid_h = float(lg.get("bid") or ask_h if h_is_long else sh.get("bid") or ask_h)
    bid_a = float(sh.get("bid") or ask_a if h_is_long else lg.get("bid") or ask_a)
    mid_h = float(_hm_mid(q))
    line_home = _hm_line(q)
    return {
        "line_home": line_home,
        "thresh_home": -line_home,
        "ask_h": ask_h,
        "ask_a": ask_a,
        "mid_h": mid_h,
        "ba_spread": 0.5 * ((ask_h - bid_h) + (ask_a - bid_a)),
        "vig": (ask_h + ask_a - 1.0),
    }


def main() -> None:
    ml_games, _ = _score_ml()
    sp_games, _ = _score_spread()

    # Load raw cached dicts for tip UTCs & v13 exact components
    ml_cache = pickle.loads((REPO / "outputs" / "nba" / "ml_v13" / "dataset_cache.pkl").read_bytes())
    sp_cache = pickle.loads((REPO / "outputs" / "nba" / "spread_v13" / "dataset_cache.pkl").read_bytes())
    ml_raw = {str(r["event_id"]): r for r in ml_cache["rows"] if r["date"] >= "2026-10-20"}
    sp_raw = {str(r["event_id"]): r for r in sp_cache["rows"] if r["date"] >= "2026-10-20"}

    dates = {g["date"] for g in ml_games} | {g["date"] for g in sp_games}
    snaps = _load_snaps_by_date(dates)

    # 1. Paired ML timing across all horizons where all 7 exist
    ml_paired_quotes: list[tuple[dict[str, Any], dict[int, dict[str, float]]]] = []
    for g in ml_games:
        raw = ml_raw.get(str(g["event_id"]))
        if raw is None:
            continue
        tip = parse_utc(str(raw["start_utc"]))
        day_snaps = snaps.get(g["date"], {}).get("moneyline", [])
        hm_map = {}
        ok = True
        for h in HORIZONS_MIN:
            q = _ml_quote_at(day_snaps, g["away"], g["home"], tip, h)
            if q is None:
                ok = False
                break
            hm_map[h] = q
        if ok:
            ml_paired_quotes.append((g, hm_map))

    # 2. Paired Spread timing across all horizons (also check rung stability vs closing T-3m!)
    sp_art = json.loads(
        (REPO / "config" / "models" / "research" / "nba-spread-v13.json").read_text(encoding="utf-8")
    )
    sp_preds = json.loads(
        (REPO / "outputs" / "nba" / "spread_v13" / "s27_model_preds.json").read_text(encoding="utf-8")
    )
    sp_paired_quotes: list[tuple[dict[str, Any], dict[str, Any], dict[int, dict[str, float]]]] = []
    for g in sp_games:
        eid = str(g["event_id"])
        raw = sp_raw.get(eid)
        if raw is None or eid not in sp_preds:
            continue
        tip = parse_utc(str(raw["start_utc"]))
        day_snaps = snaps.get(g["date"], {}).get("spread", [])
        hm_map = {}
        ok = True
        for h in HORIZONS_MIN:
            q = _sp_quote_at(day_snaps, g["away"], g["home"], tip, h, g["line_home"])
            if q is None or abs(float(raw["margin"]) - q["thresh_home"]) < 1e-6:
                ok = False
                break
            hm_map[h] = q
        if ok:
            sp_paired_quotes.append((g, raw, hm_map))

    def _expit(z: float) -> float:
        z = max(-50.0, min(50.0, z))
        return 1.0 / (1.0 + np.exp(-z))

    def _score_v13_at_line(raw: dict[str, Any], pred: dict[str, Any], thresh_home: float) -> float:
        p6_cfg = sp_art["pure_margin_6"]
        pf_cfg = sp_art["pure_margin_full"]
        ats_cfg = sp_art["ats_models"]
        x6 = np.array([float(raw["pure"][k]) for k in p6_cfg["features"]], float)
        m6 = float(
            ((x6 - np.array(p6_cfg["scaler_mean"])) / np.array(p6_cfg["scaler_scale"]))
            @ np.array(p6_cfg["coef"])
            + float(p6_cfg["intercept"])
        )
        xF = np.array([float(raw["pure"][k]) for k in pf_cfg["features"]], float)
        mF = float(
            ((xF - np.array(pf_cfg["scaler_mean"])) / np.array(pf_cfg["scaler_scale"]))
            @ np.array(pf_cfg["coef"])
            + float(pf_cfg["intercept"])
        )
        ortho_names = ats_cfg["features"][11:]
        xats = np.array(
            [
                m6 - thresh_home,
                mF - thresh_home,
                float(pred["p_blend_margin"]) - thresh_home,
                float(raw["pure"]["m_v10"]) - thresh_home,
                float(raw["pure"]["m_c9"]) - thresh_home,
                float(raw["pure"]["m_c10"]) - thresh_home,
                float(raw["pure"]["m_90"]) - thresh_home,
                float(raw["pure"]["m_exavail"]) - thresh_home,
                float(raw["pure"]["warm_elo_mid_logit"]) * 6.5 - thresh_home,
                abs(thresh_home),
                1.0 if raw.get("is_playoff") else 0.0,
                *[float(raw["pure"][k]) for k in ortho_names],
            ],
            float,
        )
        xz = (xats - np.array(ats_cfg["scaler_mean"])) / np.array(ats_cfg["scaler_scale"])
        sig = float(pred["sig_dyn"])
        res_pred = float(
            xz @ np.array(ats_cfg["res_ridge"]["coef"]) + float(ats_cfg["res_ridge"]["intercept"])
        )
        p_cls = _expit(
            float(xz @ np.array(ats_cfg["l2_c02"]["coef"]) + float(ats_cfg["l2_c02"]["intercept"]))
        )
        p_r6 = NORM.cdf((m6 - thresh_home) / sig)
        p_res = NORM.cdf(res_pred / sig)
        ew = sp_art["ensemble_weights"]
        return (
            float(ew["p_ridge_6_dyn"]) * p_r6
            + float(ew["ats_res_ridge"]) * p_res
            + float(ew["ats_l2_c02"]) * p_cls
        )

    lines = [
        "# NBA Buy-Timing Study (`T-180m` → `T-3m` Before Tipoff, `2026-27` Paired Games)",
        "",
        "Percentages (`%`) and cents (`¢`) ONLY. All paired evaluations hold the **exact same game set** fixed across every horizon so time differences are 100% causal to quote timing.",
        "",
        f"## 1. Moneyline Buy Timing (`nba-ml-v13`, identical paired `n={len(ml_paired_quotes)}` games)",
        "",
        "| Horizon Before Tip | Avg Bid-Ask | PM Mid Brier | Auto-Buyer `[1.5%,25%)` Fav (`n` / W-L / Net / ROI) | Best-EV (2-sided `raw>=1.5%`) (`n` / Net / ROI) | All-Fav Maj (`n` / Net / ROI) | Avg Entry Ask vs Close Ask |",
        "|---|---:|---:|---|---|---|---|",
    ]
    for h in HORIZONS_MIN:
        ba = np.mean([hm[h]["ba_spread"] for _, hm in ml_paired_quotes])
        brier = np.mean([(hm[h]["mid_h"] - g["y"]) ** 2 for g, hm in ml_paired_quotes])
        ask_diff = np.mean(
            [
                (hm[h]["ask_h"] if g["probs"]["nba-ml-v13"] >= 0.5 else hm[h]["ask_a"])
                - (hm[3]["ask_h"] if g["probs"]["nba-ml-v13"] >= 0.5 else hm[3]["ask_a"])
                for g, hm in ml_paired_quotes
            ]
        )
        ab_sub, ev_sub, maj_sub = [], [], []
        for g, hm in ml_paired_quotes:
            q = hm[h]
            p = g["probs"]["nba-ml-v13"]
            mt = _pm_trade(p, q["ask_h"], q["ask_a"], g["y"], mode="maj")
            et = _pm_trade(p, q["ask_h"], q["ask_a"], g["y"], mode="ev")
            maj_sub.append(mt)
            if 0.015 <= mt["raw_edge"] < 0.25:
                ab_sub.append(mt)
            if et["raw_edge"] >= 0.015:
                ev_sub.append(et)
        a_ab, a_ev, a_mj = _agg_trades(ab_sub), _agg_trades(ev_sub), _agg_trades(maj_sub)
        lines.append(
            f"| **`T-{h}m`** | {ba * 100:.2f}¢ | {brier:.4f} "
            f"| {a_ab['n']} / {a_ab['w']}-{a_ab['l']} ({a_ab['wp'] * 100:.1f}%) / **{a_ab['net']:+.2f}U ({a_ab['roi'] * 100:+.1f}%)** "
            f"| {a_ev['n']} / **{a_ev['net']:+.2f}U ({a_ev['roi'] * 100:+.1f}%)** "
            f"| {a_mj['n']} / {a_mj['net']:+.2f}U ({a_mj['roi'] * 100:+.1f}%) "
            f"| {ask_diff * 100:+.2f}¢ |"
        )

    lines += [
        "",
        f"## 2. Spread Buy Timing (`nba-spread-v13` & Market, identical paired `n={len(sp_paired_quotes)}` non-push games)",
        "",
        "| Horizon Before Tip | Avg Bid-Ask | `pm_mid` ATS% / Brier | Same Rung as `T-3m`? | **`v13` All (`[-25%,25%)`) (`n` / ATS% / Net / ROI)** | **`v13` `raw>=0%` (`n` / ATS% / Net / ROI)** |",
        "|---|---:|---|---:|---|---|",
    ]
    for h in HORIZONS_MIN:
        ba = np.mean([hm[h]["ba_spread"] for _, _, hm in sp_paired_quotes])
        same_rung = np.mean(
            [abs(hm[h]["line_home"] - hm[3]["line_home"]) < 1e-6 for _, _, hm in sp_paired_quotes]
        )
        pm_ok = []
        pm_br = []
        maj_all, raw0 = [], []
        for g, raw, hm in sp_paired_quotes:
            q = hm[h]
            eid = str(g["event_id"])
            yh = 1.0 if float(raw["margin"]) > q["thresh_home"] else 0.0
            pm_ok.append(1.0 if (q["mid_h"] >= 0.5) == (yh > 0.5) else 0.0)
            pm_br.append((q["mid_h"] - yh) ** 2)
            p13 = _score_v13_at_line(raw, sp_preds[eid], q["thresh_home"])
            mt = _pm_trade(p13, q["ask_h"], q["ask_a"], yh, mode="maj")
            maj_all.append(mt)
            if mt["raw_edge"] >= 0.0:
                raw0.append(mt)
        a_m, a_r0 = _agg_trades(maj_all), _agg_trades(raw0)
        lines.append(
            f"| **`T-{h}m`** | {ba * 100:.2f}¢ | {np.mean(pm_ok) * 100:.1f}% / {np.mean(pm_br):.4f} | {same_rung * 100:.1f}% "
            f"| {a_m['n']} / {a_m['wp'] * 100:.1f}% / **{a_m['net']:+.2f}U ({a_m['roi'] * 100:+.1f}%)** "
            f"| {a_r0['n']} / {a_r0['wp'] * 100:.1f}% / **{a_r0['net']:+.2f}U ({a_r0['roi'] * 100:+.1f}%)** |"
        )

    out_md = REPO / "outputs" / "nba" / "BUY_TIMING_STUDY.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved {out_md}")


if __name__ == "__main__":
    main()
