"""Deep Totals & Spread Market-Beating Breakthrough Experiment (Strictly PIT, Val-only tuning).

Adds strictly from historical `box_games.jsonl` + runtime `_capture_boxes`:
  1. Exact OT flag & OT-normalized score (`actual_reg = (pts+opp) * (240 / avg_team_min)`),
     so OT games (+20..40 pts) never inflate EWM scoring/pace features!
  2. Shooting-luck regression sums (`ts_hot_hand_sum`, `fg3_hot_hand_sum`) + fast-vs-slow pace surge (`pace_hot_sum`).
  3. Schedule density (`games_last_5d_sum`, `road_streak_sum`).
  4. Tests calibration slope + OT correction + BlindspotRes strictly Train -> Val -> Holdout26 -> S27!

Percentages and probability cents ONLY.
"""

from __future__ import annotations

import pickle
import sys
from collections import defaultdict, deque
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "nba_research"))

from pure_v14.run_pure_v14_v15_study import (
    HOLDOUT_START,
    S27_START,
    TOTAL_LINEUP_SUMS,
    TOTAL_ORTHO_BASE,
    VAL_START,
    _cdf_vec,
    _load_open_close_2025_26,
    _mat_dict,
    _prob_metrics,
)
from pure_v14.test_market_beaters import _eval_s27_window_summary, _load_hist_closes

from model_prediction.features.nba_player_ratings import STAT_KEYS, load_box_games
from model_prediction.nba_v10_forward import _capture_boxes, _game_box, _schedule_after_holdout

CACHE_PATH = REPO / "outputs" / "nba" / "pure_v14" / "unified_cache.pkl"
BOX_PATH = REPO / "data" / "research" / "nba_v10" / "player" / "box_games.jsonl"
RUNTIME_ROOT = Path("E:/model-prediction-runtime")
_IDX = {k: i for i, k in enumerate(STAT_KEYS)}


def _extract_ot_and_luck_features() -> dict[str, dict[str, float]]:
    box_hist = load_box_games(BOX_PATH)
    sched_post = _schedule_after_holdout(REPO / "data", "2026-12-13")
    boxes_post = _capture_boxes(REPO / "data", RUNTIME_ROOT / "research" / "nba_v10_forward", sched_post)
    all_games = list(box_hist) + [_game_box(row, boxes_post.get(row["event_id"])) for row in sched_post]
    all_games.sort(key=lambda g: (g.date, g.start_utc, g.event_id))

    # PIT trackers per team
    d_fast = 0.5 ** (1.0 / 8.0)
    d_slow = 0.5 ** (1.0 / 24.0)
    w_f: dict[str, float] = defaultdict(float)
    w_s: dict[str, float] = defaultdict(float)
    ts_f: dict[str, float] = defaultdict(float)
    ts_s: dict[str, float] = defaultdict(float)
    fg3_f: dict[str, float] = defaultdict(float)
    fg3_s: dict[str, float] = defaultdict(float)
    reg_tot_f: dict[str, float] = defaultdict(float)
    raw_tot_f: dict[str, float] = defaultdict(float)
    poss_f: dict[str, float] = defaultdict(float)
    poss_s: dict[str, float] = defaultdict(float)
    ot_rate_s: dict[str, float] = defaultdict(float)
    recent_dates: dict[str, deque[date]] = defaultdict(lambda: deque(maxlen=6))

    by_day: dict[str, list[Any]] = defaultdict(list)
    for g in all_games:
        if g.date < "2026-12-13":
            by_day[g.date].append(g)

    out: dict[str, dict[str, float]] = {}
    for day in sorted(by_day):
        today_d = date.fromisoformat(day)
        dgames = by_day[day]
        for g in dgames:
            eid = str(g.event_id)
            hid, aid = g.home_id, g.away_id

            def _get(tid: str, td: date = today_d) -> tuple[float, float, float, float, float, float]:
                wf = w_f[tid]
                ws = w_s[tid]
                if wf < 0.5 or ws < 0.5:
                    return 0.57, 0.57, 0.13, 0.13, 0.0, 0.0
                ts_hot = (ts_f[tid] / wf) - (ts_s[tid] / ws)
                fg3_hot = (fg3_f[tid] / wf) - (fg3_s[tid] / ws)
                pace_hot = (poss_f[tid] / wf) - (poss_s[tid] / ws)
                ot_inf = (raw_tot_f[tid] - reg_tot_f[tid]) / wf
                ot_r = ot_rate_s[tid] / ws
                g5 = float(sum(1 for d in recent_dates[tid] if (td - d).days <= 5))
                return ts_hot, fg3_hot, pace_hot, ot_inf, ot_r, g5

            ht = _get(hid)
            at = _get(aid)
            out[eid] = {
                "ts_hot_hand_sum": float(ht[0] + at[0]),
                "fg3_hot_hand_sum": float(ht[1] + at[1]),
                "pace_hot_sum": float(ht[2] + at[2]),
                "ot_infl_sum": float(ht[3] + at[3]),
                "ot_rate_sum": float(ht[4] + at[4]),
                "g5d_sum": float(ht[5] + at[5]),
                "g5d_diff": float(ht[5] - at[5]),
            }

        for g in dgames:
            poss = g.possessions()
            if poss is None or poss <= 50.0 or not g.players:
                continue
            gdate = date.fromisoformat(g.date)
            tot_raw = float(g.home_score + g.away_score)

            for tid, is_h in ((g.home_id, True), (g.away_id, False)):
                pls = g.side(is_h)
                t_min = sum(float(p.minutes) for p in pls)
                ot_mult = (240.0 / t_min) if t_min > 244.0 else 1.0
                is_ot = 1.0 if t_min > 246.0 else 0.0
                tot_reg = tot_raw * ot_mult
                poss_reg = poss * ot_mult

                pts_t = sum(float(p.stats[_IDX["pts"]]) for p in pls)
                fg3_t = sum(float(p.stats[_IDX["fg3m"]]) for p in pls)
                fga_t = max(1.0, sum(float(p.stats[_IDX["fga"]]) for p in pls))
                fta_t = sum(float(p.stats[_IDX["fta"]]) for p in pls)
                ts_t = pts_t / (2.0 * (fga_t + 0.44 * fta_t))
                fg3_r = fg3_t / fga_t

                w_f[tid] = d_fast * w_f[tid] + 1.0
                w_s[tid] = d_slow * w_s[tid] + 1.0
                ts_f[tid] = d_fast * ts_f[tid] + ts_t
                ts_s[tid] = d_slow * ts_s[tid] + ts_t
                fg3_f[tid] = d_fast * fg3_f[tid] + fg3_r
                fg3_s[tid] = d_slow * fg3_s[tid] + fg3_r
                reg_tot_f[tid] = d_fast * reg_tot_f[tid] + tot_reg
                raw_tot_f[tid] = d_fast * raw_tot_f[tid] + tot_raw
                poss_f[tid] = d_fast * poss_f[tid] + poss_reg
                poss_s[tid] = d_slow * poss_s[tid] + poss_reg
                ot_rate_s[tid] = d_slow * ot_rate_s[tid] + is_ot
                recent_dates[tid].append(gdate)
    return out


def main() -> None:
    rows = pickle.loads(CACHE_PATH.read_bytes())["rows"]
    hist_cl = _load_hist_closes()
    oc_2526 = _load_open_close_2025_26()
    extra = _extract_ot_and_luck_features()

    valid = [r for r in rows if r.get("tot_pure") is not None]
    for r in valid:
        ex = extra.get(str(r["event_id"])) or {
            "ts_hot_hand_sum": 0.0,
            "fg3_hot_hand_sum": 0.0,
            "pace_hot_sum": 0.0,
            "ot_infl_sum": 0.0,
            "ot_rate_sum": 0.0,
            "g5d_sum": 0.0,
            "g5d_diff": 0.0,
        }
        r["tot_pure"]["feats"].update(ex)

    NEW_KEYS = (
        "ts_hot_hand_sum",
        "fg3_hot_hand_sum",
        "pace_hot_sum",
        "ot_infl_sum",
        "ot_rate_sum",
        "g5d_sum",
    )
    tr = [r for r in valid if r["date"] < VAL_START]
    va = [r for r in valid if VAL_START <= r["date"] < HOLDOUT_START]
    h26 = [r for r in valid if HOLDOUT_START <= r["date"] < S27_START]
    s27 = [r for r in valid if r["date"] >= S27_START and r.get("pm_tot_mkt") is not None]

    y_tr = np.array([float(r["actual_total"]) for r in tr], float)
    y_va = np.array([float(r["actual_total"]) for r in va], float)
    y_h26 = np.array([float(r["actual_total"]) for r in h26], float)
    b_tr = np.array([float(r["tot_pure"]["base_4layer"]) for r in tr], float)
    b_va = np.array([float(r["tot_pure"]["base_4layer"]) for r in va], float)
    b_h26 = np.array([float(r["tot_pure"]["base_4layer"]) for r in h26], float)
    b_s27 = np.array([float(r["tot_pure"]["base_4layer"]) for r in s27], float)

    FEATS_ALL = TOTAL_ORTHO_BASE + TOTAL_LINEUP_SUMS + NEW_KEYS
    X_tr, X_va, X_h26, X_s27 = (_mat_dict(rs, "tot_pure", FEATS_ALL) for rs in (tr, va, h26, s27))

    tscv = TimeSeriesSplit(n_splits=5)
    sc = StandardScaler().fit(X_tr)
    r_all = RidgeCV(alphas=(200.0, 800.0, 2500.0, 8000.0), cv=tscv).fit(sc.transform(X_tr), y_tr - b_tr)
    hg_all = HistGradientBoostingRegressor(
        max_depth=3,
        learning_rate=0.03,
        max_iter=110,
        min_samples_leaf=75,
        l2_regularization=40.0,
        random_state=42,
    ).fit(X_tr, y_tr - b_tr)
    xg_all = XGBRegressor(
        n_estimators=140,
        max_depth=3,
        learning_rate=0.03,
        min_child_weight=55,
        subsample=0.80,
        colsample_bytree=0.75,
        reg_lambda=40.0,
        reg_alpha=5.0,
        random_state=42,
        n_jobs=2,
    ).fit(X_tr, y_tr - b_tr)

    mu_va = (
        b_va
        + 0.45 * hg_all.predict(X_va)
        + 0.45 * xg_all.predict(X_va)
        + 0.10 * r_all.predict(sc.transform(X_va))
    )
    mu_h26 = (
        b_h26
        + 0.45 * hg_all.predict(X_h26)
        + 0.45 * xg_all.predict(X_h26)
        + 0.10 * r_all.predict(sc.transform(X_h26))
    )
    mu_s27 = (
        b_s27
        + 0.45 * hg_all.predict(X_s27)
        + 0.45 * xg_all.predict(X_s27)
        + 0.10 * r_all.predict(sc.transform(X_s27))
    )

    # Check bias & slope of pure total vs actual total!
    lg_va = np.array([float(r["tot_pure"]["feats"]["lg_tot_45"]) for r in va], float)
    lg_h26 = np.array([float(r["tot_pure"]["feats"]["lg_tot_45"]) for r in h26], float)
    lg_s27 = np.array([float(r["tot_pure"]["feats"]["lg_tot_45"]) for r in s27], float)
    print(
        f"RMSE mu_all: Val={np.sqrt(np.mean((mu_va - y_va) ** 2)):.3f} Bias={np.mean(mu_va - y_va):+.2f} | H26={np.sqrt(np.mean((mu_h26 - y_h26) ** 2)):.3f} | S27 RMSE={np.sqrt(np.mean((mu_s27 - np.array([r['actual_total'] for r in s27])) ** 2)):.3f} Bias={np.mean(mu_s27 - np.array([r['actual_total'] for r in s27])):+.2f}"
    )

    # Train Target-(b) on (y_total - close_total) including NEW_KEYS!
    tr_cl = [
        i
        for i, r in enumerate(tr)
        if str(r["event_id"]) in hist_cl and "close_total" in hist_cl[str(r["event_id"])]
    ]
    y_res_cl = np.array([y_tr[i] - hist_cl[str(tr[i]["event_id"])]["close_total"] for i in tr_cl], float)

    # Check correlations on Train and Val with (actual_total - close_total) and vs Vegas Close!
    def _ct(r: dict[str, Any]) -> float | None:
        eid = str(r["event_id"])
        return (
            hist_cl[eid].get("close_total")
            if eid in hist_cl
            else (oc_2526[eid].get("close_total") if eid in oc_2526 else None)
        )

    va_i = [i for i, r in enumerate(va) if _ct(r) is not None]
    h26_i = [i for i, r in enumerate(h26) if _ct(r) is not None]
    va_cl = np.array([float(_ct(va[i])) for i in va_i], float)
    h26_cl = np.array([float(_ct(h26[i])) for i in h26_i], float)
    res_va_cl = y_va[va_i] - va_cl
    res_h26_cl = y_h26[h26_i] - h26_cl

    print("\n=== CORRELATION WITH (ACTUAL_TOTAL - CLOSE_TOTAL) IN TRAIN vs VAL (Pure features) ===")
    for k in (
        NEW_KEYS
        + TOTAL_LINEUP_SUMS
        + ("shoot_3_collision", "p_abs_margin", "pace_diff_f", "fatigue_total", "inj_delta")
    ):
        v_tr = np.array([float(tr[i]["tot_pure"]["feats"][k]) for i in tr_cl], float)
        v_va = np.array([float(va[i]["tot_pure"]["feats"][k]) for i in va_i], float)
        c_tr = float(np.corrcoef(v_tr, y_res_cl)[0, 1]) if np.std(v_tr) > 1e-9 else 0.0
        c_va = float(np.corrcoef(v_va, res_va_cl)[0, 1]) if np.std(v_va) > 1e-9 else 0.0
        print(f"  {k:26s} | Train r={c_tr:+.4f} | Val r={c_va:+.4f}")

    # Test pure Market-Residual over (NEW_KEYS + compact blindspots) + shrinkage on `mu - lg`
    sc_b = StandardScaler().fit(X_tr[tr_cl])
    r_b = RidgeCV(alphas=(500.0, 2000.0, 6000.0, 15000.0, 40000.0), cv=tscv).fit(
        sc_b.transform(X_tr[tr_cl]), y_res_cl
    )
    rb_va, rb_h26, rb_s27 = (
        r_b.predict(sc_b.transform(X_va)),
        r_b.predict(sc_b.transform(X_h26)),
        r_b.predict(sc_b.transform(X_s27)),
    )

    print("\n=== S27 TOTALS CHECK (n=280) ===")
    L_s = np.array([float(r["pm_tot_mkt"]["line"]) for r in s27], float)
    # Check slope of (mu - lg)
    for label, m_va_p, m_h_p, m_s_p in [
        ("mu_all (sig=19.5)", mu_va, mu_h26, mu_s27),
        ("mu_all + 2*r_b (sig=19.5)", mu_va + 2 * rb_va, mu_h26 + 2 * rb_h26, mu_s27 + 2 * rb_s27),
        (
            "0.85*(mu_all-lg)+lg (sig=19)",
            lg_va + 0.85 * (mu_va - lg_va),
            lg_h26 + 0.85 * (mu_h26 - lg_h26),
            lg_s27 + 0.85 * (mu_s27 - lg_s27),
        ),
        (
            "0.75*(mu_all-lg)+lg+2rb",
            lg_va + 0.75 * (mu_va - lg_va) + 2 * rb_va,
            lg_h26 + 0.75 * (mu_h26 - lg_h26) + 2 * rb_h26,
            lg_s27 + 0.75 * (mu_s27 - lg_s27) + 2 * rb_s27,
        ),
        ("Close + r_b (ORAC-L)", va_cl + rb_va[va_i], h26_cl + rb_h26[h26_i], L_s + rb_s27),
    ]:
        if len(m_va_p) == len(va):
            ov_v = _prob_metrics((res_va_cl > 0).astype(float), _cdf_vec((m_va_p[va_i] - va_cl) / 19.5))
            ov_h = _prob_metrics((res_h26_cl > 0).astype(float), _cdf_vec((m_h_p[h26_i] - h26_cl) / 19.5))
        else:
            ov_v = _prob_metrics((res_va_cl > 0).astype(float), _cdf_vec((m_va_p - va_cl) / 19.5))
            ov_h = _prob_metrics((res_h26_cl > 0).astype(float), _cdf_vec((m_h_p - h26_cl) / 19.5))
        ps = _cdf_vec((m_s_p - L_s) / 19.5)
        print(
            f"  {label:28s} | Val {ov_v['acc'] * 100:5.2f}% | H26 {ov_h['acc'] * 100:5.2f}% | S27: {_eval_s27_window_summary(s27, ps, is_spread=False)}"
        )


if __name__ == "__main__":
    main()
