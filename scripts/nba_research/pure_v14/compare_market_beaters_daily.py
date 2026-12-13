"""Paired Day-by-Day & Game-by-Game Comparison: Spread v14 / v14-0L vs v13 vs v12, & Total v15-Blind vs v14.

All models trained strictly < 2025-11-03 on identical settled S27 games (`n=308` Spread, `n=280` Totals).
Percentages and probability cents ONLY — never American odds.
"""

from __future__ import annotations

import pickle
import sys
from collections import defaultdict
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

from pure_v14.compare_day_by_day import _game_outcome
from pure_v14.run_pure_v14_v15_study import (
    PURE_CORE_6,
    S27_START,
    SPREAD_FULL_FEATS,
    TOTAL_LINEUP_SUMS,
    TOTAL_ORTHO_BASE,
    VAL_START,
    _cdf_vec,
    _mat_dict,
)
from pure_v14.test_market_beaters import (
    SPREAD_BLINDSPOT_FEATS,
    TOTAL_BLINDSPOT_FEATS,
    _load_hist_closes,
)

from model_prediction.models.nba_spread_v13 import load_spread_v13_artifacts, score_spread_v13_home

CACHE_PATH = REPO / "outputs" / "nba" / "pure_v14" / "unified_cache.pkl"
OUT_MD = REPO / "outputs" / "nba" / "pure_v14" / "MARKET_BEATERS_DAY_BY_DAY.md"


def _spread_models(
    rows: list[dict[str, Any]], hist_cl: dict[str, dict[str, float]]
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    tr = [r for r in rows if r["date"] < VAL_START]
    s27 = sorted(
        [r for r in rows if r["date"] >= S27_START and r.get("spread_mkt") is not None],
        key=lambda r: (r["date"], str(r.get("start_utc") or ""), str(r["event_id"])),
    )
    y_tr = np.array([float(r["margin"]) for r in tr], float)
    X6_tr, X6_s = (_mat_dict(rs, "pure", PURE_CORE_6) for rs in (tr, s27))
    XF_tr, XF_s = (_mat_dict(rs, "pure", SPREAD_FULL_FEATS) for rs in (tr, s27))
    XB_tr, XB_s = (_mat_dict(rs, "pure", SPREAD_BLINDSPOT_FEATS) for rs in (tr, s27))

    tscv = TimeSeriesSplit(n_splits=5)
    sc6 = StandardScaler().fit(X6_tr)
    r6 = RidgeCV(alphas=(50.0, 200.0, 800.0, 3000.0)).fit(sc6.transform(X6_tr), y_tr)
    scF = StandardScaler().fit(XF_tr)
    rF = RidgeCV(alphas=(400.0, 1200.0, 3000.0, 8000.0, 15000.0), cv=tscv).fit(scF.transform(XF_tr), y_tr)
    b_tr = r6.predict(sc6.transform(X6_tr))
    hg = HistGradientBoostingRegressor(
        max_depth=2,
        learning_rate=0.02,
        max_iter=80,
        min_samples_leaf=140,
        l2_regularization=80.0,
        random_state=20261212,
    ).fit(XF_tr, y_tr - b_tr)
    xg = XGBRegressor(
        n_estimators=100,
        max_depth=2,
        learning_rate=0.02,
        min_child_weight=120,
        subsample=0.75,
        colsample_bytree=0.70,
        reg_lambda=80.0,
        reg_alpha=15.0,
        random_state=20261212,
        n_jobs=2,
    ).fit(XF_tr, y_tr - b_tr)

    tr_sp = [
        i
        for i, r in enumerate(tr)
        if r["date"] >= "2021-10-19"
        and str(r["event_id"]) in hist_cl
        and "close_thresh_home" in hist_cl[str(r["event_id"])]
    ]
    y_sp_res = np.array(
        [y_tr[i] - hist_cl[str(tr[i]["event_id"])]["close_thresh_home"] for i in tr_sp], float
    )
    sc_sb = StandardScaler().fit(XB_tr[tr_sp])
    mod_sb = RidgeCV(alphas=(500.0, 2000.0, 6000.0, 15000.0, 40000.0), cv=tscv).fit(
        sc_sb.transform(XB_tr[tr_sp]), y_sp_res
    )

    oof_r6 = np.zeros(len(tr))
    oof_mask = np.zeros(len(tr), dtype=bool)
    for ti, vi in tscv.split(X6_tr):
        oof_mask[vi] = True
        s6 = StandardScaler().fit(X6_tr[ti])
        oof_r6[vi] = (
            RidgeCV(alphas=(50.0, 200.0, 800.0, 3000.0))
            .fit(s6.transform(X6_tr[ti]), y_tr[ti])
            .predict(s6.transform(X6_tr[vi]))
        )
    tr_oof = [r for i, r in enumerate(tr) if oof_mask[i]]

    def _sf(rs: list[dict[str, Any]], m: np.ndarray) -> np.ndarray:
        return np.array(
            [
                [
                    abs(float(m[i])),
                    max(0.0, abs(float(m[i])) - 8.0),
                    float(r["pure"]["pace_mean_f"]),
                    float(r["pure"]["u_sum"]),
                    float(r["pure"]["b2b_h"]) + float(r["pure"]["b2b_a"]),
                    float(r["pure"]["repl_sum"]),
                ]
                for i, r in enumerate(rs)
            ],
            float,
        )

    sc_s = StandardScaler().fit(_sf(tr_oof, oof_r6[oof_mask]))
    mod_s = RidgeCV(alphas=(50.0, 200.0, 800.0, 2000.0)).fit(
        sc_s.transform(_sf(tr_oof, oof_r6[oof_mask])),
        np.log(np.maximum(1.0, np.abs(y_tr[oof_mask] - oof_r6[oof_mask]))),
    )
    k_s = float(np.std(y_tr[oof_mask] - oof_r6[oof_mask], ddof=1)) / float(
        np.mean(np.exp(mod_s.predict(sc_s.transform(_sf(tr_oof, oof_r6[oof_mask])))))
    )

    p6_s = r6.predict(sc6.transform(X6_s))
    pF_s = rF.predict(scF.transform(XF_s))
    pb_s = 0.40 * p6_s + 0.30 * pF_s + 0.30 * 0.5 * ((p6_s + hg.predict(XF_s)) + (p6_s + xg.predict(XF_s)))
    pmix_s = 0.50 * p6_s + 0.50 * pb_s
    sbr_s = mod_sb.predict(sc_sb.transform(XB_s))
    sig_s = np.clip(
        1.08 * k_s * np.exp(np.clip(mod_s.predict(sc_s.transform(_sf(s27, pmix_s))), -3.0, 3.0)), 11.5, 18.0
    )

    _, eng_v13 = load_spread_v13_artifacts(REPO)
    L_s = np.array([float(r["spread_mkt"]["threshold_home_margin"]) for r in s27], float)
    anch_s = np.array([float(r["spread_mkt"]["anchor_margin"]) for r in s27], float)
    v13_s = np.array(
        [
            score_spread_v13_home(eng_v13, r["pure"], float(L_s[i]), is_playoff=bool(r.get("is_playoff")))[
                "p_home"
            ]
            for i, r in enumerate(s27)
        ],
        float,
    )

    p_0l_1 = _cdf_vec(
        ((pmix_s + sbr_s) - L_s)
        / np.clip(
            1.08 * k_s * np.exp(np.clip(mod_s.predict(sc_s.transform(_sf(s27, pmix_s + sbr_s))), -3.0, 3.0)),
            11.5,
            18.0,
        )
    )
    p_0l_2 = _cdf_vec(((pmix_s + 2.0 * sbr_s) - L_s) / sig_s)
    return s27, {
        "v12_anchor": _cdf_vec((anch_s - L_s) / 13.792),
        "v13_champ": v13_s,
        "v14_0L_pure": p_0l_1,
        "v14_ens": 0.5 * v13_s + 0.5 * p_0l_2,
    }


def _total_models(
    rows: list[dict[str, Any]], hist_cl: dict[str, dict[str, float]]
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    valid = [r for r in rows if r.get("tot_pure") is not None]
    tr = [r for r in valid if r["date"] < VAL_START]
    s27 = sorted(
        [r for r in valid if r["date"] >= S27_START and r.get("pm_tot_mkt") is not None],
        key=lambda r: (r["date"], str(r.get("start_utc") or ""), str(r["event_id"])),
    )
    FEATS_LU = TOTAL_ORTHO_BASE + TOTAL_LINEUP_SUMS
    y_tr = np.array([float(r["actual_total"]) for r in tr], float)
    b_tr = np.array([float(r["tot_pure"]["base_4layer"]) for r in tr], float)
    b_s27 = np.array([float(r["tot_pure"]["base_4layer"]) for r in s27], float)
    XOL_tr, XOL_s27 = (_mat_dict(rs, "tot_pure", FEATS_LU) for rs in (tr, s27))
    XB_tr, XB_s27 = (_mat_dict(rs, "tot_pure", TOTAL_BLINDSPOT_FEATS) for rs in (tr, s27))

    tscv = TimeSeriesSplit(n_splits=5)
    sc_ol = StandardScaler().fit(XOL_tr)
    r_ol = RidgeCV(alphas=(200.0, 800.0, 2500.0, 8000.0), cv=tscv).fit(sc_ol.transform(XOL_tr), y_tr - b_tr)
    hg_ol = HistGradientBoostingRegressor(
        max_depth=3,
        learning_rate=0.03,
        max_iter=110,
        min_samples_leaf=75,
        l2_regularization=40.0,
        random_state=42,
    ).fit(XOL_tr, y_tr - b_tr)
    xg_ol = XGBRegressor(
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
    ).fit(XOL_tr, y_tr - b_tr)

    tr_cl = [
        i
        for i, r in enumerate(tr)
        if str(r["event_id"]) in hist_cl and "close_total" in hist_cl[str(r["event_id"])]
    ]
    y_res_cl = np.array([y_tr[i] - hist_cl[str(tr[i]["event_id"])]["close_total"] for i in tr_cl], float)
    sc_tb = StandardScaler().fit(XB_tr[tr_cl])
    mod_tb_ridge = RidgeCV(alphas=(500.0, 2000.0, 6000.0, 15000.0, 40000.0), cv=tscv).fit(
        sc_tb.transform(XB_tr[tr_cl]), y_res_cl
    )
    mod_tb_xg = XGBRegressor(
        n_estimators=80,
        max_depth=2,
        learning_rate=0.02,
        min_child_weight=120,
        subsample=0.75,
        colsample_bytree=0.7,
        reg_lambda=100.0,
        reg_alpha=20.0,
        random_state=42,
        n_jobs=2,
    ).fit(XB_tr[tr_cl], y_res_cl)

    mu_v15 = (
        b_s27
        + 0.45 * hg_ol.predict(XOL_s27)
        + 0.45 * xg_ol.predict(XOL_s27)
        + 0.10 * r_ol.predict(sc_ol.transform(XOL_s27))
    )
    tb = 0.6 * mod_tb_ridge.predict(sc_tb.transform(XB_s27)) + 0.4 * mod_tb_xg.predict(XB_s27)

    L_s = np.array([float(r["pm_tot_mkt"]["line"]) for r in s27], float)
    anch_s = np.array(
        [float((r.get("espn_tot_27") or {}).get("anchor_total") or L_s[i]) for i, r in enumerate(s27)], float
    )
    return s27, {
        "total_v14_anchor": _cdf_vec((anch_s - L_s) / 18.27),
        "v15_pure": _cdf_vec((mu_v15 - L_s) / 19.5),
        "v15_blind": _cdf_vec(((mu_v15 + tb) - L_s) / 19.5),
    }


def _day_agg(
    rs: list[dict[str, Any]], mods: dict[str, np.ndarray], is_spread: bool
) -> dict[str, dict[str, Any]]:
    by_day: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for i, r in enumerate(rs):
        by_day[r["date"]].append((i, r))
    out: dict[str, dict[str, Any]] = {}
    for d in sorted(by_day):
        items = by_day[d]
        rec: dict[str, Any] = {"n": len(items), "models": {}}
        for nm, probs in mods.items():
            mw = ml = gw = gl = g2w = g2l = 0
            mnet = gnet = g2net = 0.0
            for i, r in items:
                if is_spread:
                    yl = 1.0 if float(r["margin"]) > float(r["spread_mkt"]["threshold_home_margin"]) else 0.0
                    g = _game_outcome(
                        float(probs[i]),
                        float(r["spread_mkt"]["ask_home"]),
                        float(r["spread_mkt"]["ask_away"]),
                        yl,
                        ("H", "A"),
                    )
                else:
                    L = float(r["pm_tot_mkt"]["line"])
                    act = float(r["actual_total"])
                    yl = 1.0 if abs(act - L) > 1e-9 and act > L else (0.0 if abs(act - L) > 1e-9 else None)
                    g = _game_outcome(
                        float(probs[i]),
                        float(r["pm_tot_mkt"]["ask_over"]),
                        float(r["pm_tot_mkt"]["ask_under"]),
                        yl,
                        ("O", "U"),
                    )
                if g["win"] is None:
                    continue
                mw += int(g["win"])
                ml += int(not g["win"])
                mnet += g["pnl"]
                if g["edge"] >= 0.0:
                    gw += int(g["win"])
                    gl += int(not g["win"])
                    gnet += g["pnl"]
                if g["edge"] >= 0.02:
                    g2w += int(g["win"])
                    g2l += int(not g["win"])
                    g2net += g["pnl"]
            rec["models"][nm] = {"maj": (mw, ml, mnet), "g0": (gw, gl, gnet), "g2": (g2w, g2l, g2net)}
        out[d] = rec
    return out


def main() -> None:
    rows = pickle.loads(CACHE_PATH.read_bytes())["rows"]
    hist_cl = _load_hist_closes()
    sp_rows, sp_mods = _spread_models(rows, hist_cl)
    tot_rows, tot_mods = _total_models(rows, hist_cl)

    sp_days = _day_agg(sp_rows, sp_mods, True)
    tot_days = _day_agg(tot_rows, tot_mods, False)

    def _tot_sum(days: dict[str, dict[str, Any]], key: str) -> tuple[str, str, str]:
        mw = sum(v["models"][key]["maj"][0] for v in days.values())
        ml = sum(v["models"][key]["maj"][1] for v in days.values())
        mn = sum(v["models"][key]["maj"][2] for v in days.values())
        gw = sum(v["models"][key]["g0"][0] for v in days.values())
        gl = sum(v["models"][key]["g0"][1] for v in days.values())
        gn = sum(v["models"][key]["g0"][2] for v in days.values())
        g2w = sum(v["models"][key]["g2"][0] for v in days.values())
        g2l = sum(v["models"][key]["g2"][1] for v in days.values())
        g2n = sum(v["models"][key]["g2"][2] for v in days.values())
        return (
            f"{mw}-{ml} ({mw / max(1, mw + ml) * 100:.2f}%) {mn:+.2f}U",
            f"{gw}-{gl} ({gw / max(1, gw + gl) * 100:.2f}%) {gn:+.2f}U",
            f"{g2w}-{g2l} ({g2w / max(1, g2w + g2l) * 100:.2f}%) {g2n:+.2f}U",
        )

    lines: list[str] = [
        "# NBA Spread `v14` & Total `v15-Blindspot` Day-by-Day Paired Comparison (`2026-10-21 .. 2026-12-11`)",
        "",
        "Identical settled games per date (`n=308` Spread, `n=280` Totals). Percentages and cents ONLY.",
        "",
        "## 1. Summary Totals (Full S27)",
        "",
        "| Market & Model | MajAll 100% | Edge `>= 0%` | Edge `>= 2%` |",
        "| --- | --- | --- | --- |",
    ]
    for nm in ("v12_anchor", "v13_champ", "v14_0L_pure", "v14_ens"):
        a, b, c = _tot_sum(sp_days, nm)
        lines.append(f"| Spread `{nm}` | {a} | {b} | {c} |")
    for nm in ("total_v14_anchor", "v15_pure", "v15_blind"):
        a, b, c = _tot_sum(tot_days, nm)
        lines.append(f"| Total `{nm}` | {a} | {b} | {c} |")

    def _fcell(m: dict[str, Any], k: str) -> str:
        w, l, net = m[k]["maj"]
        gw, gl, gnet = m[k]["g0"]
        return f"{w}-{l} ({net:+.2f}U) / {gw}-{gl} ({gnet:+.2f}U)"

    lines.extend(
        [
            "",
            "## 2. Spread Day-by-Day (`v12_anchor` vs `v13_champ` vs `v14_0L_pure` vs **`v14_ens`**)",
            "",
            "| Date | g | `v12_anchor` Maj / G0 | `v13_champ` Maj / G0 | `v14_0L_pure` Maj / G0 | **`v14_ens`** Maj / G0 | Cum G0 (v13 / **v14_ens**) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    c13 = c14 = 0.0
    for d, rec in sp_days.items():
        m = rec["models"]
        c13 += m["v13_champ"]["g0"][2]
        c14 += m["v14_ens"]["g0"][2]
        lines.append(
            f"| {d} | {rec['n']} | {_fcell(m, 'v12_anchor')} | {_fcell(m, 'v13_champ')} | {_fcell(m, 'v14_0L_pure')} | **{_fcell(m, 'v14_ens')}** | {c13:+.1f} / **{c14:+.1f}U** |"
        )

    lines.extend(
        [
            "",
            "## 3. Totals Day-by-Day (`total_v14_anchor` vs `v15_pure` vs **`v15_blind`**)",
            "",
            "| Date | g | `total_v14_anchor` Maj / G0 | `v15_pure` Maj / G0 | **`v15_blind`** Maj / G0 | Cum Maj (v14_anch / **v15_blind**) |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    ta = tb = 0.0
    for d, rec in tot_days.items():
        m = rec["models"]
        ta += m["total_v14_anchor"]["maj"][2]
        tb += m["v15_blind"]["maj"][2]
        lines.append(
            f"| {d} | {rec['n']} | {_fcell(m, 'total_v14_anchor')} | {_fcell(m, 'v15_pure')} | **{_fcell(m, 'v15_blind')}** | {ta:+.1f} / **{tb:+.1f}U** |"
        )

    lines.extend(
        [
            "",
            "## 4. Game-by-Game Log — Spread (`2026-10-21 .. 2026-12-11`)",
            "",
            "| Date | Matchup | Score | Line (H) | Cover | `v13_champ` | `v14_0L_pure` | **`v14_ens`** |",
            "| --- | --- | ---: | ---: | --- | --- | --- | --- |",
        ]
    )
    for i, r in enumerate(sp_rows):
        sm = r["spread_mkt"]
        L = float(sm["threshold_home_margin"])
        act = float(r["margin"])
        yl = 1.0 if act > L else 0.0
        ah, aa = float(sm["ask_home"]), float(sm["ask_away"])
        cs = []
        for k in ("v13_champ", "v14_0L_pure", "v14_ens"):
            g = _game_outcome(float(sp_mods[k][i]), ah, aa, yl, ("H", "A"))
            cs.append(
                f"{g['side']} {g['p'] * 100:.1f}% vs {g['ask'] * 100:.0f}¢ ({g['edge'] * 100:+.1f}%) {'W' if g['win'] else 'L'} {g['pnl']:+.2f}U"
            )
        lines.append(
            f"| {r['date']} | {r['away_team']} @ {r['home_team']} | {int(r['away_score'])}-{int(r['home_score'])} ({act:+.0f}) | {-L:+.1f} | {'HOME' if yl > 0.5 else 'AWAY'} | {cs[0]} | {cs[1]} | {cs[2]} |"
        )

    lines.extend(
        [
            "",
            "## 5. Game-by-Game Log — Totals (`2026-10-21 .. 2026-12-10`)",
            "",
            "| Date | Matchup | Tot | Line | Result | `total_v14_anchor` | `v15_pure` | **`v15_blind`** |",
            "| --- | --- | ---: | ---: | --- | --- | --- | --- |",
        ]
    )
    for i, r in enumerate(tot_rows):
        pm = r["pm_tot_mkt"]
        L = float(pm["line"])
        act = float(r["actual_total"])
        yl = 1.0 if abs(act - L) > 1e-9 and act > L else (0.0 if abs(act - L) > 1e-9 else None)
        ao, au = float(pm["ask_over"]), float(pm["ask_under"])
        cs = []
        for k in ("total_v14_anchor", "v15_pure", "v15_blind"):
            g = _game_outcome(float(tot_mods[k][i]), ao, au, yl, ("O", "U"))
            tg = "P" if g["win"] is None else ("W" if g["win"] else "L")
            cs.append(
                f"{g['side']} {g['p'] * 100:.1f}% vs {g['ask'] * 100:.0f}¢ ({g['edge'] * 100:+.1f}%) {tg} {g['pnl']:+.2f}U"
            )
        lines.append(
            f"| {r['date']} | {r['away_team']} @ {r['home_team']} | {act:.0f} | {L:.1f} | {'PUSH' if yl is None else ('OVER' if yl > 0.5 else 'UNDER')} | {cs[0]} | {cs[1]} | {cs[2]} |"
        )

    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_MD} ({len(lines)} lines)", flush=True)

    print("\n=== SUMMARY ===")
    for nm in ("v12_anchor", "v13_champ", "v14_0L_pure", "v14_ens"):
        a, b, c = _tot_sum(sp_days, nm)
        print(f"SPREAD {nm:14s} | Maj: {a:20s} | G0: {b:20s} | G2: {c}")
    for nm in ("total_v14_anchor", "v15_pure", "v15_blind"):
        a, b, c = _tot_sum(tot_days, nm)
        print(f"TOTAL  {nm:16s} | Maj: {a:20s} | G0: {b:20s} | G2: {c}")

    print("\n=== SPREAD DAY-BY-DAY (LAST 14 DAYS) ===")
    for d in sorted(sp_days)[-14:]:
        m = sp_days[d]["models"]
        print(
            f"{d} ({sp_days[d]['n']:2d}g) | v13 G0:{m['v13_champ']['g0'][0]}-{m['v13_champ']['g0'][1]} ({m['v13_champ']['g0'][2]:+5.2f}U) Maj:{m['v13_champ']['maj'][2]:+5.2f}U | v14_0L G0:{m['v14_0L_pure']['g0'][0]}-{m['v14_0L_pure']['g0'][1]} ({m['v14_0L_pure']['g0'][2]:+5.2f}U) Maj:{m['v14_0L_pure']['maj'][2]:+5.2f}U | v14_ens G0:{m['v14_ens']['g0'][0]}-{m['v14_ens']['g0'][1]} ({m['v14_ens']['g0'][2]:+5.2f}U) Maj:{m['v14_ens']['maj'][2]:+5.2f}U"
        )

    print("\n=== TOTALS DAY-BY-DAY (LAST 14 DAYS) ===")
    for d in sorted(tot_days)[-14:]:
        m = tot_days[d]["models"]
        print(
            f"{d} ({tot_days[d]['n']:2d}g) | v14_anch Maj:{m['total_v14_anchor']['maj'][0]}-{m['total_v14_anchor']['maj'][1]} ({m['total_v14_anchor']['maj'][2]:+5.2f}U) G0:{m['total_v14_anchor']['g0'][2]:+5.2f}U | v15_pure Maj:{m['v15_pure']['maj'][0]}-{m['v15_pure']['maj'][1]} ({m['v15_pure']['maj'][2]:+5.2f}U) G0:{m['v15_pure']['g0'][2]:+5.2f}U | v15_blind Maj:{m['v15_blind']['maj'][0]}-{m['v15_blind']['maj'][1]} ({m['v15_blind']['maj'][2]:+5.2f}U) G0:{m['v15_blind']['g0'][2]:+5.2f}U"
        )


if __name__ == "__main__":
    main()
