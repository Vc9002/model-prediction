"""All-Model Paired Same-Game Comparison (2026-10-21 .. 2026-12-11).

Compares ALL Spread models (`v12_anchor`, `v13_champ`, `v14_0L_old`, `v14_0L_deep`,
`v14_ens_deep`) on the exact same 308 settled S27 games, and ALL Total models
(`v14_anchor`, `v15_old`, `v15_blind_old`, `v15_deep`) on the exact same 280
settled S27 games.

Percentages and probability cents (`¢`) ONLY — never American odds.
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
    TOTAL_LINEUP_SUMS,
    TOTAL_ORTHO_BASE,
    VAL_START,
    _cdf_vec,
    _mat_dict,
    _prob_metrics,
)
from pure_v14.test_market_beaters import SPREAD_BLINDSPOT_FEATS, TOTAL_BLINDSPOT_FEATS, _load_hist_closes
from pure_v14.train_and_eval_v14_v15_deep import _mat

from model_prediction.models.nba_spread_v13 import load_spread_v13_artifacts, score_spread_v13_home

CACHE_PATH = REPO / "outputs" / "nba" / "pure_v14" / "unified_deep_cache.pkl"
SP_PKL = REPO / "outputs" / "nba" / "pure_v14" / "nba_spread_v14_deep_bundle.pkl"
TOT_PKL = REPO / "outputs" / "nba" / "pure_v14" / "nba_total_v15_deep_bundle.pkl"
OUT_MD = REPO / "outputs" / "nba" / "pure_v14" / "ALL_MODELS_SAME_GAME_COMPARISON.md"


def _score_spreads(
    rows: list[dict[str, Any]], hist_cl: dict[str, dict[str, float]]
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    tr = [r for r in rows if r["date"] < VAL_START]
    s27 = sorted(
        [r for r in rows if r["date"] >= S27_START and r.get("spread_mkt") is not None],
        key=lambda r: (r["date"], str(r.get("start_utc") or ""), str(r["event_id"])),
    )

    # 1. Load deep bundle (strictly Train-fit in finalize_v14_v15_deep.py)
    spb = pickle.loads(SP_PKL.read_bytes())
    X6_s = _mat(s27, spb["core6_cols"])
    XF_s = _mat(s27, spb["full_cols"])
    XBD_s = _mat(s27, spb["blind_cols"])
    b_s = spb["r6"].predict(spb["sc6"].transform(X6_s))
    pb_s = (
        0.40 * b_s
        + 0.30 * spb["rF"].predict(spb["scF"].transform(XF_s))
        + 0.30 * 0.5 * ((b_s + spb["hg"].predict(XF_s)) + (b_s + spb["xg"].predict(XF_s)))
    )
    pmix_s = 0.5 * b_s + 0.5 * pb_s
    sbd_s = 0.70 * spb["sb_r"].predict(spb["sc_sb"].transform(XBD_s)) + 0.30 * spb["sb_x"].predict(XBD_s)
    sig_in = np.column_stack(
        [np.abs(pmix_s), np.maximum(0.0, np.abs(pmix_s) - 8.0), _mat(s27, spb["sig_cols"])]
    )
    sig_deep = np.clip(
        spb["sig_mult"]
        * spb["k_sig"]
        * np.exp(np.clip(spb["mod_sig"].predict(spb["sc_sig"].transform(sig_in)), 1.2, 3.2)),
        11.5,
        18.5,
    )

    # 2. Old v14_0L_old (`P_mix50 + 1*OldBlind`)
    y_tr = np.array([float(r["margin"]) for r in tr], float)
    X6_tr = _mat_dict(tr, "pure", PURE_CORE_6)
    XB_tr, XB_s = (_mat_dict(rs, "pure", SPREAD_BLINDSPOT_FEATS) for rs in (tr, s27))
    tscv = TimeSeriesSplit(n_splits=5)
    tr_sp = [
        i
        for i, r in enumerate(tr)
        if r["date"] >= "2021-10-19"
        and str(r["event_id"]) in hist_cl
        and "close_thresh_home" in hist_cl[str(r["event_id"])]
    ]
    sc_sb_old = StandardScaler().fit(XB_tr[tr_sp])
    mod_sb_old = RidgeCV(alphas=(500.0, 2000.0, 6000.0, 15000.0, 40000.0), cv=tscv).fit(
        sc_sb_old.transform(XB_tr[tr_sp]),
        np.array([y_tr[i] - hist_cl[str(tr[i]["event_id"])]["close_thresh_home"] for i in tr_sp], float),
    )
    sb_old_s = mod_sb_old.predict(sc_sb_old.transform(XB_s))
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

    def _sf_old(rs: list[dict[str, Any]], m: np.ndarray) -> np.ndarray:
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

    sc_so = StandardScaler().fit(_sf_old(tr_oof, oof_r6[oof_mask]))
    mod_so = RidgeCV(alphas=(50.0, 200.0, 800.0, 2000.0)).fit(
        sc_so.transform(_sf_old(tr_oof, oof_r6[oof_mask])),
        np.log(np.maximum(1.0, np.abs(y_tr[oof_mask] - oof_r6[oof_mask]))),
    )
    k_so = float(np.std(y_tr[oof_mask] - oof_r6[oof_mask], ddof=1)) / float(
        np.mean(np.exp(mod_so.predict(sc_so.transform(_sf_old(tr_oof, oof_r6[oof_mask])))))
    )
    sig_old = np.clip(
        1.08
        * k_so
        * np.exp(np.clip(mod_so.predict(sc_so.transform(_sf_old(s27, pmix_s + sb_old_s))), -3.0, 3.0)),
        11.5,
        18.0,
    )

    # 3. v12_anchor & v13_champ
    _, eng_v13 = load_spread_v13_artifacts(REPO)
    L_s = np.array([float(r["spread_mkt"]["threshold_home_margin"]) for r in s27], float)
    anch_s = np.array([float(r["spread_mkt"]["anchor_margin"]) for r in s27], float)
    p_v12 = _cdf_vec((anch_s - L_s) / 13.792)
    p_v13 = np.array(
        [
            score_spread_v13_home(eng_v13, r["pure"], float(L_s[i]), is_playoff=bool(r.get("is_playoff")))[
                "p_home"
            ]
            for i, r in enumerate(s27)
        ],
        float,
    )
    p_0l_old = _cdf_vec(((pmix_s + sb_old_s) - L_s) / sig_old)
    p_0l_deep = _cdf_vec(((pmix_s + spb["blind_alpha"] * sbd_s) - L_s) / sig_deep)
    p_ens_deep = 0.5 * p_v13 + 0.5 * p_0l_deep

    return s27, {
        "v12_anchor": p_v12,
        "v13_champ": p_v13,
        "v14_0L_old": p_0l_old,
        "v14_0L_deep": p_0l_deep,
        "v14_ens_deep": p_ens_deep,
    }


def _score_totals(
    rows: list[dict[str, Any]], hist_cl: dict[str, dict[str, float]]
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    valid = [r for r in rows if r.get("tot_pure") is not None]
    tr = [r for r in valid if r["date"] < VAL_START]
    s27 = sorted(
        [r for r in valid if r["date"] >= S27_START and r.get("pm_tot_mkt") is not None],
        key=lambda r: (r["date"], str(r.get("start_utc") or ""), str(r["event_id"])),
    )

    # 1. Load deep v15 bundle
    tb = pickle.loads(TOT_PKL.read_bytes())
    ab_s = np.array(
        [0.55 * float(r["tot_pure"]["base_4layer"]) + 0.45 * float(r["deep"]["sos_tot_f"]) for r in s27],
        float,
    )
    XT_s = _mat(s27, tb["tot_cols"], is_total=True)
    XTB_s = _mat(s27, tb["blind_cols"], is_total=True)
    XS_s = _mat(s27, tb["sig_cols"], is_total=True)
    mu_deep = (
        ab_s
        + 0.30 * tb["hg_tl1"].predict(XT_s)
        + 0.30 * tb["hg_tn"].predict(XT_s)
        + 0.25 * tb["xg_tn"].predict(XT_s)
        + 0.15 * tb["r_tn"].predict(tb["sc_tn"].transform(XT_s))
    )
    blind_deep = 0.65 * tb["tb_r"].predict(tb["sc_tb"].transform(XTB_s)) + 0.35 * tb["tb_x"].predict(XTB_s)
    sig_deep = np.clip(
        tb["sig_mult"]
        * tb["k_sig"]
        * np.exp(np.clip(tb["mod_sig"].predict(tb["sc_sig"].transform(XS_s)), 1.5, 3.3)),
        18.0,
        26.5,
    )

    # 2. Old v15_old & v15_blind_old
    FEATS_LU = TOTAL_ORTHO_BASE + TOTAL_LINEUP_SUMS
    y_tr = np.array([float(r["actual_total"]) for r in tr], float)
    b_tr = np.array([float(r["tot_pure"]["base_4layer"]) for r in tr], float)
    b_s = np.array([float(r["tot_pure"]["base_4layer"]) for r in s27], float)
    XOL_tr, XOL_s = (_mat_dict(rs, "tot_pure", FEATS_LU) for rs in (tr, s27))
    XB_tr, XB_s = (_mat_dict(rs, "tot_pure", TOTAL_BLINDSPOT_FEATS) for rs in (tr, s27))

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
    mu_old = (
        b_s
        + 0.45 * hg_ol.predict(XOL_s)
        + 0.45 * xg_ol.predict(XOL_s)
        + 0.10 * r_ol.predict(sc_ol.transform(XOL_s))
    )

    tr_cl = [
        i
        for i, r in enumerate(tr)
        if str(r["event_id"]) in hist_cl and "close_total" in hist_cl[str(r["event_id"])]
    ]
    y_res = np.array([y_tr[i] - hist_cl[str(tr[i]["event_id"])]["close_total"] for i in tr_cl], float)
    sc_tbo = StandardScaler().fit(XB_tr[tr_cl])
    tb_ro = RidgeCV(alphas=(500.0, 2000.0, 6000.0, 15000.0, 40000.0), cv=tscv).fit(
        sc_tbo.transform(XB_tr[tr_cl]), y_res
    )
    tb_xo = XGBRegressor(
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
    ).fit(XB_tr[tr_cl], y_res)
    blind_old = 0.6 * tb_ro.predict(sc_tbo.transform(XB_s)) + 0.4 * tb_xo.predict(XB_s)

    L_s = np.array([float(r["pm_tot_mkt"]["line"]) for r in s27], float)
    anch_s = np.array(
        [float((r.get("espn_tot_27") or {}).get("anchor_total") or L_s[i]) for i, r in enumerate(s27)], float
    )

    return s27, {
        "v14_anchor": _cdf_vec((anch_s - L_s) / 18.27),
        "v15_old": _cdf_vec((mu_old - L_s) / 19.5),
        "v15_blind_old": _cdf_vec(((mu_old + blind_old) - L_s) / 19.5),
        "v15_deep": _cdf_vec(((mu_deep + tb["blind_alpha"] * blind_deep) - L_s) / sig_deep),
    }


def _agg_days(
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
            mn = gn = g2n = 0.0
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
                    ln = float(r["pm_tot_mkt"]["line"])
                    act = float(r["actual_total"])
                    yl = 1.0 if abs(act - ln) > 1e-9 and act > ln else (0.0 if abs(act - ln) > 1e-9 else None)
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
                mn += g["pnl"]
                if g["edge"] >= 0.0:
                    gw += int(g["win"])
                    gl += int(not g["win"])
                    gn += g["pnl"]
                if g["edge"] >= 0.02:
                    g2w += int(g["win"])
                    g2l += int(not g["win"])
                    g2n += g["pnl"]
            rec["models"][nm] = {"maj": (mw, ml, mn), "g0": (gw, gl, gn), "g2": (g2w, g2l, g2n)}
        out[d] = rec
    return out


def main() -> None:
    rows = pickle.loads(CACHE_PATH.read_bytes())["rows"]
    hist_cl = _load_hist_closes()
    sp_rows, sp_mods = _score_spreads(rows, hist_cl)
    tot_rows, tot_mods = _score_totals(rows, hist_cl)

    sp_days = _agg_days(sp_rows, sp_mods, True)
    tot_days = _agg_days(tot_rows, tot_mods, False)

    def _sum_row(
        rs: list[dict[str, Any]], days: dict[str, dict[str, Any]], probs: np.ndarray, key: str, is_sp: bool
    ) -> list[str]:
        yb = np.array(
            [
                (1.0 if float(r["margin"]) > float(r["spread_mkt"]["threshold_home_margin"]) else 0.0)
                if is_sp
                else (1.0 if float(r["actual_total"]) > float(r["pm_tot_mkt"]["line"]) else 0.0)
                for r in rs
            ],
            float,
        )
        pm = _prob_metrics(yb, probs)

        def _bk(b: str) -> str:
            w = sum(v["models"][key][b][0] for v in days.values())
            l = sum(v["models"][key][b][1] for v in days.values())
            n = sum(v["models"][key][b][2] for v in days.values())
            return f"{w}-{l} ({w / max(1, w + l) * 100:.1f}%) `{n:+.2f}U`"

        def _win(d_cut: str) -> str:
            n = sum(v["models"][key]["g0"][2] for d, v in days.items() if d >= d_cut)
            return f"`{n:+.2f}U`"

        return [
            f"{pm['acc'] * 100:.2f}% / {pm['ll']:.4f}",
            _bk("maj"),
            _bk("g0"),
            _bk("g2"),
            f"{_win('2026-11-13')} / {_win('2026-11-28')} / {_win('2026-12-06')}",
        ]

    lines: list[str] = [
        "# All-Model Same-Game Paired Comparison (`2026-10-21 .. 2026-12-11`)",
        "",
        "Identical settled S27 slates (`n=308` Spread, `n=280` Totals). Percentages and probability cents (`¢`) ONLY.",
        "",
        "## 1. Full S27 Paired Summary",
        "",
        "| Market & Model | Acc / LL | Maj (`100%`) | `Edge >= 0%` | `Edge >= 2%` | 30d / 15d / 7d (`G0`) |",
        "| --- | --- | ---: | ---: | ---: | --- |",
    ]
    sp_keys = ("v12_anchor", "v13_champ", "v14_0L_old", "v14_0L_deep", "v14_ens_deep")
    tot_keys = ("v14_anchor", "v15_old", "v15_blind_old", "v15_deep")
    for k in sp_keys:
        cols = _sum_row(sp_rows, sp_days, sp_mods[k], k, True)
        lines.append(f"| Spread `{k}` | " + " | ".join(cols) + " |")
    for k in tot_keys:
        cols = _sum_row(tot_rows, tot_days, tot_mods[k], k, False)
        lines.append(f"| Total `{k}` | " + " | ".join(cols) + " |")

    def _fcell(m: dict[str, Any], k: str) -> str:
        w, l, net = m[k]["maj"]
        gw, gl, gnet = m[k]["g0"]
        return f"{w}-{l} ({net:+.2f}U) / {gw}-{gl} ({gnet:+.2f}U)"

    lines.extend(
        [
            "",
            "## 2. Spread Day-by-Day (All 5 Models: Maj / `Edge>=0%`)",
            "",
            "| Date | g | `v12_anchor` | `v13_champ` | `v14_0L_old` | `v14_0L_deep` | **`v14_ens_deep`** |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    sp_day_lines = []
    for d, rec in sp_days.items():
        m = rec["models"]
        ln = f"| {d} | {rec['n']} | " + " | ".join(_fcell(m, k) for k in sp_keys) + " |"
        lines.append(ln)
        sp_day_lines.append(ln)

    lines.extend(
        [
            "",
            "## 3. Totals Day-by-Day (All 4 Models: Maj / `Edge>=0%`)",
            "",
            "| Date | g | `v14_anchor` | `v15_old` | `v15_blind_old` | **`v15_deep`** |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    tot_day_lines = []
    for d, rec in tot_days.items():
        m = rec["models"]
        ln = f"| {d} | {rec['n']} | " + " | ".join(_fcell(m, k) for k in tot_keys) + " |"
        lines.append(ln)
        tot_day_lines.append(ln)

    lines.extend(
        [
            "",
            "## 4. Game-by-Game Log — Spread (All 5 Models)",
            "",
            "| Date | Matchup | Score | Line (H) | Cover | `v12_anchor` | `v13_champ` | `v14_0L_old` | `v14_0L_deep` | **`v14_ens_deep`** |",
            "| --- | --- | ---: | ---: | --- | --- | --- | --- | --- | --- |",
        ]
    )
    sp_game_lines = []
    for i, r in enumerate(sp_rows):
        sm = r["spread_mkt"]
        L = float(sm["threshold_home_margin"])
        act = float(r["margin"])
        yl = 1.0 if act > L else 0.0
        ah, aa = float(sm["ask_home"]), float(sm["ask_away"])
        cs = []
        for k in sp_keys:
            g = _game_outcome(float(sp_mods[k][i]), ah, aa, yl, ("H", "A"))
            cs.append(
                f"{g['side']} {g['p'] * 100:.1f}%/{g['ask'] * 100:.0f}¢ ({g['edge'] * 100:+.1f}%) {'W' if g['win'] else 'L'}{g['pnl']:+.2f}U"
            )
        ln = (
            f"| {r['date']} | {r['away_team']} @ {r['home_team']} | {int(r['away_score'])}-{int(r['home_score'])} ({act:+.0f}) | {-L:+.1f} | {'HOME' if yl > 0.5 else 'AWAY'} | "
            + " | ".join(cs)
            + " |"
        )
        lines.append(ln)
        sp_game_lines.append((r["date"], ln))

    lines.extend(
        [
            "",
            "## 5. Game-by-Game Log — Totals (All 4 Models)",
            "",
            "| Date | Matchup | Tot | Line | Result | `v14_anchor` | `v15_old` | `v15_blind_old` | **`v15_deep`** |",
            "| --- | --- | ---: | ---: | --- | --- | --- | --- | --- |",
        ]
    )
    tot_game_lines = []
    for i, r in enumerate(tot_rows):
        pm = r["pm_tot_mkt"]
        L = float(pm["line"])
        act = float(r["actual_total"])
        yl = 1.0 if abs(act - L) > 1e-9 and act > L else (0.0 if abs(act - L) > 1e-9 else None)
        ao, au = float(pm["ask_over"]), float(pm["ask_under"])
        cs = []
        for k in tot_keys:
            g = _game_outcome(float(tot_mods[k][i]), ao, au, yl, ("O", "U"))
            tg = "P" if g["win"] is None else ("W" if g["win"] else "L")
            cs.append(
                f"{g['side']} {g['p'] * 100:.1f}%/{g['ask'] * 100:.0f}¢ ({g['edge'] * 100:+.1f}%) {tg}{g['pnl']:+.2f}U"
            )
        ln = (
            f"| {r['date']} | {r['away_team']} @ {r['home_team']} | {act:.0f} | {L:.1f} | {'PUSH' if yl is None else ('OVER' if yl > 0.5 else 'UNDER')} | "
            + " | ".join(cs)
            + " |"
        )
        lines.append(ln)
        tot_game_lines.append((r["date"], ln))

    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_MD} ({len(lines)} lines)\n")
    for ln in lines[4:17]:
        print(ln)
    print("\n=== SPREAD TRAILING 14 DAYS ===")
    for ln in sp_day_lines[-14:]:
        print(ln)
    print("\n=== TOTALS TRAILING 14 DAYS ===")
    for ln in tot_day_lines[-14:]:
        print(ln)
    print("\n=== SPREAD RECENT GAMES (2026-12-08 .. 2026-12-11) ===")
    for d, ln in sp_game_lines:
        if d >= "2026-12-08":
            print(ln)
    print("\n=== TOTALS RECENT GAMES (2026-12-08 .. 2026-12-10) ===")
    for d, ln in tot_game_lines:
        if d >= "2026-12-08":
            print(ln)


if __name__ == "__main__":
    main()
