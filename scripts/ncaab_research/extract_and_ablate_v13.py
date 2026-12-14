"""Extract strictly <=2026 causal V13 extra features and run group ablation for Spread, Total, and Moneyline."""

from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import bisect
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import t as t_dist
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
)
from sklearn.linear_model import Ridge

REPO = Path(__file__).resolve().parents[2]
for _p in (
    REPO / "src",
    REPO / "scripts" / "ncaab_research",
    REPO / "scripts" / "ncaab_research" / "feature_lab_261127",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import eval_total_v9 as tv
import lab_common as lc
import search_v10_261208 as s10

from model_prediction.features.ncaab_player_availability import ncaab_season_year
from model_prediction.features.ncaab_v13_features import (
    V13_SPREAD_EXTRA_NAMES,
    V13_TOTAL_EXTRA_NAMES,
    V13_VOL_EXTRA_NAMES,
    SeasonV13Addon,
    compute_v13_prior_ext_finals,
)
from model_prediction.models.ncaab_spread_v8 import (
    NCAABSpreadModelV8,
    SeasonV8State,
    _compute_prior_finals,
    _et_day_str,
)
from model_prediction.models.ncaab_v7_serving import load_archive

OUT_DIR = REPO / "outputs" / "ncaab" / "v13_research"
EXTRA_PARQUET = OUT_DIR / "v13_extra_2022_2026.parquet"
SEED = 20261213


def extract_extra_features_pre_lock() -> pd.DataFrame:
    if EXTRA_PARQUET.exists():
        df = pd.read_parquet(EXTRA_PARQUET)
        print(f"Loaded cached {EXTRA_PARQUET.name}: {df.shape}", flush=True)
        return df

    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sp_df = pd.read_parquet(
        REPO / "outputs" / "ncaab" / "spread_v9" / "features_2022_2026.parquet",
        columns=["event_id", "season", "neutral", "v7_mean"],
    )
    tot_df = pd.read_parquet(
        REPO / "outputs" / "ncaab" / "total_v9" / "features_2022_2026.parquet", columns=["event_id", "anchor"]
    )
    sp_df["event_id"] = sp_df["event_id"].astype(str)
    tot_df["event_id"] = tot_df["event_id"].astype(str)
    v7_map = dict(zip(sp_df["event_id"], sp_df["v7_mean"], strict=True))
    neu_map = dict(zip(sp_df["event_id"], sp_df["neutral"], strict=True))
    anc_map = dict(zip(tot_df["event_id"], tot_df["anchor"], strict=True))

    arc = load_archive()
    games_26, stats_26 = tv.season_2026()
    stats = {**arc.stats, **stats_26}

    by_season: dict[int, list[Any]] = defaultdict(list)
    for g in arc.games:
        sy = int(g.season_year or ncaab_season_year(g.start))
        if sy <= 2025:
            by_season[sy].append(g)
    by_season[2026] = games_26

    # Initialize V8 once strictly on empty raw roots + frozen pickled caches
    model = NCAABSpreadModelV8(**tv.extractor_kwargs())
    tv.prime_feeds(model._feeds, stats, with_2027=False)
    known_d1 = set(model.team_priors.keys())

    fin1: dict[str, Any] | None = None
    fin2: dict[str, Any] | None = None
    max_swap_sp = 0.0
    max_swap_tot = 0.0
    max_swap_vol = 0.0
    rows: list[dict[str, Any]] = []

    for sy in (2022, 2023, 2024, 2025, 2026):
        ts = time.monotonic()
        s_games = sorted(by_season[sy], key=lambda g: (_et_day_str(g.start), g.start, g.event_id))
        if sy >= 2022:
            assert max(_et_day_str(g.start) for g in s_games) < lc.LOCK_DATE_MIN
        confs = model._v7_serving._model._conf_ids.get(sy, {})
        prior_pb = model._feeds.prior_player_season(sy - 1) if sy > 2022 else None
        state = SeasonV8State(sy, s_games, known_d1, model._feeds, fin1, fin2, prior_pb, confs)
        addon = SeasonV13Addon(state)

        # Group season games by ET day strictly before cutoff
        by_day: dict[str, list[Any]] = defaultdict(list)
        for g in s_games:
            by_day[_et_day_str(g.start)].append(g)

        swap_checked = 0
        for day in sorted(by_day):
            k = bisect.bisect_left(state.days, day)
            state.advance_to(k)
            addon.advance_to(k)
            st = state.solve_day_state(k)
            ad_st = addon.solve_day_addon(k, st)
            for g in by_day[day]:
                eid = str(g.event_id)
                if eid not in v7_map and eid not in anc_map:
                    continue
                v7_m = float(v7_map.get(eid, 0.0))
                anc = float(anc_map.get(eid, 142.0))
                neut = bool(neu_map.get(eid, bool(stats[eid].neutral_site) if eid in stats else False))
                vecs = addon.extract_pair(g.home_team, g.away_team, day, neut, st, ad_st, v7_m, anc)
                if neut and swap_checked < 30:
                    rev = addon.extract_pair(g.away_team, g.home_team, day, True, st, ad_st, -v7_m, anc)
                    max_swap_sp = max(max_swap_sp, float(np.max(np.abs(vecs["spread"] + rev["spread"]))))
                    max_swap_tot = max(max_swap_tot, float(np.max(np.abs(vecs["total"] - rev["total"]))))
                    max_swap_vol = max(max_swap_vol, float(np.max(np.abs(vecs["vol"] - rev["vol"]))))
                    swap_checked += 1
                row: dict[str, Any] = {"event_id": eid, "season": sy, "game_date": day}
                row.update({c: float(v) for c, v in zip(V13_SPREAD_EXTRA_NAMES, vecs["spread"], strict=True)})
                row.update({c: float(v) for c, v in zip(V13_TOTAL_EXTRA_NAMES, vecs["total"], strict=True)})
                row.update({c: float(v) for c, v in zip(V13_VOL_EXTRA_NAMES, vecs["vol"], strict=True)})
                rows.append(row)

        fin_next = _compute_prior_finals(s_games, model._feeds, fin1)
        if fin_next is not None:
            fin_next.update(compute_v13_prior_ext_finals(s_games, model._feeds, known_d1, confs, fin1))
        fin2 = fin1
        fin1 = fin_next
        print(f"[extract_v13] season={sy}: games={len(s_games)} ({time.monotonic() - ts:.1f}s)", flush=True)

    print(
        f"Neutral H<->A Swap Check: spread_err={max_swap_sp:.2e}, total_err={max_swap_tot:.2e}, vol_err={max_swap_vol:.2e}",
        flush=True,
    )
    assert max_swap_sp < 1e-11 and max_swap_tot < 1e-11 and max_swap_vol < 1e-11
    df_out = pd.DataFrame(rows)
    df_out.to_parquet(EXTRA_PARQUET, index=False)
    print(f"Saved {df_out.shape} -> {EXTRA_PARQUET} in {time.monotonic() - t0:.1f}s", flush=True)
    return df_out


def _imp_fit(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    md = np.nanmedian(x, axis=0)
    md = np.where(np.isnan(md), 0.0, md)
    xi = np.where(np.isnan(x), md, x)
    mu = np.mean(xi, axis=0)
    sd = np.std(xi, axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return (xi - mu) / sd, md, mu, sd


def _imp_app(x: np.ndarray, md: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    xi = np.where(np.isnan(x), md, x)
    return (xi - mu) / sd


def _opt_weights(preds: list[np.ndarray], y: np.ndarray) -> np.ndarray:
    P = np.column_stack(preds)
    k = P.shape[1]

    def obj(w: np.ndarray) -> float:
        wn = np.maximum(w, 0.0)
        s = float(np.sum(wn))
        wn = wn / s if s > 0 else np.ones(k) / k
        return float(np.mean((y - P @ wn) ** 2))

    res = minimize(obj, np.ones(k) / k, bounds=[(0.0, 1.0)] * k)
    wn = np.maximum(res.x, 0.0)
    return wn / float(np.sum(wn))


def ablate_spread_and_ml(ext_df: pd.DataFrame) -> None:
    print(
        "\n================ SPREAD + MONEYLINE V13 FEATURE ABLATION (<=2026 OOF) ================", flush=True
    )
    m = pd.read_parquet(REPO / "outputs" / "ncaab" / "spread_v9" / "features_2022_2026.parquet")
    m["event_id"] = m["event_id"].astype(str)
    m = m.merge(
        ext_df[["event_id", *V13_SPREAD_EXTRA_NAMES, *V13_VOL_EXTRA_NAMES]], on="event_id", how="left"
    )
    f_cols = [c for c in m.columns if c.startswith("f_")]
    v13_cols = list(V13_SPREAD_EXTRA_NAMES)
    vol_cols = list(V13_VOL_EXTRA_NAMES)

    y = m["y"].to_numpy(float)
    line = m["line_spread_home"].to_numpy(float)
    base = m["v7_mean"].to_numpy(float)
    sc_ref = m["v7_scale"].to_numpy(float)
    n_min = m["n_min"].to_numpy(float)
    neut = m["neutral"].astype(float).to_numpy()
    season = m["season"].to_numpy(int)
    dates = m["game_date"].astype(str).to_numpy()
    early_m = np.array([int(d[5:7]) in (11, 12) for d in dates])
    mask_oof = np.isin(season, (2023, 2024, 2025, 2026))
    mask_sp = mask_oof & ~np.isnan(line) & ~np.isnan(y) & (np.abs(y - line) > 1e-6)
    mask_ml = mask_oof & (np.abs(y) > 1e-6)

    X_base = m[f_cols].to_numpy(float)
    X_v13 = np.nan_to_num(m[v13_cols].to_numpy(float), 0.0)
    X_vol = np.nan_to_num(m[vol_cols].to_numpy(float), 0.0)
    X_both = np.column_stack([X_base, X_v13])

    def _run_s1(X: np.ndarray, label: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        Xn = -X
        s1_r, s1_x, s1_h = np.zeros_like(y), np.zeros_like(y), np.zeros_like(y)
        for s in (2023, 2024, 2025, 2026):
            tr, te = season < s, season == s
            res = (y - base)[tr]
            xa, md, mu, sd = _imp_fit(X[tr])
            xb, xbn = _imp_app(X[te], md, mu, sd), _imp_app(Xn[te], md, mu, sd)
            dec = np.power(0.90, np.maximum(s - season[tr] - 1, 0))
            r1 = Ridge(alpha=500.0, fit_intercept=False).fit(xa, res, sample_weight=dec)
            x1 = xgb.XGBRegressor(
                max_depth=3,
                learning_rate=0.025,
                n_estimators=220,
                min_child_weight=140,
                subsample=0.8,
                colsample_bytree=0.5,
                reg_lambda=25.0,
                random_state=SEED,
                n_jobs=-1,
                base_score=0.0,
            ).fit(np.column_stack([X[tr], neut[tr]]), res, sample_weight=dec)
            h1 = HistGradientBoostingRegressor(
                max_depth=3,
                learning_rate=0.02,
                max_iter=180,
                min_samples_leaf=220,
                l2_regularization=20.0,
                random_state=SEED,
            ).fit(xa, res, sample_weight=dec)
            s1_r[te] = 0.5 * (r1.predict(xb) - r1.predict(xbn))
            s1_x[te] = 0.5 * (
                x1.predict(np.column_stack([X[te], neut[te]]))
                - x1.predict(np.column_stack([Xn[te], neut[te]]))
            )
            s1_h[te] = 0.5 * (h1.predict(xb) - h1.predict(xbn))
        w = _opt_weights([s1_r[mask_oof], s1_x[mask_oof], s1_h[mask_oof]], (y - base)[mask_oof])
        mf = base + w[0] * s1_r + w[1] * s1_x + w[2] * s1_h
        r_all = np.sqrt(np.mean((y - mf)[mask_oof] ** 2))
        r_ear = np.sqrt(np.mean((y - mf)[mask_oof & early_m] ** 2))
        print(
            f"  S1 [{label:<26}] ALL RMSE={r_all:.4f} NOVDEC={r_ear:.4f} w={[round(float(z), 3) for z in w]}",
            flush=True,
        )
        return mf, s1_r, s1_x

    mf_base, _, _ = _run_s1(X_base, "V8 63 feats only")
    mf_full, r_f, x_f = _run_s1(X_both, "V8 + V13 39 new feats")

    # Individual V13 feature correlations & univariate Ridge t-stats with residual (y - mf_base) and (y - line)
    resid_s1 = (y - mf_base)[mask_oof]
    resid_sp = (y - line)[mask_sp]
    print("\n  Top V13 Spread/ML new features (correlation vs S1 residual & ATS residual):", flush=True)
    corrs = []
    for j, nm in enumerate(v13_cols):
        vj_all = X_v13[mask_oof, j]
        vj_sp = X_v13[mask_sp, j]
        c_s1 = float(np.corrcoef(vj_all, resid_s1)[0, 1]) if np.std(vj_all) > 1e-8 else 0.0
        c_sp = float(np.corrcoef(vj_sp, resid_sp)[0, 1]) if np.std(vj_sp) > 1e-8 else 0.0
        corrs.append((abs(c_sp) + abs(c_s1), nm, c_s1, c_sp))
    for _, nm, c_s1, c_sp in sorted(corrs, reverse=True)[:15]:
        print(f"    {nm:<30} corr(y-S1)={c_s1:+.4f}  corr(y-line)={c_sp:+.4f}", flush=True)

    # Spread Stage 2 comparison: V8 63 only vs V8+V13 vs selected clean mix
    def _run_sp(X: np.ndarray, mf: np.ndarray, lbl: str) -> None:
        gap = mf - line
        X2 = np.column_stack([line, np.abs(line), gap, base - line, np.abs(gap), n_min, neut, sc_ref, X])
        X2n = np.column_stack(
            [-line, np.abs(line), -gap, -(base - line), np.abs(gap), n_min, neut, sc_ref, -X]
        )
        sp_r = np.full(len(y), np.nan)
        sp_x = np.full(len(y), np.nan)
        sp_h = np.full(len(y), np.nan)
        sp_vol = np.ones(len(y))
        Xv_all = np.column_stack(
            [np.abs(line), np.abs(gap), sc_ref, np.log1p(np.maximum(n_min, 0.0)), neut, X_vol]
        )

        for s in (2023, 2024, 2025, 2026):
            tr = (season < s) & ~np.isnan(line) & ~np.isnan(y)
            te = (season == s) & ~np.isnan(line)
            rtr = np.clip((y - line)[tr], -25.0, 25.0)
            xa, md, mu, sd = _imp_fit(X2[tr])
            xb, xbn = _imp_app(X2[te], md, mu, sd), _imp_app(X2n[te], md, mu, sd)
            mr = Ridge(alpha=3500.0).fit(xa, rtr)
            mx = xgb.XGBRegressor(
                max_depth=2,
                learning_rate=0.015,
                n_estimators=220,
                min_child_weight=280,
                subsample=0.75,
                colsample_bytree=0.45,
                reg_lambda=40.0,
                random_state=SEED,
                n_jobs=-1,
                base_score=0.0,
            ).fit(X2[tr], rtr)
            mh = HistGradientBoostingRegressor(
                max_depth=2,
                learning_rate=0.015,
                max_iter=200,
                min_samples_leaf=350,
                l2_regularization=25.0,
                random_state=SEED,
            ).fit(xa, rtr)
            sp_r[te] = line[te] + 0.5 * (mr.predict(xb) - mr.predict(xbn))
            sp_x[te] = line[te] + 0.5 * (mx.predict(X2[te]) - mx.predict(X2n[te]))
            sp_h[te] = line[te] + 0.5 * (mh.predict(xb) - mh.predict(xbn))

            xv_tr, mdv, muv, sdv = _imp_fit(Xv_all[tr])
            xv_te = _imp_app(Xv_all[te], mdv, muv, sdv)
            lvt = np.log(
                np.clip(np.abs(y[tr] - (line[tr] + mr.predict(xa))) / np.maximum(sc_ref[tr], 3.0), 0.15, 3.0)
            )
            vr = Ridge(alpha=800.0).fit(xv_tr, lvt)
            sp_vol[te] = np.exp(np.clip(vr.predict(xv_te) - float(np.mean(vr.predict(xv_tr))), -0.15, 0.15))

        pr = 0.45 * sp_r + 0.35 * sp_x + 0.20 * sp_h
        r_all = np.sqrt(np.mean((y - pr)[mask_sp] ** 2))
        r_ear = np.sqrt(np.mean((y - pr)[mask_sp & early_m] ** 2))
        scm = (
            minimize_scalar(
                lambda m_: float(
                    -np.mean(
                        t_dist.logpdf((y - pr)[mask_sp] / np.maximum(m_ * sc_ref[mask_sp], 3.0), df=18.0)
                        - np.log(np.maximum(m_ * sc_ref[mask_sp], 3.0))
                    )
                ),
                bounds=(0.7, 1.4),
                method="bounded",
            ).x
            * 1.015
        )
        scm_h = (
            minimize_scalar(
                lambda m_: float(
                    -np.mean(
                        t_dist.logpdf(
                            (y - pr)[mask_sp] / np.maximum(m_ * sc_ref[mask_sp] * sp_vol[mask_sp], 3.0),
                            df=18.0,
                        )
                        - np.log(np.maximum(m_ * sc_ref[mask_sp] * sp_vol[mask_sp], 3.0))
                    )
                ),
                bounds=(0.7, 1.4),
                method="bounded",
            ).x
            * 1.015
        )
        for tag, sc_v in (("hom", scm * sc_ref[mask_sp]), ("het", scm_h * sc_ref[mask_sp] * sp_vol[mask_sp])):
            sc = np.maximum(sc_v, 3.0)
            half = np.isclose(np.abs(line[mask_sp] * 2.0) % 2.0, 1.0)
            lo, hi = (
                np.where(half, line[mask_sp], line[mask_sp] - 0.5),
                np.where(half, line[mask_sp], line[mask_sp] + 0.5),
            )
            pa, ph = (
                t_dist.cdf((lo - pr[mask_sp]) / sc, df=18.0),
                1.0 - t_dist.cdf((hi - pr[mask_sp]) / sc, df=18.0),
            )
            pc = np.clip(ph / np.clip(ph + pa, 1e-12, None), 1e-6, 1.0 - 1e-6)
            yc = (y[mask_sp] > line[mask_sp]).astype(float)
            ll = float(-np.mean(yc * np.log(pc) + (1.0 - yc) * np.log(1.0 - pc)))
            hit = float(np.mean((pc >= 0.5) == (yc == 1.0)))
            print(
                f"  SP [{lbl:<22} {tag}] RMSE={r_all:.4f} (ND={r_ear:.4f}) LL={ll:.5f} Hit={hit * 100:.2f}%",
                flush=True,
            )

    _run_sp(X_base, mf_base, "V8 base only")
    _run_sp(X_both, mf_full, "V8 + V13 39 feats")

    # Moneyline comparison with new V13 Vol + Box features!
    sc_safe = np.maximum(sc_ref, 3.0)
    ew = np.exp(-np.maximum(n_min, 0.0) / 8.0)
    X_ml_v = np.column_stack(
        [np.abs(mf_full), sc_safe, np.log1p(np.maximum(n_min, 0.0)), ew, neut, np.abs(r_f - x_f), X_vol]
    )
    ml_vol = np.ones(len(y))
    for s in (2023, 2024, 2025, 2026):
        tr, te = (season < s) & (np.abs(y) > 1e-6), season == s
        xv_tr, mdv, muv, sdv = _imp_fit(X_ml_v[tr])
        xv_te = _imp_app(X_ml_v[te], mdv, muv, sdv)
        lvt = np.log(np.clip(np.abs(y[tr] - mf_full[tr]) / sc_safe[tr], 0.15, 3.0))
        vr = Ridge(alpha=600.0).fit(xv_tr, lvt)
        vh = HistGradientBoostingRegressor(
            max_depth=2,
            learning_rate=0.015,
            max_iter=100,
            min_samples_leaf=450,
            l2_regularization=30.0,
            random_state=SEED,
        ).fit(xv_tr, lvt)
        ml_vol[te] = np.exp(
            np.clip(
                (0.55 * vr.predict(xv_te) + 0.45 * vh.predict(xv_te))
                - float(np.mean(0.55 * vr.predict(xv_tr) + 0.45 * vh.predict(xv_tr))),
                -0.22,
                0.22,
            )
        )

    y_ml = (y[mask_ml] > 0).astype(float)
    for tag, mf_use, vv in (
        ("Base V8 S1 Homo t(18)", mf_base, np.ones_like(y)),
        ("V13 S1+Feats Homo t(18)", mf_full, np.ones_like(y)),
        ("V13 S1+Feats+Vol Hetero", mf_full, ml_vol),
    ):

        def _ml_nll(ps: np.ndarray, _mf: np.ndarray = mf_use, _vv: np.ndarray = vv) -> float:
            sc_l = np.maximum(ps[0] * sc_safe[mask_ml] * _vv[mask_ml], 3.0)
            p_l = np.clip(1.0 - t_dist.cdf(-_mf[mask_ml] / sc_l, df=ps[1]), 1e-6, 1.0 - 1e-6)
            return float(-np.mean(y_ml * np.log(p_l) + (1.0 - y_ml) * np.log(1.0 - p_l)))

        res_m = minimize(_ml_nll, np.array([1.05, 16.0]), bounds=[(0.7, 1.5), (6.0, 45.0)], method="L-BFGS-B")
        p = np.clip(
            1.0
            - t_dist.cdf(
                -mf_use[mask_ml] / np.maximum(res_m.x[0] * sc_safe[mask_ml] * vv[mask_ml], 3.0), df=res_m.x[1]
            ),
            1e-6,
            1.0 - 1e-6,
        )
        ll = float(-np.mean(y_ml * np.log(p) + (1.0 - y_ml) * np.log(1.0 - p)))
        br = float(np.mean((p - y_ml) ** 2))
        print(
            f"  ML [{tag:<26}] LL={ll:.5f} Brier={br:.5f} mult={res_m.x[0]:.3f} df={res_m.x[1]:.1f}",
            flush=True,
        )


def ablate_total(ext_df: pd.DataFrame) -> None:
    print("\n================ TOTAL V13 FEATURE ABLATION (<=2026 OOF) ================", flush=True)
    data = s10.load("total", 2026)
    df = data["df"].copy()
    df["event_id"] = df["event_id"].astype(str)
    df = df.merge(
        ext_df[["event_id", *V13_TOTAL_EXTRA_NAMES, *V13_VOL_EXTRA_NAMES]], on="event_id", how="left"
    )
    f_cols = [c for c in df.columns if c.startswith("alt_") and c != "alt_anchor"]
    v13_cols = list(V13_TOTAL_EXTRA_NAMES)
    vol_cols = list(V13_VOL_EXTRA_NAMES)

    y = df["y"].to_numpy(float)
    line = df["line_total"].to_numpy(float)
    base = df["alt_anchor"].to_numpy(float)
    n_min = df["n_min"].to_numpy(float)
    neut = df["neutral"].astype(float).to_numpy()
    season = df["season"].to_numpy(int)
    dates = df["game_date"].astype(str).to_numpy()
    early_m = np.array([int(d[5:7]) in (11, 12) for d in dates])
    mask_oof = np.isin(season, (2023, 2024, 2025, 2026))
    mask_tot = mask_oof & ~np.isnan(line) & ~np.isnan(y) & (np.abs(y - line) > 1e-6)

    X_base = df[f_cols].to_numpy(float)
    X_v13 = np.nan_to_num(df[v13_cols].to_numpy(float), 0.0)
    X_vol = np.nan_to_num(df[vol_cols].to_numpy(float), 0.0)
    X_both = np.column_stack([X_base, X_v13])

    def _run_t_s1(X: np.ndarray, lbl: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        s1_r, s1_x, s1_h = np.zeros_like(y), np.zeros_like(y), np.zeros_like(y)
        for s in (2023, 2024, 2025, 2026):
            tr, te = season < s, season == s
            res = (y - base)[tr]
            xa, md, mu, sd = _imp_fit(X[tr])
            xb = _imp_app(X[te], md, mu, sd)
            dec = np.power(0.88, np.maximum(s - season[tr] - 1, 0))
            s1_r[te] = Ridge(alpha=300.0).fit(xa, res, sample_weight=dec).predict(xb)
            s1_x[te] = (
                xgb.XGBRegressor(
                    max_depth=3,
                    learning_rate=0.025,
                    n_estimators=240,
                    min_child_weight=140,
                    subsample=0.8,
                    colsample_bytree=0.5,
                    reg_lambda=30.0,
                    random_state=SEED,
                    n_jobs=-1,
                    base_score=0.0,
                )
                .fit(np.column_stack([X[tr], base[tr], n_min[tr]]), res, sample_weight=dec)
                .predict(np.column_stack([X[te], base[te], n_min[te]]))
            )
            s1_h[te] = (
                HistGradientBoostingRegressor(
                    max_depth=3,
                    learning_rate=0.02,
                    max_iter=200,
                    min_samples_leaf=240,
                    l2_regularization=20.0,
                    random_state=SEED,
                )
                .fit(xa, res, sample_weight=dec)
                .predict(xb)
            )
        w = _opt_weights([s1_r[mask_oof], s1_x[mask_oof], s1_h[mask_oof]], (y - base)[mask_oof])
        mf_nt = base + w[0] * s1_r + w[1] * s1_x + w[2] * s1_h
        lv400 = tv.tracker_levels(season, dates, y - mf_nt, 400.0)
        lv150 = tv.tracker_levels(season, dates, y - mf_nt, 150.0)
        mf = mf_nt + np.where(mask_oof, 0.70 * lv400 + 0.30 * lv150, 0.0)
        r_all = np.sqrt(np.mean((y - mf)[mask_oof] ** 2))
        r_ear = np.sqrt(np.mean((y - mf)[mask_oof & early_m] ** 2))
        print(
            f"  S1 [{lbl:<26}] ALL RMSE={r_all:.4f} NOVDEC={r_ear:.4f} w={[round(float(z), 3) for z in w]}",
            flush=True,
        )
        return mf, s1_r, s1_x

    mf_base, _, _ = _run_t_s1(X_base, "V7 84 feats only")
    mf_full, _, _ = _run_t_s1(X_both, "V7 + V13 30 new feats")

    resid_t1 = (y - mf_base)[mask_oof]
    resid_ou = (y - line)[mask_tot]
    print("\n  Top V13 Total new features (correlation vs S1 residual & O/U residual):", flush=True)
    corrs = []
    for j, nm in enumerate(v13_cols):
        vj_all = X_v13[mask_oof, j]
        vj_ou = X_v13[mask_tot, j]
        c_s1 = float(np.corrcoef(vj_all, resid_t1)[0, 1]) if np.std(vj_all) > 1e-8 else 0.0
        c_ou = float(np.corrcoef(vj_ou, resid_ou)[0, 1]) if np.std(vj_ou) > 1e-8 else 0.0
        corrs.append((abs(c_ou) + abs(c_s1), nm, c_s1, c_ou))
    for _, nm, c_s1, c_ou in sorted(corrs, reverse=True)[:15]:
        print(f"    {nm:<30} corr(y-S1)={c_s1:+.4f}  corr(y-line)={c_ou:+.4f}", flush=True)

    def _run_tot2(X: np.ndarray, mf: np.ndarray, lbl: str) -> None:
        gap = mf - line
        ew = np.exp(-np.maximum(n_min, 0.0) / 8.0)
        X2 = np.column_stack(
            [
                line,
                np.log(np.maximum(line, 80.0)),
                gap,
                base - line,
                np.tanh(gap / 15.0),
                np.abs(gap),
                n_min,
                ew,
                neut,
                X,
            ]
        )
        Xv = np.column_stack([line, np.abs(gap), np.log1p(np.maximum(n_min, 0.0)), neut, X_vol])
        tr_r, tr_x, tr_et = np.full(len(y), np.nan), np.full(len(y), np.nan), np.full(len(y), np.nan)
        vol = np.ones(len(y))
        for s in (2023, 2024, 2025, 2026):
            tr = (season < s) & ~np.isnan(line) & ~np.isnan(y)
            te = (season == s) & ~np.isnan(line)
            dec = np.power(0.90, np.maximum(s - season[tr] - 1, 0))
            rtr = np.clip((y - line)[tr], -28.0, 28.0)
            xa, md, mu, sd = _imp_fit(X2[tr])
            xb = _imp_app(X2[te], md, mu, sd)
            mr = Ridge(alpha=2400.0).fit(xa, rtr, sample_weight=dec)
            mx = xgb.XGBRegressor(
                max_depth=2,
                learning_rate=0.015,
                n_estimators=220,
                min_child_weight=300,
                subsample=0.75,
                colsample_bytree=0.50,
                reg_lambda=45.0,
                random_state=SEED,
                n_jobs=-1,
                base_score=0.0,
            ).fit(X2[tr], rtr, sample_weight=dec)
            met = ExtraTreesRegressor(
                n_estimators=240,
                max_depth=5,
                min_samples_leaf=220,
                max_features=0.50,
                random_state=SEED,
                n_jobs=-1,
            ).fit(xa, rtr, sample_weight=dec)
            tr_r[te] = line[te] + mr.predict(xb)
            tr_x[te] = line[te] + mx.predict(X2[te])
            tr_et[te] = line[te] + met.predict(xb)
            xv_tr, mdv, muv, sdv = _imp_fit(Xv[tr])
            xv_te = _imp_app(Xv[te], mdv, muv, sdv)
            lvt = np.log(np.clip(np.abs(y[tr] - (line[tr] + mr.predict(xa))), 2.5, 45.0))
            vr = Ridge(alpha=700.0).fit(xv_tr, lvt)
            vh = HistGradientBoostingRegressor(
                max_depth=2,
                learning_rate=0.015,
                max_iter=100,
                min_samples_leaf=450,
                l2_regularization=30.0,
                random_state=SEED,
            ).fit(xv_tr, lvt)
            vol[te] = np.exp(
                np.clip(
                    (0.55 * vr.predict(xv_te) + 0.45 * vh.predict(xv_te))
                    - float(np.mean(0.55 * vr.predict(xv_tr) + 0.45 * vh.predict(xv_tr))),
                    -0.15,
                    0.16,
                )
            )

        pr = 0.60 * tr_et + 0.30 * tr_x + 0.10 * tr_r
        r_all = np.sqrt(np.mean((y - pr)[mask_tot] ** 2))
        r_ear = np.sqrt(np.mean((y - pr)[mask_tot & early_m] ** 2))
        scm = (
            minimize_scalar(
                lambda sc_: float(
                    -np.mean(
                        t_dist.logpdf((y - pr)[mask_tot] / np.maximum(sc_ * vol[mask_tot], 6.0), df=18.0)
                        - np.log(np.maximum(sc_ * vol[mask_tot], 6.0))
                    )
                ),
                bounds=(10.0, 25.0),
                method="bounded",
            ).x
            * 1.015
        )
        sc = np.maximum(scm * vol[mask_tot], 6.0)
        half = np.isclose(np.abs(line[mask_tot] * 2.0) % 2.0, 1.0)
        lo, hi = (
            np.where(half, line[mask_tot], line[mask_tot] - 0.5),
            np.where(half, line[mask_tot], line[mask_tot] + 0.5),
        )
        pu, po = (
            t_dist.cdf((lo - pr[mask_tot]) / sc, df=18.0),
            1.0 - t_dist.cdf((hi - pr[mask_tot]) / sc, df=18.0),
        )
        pc = np.clip(po / np.clip(po + pu, 1e-12, None), 1e-6, 1.0 - 1e-6)
        yo = (y[mask_tot] > line[mask_tot]).astype(float)
        ll = float(-np.mean(yo * np.log(pc) + (1.0 - yo) * np.log(1.0 - pc)))
        hit = float(np.mean((pc >= 0.5) == (yo == 1.0)))
        print(
            f"  TOT [{lbl:<22} het] RMSE={r_all:.4f} (ND={r_ear:.4f}) LL={ll:.5f} Hit={hit * 100:.2f}%",
            flush=True,
        )

    _run_tot2(X_base, mf_base, "V7 base only")
    _run_tot2(X_both, mf_full, "V7 + V13 30 feats")


if __name__ == "__main__":
    ext_df = extract_extra_features_pre_lock()
    ablate_spread_and_ml(ext_df)
    ablate_total(ext_df)
