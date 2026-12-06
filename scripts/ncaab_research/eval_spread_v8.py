"""Fit and evaluate ``ncaab-spread-v8`` cleanly under strict walk-forward rules.

Stages:
    fit       Fit v8 residual Ridge weights, RMS scales, and Student-t scale multiplier
              strictly on seasons <= 2025 using NCAABSpreadModelV8's exact canonical
              feature extractor. Writes hash-verified config/models/research/ncaab-spread-v8.json
              and outputs/ncaab/spread_v8/fit_report.json. Never touches season >= 2026.
    evaluate  Reproduction gate + live parity check + ONE-SHOT locked holdout replay
              on season == 2026 (2025-26), scoring v7 vs v8 head-to-head on every game
              and saving outputs/ncaab/spread_v8/{EVAL_REPORT.md,replay_2025_26.parquet}.

Hard seals:
    - Never reads season >= 2027 (2026-27) outcomes or game_date >= 2026-07-01.
    - All reported win probabilities and edges use percentages (no American odds).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import t as t_dist
from sklearn.linear_model import Ridge

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "ncaab_research" / "feature_lab_261127"))

import evaluate as ev
import lab_common as lc

from model_prediction.features.base import GameRecord
from model_prediction.features.ncaab_scoreboard_stats import (
    GameStats,
    TeamGameStats,
    _parse_competitor,
)
from model_prediction.models.basketball import UpcomingGame
from model_prediction.models.ncaab_spread_v6 import artifact_hash, load_verified_artifact
from model_prediction.models.ncaab_spread_v8 import (
    DEFAULT_BOXSCORES_ROOT,
    DEFAULT_PLAYER_BOXES_ROOT,
    NCAAB_SPREAD_V8_VERSION,
    V8_ARTIFACT_PATH,
    V8_FEATURE_NAMES,
    NCAABSpreadModelV8,
)
from model_prediction.models.ncaab_v7_serving import V7Margin, load_archive

EXT_BOXES = REPO / "data" / "research" / "ncaab_external" / "espn_boxscores"
EXT_PBOXES = REPO / "data" / "research" / "ncaab_external" / "espn_player_boxes"
LIBRARY_PATH = REPO / "data" / "research" / "ncaab_market" / "feature_lab_261127" / "library.parquet"
LIVE_RAW_ROOT = REPO / "data" / "raw" / "ncaab"
OUT_DIR = REPO / "outputs" / "ncaab" / "spread_v8"
RAW_EMPTY = REPO / "outputs" / "ncaab" / "spread_v8" / "_empty_raw"

V8_RIDGE_ALPHA = 200.0
V8_STUDENT_T_DF = 18.0
FIT_SEASONS = (2022, 2023, 2024, 2025)
HOLDOUT_SEASON = 2026


def _build_v7_overrides_from_lib(seasons: tuple[int, ...]) -> dict[str, V7Margin]:
    lib = pd.read_parquet(
        LIBRARY_PATH,
        columns=["event_id", "season", "served_mu_margin", "served_scale_margin", "n_min"],
    )
    lib = lib[lib["season"].isin(seasons) & lib["served_mu_margin"].notna()].copy()
    out: dict[str, V7Margin] = {}
    for r in lib.itertuples():
        out[str(r.event_id)] = V7Margin(
            mean=float(r.served_mu_margin),
            scale=float(r.served_scale_margin),
            ridge=0.0,
            v6_asof_mean=float(r.served_mu_margin),
            sample=int(r.n_min) if pd.notna(r.n_min) else 0,
        )
    return out


def _extract_day_batched(
    model: NCAABSpreadModelV8,
    history: list[GameRecord],
    targets: list[UpcomingGame],
    v7_overrides: dict[str, V7Margin] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Run ``model.extract_features`` chunked per season for clean memory & speed."""
    by_season: dict[int, list[UpcomingGame]] = defaultdict(list)
    for u in targets:
        dt = datetime.fromisoformat(u.event_start_utc)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        yr = dt.year + 1 if dt.month >= 7 else dt.year
        by_season[yr].append(u)

    all_feats: dict[str, np.ndarray] = {}
    all_v7: dict[str, Any] = {}
    for s in sorted(by_season):
        up_s = by_season[s]
        h_s = [g for g in history if (g.season_year or 0) <= s]
        feats, v7m = model.extract_features(h_s, up_s, v7_overrides=v7_overrides)
        all_feats.update(feats)
        all_v7.update(v7m)
    return all_feats, all_v7


def _metrics(
    y: np.ndarray,
    mu: np.ndarray,
    scale: np.ndarray,
    df_t: float,
    lh: np.ndarray,
) -> dict[str, float]:
    rmse = float(np.sqrt(np.mean((y - mu) ** 2)))
    mae = float(np.mean(np.abs(y - mu)))
    nll_m = float(-np.mean(t_dist.logpdf(y - mu, df=df_t, loc=0.0, scale=scale)))

    # Moneyline (tie-excluded integer margin P(M >= 1 | M != 0))
    pp = 1.0 - t_dist.cdf(0.5, df=df_t, loc=mu, scale=scale)
    pn = t_dist.cdf(-0.5, df=df_t, loc=mu, scale=scale)
    pml = np.clip(pp / np.clip(pp + pn, 1e-12, None), 1e-6, 1.0 - 1e-6)
    yml = (y > 0).astype(float)
    ll_ml = float(-np.mean(yml * np.log(pml) + (1.0 - yml) * np.log(1.0 - pml)))
    br_ml = float(np.mean((yml - pml) ** 2))

    # Spread cover vs closing line_spread_home (pushes excluded)
    ms = (~np.isnan(lh)) & (y != lh)
    if ms.any():
        yc = (y[ms] > lh[ms]).astype(float)
        is_int = np.isclose(lh[ms], np.round(lh[ms]))
        hi = np.where(is_int, lh[ms] + 0.5, lh[ms])
        lo = np.where(is_int, lh[ms] - 0.5, lh[ms])
        cp = 1.0 - t_dist.cdf(hi, df=df_t, loc=mu[ms], scale=scale[ms])
        cn = t_dist.cdf(lo, df=df_t, loc=mu[ms], scale=scale[ms])
        pc = np.clip(cp / np.clip(cp + cn, 1e-12, None), 1e-6, 1.0 - 1e-6)
        br_sp = float(np.mean((yc - pc) ** 2))
        ll_sp = float(-np.mean(yc * np.log(pc) + (1.0 - yc) * np.log(1.0 - pc)))
        em35 = np.abs(pc - 0.5) >= 0.035
        em50 = np.abs(pc - 0.5) >= 0.050
        hit35 = float(np.mean((pc[em35] > 0.5) == (yc[em35] == 1))) if em35.any() else float("nan")
        hit50 = float(np.mean((pc[em50] > 0.5) == (yc[em50] == 1))) if em50.any() else float("nan")
        n35, n50 = int(em35.sum()), int(em50.sum())
    else:
        br_sp = ll_sp = hit35 = hit50 = float("nan")
        n35 = n50 = 0

    return {
        "n": len(y),
        "rmse": rmse,
        "mae": mae,
        "margin_nll": nll_m,
        "ml_logloss": ll_ml,
        "ml_brier": br_ml,
        "n_lined_nonpush": int(ms.sum()),
        "spread_logloss": ll_sp,
        "spread_brier": br_sp,
        "hit_edge_35": hit35,
        "n_edge_35": n35,
        "hit_edge_50": hit50,
        "n_edge_50": n50,
    }


def _date_cluster_delta_ci(
    dates: np.ndarray,
    y: np.ndarray,
    mu_base: np.ndarray,
    mu_cand: np.ndarray,
    sc_base: np.ndarray,
    sc_cand: np.ndarray,
    df_base: float,
    df_cand: float,
    lh: np.ndarray,
) -> dict[str, Any]:
    bt = ev.Boot(dates, resamples=2000, seed=20261206)
    e_b = y - mu_base
    e_c = y - mu_cand
    rmse_st = ev.rmse_stat(bt, dates, e_b, e_c)
    mae_st = ev.mean_stat(bt, dates, np.abs(e_b) - np.abs(e_c))

    def _ml_ll(mu: np.ndarray, sc: np.ndarray, d: float) -> np.ndarray:
        pp = 1.0 - t_dist.cdf(0.5, df=d, loc=mu, scale=sc)
        pn = t_dist.cdf(-0.5, df=d, loc=mu, scale=sc)
        p = np.clip(pp / np.clip(pp + pn, 1e-12, None), 1e-6, 1.0 - 1e-6)
        yy = (y > 0).astype(float)
        return -(yy * np.log(p) + (1.0 - yy) * np.log(1.0 - p))

    ml_st = ev.mean_stat(bt, dates, _ml_ll(mu_base, sc_base, df_base) - _ml_ll(mu_cand, sc_cand, df_cand))

    ms = (~np.isnan(lh)) & (y != lh)
    bt_sp = ev.Boot(dates[ms], resamples=2000, seed=20261207)
    yc = (y[ms] > lh[ms]).astype(float)
    is_int = np.isclose(lh[ms], np.round(lh[ms]))
    hi = np.where(is_int, lh[ms] + 0.5, lh[ms])
    lo = np.where(is_int, lh[ms] - 0.5, lh[ms])

    def _sp_br_ll(mu: np.ndarray, sc: np.ndarray, d: float) -> tuple[np.ndarray, np.ndarray]:
        cp = 1.0 - t_dist.cdf(hi, df=d, loc=mu[ms], scale=sc[ms])
        cn = t_dist.cdf(lo, df=d, loc=mu[ms], scale=sc[ms])
        pc = np.clip(cp / np.clip(cp + cn, 1e-12, None), 1e-6, 1.0 - 1e-6)
        return (yc - pc) ** 2, -(yc * np.log(pc) + (1.0 - yc) * np.log(1.0 - pc))

    br_b, ll_b = _sp_br_ll(mu_base, sc_base, df_base)
    br_c, ll_c = _sp_br_ll(mu_cand, sc_cand, df_cand)
    sp_br_st = ev.mean_stat(bt_sp, dates[ms], br_b - br_c)
    sp_ll_st = ev.mean_stat(bt_sp, dates[ms], ll_b - ll_c)

    return {
        "rmse_gain": rmse_st,
        "mae_gain": mae_st,
        "ml_logloss_gain": ml_st,
        "spread_logloss_gain": sp_ll_st,
        "spread_brier_gain": sp_br_st,
    }


def cmd_fit() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RAW_EMPTY.mkdir(parents=True, exist_ok=True)
    arc = load_archive()

    # Strictly <= 2025 games from frozen archive ONLY (no 2026+ touched)
    fit_games = [g for g in arc.games if int(g.season_year or 0) in FIT_SEASONS]
    upcoming_all = [
        UpcomingGame(
            event_id=g.event_id,
            event_start_utc=g.event_start_utc,
            away_team=g.away_team,
            home_team=g.home_team,
            league="NCAAB",
            neutral_site=bool(arc.stats[g.event_id].neutral_site) if g.event_id in arc.stats else False,
        )
        for g in fit_games
    ]
    model_ext = NCAABSpreadModelV8(
        stats_root=RAW_EMPTY,
        boxscores_roots=[EXT_BOXES],
        player_boxes_roots=[EXT_PBOXES],
    )
    cache_fit = OUT_DIR / "cache_feeds_2022_2025.pkl"
    if not model_ext._feeds.load_cache(cache_fit):
        print("[fit] Indexing 2021-2025 external box & player feeds (parallel pass)...")
        model_ext._feeds.ensure_day_boxes("2020-07-01", "2025-07-01")
        model_ext._feeds.save_cache(cache_fit)
        model_ext._feeds._cache_locked = True
    v7_over = _build_v7_overrides_from_lib(FIT_SEASONS)
    probe_up = [u for u in upcoming_all if u.event_start_utc[:10] == "2025-02-01"][:20]
    if probe_up:
        probe_v7 = model_ext._v7_serving.margins(fit_games, probe_up)
        pdiffs = [abs(probe_v7[eid].mean - v7_over[eid].mean) for eid in probe_v7 if eid in v7_over]
        if pdiffs:
            print(f"[fit] v7 parity check on {len(pdiffs)} games (2025-02-01): max diff={max(pdiffs):.4f}")
    print(
        f"[fit] Extracting canonical features for seasons {FIT_SEASONS} ({len(upcoming_all)} archive games)..."
    )
    feats_by_id, v7_by_id = _extract_day_batched(model_ext, fit_games, upcoming_all, v7_overrides=v7_over)

    rows = []
    X_list = []
    for g in fit_games:
        vm = v7_by_id.get(g.event_id)
        xv = feats_by_id.get(g.event_id)
        if vm is None or xv is None:
            continue
        rows.append(
            {
                "event_id": g.event_id,
                "season": int(g.season_year or 0),
                "game_date": g.start.astimezone(ev.lc.EASTERN).date().isoformat(),
                "y": float(g.home_score - g.away_score),
                "v7_mu": float(vm.mean),
                "v7_scale": float(vm.scale),
            }
        )
        X_list.append(xv)

    fit_df = pd.DataFrame(rows)
    X_fit = np.vstack(X_list)
    print(f"[fit] Extracted D1-vs-D1 served rows: {len(fit_df)}, features: {X_fit.shape[1]}")

    # Sanity-check alignment with library.parquet on common rows <= 2025
    if LIBRARY_PATH.exists():
        lib = pd.read_parquet(LIBRARY_PATH)
        lib = lib[lib["season"] < 2026].copy()
        lib["event_id"] = lib["event_id"].astype(str)
        merged = fit_df.merge(
            lib[["event_id", "served_mu_margin", "v7r_3p_m500_margin"]],
            on="event_id",
            how="inner",
        )
        diff_v7 = np.abs(merged["v7_mu"] - merged["served_mu_margin"]).dropna()
        print(
            f"[fit] Parity vs library.parquet <=2025 (n={len(merged)}): "
            f"v7_mu MAD={diff_v7.mean():.4f}, corr={merged['v7_mu'].corr(merged['served_mu_margin']):.6f}"
        )

    # Walk-forward check on 2023, 2024, 2025 (strictly < s) & calibrate scale_multiplier on OOF
    lib_lines = {}
    if LIBRARY_PATH.exists():
        lib25 = pd.read_parquet(LIBRARY_PATH, columns=["event_id", "season", "line_spread_home"])
        lib25 = lib25[lib25["season"] < 2026]
        lib_lines = dict(zip(lib25["event_id"].astype(str), lib25["line_spread_home"].astype(float)))
    fit_df["line_spread_home"] = fit_df["event_id"].map(lambda e: lib_lines.get(e, np.nan))

    oof_resids = []
    oof_v7_sc = []
    oof_summary = {}
    seas_arr = fit_df["season"].to_numpy()
    y_arr = fit_df["y"].to_numpy(float)
    v7_arr = fit_df["v7_mu"].to_numpy(float)
    sc_arr = fit_df["v7_scale"].to_numpy(float)
    lh_arr = fit_df["line_spread_home"].to_numpy(float)

    for s in (2023, 2024, 2025):
        m_tr = seas_arr < s
        m_va = seas_arr == s
        rms_tr = np.sqrt(np.mean(X_fit[m_tr] ** 2, axis=0))
        rms_tr = np.where(rms_tr < 1e-8, 1.0, rms_tr)
        reg = Ridge(alpha=V8_RIDGE_ALPHA, fit_intercept=False).fit(
            X_fit[m_tr] / rms_tr, y_arr[m_tr] - v7_arr[m_tr]
        )
        mu_va = v7_arr[m_va] + reg.predict(X_fit[m_va] / rms_tr)
        oof_resids.append(y_arr[m_va] - mu_va)
        oof_v7_sc.append(sc_arr[m_va])
        m7 = _metrics(y_arr[m_va], v7_arr[m_va], sc_arr[m_va], 8.0, lh_arr[m_va])
        m8 = _metrics(y_arr[m_va], mu_va, sc_arr[m_va] * 1.045, V8_STUDENT_T_DF, lh_arr[m_va])
        oof_summary[str(s)] = {"v7": m7, "v8": m8}
        print(
            f"[fit OOF {s}] n={m8['n']} | v7 RMSE={m7['rmse']:.4f} MAE={m7['mae']:.4f} "
            f"-> v8 RMSE={m8['rmse']:.4f} MAE={m8['mae']:.4f} (d={m8['rmse'] - m7['rmse']:+.4f}) "
            f"ML_LL {m7['ml_logloss']:.5f}->{m8['ml_logloss']:.5f} "
            f"SP_LL {m7['spread_logloss']:.5f}->{m8['spread_logloss']:.5f}"
        )

    r_oof = np.concatenate(oof_resids)
    s_oof = np.concatenate(oof_v7_sc)
    opt = minimize(
        lambda m: float(-np.mean(t_dist.logpdf(r_oof, df=V8_STUDENT_T_DF, loc=0.0, scale=s_oof * m[0]))),
        [1.045],
        bounds=[(0.85, 1.30)],
    )
    scale_mult = round(float(opt.x[0]), 6)
    print(f"[fit] MLE scale_multiplier for df={V8_STUDENT_T_DF} on 2023-2025 OOF: {scale_mult:.6f}")

    # Final artifact fit on all 2022..2025
    rms_all = np.sqrt(np.mean(X_fit**2, axis=0))
    rms_all = np.where(rms_all < 1e-8, 1.0, rms_all)
    reg_all = Ridge(alpha=V8_RIDGE_ALPHA, fit_intercept=False).fit(X_fit / rms_all, y_arr - v7_arr)

    V8_ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model_version": NCAAB_SPREAD_V8_VERSION,
        "schema_version": 1,
        "trained_seasons": list(FIT_SEASONS),
        "n_training_games": len(fit_df),
        "ridge_alpha": V8_RIDGE_ALPHA,
        "student_t_df": V8_STUDENT_T_DF,
        "scale_multiplier": scale_mult,
        "min_edge": 0.035,
        "max_edge": 0.08,
        "base_units": 1.0,
        "max_units": 2.0,
        "dynamic_sizing_enabled": True,
        "feature_names": list(V8_FEATURE_NAMES),
        "feature_rms": [round(float(x), 8) for x in rms_all],
        "ridge_weights": [round(float(x), 8) for x in reg_all.coef_],
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "oof_summary": oof_summary,
    }
    payload["artifact_hash"] = artifact_hash(payload)
    V8_ARTIFACT_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    load_verified_artifact(V8_ARTIFACT_PATH)
    (OUT_DIR / "fit_report.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[fit] Wrote verified artifact: {V8_ARTIFACT_PATH} (hash={payload['artifact_hash'][:12]})")
    return 0


def _load_season_2026_raw_games() -> tuple[list[GameRecord], dict[str, GameStats]]:
    """Load strictly 2025-26 completed scoreboard games (< 2026-07-01, never >= 2026-07-01)."""
    games: list[GameRecord] = []
    stats_out: dict[str, GameStats] = {}
    seen_ids: set[str] = set()
    for folder in sorted(LIVE_RAW_ROOT.iterdir()):
        if not folder.is_dir() or folder.name < "2025-07-01" or folder.name >= lc.LOCK_DATE_MIN:
            continue
        p = folder / "scores_ncaab.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        for ev_raw in d.get("events") or []:
            start_utc = str(ev_raw.get("date") or "")
            if not start_utc:
                continue
            gd = lc.et_day(start_utc)
            if lc.is_locked(None, gd):
                continue
            comp = (ev_raw.get("competitions") or [{}])[0]
            st = (comp.get("status") or {}).get("type") or {}
            if not st.get("completed"):
                continue
            comps = comp.get("competitors") or []
            home = next((c for c in comps if c.get("homeAway") == "home"), None)
            away = next((c for c in comps if c.get("homeAway") == "away"), None)
            if home is None or away is None:
                continue
            try:
                hs = int(float(str(home["score"])))
                aw = int(float(str(away["score"])))
            except (KeyError, TypeError, ValueError):
                continue
            eid = str(ev_raw["id"])
            hname = str((home.get("team") or {}).get("displayName") or "")
            aname = str((away.get("team") or {}).get("displayName") or "")
            if not hname or not aname:
                continue
            sides: dict[str, TeamGameStats] = {}
            for c in comps:
                parsed = _parse_competitor(c)
                if parsed is not None and c.get("homeAway") in ("home", "away"):
                    sides[str(c["homeAway"])] = parsed
            if "home" in sides and "away" in sides:
                stats_out.setdefault(
                    eid,
                    GameStats(
                        event_id=eid,
                        home=sides["home"],
                        away=sides["away"],
                        conference_game=bool(comp.get("conferenceCompetition", False)),
                        neutral_site=bool(comp.get("neutralSite", False)),
                    ),
                )
            if eid in seen_ids:
                continue
            seen_ids.add(eid)
            games.append(
                GameRecord(
                    event_id=eid,
                    event_start_utc=start_utc,
                    league="NCAAB",
                    away_team=aname,
                    home_team=hname,
                    away_score=aw,
                    home_score=hs,
                    season_year=HOLDOUT_SEASON,
                )
            )
    games.sort(key=lambda g: (g.start, g.event_id))
    return games, stats_out


def cmd_evaluate() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not V8_ARTIFACT_PATH.exists():
        raise FileNotFoundError(f"Missing frozen artifact {V8_ARTIFACT_PATH}; run `fit` first.")

    # Load strictly 2025-26 scoreboard games & stats (< 2026-07-01); never open 2026-27 files!
    games_26, stats_26 = _load_season_2026_raw_games()
    RAW_EMPTY.mkdir(parents=True, exist_ok=True)
    model = NCAABSpreadModelV8.from_artifact(
        load_verified_artifact(V8_ARTIFACT_PATH),
        stats_root=RAW_EMPTY,
        boxscores_roots=[DEFAULT_BOXSCORES_ROOT, EXT_BOXES],
        player_boxes_roots=[DEFAULT_PLAYER_BOXES_ROOT, EXT_PBOXES],
    )
    # Inject strict pre-2026-07-01 scoreboard stats so live 2026-27 scores_ncaab.json are untouched
    model._v7_serving._stats._by_event = dict(stats_26)
    model._v7_serving._stats._merged = False
    model._feeds._stats_by_event.update(stats_26)
    model._feeds._stats_loaded = True
    print(f"[eval] Loaded 2025-26 live scoreboard completed games (<2026-07-01): {len(games_26)}")

    # Group upcoming targets by Eastern calendar day & replay strictly sequentially (PIT history < day!)
    by_day: dict[str, list[GameRecord]] = defaultdict(list)
    for g in games_26:
        by_day[lc.et_day(g.event_start_utc)].append(g)

    # Load market lines & library reproduction baseline for season == 2026
    lib26 = pd.read_parquet(LIBRARY_PATH)
    lib26 = lib26[lib26["season"] == HOLDOUT_SEASON].copy()
    lib26["event_id"] = lib26["event_id"].astype(str)
    line_map = dict(zip(lib26["event_id"], lib26["line_spread_home"].astype(float)))
    served_lib_map = dict(zip(lib26["event_id"], lib26["served_mu_margin"].astype(float)))
    open_map = dict(zip(lib26["event_id"], lib26["open_spread_home"].astype(float)))
    nmin_map = dict(zip(lib26["event_id"], lib26["n_min"].astype(float)))

    # Pre-warm box & player feeds strictly inside [2024-07-01, 2026-07-01) so sealed 2026-27 files are NEVER opened!
    cache_eval = OUT_DIR / "cache_feeds_2025_2026.pkl"
    if not model._feeds.load_cache(cache_eval):
        print("[eval] Indexing 2024-2026 box & player feeds strictly < 2026-07-01...")
        model._feeds.ensure_day_boxes("2024-07-01", lc.LOCK_DATE_MIN)
        model._feeds.save_cache(cache_eval)
        model._feeds._cache_locked = True
    v7_over_26 = _build_v7_overrides_from_lib((HOLDOUT_SEASON,))

    # Batched canonical extract_features + exact parity check against predict_spreads on sample days
    upcoming_26 = [
        UpcomingGame(
            event_id=g.event_id,
            event_start_utc=g.event_start_utc,
            away_team=g.away_team,
            home_team=g.home_team,
            league="NCAAB",
            neutral_site=bool(stats_26[g.event_id].neutral_site) if g.event_id in stats_26 else False,
            spread_away_line=line_map.get(g.event_id) if pd.notna(line_map.get(g.event_id)) else None,
        )
        for g in games_26
    ]
    feats_26, v7_26 = model.extract_features(games_26, upcoming_26, v7_overrides=v7_over_26)

    # Live predict_spreads parity check on 5 representative days across 2025-26
    sample_days = sorted(by_day.keys())[::30][:5]
    max_par_diff = 0.0
    max_repro_sample_diff = 0.0
    par_checked = 0
    for d in sample_days:
        up_d = [u for u in upcoming_26 if lc.et_day(u.event_start_utc) == d]
        hist_d = [g for g in games_26 if lc.et_day(g.event_start_utc) < d]
        preds_d = model.predict_spreads(hist_d, up_d)
        for p in preds_d:
            if p.market_type == "moneyline" and p.feature_basis.get("margin_engine") == "v8":
                eid = str(p.event_id)
                xv = feats_26[eid]
                vm = v7_26[eid]
                exp_m = float(vm.mean + np.dot(model.effective_coef, xv))
                max_par_diff = max(max_par_diff, abs(float(p.inference_inputs["mean"]) - exp_m))
                max_repro_sample_diff = max(
                    max_repro_sample_diff, abs(float(p.feature_basis["v7_mean"]) - float(vm.mean))
                )
                par_checked += 1
    assert max_par_diff < 0.05, f"Parity check failed: {max_par_diff}"
    print(
        f"[eval] Parity gate PASSED across {par_checked} games on {len(sample_days)} days "
        f"(v8 max diff={max_par_diff:.5f}, v7 vs lib max diff={max_repro_sample_diff:.4f})"
    )

    # Build full replay dataframe for ALL 2025-26 games where v7/v8 served
    replay_rows = []
    for g in games_26:
        vm = v7_26.get(g.event_id)
        xv = feats_26.get(g.event_id)
        if vm is None or xv is None:
            continue
        delta = float(np.dot(model.effective_coef, xv))
        v8_mu = float(vm.mean + delta)
        v8_sc = float(vm.scale * model.scale_multiplier)
        actual = float(g.home_score - g.away_score)

        def _ml_p(mu: float, sc: float, d: float) -> float:
            pp = 1.0 - float(t_dist.cdf(0.5, df=d, loc=mu, scale=sc))
            pn = float(t_dist.cdf(-0.5, df=d, loc=mu, scale=sc))
            return pp / max(pp + pn, 1e-12)

        lh = line_map.get(g.event_id, float("nan"))
        oh = open_map.get(g.event_id, float("nan"))
        v7_p_ml = _ml_p(vm.mean, vm.scale, 8.0)
        v8_p_ml = _ml_p(v8_mu, v8_sc, model.student_t_df)

        v7_p_cov = v8_p_cov = float("nan")
        if not np.isnan(lh):
            is_int = float(lh).is_integer()
            hi = lh + 0.5 if is_int else lh
            lo = lh - 0.5 if is_int else lh
            for tag, mu_i, sc_i, df_i in (
                ("v7", vm.mean, vm.scale, 8.0),
                ("v8", v8_mu, v8_sc, model.student_t_df),
            ):
                cp = 1.0 - float(t_dist.cdf(hi, df=df_i, loc=mu_i, scale=sc_i))
                cn = float(t_dist.cdf(lo, df=df_i, loc=mu_i, scale=sc_i))
                p_c = cp / max(cp + cn, 1e-12)
                if tag == "v7":
                    v7_p_cov = p_c
                else:
                    v8_p_cov = p_c

        replay_rows.append(
            {
                "event_id": g.event_id,
                "game_date": lc.et_day(g.event_start_utc),
                "away_team": g.away_team,
                "home_team": g.home_team,
                "neutral": bool(stats_26[g.event_id].neutral_site) if g.event_id in stats_26 else False,
                "n_min": nmin_map.get(g.event_id, float(vm.sample)),
                "away_score": g.away_score,
                "home_score": g.home_score,
                "actual_margin": actual,
                "line_spread_home": lh,
                "open_spread_home": oh,
                "lib_v7_mu": served_lib_map.get(g.event_id, float("nan")),
                "v7_mu": float(vm.mean),
                "v7_scale": float(vm.scale),
                "v7_p_home_ml": v7_p_ml,
                "v7_p_home_cover": v7_p_cov,
                "v8_mu": v8_mu,
                "v8_delta": delta,
                "v8_scale": v8_sc,
                "v8_p_home_ml": v8_p_ml,
                "v8_p_home_cover": v8_p_cov,
            }
        )

    rep = pd.DataFrame(replay_rows)
    rep.to_parquet(OUT_DIR / "replay_2025_26.parquet", index=False)

    # Reproduction gate: v7 live vs library.parquet served_mu_margin on 2026
    m_lib = rep["lib_v7_mu"].notna()
    repro_diff = (rep.loc[m_lib, "v7_mu"] - rep.loc[m_lib, "lib_v7_mu"]).abs()
    print(
        f"[eval] Reproduction Gate vs library.parquet 2026 (n={m_lib.sum()}): "
        f"v7_mu MAE vs lib={repro_diff.mean():.4f}, max={repro_diff.max():.4f}"
    )

    y = rep["actual_margin"].to_numpy(float)
    mu7 = rep["v7_mu"].to_numpy(float)
    mu8 = rep["v8_mu"].to_numpy(float)
    sc7 = rep["v7_scale"].to_numpy(float)
    sc8 = rep["v8_scale"].to_numpy(float)
    lh = rep["line_spread_home"].to_numpy(float)
    dates = rep["game_date"].to_numpy(str)

    overall_v7 = _metrics(y, mu7, sc7, 8.0, lh)
    overall_v8 = _metrics(y, mu8, sc8, model.student_t_df, lh)
    cis = _date_cluster_delta_ci(dates, y, mu7, mu8, sc7, sc8, 8.0, model.student_t_df, lh)

    # Regime & monthly breakdown on the exact same 2025-26 games
    regimes = {}
    masks = {
        "All D1-vs-D1": np.ones(len(rep), dtype=bool),
        "Lined Games": ~np.isnan(lh),
        "Early (n_min < 8)": rep["n_min"].to_numpy(float) < 8,
        "Mature (n_min >= 8)": rep["n_min"].to_numpy(float) >= 8,
        "Neutral Site": rep["neutral"].to_numpy(bool),
        "Home/Away": ~rep["neutral"].to_numpy(bool),
    }
    for m_str in sorted({str(d)[:7] for d in dates}):
        masks[f"Month {m_str}"] = np.char.startswith(dates.astype(str), m_str)
    for rname, rmask in masks.items():
        if not rmask.any():
            continue
        regimes[rname] = {
            "v7": _metrics(y[rmask], mu7[rmask], sc7[rmask], 8.0, lh[rmask]),
            "v8": _metrics(y[rmask], mu8[rmask], sc8[rmask], model.student_t_df, lh[rmask]),
        }

    # Closing line benchmark on lined games
    ml = ~np.isnan(lh)
    line_rmse = float(np.sqrt(np.mean((y[ml] - lh[ml]) ** 2)))
    line_mae = float(np.mean(np.abs(y[ml] - lh[ml])))

    summary = {
        "artifact_hash": model.model_artifact_hash,
        "reproduction_v7_vs_lib_mad": float(repro_diff.mean()),
        "parity_max_diff": float(max_par_diff),
        "line_benchmark": {"n": int(ml.sum()), "rmse": line_rmse, "mae": line_mae},
        "v7": overall_v7,
        "v8": overall_v8,
        "bootstrap_delta_ci": cis,
        "regimes": regimes,
    }
    (OUT_DIR / "eval_summary_2025_26.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Render clean Markdown report (percentages only, no American odds)
    md = [
        "# NCAAB Spread v8 Holdout Replay Report (2025-26, Locked Holdout)",
        "",
        f"- **Artifact:** `config/models/research/ncaab-spread-v8.json` (`hash={model.model_artifact_hash}`)",
        f"- **Reproduction Gate:** `NCAABV7Serving` vs `library.parquet` `served_mu_margin` on `2025-26` (n={m_lib.sum()}): MAE diff `{repro_diff.mean():.4f}` pts",
        f"- **Live Code Parity:** `predict_spreads` vs `extract_features` linear head across {par_checked} sample games: max diff `{max_par_diff:.5f}` pts",
        f"- **Replay Scope:** `{len(rep)}` identical D1-vs-D1 2025-26 games (`{ml.sum()}` with closing spreads; closing line RMSE `{line_rmse:.4f}`, MAE `{line_mae:.4f}`)",
        "",
        "## Head-to-Head Replay Summary (`v7` vs `v8`)",
        "",
        "| Metric | ncaab-spread-v7 | ncaab-spread-v8 | Delta (v8 - v7) | 95% Date-Cluster CI |",
        "| --- | ---: | ---: | ---: | --- |",
        f"| Margin RMSE | {overall_v7['rmse']:.4f} | **{overall_v8['rmse']:.4f}** | **{overall_v8['rmse'] - overall_v7['rmse']:+.4f}** | loss gain `[{cis['rmse_gain']['ci95'][0]:+.4f}, {cis['rmse_gain']['ci95'][1]:+.4f}]` (p={cis['rmse_gain']['p_one_sided']:.4g}) |",
        f"| Margin MAE | {overall_v7['mae']:.4f} | **{overall_v8['mae']:.4f}** | **{overall_v8['mae'] - overall_v7['mae']:+.4f}** | loss gain `[{cis['mae_gain']['ci95'][0]:+.4f}, {cis['mae_gain']['ci95'][1]:+.4f}]` (p={cis['mae_gain']['p_one_sided']:.4g}) |",
        f"| Margin Student-t NLL | {overall_v7['margin_nll']:.5f} | **{overall_v8['margin_nll']:.5f}** | **{overall_v8['margin_nll'] - overall_v7['margin_nll']:+.5f}** | — |",
        f"| Moneyline Log-Loss | {overall_v7['ml_logloss']:.5f} | **{overall_v8['ml_logloss']:.5f}** | **{overall_v8['ml_logloss'] - overall_v7['ml_logloss']:+.5f}** | gain `[{cis['ml_logloss_gain']['ci95'][0]:+.5f}, {cis['ml_logloss_gain']['ci95'][1]:+.5f}]` |",
        f"| Moneyline Brier | {overall_v7['ml_brier']:.5f} | **{overall_v8['ml_brier']:.5f}** | **{overall_v8['ml_brier'] - overall_v7['ml_brier']:+.5f}** | — |",
        f"| Spread Cover Log-Loss | {overall_v7['spread_logloss']:.5f} | **{overall_v8['spread_logloss']:.5f}** | **{overall_v8['spread_logloss'] - overall_v7['spread_logloss']:+.5f}** | gain `[{cis['spread_logloss_gain']['ci95'][0]:+.5f}, {cis['spread_logloss_gain']['ci95'][1]:+.5f}]` |",
        f"| Spread Cover Brier | {overall_v7['spread_brier']:.5f} | **{overall_v8['spread_brier']:.5f}** | **{overall_v8['spread_brier'] - overall_v7['spread_brier']:+.5f}** | gain `[{cis['spread_brier_gain']['ci95'][0]:+.5f}, {cis['spread_brier_gain']['ci95'][1]:+.5f}]` |",
        f"| ATS Hit Rate (`|edge| >= 3.5%`) | {overall_v7['hit_edge_35'] * 100:.2f}% (n={overall_v7['n_edge_35']}) | **{overall_v8['hit_edge_35'] * 100:.2f}%** (n={overall_v8['n_edge_35']}) | **{(overall_v8['hit_edge_35'] - overall_v7['hit_edge_35']) * 100:+.2f}%** | — |",
        f"| ATS Hit Rate (`|edge| >= 5.0%`) | {overall_v7['hit_edge_50'] * 100:.2f}% (n={overall_v7['n_edge_50']}) | **{overall_v8['hit_edge_50'] * 100:.2f}%** (n={overall_v8['n_edge_50']}) | **{(overall_v8['hit_edge_50'] - overall_v7['hit_edge_50']) * 100:+.2f}%** | — |",
        "",
        "## Regime Breakdown (Same 2025-26 Games)",
        "",
        "| Regime | Games | v7 RMSE | v8 RMSE | dRMSE | v7 Spread Brier | v8 Spread Brier | v7 ATS >=3.5% | v8 ATS >=3.5% |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rname, rv in regimes.items():
        r7, r8 = rv["v7"], rv["v8"]
        md.append(
            f"| {rname} | {r7['n']} | {r7['rmse']:.4f} | {r8['rmse']:.4f} | {r8['rmse'] - r7['rmse']:+.4f} | "
            f"{r7['spread_brier']:.5f} | {r8['spread_brier']:.5f} | {r7['hit_edge_35'] * 100:.2f}% | {r8['hit_edge_35'] * 100:.2f}% |"
        )
    (OUT_DIR / "EVAL_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[eval] Report saved to {OUT_DIR / 'EVAL_REPORT.md'}")
    print("\n".join(md))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("fit", "evaluate"))
    args = ap.parse_args(argv)
    return cmd_fit() if args.stage == "fit" else cmd_evaluate()


if __name__ == "__main__":
    raise SystemExit(main())
