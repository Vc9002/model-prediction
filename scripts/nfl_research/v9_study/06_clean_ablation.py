"""Clean, like-for-like NFL structural ablation with paired bootstrap CIs (2016-2024 only).

Why this exists: the earlier 02/04/05 scripts mixed variants across scripts, used observed
game-time weather/roof that live pricing cannot see before kickoff, and chose two features
(is_den_home, is_home_modern) after looking at evaluation residuals. This script rebuilds
the point-in-time dataset with max_season=2024, walk-forward evaluates 2017-2024 (each season
is fit on seasons strictly before it), and scores EVERY variant on the IDENTICAL rows.

Locked holdout: 2025-2026 games are never loaded or evaluated. The parquet files are read
lazily with a season <= 2024 filter, and the script asserts this before and after building.

Hyperparameters are fixed for every variant and are not tuned on the evaluation seasons:
Joint Ridge half-life 140 days (the builder in 05), RidgeCV alphas from 05's wf_ridge
(selected inside each training window only).

Market lines are not used as features or as a target anywhere here.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "src"))

from model_prediction.calibration import calibration_metrics
from model_prediction.features.multi_sport_weather import NFL_TEAM_VENUES

DATA_DIR = REPO / "outputs" / "nfl_research" / "v9_study"
WEATHER_FILE = REPO / "data" / "weather" / "nfl_historical.jsonl"
OPENERS_FILE = REPO / "data" / "research" / "nfl_openers" / "openers_parsed.json"

MAX_SEASON = 2024  # 2025-2026 is a locked holdout
EVAL_SEASONS = list(range(2017, 2025))
N_BOOT = 5000
BOOT_SEED = 20261206
ALPHAS = (10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0)  # 05's wf_ridge grid, picked on train only

# Features chosen after looking at evaluation residuals: excluded everywhere (reference rows
# that include is_home_modern are labelled UNCLEAN).
POST_HOC = ("is_den_home", "is_home_modern")

ELO_COLS = ["is_home", "elo_diff"]
# 04's cols_sp_full minus is_home_modern.
JR_FULL_MARGIN = [
    "is_home", "elo_diff", "ridge_marg_slow", "ridge_marg_fast", "ridge_net_epa", "ridge_net_sr",
    "pts_off_def_diff", "pass_diff", "rush_diff", "sr_diff", "exp_diff", "rz_diff", "sack_diff",
    "qb_epa_diff", "qb_cpoe_diff", "qb_change_diff", "to_luck_diff", "fg_oe_diff", "pen_yds_diff",
    "rest_diff", "bye_diff", "short_week_diff",
]  # fmt: skip
# 05's sp_cols minus is_home_modern.
RICH_MARGIN = [
    "is_home", "elo_diff", "elo_fast_diff",
    "ridge_marg_slow", "ridge_marg_fast", "ridge_net_epa", "ridge_net_nypp", "ridge_net_sr",
    "pts_off_def_diff", "pass_diff", "rush_diff", "nypa_diff", "ypc_diff", "sr_diff", "exp_diff",
    "rz_diff", "sack_diff", "hits_diff", "funnel_diff",
    "qb_epa_diff", "qb_cpoe_diff", "qb_change_diff",
    "to_luck_diff", "int_luck_diff", "scoring_luck_diff", "fg_oe_diff", "pen_yds_diff",
    "rest_diff", "bye_diff", "short_week_diff", "travel_1000km", "eastbound_tz",
]  # fmt: skip

# 02's pts-only total model, exactly as written there (includes the OBSERVED is_dome).
PTS_ONLY_02 = ["league_pts_baseline", "pts_proj_sum", "is_dome"]
PTS_ONLY_NO_DOME = ["league_pts_baseline", "pts_proj_sum"]
# 04's cols_tot_full with every weather / roof column removed.
JR_TOTAL_NOWX = [
    "recent_tot_base", "pts_proj_sum_c", "pass_sum", "rush_sum", "sr_sum", "exp_sum", "rz_sum",
    "sack_sum", "pace_sum", "qb_epa_sum", "abs_marg_struct", "is_div", "is_playoffs",
    "any_short_week", "any_bye",
]  # fmt: skip
OBS_WX = ["is_dome", "wind_ex10", "wind_ex15", "cold_ex40"]  # observed game-time values
# 05's tot_cols with weather/roof/Denver/turf-out columns removed, plus a roof-independent turf flag.
RICH_TOTAL_CLEAN = [
    "recent_tot_base", "pts_proj_sum_c", "pass_sum", "rush_sum", "nypa_sum", "ypc_sum", "sr_sum",
    "exp_sum", "rz_sum", "sack_sum", "pace_sum", "qb_epa_sum", "scoring_luck_sum",
    "abs_marg_struct", "is_div", "is_playoffs", "any_short_week", "any_bye", "is_turf",
]  # fmt: skip


def _load_module(stem: str) -> Any:
    spec = importlib.util.spec_from_file_location(f"v9_{stem}", HERE / f"{stem}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _read_locked(name: str) -> pl.DataFrame:
    """Read a parquet lazily so rows after MAX_SEASON never reach memory."""
    return pl.scan_parquet(DATA_DIR / name).filter(pl.col("season") <= MAX_SEASON).collect()


def _roofed_stadiums() -> set[str]:
    """Stadiums live pricing treats as indoor: NFL_TEAM_VENUES is_indoor (fixed AND retractable).

    Historical names/venues the live catalog does not carry are added so the flag is a pure
    stadium property known before kickoff: University of Phoenix Stadium (State Farm Stadium's
    old name), Georgia Dome, Edward Jones Dome (retired fixed domes), Mercedes-Benz Superdome
    (Caesars Superdome's old name).
    """
    names = {v.venue_name for v in NFL_TEAM_VENUES.values() if v.is_indoor}
    names |= {
        "University of Phoenix Stadium",
        "Georgia Dome",
        "Edward Jones Dome",
        "Mercedes-Benz Superdome",
    }
    return names


def _assert_locked(df: pl.DataFrame, label: str) -> None:
    mx = int(df["season"].max())  # type: ignore[arg-type]
    assert mx <= MAX_SEASON, f"{label}: season {mx} > {MAX_SEASON} (locked holdout)"


def build_dataset(use_cache: bool) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Build (or reload) the 05 and 02 PIT frames, then join them on game_id.

    Each expensive frame is written to its own cache file the moment it is built, before any
    join or assertion, so a later bug never costs a rebuild when rerun with --use-cache.
    """
    c05 = DATA_DIR / "06_cache_05_rich.parquet"
    c02 = DATA_DIR / "06_cache_02_pts.parquet"
    schedule = _read_locked("schedule_2015_2026.parquet")
    team_games = _read_locked("team_games_2015_2026.parquet")
    qb_games = _read_locked("qb_games_2015_2026.parquet")
    for lab, fr in (("schedule", schedule), ("team_games", team_games), ("qb_games", qb_games)):
        _assert_locked(fr, lab)

    info: dict[str, Any] = {}
    t0 = time.time()
    if use_cache and c02.exists():
        f02 = pl.read_parquet(c02)
    else:
        m02 = _load_module("02_pit_features_and_ablation")
        print("Building 02 PIT features (pts-only baseline inputs)...", flush=True)
        rows02 = m02.compute_pit_feature_table(schedule, team_games, qb_games, max_season=MAX_SEASON)
        f02 = pl.DataFrame(rows02).select(
            [
                "game_id",
                "season",
                "league_pts_baseline",
                "pts_proj_sum",
                pl.col("is_dome").alias("is_dome_02"),
            ]
        )
        f02.write_parquet(c02)
        print(f"  02 build: {time.time() - t0:.0f}s, rows {f02.height}", flush=True)
    t1 = time.time()
    if use_cache and c05.exists():
        df = pl.read_parquet(c05)
        info["dataset_source"] = "cache"
    else:
        m05 = _load_module("05_feature_engineering_and_apples_to_apples")
        print("Building 05 rich PIT dataset (2016-2024), halflife 140 slow margin ridge...", flush=True)
        df = m05.build_rich_dataset(schedule, team_games, qb_games, max_season=MAX_SEASON)
        df.write_parquet(c05)
        print(f"  05 build: {time.time() - t1:.0f}s, shape {df.shape}", flush=True)
        info["dataset_source"] = "fresh build"

    # 02 also emits its 2015 warm-up rows; 05 starts at 2016.
    f02 = f02.filter(pl.col("season") >= 2016).drop("season")
    assert f02.height == df.height and set(f02["game_id"]) == set(df["game_id"]), (
        "02 and 05 do not cover the identical game set"
    )
    df = df.join(f02, on="game_id", how="inner")
    assert df.height == f02.height
    assert (df["is_dome_02"] == df["is_dome"]).all(), "02 and 05 disagree on observed is_dome"
    df = df.drop("is_dome_02")

    sched_cols = schedule.select(["game_id", "stadium", "roof", "surface"])
    df = df.join(sched_cols, on="game_id", how="left")
    df = df.with_columns(
        pl.col("stadium").is_in(sorted(_roofed_stadiums())).cast(pl.Float64).alias("dome_live"),
        pl.col("surface")
        .fill_null("")
        .str.to_lowercase()
        .str.contains("turf")
        .cast(pl.Float64)
        .alias("is_turf"),
    )
    # Polars does not guarantee row order after a join; walk_forward concatenates by season
    # while y is read in frame order, so pin one chronological order.
    df = df.sort(["season", "gameday", "game_id"])
    assert df["game_id"].n_unique() == df.height
    assert (df["season"].diff().drop_nulls() >= 0).all()

    _assert_locked(df, "dataset")
    assert df["season"].min() >= 2016
    info["rows_2016_2024"] = df.height

    # Dome-flag diagnostics against the observed roof label.
    d = df.filter(pl.col("season") >= 2017)
    info["dome_live_vs_observed_roof"] = {
        f"{int(r['dome_live'])}|{r['roof']}": int(r["n"])
        for r in d.group_by(["dome_live", "roof"]).len().rename({"len": "n"}).iter_rows(named=True)
    }
    info["n_roof_open_games_2017_2024"] = int((d["roof"] == "open").sum())
    return df, info


def walk_forward(
    df: pl.DataFrame, cols: list[str], target: str, *, fit_intercept: bool, allow_post_hoc: bool = False
) -> np.ndarray:
    """Season-expanding ridge. Returns predictions for seasons 2017-2024 in df order."""
    bad = [c for c in cols if c in POST_HOC]
    assert allow_post_hoc or not bad, f"post-hoc features present: {bad}"
    out = []
    for s in EVAL_SEASONS:
        tr = df.filter(pl.col("season") < s)
        te = df.filter(pl.col("season") == s)
        sc = StandardScaler(with_mean=fit_intercept)
        x_tr = sc.fit_transform(tr.select(cols).to_numpy())
        x_te = sc.transform(te.select(cols).to_numpy())
        m = RidgeCV(alphas=ALPHAS, fit_intercept=fit_intercept)
        m.fit(x_tr, tr[target].to_numpy())
        out.append(m.predict(x_te))
    return np.concatenate(out)


def reg_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float | int]:
    e = y - p
    return {
        "n": len(y),
        "mae": float(np.mean(np.abs(e))),
        "rmse": float(np.sqrt(np.mean(e**2))),
        "bias": float(np.mean(p - y)),
    }


def make_boot_idx(n: int) -> np.ndarray:
    rng = np.random.default_rng(BOOT_SEED)
    return rng.integers(0, n, size=(N_BOOT, n), dtype=np.int32)


def paired_compare(
    loss_v: np.ndarray, loss_b: np.ndarray, seasons: np.ndarray, idx: np.ndarray
) -> dict[str, Any]:
    """Paired bootstrap of mean(loss_v - loss_b); negative = variant better."""
    d = loss_v - loss_b
    means = np.empty(N_BOOT)
    step = 500
    for i in range(0, N_BOOT, step):
        means[i : i + step] = d[idx[i : i + step]].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    per = {int(s): float(d[seasons == s].mean()) for s in sorted(set(seasons.tolist()))}
    return {
        "diff": float(d.mean()),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "ci_excludes_zero": bool(lo > 0 or hi < 0),
        "boot_share_variant_better": float(np.mean(means < 0)),
        "per_season_diff": per,
        "seasons_variant_better": int(sum(1 for v in per.values() if v < 0)),
        "n_seasons": len(per),
    }


def win_probs(
    pred_margin: np.ndarray, y_win: np.ndarray, seasons: np.ndarray, non_tie: np.ndarray
) -> np.ndarray:
    """04's approach: per season s >= 2018, logistic map (C=10) of predicted margin to home win,
    fit on earlier seasons' out-of-fold predictions (non-ties). Returns probs for the test mask."""
    out = []
    for s in range(2018, 2025):
        tr = (seasons < s) & non_tie
        te = (seasons == s) & non_tie
        lr = LogisticRegression(C=10.0)
        lr.fit(pred_margin[tr].reshape(-1, 1), y_win[tr])
        out.append(lr.predict_proba(pred_margin[te].reshape(-1, 1))[:, 1])
    return np.concatenate(out)


def opener_join_check(df_ev: pl.DataFrame) -> dict[str, Any]:
    """Quantify the 04 opener-join bug. Key lookups for our 2017-2024 rows only; no evaluation.

    Counts only entries with BOTH spread_open and total_open present (some entries are just
    {'season': ...}).
    """
    openers = json.loads(OPENERS_FILE.read_text(encoding="utf-8"))

    def _complete(key: str) -> bool:
        o = openers.get(key)
        return bool(o) and o.get("spread_open") is not None and o.get("total_open") is not None

    by_espn: dict[int, int] = {}
    by_game_id: dict[int, int] = {}
    for r in df_ev.select(["season", "game_id", "espn"]).iter_rows(named=True):
        s = int(r["season"])
        if _complete(r["espn"]):
            by_espn[s] = by_espn.get(s, 0) + 1
        if _complete(r["game_id"]):
            by_game_id[s] = by_game_id.get(s, 0) + 1
    return {
        "rows_checked": df_ev.height,
        "complete_matches_via_espn_id": sum(by_espn.values()),
        "complete_matches_via_espn_id_by_season": dict(sorted(by_espn.items())),
        "complete_matches_via_nflverse_game_id": sum(by_game_id.values()),
        "note": "openers_parsed.json is keyed by ESPN event id; 04 joined on nflverse game_id. "
        "No opener or other market line is used in any model or comparison in this script.",
    }


def forecast_weather_coverage(df_ev: pl.DataFrame) -> dict[str, Any]:
    """How many 2017-2024 games could have a pre-kickoff Open-Meteo forecast from the live file."""
    n_total = 0
    years: dict[str, int] = {}
    n_fc_le_2024 = 0
    if WEATHER_FILE.exists():
        for line in WEATHER_FILE.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            n_total += 1
            yr = str(rec.get("date", ""))[:4]
            years[yr] = years.get(yr, 0) + 1
            if rec.get("source") == "open_meteo:forecast" and yr.isdigit() and int(yr) <= MAX_SEASON:
                n_fc_le_2024 += 1
    return {
        "weather_file": str(WEATHER_FILE.relative_to(REPO)),
        "records_total": n_total,
        "records_by_year": years,
        "forecast_records_dated_2024_or_earlier": n_fc_le_2024,
        "eval_games_2017_2024": df_ev.height,
        "eval_games_with_prekickoff_forecast": n_fc_le_2024,
        "built": False,
        "reason": (
            "The live Open-Meteo forecast capture file only holds 2026-dated records, so no "
            "2016-2024 game has a pre-kickoff forecast. The 2026 games are in the locked holdout "
            "and were not loaded. A forecast-vs-no-weather comparison on this window cannot be built "
            "without archiving historical forecasts first."
        ),
    }


def fmt(x: float, nd: int = 4) -> str:
    return f"{x:.{nd}f}"


def reg_table(names: list[str], res: dict[str, Any], base: str, comps: dict[str, Any]) -> list[str]:
    lines = [
        "| Variant | N | MAE | RMSE | Bias | MAE diff vs baseline | 95% CI | CI excludes 0 | Seasons better |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for nm in names:
        m = res[nm]
        if nm == base:
            lines.append(
                f"| {nm} (BASELINE) | {m['n']} | {fmt(m['mae'])} | {fmt(m['rmse'])} | {m['bias']:+.4f} | - | - | - | - |"
            )
            continue
        c = comps[nm]
        lines.append(
            f"| {nm} | {m['n']} | {fmt(m['mae'])} | {fmt(m['rmse'])} | {m['bias']:+.4f} | "
            f"{c['diff']:+.4f} | [{c['ci_lo']:+.4f}, {c['ci_hi']:+.4f}] | "
            f"{'YES' if c['ci_excludes_zero'] else 'no'} | {c['seasons_variant_better']}/{c['n_seasons']} |"
        )
    return lines


def pair_table(pairs: list[dict[str, Any]], unit: str = "MAE") -> list[str]:
    lines = [
        f"| Variant | vs | {unit} diff (variant - reference) | 95% CI | CI excludes 0 | Seasons better |",
        "|---|---|---|---|---|---|",
    ]
    for p in pairs:
        c = p["cmp"]
        lines.append(
            f"| {p['variant']} | {p['reference']} | {c['diff']:+.4f} | [{c['ci_lo']:+.4f}, {c['ci_hi']:+.4f}] | "
            f"{'YES' if c['ci_excludes_zero'] else 'no'} | {c['seasons_variant_better']}/{c['n_seasons']} |"
        )
    return lines


def season_table(pairs: list[dict[str, Any]], seasons: list[int]) -> list[str]:
    lines = [
        "| Variant vs reference | " + " | ".join(str(s) for s in seasons) + " |",
        "|---|" + "---|" * len(seasons),
    ]
    for p in pairs:
        per = p["cmp"]["per_season_diff"]
        cells = " | ".join(f"{per[s]:+.3f}" if s in per else "-" for s in seasons)
        lines.append(f"| {p['variant']} vs {p['reference']} | {cells} |")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--use-cache", action="store_true", help="reuse 06_dataset_cache.parquet (dev only)")
    args = ap.parse_args()
    t_start = time.time()

    assert MAX_SEASON == 2024
    df, info = build_dataset(args.use_cache)
    df_ev = df.filter(pl.col("season") >= 2017)
    seasons = df_ev["season"].to_numpy()
    assert set(np.unique(seasons).tolist()) == set(EVAL_SEASONS)
    y_m = df_ev["result"].to_numpy()
    y_t = df_ev["total"].to_numpy()
    n = len(y_m)
    print(
        f"Evaluation rows (2017-2024): len(y)={n}; per season: "
        f"{ {int(s): int((seasons == s).sum()) for s in EVAL_SEASONS} }",
        flush=True,
    )
    assert df["season"].max() <= MAX_SEASON

    idx = make_boot_idx(n)

    # ------------------------------------------------------------------ MARGIN
    margin_specs: list[tuple[str, list[str]]] = [
        ("Elo-only", ELO_COLS),
        ("Joint Ridge Full", JR_FULL_MARGIN),
        ("Rich set (05)", RICH_MARGIN),
        ("Elo-only + is_home_modern [UNCLEAN, post-hoc feature]", [*ELO_COLS, "is_home_modern"]),
        (
            "Joint Ridge Full + is_home_modern [UNCLEAN, post-hoc feature]",
            [*JR_FULL_MARGIN, "is_home_modern"],
        ),
    ]
    m_pred: dict[str, np.ndarray] = {}
    m_res: dict[str, Any] = {}
    for nm, cols in margin_specs:
        p = walk_forward(df, cols, "result", fit_intercept=False, allow_post_hoc="UNCLEAN" in nm)
        assert len(p) == n
        m_pred[nm] = p
        m_res[nm] = {**reg_metrics(y_m, p), "n_features": len(cols), "cols": cols}
        print(f"MARGIN {nm:62s} n={m_res[nm]['n']} MAE={m_res[nm]['mae']:.4f}", flush=True)
    m_base = "Elo-only"
    m_comps = {
        nm: paired_compare(np.abs(y_m - m_pred[nm]), np.abs(y_m - m_pred[m_base]), seasons, idx)
        for nm, _ in margin_specs
        if nm != m_base
    }
    m_pairs_extra = [
        {
            "variant": "Rich set (05)",
            "reference": "Joint Ridge Full",
            "cmp": paired_compare(
                np.abs(y_m - m_pred["Rich set (05)"]), np.abs(y_m - m_pred["Joint Ridge Full"]), seasons, idx
            ),
        },
        {
            "variant": "Joint Ridge Full + is_home_modern [UNCLEAN, post-hoc feature]",
            "reference": "Joint Ridge Full",
            "cmp": paired_compare(
                np.abs(y_m - m_pred["Joint Ridge Full + is_home_modern [UNCLEAN, post-hoc feature]"]),
                np.abs(y_m - m_pred["Joint Ridge Full"]),
                seasons,
                idx,
            ),
        },
    ]

    # Winner probability (2018-2024, non-ties), identical rows for every variant.
    non_tie = y_m != 0
    y_win = (y_m > 0).astype(int)
    mask_w = (seasons >= 2018) & non_tie
    yw = y_win[mask_w]
    sw = seasons[mask_w]
    w_res: dict[str, Any] = {}
    w_brier: dict[str, np.ndarray] = {}
    w_ll: dict[str, np.ndarray] = {}
    for nm, _ in margin_specs:
        pw = win_probs(m_pred[nm], y_win, seasons, non_tie)
        assert len(pw) == len(yw)
        pc = np.clip(pw, 1e-6, 1 - 1e-6)
        w_brier[nm] = (pc - yw) ** 2
        w_ll[nm] = -(yw * np.log(pc) + (1 - yw) * np.log(1 - pc))
        cm = calibration_metrics(pc.tolist(), yw.tolist())
        assert abs(cm["brier_score"] - w_brier[nm].mean()) < 1e-9
        w_res[nm] = {
            "n": len(yw),
            "brier": float(w_brier[nm].mean()),
            "log_loss": float(w_ll[nm].mean()),
            "hit": float(np.mean((pc >= 0.5) == yw)),
        }
    idx_w = make_boot_idx(len(yw))
    w_comps = {
        nm: {
            "brier": paired_compare(w_brier[nm], w_brier[m_base], sw, idx_w),
            "log_loss": paired_compare(w_ll[nm], w_ll[m_base], sw, idx_w),
        }
        for nm, _ in margin_specs
        if nm != m_base
    }
    for nm, r in w_res.items():
        print(
            f"WINNER {nm:62s} n={r['n']} Brier={r['brier']:.5f} LL={r['log_loss']:.5f} hit={r['hit']:.4f}",
            flush=True,
        )

    # ------------------------------------------------------------------ TOTAL
    total_specs: list[tuple[str, list[str]]] = [
        ("pts-only (02 as written, observed is_dome)", PTS_ONLY_02),
        ("pts-only, no dome flag", PTS_ONLY_NO_DOME),
        ("Joint Ridge Full, NO weather/dome/Denver (leak-free)", JR_TOTAL_NOWX),
        ("Joint Ridge Full + live-style dome flag (retractable = indoor)", [*JR_TOTAL_NOWX, "dome_live"]),
        ("Joint Ridge Full + observed is_dome only [UNCLEAN]", [*JR_TOTAL_NOWX, "is_dome"]),
        ("Joint Ridge Full + observed wind/temp/dome [UNCLEAN]", [*JR_TOTAL_NOWX, *OBS_WX]),
        ("Rich total (05 cols), leak-free", RICH_TOTAL_CLEAN),
        ("05 pts-only: recent_tot_base + pts_proj_sum_c (diagnostic)", ["recent_tot_base", "pts_proj_sum_c"]),
    ]
    t_base = "pts-only (02 as written, observed is_dome)"
    t_nowx = "Joint Ridge Full, NO weather/dome/Denver (leak-free)"
    t_pred: dict[str, np.ndarray] = {}
    t_res: dict[str, Any] = {}
    for nm, cols in total_specs:
        p = walk_forward(df, cols, "total", fit_intercept=True)
        assert len(p) == n
        t_pred[nm] = p
        t_res[nm] = {**reg_metrics(y_t, p), "n_features": len(cols), "cols": cols}
        print(f"TOTAL  {nm:62s} n={t_res[nm]['n']} MAE={t_res[nm]['mae']:.4f}", flush=True)
    t_comps = {
        nm: paired_compare(np.abs(y_t - t_pred[nm]), np.abs(y_t - t_pred[t_base]), seasons, idx)
        for nm, _ in total_specs
        if nm != t_base
    }
    t_pair_defs = [
        ("Joint Ridge Full, NO weather/dome/Denver (leak-free)", "pts-only, no dome flag"),
        ("Joint Ridge Full + observed wind/temp/dome [UNCLEAN]", t_nowx),
        ("Joint Ridge Full + observed is_dome only [UNCLEAN]", t_nowx),
        ("Joint Ridge Full + live-style dome flag (retractable = indoor)", t_nowx),
        ("Rich total (05 cols), leak-free", t_nowx),
        ("05 pts-only: recent_tot_base + pts_proj_sum_c (diagnostic)", "pts-only, no dome flag"),
        ("05 pts-only: recent_tot_base + pts_proj_sum_c (diagnostic)", t_nowx),
    ]
    t_pairs = [
        {
            "variant": v,
            "reference": r,
            "cmp": paired_compare(np.abs(y_t - t_pred[v]), np.abs(y_t - t_pred[r]), seasons, idx),
        }
        for v, r in t_pair_defs
    ]

    forecast = forecast_weather_coverage(df_ev)
    opener = opener_join_check(df_ev)
    print(
        "FORECAST variant built:",
        forecast["built"],
        "| forecast records <=2024:",
        forecast["forecast_records_dated_2024_or_earlier"],
        flush=True,
    )
    print("OPENER join:", opener, flush=True)

    out = {
        "meta": {
            "script": "scripts/nfl_research/v9_study/06_clean_ablation.py",
            "seasons_built": "2016-2024",
            "eval_seasons": EVAL_SEASONS,
            "max_season_assert": MAX_SEASON,
            "locked_holdout": "2025-2026 never loaded or evaluated",
            "n_eval_rows": n,
            "rows_per_season": {int(s): int((seasons == s).sum()) for s in EVAL_SEASONS},
            "bootstrap": {"draws": N_BOOT, "seed": BOOT_SEED, "unit": "game (paired resample)"},
            "joint_ridge_halflife_days": 140,
            "ridge_alphas": list(ALPHAS),
            "dataset": info,
            "runtime_seconds": round(time.time() - t_start, 1),
        },
        "margin": {
            "baseline": m_base,
            "variants": m_res,
            "vs_baseline": m_comps,
            "extra_pairs": m_pairs_extra,
            "winner": {"n": len(yw), "seasons": "2018-2024", "variants": w_res, "vs_baseline": w_comps},
        },
        "total": {
            "baseline": t_base,
            "variants": t_res,
            "vs_baseline": t_comps,
            "extra_pairs": t_pairs,
        },
        "forecast_weather_variant": forecast,
        "opener_join_check": opener,
    }
    (DATA_DIR / "06_clean_ablation.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    write_markdown(out, [nm for nm, _ in margin_specs], [nm for nm, _ in total_specs])
    print(f"Done in {time.time() - t_start:.0f}s", flush=True)


def _verdict(c: dict[str, Any]) -> str:
    return (
        "the 95% interval excludes zero"
        if c["ci_excludes_zero"]
        else "the 95% interval includes zero, so it cannot be told apart from noise"
    )


def plain_summary(out: dict[str, Any]) -> list[str]:
    mg, tt = out["margin"], out["total"]
    mv, tv = mg["variants"], tt["variants"]
    jr = mg["vs_baseline"]["Joint Ridge Full"]
    rich = mg["vs_baseline"]["Rich set (05)"]
    wj = mg["winner"]["vs_baseline"]["Joint Ridge Full"]
    wr = mg["winner"]["vs_baseline"]["Rich set (05)"]
    t_nowx = "Joint Ridge Full, NO weather/dome/Denver (leak-free)"
    t_pts_nd = "pts-only, no dome flag"
    pair = {(p["variant"], p["reference"]): p["cmp"] for p in tt["extra_pairs"]}
    like = pair[(t_nowx, t_pts_nd)]
    leak = pair[("Joint Ridge Full + observed wind/temp/dome [UNCLEAN]", t_nowx)]
    roof_obs = pair[("Joint Ridge Full + observed is_dome only [UNCLEAN]", t_nowx)]
    roof_live = pair[("Joint Ridge Full + live-style dome flag (retractable = indoor)", t_nowx)]
    head = tt["vs_baseline"][t_nowx]
    head_live = tt["vs_baseline"]["Joint Ridge Full + live-style dome flag (retractable = indoor)"]
    head_unclean = tt["vs_baseline"]["Joint Ridge Full + observed wind/temp/dome [UNCLEAN]"]
    return [
        "## Plain-language summary",
        "",
        (
            "MAE is the average miss in points; lower is better. A difference is only worth believing if "
            "its paired bootstrap interval excludes zero and most seasons agree."
        ),
        "",
        (
            f"- Margin, Joint Ridge Full vs Elo-only: MAE {mv['Joint Ridge Full']['mae']:.4f} vs "
            f"{mv['Elo-only']['mae']:.4f} (diff {jr['diff']:+.4f}, {_verdict(jr)}; better in "
            f"{jr['seasons_variant_better']}/{jr['n_seasons']} seasons). Rich set: diff {rich['diff']:+.4f}, "
            f"{_verdict(rich)}. Winner probability: Brier diff {wj['brier']['diff']:+.5f} (Joint Ridge Full) and "
            f"{wr['brier']['diff']:+.5f} (Rich); positive means worse than Elo-only; Joint Ridge Full: "
            f"{_verdict(wj['brier'])} on Brier and {_verdict(wj['log_loss'])} on log loss."
        ),
        (
            f"- Total, leak-free Joint Ridge Full vs 02's pts-only model as written: diff {head['diff']:+.4f} "
            f"({_verdict(head)}; better in {head['seasons_variant_better']}/{head['n_seasons']} seasons). The "
            f"comparison with both sides free of any roof flag is {like['diff']:+.4f} ({_verdict(like)}; "
            f"{like['seasons_variant_better']}/{like['n_seasons']} seasons); the as-written baseline carries the "
            "observed is_dome flag, which is why the two figures differ."
        ),
        (
            f"- How much was the observed-weather leak: adding observed wind/temp/roof to the leak-free model "
            f"changes MAE by {leak['diff']:+.4f} ({_verdict(leak)}). Roof state alone is {roof_obs['diff']:+.4f}. A "
            f"stadium-based flag that live pricing can actually know (retractable roofs count as indoor) gives "
            f"{roof_live['diff']:+.4f} ({_verdict(roof_live)}). Whatever observed wind and cold add beyond the "
            "roof flag is the part that would need a real pre-kickoff forecast to use."
        ),
        (
            f"- Headline restated: pts-only as written {tv[tt['baseline']]['mae']:.4f} -> clean structural "
            f"{tv[t_nowx]['mae']:.4f} ({head['diff']:+.4f}) -> with a knowable dome flag "
            f"{tv['Joint Ridge Full + live-style dome flag (retractable = indoor)']['mae']:.4f} "
            f"({head_live['diff']:+.4f}) -> with observed weather [UNCLEAN] "
            f"{tv['Joint Ridge Full + observed wind/temp/dome [UNCLEAN]']['mae']:.4f} ({head_unclean['diff']:+.4f})."
        ),
        (
            "- The forecast-weather variant could not be built (no historical pre-kickoff forecasts exist for "
            "2016-2024); see the section near the end."
        ),
        (
            "- Caveat: script 05's builder constants (half-life 140 and the other ridge settings) were picked by "
            "the earlier tool while looking at these same seasons, so even these clean numbers are mildly "
            "optimistic. The locked 2025-2026 holdout is the only unbiased check."
        ),
        "",
    ]


def write_markdown(out: dict[str, Any], m_names: list[str], t_names: list[str]) -> None:
    meta = out["meta"]
    mg = out["margin"]
    tt = out["total"]
    n = meta["n_eval_rows"]
    L: list[str] = []
    L.append("# NFL clean ablation, 2017-2024 walk-forward (script 06)")
    L.append("")
    L.append(
        f"All variants are scored on the identical {n} games (seasons 2017-2024; each season is "
        "predicted by a model fit only on earlier seasons). 2025-2026 games were never loaded. "
        "Every number below is the model's own prediction error; no market line is used as an input "
        "or as a comparison."
    )
    L.append("")
    L.append(f"- Games per season: {meta['rows_per_season']}")
    L.append(
        f"- Paired bootstrap: {meta['bootstrap']['draws']} resamples of games, seed "
        f"{meta['bootstrap']['seed']}. A negative MAE difference means the variant has lower error "
        "than the reference. The 95% interval is the 2.5th to 97.5th percentile of the resampled "
        "difference; if it excludes 0 the gap is unlikely to be sampling noise alone. Games in the "
        "same week are not independent, so the interval is a little too narrow."
    )
    L.append(
        "- One setting for all variants: Joint Ridge half-life 140 days, RidgeCV alphas "
        f"{meta['ridge_alphas']} (chosen inside each training window only)."
    )
    L.append(
        "- Excluded everywhere (chosen after looking at evaluation residuals): is_den_home, is_home_modern. "
        "Two reference rows add is_home_modern back, labelled UNCLEAN."
    )
    L.append("")

    L += plain_summary(out)

    # ---- margin
    L.append("## Margin (home minus away points)")
    L.append("")
    L.append(f"Baseline: {mg['baseline']}. N = {n} for every row.")
    L.append("")
    L += reg_table(m_names, mg["variants"], mg["baseline"], mg["vs_baseline"])
    L.append("")
    L.append("Other paired comparisons (margin):")
    L.append("")
    L += pair_table(mg["extra_pairs"])
    L.append("")
    L.append("Per-season MAE difference vs Elo-only (negative = variant better):")
    L.append("")
    m_pairs = [
        {"variant": nm, "reference": mg["baseline"], "cmp": mg["vs_baseline"][nm]}
        for nm in m_names
        if nm != mg["baseline"]
    ]
    L += season_table(m_pairs, meta["eval_seasons"])
    L.append("")
    w = mg["winner"]
    L.append(f"### Winner probability (home win, 2018-2024, non-ties, N = {w['n']})")
    L.append("")
    L.append(
        "Predicted margin is mapped to a win probability by a logistic fit (C=10) on earlier seasons' "
        "out-of-fold predictions, as in script 04. Lower Brier and log loss are better."
    )
    L.append("")
    L.append(
        "| Variant | N | Brier | Log loss | Winner-correct | Brier diff vs Elo-only [95% CI] | Log loss diff vs Elo-only [95% CI] | Brier CI excl. 0 | Log loss CI excl. 0 |"
    )
    L.append("|---|---|---|---|---|---|---|---|---|")
    for nm in m_names:
        r = w["variants"][nm]
        if nm == mg["baseline"]:
            L.append(
                f"| {nm} (BASELINE) | {r['n']} | {r['brier']:.5f} | {r['log_loss']:.5f} | {r['hit']:.4f} | - | - | - | - |"
            )
            continue
        c = w["vs_baseline"][nm]
        b, ll = c["brier"], c["log_loss"]
        L.append(
            f"| {nm} | {r['n']} | {r['brier']:.5f} | {r['log_loss']:.5f} | {r['hit']:.4f} | "
            f"{b['diff']:+.5f} [{b['ci_lo']:+.5f}, {b['ci_hi']:+.5f}] | "
            f"{ll['diff']:+.5f} [{ll['ci_lo']:+.5f}, {ll['ci_hi']:+.5f}] | "
            f"{'YES' if b['ci_excludes_zero'] else 'no'} | {'YES' if ll['ci_excludes_zero'] else 'no'} |"
        )
    L.append("")

    # ---- total
    L.append("## Total (home plus away points)")
    L.append("")
    L.append(f"Baseline: {tt['baseline']}. N = {n} for every row.")
    L.append("")
    L += reg_table(t_names, tt["variants"], tt["baseline"], tt["vs_baseline"])
    L.append("")
    L.append("Other paired comparisons (total). These isolate one change at a time:")
    L.append("")
    L += pair_table(tt["extra_pairs"])
    L.append("")
    L.append("Per-season MAE difference vs the stated baseline (negative = variant better):")
    L.append("")
    t_pairs_b = [
        {"variant": nm, "reference": "baseline", "cmp": tt["vs_baseline"][nm]}
        for nm in t_names
        if nm != tt["baseline"]
    ]
    L += season_table(t_pairs_b, meta["eval_seasons"])
    L.append("")
    L.append("Per-season MAE difference for the one-change comparisons:")
    L.append("")
    L += season_table(tt["extra_pairs"], meta["eval_seasons"])
    L.append("")

    fc = out["forecast_weather_variant"]
    L.append("### Forecast-weather variant: NOT BUILT")
    L.append("")
    L.append(
        f"{fc['reason']} The live file ({fc['weather_file']}) has {fc['records_total']} records by year "
        f"{fc['records_by_year']}; forecast records dated 2024 or earlier: "
        f"{fc['forecast_records_dated_2024_or_earlier']} of {fc['eval_games_2017_2024']} evaluation games."
    )
    L.append("")
    dl = meta["dataset"]["dome_live_vs_observed_roof"]
    L.append("### Dome flag check")
    L.append("")
    L.append(
        "The live-style flag treats every home stadium in the live venue catalog with a fixed or "
        "retractable roof as indoor (stadium name based, so relocated home games are handled). "
        "Counts of 2017-2024 games by (flag|observed roof label), where the observed label is what "
        f"the old scripts used: {dl}. Games with observed roof label 'open' (retractable roof open "
        f"at kickoff): {meta['dataset']['n_roof_open_games_2017_2024']}."
    )
    L.append("")
    oj = out["opener_join_check"]
    L.append("### Opener join check")
    L.append("")
    L.append(
        f"Of {oj['rows_checked']} evaluation rows, {oj['complete_matches_via_espn_id']} have a complete opener "
        f"(spread and total) by ESPN id (the correct key, as in script 05; by season "
        f"{oj['complete_matches_via_espn_id_by_season']}) and {oj['complete_matches_via_nflverse_game_id']} by "
        "nflverse game_id (the key script 04 used). No opener or closing line is used in this script."
    )
    L.append("")
    L.append(f"Runtime: {meta['runtime_seconds']} s. Raw numbers: 06_clean_ablation.json.")
    (DATA_DIR / "06_clean_ablation.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
