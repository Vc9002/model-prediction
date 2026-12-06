"""NCAAB error diagnostics and segment corrections (quick 261127-inv-ncaab-error-segments).

Operator 2026-11-27: "investigate NCAAB, and find ways and test accuracy and profitability". This angle decomposes
the residuals of the served spread v7 margin, total v6 total and moneyline v7m win probability (actual minus served)
by pre-specified segments, keeps only segments whose bias persists across prior seasons, fits a shrunken segment
correction on prior seasons only, pins it, and reads it once on the settled 2026-27 games.

Research only. Nothing served, promoted, configured, calibrated, ledgered or wired changes. The runtime ledger is
only ever read (mode=ro) through the forward modules, which are imported, not edited.

Stages (repo root, OPENBLAS_NUM_THREADS=1):
    cache                          phase-1 library joined to <= 2025-26 outcomes -> untracked parquet (guarded path)
    discover                       per-segment, per-season residual bias on prior seasons only -> discovery.json
    select                         walk-forward spec choice (validation folds only) + frozen fits on <= 2025-26
    coverage                       OUTCOME-FREE 2026-27 coverage per pinned segment level + MDE
    pin / verify-pin               addendum JSON + sha256 stamp
    read --allow-2027-outcomes     ONE logged read of settled 2026-27 games: accuracy + PnL vs served and control
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
for _p in (HERE.parent / "forward_261127", HERE.parent / "challenger_261127"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import challenger as chl
import forward as fw
import forward_accuracy as fa
import forward_pnl as fp

ev, lc = fw.ev, fw.lc
REPO = fw.REPO
OUT = REPO / "outputs" / "ncaab" / "inv_segments_261127"
DATA = REPO / "data" / "research" / "ncaab_market" / "inv_segments_261127"
PRIOR_CACHE = DATA / "prior_joined.parquet"
DISCOVERY = OUT / "discovery.json"
SELECTION = OUT / "selection.json"
ART = {m: OUT / f"segcorr_{m}.json" for m in ("spread", "total")}
COVERAGE = OUT / "coverage_mde.json"
READ_LOG = OUT / "read_log.jsonl"
RESULT = OUT / "result_2027.json"
ADD_PATH = HERE / "addendum_inv_segments_261127.json"
ADD_STAMP = HERE / "addendum_inv_segments_261127.sha256"
ADD_REL = "scripts/ncaab_research/inv_segments_261127/addendum_inv_segments_261127.json"
STAMP_REL = "scripts/ncaab_research/inv_segments_261127/addendum_inv_segments_261127.sha256"
COVERAGE_REL = "outputs/ncaab/inv_segments_261127/coverage_mde.json"

# ---------------------------------------------------------------------------------------------- pinned constants
# Fixed before any outcome was looked at in this task (thresholds are round numbers or outcome-free quantiles).
SEASONS = {"spread": (2019, 2020, 2022, 2023, 2024, 2025, 2026), "total": (2023, 2024, 2025, 2026)}
SEASONS["moneyline"] = SEASONS["spread"]
WF_EVAL = {"spread": (2023, 2024, 2025, 2026), "total": (2024, 2025, 2026)}  # validation folds (walk-forward)
MIN_SEASON_N = 150  # a season "qualifies" for the sign test of a level when the level has >= this many games
MIN_EFFECT = {"spread": 0.40, "total": 0.50, "moneyline": 0.010}  # points / probability
MAX_LEVELS = 6  # "a handful of coefficients"
ALPHAS = (100.0, 300.0, 1000.0, 3000.0, 10000.0)
N_MIN_DATES = 10
BOOT = {"resamples": 4000, "seed": 17}
PLUMB_SEEDS = (1, 2, 3, 4, 5)
FEE = 0.07
ET = "America/New_York"


# ============================================================================================ canonical frames
def _et(start: pd.Series) -> pd.Series:
    return pd.to_datetime(start, utc=True).dt.tz_convert(ET)


def canon_prior(j: pd.DataFrame, market: str) -> pd.DataFrame:
    """Prior-season rows (<= 2025-26) in the shared segment-input shape. resid = actual - served."""
    if market == "total":
        need = ["served_mu_total", "served_scale_total", "line_total", "y_a_total"]
    else:
        need = ["served_mu_margin", "served_scale_margin", "line_spread_home", "y_a_spread"]
    d = j.loc[j[need].notna().all(axis=1) & j["season"].isin(SEASONS[market])].reset_index(drop=True)
    out = pd.DataFrame(
        {
            "season": d["season"].astype(int),
            "date": d["game_date"].astype(str),
            "start_utc": d["start_utc"].astype(str),
            "neutral": d["neutral"].astype(bool),
            "conf_game": d["n10_conf_game"].astype(float),
            "tier_pair": d["tier_pair"].astype(str),
            "n_min": d["n_min"].astype(float),
            "rest_h": d["rest_days_h"].astype(float),
            "rest_a": d["rest_days_a"].astype(float),
            "ap_h": d["n15_ap_ranked_h"].astype(float),
            "ap_a": d["n15_ap_ranked_a"].astype(float),
            "absdiff": d["n5_tempo_absdiff"].astype(float),
            "slow_share": d["n5_slow_share"].astype(float),
            "served_source": d["served_source"].astype(str),
            "home_conf_id": d["home_conf_id"].astype(str),
            "rated": True,
        }
    )
    if market == "total":
        out["mu"], out["scale"] = (
            d["served_mu_total"].to_numpy(float),
            d["served_scale_total"].to_numpy(float),
        )
        out["dist"], out["line"] = "normal", d["line_total"].to_numpy(float)
        out["actual"] = out["mu"] + d["y_a_total"].to_numpy(float)
    else:
        out["mu"], out["scale"] = (
            d["served_mu_margin"].to_numpy(float),
            d["served_scale_margin"].to_numpy(float),
        )
        out["dist"], out["line"] = (
            d["served_dist"].astype(str).to_numpy(),
            d["line_spread_home"].to_numpy(float),
        )
        out["actual"] = out["mu"] + d["y_a_spread"].to_numpy(float)
        out["p_ml_served"] = d["served_p_home_ml_export"].to_numpy(float)
    out["resid"] = out["actual"] - out["mu"]
    return out


def canon_2027(d: pd.DataFrame) -> pd.DataFrame:
    """2026-27 served or key rows (forward_accuracy.load_served / challenger.key_frame shape), same inputs."""
    return pd.DataFrame(
        {
            "season": 2027,
            "date": d["game_day"].astype(str),
            "start_utc": d["event_start_utc"].astype(str),
            "neutral": d["espn_neutral"].astype(bool),
            "conf_game": pd.to_numeric(d.get("n10_conf_game"), errors="coerce"),
            "tier_pair": d.get("tier_pair").astype(object).where(d.get("tier_pair").notna(), None),
            "n_min": pd.to_numeric(d.get("n_min"), errors="coerce"),
            "rest_h": pd.to_numeric(d.get("rest_days_h"), errors="coerce"),
            "rest_a": pd.to_numeric(d.get("rest_days_a"), errors="coerce"),
            "ap_h": pd.to_numeric(d.get("n15_ap_ranked_h"), errors="coerce"),
            "ap_a": pd.to_numeric(d.get("n15_ap_ranked_a"), errors="coerce"),
            "absdiff": pd.to_numeric(d.get("n5_tempo_absdiff"), errors="coerce"),
            "slow_share": pd.to_numeric(d.get("n5_slow_share"), errors="coerce"),
            "rated": d["rated"].astype(bool),
            "mu": d["mu"].astype(float),
            "scale": d["scale"].astype(float),
            "dist": d["dist"].astype(str),
            "line": d["line_home"].astype(float),
        }
    ).reset_index(drop=True)


def pace_sum(c: pd.DataFrame) -> np.ndarray:
    """Expected game pace (sum of the two venue paces) recovered from N5: absdiff / (1 - 2 x slow share)."""
    a, s = c["absdiff"].to_numpy(float), c["slow_share"].to_numpy(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        v = a / (1.0 - 2.0 * s)
    return np.where((a > 1e-9) & np.isfinite(v), v, np.nan)


# ============================================================================================ segment levels
# Each family: (inputs it needs, markets it applies to). A level is a boolean indicator; the family's remaining
# rows are its reference. Conference identity is DESCRIPTIVE only (no conference ids on 2026-27 rows) and the
# model-minus-line gap is excluded (it is the known V10 shrink-to-market finding, not a segment).
FAMILIES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "conf_game": (("conf_game",), ("spread", "total", "moneyline")),
    "neutral": (("neutral",), ("spread", "total", "moneyline")),
    "tier": (("tier_pair",), ("spread", "total", "moneyline")),
    "games_played": (("n_min",), ("spread", "total", "moneyline")),
    "rest_home": (("rest_h",), ("spread", "total", "moneyline")),
    "rest_away": (("rest_a",), ("spread", "total", "moneyline")),
    "rest_diff": (("rest_h", "rest_a"), ("spread", "total", "moneyline")),
    "day_of_week": (("start_utc",), ("spread", "total", "moneyline")),
    "tip_time": (("start_utc",), ("spread", "total", "moneyline")),
    "month": (("start_utc",), ("spread", "total", "moneyline")),
    "ap_rank": (("ap_h", "ap_a"), ("spread", "total", "moneyline")),
    "pace": (("absdiff", "slow_share"), ("spread", "total", "moneyline")),
    "pace_mismatch": (("absdiff",), ("spread", "total", "moneyline")),
    "spread_line": (("line",), ("spread", "moneyline")),
    "total_line": (("line",), ("total",)),
}


def family_of(level: str) -> str:
    return level.split(":", 1)[0]


def _rest(x: np.ndarray) -> np.ndarray:
    return np.clip(np.where(np.isnan(x), 7.0, x), 0.0, 7.0)  # no prior game this season = 7 (1m8 convention)


def levels(c: pd.DataFrame, market: str, pace_cuts: tuple[float, float, float]) -> dict[str, np.ndarray]:
    """Every segment indicator for ``market``. Identical code for prior and 2026-27 frames (parity test)."""
    et = _et(c["start_utc"])
    hour, dow, month = et.dt.hour.to_numpy(), et.dt.dayofweek.to_numpy(), et.dt.month.to_numpy()
    nmin = c["n_min"].to_numpy(float)
    rh, ra = _rest(c["rest_h"].to_numpy(float)), _rest(c["rest_a"].to_numpy(float))
    aph, apa = c["ap_h"].to_numpy(float) > 0, c["ap_a"].to_numpy(float) > 0
    tier = c["tier_pair"].astype(str).to_numpy()
    pace = pace_sum(c)
    absd = c["absdiff"].to_numpy(float)
    line = c["line"].to_numpy(float)
    lv: dict[str, np.ndarray] = {
        "conf_game:conference": c["conf_game"].to_numpy(float) == 1.0,
        "neutral:neutral_site": c["neutral"].to_numpy(bool),
        "tier:HH": tier == "HH",
        "tier:HL": tier == "HL",
        "games_played:lt8": nmin < 8,
        "games_played:8_15": (nmin >= 8) & (nmin < 15),
        "rest_home:le1": rh <= 1,
        "rest_home:2_3": (rh >= 2) & (rh <= 3),
        "rest_home:ge7": rh >= 7,
        "rest_away:le1": ra <= 1,
        "rest_away:2_3": (ra >= 2) & (ra <= 3),
        "rest_away:ge7": ra >= 7,
        "rest_diff:home_less_2plus": (rh - ra) <= -2,
        "rest_diff:home_more_2plus": (rh - ra) >= 2,
        "day_of_week:fri": dow == 4,
        "day_of_week:sat_sun": dow >= 5,
        "tip_time:before_15et": hour < 15,
        "tip_time:21et_plus": hour >= 21,
        "month:nov": month == 11,
        "month:dec": month == 12,
        "month:feb": month == 2,
        "month:mar_apr": (month == 3) | (month == 4),
        "ap_rank:home_only": aph & ~apa,
        "ap_rank:away_only": apa & ~aph,
        "ap_rank:both": aph & apa,
        "pace:slow_tercile": pace < pace_cuts[0],
        "pace:fast_tercile": pace >= pace_cuts[1],
        "pace_mismatch:top_tercile": absd >= pace_cuts[2],
    }
    if market in ("spread", "moneyline"):
        # ``line`` is the HOME-MARGIN line (corr with the served home margin +0.96 prior, +0.97 on 2026-27
        # rows): positive = home favoured. Discovery run 1 had the labels and cuts mirrored (logged idea R1).
        lv.update(
            {
                "spread_line:home_dog_7plus": line <= -7,
                "spread_line:home_dog_3_7": (line > -7) & (line <= -3),
                "spread_line:pickem_lt3": np.abs(line) < 3,
                "spread_line:home_fav_7_12": (line >= 7) & (line < 12),
                "spread_line:home_fav_12_18": (line >= 12) & (line < 18),
                "spread_line:home_fav_18plus": line >= 18,
            }
        )
    else:
        lv.update(
            {
                "total_line:lt130": line < 130,
                "total_line:130_140": (line >= 130) & (line < 140),
                "total_line:150_160": (line >= 150) & (line < 160),
                "total_line:160plus": line >= 160,
            }
        )
    return {k: np.asarray(v, bool) for k, v in lv.items() if family_of(k) in fam_for(market)}


def fam_for(market: str) -> set[str]:
    return {f for f, (_, mk) in FAMILIES.items() if market in mk}


def inputs_ok(c: pd.DataFrame, used_levels: list[str]) -> np.ndarray:
    """Fail closed: a row is callable only if it is rated and every input of every used family is present."""
    ok = c["rated"].to_numpy(bool).copy()
    for fam in {family_of(x) for x in used_levels}:
        for col in FAMILIES[fam][0]:
            if col in ("rest_h", "rest_a"):
                continue  # NaN rest = no prior game this season, a defined value (7) on both frame shapes
            v = c[col]
            ok &= v.notna().to_numpy() & (v.astype(str) != "None").to_numpy()
        if fam == "pace":
            ok &= ~np.isnan(pace_sum(c))
    return ok


def pace_cuts_from(prior_frames: list[pd.DataFrame]) -> tuple[float, float, float]:
    """Outcome-free terciles of the pace sum and the pace mismatch on prior library rows."""
    ps = np.concatenate([pace_sum(c) for c in prior_frames])
    ad = np.concatenate([c["absdiff"].to_numpy(float) for c in prior_frames])
    return (
        float(np.nanquantile(ps, 1 / 3)),
        float(np.nanquantile(ps, 2 / 3)),
        float(np.nanquantile(ad, 2 / 3)),
    )


# ============================================================================================ statistics
def cluster_mean(x: np.ndarray, dates: np.ndarray) -> tuple[float, float]:
    """Mean and date-clustered standard error."""
    n = len(x)
    if n < 2:
        return (float(x.mean()) if n else float("nan")), float("nan")
    m = float(x.mean())
    s = pd.Series(x - m).groupby(dates).sum().to_numpy()
    return m, float(math.sqrt((s**2).sum()) / n)


def holm(p: list[float]) -> list[float]:
    m, order = len(p), np.argsort(p)
    adj, run = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[i]))
        adj[i] = run
    return adj


def resid_of(c: pd.DataFrame, market: str) -> np.ndarray:
    if market == "moneyline":
        return (c["actual"].to_numpy(float) > 0).astype(float) - c["p_ml_served"].to_numpy(float)
    return c["resid"].to_numpy(float)


def level_table(
    c: pd.DataFrame, market: str, lv: dict[str, np.ndarray], seasons: tuple[int, ...]
) -> list[dict]:
    """Relative bias of each level: mean of (resid - season mean resid) within the level, pooled and per season."""
    r = resid_of(c, market)
    s = c["season"].to_numpy(int)
    dates = c["date"].to_numpy()
    smean = pd.Series(r).groupby(s).transform("mean").to_numpy()
    rel = r - smean
    rows = []
    for name, m in lv.items():
        m = m & np.isin(s, seasons)
        if m.sum() < 30:
            continue
        eff, se = cluster_mean(rel[m], dates[m])
        per = {}
        for yr in seasons:
            mm = m & (s == yr)
            if mm.sum():
                e_y, se_y = cluster_mean(rel[mm], dates[mm])
                per[str(yr)] = {
                    "n": int(mm.sum()),
                    "rel_bias": e_y,
                    "se": se_y,
                    "abs_bias": float(r[mm].mean()),
                }
        z = eff / se if se and se > 0 else 0.0
        qual = [v for v in per.values() if v["n"] >= MIN_SEASON_N]
        rows.append(
            {
                "level": name,
                "n": int(m.sum()),
                "rel_bias": eff,
                "ci95": [eff - 1.96 * se, eff + 1.96 * se],
                "p_two_sided": float(2 * stats.norm.sf(abs(z))),
                "abs_bias": float(r[m].mean()),
                "qualifying_seasons": len(qual),
                "sign_consistent": bool(qual) and all(np.sign(v["rel_bias"]) == np.sign(eff) for v in qual),
                "per_season": per,
            }
        )
    return rows


def mark_stable(rows: list[dict], market: str, min_seasons: int) -> None:
    """STABLE = sign-consistent in every qualifying season (>= min_seasons of them), Holm p < 0.05 within the
    table, and |pooled relative bias| >= the pinned minimum effect."""
    adj = holm([r["p_two_sided"] for r in rows]) if rows else []
    for r, a in zip(rows, adj, strict=True):
        r["holm_p"] = a
        r["stable"] = bool(
            r["qualifying_seasons"] >= min_seasons
            and r["sign_consistent"]
            and a < 0.05
            and abs(r["rel_bias"]) >= MIN_EFFECT[market]
        )


# Families whose inputs are absent on every 2026-27 row (outcome-free check, logged idea R2: no AP poll data in
# the 2026-27 PIT build). They stay in the discovery tables but can never enter a pinned model (input parity).
NOT_BUILDABLE_2027 = frozenset({"ap_rank"})


def stable_levels(rows: list[dict]) -> list[str]:
    st = sorted(
        (r for r in rows if r["stable"] and family_of(r["level"]) not in NOT_BUILDABLE_2027),
        key=lambda r: -abs(r["rel_bias"]) / max(1e-12, _se(r)),
    )
    return [r["level"] for r in st[:MAX_LEVELS]]


def _se(r: dict) -> float:
    return (r["ci95"][1] - r["ci95"][0]) / (2 * 1.96)


# ============================================================================================ ridge (indicator)
def fit_ridge(x: np.ndarray, y: np.ndarray, alpha: float) -> dict[str, Any]:
    """Ridge on unscaled 0/1 indicators with an unpenalised intercept: per-coefficient shrinkage in points,
    the random-effects analogue with variance ratio alpha = sigma^2 / tau^2."""
    xm, ym = x.mean(axis=0), float(y.mean())
    xc = x - xm
    beta = np.linalg.solve(xc.T @ xc + alpha * np.eye(x.shape[1]), xc.T @ (y - ym))
    return {"intercept": ym - float(xm @ beta), "beta": beta.tolist(), "x_mean": xm.tolist(), "y_mean": ym}


def predict(fit: dict[str, Any], x: np.ndarray, with_shift: bool) -> np.ndarray:
    beta = np.asarray(fit["beta"], float)
    if not with_shift:  # segments only: zero mean correction on the fit rows
        return (x - np.asarray(fit["x_mean"], float)) @ beta
    return fit["intercept"] + x @ beta


def xmat(lv: dict[str, np.ndarray], names: list[str], n: int) -> np.ndarray:
    return np.column_stack([lv[k].astype(float) for k in names]) if names else np.zeros((n, 0))


def correction(
    spec: dict[str, Any], fit: dict[str, Any] | None, lv: dict[str, np.ndarray], n: int
) -> np.ndarray:
    kind = spec["kind"]
    if kind == "raw":
        return np.zeros(n)
    if kind == "shift":
        return np.full(n, float(spec["shift"]))
    return predict(fit, xmat(lv, spec["levels"], n), spec["with_shift"])  # type: ignore[arg-type]


# ============================================================================================ prior data
def cmd_cache(_a: argparse.Namespace) -> int:
    _rule, joined = fw.phase1_joined()
    DATA.mkdir(parents=True, exist_ok=True)
    joined.to_parquet(PRIOR_CACHE, index=False)
    print(f"cached {len(joined)} prior rows -> {PRIOR_CACHE}")
    return 0


def load_prior() -> pd.DataFrame:
    if not PRIOR_CACHE.exists():
        raise SystemExit("run `cache` first")
    j = pd.read_parquet(PRIOR_CACHE)
    if (j["season"] >= lc.LOCK_SEASON_MIN).any():
        raise AssertionError("2026-27 rows in the prior frame")
    return j


def prior_frames(j: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {m: canon_prior(j, m) for m in ("spread", "total", "moneyline")}


# ============================================================================================ discovery
def descriptive_slices(c: pd.DataFrame, market: str) -> dict[str, Any]:
    r = resid_of(c, market)
    s = c["season"].to_numpy(int)
    et = _et(c["start_utc"])
    nov = et.dt.month.to_numpy() == 11
    early = c["n_min"].to_numpy(float) < 8
    out: dict[str, Any] = {}
    for yr in sorted(set(s.tolist())):
        m = s == yr
        src = sorted(set(c.loc[m, "served_source"].tolist()))
        rec = {"n": int(m.sum()), "abs_bias": float(r[m].mean()), "served_source": src}
        for nm, mm in (("november", nov), ("lt8_games", early), ("dec_on_8plus", ~nov & ~early)):
            k = m & mm
            if k.sum():
                b, se = cluster_mean(r[k], c["date"].to_numpy()[k])
                rec[nm] = {"n": int(k.sum()), "abs_bias": b, "ci95": [b - 1.96 * se, b + 1.96 * se]}
        out[str(yr)] = rec
    return out


def conference_descriptive(c: pd.DataFrame, market: str) -> list[dict]:
    lv = {f"home_conf:{k}": (c["home_conf_id"].to_numpy() == k) for k in sorted(set(c["home_conf_id"]))}
    rows = level_table(c, market, lv, SEASONS[market])
    mark_stable(rows, market, 3)
    return rows


def cmd_discover(_a: argparse.Namespace) -> int:
    j = load_prior()
    fr = prior_frames(j)
    cuts = pace_cuts_from([fr["spread"]])
    out: dict[str, Any] = {
        "note": "prior seasons <= 2025-26 only; relative bias = mean(resid - season mean resid) in the level",
        "pace_cuts": {"pace_slow_below": cuts[0], "pace_fast_from": cuts[1], "mismatch_top_from": cuts[2]},
        "rules": {
            "min_season_n": MIN_SEASON_N,
            "min_effect": MIN_EFFECT,
            "min_seasons": 3,
            "stable": "sign-consistent in every qualifying season, >= 3 of them, Holm p < 0.05 within the "
            "market table, |rel bias| >= min effect",
        },
        "markets": {},
    }
    k_total = 0
    for market, c in fr.items():
        lv = levels(c, market, cuts)
        rows = level_table(c, market, lv, SEASONS[market])
        mark_stable(rows, market, 3)
        conf = conference_descriptive(c, market)
        k_total += len(rows) + len(conf)
        ml_repro = None
        if market == "moneyline":
            p = ev.p_home_from_margin(
                c["mu"].to_numpy(float), c["scale"].to_numpy(float), c["dist"].to_numpy()
            )
            err = np.abs(p - c["p_ml_served"].to_numpy(float))
            ml_repro = {"max_abs": float(np.nanmax(err)), "mean_abs": float(np.nanmean(err))}
        out["markets"][market] = {
            "rows": len(c),
            "seasons": list(SEASONS[market]),
            "season_bias_and_november": descriptive_slices(c, market),
            "levels": rows,
            "stable": stable_levels(rows),
            "conference_identity_descriptive": conf,
            "ml_margin_reproduction": ml_repro,
        }
    out["K_discovery_tests"] = k_total
    fw.write_json(DISCOVERY, out)
    for m, v in out["markets"].items():
        print(m, v["rows"], "stable:", v["stable"])
    print("K discovery", k_total)
    return 0


# ============================================================================================ walk-forward select
def spec_grid(stable: list[str]) -> list[dict[str, Any]]:
    g: list[dict[str, Any]] = [{"name": "raw", "kind": "raw"}, {"name": "shift", "kind": "shift"}]
    if stable:
        for ws in (True, False):
            for a in ALPHAS:
                g.append({"name": f"seg{'+shift' if ws else '_only'}_a{int(a)}", "kind": "seg", "alpha": a,
                          "with_shift": ws})  # fmt: skip
    return g


def fold_select(c: pd.DataFrame, market: str, fit_seasons: tuple[int, ...], cuts: tuple) -> list[str]:
    """In-fold stable set: the same rule on fit seasons only (min seasons = min(3, fit seasons))."""
    sub = c[c["season"].isin(fit_seasons)].reset_index(drop=True)
    rows = level_table(sub, market, levels(sub, market, cuts), fit_seasons)
    mark_stable(rows, market, min(3, len(fit_seasons)))
    return stable_levels(rows)


def fit_spec(spec: dict[str, Any], c_fit: pd.DataFrame, market: str, levels_used: list[str], cuts: tuple):
    spec = dict(spec)
    y = c_fit["resid"].to_numpy(float)
    if spec["kind"] == "shift":
        spec["shift"] = float(y.mean())
        return spec, None
    if spec["kind"] == "raw":
        return spec, None
    spec["levels"] = levels_used
    ok = inputs_ok(c_fit, levels_used)
    lv = levels(c_fit.loc[ok].reset_index(drop=True), market, cuts)
    fit = fit_ridge(xmat(lv, levels_used, int(ok.sum())), y[ok], spec["alpha"])
    return spec, fit


def boot_mean(dates: np.ndarray, x: np.ndarray) -> dict[str, Any]:
    bt = ev.Boot(dates, BOOT["resamples"], BOOT["seed"])
    return ev.mean_stat(bt, dates, x)


def cmd_select(_a: argparse.Namespace) -> int:
    j = load_prior()
    fr = prior_frames(j)
    disc = json.loads(DISCOVERY.read_text(encoding="utf-8"))
    pc = disc["pace_cuts"]
    cuts = (pc["pace_slow_below"], pc["pace_fast_from"], pc["mismatch_top_from"])
    sel: dict[str, Any] = {"pace_cuts": cuts, "markets": {}}
    for market in ("spread", "total"):
        c = fr[market]
        per_spec: dict[str, dict[str, list]] = {}
        folds = []
        for ev_season in WF_EVAL[market]:
            fit_seasons = tuple(s for s in SEASONS[market] if s < ev_season)
            st = fold_select(c, market, fit_seasons, cuts)
            c_fit = c[c["season"].isin(fit_seasons)].reset_index(drop=True)
            c_ev = c[c["season"] == ev_season].reset_index(drop=True)
            ok_ev = inputs_ok(c_ev, st) if st else c_ev["rated"].to_numpy(bool)
            c_ev = c_ev.loc[ok_ev].reset_index(drop=True)
            lv_ev = levels(c_ev, market, cuts)
            folds.append({"eval_season": ev_season, "fit_seasons": list(fit_seasons), "stable_in_fold": st,
                          "n_eval": len(c_ev)})  # fmt: skip
            for spec in spec_grid(st) if st else spec_grid([]):
                fs, fit = fit_spec(spec, c_fit, market, st, cuts)
                corr = correction(fs, fit, lv_ev, len(c_ev))
                mu = c_ev["mu"].to_numpy(float) + corr
                act = c_ev["actual"].to_numpy(float)
                p = ev.p_above_line(mu, c_ev["scale"].to_numpy(float), c_ev["line"].to_numpy(float),
                                    c_ev["dist"].to_numpy())  # fmt: skip
                o = np.where(act > c_ev["line"].to_numpy(float), 1.0,
                             np.where(act < c_ev["line"].to_numpy(float), 0.0, np.nan))  # fmt: skip
                rec = per_spec.setdefault(spec["name"], {"ae": [], "brier": [], "dates": [], "season": []})
                rec["ae"].append(np.abs(act - mu))
                rec["brier"].append((p - o) ** 2)
                rec["dates"].append(c_ev["date"].to_numpy())
                rec["season"].append(np.full(len(c_ev), ev_season))
                if market == "spread":
                    ml = rec.setdefault("ml_brier", [])
                    win = (act > 0).astype(float)
                    p0 = c_ev["mu"].to_numpy(float)
                    sc, di = c_ev["scale"].to_numpy(float), c_ev["dist"].to_numpy()
                    # served v7m does not equal P_t8(margin) (discovery: mean |diff| 3.3 pp), so the margin
                    # correction moves the SERVED probability by the t8 delta it implies
                    pml = c_ev["p_ml_served"].to_numpy(float)
                    dlt = ev.p_home_from_margin(mu, sc, di) - ev.p_home_from_margin(p0, sc, di)
                    pml_c = np.clip(pml + dlt, 1e-6, 1 - 1e-6)
                    ml.append((pml_c - win) ** 2)
        # pooled comparison. Specs missing in a fold (no stable set) fall back to raw for that fold.
        names = sorted(per_spec, key=lambda k: (k not in ("raw", "shift"), k))
        n_ref = sum(len(x) for x in per_spec["raw"]["ae"])
        res: dict[str, Any] = {"folds": folds, "specs": {}}
        cat = {k: {f: np.concatenate(v[f]) for f in v} for k, v in per_spec.items()}
        for k in names:
            if len(cat[k]["ae"]) != n_ref:
                continue  # spec not evaluable in every fold -> not eligible
            r = {"wf_mae": float(np.nanmean(cat[k]["ae"])), "wf_brier": float(np.nanmean(cat[k]["brier"]))}
            for base in ("raw", "shift"):
                d = cat[base]["ae"] - cat[k]["ae"]
                s = boot_mean(cat[k]["dates"], d)
                r[f"mae_gain_vs_{base}"] = {"point": s["point"], "ci95": s["ci95"]}
            r["per_fold_mae_gain_vs_raw"] = {
                str(y): float(np.nanmean((cat["raw"]["ae"] - cat[k]["ae"])[cat[k]["season"] == y]))
                for y in WF_EVAL[market]
            }
            if market == "spread":
                d = cat["raw"]["ml_brier"] - cat[k]["ml_brier"]
                s = boot_mean(cat[k]["dates"], d)
                r["ml_brier_gain_vs_raw"] = {"point": s["point"], "ci95": s["ci95"]}
            res["specs"][k] = r
        ref = min(("raw", "shift"), key=lambda k: res["specs"][k]["wf_mae"])
        segs = [k for k in res["specs"] if k.startswith("seg")]
        best = min(segs, key=lambda k: res["specs"][k]["wf_mae"]) if segs else None
        gate = None
        if best:
            gate = res["specs"][best][f"mae_gain_vs_{ref}"]["ci95"][0] > 0
        res.update(reference=ref, best_segment_spec=best, segment_gate_passed=gate)
        if (
            best
        ):  # per-game SD of the AE difference on the validation folds -> 2026-27 MDE (outcome-free there)
            cp = "shift" if per_spec_with_shift(best) else "raw"
            res["sd_ae_diff"] = {"vs_raw": float(np.nanstd(cat["raw"]["ae"] - cat[best]["ae"])),
                                 "vs_counterpart": float(np.nanstd(cat[cp]["ae"] - cat[best]["ae"]))}  # fmt: skip
        sel["markets"][market] = res
        print(market, "ref", ref, "best", best, "gate", gate,
              {k: round(v["wf_mae"], 4) for k, v in res["specs"].items()})  # fmt: skip
    fw.write_json(SELECTION, sel)
    make_artifacts(fr, disc, sel, cuts)
    return 0


def per_spec_with_shift(name: str) -> bool:
    return name.startswith("seg+shift")


ML_ALPHAS = (30.0, 100.0, 300.0, 1000.0, 3000.0)  # probability units: residual var ~0.2, tau ~0.01-0.08
ML_FAMILIES = ("neutral", "day_of_week", "tip_time", "month", "served_margin")  # buildable on 2026-27 ML rows


def ml_levels(c: pd.DataFrame, cuts: tuple) -> dict[str, np.ndarray]:
    """ML rows carry no spread line and no PIT features on 2026-27, so the strength buckets use the served
    v7 home margin with the spread-line cuts."""
    lv = {k: v for k, v in levels(c, "moneyline", cuts).items() if family_of(k) in ML_FAMILIES}
    mu = c["mu"].to_numpy(float)
    lv.update(
        {
            "served_margin:home_dog_7plus": mu <= -7,
            "served_margin:home_dog_3_7": (mu > -7) & (mu <= -3),
            "served_margin:pickem_lt3": np.abs(mu) < 3,
            "served_margin:home_fav_7_12": (mu >= 7) & (mu < 12),
            "served_margin:home_fav_12_18": (mu >= 12) & (mu < 18),
            "served_margin:home_fav_18plus": mu >= 18,
        }
    )
    return lv


def cmd_ml_check(_a: argparse.Namespace) -> int:
    """Is a direct moneyline segment adjustment justified on prior seasons? Walk-forward Brier, same folds and
    stability rule as spread; descriptive (moneyline 2026-27 has 6 dates, INSUFFICIENT-N by the brief)."""
    c = prior_frames(load_prior())["moneyline"]
    sel = json.loads(SELECTION.read_text(encoding="utf-8"))
    cuts = tuple(sel["pace_cuts"])
    win = (c["actual"].to_numpy(float) > 0).astype(float)
    p = c["p_ml_served"].to_numpy(float)
    r = win - p
    lv_all = ml_levels(c, cuts)
    s = c["season"].to_numpy(int)
    out: dict[str, Any] = {"folds": [], "specs": {}}
    acc: dict[str, list] = {}
    for ev_season in WF_EVAL["spread"]:
        fit_s = tuple(x for x in SEASONS["moneyline"] if x < ev_season)
        fm, em = np.isin(s, fit_s), s == ev_season
        sub = c.loc[fm].reset_index(drop=True)
        rows = level_table(sub, "moneyline", {k: v[fm] for k, v in lv_all.items()}, fit_s)
        mark_stable(rows, "moneyline", min(3, len(fit_s)))
        st = stable_levels(rows)
        out["folds"].append({"eval_season": ev_season, "stable_in_fold": st})
        x_fit, x_ev = xmat(lv_all, st, len(c))[fm], xmat(lv_all, st, len(c))[em]
        preds = {"raw": np.zeros(int(em.sum())), "shift": np.full(int(em.sum()), r[fm].mean())}
        for a in ML_ALPHAS:
            if st:
                f = fit_ridge(x_fit, r[fm], a)
                preds[f"seg+shift_a{int(a)}"] = predict(f, x_ev, True)
                preds[f"seg_only_a{int(a)}"] = predict(f, x_ev, False)
        for k, adj in preds.items():
            pc = np.clip(p[em] + adj, 1e-6, 1 - 1e-6)
            acc.setdefault(k, []).append(((pc - win[em]) ** 2, c["date"].to_numpy()[em]))
    base = np.concatenate([b for b, _ in acc["raw"]])
    for k, v in acc.items():
        if len(v) != len(WF_EVAL["spread"]):
            continue
        b = np.concatenate([x for x, _ in v])
        dates = np.concatenate([d for _, d in v])
        st_ = boot_mean(dates, base - b)
        out["specs"][k] = {"wf_brier": float(b.mean()), "brier_gain_vs_raw": {"point": st_["point"],
                                                                              "ci95": st_["ci95"]}}  # fmt: skip
    best = min(out["specs"], key=lambda k: out["specs"][k]["wf_brier"])
    out["best"] = best
    out["justified"] = bool(best != "raw" and out["specs"][best]["brier_gain_vs_raw"]["ci95"][0] > 0)
    fw.write_json(OUT / "ml_check.json", out)
    print(json.dumps({k: (round(v["wf_brier"], 5), v["brier_gain_vs_raw"]) for k, v in out["specs"].items()},
                     indent=0), out["folds"], best, out["justified"])  # fmt: skip
    return 0


def make_artifacts(fr: dict[str, pd.DataFrame], disc: dict, sel: dict, cuts: tuple) -> None:
    """Frozen fits on every <= 2025-26 season. Candidate = the best validation segment spec (stable levels from
    the full-prior discovery); its no-segment counterpart is pinned beside it for attribution."""
    for market in ("spread", "total"):
        c = fr[market]
        res = sel["markets"][market]
        st = disc["markets"][market]["stable"]
        best = res["best_segment_spec"]
        art: dict[str, Any] = {
            "id": f"ncaab-{market}-segcorr-261127",
            "market": market,
            "base_model": "ncaab-spread-v7" if market == "spread" else "ncaab-total-v6",
            "fit_seasons": list(SEASONS[market]),
            "fit_rows": len(c),
            "pace_cuts": list(cuts),
            "reference_on_validation": res["reference"],
            "segment_gate_passed_on_validation": res["segment_gate_passed"],
            "not_served": True,
        }
        shift_spec, _ = fit_spec({"name": "shift", "kind": "shift"}, c, market, [], cuts)
        art["shift_only"] = {"kind": "shift", "shift": shift_spec["shift"]}
        if best and st:
            spec = next(s for s in spec_grid(st) if s["name"] == best)
            fs, fit = fit_spec(spec, c, market, st, cuts)
            art["candidate"] = {**{k: v for k, v in fs.items() if k != "name"}, "name": best, "fit": fit,
                                "coefficients": dict(zip(st, fit["beta"], strict=True))}  # fmt: skip
            art["counterpart"] = "shift_only" if fs["with_shift"] else "raw"
        else:
            art["candidate"] = {"kind": "shift" if res["reference"] == "shift" else "raw",
                                "shift": shift_spec["shift"], "name": res["reference"],
                                "note": "no stable segment: candidate is the validation reference"}  # fmt: skip
            art["counterpart"] = "raw"
        art["artifact_sha256"] = lc.canonical_sha256(ev._jsonable(art))
        fw.write_json(ART[market], art)


# ============================================================================================ 2026-27 frames
def served_2027() -> pd.DataFrame:
    """Addendum-3 served cohort (one row per game): spread v7 from 2026-11-21, total v6 (outcome-free)."""
    s = fa.load_served()
    return s[s["no_call"].isna() & s["market_type"].isin(["spread", "total"])].reset_index(drop=True)


def keys_2027() -> pd.DataFrame:
    """Addendum-1 first-sighting keys at the real two-sided ask, with the challenger PIT features."""
    return chl.key_frame()


def apply_art(art: dict[str, Any], d: pd.DataFrame) -> dict[str, np.ndarray]:
    """Corrections for the candidate, its counterpart and the shift-only arm; callable mask (fail closed)."""
    c = canon_2027(d)
    cuts = tuple(art["pace_cuts"])
    cand = art["candidate"]
    used = cand.get("levels", []) if cand["kind"] == "seg" else []
    ok = inputs_ok(c, used) if used else c["rated"].to_numpy(bool)
    lv = levels(c, art["market"], cuts)
    n = len(c)
    corr = correction(cand, cand.get("fit"), lv, n)
    shift = np.full(n, float(art["shift_only"]["shift"]))
    counter = shift if art["counterpart"] == "shift_only" else np.zeros(n)
    nan = np.where(ok, 0.0, np.nan)
    return {"candidate": corr + nan, "counterpart": counter + nan, "shift_only": shift + nan, "callable": ok}


# ============================================================================================ coverage (no outcomes)
def cmd_coverage(_a: argparse.Namespace) -> int:
    arts = {m: json.loads(ART[m].read_text(encoding="utf-8")) for m in ART}
    sel = json.loads(SELECTION.read_text(encoding="utf-8"))
    srv, keys = served_2027(), keys_2027()
    out: dict[str, Any] = {"outcome_free": True, "as_of_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                           "last_game_day": fw.LAST_GAME_DAY, "markets": {}}  # fmt: skip
    for market, art in arts.items():
        model = "ncaab-spread-v7" if market == "spread" else "ncaab-total-v6"
        d = srv[srv["model_id"] == model].reset_index(drop=True)
        k = keys[keys["model_id"] == model].reset_index(drop=True)
        a = apply_art(art, d)
        c = canon_2027(d)
        lv = levels(c, market, tuple(art["pace_cuts"]))
        used = art["candidate"].get("levels", [])
        per_level = {
            name: {
                "n_2027": int((lv[name] & a["callable"]).sum()),
                "testable": bool(
                    (lv[name] & a["callable"]).sum() >= 30 and (~lv[name] & a["callable"]).sum() >= 30
                ),
            }
            for name in used
        }
        dates = sorted(set(d.loc[a["callable"], "game_day"]))
        sd = sel["markets"][market].get("sd_ae_diff", {})
        n = int(a["callable"].sum())
        corr = a["candidate"][a["callable"]]
        out["markets"][market] = {
            "served_games": len(d),
            "callable_games": n,
            "dates": len(dates),
            "date_range": [dates[0], dates[-1]] if dates else None,
            "keys": len(k),
            "keys_callable": int(apply_art(art, k)["callable"].sum()),
            "pinned_levels": per_level,
            "correction_mean_points": float(np.mean(corr)) if n else None,
            "correction_sd_points": float(np.std(corr)) if n else None,
            "insufficient_n_pre_declared": len(dates) < N_MIN_DATES,
            "mde_mae_points_vs_served": mde_mae(sd.get("vs_raw"), n),
            "mde_mae_points_vs_counterpart": mde_mae(sd.get("vs_counterpart"), n),
            "sd_ae_diff_validation": sd,
        }
    fw.write_json(COVERAGE, out)
    print(json.dumps(out, indent=1))
    return 0


K_CONFIRM = 4  # spread: candidate vs served, segments vs counterpart; total: the same two


def mde_mae(sd: float | None, n: int) -> float | None:
    """Bonferroni-at-K two-sided MDE (80% power) from the validation per-game SD; ignores date clustering."""
    if not n or sd is None:
        return None
    z = stats.norm.ppf(1 - 0.05 / K_CONFIRM / 2) + stats.norm.ppf(0.80)
    return float(z * sd / math.sqrt(n))


# ============================================================================================ pin
def build_addendum() -> dict[str, Any]:
    arts = {m: json.loads(ART[m].read_text(encoding="utf-8")) for m in ART}
    return {
        "id": "ncaab-inv-segments-261127-addendum",
        "date": "2026-11-27",
        "operator_instruction": "investigate NCAAB, and find ways and test accuracy and profitability",
        "not_a_promotion": "research only; not served, not wired, no src/config/calibrator/ledger/state edit",
        "relation": {
            "phase1_rule": fw.PHASE1_RULE_SHA,
            "addendum_1": fw.addendum_sha(),
            "addendum_3": fa.add3_sha(),
            "addendum_4_challenger": chl.add4_sha(),
        },
        "discovery_sha256": fw.sha_file(DISCOVERY),
        "selection_sha256": fw.sha_file(SELECTION),
        "artifacts": {
            m: {
                "path": str(ART[m].relative_to(REPO)).replace("\\", "/"),
                "artifact_sha256": a["artifact_sha256"],
                "file_sha256": fw.sha_file(ART[m]),
            }
            for m, a in arts.items()
        },
        "inputs_2027": {
            "served_rows_sha256": fw.sha_file(fa.SERVED_ROWS),
            "served_features_sha256": fw.sha_file(fa.FEAT_SERVED),
            "keys_rows_sha256": fw.sha_file(fw.ROWS_PATH),
            "keys_features_sha256": fw.sha_file(chl.KEY_FEATS),
            "last_game_day": fw.LAST_GAME_DAY,
        },
        "coverage_sha256": fw.sha_file(COVERAGE),
        "confirmatory_family": {
            "K": K_CONFIRM,
            "tests": [
                "spread: candidate vs served margin MAE",
                "spread: candidate vs counterpart margin MAE",
                "total: candidate vs served total MAE",
                "total: candidate vs counterpart total MAE",
            ],
            "correction": "Holm over K, two-sided, date-clustered bootstrap (4000, seed 17)",
            "labels": "IMPROVES-ACCURACY / NO-DIFFERENCE / WORSE / INSUFFICIENT-N (< 10 dates)",
            "provisional": "the <= 2026-11-26 window has been read four times before (addenda 1-4): PROVISIONAL",
        },
        "descriptive": "RMSE, bias, cover/over Brier and log-loss, hit rate, calibration bins; moneyline only if "
        "selection justified it; PnL (served as served, CONTROL = served probability - ask - fee >= 0, CANDIDATE "
        "= corrected probability - ask - fee >= 0, shift-only rule; 1U flat at the ask net of 0.07 p (1 - p); "
        "paired candidate - control per key) is DESCRIPTIVE only",
        "fail_closed": "rows unrated or missing any input of a pinned level are NO_CALL for the candidate and are "
        "dropped from every paired comparison (served scored on the same callable rows)",
        "plumbing": "within-date outcome shuffle, seeds 1-5: served MAE must worsen; share of seeds where the "
        "segment part passes (95% LB > 0) must be <= 10%",
        "price_format": "percent or cents only",
    }


def cmd_pin(_a: argparse.Namespace) -> int:
    ADD_PATH.write_text(json.dumps(build_addendum(), indent=1, sort_keys=True) + "\n", encoding="utf-8")
    sha = add_sha()
    ADD_STAMP.write_text(f"{sha}  addendum_inv_segments_261127.json\n", encoding="utf-8")
    print(sha)
    return 0


def add_sha() -> str:
    return lc.canonical_sha256(json.loads(ADD_PATH.read_text(encoding="utf-8")))


def cmd_verify_pin(_a: argparse.Namespace) -> int:
    sha = add_sha()
    ok = sha == ADD_STAMP.read_text(encoding="utf-8").split()[0]
    print(f"{'OK' if ok else 'MISMATCH'} {sha}")
    return 0 if ok else 1


def _git(args: list[str]) -> bool:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, check=False).returncode == 0


def guard(git: Callable[[list[str]], bool] | None = _git) -> str:
    sha = add_sha()
    if sha != ADD_STAMP.read_text(encoding="utf-8").split()[0]:
        fw.refuse("addendum sha differs from its stamp")
    add = json.loads(ADD_PATH.read_text(encoding="utf-8"))
    for m, a in add["artifacts"].items():
        if fw.sha_file(REPO / a["path"]) != a["file_sha256"]:
            fw.refuse(f"{m} artifact differs from the addendum")
    inp = add["inputs_2027"]
    for key, p in (("served_rows_sha256", fa.SERVED_ROWS), ("served_features_sha256", fa.FEAT_SERVED),
                   ("keys_rows_sha256", fw.ROWS_PATH), ("keys_features_sha256", chl.KEY_FEATS)):  # fmt: skip
        if fw.sha_file(p) != inp[key]:
            fw.refuse(f"2026-27 input {p.name} differs from the addendum")
    if fw.sha_file(COVERAGE) != add["coverage_sha256"]:
        fw.refuse("coverage report differs from the addendum")
    if git is not None:
        for rel in (ADD_REL, STAMP_REL, COVERAGE_REL):
            if not git(["ls-files", "--error-unmatch", rel]) or not git(
                ["diff", "--quiet", "HEAD", "--", rel]
            ):
                fw.refuse(
                    f"{rel} is not committed clean (pin and coverage must be committed before the join)"
                )
    return sha


def read_logged(sha: str, path: Path | None = None) -> bool:
    p = path or READ_LOG
    if not p.exists():
        return False
    return any(json.loads(x).get("addendum_sha256") == sha for x in p.read_text(encoding="utf-8").splitlines()
               if x.strip())  # fmt: skip


def append_read_line(sha: str, path: Path | None = None) -> None:
    p = path or READ_LOG
    if read_logged(sha, p):
        fw.refuse("this addendum was already read once (one logged read)")
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps({"addendum_sha256": sha, "at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                             "segments_py_sha256": fw.sha_file(Path(__file__))}, sort_keys=True) + "\n")  # fmt: skip


# ============================================================================================ read
def mu_p(d: pd.DataFrame, market: str, corr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = d["mu"].to_numpy(float) + corr
    return mu, chl.prob_home_over(mu, d, market, d["line_home"].to_numpy(float))


def verdict(n_dates: int, s: dict[str, Any], holm_p: float) -> str:
    if n_dates < N_MIN_DATES:
        return "INSUFFICIENT-N"
    if holm_p < 0.05:
        return "IMPROVES-ACCURACY" if s["point"] > 0 else "WORSE"
    return "NO-DIFFERENCE"


def plumbing(d: pd.DataFrame, market: str, a: dict[str, np.ndarray], act: np.ndarray) -> dict[str, Any]:
    ok = a["callable"] & ~np.isnan(act)
    dates = d["game_day"].to_numpy()[ok]
    mu_s = d["mu"].to_numpy(float)[ok]
    mu_c = mu_s + a["candidate"][ok]
    mu_k = mu_s + a["counterpart"][ok]
    out = {"served_mae_true": float(np.mean(np.abs(act[ok] - mu_s))), "seeds": []}
    passes = 0
    for seed in PLUMB_SEEDS:
        rng = np.random.default_rng(seed)
        sh = act[ok].copy()
        for day in set(dates.tolist()):
            m = dates == day
            sh[m] = rng.permutation(sh[m])
        g = fa.paired_stat(dates, np.abs(sh - mu_k) - np.abs(sh - mu_c))
        passes += int(g["ci95"][0] is not None and g["ci95"][0] > 0)
        out["seeds"].append({"seed": seed, "served_mae_shuffled": float(np.mean(np.abs(sh - mu_s))),
                             "segment_part_gain": g["point"], "ci95": g["ci95"]})  # fmt: skip
    out["segment_part_pass_share"] = passes / len(PLUMB_SEEDS)
    out["stop"] = out["segment_part_pass_share"] > 0.10
    return out


def pnl_block(k: pd.DataFrame, market: str, a: dict[str, np.ndarray], act: np.ndarray) -> dict[str, Any]:
    ok = a["callable"]
    k, act = k.loc[ok].reset_index(drop=True), act[ok]
    sel = k["selection"].str.lower().to_numpy()
    home = np.isin(sel, ["home", "over"])
    side = np.where(home, 1.0, -1.0)
    ask = k["ask"].astype(float).to_numpy()
    allin = ask + fp.fee(ask)

    def psel(corr: np.ndarray) -> np.ndarray:
        _, ph = mu_p(k, market, corr)
        return np.where(home, ph, 1 - ph)

    p_s, p_c, p_0 = psel(np.zeros(len(k))), psel(a["candidate"][ok]), psel(a["shift_only"][ok])
    sides = {
        "served_as_served": side,
        "control_served_prob_rule": np.where(p_s - allin >= 0, side, 0.0),
        "candidate_rule": np.where(p_c - allin >= 0, side, 0.0),
        "shift_only_rule": np.where(p_0 - allin >= 0, side, 0.0),
    }
    out: dict[str, Any] = {"keys": len(k), **{n: fp.block(k, s, ask, act) for n, s in sides.items()}}
    line, dates = k["line_home"].to_numpy(float), k["game_day"].to_numpy()

    def pnl(s: np.ndarray) -> np.ndarray:
        return fp.bet_pnl(fp.side_won(s, act, line), np.where(s != 0, ask, np.nan))

    good = ~np.isnan(act)
    for name in ("candidate_rule", "shift_only_rule"):
        diff = pnl(sides[name]) - pnl(sides["control_served_prob_rule"])
        out[f"{name}_minus_control"] = {
            **fa.paired_stat(dates[good], diff[good]),
            "units": float(diff[good].sum()),
        }
    return out


def cmd_read(a: argparse.Namespace) -> int:
    fw.require_opt_in(a.allow_2027_outcomes, "2026-27 outcomes (inv-segments read)")
    sha = guard()
    arts = {m: json.loads(ART[m].read_text(encoding="utf-8")) for m in ART}
    srv, keys = served_2027(), keys_2027()
    append_read_line(sha)
    finals = fw.index_final_scores()
    srv, st1 = fw.join_outcomes(srv, finals, True)
    keys, st2 = fw.join_outcomes(keys, finals, True)
    res: dict[str, Any] = {"addendum_sha256": sha, "join_stats": {"served": dict(st1), "keys": dict(st2)},
                           "markets": {}}  # fmt: skip
    fam = []
    for market, art in arts.items():
        model = "ncaab-spread-v7" if market == "spread" else "ncaab-total-v6"
        d = srv[srv["model_id"] == model].reset_index(drop=True)
        aa = apply_art(art, d)
        act = d["actual_margin" if market == "spread" else "actual_total"].to_numpy(float)
        ok = aa["callable"] & ~np.isnan(act)
        dd = d.loc[ok].reset_index(drop=True)
        mu_s = dd["mu"].to_numpy(float)
        arms = {}
        for nm in ("candidate", "counterpart", "shift_only"):
            if nm == "counterpart" and art["counterpart"] == "raw":
                continue
            arms[nm] = mu_p(dd, market, aa[nm][ok])
        acc = chl.accuracy_block(dd["game_day"].to_numpy(), act[ok], dd["line_home"].to_numpy(float), mu_s,
                                 dd["p_home_or_over_served"].to_numpy(float), arms)  # fmt: skip
        dates = dd["game_day"].to_numpy()
        ae_c = np.abs(act[ok] - arms["candidate"][0])
        ae_k = np.abs(act[ok] - (arms["counterpart"][0] if "counterpart" in arms else mu_s))
        seg_part = fa.paired_stat(dates, ae_k - ae_c)
        n_dates = len(set(dates.tolist()))
        fam.append((market, "candidate_vs_served", acc["candidate"]["d_mae"], n_dates))
        fam.append((market, "candidate_vs_counterpart", seg_part, n_dates))
        kk = keys[keys["model_id"] == model].reset_index(drop=True)
        ka = kk["actual_margin" if market == "spread" else "actual_total"].to_numpy(float)
        res["markets"][market] = {
            "served_games": len(d),
            "callable_scored_games": int(ok.sum()),
            "dates": n_dates,
            "accuracy": acc,
            "segment_part_vs_counterpart": seg_part,
            "plumbing": plumbing(d, market, aa, act),
            "pnl": pnl_block(kk, market, apply_art(art, kk), ka),
        }
    adj = holm([s["p_two_sided"] for *_, s, _ in fam])
    res["family"] = [
        {"market": m, "test": t, "point": s["point"], "ci95": s["ci95"], "p_two_sided": s["p_two_sided"],
         "holm_p": h, "n_dates": nd, "verdict": verdict(nd, s, h)}
        for (m, t, s, nd), h in zip(fam, adj, strict=True)
    ]  # fmt: skip
    fw.write_json(RESULT, res)
    print(json.dumps(res["family"], indent=1))
    return 0


STAGES: dict[str, Callable[[argparse.Namespace], int]] = {
    "cache": cmd_cache,
    "discover": cmd_discover,
    "select": cmd_select,
    "ml-check": cmd_ml_check,
    "coverage": cmd_coverage,
    "pin": cmd_pin,
    "verify-pin": cmd_verify_pin,
    "read": cmd_read,
}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=list(STAGES))
    p.add_argument("--allow-2027-outcomes", action="store_true")
    a = p.parse_args(argv)
    return STAGES[a.stage](a)


if __name__ == "__main__":
    raise SystemExit(main())
