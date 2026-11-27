"""Structural angles on prior NCAAF seasons (quick-261127-3kq Task 3): soft segments, cross-market coherence and
maker vs taker; outcome-free current-season Polymarket quote counts; 2027 capture proposals (designs only).

Prior seasons only (operator hard rule 2026-11-27): see ``ncaaf_common_261127.PRIOR_SEASON_RULE``. Inputs are the
outcome-free Task 1 export (baseline_predictions.parquet) and guarded copies; target-game outcomes come only from
``join_outcomes``, only in ``run`` and ``rehearse``, which refuse to start unless the pinned rule is committed and
unmodified. ``run`` reads the holdout exactly once per rule sha (read_log.jsonl). Current-season quotes are read
for counts and distributions only: no game result, ledger result, CLV or close-minus-entry statistic.

Subcommands (repo root, OPENBLAS_NUM_THREADS=1):
  rule        write rule_structural_261127.json and its .sha256 (outcome-free definitions and counts)
  verify-pin  recompute the canonical rule sha256 and compare to the stamp
  current     outcome-free current-season quote counts (needs MODEL_PREDICTION_RUNTIME_ROOT or --runtime-root)
  rehearse    real-data dry run: sides on train, validation scored as a pseudo-holdout, written to --out-dir
  run         the one-shot holdout read -> structural_card.{json,md}
Prices are percent or cents only.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "baseline_261127"))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))

import ncaaf_common_261127 as nc

DATA = nc.LAB_DIR / "structural"
OUT = REPO / "outputs" / "ncaaf" / "structural_261127"
CARD_JSON = OUT / "structural_card.json"
CARD_MD = OUT / "structural_card.md"
READ_LOG = OUT / "read_log.jsonl"
RULE_PATH = HERE / "rule_structural_261127.json"
RULE_SHA_PATH = HERE / "rule_structural_261127.sha256"
CURRENT_CACHE = DATA / "current_season_counts.json"
PMF_CACHE = DATA / "c1_consensus_pmf_fit.json"

BASELINE_DIR = HERE.parent / "baseline_261127"
BASELINE_RULE = BASELINE_DIR / "rule_baseline_261127.json"
BASELINE_OUT = REPO / "outputs" / "ncaaf" / "baseline_261127"
BASELINE_MANIFEST = BASELINE_OUT / "baseline_manifest.json"
BASELINE_CARD = BASELINE_OUT / "baseline_card.json"
PARQUET = nc.LAB_DIR / "baseline" / "baseline_predictions.parquet"
CFBD_GAMES_DIR = nc.LAB_DIR / "baseline" / "cfbd" / "games"
LOPSIDED_PREREG = REPO / "outputs" / "ncaaf" / "cfb_lopsided_prereg.json"

K_3 = 16
ALPHA = 0.05 / K_3  # one-sided Bonferroni
Z_POWER = 0.8416212335729143  # z at 80% power
MIN_BETS = 100
N_BOOT, BOOT_SEED = 4000, 17
R2_EDGE = 3.0  # |v7.1 mu - close| in points
C1_GAP = 0.03  # |ML no-vig - spread-implied| in probability
C1_PRICE_CAP = 0.99  # bought-side fair + premium must be below this
TAKER_COEF = 0.07
FEE_CURVE_CENTS = (20, 35, 50, 65, 80)
G5 = ("American Athletic", "Conference USA", "Mid-American", "Mountain West", "Sun Belt")
SEGMENTS = ("fbs_vs_fcs", "g5_vs_g5", "weeks_0_4", "postseason", "low_liquidity")
LOW_LIQ_TERCILE = 2.0 / 3.0
MAKER_LABEL = "maker reference: fill at fair - 1 cent, zero fee (fill not assured)"
CURRENT_SEASON_USE = "outcome_free_counts_only"


def verdict_names() -> list[str]:
    names = [f"R1_{m}_{s}" for s in SEGMENTS for m in ("spread", "total")]
    names += [f"R2_spread_{s}" for s in SEGMENTS]
    names.append("C1_ml_vs_spread")
    return names


# ================================================================================================ prices
def fee(price: Any) -> Any:
    """Taker fee per share, 0.07 x p x (1 - p) (``portfolio.auto_buyer_ledger.taker_fee_per_share``)."""
    p = np.clip(np.asarray(price, dtype=float), 0.0, 1.0)
    return TAKER_COEF * p * (1.0 - p)


def returns(won: np.ndarray, cost: np.ndarray) -> np.ndarray:
    """Per-unit-staked return buying one share at ``cost`` (pays 1 on a win)."""
    return np.where(won, 1.0 / cost, 0.0) - 1.0


def _boot(dates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    _, inv = np.unique(dates, return_inverse=True)
    d = int(inv.max()) + 1
    rng = np.random.default_rng(BOOT_SEED)
    draws = rng.integers(0, d, size=(N_BOOT, d))
    w = np.zeros((N_BOOT, d))
    np.add.at(w, (np.repeat(np.arange(N_BOOT), d), draws.ravel()), 1.0)
    return inv, w


def boot_means(dates: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Date-clustered bootstrap means (4000 resamples, seed 17)."""
    inv, w = _boot(dates)
    d = w.shape[1]
    s = w @ np.bincount(inv, weights=values, minlength=d)
    n = w @ np.bincount(inv, minlength=d).astype(float)
    return s / np.maximum(n, 1.0)


def z_one_sided(alpha: float) -> float:
    return float(statistics.NormalDist().inv_cdf(1.0 - alpha))


def bet_stats(won: np.ndarray, fair: np.ndarray, dates: np.ndarray, *, test: bool = True) -> dict[str, Any]:
    """Record, ROI grid, maker reference and (when ``test``) the K_3-adjusted verdict, p-value and MDE."""
    won = np.asarray(won, dtype=bool)
    fair = np.asarray(fair, dtype=float)
    n = len(won)
    out: dict[str, Any] = {"n_bets": n}
    if n == 0:
        if test:
            out["verdict"] = "INSUFFICIENT-N"
        return out
    wins = int(won.sum())
    price = fair + nc.VERDICT_PREMIUM
    all_in = price + fee(price)
    out.update(
        wins=wins,
        losses=n - wins,
        hit_rate_pct=round(100 * wins / n, 2),
        mean_fair_cents=round(100 * float(fair.mean()), 2),
        mean_all_in_cents=round(100 * float(all_in.mean()), 3),
        break_even_pct=round(100 * float(all_in.mean()), 3),
    )
    grid = {}
    for prem in nc.PRICE_GRID:
        p = fair + prem
        grid[f"premium_{round(100 * prem)}c"] = {
            "mean_all_in_cents": round(100 * float((p + fee(p)).mean()), 3),
            "roi_net_pct": round(100 * float(returns(won, p + fee(p)).mean()), 2),
            "roi_gross_pct": round(100 * float(returns(won, p).mean()), 2),
        }
    out["by_premium"] = grid
    ret = returns(won, all_in)
    gross = returns(won, price)
    out["roi_net_pct"] = round(100 * float(ret.mean()), 2)
    out["roi_gross_pct"] = round(100 * float(gross.mean()), 2)
    out["fee_effect_roi_pts"] = round(100 * float(gross.mean() - ret.mean()), 2)
    maker = fair - nc.MAKER_DISCOUNT
    out["maker_reference"] = {
        "label": MAKER_LABEL,
        "mean_price_cents": round(100 * float(maker.mean()), 2),
        "roi_pct": round(100 * float(returns(won, maker).mean()), 2),
    }
    if not test:
        return out
    bm = boot_means(dates, ret)
    se = float(bm.std(ddof=1)) if len(bm) > 1 else float("nan")
    lb = float(np.quantile(bm, ALPHA))
    p_val = max(float((bm <= 0).mean()), 1.0 / (N_BOOT + 1))
    z_k = z_one_sided(ALPHA)
    a = float(all_in.mean())
    out.update(
        roi_net_ci95_pct=[
            round(100 * float(np.quantile(bm, 0.025)), 2),
            round(100 * float(np.quantile(bm, 0.975)), 2),
        ],
        roi_net_lb_k3_pct=round(100 * lb, 2),
        p_one_sided=round(p_val, 5),
        boot_se_roi_pct=round(100 * se, 3),
        mde_roi_pct=round(100 * (z_k + Z_POWER) * se, 2),
        mde_hit_rate_pts_iid=round(100 * (z_k + Z_POWER) * math.sqrt(a * (1 - a) / n), 2),
    )
    if n < MIN_BETS:
        out["verdict"] = "INSUFFICIENT-N"
    elif lb > 0:
        out["verdict"] = "GO-PROVISIONAL"
    else:
        out["verdict"] = "NO-GO"
    return out


# ================================================================================================ rules (pure)
def fav_residual(y_margin: np.ndarray, close_margin: np.ndarray) -> np.ndarray:
    """(actual - close) toward the closing favourite; NaN at a pick'em close (no favourite)."""
    c = np.asarray(close_margin, dtype=float)
    r = np.sign(c) * (np.asarray(y_margin, dtype=float) - c)
    return np.where(c == 0, np.nan, r)


def choose_side(resid: np.ndarray) -> int:
    """+1 (favourite / over) when the mean residual is above 0, else -1 (underdog / under; also the tie default)."""
    r = np.asarray(resid, dtype=float)
    r = r[~np.isnan(r)]
    if len(r) == 0:
        return -1
    return 1 if float(r.mean()) > 0 else -1


def side_bets(resid: np.ndarray, side: int) -> tuple[np.ndarray, np.ndarray]:
    """(graded mask, won) betting ``side`` on every row; pushes (residual exactly 0) and NaN excluded."""
    r = np.asarray(resid, dtype=float)
    graded = ~np.isnan(r) & (r != 0)
    return graded, (side * r[graded]) > 0


def r2_bets(
    y_margin: np.ndarray, close_margin: np.ndarray, model: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Bet the v7.1 side when |v7.1 mu - close| >= R2_EDGE; pushes excluded."""
    y, c, m = (np.asarray(a, dtype=float) for a in (y_margin, close_margin, model))
    edge = m - c
    res = y - c
    graded = ~np.isnan(edge) & ~np.isnan(c) & (np.abs(edge) >= R2_EDGE) & (res != 0)
    won = np.where(edge > 0, res > 0, res < 0)[graded]
    return graded, won


def c1_bets(
    p_spread: np.ndarray, ml_novig: np.ndarray, home_won: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Coherence: bet the ML side the spread says is underpriced when |gap| >= C1_GAP, at no-vig + 1 cent + fee.

    Returns (bet mask, won, fair of the bought side, counts)."""
    ps, ml = np.asarray(p_spread, dtype=float), np.asarray(ml_novig, dtype=float)
    hw = np.asarray(home_won, dtype=bool)
    gap = ps - ml
    trig = ~np.isnan(gap) & (np.abs(gap) >= C1_GAP)
    fair_side = np.where(gap > 0, ml, 1.0 - ml)
    capped = trig & (fair_side + nc.VERDICT_PREMIUM >= C1_PRICE_CAP)
    bet = trig & ~capped
    won = np.where(gap > 0, hw, ~hw)[bet]
    counts = {
        "triggered": int(trig.sum()),
        "not_bettable_price_cap": int(capped.sum()),
        "bets": int(bet.sum()),
    }
    return bet, won, fair_side[bet], counts


def spread_implied_home_win(
    margin: np.ndarray, total: np.ndarray, early: np.ndarray, fcs: np.ndarray, fit: Mapping[str, Any]
) -> np.ndarray:
    """P(home win) from the train-fit cover-balanced keyed pmf centred at the close (cfb_v7_fit consensus arm)."""
    import cfb_v7_fit as v7

    mu = np.asarray(margin, dtype=float)
    sd = np.exp(
        v7.sd_design(mu, np.asarray(total, float), np.asarray(early, float), np.asarray(fcs, float))
        @ np.array(fit["sd_coef"])
    )
    pm = v7.margin_pmf(mu, sd, v7.key_multipliers(np.array(fit["theta"])), balanced=True)
    return pm[:, v7.M_GRID > 0].sum(axis=1)


# ================================================================================================ inputs
def baseline_rule() -> dict[str, Any]:
    return json.loads(BASELINE_RULE.read_text(encoding="utf-8"))


def _load_cfbd_games_meta() -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """id -> seasonType, home/away conference, through the guard; scores and every other field are never kept."""
    meta: dict[str, dict[str, Any]] = {}
    files = sorted(
        p for p in CFBD_GAMES_DIR.glob("seasonType-both_year-*.json") if not p.name.endswith(".meta.json")
    )
    audit = nc.LoadAudit(path=str(CFBD_GAMES_DIR), sha256="", season_source="field")
    shas = []
    for p in files:
        nc.guard_path(p)
        shas.append(nc.file_sha256(p))
        records = json.loads(p.read_text(encoding="utf-8"))
        for r in nc.iter_prior_season(records, audit, "season", "startDate", event_key="id"):
            meta[str(r["id"])] = {
                "season_type": r.get("seasonType"),
                "home_conf": r.get("homeConference"),
                "away_conf": r.get("awayConference"),
            }
    audit.sha256 = nc.canonical_sha256(shas)
    entry = audit.to_json()
    entry["files"] = [p.name for p in files]
    entry["fields_kept"] = ["id", "seasonType", "homeConference", "awayConference"]
    return meta, entry


def _dispersion() -> tuple[dict[str, float], dict[str, Any]]:
    """event id -> max - min of the per-provider median close spread over distinct non-consensus CFBD providers."""
    rows, audit = nc.load_prior_season_jsonl(
        nc.INPUTS_DIR / "cfbd_lines.jsonl", "season", "start_utc", event_key="cfbd_game_id"
    )
    if audit.rows_dropped_current_season or audit.rows_refused_unverifiable:
        raise nc.PriorSeasonGuardError("guarded cfbd_lines copy holds rows the guard drops")
    by: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        eid = r.get("espn_event_id")
        if not eid or str(r.get("espn_match_status", "")).startswith("NO_CALL"):
            continue
        if r.get("provider") == "consensus" or r.get("spread_home_close") is None:
            continue
        by[str(eid)][str(r["provider"])].append(float(r["spread_home_close"]))
    out = {}
    for eid, prov in by.items():
        if len(prov) >= 2:
            meds = [statistics.median(v) for v in prov.values()]
            out[eid] = max(meds) - min(meds)
    return out, audit.to_json()


def check_upstream() -> tuple[str, str]:
    """(status, reason) of Task 1; the parquet and every guarded copy must match their manifest sha256s."""
    if not BASELINE_CARD.is_file():
        return "NOT_RUN_UPSTREAM", "baseline_card.json missing"
    st = json.loads(BASELINE_CARD.read_text(encoding="utf-8")).get("status")
    if st not in ("OK", "OK_V5_UNVERIFIED"):
        return "NOT_RUN_UPSTREAM", f"Task 1 baseline card status {st}"
    man = json.loads(BASELINE_MANIFEST.read_text(encoding="utf-8"))
    if nc.file_sha256(PARQUET) != man["parquet_sha256"]:
        return "NOT_RUN_UPSTREAM", "baseline parquet differs from its manifest sha256"
    for name, fa in man["prior_season_audit"]["files"].items():
        p = nc.INPUTS_DIR / f"{name}.jsonl"
        if p.is_file() and nc.file_sha256(p) != fa["copy_sha256"]:
            return "NOT_RUN_UPSTREAM", f"guarded copy {name} differs from its manifest sha256"
    return "OK", ""


def load_frame() -> tuple[Any, dict[str, Any]]:
    """Outcome-free frame: parquet + window + segment flags + dispersion. Returns (frame, per-file audits)."""
    import pandas as pd

    man = json.loads(BASELINE_MANIFEST.read_text(encoding="utf-8"))
    df = pd.read_parquet(PARQUET)
    bad = [c for c in df.columns if c in ("margin", "total", "home_score", "away_score") or "score" in c]
    if bad:
        raise nc.PriorSeasonGuardError(f"outcome column(s) in the baseline export: {bad}")
    df["event_id"] = df["event_id"].astype(str)
    if not all(nc.is_prior_season(s, k) for s, k in zip(df["season"], df["start_utc"], strict=True)):
        raise nc.PriorSeasonGuardError("baseline export holds a current-season row")
    bounds = baseline_rule()["split"]
    df["window"] = [nc.window_of(d, bounds) for d in df["eastern_date"]]
    meta, games_audit = _load_cfbd_games_meta()
    missing = sorted(set(df["event_id"]) - set(meta))
    df["postseason"] = [(meta.get(e) or {}).get("season_type") == "postseason" for e in df["event_id"]]
    df["g5_vs_g5"] = [
        (meta.get(e) or {}).get("home_conf") in G5 and (meta.get(e) or {}).get("away_conf") in G5
        for e in df["event_id"]
    ]
    disp, disp_audit = _dispersion()
    df["dispersion"] = df["event_id"].map(disp)
    kick = max(nc.iso_utc(nc.parse_kickoff(k)) for k in df["start_utc"])
    files = {
        "baseline_parquet": {
            "path": str(PARQUET),
            "sha256": man["parquet_sha256"],
            "rows_kept": len(df),
            "rows_dropped_current_season": 0,
            "max_season_kept": int(df["season"].max()),
            "max_kickoff_kept": kick,
            "note": "Task 1 outcome-free export (built from guarded copies; manifest sha)",
        },
        "cfbd_games_meta": games_audit,
        "cfbd_lines": {**man["prior_season_audit"]["files"]["cfbd_lines"], "reread": disp_audit},
    }
    files["cfbd_games_meta"]["event_ids_without_meta"] = len(missing)
    return df, files


def dispersion_cut(df: Any) -> float:
    tr = df[(df["window"] == "train") & df["dispersion"].notna()]["dispersion"]
    return float(tr.quantile(LOW_LIQ_TERCILE))


def segment_masks(df: Any, cut: float) -> dict[str, np.ndarray]:
    post = df["postseason"].to_numpy(bool)
    return {
        "fbs_vs_fcs": df["is_fcs"].to_numpy(bool),
        "g5_vs_g5": df["g5_vs_g5"].to_numpy(bool),
        "weeks_0_4": (df["week"].to_numpy() <= 4) & ~post,
        "postseason": post,
        "low_liquidity": (df["dispersion"].to_numpy(float) > cut),
    }


def c1_eligible(df: Any) -> np.ndarray:
    return (
        (df["season"].to_numpy() >= 2021)
        & df["cfbd_ml_novig_home"].notna().to_numpy()
        & df["cfbd_close_margin"].notna().to_numpy()
        & df["cfbd_close_total"].notna().to_numpy()
    )


def _early_fcs(df: Any) -> tuple[np.ndarray, np.ndarray]:
    import cfb_v7_fit as v7

    g = np.fmin(df["v71_home_games"].to_numpy(float), df["v71_away_games"].to_numpy(float))
    early = np.where(np.isnan(g), 1.0, (g < v7.EARLY_GAMES).astype(float))
    return early, df["is_fcs"].to_numpy(float)


# ================================================================================================ rule and pin
def build_rule() -> dict[str, Any]:
    df, files = load_frame()
    cut = dispersion_cut(df)
    masks = segment_masks(df, cut)
    lined_s = df["close_home_margin"].notna().to_numpy() & (df["close_home_margin"].to_numpy(float) != 0)
    lined_t = df["close_total"].notna().to_numpy()
    called = df["v71_mu"].notna().to_numpy()
    counts: dict[str, Any] = {}
    for seg, m in masks.items():
        counts[seg] = {
            w: {
                "spread_lined_non_pickem": int((m & lined_s & (df["window"] == w)).sum()),
                "total_lined": int((m & lined_t & (df["window"] == w)).sum()),
                "v71_called_spread_lined": int((m & lined_s & called & (df["window"] == w)).sum()),
            }
            for w in ("train", "validation", "holdout")
        }
    c1 = c1_eligible(df)
    tr = df[(df["window"] == "train") & df["dispersion"].notna()]
    man = json.loads(BASELINE_MANIFEST.read_text(encoding="utf-8"))
    brule = baseline_rule()
    return {
        "id": "ncaaf-structural-rule-1",
        "plan": "quick-261127-3kq Task 3",
        "prior_season_rule": nc.PRIOR_SEASON_RULE,
        "baseline_rule_sha256": nc.canonical_sha256(brule),
        "split": brule["split"],
        "inputs": {
            "baseline_parquet_sha256": man["parquet_sha256"],
            "cfbd_lines_copy_sha256": man["prior_season_audit"]["files"]["cfbd_lines"]["copy_sha256"],
            "cfbd_games_meta_sha256": files["cfbd_games_meta"]["sha256"],
            "outcome_source": "join_outcomes (pinned v5 replay rows, sha prefix "
            + nc.OUTCOME_SOURCE_SHA_PREFIX
            + ")",
        },
        "K_3": K_3,
        "alpha_one_sided": ALPHA,
        "verdict_names": verdict_names(),
        "verdict_price": {
            "spread_total": "fair 50 cents at the ESPN close + 1 cent + taker fee = 52.75 cents all-in (52.75% break-even)",
            "C1": "per bet: the bought side's CFBD no-vig close + 1 cent + taker fee 0.07 x p x (1 - p); mean all-in reported",
            "grid": "premium 0, 1, 2 cents over fair (sensitivity rows only)",
            "maker_reference": MAKER_LABEL,
            "fee_formula": "0.07 x p x (1 - p) (portfolio/auto_buyer_ledger.taker_fee_per_share); no rebate assumed",
        },
        "bootstrap": {"clustering": "eastern date", "resamples": N_BOOT, "seed": BOOT_SEED},
        "statistics": {
            "verdict_lower_bound": "date-clustered bootstrap quantile alpha = 0.05/16 of the mean fee-netted return",
            "p_one_sided": "max(share of bootstrap means <= 0, 1/(B+1)), B = 4000",
            "mde_roi": "(z(1 - 0.05/16) + z(0.80)) x the date-clustered bootstrap SE of the mean return, in ROI percent",
            "mde_hit_rate_iid": "(z(1 - 0.05/16) + z(0.80)) x sqrt(a(1-a)/n), a = mean all-in; iid, optimistic, label only",
            "min_holdout_bets": MIN_BETS,
        },
        "segments": {
            "fbs_vs_fcs": "is_fcs (one team FCS)",
            "g5_vs_g5": "both teams' as-of-season CFBD conference (the game's own season payload) in "
            + ", ".join(G5),
            "weeks_0_4": "week <= 4 and not postseason",
            "postseason": "CFBD seasonType == postseason (holdout has 92 lined games: INSUFFICIENT-N by construction)",
            "low_liquidity": (
                "CFBD close-spread dispersion (max - min over distinct non-consensus providers of each provider's median "
                "spread_home_close; 2+ providers) strictly above the train 66.7th percentile"
            ),
            "low_liquidity_cut_points": cut,
            "low_liquidity_train_share_pct": round(100 * float((tr["dispersion"] > cut).mean()), 2),
            "counts_by_window": counts,
        },
        "rules": {
            "R1": (
                "model-free segment bias: side chosen on train + validation by the sign of the mean residual (actual - "
                "ESPN close; spreads toward the closing favourite, pick'em closes excluded; totals over/under); mean > 0 "
                "-> favourite/over, else underdog/under (tie default); bet every holdout segment game on that side; "
                "pushes excluded. 5 segments x (spread, total) = 10 tests"
            ),
            "R2": f"v7.1 disagreement: bet the v7.1 side when |v7.1 mu - ESPN close| >= {R2_EDGE} points; spreads; "
            "pushes excluded; v7.1 no-calls never bet. 5 tests",
            "C1": (
                f"coherence: CFBD 2021+ games with a no-vig ML close, a CFBD multi-book close spread and total; P(home "
                f"win) implied by the close spread from a consensus keyed pmf (cfb_v7_fit.fit_margin_pmf balanced, KEY_RIDGE "
                f"10) refit on the train window (early = min v7.1 games < EARLY_GAMES, no history -> early); when "
                f"|no-vig - spread-implied| >= {round(100 * C1_GAP)} points, buy the ML side the spread says is "
                f"underpriced at its no-vig + 1 cent + fee; bought-side fair + 1 cent >= {round(100 * C1_PRICE_CAP)} "
                f"cents is not bettable. 1 test"
            ),
            "C1_eligible_by_window": {
                w: int((c1 & (df["window"] == w).to_numpy()).sum())
                for w in ("train", "validation", "holdout")
            },
        },
        "no_go": [
            (
                "a rule is NO-GO unless its K_3-adjusted lower bound of fee-netted ROI at the verdict price is above 0 with "
                "at least 100 holdout bets"
            ),
            "fewer than 100 holdout bets is INSUFFICIENT-N, never a pass",
            "a positive result only in a descriptive table or only at premium 0 is never a pass",
            "every GO is PROVISIONAL: every lined window 2016-2025 was read before",
            "current-season counts carry no verdict",
        ],
        "holdout_read": "one read per rule sha, logged in read_log.jsonl before scoring; a second read is refused",
        "lopsided_prereg_note": (
            "outputs/ncaaf/cfb_lopsided_prereg.json (forward FBS-vs-FCS / lopsided pre-registration) is separate, "
            "untouched and not substituted by R1"
        ),
        "current_season_part": {
            "use": CURRENT_SEASON_USE,
            "source": "<runtime root>/odds/ncaaf/<date>/polymarket_snapshots.jsonl, read-only",
            "fields_whitelist": sorted(SNAPSHOT_FIELDS) + ["long.ask", "long.bid", "short.ask", "short.bid"],
            "counts": [
                "two-sided share and bid-ask width per market type",
                "observation cadence (pooled gaps between consecutive pre-start observations per contract)",
                "resting-bid trade-through counts (first pre-start best bid; filled iff a later pre-start ask <= it)",
                (
                    "ladder coherence violations (spread, total, ML vs the 1.5-point spread rungs) where the covering pair's "
                    "asks plus fees are below 100 cents, and their persistence across consecutive observation snapshots of the event (snapshots are hours apart: cadence median about 5.5 h)"
                ),
                "low-liquidity counts (width 2 cents or less vs wider)",
                (
                    "every count by market family parsed from market_slug (full game, half, quarter, team total); the "
                    "snapshot market_type alone mixes them"
                ),
            ],
            "never": "no game result, ledger result, CLV, close-minus-entry or settled-status statistic",
        },
        "caveats": [
            (
                "no v7.1 number in the train or validation windows is out-of-sample (stage 2 fit <= 2022-11-11, grid "
                "selected 2022-11-12..2024-11-14); the holdout through 2024-11-14 is inside v7.1's selection window (R2)"
            ),
            "CFBD values are current-revised; ESPN closes carry no timestamp; 2024 on the ESPN close is a single book",
            (
                "the dispersion provider mix shifts (2016-19 aggregators, 2021-22 Bovada/William Hill, 2024-25 Bovada/DK/"
                "ESPN Bet), so the train-fixed cut selects different shares by season"
            ),
            "every lined window 2016-2025 has been read before",
        ],
    }


def cmd_rule(_: argparse.Namespace) -> int:
    rule = build_rule()
    sha = nc.canonical_sha256(rule)
    RULE_PATH.write_text(json.dumps(rule, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    RULE_SHA_PATH.write_text(f"{sha}  {RULE_PATH.name}\n", encoding="utf-8", newline="\n")
    print(sha)
    return 0


def rule_sha() -> tuple[bool, str, str]:
    sha = nc.canonical_sha256(json.loads(RULE_PATH.read_text(encoding="utf-8")))
    stamp = RULE_SHA_PATH.read_text(encoding="utf-8").split()[0]
    return sha == stamp, sha, stamp


def cmd_verify_pin(_: argparse.Namespace) -> int:
    if not RULE_PATH.is_file():
        print("no rule file")
        return 2
    ok, sha, stamp = rule_sha()
    print(json.dumps({"ok": ok, "recomputed": sha, "stamp": stamp}))
    return 0 if ok else 2


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=REPO, capture_output=True, text=True, check=False
    ).stdout.strip()


def pin_guard() -> str:
    """Rule hash == stamp, the rule commit is an ancestor of HEAD, and the rule and stamp are clean; else exit 2."""
    ok, sha, _ = rule_sha()
    rel = RULE_PATH.relative_to(REPO).as_posix()
    commit = _git("log", "-1", "--format=%H", "--", rel)
    anc = subprocess.run(
        ["git", "merge-base", "--is-ancestor", commit or "HEAD~0", "HEAD"], cwd=REPO, check=False
    )
    dirty = _git("status", "--porcelain", "--", rel, RULE_SHA_PATH.relative_to(REPO).as_posix())
    if not ok or not commit or anc.returncode != 0 or dirty:
        print("rule hash mismatch, rule not committed, not an ancestor of HEAD, or modified", file=sys.stderr)
        raise SystemExit(2)
    return sha


def read_log_entries(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def claim_holdout_read(path: Path, sha: str, payload: Mapping[str, Any]) -> None:
    """Append the one holdout-read line for ``sha``; refuse (exit 2) when this sha already read the holdout."""
    if any(e.get("rule_sha256") == sha for e in read_log_entries(path)):
        print(f"holdout already read under rule sha {sha[:12]}; refused", file=sys.stderr)
        raise SystemExit(2)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = {"rule_sha256": sha, "at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), **payload}
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(line, sort_keys=True) + "\n")


# ================================================================================================ current season
SNAPSHOT_FIELDS = frozenset(
    {
        "event_id",
        "market_type",
        "market_slug",
        "market_id",
        "market_state",
        "line",
        "team",
        "observed_at_utc",
        "event_start_utc",
        "timestamp_valid",
        "reconstructed",
    }
)
_SIDE_FIELDS = ("ask", "bid")


def project_snapshot_row(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Whitelist at parse: only quote fields survive; any result, score, settlement or CLV field is dropped here."""
    out = {k: raw.get(k) for k in SNAPSHOT_FIELDS}
    for side in ("long", "short"):
        s = raw.get(side) or {}
        out[side] = {k: s.get(k) for k in _SIDE_FIELDS}
    return out


def iter_snapshots(root: Path) -> Iterable[dict[str, Any]]:
    odds = root / "odds" / "ncaaf"
    for d in sorted(p for p in odds.iterdir() if (p / "polymarket_snapshots.jsonl").is_file()):
        with (d / "polymarket_snapshots.jsonl").open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield project_snapshot_row(json.loads(line))


def _q(xs: list[float], p: float) -> float | None:
    if not xs:
        return None
    return round(float(np.quantile(np.asarray(xs, dtype=float), p)), 3)


_SLUG_TAIL = re.compile(r"-\d{4}-\d{2}-\d{2}(?:-(.*))?$")


def market_family(slug: str, market_type: str) -> tuple[str, str]:
    """(report family, ladder key) parsed from market_slug. The snapshot market_type 'spread' / 'total' mixes the
    full game with halves (1h), quarters (1q..4q) and team totals (tt-<team>, tt1h-<team>); a ladder never spans
    two families."""
    m = _SLUG_TAIL.search(slug or "")
    tail = (m.group(1) or "") if m else None
    if tail is None:
        return f"{market_type}:unparsed", f"{market_type}:unparsed:{slug}"
    if market_type == "moneyline":
        fam = "full" if tail == "" else f"period_{tail}"
        return f"moneyline:{fam}", f"moneyline:{fam}"
    if market_type == "spread":
        sm = re.match(r"^(?:(\w+?)-)?(?:pos|neg)-", tail)
        if not sm:
            return "spread:unparsed", f"spread:unparsed:{slug}"
        period = sm.group(1)
        if period is None:
            return "spread:full", "spread:full"
        coarse = "half" if period.endswith("h") else ("quarter" if period.endswith("q") else period)
        return f"spread:{coarse}", f"spread:{period}"
    if market_type == "total":
        if tail.startswith("total-"):
            return "total:full", "total:full"
        tm = re.match(r"^tt(\w*?)-([a-z0-9]+)-\d", tail)
        if tm:
            coarse = "team_half" if tm.group(1) else "team"
            return f"total:{coarse}", f"total:tt{tm.group(1)}:{tm.group(2)}"
        pm = re.match(r"^(\d[hq])-\d", tail)
        if pm:
            coarse = "half" if pm.group(1).endswith("h") else "quarter"
            return f"total:{coarse}", f"total:{pm.group(1)}"
    return f"{market_type}:unparsed", f"{market_type}:unparsed:{slug}"


def legs_of(rows: list[dict[str, Any]]) -> list[tuple[str, str, float, float, str]]:
    """Ladder legs of one event at one observation minute: (kind, market_id+side, threshold, ask, type).

    Every contract becomes 'over' (ref margin > t; total > t) or 'under' (ref margin < t; total < t). Spreads and
    moneylines use one reference team per event (the alphabetically first spread anchor, else the ML team)."""
    spread_teams = sorted({str(r["team"]) for r in rows if r["market_type"] == "spread" and r.get("team")})
    all_teams = sorted(
        {str(r["team"]) for r in rows if r["market_type"] in ("spread", "moneyline") and r.get("team")}
    )
    ref = spread_teams[0] if spread_teams else (all_teams[0] if all_teams else None)
    two = len(all_teams) == 2
    latest: dict[str, dict[str, Any]] = {}
    for r in rows:  # one observation per market within the minute: the latest
        mid = str(r.get("market_id"))
        if mid not in latest or str(r.get("observed_at_utc")) >= str(latest[mid].get("observed_at_utc")):
            latest[mid] = r
    legs = []
    for r in latest.values():
        mt, line, team = r["market_type"], r.get("line"), r.get("team")
        la, sa = (r.get("long") or {}).get("ask"), (r.get("short") or {}).get("ask")
        if mt == "total" and line is not None:
            t, long_kind = float(line), "over"
        elif mt == "spread" and line is not None and team is not None and ref is not None:
            if team == ref:
                t, long_kind = -float(line), "over"
            elif two:
                t, long_kind = float(line), "under"
            else:
                continue
        elif mt == "moneyline" and team is not None and ref is not None:
            if team == ref:
                t, long_kind = 0.0, "over"
            elif two:
                t, long_kind = 0.0, "under"
            else:
                continue
        else:
            continue
        short_kind = "under" if long_kind == "over" else "over"
        mid = str(r.get("market_id"))
        if la is not None:
            legs.append((long_kind, f"{mid}:long", t, float(la), mt))
        if sa is not None:
            legs.append((short_kind, f"{mid}:short", t, float(sa), mt))
    return legs


def ladder_violations(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Covering pairs (over at t1, under at t2, t1 < t2, or t1 == t2 on a half point; distinct markets) whose asks
    plus taker fees are below 100 cents. Category: total, spread, or ml_vs_spread (ML leg with a 1.5-point rung)."""
    legs = legs_of(rows)
    out = []
    for ko, ido, t1, a1, m1 in legs:
        if ko != "over":
            continue
        for ku, idu, t2, a2, m2 in legs:
            if ku != "under" or ido.split(":")[0] == idu.split(":")[0]:
                continue
            if not (t1 < t2 or (t1 == t2 and t1 % 1 != 0)):
                continue
            kinds = {m1, m2}
            if kinds == {"total"}:
                cat = "total"
            elif kinds == {"spread"}:
                cat = "spread"
            elif kinds == {"spread", "moneyline"} and abs(t1 if m1 == "spread" else t2) == 1.5:
                cat = "ml_vs_spread"
            else:
                continue
            cost = a1 + a2 + float(fee(a1)) + float(fee(a2))
            if cost < 1.0:
                out.append({"category": cat, "pair": f"{ido}|{idu}", "cost_cents": round(100 * cost, 3)})
    return out


def current_season_counts(rows_iter: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Counts and distributions only. Filters in order: pre-start, then valid/unreconstructed, then open."""
    stage: Counter[str] = Counter()
    by_contract: dict[str, list[tuple[datetime, dict[str, Any]]]] = defaultdict(list)
    by_batch: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows_iter:
        stage["rows"] += 1
        obs, start = nc.parse_kickoff(r.get("observed_at_utc")), nc.parse_kickoff(r.get("event_start_utc"))
        if obs is None or start is None or obs >= start:
            continue
        stage["pre_start"] += 1
        if r.get("timestamp_valid") is not True or r.get("reconstructed") is not False:
            continue
        stage["pre_start_valid"] += 1
        if r.get("market_state") != "MARKET_STATE_OPEN":
            continue
        stage["pre_start_valid_open"] += 1
        by_contract[str(r.get("market_slug"))].append((obs, r))
        by_batch[(str(r.get("event_id")), str(r.get("observed_at_utc"))[:16])].append(r)
    per_type: dict[str, Any] = {}
    widths: dict[str, list[float]] = defaultdict(list)
    two_sided: Counter = Counter()
    n_rows: Counter = Counter()
    gaps: dict[str, list[float]] = defaultdict(list)
    tt: dict[str, Counter] = defaultdict(Counter)
    events: dict[str, set[str]] = defaultdict(set)
    contracts: Counter = Counter()
    for slug, obs_rows in by_contract.items():
        obs_rows.sort(key=lambda x: x[0])
        mt = market_family(slug, str(obs_rows[0][1].get("market_type")))[0]
        contracts[mt] += 1
        events[mt].add(str(obs_rows[0][1].get("event_id")))
        for i, (t, r) in enumerate(obs_rows):
            n_rows[mt] += 1
            la, lb = r["long"]["ask"], r["long"]["bid"]
            if la is not None and lb is not None:
                two_sided[mt] += 1
                widths[mt].append(100 * (float(la) - float(lb)))
            if i:
                gaps[mt].append((t - obs_rows[i - 1][0]).total_seconds() / 60.0)
        for side in ("long", "short"):
            first = next(((i, r) for i, (_, r) in enumerate(obs_rows) if r[side]["bid"] is not None), None)
            if first is None:
                continue
            i0, r0 = first
            b0 = float(r0[side]["bid"])
            tt[mt]["contract_sides_with_bid"] += 1
            later = [r[side]["ask"] for _, r in obs_rows[i0 + 1 :] if r[side]["ask"] is not None]
            if later:
                tt[mt]["with_later_observation"] += 1
            if any(float(a) <= b0 for a in later):
                tt[mt]["filled_by_trade_through"] += 1
    for mt in sorted(n_rows):
        w = widths[mt]
        per_type[mt] = {
            "contracts": contracts[mt],
            "events": len(events[mt]),
            "rows": n_rows[mt],
            "two_sided_rows": two_sided[mt],
            "two_sided_share_pct": round(100 * two_sided[mt] / n_rows[mt], 2),
            "width_cents": {f"p{int(100 * p)}": _q(w, p) for p in (0.1, 0.5, 0.75, 0.9)},
            "width_le_2c_rows": sum(1 for x in w if x <= 2.0 + 1e-9),
            "width_gt_2c_rows": sum(1 for x in w if x > 2.0 + 1e-9),
            "cadence_minutes": {
                "median_gap": _q(gaps[mt], 0.5),
                "p90_gap": _q(gaps[mt], 0.9),
                "n_gaps": len(gaps[mt]),
            },
            "resting_bid_trade_through": {
                **dict(tt[mt]),
                "filled_share_pct": round(
                    100 * tt[mt]["filled_by_trade_through"] / max(tt[mt]["contract_sides_with_bid"], 1), 2
                ),
                "rule": "a bid at the contract side's first pre-start best bid is filled only if a later pre-start "
                "observation of the same market_slug shows that side's best ask at or below it (counts only)",
            },
        }
    # ladder coherence by event x observation minute, with persistence across consecutive minutes
    viol: Counter = Counter()
    batches_with: Counter = Counter()
    seen_pairs: dict[str, dict[str, list[int]]] = defaultdict(dict)
    costs: dict[str, list[float]] = defaultdict(list)
    ev_batches: dict[str, list[str]] = defaultdict(list)
    for ev, minute in sorted(by_batch):
        ev_batches[ev].append(minute)
    batch_index = {(ev, m): i for ev, ms in ev_batches.items() for i, m in enumerate(ms)}
    for key, rows in by_batch.items():
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            fam, lkey = market_family(str(r.get("market_slug")), str(r.get("market_type")))
            if fam == "moneyline:full":
                lkey = (
                    "spread:full"  # the full-game ML joins the full-game spread ladder (the 1.5-point rungs)
                )
            elif fam.endswith("unparsed") or fam.startswith("moneyline"):
                continue
            groups[lkey].append(r)
        vs = []
        for lkey, grows in groups.items():
            coarse = market_family(str(grows[0].get("market_slug")), str(grows[0].get("market_type")))[0]
            suffix = "" if lkey in ("spread:full", "total:full") else ":" + coarse.split(":", 1)[1]
            for v in ladder_violations(grows):
                vs.append({**v, "category": v["category"] + suffix})
        cats = set()
        for v in vs:
            viol[v["category"]] += 1
            cats.add(v["category"])
            costs[v["category"]].append(v["cost_cents"])
            seen_pairs[v["category"]].setdefault(f"{key[0]}|{v['pair']}", []).append(batch_index[key])
        for c in cats:
            batches_with[c] += 1
    persistence = {}
    for cat, pairs in seen_pairs.items():
        runs = []
        for idx in pairs.values():
            idx = sorted(set(idx))
            run = 1
            for a, b in itertools.pairwise(idx):
                if b == a + 1:
                    run += 1
                else:
                    runs.append(run)
                    run = 1
            runs.append(run)
        persistence[cat] = {
            "distinct_pairs": len(pairs),
            "episodes": len(runs),
            "median_run_observations": _q([float(x) for x in runs], 0.5),
            "episodes_lasting_2plus_observations": sum(1 for x in runs if x >= 2),
        }
    ladder: dict[str, Any] = {
        "event_minutes": len(by_batch),
        "rule": "covering pair within one market family (full game, a half, a quarter, one team's total): buy "
        "'over' at t1 and 'under' at t2 (t1 < t2, or equal on a half point; distinct markets); counted only when "
        "both asks plus both taker fees are below 100 cents",
    }
    for cat in sorted({"spread", "total", "ml_vs_spread"} | set(viol)):
        ladder[cat] = {
            "violating_pairs": viol[cat],
            "event_minutes_with_violation": batches_with[cat],
            "cost_cents_median": _q(costs[cat], 0.5),
            "persistence": persistence.get(cat, {"distinct_pairs": 0, "episodes": 0}),
        }
    return {
        "use": CURRENT_SEASON_USE,
        "filter_stages": dict(stage),
        "filter_note": "pre-start applied before any market_state filter; this is quote-time tradability, not settlement",
        "by_market_type": per_type,
        "ladder_coherence": ladder,
    }


def _contains_key(obj: Any, needle: str) -> bool:
    if isinstance(obj, dict):
        return any(needle in str(k).lower() or _contains_key(v, needle) for k, v in obj.items())
    if isinstance(obj, list):
        return any(_contains_key(v, needle) for v in obj)
    return False


def runtime_root(arg: str | None) -> Path:
    raw = arg or os.environ.get("MODEL_PREDICTION_RUNTIME_ROOT")
    if not raw:
        print(
            "runtime root required: MODEL_PREDICTION_RUNTIME_ROOT or --runtime-root (fail closed)",
            file=sys.stderr,
        )
        raise SystemExit(2)
    root = Path(raw)
    if not (root / "odds" / "ncaaf").is_dir():
        print(f"no odds/ncaaf under {root}", file=sys.stderr)
        raise SystemExit(2)
    return root


def cmd_current(args: argparse.Namespace) -> int:
    t0 = time.time()
    root = runtime_root(args.runtime_root)
    counts = current_season_counts(iter_snapshots(root))
    if _contains_key(counts, "clv"):
        raise nc.PriorSeasonGuardError("a CLV key in the current-season counts")
    counts["seconds"] = round(time.time() - t0, 1)
    nc.write_json(CURRENT_CACHE, counts)
    print(json.dumps(counts["filter_stages"]), counts["seconds"])
    return 0


# ================================================================================================ scoring
def _y(df: Any, outcomes: Mapping[str, Mapping[str, float]]) -> tuple[np.ndarray, np.ndarray]:
    ym = np.array([outcomes[e]["margin"] for e in df["event_id"]], dtype=float)
    yt = np.array([outcomes[e]["total"] for e in df["event_id"]], dtype=float)
    return ym, yt


def fit_c1_pmf(df_train: Any, outcomes: Mapping[str, Mapping[str, float]]) -> dict[str, Any]:
    import cfb_v7_fit as v7

    d = df_train[df_train["cfbd_close_margin"].notna() & df_train["cfbd_close_total"].notna()]
    ym, _ = _y(d, outcomes)
    early, fcs = _early_fcs(d)
    fit = v7.fit_margin_pmf(
        d["cfbd_close_margin"].to_numpy(float),
        d["cfbd_close_total"].to_numpy(float),
        early,
        fcs,
        ym,
        balanced=True,
    )
    fit["train_lined_n"] = len(d)
    return fit


def select_sides(
    df: Any, outcomes: Mapping[str, Mapping[str, float]], masks: Mapping[str, np.ndarray]
) -> dict:
    """R1 sides from the rows of ``df`` (train + validation in ``run``; train only in ``rehearse``)."""
    ym, yt = _y(df, outcomes)
    fav = fav_residual(ym, df["close_home_margin"].to_numpy(float))
    tot = yt - df["close_total"].to_numpy(float)
    out = {}
    for seg, m in masks.items():
        fs, ts = fav[m], tot[m]
        fs, ts = fs[~np.isnan(fs)], ts[~np.isnan(ts)]
        out[seg] = {
            "spread": {
                "side": "favourite" if choose_side(fs) > 0 else "underdog",
                "n": len(fs),
                "mean_fav_residual_pts": round(float(fs.mean()), 3) if len(fs) else None,
            },
            "total": {
                "side": "over" if choose_side(ts) > 0 else "under",
                "n": len(ts),
                "mean_total_residual_pts": round(float(ts.mean()), 3) if len(ts) else None,
            },
        }
    return out


def score_window(
    df: Any,
    outcomes: Mapping[str, Mapping[str, float]],
    masks: Mapping[str, np.ndarray],
    sides: Mapping[str, Any],
    fit: Mapping[str, Any],
    *,
    test: bool,
) -> dict[str, Any]:
    """The 16 rules on ``df`` rows (masks aligned to ``df``)."""
    ym, yt = _y(df, outcomes)
    dates = df["eastern_date"].to_numpy()
    close_m = df["close_home_margin"].to_numpy(float)
    fav = fav_residual(ym, close_m)
    tot = yt - df["close_total"].to_numpy(float)
    res: dict[str, Any] = {}
    for seg, m in masks.items():
        for mk, resid in (("spread", fav), ("total", tot)):
            side = 1 if sides[seg][mk]["side"] in ("favourite", "over") else -1
            r = np.where(m, resid, np.nan)
            graded, won = side_bets(r, side)
            st = bet_stats(won, np.full(len(won), 0.5), dates[graded], test=test)
            st.update(
                side=sides[seg][mk]["side"], segment=seg, market=mk, pushes=int((m & (resid == 0)).sum())
            )
            res[f"R1_{mk}_{seg}"] = st
        model = np.where(m, df["v71_mu"].to_numpy(float), np.nan)
        graded, won = r2_bets(ym, close_m, model)
        st = bet_stats(won, np.full(len(won), 0.5), dates[graded], test=test)
        st.update(segment=seg, market="spread", threshold_pts=R2_EDGE)
        res[f"R2_spread_{seg}"] = st
    el = c1_eligible(df)
    d = df[el]
    early, fcs = _early_fcs(d)
    ps = spread_implied_home_win(
        d["cfbd_close_margin"].to_numpy(float), d["cfbd_close_total"].to_numpy(float), early, fcs, fit
    )
    bet, won, fair, counts = c1_bets(ps, d["cfbd_ml_novig_home"].to_numpy(float), ym[el] > 0)
    st = bet_stats(won, fair, d["eastern_date"].to_numpy()[bet], test=test)
    st.update(market="moneyline", eligible=int(el.sum()), **counts)
    res["C1_ml_vs_spread"] = st
    return res


def baseline_side_rules(df: Any, outcomes: Mapping[str, Mapping[str, float]]) -> list[dict[str, Any]]:
    """Task 1's side rules (|model - close| >= 3, 7), v7.1 and v5.2, spreads and totals: descriptive, no test."""
    ym, yt = _y(df, outcomes)
    dates = df["eastern_date"].to_numpy()
    out = []
    for mk, y, ccol, arms in (
        ("spread", ym, "close_home_margin", (("v7.1", "v71_mu"), ("v5.2", "v5_mu"))),
        ("total", yt, "close_total", (("v7.1", "v71_tot"), ("v5.2", "v5_tot"))),
    ):
        c = df[ccol].to_numpy(float)
        for arm, col in arms:
            m = df[col].to_numpy(float)
            for thr in (3.0, 7.0):
                edge = m - c
                res = y - c
                graded = ~np.isnan(edge) & (np.abs(edge) >= thr) & (res != 0)
                won = np.where(edge > 0, res > 0, res < 0)[graded]
                st = bet_stats(won, np.full(len(won), 0.5), dates[graded], test=False)
                st.update(rule=f"{arm} {mk} |model - close| >= {thr:g}")
                out.append(st)
    return out


def fee_curve() -> list[dict[str, float]]:
    return [
        {
            "price_cents": c,
            "fee_cents": round(100 * float(fee(c / 100)), 3),
            "all_in_cents": round(c + 100 * float(fee(c / 100)), 3),
        }
        for c in FEE_CURVE_CENTS
    ]


def merge_join_audits(*audits: Mapping[str, Any]) -> dict[str, Any]:
    a = [x for x in audits if x]
    return {
        "source": a[0]["source"],
        "source_sha256": a[0]["source_sha256"],
        "n_joined": sum(int(x["n_joined"]) for x in a),
        "max_season": max(int(x["max_season"]) for x in a),
        "max_kickoff_utc": max(str(x["max_kickoff_utc"]) for x in a),
        "n_current_season": sum(int(x["n_current_season"]) for x in a),
        "joins": [dict(x) for x in a],
    }


def protected_hashes() -> dict[str, str]:
    paths = [
        LOPSIDED_PREREG,
        REPO / "docs" / "CFB_V7_2027_GATE.md",
        REPO / "config" / "models" / "cfb-structural-v7.2.json",
    ]
    for d in ("ncaaf_v7_work", "ncaaf_v71_work"):
        paths += sorted(p for p in (REPO / "data" / "research" / d).rglob("*") if p.is_file())
    return {p.relative_to(REPO).as_posix(): nc.file_sha256(p) for p in paths if p.is_file()}


def maker_taker_finding(verdicts: Mapping[str, Any], base: list[dict[str, Any]]) -> dict[str, Any]:
    rows = [v for v in verdicts.values() if v.get("n_bets")] + [b for b in base if b.get("n_bets")]
    net_pos = sum(1 for r in rows if r["roi_net_pct"] > 0)
    gross_pos = sum(1 for r in rows if r["by_premium"]["premium_0c"]["roi_gross_pct"] > 0)
    maker_pos = sum(1 for r in rows if r["maker_reference"]["roi_pct"] > 0)
    gap = (
        statistics.median([r["maker_reference"]["roi_pct"] - r["roi_net_pct"] for r in rows])
        if rows
        else None
    )
    rebate_fee = 0.0695 * 0.51 * 0.49 * 0.3
    return {
        "rows_compared": len(rows),
        "positive_net_at_verdict_price": net_pos,
        "positive_gross_at_fair": gross_pos,
        "positive_maker_reference": maker_pos,
        "median_maker_minus_net_roi_pts": None if gap is None else round(gap, 2),
        "break_even_pct": {
            "taker_verdict_52_75c": 52.749,
            "taker_fair_plus_fee_51_75c": 51.75,
            "maker_49c": 49.0,
        },
        "unassumed_sensitivity": (
            f"Polymarket's fee page (T1 register): API taker fee 0.0695 x p x (1 - p) with a 70% API taker rebate "
            f"through 2026-12-31 would make the fee at 51 cents about {100 * rebate_fee:.2f} cents (all-in about "
            f"{51 + 100 * rebate_fee:.2f} cents); not assumed in any verdict"
        ),
    }


PROPOSALS = [
    {
        "name": "CLV forward test (the 2027 gate's primary)",
        "data_held": "Polymarket US snapshots under <root>/odds/ncaaf since 2026-09-04 (prospective executable BBO, "
        "timestamp_valid), decision-time asks in ledger payloads; DraftKings pregame capture from 2026-11-15",
        "pit_status": "forward only; every quote carries observed_at_utc",
        "design": "for each 2027 first-sighting key, record the decision ask and the last pre-kickoff two-sided quote "
        "of the same market_slug (a capture at T-10 min, 5 h retention); CLV in cents with fees; pre-register a new "
        "gate id before week 0; never graded on 2026 data",
    },
    {
        "name": "Maker resting-order paper cohort",
        "data_held": "the current-season trade-through counts in this card (outcome-free); no fills of our own",
        "pit_status": "forward only; queue position is unobservable, so fills are optimistic",
        "design": "paper-post a bid at fair - 1 cent on each model-selected side at first sighting; mark filled only "
        "when a later snapshot's ask trades through the bid; track adverse selection (filled vs unfilled later price "
        "path) and only then any result; a 2027 paper cohort with its own rule id",
    },
    {
        "name": "Line-move lag against timestamped books",
        "data_held": "none timestamped for NCAAF (ESPN/CFBD lines are untimestamped closes)",
        "pit_status": "The Odds API historical is PIT (10-minute snapshots from 2020, 5-minute from 2022-09); paid; "
        "terms page UNVERIFIED (T1 register: pricing and docs read, terms not)",
        "design": "operator cost decision first; then capture multi-book timestamped lines alongside Polymarket "
        "snapshots in 2027 and measure the lag of Polymarket's near-line ask behind the book consensus moves",
    },
    {
        "name": "Polymarket resolution rules (overtime, postponement, void)",
        "data_held": "fee page read in T1; market rules text not captured",
        "pit_status": "rules are per market and can change; capture with a timestamp",
        "design": "snapshot each NCAAF market's rules text once per market at first sighting (hash + text) and "
        "compare to the grading assumptions (overtime included in totals and spreads; postponed or cancelled "
        "games void) before any 2027 cohort",
    },
]


# ================================================================================================ run / rehearse
def _prepare() -> tuple[Any, dict[str, Any], float, dict[str, np.ndarray]]:
    df, files = load_frame()
    rule = json.loads(RULE_PATH.read_text(encoding="utf-8"))
    cut = float(rule["segments"]["low_liquidity_cut_points"])
    if abs(cut - dispersion_cut(df)) > 1e-9:
        raise nc.PriorSeasonGuardError("dispersion cut differs from the pinned rule")
    return df, files, cut, segment_masks(df, cut)


def _sub(df: Any, masks: Mapping[str, np.ndarray], sel: np.ndarray) -> tuple[Any, dict[str, np.ndarray]]:
    return df[sel].reset_index(drop=True), {k: v[sel] for k, v in masks.items()}


def _pmf_fit(df: Any, outcomes: Mapping[str, Mapping[str, float]], sha: str) -> dict[str, Any]:
    if PMF_CACHE.is_file():
        cached = json.loads(PMF_CACHE.read_text(encoding="utf-8"))
        if cached.get("rule_sha256") == sha:
            return cached["fit"]
    t0 = time.time()
    fit = fit_c1_pmf(df[df["window"] == "train"], outcomes)
    fit["wall_seconds"] = round(time.time() - t0, 1)
    nc.write_json(PMF_CACHE, {"rule_sha256": sha, "fit": fit})
    return fit


def cmd_rehearse(args: argparse.Namespace) -> int:
    """Real-data dry run on train + validation only: sides from train, validation scored as a pseudo-holdout.
    Never touches read_log.jsonl or the holdout; output goes to --out-dir (scratch)."""
    sha = pin_guard()
    df, files, _, masks = _prepare()
    tv = (df["window"] != "holdout").to_numpy()
    outcomes, audit = nc.join_outcomes(df.loc[tv, "event_id"].tolist())
    fit = _pmf_fit(df, outcomes, sha)
    dtr, mtr = _sub(df, masks, (df["window"] == "train").to_numpy())
    dva, mva = _sub(df, masks, (df["window"] == "validation").to_numpy())
    sides = select_sides(dtr, outcomes, mtr)
    res = score_window(dva, outcomes, mva, sides, fit, test=True)
    base = baseline_side_rules(dva, outcomes)
    out = {
        "status": "REHEARSAL",
        "rule_sha256": sha,
        "verdicts": res,
        "baseline_side_rules": base,
        "prior_season_audit": nc.prior_season_audit(files, audit),
    }
    od = Path(args.out_dir)
    nc.write_result_json(od / "rehearsal.json", out)
    card = {
        **out,
        "K_3": K_3,
        "sides": sides,
        "current_season": {},
        "proposals": PROPOSALS,
        "fee_curve": fee_curve(),
    }
    card["maker_vs_taker_finding"] = maker_taker_finding(res, base)
    md = render_card(card)
    nc.assert_no_american_odds(md)
    (od / "rehearsal.md").write_text(md, encoding="utf-8", newline="\n")
    print(json.dumps({k: v.get("verdict") for k, v in res.items()}))
    return 0


def write_not_run(reason: str) -> None:
    card = {
        "status": "NOT_RUN_UPSTREAM",
        "reason": reason,
        "K_3": K_3,
        "verdicts": {},
        "current_season_use": CURRENT_SEASON_USE,
        "current_season": {},
        "prior_season_audit": nc.prior_season_audit({}),
    }
    nc.write_result_json(CARD_JSON, card)
    CARD_MD.write_text(f"# NCAAF structural card\n\nStatus NOT_RUN_UPSTREAM: {reason}\n", encoding="utf-8")


def cmd_run(args: argparse.Namespace) -> int:
    t0 = time.time()
    status, reason = check_upstream()
    if status != "OK":
        write_not_run(reason)
        print("NOT_RUN_UPSTREAM", reason)
        return 0
    sha = pin_guard()
    if any(e.get("rule_sha256") == sha for e in read_log_entries(READ_LOG)):
        print(f"holdout already read under rule sha {sha[:12]}; refused", file=sys.stderr)
        return 2
    prot_before = protected_hashes()
    if not CURRENT_CACHE.is_file():
        print("run `current` first (outcome-free counts cache missing)", file=sys.stderr)
        return 2
    current = json.loads(CURRENT_CACHE.read_text(encoding="utf-8"))
    if _contains_key(current, "clv"):
        raise nc.PriorSeasonGuardError("a CLV key in the current-season counts")
    df, files, cut, masks = _prepare()
    tv = (df["window"] != "holdout").to_numpy()
    out_tv, audit_tv = nc.join_outcomes(df.loc[tv, "event_id"].tolist())
    fit = _pmf_fit(df, out_tv, sha)
    dtv, mtv = _sub(df, masks, tv)
    sides = select_sides(dtv, out_tv, mtv)
    in_sample = score_window(dtv, out_tv, mtv, sides, fit, test=False)
    # ---- the one holdout read
    claim_holdout_read(
        READ_LOG,
        sha,
        {
            "rules": verdict_names(),
            "sides": {s: {m: v["side"] for m, v in x.items()} for s, x in sides.items()},
        },
    )
    hold = ~tv
    out_h, audit_h = nc.join_outcomes(df.loc[hold, "event_id"].tolist())
    dh, mh = _sub(df, masks, hold)
    verdicts = score_window(dh, out_h, mh, sides, fit, test=True)
    base = baseline_side_rules(dh, out_h)
    if sorted(verdicts) != sorted(verdict_names()) or len(verdicts) != K_3:
        raise RuntimeError("verdict set differs from the pinned rule")
    prot_after = protected_hashes()
    card = {
        "status": "OK",
        "id": "ncaaf-structural-rule-1",
        "rule_sha256": sha,
        "K_3": K_3,
        "alpha_one_sided": ALPHA,
        "verdicts": verdicts,
        "sides": sides,
        "train_validation_descriptive": {
            k: {kk: v.get(kk) for kk in ("n_bets", "hit_rate_pct", "roi_net_pct")}
            for k, v in in_sample.items()
        },
        "baseline_side_rules_holdout_descriptive": base,
        "maker_vs_taker_finding": maker_taker_finding(verdicts, base),
        "fee_curve": fee_curve(),
        "c1_pmf_fit": {k: fit[k] for k in ("sd_coef", "sd_terms", "converged", "train_lined_n") if k in fit},
        "low_liquidity_cut_points": cut,
        "current_season_use": CURRENT_SEASON_USE,
        "current_season": current,
        "proposals": PROPOSALS,
        "protected_hashes": {
            "before": prot_before,
            "after": prot_after,
            "unchanged": prot_before == prot_after,
        },
        "caveats": json.loads(RULE_PATH.read_text(encoding="utf-8"))["caveats"],
        "prior_season_audit": nc.prior_season_audit(files, merge_join_audits(audit_tv, audit_h)),
        "seconds": round(time.time() - t0, 1),
        "as_of_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    md = render_card(card)
    nc.assert_no_american_odds(md)
    nc.write_result_json(CARD_JSON, card)
    CARD_MD.write_text(md, encoding="utf-8", newline="\n")
    print(json.dumps({k: v["verdict"] for k, v in verdicts.items()}))
    return 0


# ================================================================================================ card
def _f(x: Any, nd: int = 2, suffix: str = "") -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{x:.{nd}f}{suffix}" if isinstance(x, float | int) else str(x)


def render_card(c: Mapping[str, Any]) -> str:
    v = c.get("verdicts") or {}
    L = [
        "# NCAAF structural angles, prior seasons (quick-261127-3kq Task 3)",
        "",
        (
            f"Status **{c.get('status')}**. Rule `ncaaf-structural-rule-1` sha256 `{c.get('rule_sha256')}`. "
            f"K_3 = {K_3} one-sided Bonferroni tests (alpha 0.05/16). Holdout read once (read_log.jsonl)."
        ),
        "",
        (
            "Prior seasons only (operator hard rule): every outcome comes from `join_outcomes`; the 2026 season was "
            "never graded. Current-season Polymarket quotes appear below as outcome-free counts only (no CLV, no "
            "results). **No v7.1 number in the train or validation windows is out-of-sample**, and the holdout through "
            "2024-11-14 sits inside v7.1's selection window (affects R2)."
        ),
        "",
        "## Verdicts (holdout, fee-netted ROI at the verdict price)",
        "",
        (
            "Spreads and totals: 51 cents + 1.75-cent fee = 52.75 cents all-in. C1: per-bet no-vig + 1 cent + fee. "
            "MDE = the ROI excess detectable at 80% power and alpha 0.05/16 at the realised n (bootstrap SE); the "
            "hit-rate MDE is the iid version (optimistic)."
        ),
        "",
        "| Rule | Side | Bets | Hit % | All-in (cents) | Net ROI % | K_3 lower bound % | p one-sided | MDE ROI % | MDE hit pts | Verdict |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name in verdict_names():
        r = v.get(name) or {}
        L.append(
            f"| {name} | {r.get('side', 'v7.1' if name.startswith('R2') else ('ML' if name.startswith('C1') else ''))} "
            f"| {r.get('n_bets', 0)} | {_f(r.get('hit_rate_pct'))} | {_f(r.get('mean_all_in_cents'), 2)} "
            f"| {_f(r.get('roi_net_pct'))} | {_f(r.get('roi_net_lb_k3_pct'))} | {_f(r.get('p_one_sided'), 4)} "
            f"| {_f(r.get('mde_roi_pct'))} | {_f(r.get('mde_hit_rate_pts_iid'))} | {r.get('verdict', 'n/a')} |"
        )
    go = [k for k, r in v.items() if r.get("verdict") == "GO-PROVISIONAL"]
    L += [
        "",
        (
            f"GO-PROVISIONAL: {', '.join(go) if go else 'none'}. Every GO would be PROVISIONAL (every lined window was "
            "read before); segments are badly underpowered (see the MDE column), so a NO-GO here means 'no effect "
            "large enough to detect', not 'no effect'."
        ),
    ]
    c1 = v.get("C1_ml_vs_spread") or {}
    if c1:
        L += [
            "",
            (
                f"C1 detail: eligible {c1.get('eligible')}, triggered {c1.get('triggered')}, not bettable at the price "
                f"cap {c1.get('not_bettable_price_cap')}, bets {c1.get('bets')}."
            ),
        ]
    sides = c.get("sides") or {}
    if sides:
        L += [
            "",
            "## R1 sides (chosen on train + validation, before the holdout read)",
            "",
            "| Segment | Spread side | n | Mean fav. residual (pts) | Total side | n | Mean total residual (pts) |",
            "|---|---|---|---|---|---|---|",
        ]
        for seg, s in sides.items():
            L.append(
                f"| {seg} | {s['spread']['side']} | {s['spread']['n']} | {_f(s['spread']['mean_fav_residual_pts'], 3)} "
                f"| {s['total']['side']} | {s['total']['n']} | {_f(s['total']['mean_total_residual_pts'], 3)} |"
            )
    L += [
        "",
        "## Maker vs taker (descriptive, no test)",
        "",
        (
            "Gross = buy at fair + 1 cent with no fee; net = the verdict price; maker reference = fair - 1 cent, zero "
            "fee, **fill not assured**."
        ),
        "",
        "| Rule | Bets | Gross ROI % (51c) | Net ROI % (52.75c) | Fee effect (ROI pts) | Maker ref ROI % (49c) |",
        "|---|---|---|---|---|---|",
    ]
    rows = [(k, r) for k, r in v.items()] + [
        (b["rule"], b)
        for b in c.get("baseline_side_rules_holdout_descriptive", c.get("baseline_side_rules", []))
    ]
    for name, r in rows:
        if not r.get("n_bets"):
            L.append(f"| {name} | 0 | n/a | n/a | n/a | n/a |")
            continue
        L.append(
            f"| {name} | {r['n_bets']} | {_f(r['roi_gross_pct'])} | {_f(r['roi_net_pct'])} | "
            f"{_f(r['fee_effect_roi_pts'])} | {_f(r['maker_reference']['roi_pct'])} |"
        )
    f = c.get("maker_vs_taker_finding") or {}
    L += [
        "",
        (
            f"Finding: of {f.get('rows_compared')} rule rows with bets, {f.get('positive_net_at_verdict_price')} are "
            f"positive at the taker verdict price, {f.get('positive_gross_at_fair')} gross at fair (no premium, no fee), "
            f"and {f.get('positive_maker_reference')} at the maker reference. The median maker-minus-taker ROI gap is "
            f"{_f(f.get('median_maker_minus_net_roi_pts'))} points: break-even falls from 52.75% (taker) to 49% (maker). "
            "The maker number assumes a fill that is not assured and ignores adverse selection (a resting bid fills "
            f"most often when the price moves against it). {f.get('unassumed_sensitivity', '')}."
        ),
        "",
        "Fee curve (0.07 x p x (1 - p)):",
        "",
        "| Price (cents) | Fee (cents) | All-in (cents) |",
        "|---|---|---|",
    ]
    for r in c.get("fee_curve", []):
        L.append(f"| {r['price_cents']} | {_f(r['fee_cents'], 3)} | {_f(r['all_in_cents'], 3)} |")
    cs = c.get("current_season") or {}
    if cs:
        L += [
            "",
            "## Current season (2026) Polymarket quotes: outcome-free counts only",
            "",
            "No verdict, no result, no CLV, no settled-status filtering. " + cs.get("filter_note", ""),
            "",
            f"Filter stages: {json.dumps(cs.get('filter_stages', {}))}.",
            "",
            "| Market | Contracts | Events | Rows | Two-sided % | Width p50 / p90 (cents) | Width <= 2c / wider | Gap median / p90 (min) | Bid trade-through filled / sides (%) |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for mt, r in (cs.get("by_market_type") or {}).items():
            t = r["resting_bid_trade_through"]
            L.append(
                f"| {mt} | {r['contracts']} | {r['events']} | {r['rows']} | {_f(r['two_sided_share_pct'])} | "
                f"{_f(r['width_cents']['p50'], 1)} / {_f(r['width_cents']['p90'], 1)} | {r['width_le_2c_rows']} / "
                f"{r['width_gt_2c_rows']} | {_f(r['cadence_minutes']['median_gap'], 1)} / "
                f"{_f(r['cadence_minutes']['p90_gap'], 1)} | {t.get('filled_by_trade_through', 0)} / "
                f"{t.get('contract_sides_with_bid', 0)} ({_f(t.get('filled_share_pct'))}) |"
            )
        lc = cs.get("ladder_coherence") or {}
        L += [
            "",
            f"Ladder coherence over {lc.get('event_minutes')} event-minutes ({lc.get('rule', '')}):",
            "",
            "| Ladder | Violating pairs | Event-minutes with one | Median pair cost (cents) | Distinct pairs | Episodes | Episodes lasting 2+ observations |",
            "|---|---|---|---|---|---|---|",
        ]
        for cat in [k for k in lc if k not in ("event_minutes", "rule")]:
            x = lc.get(cat) or {}
            p = x.get("persistence") or {}
            L.append(
                f"| {cat} | {x.get('violating_pairs', 0)} | {x.get('event_minutes_with_violation', 0)} | "
                f"{_f(x.get('cost_cents_median'), 2)} | {p.get('distinct_pairs', 0)} | {p.get('episodes', 0)} | "
                f"{p.get('episodes_lasting_2plus_observations', 0)} |"
            )
    L += ["", "## 2027 proposals (designs only; nothing is running)", ""]
    for p in c.get("proposals", []):
        L += [
            f"**{p['name']}.** Data held: {p['data_held']}. Point-in-time: {p['pit_status']}. Design: {p['design']}.",
            "",
        ]
    L += ["## Caveats", ""]
    L += [f"- {x}" for x in c.get("caveats", [])]
    L += [
        (
            "- the forward lopsided / FBS-vs-FCS pre-registration (cfb_lopsided_prereg.json) is untouched and not "
            "substituted by R1"
        ),
        "",
    ]
    a = (c.get("prior_season_audit") or {}).get("outcome_join") or {}
    L += [
        "## Prior-season audit",
        "",
        (
            f"Outcome join: n_joined {a.get('n_joined')}, max season {a.get('max_season')}, max kickoff "
            f"{a.get('max_kickoff_utc')}, current-season joins {a.get('n_current_season')}."
        ),
        "",
    ]
    for name, fa in ((c.get("prior_season_audit") or {}).get("files") or {}).items():
        L.append(
            f"- {name}: max season kept {fa.get('max_season_kept')}, max kickoff kept {fa.get('max_kickoff_kept')}"
        )
    L.append("")
    return "\n".join(L)


# ================================================================================================ main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("rule").set_defaults(fn=cmd_rule)
    sub.add_parser("verify-pin").set_defaults(fn=cmd_verify_pin)
    c = sub.add_parser("current")
    c.add_argument("--runtime-root", default=None)
    c.set_defaults(fn=cmd_current)
    r = sub.add_parser("rehearse")
    r.add_argument("--out-dir", required=True)
    r.set_defaults(fn=cmd_rehearse)
    sub.add_parser("run").set_defaults(fn=cmd_run)
    args = ap.parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
