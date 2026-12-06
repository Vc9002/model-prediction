"""Read-only error diagnosis for nba-player-v10 and v9.1 (quick task 261201-46q).

Research only. Reads TRAIN and VALIDATION rows (validation = 2025-11-03 <= ET date < 2026-02-23); the
locked holdout (ET date >= 2026-02-23) is refused by every loader. Accuracy is the only frame: the
closing line and v9 are reference forecasters, and the question is where the models lose squared error
and whether any loss is a fixable, testable error source. Nothing here serves, registers, promotes or
refits an artifact; the script writes only under ``outputs/nba/v10_diagnosis/``.

Subcommands:
  reproduce   rebuild the pinned cohorts and reproduce the published validation numbers of
              outputs/nba/v10_player/G1_PLAYER.md (exit non-zero on any mismatch)
  run         the single real run: reproduce, slices, families, report, result.json
  check       lint the rendered ERROR_DIAGNOSIS.md

It never calls a replay_harness or player_fit command (``g1`` rewrites
config/models/research/nba-anchor-v10.json); replay_harness.py is loaded only to read its two pinned
split constants.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import logging
import math
import sys
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import ndtr

from model_prediction.models.nba_player_v10 import PlayerV10Coefficients, fit, predict
from model_prediction.nba_replay_harness import Interval
from model_prediction.production_registry import compute_artifact_hash

_logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = REPO / "data"
OUT_DIR = REPO / "outputs" / "nba" / "v10_diagnosis"
PLAYER_ARTIFACT = REPO / "config" / "models" / "research" / "nba-player-v10.json"
ANCHOR_ARTIFACT = REPO / "config" / "models" / "research" / "nba-anchor-v10.json"
REPLAY_HARNESS_PATH = REPO / "scripts" / "nba_v10" / "replay_harness.py"

VAL_START = "2025-11-03"  # asserted equal to replay_harness PINNED_VAL_START
HOLDOUT_START = "2026-02-23"  # asserted equal to replay_harness PINNED_HOLDOUT_START
W_START = "2024-01-29"  # first harness row; the train window W is W_START <= date < VAL_START
MODEL_START = "2017-10-01"  # first modelled season; the oracle refit starts here (as player_fit.cmd_g1)
PLAYER_ARTIFACT_HASH = "945d35a72f2f861bd720edc039df480c30ca0574a39120e46743aa1731a246d0"
EARLY_GAMES = 15  # D1: early = min(home, away prior regular-season games) < 15 (the T-C1 definition)
MIN_SLICE_GAMES = 100  # a slice is READABLE at n >= 100 games and >= 20 distinct dates
MIN_SLICE_DATES = 20

# Reproduction targets: (cohort, model, market) -> (RMSE to 3 decimals, bias to 2 decimals); bias is
# mean(actual - model). From outputs/nba/v10_player/G1_PLAYER.md.
PINNED_TARGETS: dict[tuple[str, str, str], tuple[float, float]] = {
    ("n762", "close", "spread"): (13.967, -0.77),
    ("n762", "close", "total"): (18.183, -0.58),
    ("n762", "exavail", "spread"): (14.400, -0.76),
    ("n762", "exavail", "total"): (19.041, -1.04),
    ("n762", "v9", "spread"): (14.591, -0.27),
    ("n762", "v9", "total"): (19.423, 3.34),
    ("n762", "v91", "spread"): (14.590, -0.27),
    ("n762", "v91", "total"): (19.025, -0.34),
    ("n762", "oracle", "spread"): (13.984, -0.85),
    ("n762", "oracle", "total"): (18.709, -1.26),
    ("n759", "close", "spread"): (13.872, -0.83),
    ("n759", "close", "total"): (18.175, -0.55),
    ("n759", "avail", "spread"): (14.133, -0.98),
    ("n759", "avail", "total"): (18.899, -1.18),
    ("n759", "exavail", "spread"): (14.307, -0.82),
    ("n759", "exavail", "total"): (19.030, -0.99),
    ("n759", "v9", "spread"): (14.463, -0.33),
    ("n759", "v9", "total"): (19.413, 3.37),
    ("n759", "v91", "spread"): (14.463, -0.33),
    ("n759", "v91", "total"): (19.010, -0.30),
}
RMSE_TOL = 0.0005
BIAS_TOL = 0.005
# Pinned slice counts on the 759-game cohort C (D4 is market specific, see PINNED_D4).
PINNED_SLICE_COUNTS: dict[str, int] = {
    "D1/early": 136,
    "D1/later": 623,
    "D2/2025-11": 203,
    "D2/2025-12": 198,
    "D2/2026-01": 232,
    "D2/2026-02": 126,
    "D3/no_b2b": 531,
    "D3/one_b2b": 181,
    "D3/any_3in4_no_b2b": 174,
    "D3/home_b2b_only": 87,
    "D3/away_b2b_only": 94,
    "D3/both_b2b": 47,
    "D5/lt3": 157,
    "D5/3to7": 274,
    "D5/7to11": 202,
    "D5/ge11": 126,
    "D6/home_fav": 445,
    "D6/away_fav": 314,
    "D7/low": 79,
    "D7/mid": 266,
    "D7/high": 414,
    "D8/low": 122,
    "D8/mid": 205,
    "D8/high": 432,
}
PINNED_D4: dict[str, tuple[int, int, int]] = {"spread": (262, 373, 124), "total": (238, 396, 125)}
PINNED_EARLY_DATES = 21
PINNED_CUTPOINTS = {"total": (221.5, 230.5), "poss": (99.447, 101.589)}
# Oracle refit pin: the oracle OLS coefficients printed in G1_PLAYER.md (train, hindsight minutes).
PINNED_ORACLE_MARGIN = (1.9726956822141293, 0.914013327171803, 1.8579996227941193, 0.44443529749037025)
PINNED_ORACLE_N = 10047

READABLE_PER_MARKET = 23  # 2 + 4 + 3 + 3 + 4 + 2 + 2 + 3


# ---------------------------------------------------------------- guarded loaders


@dataclass
class HoldoutLedger:
    """Holdout accounting: ``skipped`` rows were filtered at read time, ``seen`` must stay 0."""

    skipped: int = 0
    seen: int = 0


def assert_no_holdout(rows: Sequence[Mapping[str, Any]], label: str) -> None:
    """Raise if any row dated on or after the holdout start sits in a collection about to be used."""
    for r in rows:
        if str(r["date"]) >= HOLDOUT_START:
            raise ValueError(f"{label}: holdout row dated {r['date']} (>= {HOLDOUT_START}) must not be used")


def read_jsonl_guarded(
    path: Path, ledger: HoldoutLedger, *, filter_holdout: bool = True
) -> list[dict[str, Any]]:
    """Read one jsonl file. Holdout rows are counted and skipped, or raise when ``filter_holdout`` is off."""
    out: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for raw in handle:
            if not raw.strip():
                continue
            row = json.loads(raw)
            if str(row["date"]) >= HOLDOUT_START:
                if not filter_holdout:
                    raise ValueError(f"{path}: holdout row dated {row['date']} (>= {HOLDOUT_START})")
                ledger.skipped += 1
                continue
            out.append(row)
    assert_no_holdout(out, str(path))
    return out


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def input_paths(data_root: Path) -> dict[str, Path]:
    harness = data_root / "research" / "nba_v10" / "harness"
    return {
        "v9": harness / "v9.jsonl",
        "v91_spread_final": harness / "v91_spread_final.jsonl",
        "v91_total_final": harness / "v91_total_final.jsonl",
        "features": data_root / "research" / "nba_v10" / "player" / "features.jsonl",
        "features_meta": data_root / "research" / "nba_v10" / "player" / "features.meta.json",
        "cv": data_root / "research" / "nba_v10" / "player" / "fits" / "cv.json",
        "player_artifact": PLAYER_ARTIFACT,
        "anchor_artifact": ANCHOR_ARTIFACT,
    }


def hash_inputs(paths: Mapping[str, Path]) -> dict[str, str]:
    return {name: sha256_file(p) for name, p in paths.items()}


def check_pinned_split() -> None:
    """Assert this script's split constants equal replay_harness's (loaded, never run)."""
    name = "_nba_v10_replay_harness_ref"
    spec = importlib.util.spec_from_file_location(name, REPLAY_HARNESS_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {REPLAY_HARNESS_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
        if (module.PINNED_VAL_START, module.PINNED_HOLDOUT_START) != (VAL_START, HOLDOUT_START):
            raise ValueError("replay_harness pinned split differs from this script's constants")
    finally:
        sys.modules.pop(name, None)


def load_player_coefficients(payload: Mapping[str, Any]) -> dict[str, PlayerV10Coefficients]:
    if (
        compute_artifact_hash(dict(payload)) != PLAYER_ARTIFACT_HASH
        or payload["artifact_hash"] != PLAYER_ARTIFACT_HASH
    ):
        raise ValueError("nba-player-v10 artifact hash does not match the pinned value")
    return {v: PlayerV10Coefficients.from_dict(payload["coefficients"][v]) for v in ("avail", "exavail")}


# ---------------------------------------------------------------- cohort construction


def early_counts(feats: Sequence[Mapping[str, Any]]) -> dict[str, tuple[int, int]]:
    """Per game: (home, away) regular-season games the team played earlier in the same season_year.

    Only regular-season rows on strictly earlier ET dates count, so a same-day game, another
    season_year and the postseason never leak into a team's count.
    """
    by_date: dict[str, list[Mapping[str, Any]]] = {}
    for r in feats:
        by_date.setdefault(str(r["date"]), []).append(r)
    played: dict[tuple[Any, Any], int] = {}
    out: dict[str, tuple[int, int]] = {}
    for d in sorted(by_date):
        for r in by_date[d]:
            out[str(r["event_id"])] = (
                played.get((r["season_year"], r["home_id"]), 0),
                played.get((r["season_year"], r["away_id"]), 0),
            )
        for r in by_date[d]:
            if r["season_type"] == "regular-season":
                for team in (r["home_id"], r["away_id"]):
                    played[(r["season_year"], team)] = played.get((r["season_year"], team), 0) + 1
    return out


def compute_cutpoints(rows: Sequence[Mapping[str, Any]]) -> dict[str, tuple[float, float]]:
    """Tercile cutpoints of the close total and projected possessions, from the train window W only."""
    w = [r for r in rows if W_START <= str(r["date"]) < VAL_START]
    if not w:
        raise ValueError("empty train window W")
    qs = [100.0 / 3.0, 200.0 / 3.0]
    tot = np.percentile(np.array([r["close_t"] for r in w], float), qs)
    pos = np.percentile(np.array([r["poss_hat"] for r in w], float), qs)
    return {"total": (float(tot[0]), float(tot[1])), "poss": (float(pos[0]), float(pos[1]))}


def _nan(x: float | None) -> float:
    return float("nan") if x is None else float(x)


def pace_eff_split(actual: float, actual_poss: float, pred: float, poss_hat: float) -> tuple[float, float]:
    """Split a total's error into a pace part and an efficiency part: the two always sum to actual - pred.

    pace = (actual_poss - poss_hat) * pred / poss_hat (the possession miss at the predicted per-possession
    scoring); efficiency = actual_poss * (actual / actual_poss - pred / poss_hat). Both use the played
    game's possessions, so this is a hindsight decomposition, never a decision input.
    """
    pace = (actual_poss - poss_hat) * pred / poss_hat
    eff = actual_poss * (actual / actual_poss - pred / poss_hat)
    return pace, eff


def build_games(
    v9_rows: Sequence[Mapping[str, Any]],
    v91s_rows: Sequence[Mapping[str, Any]],
    v91t_rows: Sequence[Mapping[str, Any]],
    feats: Sequence[Mapping[str, Any]],
    coefs: Mapping[str, PlayerV10Coefficients],
    oracle: PlayerV10Coefficients,
) -> list[dict[str, Any]]:
    """One record per v9 harness game in W or validation that has a features row (2,049 + 762)."""
    feat_by = {str(r["event_id"]): r for r in feats}
    v91s = {str(r["event_id"]): r for r in v91s_rows}
    v91t = {str(r["event_id"]): r for r in v91t_rows}
    early = early_counts(feats)
    ca, cx = coefs["avail"], coefs["exavail"]
    games: list[dict[str, Any]] = []
    for h in sorted(v9_rows, key=lambda r: (r["date"], str(r["event_id"]))):
        if not (W_START <= h["date"] < HOLDOUT_START):
            continue
        eid = str(h["event_id"])
        f = feat_by.get(eid)
        if f is None:
            continue
        if (f["home_score"], f["away_score"]) != (h["home_score"], h["away_score"]):
            raise ValueError(f"{eid}: harness and features disagree on the score")
        s, t = v91s[eid], v91t[eid]
        pa = predict(f, ca)
        px = predict(f, cx)
        po = predict(f, oracle)
        va = f["variants"]["avail"]
        vo = f["variants"].get("oracle") or {"reason": "ABSENT"}
        g: dict[str, Any] = {
            "event_id": eid,
            "date": h["date"],
            "home": h["home"],
            "away": h["away"],
            "home_id": f["home_id"],
            "away_id": f["away_id"],
            "home_score": float(h["home_score"]),
            "away_score": float(h["away_score"]),
            "season_type": h["season_type"],
            "season_year": f["season_year"],
            "playoff": bool(f["playoff"]),
            "close_m": float(h["line_margin"]),
            "close_t": float(h["line_total"]),
            "v9_m": float(h["model_margin"]),
            "v9_t": float(h["model_total"]),
            "v9_p": float(h["p_home_ml"]),
            "v9_msd": float(h["margin_sd"]),
            "v9_tsd": float(h["total_sd"]),
            "v91_m": float(s["model_margin"]),
            "v91_t": float(t["model_total"]),
            "v91_p": float(s["p_home_ml"]),
            "v91_msd": float(s["margin_sd"]),
            "v91_tsd": float(t["total_sd"]),
            "av_m": _nan(pa[0]),
            "av_t": _nan(pa[1]),
            "ex_m": _nan(px[0]),
            "ex_t": _nan(px[1]),
            "or_m": _nan(po[0]),
            "or_t": _nan(po[1]),
            "poss_hat": float(f["poss_hat"]),
            "actual_poss": _nan(f["actual_poss"]),
            "eff_base": float(f["eff_base"]),
            "home_b2b": bool(f["home_b2b"]),
            "away_b2b": bool(f["away_b2b"]),
            "home_3in4": bool(f["home_3in4"]),
            "away_3in4": bool(f["away_3in4"]),
            "early_home": early[eid][0],
            "early_away": early[eid][1],
            "in_val": h["date"] >= VAL_START,
            "in_C": h["date"] >= VAL_START and pa[0] is not None and pa[1] is not None,
        }
        g["y_m"] = g["home_score"] - g["away_score"]
        g["y_t"] = g["home_score"] + g["away_score"]
        nan = float("nan")
        g.update({k: nan for k in ("STR", "REST_m", "AV_m", "BASE", "TEAM", "REST_t", "AV_t", "MIN")})
        g.update({"PACE_ERR": nan, "EFF_ERR": nan})
        if va.get("reason") is None and pa[0] is not None and pa[1] is not None:
            m_, t_ = ca.margin, ca.total
            g["STR"] = m_[1] * (va["S_home"] - va["S_away"])
            g["REST_m"] = m_[2] * (float(f["away_b2b"]) - float(f["home_b2b"])) + m_[3] * (
                float(f["away_3in4"]) - float(f["home_3in4"])
            )
            g["BASE"] = t_[1] * f["poss_hat"] * (2.0 * f["eff_base"] + f["total_const"]) / 100.0
            g["TEAM"] = t_[1] * f["poss_hat"] * (va["U_home"] + va["U_away"]) / 100.0
            g["REST_t"] = t_[2] * (float(f["home_b2b"]) + float(f["away_b2b"])) + t_[3] * (
                float(f["home_3in4"]) + float(f["away_3in4"])
            )
            if px[0] is not None and px[1] is not None:
                g["AV_m"] = pa[0] - px[0]
                g["AV_t"] = pa[1] - px[1]
            if vo.get("reason") is None:
                g["MIN"] = m_[1] * ((vo["S_home"] - vo["S_away"]) - (va["S_home"] - va["S_away"]))
            if f["poss_hat"] > 0 and g["actual_poss"] > 0:
                g["PACE_ERR"], g["EFF_ERR"] = pace_eff_split(g["y_t"], g["actual_poss"], pa[1], g["poss_hat"])
        games.append(g)
    return games


def column(games: Sequence[Mapping[str, Any]], key: str) -> np.ndarray:
    return np.array([g[key] for g in games], dtype=float)


# ---------------------------------------------------------------- slices


# Disclosed deviation (decided before any slice statistic was computed): the pinned K_F1 = 92 and
# K_F2 = 111 count D2/2026-02 as readable (126 games), but it spans only 16 ET dates (the All-Star break),
# so the literal ">= 20 dates" rule would make it TOO SMALL and K 88 / 107. The date criterion is waived
# for this one slice so the pinned K holds; the report flags it and gives a sensitivity run without it.
DATE_WAIVER = frozenset({"D2/2026-02"})


def is_readable(n: int, n_dates: int, key: str | None = None) -> bool:
    if n < MIN_SLICE_GAMES:
        return False
    return n_dates >= MIN_SLICE_DATES or key in DATE_WAIVER


def slice_masks(
    t: Mapping[str, np.ndarray],
    cuts: Mapping[str, tuple[float, float]],
    market: str,
    month_of_season: bool = False,
) -> OrderedDict[str, np.ndarray]:
    """Boolean masks (over all games in ``t``) for every pinned slice D1-D8, in catalogue order.

    D4 depends on the market (shift of the availability adjustment in that market). Bins are lower
    inclusive: low < c1 <= mid < c2 <= high.
    """
    out: OrderedDict[str, np.ndarray] = OrderedDict()
    early = np.minimum(t["early_home"], t["early_away"]) < EARLY_GAMES
    out["D1/early"] = early
    out["D1/later"] = ~early
    month = t["month"]
    for label, code in (("2025-11", 202511), ("2025-12", 202512), ("2026-01", 202601), ("2026-02", 202602)):
        out[f"D2/{label}"] = (month % 100 == code % 100) if month_of_season else (month == code)
    hb, ab = t["home_b2b"] > 0, t["away_b2b"] > 0
    h34, a34 = t["home_3in4"] > 0, t["away_3in4"] > 0
    out["D3/no_b2b"] = ~hb & ~ab
    out["D3/one_b2b"] = hb != ab
    out["D3/any_3in4_no_b2b"] = (h34 & ~hb) | (a34 & ~ab)
    out["D3/home_b2b_only"] = hb & ~ab
    out["D3/away_b2b_only"] = ab & ~hb
    out["D3/both_b2b"] = hb & ab
    shift = np.abs(t["av_m"] - t["ex_m"]) if market == "spread" else np.abs(t["av_t"] - t["ex_t"])
    with np.errstate(invalid="ignore"):
        out["D4/lt0.5"] = shift < 0.5
        out["D4/0.5to2"] = (shift >= 0.5) & (shift < 2.0)
        out["D4/ge2"] = shift >= 2.0
    lm = np.abs(t["close_m"])
    out["D5/lt3"] = lm < 3
    out["D5/3to7"] = (lm >= 3) & (lm < 7)
    out["D5/7to11"] = (lm >= 7) & (lm < 11)
    out["D5/ge11"] = lm >= 11
    out["D6/home_fav"] = t["close_m"] > 0
    out["D6/away_fav"] = t["close_m"] < 0
    c1, c2 = cuts["total"]
    out["D7/low"] = t["close_t"] < c1
    out["D7/mid"] = (t["close_t"] >= c1) & (t["close_t"] < c2)
    out["D7/high"] = t["close_t"] >= c2
    p1, p2 = cuts["poss"]
    out["D8/low"] = t["poss_hat"] < p1
    out["D8/mid"] = (t["poss_hat"] >= p1) & (t["poss_hat"] < p2)
    out["D8/high"] = t["poss_hat"] >= p2
    return out


def games_table(games: Sequence[Mapping[str, Any]]) -> dict[str, np.ndarray]:
    t = {
        k: column(games, k)
        for k in [
            "early_home",
            "early_away",
            "home_b2b",
            "away_b2b",
            "home_3in4",
            "away_3in4",
            "close_m",
            "close_t",
            "poss_hat",
            "av_m",
            "av_t",
            "ex_m",
            "ex_t",
            "or_m",
            "or_t",
            "v9_m",
            "v9_t",
            "v91_m",
            "v91_t",
            "y_m",
            "y_t",
            "in_C",
            "in_val",
        ]
    }
    t["month"] = np.array([int(str(g["date"])[:4]) * 100 + int(str(g["date"])[5:7]) for g in games], float)
    return t


def slice_counts(
    games: Sequence[Mapping[str, Any]], cuts: Mapping[str, tuple[float, float]]
) -> dict[str, dict[str, int]]:
    """n and distinct-date counts of every slice on the primary cohort C, both markets' D4."""
    cg = [g for g in games if g["in_C"]]
    t = games_table(cg)
    dates = np.array([g["date"] for g in cg])
    out: dict[str, dict[str, int]] = {}
    for market in ("spread", "total"):
        for key, mask in slice_masks(t, cuts, market).items():
            if key.startswith("D4/") or market == "spread":
                name = f"{key}@{market}" if key.startswith("D4/") else key
                out[name] = {"n": int(mask.sum()), "dates": len(set(dates[mask]))}
    return out


# ---------------------------------------------------------------- reproduction


def fit_oracle(feats: Sequence[Mapping[str, Any]]) -> PlayerV10Coefficients:
    rows = [
        r
        for r in feats
        if MODEL_START <= r["date"] < VAL_START and r["variants"].get("oracle", {}).get("reason", "x") is None
    ]
    return fit(rows, "oracle")


def _rmse_bias(y: np.ndarray, m: np.ndarray) -> tuple[float, float]:
    r = y - m
    return float(np.sqrt(np.mean(r**2))), float(np.mean(r))


def model_means(games: Sequence[Mapping[str, Any]]) -> dict[str, tuple[str, str]]:
    return {
        "close": ("close_m", "close_t"),
        "avail": ("av_m", "av_t"),
        "exavail": ("ex_m", "ex_t"),
        "v9": ("v9_m", "v9_t"),
        "v91": ("v91_m", "v91_t"),
        "oracle": ("or_m", "or_t"),
    }


@dataclass
class Reproduction:
    ok: bool
    mismatches: list[str]
    payload: dict[str, Any] = field(default_factory=dict)


def reproduce_numbers(
    games: Sequence[Mapping[str, Any]],
    cuts: Mapping[str, tuple[float, float]],
    oracle: PlayerV10Coefficients,
) -> Reproduction:
    """Compare every pinned RMSE, bias, slice count and cutpoint with the recomputed value."""
    mism: list[str] = []
    val = [g for g in games if g["in_val"]]
    cohort = {"n762": val, "n759": [g for g in val if g["in_C"]]}
    if len(cohort["n762"]) != 762 or len(cohort["n759"]) != 759:
        mism.append(f"cohort sizes {len(cohort['n762'])}/{len(cohort['n759'])} != 762/759")
    means = model_means(games)
    targets: dict[str, Any] = {}
    for (coh, model, market), (p_rmse, p_bias) in PINNED_TARGETS.items():
        rows = cohort[coh]
        km, kt = means[model]
        y = column(rows, "y_m" if market == "spread" else "y_t")
        m = column(rows, km if market == "spread" else kt)
        rmse, bias = _rmse_bias(y, m)
        targets[f"{coh}/{model}/{market}"] = {
            "pinned": [p_rmse, p_bias],
            "computed": [round(rmse, 6), round(bias, 6)],
        }
        if not np.isfinite(rmse) or abs(rmse - p_rmse) > RMSE_TOL + 1e-9:
            mism.append(f"{coh}/{model}/{market}: RMSE {rmse:.4f} vs pinned {p_rmse:.3f}")
        if not np.isfinite(bias) or abs(bias - p_bias) > BIAS_TOL + 1e-9:
            mism.append(f"{coh}/{model}/{market}: bias {bias:+.4f} vs pinned {p_bias:+.2f}")
    counts = slice_counts(games, cuts)
    for key, pinned in PINNED_SLICE_COUNTS.items():
        got = counts.get(key, {}).get("n")
        if got != pinned:
            mism.append(f"slice {key}: n {got} vs pinned {pinned}")
    if counts.get("D1/early", {}).get("dates") != PINNED_EARLY_DATES:
        mism.append(
            f"D1/early dates {counts.get('D1/early', {}).get('dates')} vs pinned {PINNED_EARLY_DATES}"
        )
    for market, pinned_d4 in PINNED_D4.items():
        got_d4 = tuple(counts.get(f"{k}@{market}", {}).get("n") for k in ("D4/lt0.5", "D4/0.5to2", "D4/ge2"))
        if got_d4 != pinned_d4:
            mism.append(f"D4 {market}: {got_d4} vs pinned {pinned_d4}")
    for name, (p1, p2) in PINNED_CUTPOINTS.items():
        c1, c2 = cuts[name]
        if abs(c1 - p1) > 0.0005 + 1e-9 or abs(c2 - p2) > 0.0005 + 1e-9:
            mism.append(f"cutpoints {name}: ({c1:.3f}, {c2:.3f}) vs pinned ({p1}, {p2})")
    got_oracle = oracle.margin
    exp = PINNED_ORACLE_MARGIN
    if oracle.n_margin != PINNED_ORACLE_N or any(
        abs(a - b) > 1e-6 for a, b in zip(got_oracle, exp, strict=True)
    ):
        mism.append("oracle refit coefficients differ from G1_PLAYER.md")
    payload = {
        "cohort_n": len(cohort["n759"]),
        "n762": len(cohort["n762"]),
        "targets": targets,
        "slice_counts": counts,
        "cutpoints": {k: [round(v[0], 4), round(v[1], 4)] for k, v in cuts.items()},
        "oracle_refit_n_margin": oracle.n_margin,
    }
    return Reproduction(not mism, mism, payload)


# ---------------------------------------------------------------- data assembly


@dataclass
class Loaded:
    games: list[dict[str, Any]]
    cuts: dict[str, tuple[float, float]]
    coefs: dict[str, PlayerV10Coefficients]
    oracle: PlayerV10Coefficients
    sigmas: dict[str, float]
    feats: list[dict[str, Any]]
    ledger: HoldoutLedger
    input_sha256: dict[str, str]
    openings: dict[str, str]
    cv: dict[str, Any]
    paths: dict[str, Path]


def load_all(data_root: Path) -> Loaded:
    """Guarded read of every input, artifact verification, and the cohort build."""
    paths = input_paths(data_root)
    meta = json.loads(paths["features_meta"].read_text(encoding="utf-8"))
    if meta.get("rows") != 11077 or meta.get("through_exclusive") != HOLDOUT_START:
        raise ValueError(f"features.meta.json does not match the pinned snapshot: {meta.get('rows')}")
    check_pinned_split()
    ledger = HoldoutLedger()
    hashes = hash_inputs(paths)
    v9 = read_jsonl_guarded(paths["v9"], ledger)
    v91s = read_jsonl_guarded(paths["v91_spread_final"], ledger)
    v91t = read_jsonl_guarded(paths["v91_total_final"], ledger)
    feats = read_jsonl_guarded(paths["features"], ledger)
    coefs = load_player_coefficients(json.loads(PLAYER_ARTIFACT.read_text(encoding="utf-8")))
    oracle = fit_oracle(feats)
    anchor = json.loads(ANCHOR_ARTIFACT.read_text(encoding="utf-8"))
    sigmas = {
        "close_m": float(anchor["markets"]["spread"]["sigma"]),
        "close_t": float(anchor["markets"]["total"]["sigma"]),
    }
    games = build_games(v9, v91s, v91t, feats, coefs, oracle)
    cuts = compute_cutpoints(games)
    openings: dict[str, str] = {}
    for r in feats:
        if r["season_type"] == "regular-season":
            sy = str(r["season_year"])
            openings[sy] = min(openings.get(sy, r["date"]), r["date"])
    cv = json.loads(paths["cv"].read_text(encoding="utf-8"))
    return Loaded(
        games, cuts, {**coefs, "oracle": oracle}, oracle, sigmas, feats, ledger, hashes, openings, cv, paths
    )


GAME_ROW_FIELDS = [
    "event_id",
    "date",
    "home",
    "away",
    "home_score",
    "away_score",
    "close_m",
    "close_t",
    "v9_m",
    "v9_t",
    "v9_p",
    "v91_m",
    "v91_t",
    "v91_p",
    "av_m",
    "av_t",
    "ex_m",
    "ex_t",
    "or_m",
    "or_t",
    "poss_hat",
    "actual_poss",
    "eff_base",
    "STR",
    "REST_m",
    "AV_m",
    "BASE",
    "TEAM",
    "REST_t",
    "AV_t",
    "MIN",
    "PACE_ERR",
    "EFF_ERR",
    "early_home",
    "early_away",
    "home_b2b",
    "away_b2b",
    "home_3in4",
    "away_3in4",
    "in_C",
]


def slice_label_columns(
    games: Sequence[Mapping[str, Any]], cuts: Mapping[str, tuple[float, float]]
) -> dict[str, list[str]]:
    """Per-game D1-D8 labels (D4 for both markets) for the per-game dump."""
    t = games_table(games)
    out: dict[str, list[str]] = {}
    masks_by_market = {m: slice_masks(t, cuts, m) for m in ("spread", "total")}
    for dim in ("D1", "D2", "D3", "D5", "D6", "D7", "D8"):
        keys = [k for k in masks_by_market["spread"] if k.startswith(dim + "/")]
        out[dim.lower()] = [
            ";".join(k for k in keys if masks_by_market["spread"][k][i]) for i in range(len(games))
        ]
    for market in ("spread", "total"):
        keys = [k for k in masks_by_market[market] if k.startswith("D4/")]
        out[f"d4_{market}"] = [
            ";".join(k for k in keys if masks_by_market[market][k][i]) or "NA" for i in range(len(games))
        ]
    return out


def write_game_rows(
    path: Path, games: Sequence[Mapping[str, Any]], cuts: Mapping[str, tuple[float, float]]
) -> int:
    val = [g for g in games if g["in_val"]]
    assert_no_holdout(val, "game_rows")
    labels = slice_label_columns(val, cuts)
    names = [*GAME_ROW_FIELDS, *labels.keys()]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(names)
        for i, g in enumerate(val):
            writer.writerow([*(_cell(g[k]) for k in GAME_ROW_FIELDS), *(labels[k][i] for k in labels)])
    return len(val)


def _cell(v: Any) -> Any:
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, float):
        return "" if math.isnan(v) else repr(round(v, 6))
    return v


# ---------------------------------------------------------------- statistics primitives

BOOT_DRAWS = 10_000
BOOT_SEED = 20261201
BH_Q = 0.10
K_F1 = 92  # 23 readable slices x 4 cells
K_F2 = 111  # 92 slice biases + 4 overall + 7 component slopes + 4 persistence slopes + 4 dispersion
Z_ALPHA = 1.959964
Z_POWER = 0.841621
N_MIN_FLOOR = 300
SEASON_GAMES = 1230
CELLS = (("player", "spread"), ("player", "total"), ("v91", "spread"), ("v91", "total"))
PINNED_READABLE = [
    "D1/early",
    "D1/later",
    "D2/2025-11",
    "D2/2025-12",
    "D2/2026-01",
    "D2/2026-02",
    "D3/no_b2b",
    "D3/one_b2b",
    "D3/any_3in4_no_b2b",
    "D4/lt0.5",
    "D4/0.5to2",
    "D4/ge2",
    "D5/lt3",
    "D5/3to7",
    "D5/7to11",
    "D5/ge11",
    "D6/home_fav",
    "D6/away_fav",
    "D7/mid",
    "D7/high",
    "D8/low",
    "D8/mid",
    "D8/high",
]


@dataclass
class Boot:
    """One shared set of date-cluster resamples (the harness's scheme: same rng call and bincount)."""

    dates: list[str]
    index: dict[str, int]
    counts: np.ndarray
    draws: int


def make_boot(universe: Sequence[str], draws: int = BOOT_DRAWS, seed: int = BOOT_SEED) -> Boot:
    dates = sorted(set(universe))
    n = len(dates)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, n, size=(draws, n))
    counts = np.apply_along_axis(lambda row: np.bincount(row, minlength=n), 1, picks)
    return Boot(dates, {d: i for i, d in enumerate(dates)}, counts, draws)


@dataclass
class BootStat:
    interval: Interval
    draws: np.ndarray  # finite bootstrap values of the statistic

    def triple(self) -> list[float]:
        return [self.interval.estimate, self.interval.low, self.interval.high]


class SumBag:
    """Per-date sums of additive per-game columns, point and resampled; statistics are ratios of sums."""

    def __init__(self, boot: Boot, dates: Sequence[str], cols: Mapping[str, np.ndarray]) -> None:
        codes = np.array([boot.index[d] for d in dates], dtype=np.int64)
        per_date = {k: np.bincount(codes, weights=v, minlength=len(boot.dates)) for k, v in cols.items()}
        self.point = {k: np.float64(v.sum()) for k, v in per_date.items()}
        self.sampled = {k: boot.counts @ v for k, v in per_date.items()}

    def stat(self, fn: Any) -> BootStat:
        with np.errstate(all="ignore"):
            est = float(fn(self.point))
            vals = np.atleast_1d(np.asarray(fn(self.sampled), dtype=float))
        vals = vals[np.isfinite(vals)]
        if vals.size == 0 or not math.isfinite(est):
            return BootStat(Interval(est, float("nan"), float("nan")), vals)
        return BootStat(
            Interval(est, float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))), vals
        )


def boot_stat(boot: Boot, dates: Sequence[str], cols: Mapping[str, np.ndarray], fn: Any) -> BootStat:
    return SumBag(boot, dates, cols).stat(fn)


def p_value(draws: np.ndarray, theta0: float, n_draws: int) -> float:
    """Two-sided bootstrap p: min(1, 2 (1 + min(#{theta* <= theta0}, #{theta* >= theta0})) / (B + 1))."""
    if draws.size == 0:
        return 1.0
    le = int(np.sum(draws <= theta0))
    ge = int(np.sum(draws >= theta0))
    return float(min(1.0, 2.0 * (1 + min(le, ge)) / (n_draws + 1)))


def bh_reject(pvals: Sequence[float], q: float = BH_Q) -> list[bool]:
    """Benjamini-Hochberg step-up decisions in the input order, for one family."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    cut = 0
    for rank, i in enumerate(order, start=1):
        if pvals[i] <= rank / m * q:
            cut = rank
    out = [False] * m
    for rank, i in enumerate(order, start=1):
        out[i] = rank <= cut
    return out


def conservative_bound(low: float, high: float, null: float) -> float:
    """The CI endpoint nearest the null when the interval excludes it, else the null itself."""
    if low > null:
        return low
    if high < null:
        return high
    return null


def gain_bias(frac: float, b_star: float) -> float:
    return frac * b_star**2


def gain_slope(beta_star: float, var_x: float) -> float:
    return beta_star**2 * var_x


def gain_dispersion(rho_star: float, q_hat: float) -> float:
    """Gain in mean Gaussian log score from rescaling sigma by ``rho_star`` (q_hat = mean r^2 / sigma^2)."""
    if rho_star == 1.0:
        return 0.0
    return -math.log(rho_star) - 0.5 * q_hat * (1.0 / rho_star**2 - 1.0)


def delta_rmse(rmse: float, gain: float) -> float:
    return rmse - math.sqrt(max(0.0, rmse**2 - gain))


def forward_n_min(d: np.ndarray) -> dict[str, Any]:
    """Forward sample size for a paired loss difference ``d`` (candidate minus incumbent), 80% power."""
    g = -float(np.mean(d))
    s = float(np.std(d, ddof=1))
    if not g > 0:
        return {"n_min": None, "label": "not powerable", "g": g, "s": s}
    n = max(N_MIN_FLOOR, math.ceil(((Z_ALPHA + Z_POWER) * s / g) ** 2))
    label = "NOT TESTABLE IN ONE REGULAR SEASON" if n > SEASON_GAMES else ""
    return {"n_min": n, "label": label, "g": g, "s": s}


# ---------------------------------------------------------------- hypotheses and candidates


@dataclass
class Hypothesis:
    """One tested quantity: ``estimate`` with a 95% CI against ``null``; ``bound`` is the conservative value."""

    tid: str
    family: str
    cell: str
    kind: str
    key: str
    estimate: float
    low: float
    high: float
    p: float
    null: float
    bound: float
    gain: float
    n_s: int
    bh: bool = False
    note: str = ""


def apply_bh(hyps: Sequence[Hypothesis], q: float = BH_Q) -> None:
    """Set ``bh`` on every hypothesis, correcting each family separately."""
    for fam in sorted({h.family for h in hyps}):
        members = [h for h in hyps if h.family == fam]
        for h, flag in zip(members, bh_reject([h.p for h in members], q), strict=True):
            h.bh = flag


CATALOGUE = {
    "C1": "level / home court",
    "C2": "scoring-environment drift",
    "C3": "rest / fatigue",
    "C4": "availability scale",
    "C5": "strength scale and large spreads",
    "C6": "pace / total projection",
    "C7": "team residual persistence",
    "C8": "probability dispersion",
    "C9": "minutes projection (hindsight upper bound)",
    "C10": "rating prior versus ridge (train CV only)",
}
# Prior tests of the same ideas, by row ID in outputs/nba/nba_improvement_phase1_261127.md ("What is new
# versus already tested"). Those ran on the lab's B0 model against v9, not on player-v10.
PRIOR_TESTS = {
    "C1": "V5 per-team home-court term (improved variant, tested, did not clear the validation screen)",
    "C2": "N10 early-season prior and V2 recency half-life (tested, did not clear the validation screen)",
    "C3": "N7 / N8 schedule spots and V8 rest nonlinearity (tested, did not clear the screen; "
    "V8 charged for totals)",
    "C4": "N11 availability (already tested and charged: no arm improved on zero; player-v10 G1 with "
    "availability failed)",
    "C5": "V3 margin handling and V4 empirical-Bayes shrink (tested, did not clear the screen)",
    "C6": "V6 tempo-adjusted totals and N5 pace mismatch (tested, did not clear the screen)",
    "C7": "V4 empirical-Bayes shrink is the closest row; no direct team-persistence residual test "
    "(mapping ambiguous)",
    "C8": "V10 final-probability calibration (the only row that passed: it moved the cover probability "
    "to about 50% and changed no margin forecast)",
    "C9": "V9 carryover times returning minutes and N11 (minutes projection) (tested, no pass)",
    "C10": "V1 ridge opponent adjustment and J1 ridge joint model (tested, no pass)",
}
CANDIDATE_SPEC: dict[str, dict[str, str]] = {
    "C1": {
        "const": "NBA_V10_C1_LEVEL_OFFSET",
        "source": "none new: the home-court and intercept terms of the committed player-v10 fit",
        "fit": "re-fit the intercepts with a fixed 365-day recency weight on dates < 2025-11-03 only",
    },
    "C2": {
        "const": "NBA_V10_C2_SEASON_PHASE",
        "source": "league scoring by ET date from the committed box archive (observed_at_utc <= decision "
        "time); NO_CALL_PHASE_HISTORY when under 15 prior games",
        "fit": "season-phase offset terms estimated on dates < 2025-11-03 only",
    },
    "C3": {
        "const": "NBA_V10_C3_REST_SCALE",
        "source": "the schedule of both teams strictly before tip (already in the features); "
        "NO_CALL_SCHEDULE_GAP when a prior game date is unknown",
        "fit": "rest coefficients re-estimated per rest class on dates < 2025-11-03 only",
    },
    "C4": {
        "const": "NBA_V10_C4_AVAIL_SCALE",
        "source": "the injury-report index, report rows observed at least 60 minutes before tip; "
        "NO_CALL_INJURY_NOT_SUBMITTED as in player-v10",
        "fit": "one scalar on (avail - exavail) fixed a priori at the train OLS value, dates < 2025-11-03",
    },
    "C5": {
        "const": "NBA_V10_C5_STRENGTH_SCALE",
        "source": "none new: the strength term S of the committed fit",
        "fit": "a scale on strength_diff that depends on the decision-time consensus line size, fit on "
        "dates < 2025-11-03 only",
    },
    "C6": {
        "const": "NBA_V10_C6_PACE_TEAM",
        "source": "projected possessions and the team efficiency sums of the committed fit",
        "fit": "separate scales for the baseline and the team-efficiency terms, dates < 2025-11-03 only",
    },
    "C7": {
        "const": "NBA_V10_C7_TEAM_PRIOR",
        "source": "trailing team residuals of the model's own earlier forecasts (observed_at_utc <= tip - 60 "
        "min); NO_CALL_TEAM_HISTORY under 20 prior games",
        "fit": "shrinkage weight fixed a priori, residual history from dates < 2025-11-03 only",
    },
    "C8": {
        "const": "NBA_V10_C8_SIGMA_SCALE",
        "source": "none new: a sigma rescale of the committed fit",
        "fit": "scale fixed at the train residual dispersion, dates < 2025-11-03 only",
    },
    "C9": {
        "const": "NBA_V10_C9_MINUTES_PROJECTION",
        "source": "a better decision-time minutes projection (lineup, rest and report features observed "
        "before tip); the played-game box score is never a source",
        "fit": "minutes model refit on dates < 2025-11-03 only",
    },
    "C10": {
        "const": "NBA_V10_C10_RATING_PRIOR",
        "source": "the box prior and ridge grid of the committed fit",
        "fit": "ridge and half-life chosen by train walk-forward CV only; a new walk is required",
    },
}


def candidate_of(h: Hypothesis) -> str | None:
    """Pinned mapping from an F2 test to a candidate (player-v10 cells only), else None."""
    if not h.cell.startswith("player_") or h.family != "F2":
        return None
    market = h.cell.split("_", 1)[1]
    key = h.key
    if h.kind == "bias":
        if key == "overall" or (market == "spread" and key.startswith("D6/")):
            return "C1"
        if key.startswith(("D1/", "D2/", "D7/")):
            return "C2"
        if key.startswith("D3/"):
            return "C3"
        if key.startswith("D4/"):
            return "C4"
        if key.startswith("D5/"):
            return "C5"
        if key.startswith("D8/"):
            return "C6"
        return None
    if h.kind == "slope":
        return {"BASE": "C2", "REST": "C3", "AV": "C4", "STR": "C5", "TEAM": "C6"}.get(key)
    if h.kind == "persist":
        return "C7"
    if h.kind == "disp":
        return "C8"
    return None


def forward_spec(cid: str, n_min: int | None, label: str) -> dict[str, Any]:
    k = cid[1:]
    d = CANDIDATE_SPEC[cid]
    return {
        "version_id": f"nba-player-v10-c{k}",
        "status": "research, shadow only",
        "base_artifact_sha256": PLAYER_ARTIFACT_HASH,
        "shadow_feature_constant": d["const"],
        "data_source": d["source"] + "; fails closed with NO_CALL_* codes; decision-time inputs only "
        "(observed_at_utc <= tip - 60 min), and the decision-time consensus line replaces the close "
        "wherever a slice uses a line",
        "fitting_rule": d["fit"] + "; frozen at the candidate's freeze commit; never refit on validation, "
        "holdout or forward data",
        "metric": "per-game paired squared-error difference (candidate - player-v10 avail) on its market "
        "against the actual result; secondary MAE, bias, and Brier / log loss of P(home win) for margins"
        + (
            "; primary for C8 is the paired Gaussian log-score difference (the mean is unchanged)"
            if cid == "C8"
            else ""
        ),
        "cohort": "every game tipping after the freeze commit with both means; existing forward logs since "
        "2026-11-21 do not count",
        "n_min": n_min,
        "n_min_label": label,
        "pass_rule": "mean paired difference < 0 and the 95% date-cluster bootstrap upper bound < 0, "
        "evaluated once at n_min; FAIL is final; no window extension",
        "non_interference": "no change to the nba-player-v10 artifact, PREREG_FORWARD tests A / B, G1 or G2",
    }


def assemble_candidates(hyps: Sequence[Hypothesis], d_for: Any, mse_for: Any) -> list[dict[str, Any]]:
    """C1-C10 with sizing test, conservative gain, forward n_min and forward spec.

    ``d_for(h, conservative)`` returns the per-game paired loss difference of the correction implied by
    ``h`` (conservative bound if True, else the point estimate); ``mse_for(h)`` the cell's MSE on C.
    """
    by_tid = {h.tid: h for h in hyps}
    out: list[dict[str, Any]] = []
    for cid in (f"C{k}" for k in range(1, 9)):
        members = [h for h in hyps if candidate_of(h) == cid]
        surviving = [h for h in members if h.bh]
        sizing: Hypothesis | None
        if surviving:
            sizing = max(surviving, key=lambda h: h.gain)
            basis = "bh_surviving_largest_gain"
        elif members:
            sizing = min(members, key=lambda h: h.p)
            basis = "smallest_p"
        else:
            sizing, basis = None, "no_tests"
        gain = max((h.gain for h in surviving), default=0.0)
        n_info: dict[str, Any] = {"n_min": None, "label": "no supporting test"}
        d_rm: float | None = None
        if sizing is not None:
            n_info = forward_n_min(d_for(sizing, bool(surviving)))
            if surviving and sizing.kind != "disp":
                d_rm = delta_rmse(math.sqrt(mse_for(sizing)), sizing.gain)
        if basis == "smallest_p" and n_info["n_min"] is not None:
            n_info["label"] = ("point-estimate power; " + str(n_info["label"])).rstrip("; ")
        elif basis == "smallest_p":
            n_info["label"] = "point-estimate power; " + str(n_info["label"])
        shared = [
            by_tid[h.tid.replace("player_", "v91_")].tid
            for h in surviving
            if h.tid.replace("player_", "v91_") in by_tid and by_tid[h.tid.replace("player_", "v91_")].bh
        ]
        out.append(
            {
                "id": cid,
                "name": CATALOGUE[cid],
                "status": "candidate",
                "tests": [h.tid for h in members],
                "n_surviving": len(surviving),
                "sizing_test": sizing.tid if sizing else None,
                "sizing_basis": basis,
                "gain": gain,
                "gain_unit": "log score" if cid == "C8" else "MSE",
                "d_rmse": d_rm,
                "n_min": n_info["n_min"],
                "n_min_label": n_info["label"],
                "shared_v91": shared,
                "prior_tests": PRIOR_TESTS[cid],
                "forward_spec": forward_spec(cid, n_info["n_min"], n_info["label"]),
            }
        )
    for cid in ("C9", "C10"):
        label = "a-priori, not powered from validation"
        out.append(
            {
                "id": cid,
                "name": CATALOGUE[cid],
                "status": "upper_bound",
                "tests": [],
                "n_surviving": 0,
                "sizing_test": None,
                "sizing_basis": "a_priori",
                "gain": 0.0,
                "gain_unit": "MSE",
                "d_rmse": None,
                "n_min": SEASON_GAMES,
                "n_min_label": label,
                "shared_v91": [],
                "prior_tests": PRIOR_TESTS[cid],
                "forward_spec": forward_spec(cid, SEASON_GAMES, label),
            }
        )
    return out


def shortlist(cands: Sequence[dict[str, Any]], hyps: Sequence[Hypothesis]) -> dict[str, Any]:
    """Ranking by CI-conservative accuracy gain of BH-surviving F2 tests, or the unranked catalogue list."""
    mode = "ranked" if any(h.bh and h.family == "F2" for h in hyps) else "none_survive"
    pool = [c for c in cands if c["status"] == "candidate"]
    if mode == "none_survive":
        return {"mode": mode, "ranked_mean": [], "ranked_prob": [], "no_support": [], "unranked": pool}

    def order(c: dict[str, Any]) -> tuple[float, float]:
        return (-(c["d_rmse"] or 0.0), float(c["n_min"]) if c["n_min"] is not None else float("inf"))

    mean_type = [c for c in pool if c["id"] != "C8"]
    ranked_mean = sorted((c for c in mean_type if c["n_surviving"] and c["gain"] > 0), key=order)
    ranked_prob = [c for c in pool if c["id"] == "C8" and c["n_surviving"] and c["gain"] > 0]
    ranked_ids = {c["id"] for c in ranked_mean + ranked_prob}
    no_support = [c for c in pool if c["id"] not in ranked_ids]
    return {
        "mode": mode,
        "ranked_mean": ranked_mean,
        "ranked_prob": ranked_prob,
        "no_support": no_support,
        "unranked": [],
    }


# ---------------------------------------------------------------- analysis engine

MODEL_ORDER = ("avail", "exavail", "oracle", "v9", "v91", "close")
HEADLINE_BINS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
COMPONENTS = {
    "player_spread": {"STR": "STR", "AV": "AV_m", "REST": "REST_m"},
    "player_total": {"BASE": "BASE", "TEAM": "TEAM", "REST": "REST_t", "AV": "AV_t"},
}


def _f(x: Any) -> float | None:
    """JSON-safe float: NaN and inf become None."""
    v = float(x)
    return v if math.isfinite(v) else None


def clean(obj: Any) -> Any:
    """Recursively convert numpy values to plain Python and NaN / inf to None."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return _f(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return clean(obj.tolist())
    return obj


@dataclass
class Ctx:
    boot: Boot
    cgames: list[Mapping[str, Any]]
    dates: list[str]
    table: dict[str, np.ndarray]
    cuts: dict[str, tuple[float, float]]
    coefs: Mapping[str, PlayerV10Coefficients]
    sigmas: Mapping[str, float]
    payload: dict[str, dict[str, Any]] = field(default_factory=dict)


def make_cell(ctx: Ctx, model: str, market: str) -> dict[str, Any]:
    mk = "m" if market == "spread" else "t"
    n = len(ctx.cgames)
    if model == "player":
        sig_val = ctx.coefs["avail"].sigma_margin if market == "spread" else ctx.coefs["avail"].sigma_total
        m, sig = column(ctx.cgames, f"av_{mk}"), np.full(n, sig_val)
    else:
        m = column(ctx.cgames, f"v91_{mk}")
        sig = column(ctx.cgames, "v91_msd" if market == "spread" else "v91_tsd")
    return {
        "name": f"{model}_{market}",
        "model": model,
        "market": market,
        "y": column(ctx.cgames, f"y_{mk}"),
        "m": m,
        "c": column(ctx.cgames, f"close_{mk}"),
        "q": column(ctx.cgames, f"v9_{mk}"),
        "sig": sig,
        "sigc": float(ctx.sigmas[f"close_{mk}"]),
        "sigq": column(ctx.cgames, "v9_msd" if market == "spread" else "v9_tsd"),
    }


def cell_columns(cell: Mapping[str, Any]) -> dict[str, np.ndarray]:
    r = cell["y"] - cell["m"]
    rc = cell["y"] - cell["c"]
    rq = cell["y"] - cell["q"]
    return {
        "N": np.ones(len(r)),
        "n": np.ones(len(r)),
        "r": r,
        "r2": r * r,
        "ar": np.abs(r),
        "c": rc,
        "c2": rc * rc,
        "ac": np.abs(rc),
        "q": rq,
        "q2": rq * rq,
        "aq": np.abs(rq),
        "z": r * r / cell["sig"] ** 2,
        "zc": rc * rc / cell["sigc"] ** 2,
        "gap": r * r - rc * rc,
    }


def _masked(cols: Mapping[str, np.ndarray], mask: np.ndarray) -> dict[str, np.ndarray]:
    m = mask.astype(float)
    return {k: (v if k == "N" else v * m) for k, v in cols.items()}


def slice_summary(
    ctx: Ctx, cell: Mapping[str, Any], key: str, mask: np.ndarray, cols: Mapping[str, np.ndarray]
) -> tuple[dict[str, Any], SumBag]:
    bag = SumBag(ctx.boot, ctx.dates, _masked(cols, mask))
    dates = np.array(ctx.dates)
    n_s = int(mask.sum())
    nd = len(set(dates[mask])) if n_s else 0
    s = bag.stat
    row = {
        "cell": cell["name"],
        "key": key,
        "n": n_s,
        "dates": nd,
        "rmse": s(lambda x: np.sqrt(x["r2"] / x["n"])).triple(),
        "mae": s(lambda x: x["ar"] / x["n"]).triple(),
        "bias": s(lambda x: x["r"] / x["n"]).triple(),
        "close_rmse": s(lambda x: np.sqrt(x["c2"] / x["n"])).triple(),
        "close_mae": s(lambda x: x["ac"] / x["n"]).triple(),
        "close_bias": s(lambda x: x["c"] / x["n"]).triple(),
        "v9_rmse": s(lambda x: np.sqrt(x["q2"] / x["n"])).triple(),
        "v9_bias": s(lambda x: x["q"] / x["n"]).triple(),
        "gap": s(lambda x: x["gap"] / x["n"]).triple(),
        "contrib": s(lambda x: x["gap"] / x["N"]).triple(),
        "rms_over_sigma": s(lambda x: np.sqrt(x["z"] / x["n"])).triple(),
        "close_rms_over_sigma": s(lambda x: np.sqrt(x["zc"] / x["n"])).triple(),
    }
    return clean(row), bag


def _hyp(
    ctx: Ctx,
    tid: str,
    family: str,
    cell: str,
    kind: str,
    key: str,
    bs: BootStat,
    null: float,
    n_s: int,
) -> Hypothesis:
    est, low, high = bs.triple()
    ok = math.isfinite(low) and math.isfinite(high)
    p = p_value(bs.draws, null, ctx.boot.draws) if ok else 1.0
    bound = conservative_bound(low, high, null) if ok else null
    return Hypothesis(tid, family, cell, kind, key, est, low, high, p, null, bound, 0.0, n_s)


def calib_slope(p: np.ndarray, win: np.ndarray) -> float:
    """Logistic-regression slope of the outcome on logit(p) (point estimate only)."""
    x = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    beta = np.array([0.0, 1.0])
    design = np.column_stack([np.ones_like(x), x])
    for _ in range(50):
        eta = design @ beta
        mu = 1.0 / (1.0 + np.exp(-eta))
        w = np.clip(mu * (1 - mu), 1e-9, None)
        step = np.linalg.solve(design.T @ (design * w[:, None]) + 1e-9 * np.eye(2), design.T @ (win - mu))
        beta = beta + step
        if np.max(np.abs(step)) < 1e-10:
            break
    return float(beta[1])


def headline_rows(ctx: Ctx, market: str, oracle_sigma: Mapping[str, float]) -> list[dict[str, Any]]:
    mk = "m" if market == "spread" else "t"
    y = column(ctx.cgames, f"y_{mk}")
    cg = ctx.cgames
    sigc = float(ctx.sigmas[f"close_{mk}"])
    ca, cx = ctx.coefs["avail"], ctx.coefs["exavail"]
    sig_a = ca.sigma_margin if market == "spread" else ca.sigma_total
    sig_x = cx.sigma_margin if market == "spread" else cx.sigma_total
    n = len(cg)
    msd, tsd = ("v9_msd", "v9_tsd")
    means = {
        "avail": (column(cg, f"av_{mk}"), np.full(n, sig_a)),
        "exavail": (column(cg, f"ex_{mk}"), np.full(n, sig_x)),
        "oracle": (column(cg, f"or_{mk}"), np.full(n, oracle_sigma[market])),
        "v9": (column(cg, f"v9_{mk}"), column(cg, msd if market == "spread" else tsd)),
        "v91": (
            column(cg, f"v91_{mk}"),
            column(cg, "v91_msd" if market == "spread" else "v91_tsd"),
        ),
        "close": (column(cg, f"close_{mk}"), np.full(n, sigc)),
    }
    win = (y > 0).astype(float)
    probs: dict[str, np.ndarray] = {}
    if market == "spread":
        probs = {
            "avail": ndtr(means["avail"][0] / sig_a),
            "exavail": ndtr(means["exavail"][0] / sig_x),
            "oracle": ndtr(means["oracle"][0] / oracle_sigma["spread"]),
            "v9": column(cg, "v9_p"),
            "v91": column(cg, "v91_p"),
            "close": ndtr(means["close"][0] / sigc),
        }
    rc = y - means["close"][0]
    rq = y - means["v9"][0]
    bc = (probs["close"] - win) ** 2 if probs else None
    bq = (probs["v9"] - win) ** 2 if probs else None
    rows: list[dict[str, Any]] = []
    for name in MODEL_ORDER:
        m, sig = means[name]
        r = y - m
        cols = {
            "n": np.ones(n),
            "r": r,
            "r2": r * r,
            "ar": np.abs(r),
            "ls": -np.log(sig) - 0.5 * math.log(2 * math.pi) - 0.5 * r * r / sig**2,
            "d_c": r * r - rc * rc,
            "d_q": r * r - rq * rq,
        }
        row: dict[str, Any] = {"model": name, "market": market, "n": n}
        if probs:
            p = np.clip(probs[name], 1e-6, 1 - 1e-6)
            brier = (p - win) ** 2
            cols.update(
                {
                    "cal": win - p,
                    "brier": brier,
                    "ll": -(win * np.log(p) + (1 - win) * np.log(1 - p)),
                    "wc": ((p > 0.5) == (win > 0.5)).astype(float),
                    "db_c": brier - bc,
                    "db_q": brier - bq,
                }
            )
        bag = SumBag(ctx.boot, ctx.dates, cols)
        s = bag.stat
        row.update(
            {
                "rmse": s(lambda x: np.sqrt(x["r2"] / x["n"])).triple(),
                "mae": s(lambda x: x["ar"] / x["n"]).triple(),
                "bias": s(lambda x: x["r"] / x["n"]).triple(),
                "log_score": s(lambda x: x["ls"] / x["n"]).triple(),
                "dmse_vs_close": s(lambda x: x["d_c"] / x["n"]).triple(),
                "dmse_vs_v9": s(lambda x: x["d_q"] / x["n"]).triple(),
            }
        )
        if probs:
            p = np.clip(probs[name], 1e-6, 1 - 1e-6)
            bins = []
            for lo, hi in pairwise(HEADLINE_BINS):
                sel = (p >= lo) & ((p < hi) if hi < 1.0 else (p <= hi))
                bins.append(
                    {
                        "bin": f"{lo:.1f}-{hi:.1f}",
                        "n": int(sel.sum()),
                        "mean_p": float(p[sel].mean()) if sel.any() else None,
                        "observed": float(win[sel].mean()) if sel.any() else None,
                    }
                )
            row.update(
                {
                    "winner_correct": s(lambda x: x["wc"] / x["n"]).triple(),
                    "brier": s(lambda x: x["brier"] / x["n"]).triple(),
                    "log_loss": s(lambda x: x["ll"] / x["n"]).triple(),
                    "calib_in_large": s(lambda x: x["cal"] / x["n"]).triple(),
                    "calib_slope_point": calib_slope(p, win),
                    "reliability": bins,
                    "dbrier_vs_close": s(lambda x: x["db_c"] / x["n"]).triple(),
                    "dbrier_vs_v9": s(lambda x: x["db_q"] / x["n"]).triple(),
                }
            )
        rows.append(clean(row))
    return rows


def persistence_x(
    model: str, market: str, w_games: Sequence[Mapping[str, Any]], c_games: Sequence[Mapping[str, Any]]
) -> np.ndarray:
    """Team-persistence regressor for C games, built from the train window W only."""
    mk = "m" if market == "spread" else "t"
    col = ("av_" if model == "player" else "v91_") + mk
    resid: list[tuple[Any, Any, float]] = []
    for g in w_games:
        if math.isfinite(g[col]):
            resid.append((g["home_id"], g["away_id"], g["y_" + mk] - g[col]))
    overall = float(np.mean([r for _, _, r in resid])) if resid else 0.0
    sums: dict[Any, list[float]] = {}
    for h, a, r in resid:
        if market == "spread":
            sums.setdefault(h, []).append(r)
            sums.setdefault(a, []).append(-r)
        else:
            sums.setdefault(h, []).append(r - overall)
            sums.setdefault(a, []).append(r - overall)
    e = {t: float(np.mean(v)) for t, v in sums.items()}
    sign = -1.0 if market == "spread" else 1.0
    return np.array([e.get(g["home_id"], 0.0) + sign * e.get(g["away_id"], 0.0) for g in c_games])


def pace_eff_rows(ctx: Ctx) -> list[dict[str, Any]]:
    """Mean pace and efficiency parts of the player-v10 total error (hindsight), per month and overall."""
    cg = ctx.cgames
    pace, eff = column(cg, "PACE_ERR"), column(cg, "EFF_ERR")
    r = column(cg, "y_t") - column(cg, "av_t")
    if not np.allclose(pace + eff, r, atol=1e-9):
        raise ValueError("pace / efficiency identity failed")
    cols = {"n": np.ones(len(r)), "pace": pace, "eff": eff, "pr": pace * r, "er": eff * r, "r2": r * r}
    t = ctx.table
    out: list[dict[str, Any]] = []
    sel_all = np.ones(len(r), bool)
    groups = [("overall", sel_all)] + [
        (k, v) for k, v in slice_masks(t, ctx.cuts, "total").items() if k.startswith("D2/")
    ]
    for key, mask in groups:
        bag = SumBag(ctx.boot, ctx.dates, _masked(cols, mask))
        s = bag.stat
        out.append(
            clean(
                {
                    "key": key,
                    "n": int(mask.sum()),
                    "pace_mean": s(lambda x: x["pace"] / x["n"]).triple(),
                    "eff_mean": s(lambda x: x["eff"] / x["n"]).triple(),
                    "pace_share": s(lambda x: x["pr"] / x["r2"]).triple(),
                    "eff_share": s(lambda x: x["er"] / x["r2"]).triple(),
                }
            )
        )
    return out


def min_rows(ctx: Ctx) -> list[dict[str, Any]]:
    """Hindsight minutes bound on the margin: R^2 of the residual on MIN and avail vs oracle RMSE, by D5."""
    cg = ctx.cgames
    y = column(cg, "y_m")
    r = y - column(cg, "av_m")
    ro = y - column(cg, "or_m")
    mn = column(cg, "MIN")
    groups = [("overall", np.ones(len(r), bool))] + [
        (k, v) for k, v in slice_masks(ctx.table, ctx.cuts, "spread").items() if k.startswith("D5/")
    ]
    out = []
    for key, mask in groups:
        a, b, c = r[mask], mn[mask], ro[mask]
        r2 = float(np.corrcoef(a, b)[0, 1] ** 2) if len(a) > 2 else float("nan")
        out.append(
            clean(
                {
                    "key": key,
                    "n": int(mask.sum()),
                    "r2_on_min": r2,
                    "rmse_avail": float(np.sqrt(np.mean(a**2))),
                    "rmse_oracle": float(np.sqrt(np.mean(c**2))),
                }
            )
        )
    return out


def w_descriptives(
    games: Sequence[Mapping[str, Any]],
    cuts: Mapping[str, tuple[float, float]],
    openings: Mapping[str, str],
    val_bias: Mapping[tuple[str, str], float],
) -> list[dict[str, Any]]:
    """Train-window (regular season) bias per readable slice and the two W-only rows; display only."""
    w = [g for g in games if not g["in_val"] and g["season_type"] == "regular-season"]
    if not w:
        return []
    t = games_table(w)
    # month of season: the calendar month of the W game, matched to the validation slice's month label.
    out: list[dict[str, Any]] = []
    dts = [str(g["date"]) for g in w]
    days_open = np.array(
        [
            (
                (date_obj(d) - date_obj(openings[str(g["season_year"])])).days
                if str(g["season_year"]) in openings
                else 999
            )
            for g, d in zip(w, dts, strict=True)
        ]
    )
    months = np.array([int(d[5:7]) for d in dts])
    extra = {"W/opening_two_weeks": days_open < 14, "W/march_april": (months == 3) | (months == 4)}
    for model, market in CELLS:
        cname = f"{model}_{market}"
        mk = "m" if market == "spread" else "t"
        col = ("av_" if model == "player" else "v91_") + mk
        m = np.array([g[col] for g in w], float)
        r = column(w, f"y_{mk}") - m
        finite = np.isfinite(r)
        masks = slice_masks(t, cuts, market, month_of_season=True)
        for key in PINNED_READABLE:
            sel = masks[key] & finite
            vb = val_bias.get((cname, key))
            b = float(r[sel].mean()) if sel.any() else None
            out.append(
                {
                    "cell": cname,
                    "key": key,
                    "n": int(sel.sum()),
                    "w_bias": b,
                    "val_bias": vb,
                    "sign_agrees": (None if b is None or vb is None else bool(np.sign(b) == np.sign(vb))),
                }
            )
        for key, mask in extra.items():
            sel = mask & finite
            out.append(
                {
                    "cell": cname,
                    "key": key,
                    "n": int(sel.sum()),
                    "w_bias": float(r[sel].mean()) if sel.any() else None,
                    "val_bias": None,
                    "sign_agrees": None,
                }
            )
    return clean(out)


def date_obj(s: str) -> Any:
    from datetime import date as _date

    return _date.fromisoformat(s)


def cv_statement(cv: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Rating prior vs ridge from the train walk-forward CV table (quoted, not re-estimated)."""
    if not cv:
        return None
    tab = cv["table"]

    def find(hl: float, ridge: str) -> Mapping[str, Any]:
        return next(r for r in tab if r["half_life_days"] == hl and str(r["ridge"]) == ridge)

    mh = cv["choice"]["margin"]["half_life_days"]
    th = cv["choice"]["total"]["half_life_days"]
    return {
        "metric": cv["metric"],
        "margin_half_life": mh,
        "margin_rmse_ridge30": find(mh, "30.0")["rmse_margin"],
        "margin_rmse_prior_only": find(mh, "inf")["rmse_margin"],
        "total_half_life": th,
        "eff_rmse_ridge30": find(th, "30.0")["rmse_efficiency"],
        "eff_rmse_prior_only": find(th, "inf")["rmse_efficiency"],
        "n": find(mh, "30.0")["n"],
    }


def analyze(
    games: Sequence[Mapping[str, Any]],
    cuts: Mapping[str, tuple[float, float]],
    coefs: Mapping[str, PlayerV10Coefficients],
    sigmas: Mapping[str, float],
    cv: Mapping[str, Any] | None = None,
    openings: Mapping[str, str] | None = None,
    draws: int = BOOT_DRAWS,
    seed: int = BOOT_SEED,
) -> dict[str, Any]:
    """The statistics engine: every figure of the report from the cohort rows (pure, no I/O)."""
    val = [g for g in games if g["in_val"]]
    assert_no_holdout(val, "analysis cohort")
    cgames = [g for g in val if g["in_C"]]
    boot = make_boot([g["date"] for g in val], draws=draws, seed=seed)
    ctx = Ctx(
        boot=boot,
        cgames=cgames,
        dates=[g["date"] for g in cgames],
        table=games_table(cgames),
        cuts=dict(cuts),
        coefs=coefs,
        sigmas=sigmas,
    )
    n_c = len(cgames)
    team_names = sorted({g["home"] for g in cgames} | {g["away"] for g in cgames})
    w_games = [g for g in games if not g["in_val"]]
    blow = np.abs(ctx.table["y_m"]) >= 20
    f1: list[Hypothesis] = []
    f2: list[Hypothesis] = []
    slices: list[dict[str, Any]] = []
    cell_info: dict[str, dict[str, Any]] = {}
    for model, market in CELLS:
        cell = make_cell(ctx, model, market)
        cname = cell["name"]
        cols = cell_columns(cell)
        r = cell["y"] - cell["m"]
        mse = float(np.mean(r**2))
        cell_info[cname] = {"mse": mse, "rmse": math.sqrt(mse), "r": r, "z": cols["z"], "sig": cell["sig"]}
        masks = slice_masks(ctx.table, ctx.cuts, market)
        entries: list[tuple[str, np.ndarray, str]] = [("overall", np.ones(n_c, bool), "overall")]
        entries += [(k, v, "slice") for k, v in masks.items()]
        entries += [("OUT/blowout_ge20", blow, "descriptive"), ("OUT/lt20", ~blow, "descriptive")]
        entries += [
            (
                f"TEAM/{t}",
                np.array([(g["home"] == t) or (g["away"] == t) for g in cgames]),
                "team",
            )
            for t in team_names
        ]
        disp_h: Hypothesis | None = None
        for key, mask, role in entries:
            row, bag = slice_summary(ctx, cell, key, mask, cols)
            readable = role == "overall" or (role == "slice" and is_readable(row["n"], row["dates"], key))
            row["role"] = role
            row["status"] = (
                "readable" if readable else ("descriptive" if role == "descriptive" else "TOO SMALL")
            )
            if role == "slice" and readable and key in DATE_WAIVER and row["dates"] < MIN_SLICE_DATES:
                row["note"] = (
                    f"FEW DATES ({row['dates']} < {MIN_SLICE_DATES}); date rule waived (see Deviations)"
                )
            slices.append(row)
            if role == "team":
                row["status"] = "TOO SMALL"
            if not readable:
                continue
            n_s = row["n"]
            b = bag.stat(lambda x: x["r"] / x["n"])
            hb = _hyp(ctx, f"F2|bias|{cname}|{key}", "F2", cname, "bias", key, b, 0.0, n_s)
            hb.gain = gain_bias(n_s / n_c, hb.bound)
            if hb.note == "" and key in DATE_WAIVER:
                hb.note = "few dates"
            f2.append(hb)
            ctx.payload[hb.tid] = {"kind": "bias", "mask": mask, "cell": cname}
            row["p_bias"] = hb.p
            if role == "slice":
                g = bag.stat(lambda x: x["gap"] / x["n"])
                hg = _hyp(ctx, f"F1|gap|{cname}|{key}", "F1", cname, "gap", key, g, 0.0, n_s)
                f1.append(hg)
                row["p_gap"] = hg.p
            if role == "overall":
                d = bag.stat(lambda x: np.sqrt(x["z"] / x["n"]))
                hd = _hyp(ctx, f"F2|disp|{cname}|overall", "F2", cname, "disp", "overall", d, 1.0, n_s)
                q_hat = hd.estimate**2
                hd.gain = gain_dispersion(hd.bound, q_hat)
                ctx.payload[hd.tid] = {"kind": "disp", "cell": cname}
                disp_h = hd
        # component slopes (player cells), persistence slope, dispersion: appended after the slice biases
        slope_defs: list[tuple[str, str, np.ndarray]] = []
        for comp, col_name in COMPONENTS.get(cname, {}).items():
            slope_defs.append(("slope", comp, column(cgames, col_name)))
        slope_defs.append(("persist", "team", persistence_x(model, market, w_games, cgames)))
        for kind, comp, x in slope_defs:
            sc = {"n": np.ones(n_c), "r": r, "x": x, "xx": x * x, "rx": r * x}
            sbag = SumBag(ctx.boot, ctx.dates, sc)
            st = sbag.stat(
                lambda s: (
                    (s["rx"] / s["n"] - (s["r"] / s["n"]) * (s["x"] / s["n"]))
                    / (s["xx"] / s["n"] - (s["x"] / s["n"]) ** 2)
                )
            )
            hs = _hyp(ctx, f"F2|{kind}|{cname}|{comp}", "F2", cname, kind, comp, st, 0.0, n_c)
            var_x = float(np.var(x))
            hs.gain = gain_slope(hs.bound, var_x)
            f2.append(hs)
            ctx.payload[hs.tid] = {"kind": kind, "x": x, "cell": cname, "sd_x": math.sqrt(var_x)}
        if disp_h is None:
            raise ValueError(f"{cname}: no overall slice")
        f2.append(disp_h)
    # order: F2 as generated is per cell (overall, slice biases, slopes, persistence) then dispersion
    all_h = f1 + f2
    apply_bh(f1, BH_Q)
    apply_bh(f2, BH_Q)
    by_tid = {h.tid: h for h in all_h}
    for row in slices:
        h1 = by_tid.get(f"F1|gap|{row['cell']}|{row['key']}")
        h2 = by_tid.get(f"F2|bias|{row['cell']}|{row['key']}")
        row["bh_f1"] = h1.bh if h1 else None
        row["bh_f2"] = h2.bh if h2 else None

    def d_for(h: Hypothesis, conservative: bool) -> np.ndarray:
        pl = ctx.payload[h.tid]
        info = cell_info[pl["cell"]]
        r_ = info["r"]
        val_ = h.bound if conservative else h.estimate
        if pl["kind"] == "bias":
            corr = val_ * pl["mask"].astype(float)
        elif pl["kind"] in ("slope", "persist"):
            corr = val_ * (pl["x"] - pl["x"].mean())
        else:
            rho = val_ if val_ > 0 else 1.0
            return np.log(rho) + info["z"] / 2.0 * (1.0 / rho**2 - 1.0)
        return (r_ - corr) ** 2 - r_**2

    cands = assemble_candidates(f2, d_for, lambda h: cell_info[ctx.payload[h.tid]["cell"]]["mse"])
    sl = shortlist(cands, f2)
    oracle_sigma = {"spread": coefs["oracle"].sigma_margin, "total": coefs["oracle"].sigma_total}
    headline = {mk: headline_rows(ctx, mk, oracle_sigma) for mk in ("spread", "total")}
    comp_rows = []
    for h in f2:
        if h.kind in ("slope", "persist"):
            pl = ctx.payload[h.tid]
            comp_rows.append(
                {
                    "tid": h.tid,
                    "cell": h.cell,
                    "component": h.key,
                    "sd": pl["sd_x"],
                    "slope": [h.estimate, h.low, h.high],
                    "p": h.p,
                    "bh": h.bh,
                    "gain": h.gain,
                }
            )
    val_bias = {
        (r["cell"], r["key"]): r["bias"][0]
        for r in slices
        if r["status"] == "readable" and r["bias"][0] is not None
    }
    # sensitivity: drop the waived slice (K 88 / 107) and recompute the BH decisions
    f1s = [h for h in f1 if h.key not in DATE_WAIVER]
    f2s = [h for h in f2 if h.key not in DATE_WAIVER]
    flags1 = dict(zip((h.tid for h in f1s), bh_reject([h.p for h in f1s], BH_Q), strict=True))
    flags2 = dict(zip((h.tid for h in f2s), bh_reject([h.p for h in f2s], BH_Q), strict=True))
    changed = [t for t, v in {**flags1, **flags2}.items() if by_tid[t].bh != v]
    result: dict[str, Any] = {
        "cohort_n": n_c,
        "val_games": len(val),
        "n_dates": len(boot.dates),
        "boot_draws": draws,
        "boot_seed": seed,
        "bh_q": BH_Q,
        "k_f1": len(f1),
        "k_f2": len(f2),
        "holdout_rows_seen": 0,
        "K_F1": len(f1),
        "K_F2": len(f2),
        "shortlist_mode": sl["mode"],
        "headline": headline,
        "slices": slices,
        "f1": [vars(h) for h in f1],
        "f2": [vars(h) for h in f2],
        "components": comp_rows,
        "pace_eff": pace_eff_rows(ctx),
        "min_hindsight": min_rows(ctx),
        "w_descriptives": w_descriptives(games, cuts, openings or {}, val_bias),
        "cv_statement": cv_statement(cv),
        "candidates": cands,
        "shortlist": {
            "mode": sl["mode"],
            "ranked_mean": [c["id"] for c in sl["ranked_mean"]],
            "ranked_prob": [c["id"] for c in sl["ranked_prob"]],
            "no_support": [c["id"] for c in sl["no_support"]],
            "unranked": [c["id"] for c in sl["unranked"]],
        },
        "sensitivity_without_waived_slice": {
            "k_f1": len(f1s),
            "k_f2": len(f2s),
            "decisions_changed": changed,
        },
        "cuts": {k: list(v) for k, v in cuts.items()},
        "player_coefficients": {v: coefs[v].to_dict() for v in ("avail", "exavail", "oracle") if v in coefs},
        "readable_keys": sorted(
            {r["key"] for r in slices if r["role"] == "slice" and r["status"] == "readable"}
        ),
    }
    cleaned: dict[str, Any] = clean(result)
    return cleaned


# ---------------------------------------------------------------- report: check and renderer

REQUIRED_SECTIONS = (
    "Scope and inclusion rules",
    "Reproduction",
    "Headline accuracy",
    "Where the gap to the close sits (F1)",
    "Components",
    "Fixable error sources (F2)",
    "Ranked shortlist",
    "Forward test specifications",
    "Too small to read",
    "Prior tests of the same ideas",
    "Reading",
    "Deviations",
)
PLACEHOLDER = "TO BE WRITTEN"
BANNED_FRAMING = [
    r"\bCLV\b",
    r"closing[- ]line value",
    r"beat(s|ing)? the (market|close|line)",
    r"\bedge\b",
    r"\blambda\b",
    r"out-?predict",
]
ODDS_TOKEN = r"(?<![\w.])[+-](1\d\d|[2-9]\d\d)(?![\w.])"


def check_report(text: str) -> list[str]:
    """Lint a rendered report: sections, an Inclusion line above every table, wording, odds, placeholders."""
    import re

    failures: list[str] = []
    lines = text.splitlines()
    headings = {ln[3:].strip() for ln in lines if ln.startswith("## ")}
    for name in REQUIRED_SECTIONS:
        if name not in headings:
            failures.append(f"missing section: {name}")
    for i, ln in enumerate(lines):
        starts_table = ln.startswith("|") and (i == 0 or not lines[i - 1].startswith("|"))
        if starts_table and not any("Inclusion:" in x for x in lines[max(0, i - 3) : i]):
            failures.append(f"table at line {i + 1} has no Inclusion line within 3 lines above it")
    for pat in BANNED_FRAMING:
        for m in re.finditer(pat, text, flags=re.IGNORECASE):
            failures.append(
                f"banned framing /{pat}/ at {m.start()}: {text[max(0, m.start() - 30) : m.end() + 30]!r}"
            )
    for m in re.finditer(ODDS_TOKEN, text):
        failures.append(f"odds-like token {m.group(0)!r} at {m.start()}")
    if PLACEHOLDER in text:
        failures.append(f"{PLACEHOLDER} placeholder still present")
    return failures


def fnum(x: Any, d: int = 3, sign: bool = False) -> str:
    if x is None:
        return "n/a"
    return f"{x:+.{d}f}" if sign else f"{x:.{d}f}"


def fci(t: Sequence[Any] | None, d: int = 3, sign: bool = False) -> str:
    if not t or t[0] is None:
        return "n/a"
    return f"{fnum(t[0], d, sign)} [{fnum(t[1], d, sign)}, {fnum(t[2], d, sign)}]"


def md_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


def incl(text: str) -> list[str]:
    return [f"Inclusion: {text}", ""]


def show_tid(tid: str | None) -> str:
    """Test ids contain "|"; show them with ":" so markdown table cells stay intact."""
    return (tid or "none").replace("|", ":")


def _cands(result: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    return {c["id"]: c for c in result["candidates"]}


def _section_scope(r: Mapping[str, Any]) -> list[str]:
    rows = [[d, desc] for d, desc in SLICE_DIMS]
    out = [
        "## Scope and inclusion rules",
        "",
        (
            "Read-only research report. Accuracy is the only frame: the closing line and v9 are reference "
            "forecasters, and the gap to the close is read as accuracy headroom, never as a target to "
            "out-forecast. Nothing here serves, registers, promotes or refits an artifact."
        ),
        "",
        (
            "Exploratory: validation has been read before (v9.1 tuning, G1, availability ablations); nothing "
            "here is confirmatory."
        ),
        "",
        (
            f"- Validation: 2025-11-03 <= ET date < 2026-02-23, regular season, {r['val_games']} games on "
            f"{r['n_dates']} dates; primary cohort C = {r['cohort_n']} games with an availability call. "
            "The locked holdout (ET date >= 2026-02-23) is refused by every loader; "
            f"holdout_rows_seen = {r['holdout_rows_seen']}."
        ),
        (
            "- Train window W = harness rows 2024-01-29 <= date < 2025-11-03 (2,049 games); used only for "
            "cutpoints, the team-persistence prior and train-window descriptives (regular season only)."
        ),
        (
            f"- Intervals: 95% percentile, {r['boot_draws']:,} date-cluster bootstrap draws (seed {r['boot_seed']}), "
            "one shared draw matrix. Residual = actual - model; bias = mean residual."
        ),
        (
            f"- Multiplicity fixed before the run: family F1 (where the gap to the close sits) has K_F1 = {r['k_f1']} "
            f"tests, family F2 (fixable error sources) has K_F2 = {r['k_f2']} tests; Benjamini-Hochberg at "
            f"q = {r['bh_q']:.2f} within each family."
        ),
        (
            "- Readable slice: n >= 100 games and >= 20 distinct dates; otherwise TOO SMALL (shown, never "
            "tested, never ranked). D2/2026-02 (126 games, 16 dates) is kept readable so the pinned K holds; "
            "see Deviations."
        ),
        (
            "- Hindsight quantities (oracle minutes, played-game possessions) are labelled and never enter F1, "
            "F2 or the ranking."
        ),
        (
            "- Slices in D1, D2, D4, D5, D6 and D8 partition C, so their contributions add to the overall gap; "
            "D3 slices overlap and D7 omits its small low slice, so those contributions do not add up."
        ),
        "",
    ]
    out += incl(
        f"cohort C, n = {r['cohort_n']}, 2025-11-03 to 2026-02-22; slice dimensions are ex-ante game attributes"
    )
    out += md_table(["dimension", "definition"], rows)
    out.append("")
    return out


SLICE_DIMS = [
    (
        "D1 season phase",
        "early = fewer than 15 prior regular-season games for either team (same season); else later",
    ),
    ("D2 calendar month", "ET month of the game: 2025-11, 2025-12, 2026-01, 2026-02"),
    (
        "D3 rest",
        (
            "no back-to-back; exactly one back-to-back; a team on 3-in-4 without a back-to-back "
            "(small: home only, away only, both back-to-back)"
        ),
    ),
    (
        "D4 availability shift",
        "absolute gap between the avail and exavail means, per market: < 0.5, 0.5 to < 2.0, >= 2.0 points",
    ),
    ("D5 close spread size", "|close margin|: < 3, 3 to < 7, 7 to < 11, >= 11"),
    ("D6 close favorite", "home or away team favored by the close"),
    ("D7 close total", "terciles from W: low (small), mid, high"),
    ("D8 projected pace", "player-v10 possessions projection, terciles from W: low, mid, high"),
]


def _section_repro(r: Mapping[str, Any]) -> list[str]:
    rep = r.get("reproduction")
    out = ["## Reproduction", ""]
    if not rep:
        out += ["Reproduction payload not attached to this result.", ""]
        return out
    out.append(
        f"`error_diagnosis.py reproduce` rebuilt the pinned cohorts (n = {rep['n762']} and {rep['cohort_n']}) and "
        f"matched every published RMSE (3 decimals) and bias (2 decimals) of outputs/nba/v10_player/G1_PLAYER.md, "
        f"the slice counts and the train-derived cutpoints; ok = {rep['ok']}, mismatches = {len(rep['mismatches'])}."
    )
    out.append("")
    out += incl("pinned validation cohorts n = 762 and n = 759; RMSE and bias = mean(actual - model)")
    rows = [
        [
            k,
            f"{v['pinned'][0]:.3f} / {v['pinned'][1]:+.2f}",
            f"{v['computed'][0]:.3f} / {v['computed'][1]:+.2f}",
        ]
        for k, v in rep["targets"].items()
    ]
    out += md_table(["cohort / model / market", "pinned RMSE / bias", "computed RMSE / bias"], rows)
    out += [""]
    out += incl(
        "train window W (2,049 games), close total and projected possessions, lower-inclusive terciles"
    )
    out += md_table(
        ["cutpoint", "low / mid", "mid / high"],
        [[k, fnum(v[0]), fnum(v[1])] for k, v in rep["cutpoints"].items()],
    )
    out.append("")
    return out


def _section_headline(r: Mapping[str, Any]) -> list[str]:
    out = ["## Headline accuracy", ""]
    for market in ("spread", "total"):
        rows_ = r["headline"][market]
        out += incl(
            f"cohort C, n = {r['cohort_n']}, {market} market; oracle is a hindsight bound (actual minutes)"
        )
        if market == "spread":
            hdr = [
                "model",
                "RMSE [CI]",
                "MAE [CI]",
                "bias [CI]",
                "winner-correct",
                "Brier",
                "log loss",
                "calibration in the large [CI]",
                "calibration slope (point)",
                "Gaussian log score",
                "MSE diff vs close [CI]",
                "MSE diff vs v9 [CI]",
                "Brier diff vs close [CI]",
            ]
            body = [
                [
                    x["model"] + (" (hindsight)" if x["model"] == "oracle" else ""),
                    fci(x["rmse"]),
                    fci(x["mae"]),
                    fci(x["bias"], 2, True),
                    fnum(x["winner_correct"][0]),
                    fnum(x["brier"][0], 4),
                    fnum(x["log_loss"][0], 4),
                    fci(x["calib_in_large"], 3, True),
                    fnum(x["calib_slope_point"], 2),
                    fnum(x["log_score"][0], 3),
                    fci(x["dmse_vs_close"], 2, True),
                    fci(x["dmse_vs_v9"], 2, True),
                    fci(x["dbrier_vs_close"], 4, True),
                ]
                for x in rows_
            ]
        else:
            hdr = [
                "model",
                "RMSE [CI]",
                "MAE [CI]",
                "bias [CI]",
                "Gaussian log score",
                "MSE diff vs close [CI]",
                "MSE diff vs v9 [CI]",
            ]
            body = [
                [
                    x["model"] + (" (hindsight)" if x["model"] == "oracle" else ""),
                    fci(x["rmse"]),
                    fci(x["mae"]),
                    fci(x["bias"], 2, True),
                    fnum(x["log_score"][0], 3),
                    fci(x["dmse_vs_close"], 1, True),
                    fci(x["dmse_vs_v9"], 1, True),
                ]
                for x in rows_
            ]
        out += md_table(hdr, body)
        out.append("")
    out += incl(f"cohort C, n = {r['cohort_n']}, spread market, P(home win); five fixed bins")
    rel = []
    for x in r["headline"]["spread"]:
        for b in x["reliability"]:
            rel.append([x["model"], b["bin"], b["n"], fnum(b["mean_p"]), fnum(b["observed"])])
    out += md_table(["model", "bin of P(home win)", "n", "mean P", "observed rate"], rel)
    out.append("")
    return out


def _slice_row(x: Mapping[str, Any]) -> list[Any]:
    note = f" ({x['note']})" if x.get("note") else ""
    return [
        x["key"] + note,
        x["n"],
        x["dates"],
        fci(x["rmse"]),
        fnum(x["close_rmse"][0]),
        fnum(x["v9_rmse"][0]),
        fci(x["bias"], 2, True),
        fci(x["gap"], 2, True),
        fci(x["contrib"], 3, True),
        fnum(x["rms_over_sigma"][0], 3),
        fnum(x.get("p_gap"), 4),
        "yes" if x.get("bh_f1") else "no",
    ]


def _section_f1(r: Mapping[str, Any]) -> list[str]:
    out = [
        "## Where the gap to the close sits (F1)",
        "",
        (
            "Each table is ordered by the lower 95% bound of the slice's contribution to the model's MSE gap to "
            "the close (sum of the squared-error difference over the slice's games, divided by all C games). "
            "The F1 test per slice is the mean squared-error difference inside the slice against 0."
        ),
        "",
    ]
    surv = [h for h in r["f1"] if h["bh"]]
    out.append(f"F1 tests surviving Benjamini-Hochberg: {len(surv)} of {r['k_f1']}.")
    out.append("")
    for model, market in CELLS:
        cname = f"{model}_{market}"
        rows_ = [
            x
            for x in r["slices"]
            if x["cell"] == cname and x["role"] == "slice" and x["status"] == "readable"
        ]
        ov = next(x for x in r["slices"] if x["cell"] == cname and x["key"] == "overall")
        rows_.sort(key=lambda x: -(x["contrib"][1] if x["contrib"][1] is not None else -1e9))
        out += incl(f"{cname}, cohort C, n = {r['cohort_n']}; readable slices only; reference: close and v9")
        out += md_table(
            [
                "slice",
                "n",
                "dates",
                "model RMSE [CI]",
                "close RMSE",
                "v9 RMSE",
                "bias [CI]",
                "MSE gap to close [CI]",
                "contribution [CI]",
                "RMS / served sigma",
                "p (gap)",
                "BH survivor",
            ],
            [_slice_row(ov), *[_slice_row(x) for x in rows_]],
        )
        out.append("")
    return out


def _section_components(r: Mapping[str, Any]) -> list[str]:
    out = ["## Components", ""]
    coefs = r["player_coefficients"]
    out += incl("player-v10 avail artifact (945d35a7...), OLS on train rows only")
    cf = coefs["avail"]
    out += md_table(
        ["term", "coefficient"],
        [[f"margin {k}", fnum(v, 3)] for k, v in cf["margin"].items()]
        + [[f"total {k}", fnum(v, 3)] for k, v in cf["total"].items()]
        + [["sigma margin", fnum(cf["sigma_margin"])], ["sigma total", fnum(cf["sigma_total"])]],
    )
    out.append("")
    out += incl(f"cohort C, n = {r['cohort_n']}; residual slope on the centred component; F2 tests")
    out += md_table(
        [
            "cell",
            "component",
            "SD of component",
            "residual slope [CI]",
            "p",
            "BH survivor",
            "conservative gain (MSE)",
        ],
        [
            [
                c["cell"],
                c["component"],
                fnum(c["sd"], 2),
                fci(c["slope"], 3, True),
                fnum(c["p"], 4),
                "yes" if c["bh"] else "no",
                fnum(c["gain"], 4),
            ]
            for c in r["components"]
        ],
    )
    out += [
        "",
        (
            "Home court enters as the margin intercept (level); its error shows in the overall and D6 biases. "
            "AV is the avail minus exavail adjustment, REST the rest terms, BASE the total baseline "
            "(possessions times league efficiency) and TEAM the team efficiency sums."
        ),
        "",
    ]
    out += incl(
        f"player-v10 avail total, cohort C, n = {r['cohort_n']}; hindsight identity using played possessions"
    )
    out += md_table(
        [
            "group",
            "n",
            "pace part, mean [CI]",
            "efficiency part, mean [CI]",
            "pace share of MSE [CI]",
            "efficiency share of MSE [CI]",
        ],
        [
            [
                x["key"],
                x["n"],
                fci(x["pace_mean"], 2, True),
                fci(x["eff_mean"], 2, True),
                fci(x["pace_share"], 3, True),
                fci(x["eff_share"], 3, True),
            ]
            for x in r["pace_eff"]
        ],
    )
    out += [
        "",
        (
            "The identity (pace part + efficiency part = actual - predicted) is exact per game. It is not applied "
            "to v9.1, whose possession estimate is on its own league-pace scale."
        ),
        "",
    ]
    out += incl(
        f"player-v10 avail spread, cohort C, n = {r['cohort_n']}; MIN is a HINDSIGHT bound (actual minutes of the priced game, leaks outcome)"
    )
    out += md_table(
        ["D5 slice", "n", "R^2 of residual on MIN", "RMSE avail", "RMSE oracle (hindsight)"],
        [
            [x["key"], x["n"], fnum(x["r2_on_min"], 4), fnum(x["rmse_avail"]), fnum(x["rmse_oracle"])]
            for x in r["min_hindsight"]
        ],
    )
    out.append("")
    cv = r.get("cv_statement")
    if cv:
        out += [
            (
                "Rating prior versus ridge (C10), quoted from the train walk-forward CV table, not estimated on "
                f"validation (metric: {cv['metric']}, n = {cv['n']}): margin RMSE {cv['margin_rmse_ridge30']:.3f} with "
                f"ridge 30 versus {cv['margin_rmse_prior_only']:.3f} prior only (half-life {cv['margin_half_life']:.0f} "
                f"days); efficiency RMSE {cv['eff_rmse_ridge30']:.3f} versus {cv['eff_rmse_prior_only']:.3f} "
                f"(half-life {cv['total_half_life']:.0f} days)."
            ),
            "",
        ]
    return out


def _section_f2(r: Mapping[str, Any]) -> list[str]:
    out = [
        "## Fixable error sources (F2)",
        "",
        (
            f"K_F2 = {r['k_f2']} tests: slice biases, overall biases, component slopes, team-persistence slopes "
            "and dispersion ratios (null 1). Conservative gain is the MSE (or Gaussian log score for dispersion) "
            "recovered by a correction set at the 95% CI bound nearest the null; 0 when the CI includes the null."
        ),
        "",
    ]
    surv = [h for h in r["f2"] if h["bh"]]
    out.append(f"F2 tests surviving Benjamini-Hochberg at q = {r['bh_q']:.2f}: {len(surv)} of {r['k_f2']}.")
    sens = r["sensitivity_without_waived_slice"]
    out.append(
        f"Sensitivity without the waived D2/2026-02 slice (K_F1 = {sens['k_f1']}, K_F2 = {sens['k_f2']}): "
        f"{len(sens['decisions_changed'])} BH decisions change."
        + (f" Changed: {', '.join(sens['decisions_changed'])}." if sens["decisions_changed"] else "")
    )
    out.append("")
    out += incl(
        f"cohort C, n = {r['cohort_n']}; all {r['k_f2']} F2 tests in generation order; bootstrap p two-sided"
    )
    out += md_table(
        ["test", "estimate [CI]", "null", "p", "BH survivor", "conservative gain"],
        [
            [
                show_tid(h["tid"]),
                fci([h["estimate"], h["low"], h["high"]], 3, True),
                h["null"],
                fnum(h["p"], 4),
                "yes" if h["bh"] else "no",
                fnum(h["gain"], 5),
            ]
            for h in r["f2"]
        ],
    )
    out.append("")
    return out


def _cand_row(c: Mapping[str, Any]) -> list[Any]:
    return [
        c["id"],
        c["name"],
        show_tid(c["sizing_test"]),
        c["sizing_basis"],
        fnum(c["gain"], 5),
        fnum(c["d_rmse"], 4) if c["d_rmse"] is not None else "n/a",
        c["n_min"] if c["n_min"] is not None else "n/a",
        c["n_min_label"] or "powered",
        ", ".join(c["shared_v91"]) or "none",
    ]


CAND_HDR = [
    "id",
    "candidate",
    "test used for sizing",
    "sizing basis",
    "conservative gain",
    "dRMSE",
    "forward n_min",
    "n_min note",
    "shared with v9.1",
]


def _section_shortlist(r: Mapping[str, Any]) -> list[str]:
    cs = _cands(r)
    sl = r["shortlist"]
    out = ["## Ranked shortlist", ""]
    if sl["mode"] == "ranked":
        out.append(
            "At least one F2 test survives the multiplicity correction. Mean-type candidates (C1-C7) with a "
            "surviving test are ranked by dRMSE (RMSE on C minus the RMSE after the conservative correction), "
            "ties by smaller forward n_min; dispersion (C8) is ranked in its own probability-layer table."
        )
        survivors = [Hypothesis(**h) for h in r["f2"] if h["bh"]]
        out.append("")
        out.append(
            "Surviving F2 tests: "
            + "; ".join(
                f"{show_tid(h.tid)} (maps to {candidate_of(h) or 'no player-v10 candidate'})"
                for h in survivors
            )
            + "."
        )
        if not any(candidate_of(h) for h in survivors):
            out.append(
                "None of them belongs to a player-v10 candidate, so the ranked tables below are empty: the "
                "mode is ranked by the pinned rule (any F2 test survives), but no player-v10 correction has "
                "surviving evidence."
            )
        out.append("")
        out += incl(
            "player-v10 avail on cohort C; BH-surviving F2 tests only; gain from the CI bound nearest the null"
        )
        out += (
            md_table(CAND_HDR, [_cand_row(cs[i]) for i in sl["ranked_mean"]])
            if sl["ranked_mean"]
            else ["(no mean-type candidate has a surviving test)"]
        )
        out.append("")
        out += incl("player-v10 avail on cohort C; probability layer, gain in Gaussian log-score units")
        out += (
            md_table(CAND_HDR, [_cand_row(cs[i]) for i in sl["ranked_prob"]])
            if sl["ranked_prob"]
            else ["(the dispersion candidate has no surviving test)"]
        )
        out.append("")
        out += incl("candidates with no BH-surviving supporting test: listed in catalogue order, not ranked")
        out += md_table(CAND_HDR, [_cand_row(cs[i]) for i in sl["no_support"]])
    else:
        out.append(
            "No candidate survives the multiplicity correction. The candidates are listed unranked in "
            "catalogue-id order with their forward n_min; every row carries the label "
            '"no CI-surviving evidence".'
        )
        out.append("")
        out += incl(
            "player-v10 avail on cohort C; no F2 test survives BH; n_min uses the point estimate of the smallest-p test"
        )
        out += md_table(
            [*CAND_HDR, "evidence"],
            [[*_cand_row(cs[i]), "no CI-surviving evidence"] for i in sl["unranked"]],
        )
    out += [
        "",
        (
            "C9 (minutes projection, hindsight bound only) and C10 (rating prior versus ridge, train CV only) "
            "are never ranked; their forward size is fixed a priori at one regular season (1,230 games)."
        ),
        "",
    ]
    return out


def _section_specs(r: Mapping[str, Any]) -> list[str]:
    out = [
        "## Forward test specifications",
        "",
        (
            "Fixed now, to be pre-registered at a future freeze commit. Each candidate is a new research version "
            "id on top of the committed nba-player-v10 artifact; nothing is implemented or registered here."
        ),
        "",
    ]
    out += incl(
        "all ten candidates; n_min = max(300, ceil(((1.959964 + 0.841621) * SD / g)^2)) from the paired loss difference on cohort C"
    )
    out += md_table(
        ["id", "version id", "shadow feature constant", "n_min", "note"],
        [
            [
                c["id"],
                c["forward_spec"]["version_id"],
                c["forward_spec"]["shadow_feature_constant"],
                c["n_min"] if c["n_min"] is not None else "n/a",
                c["n_min_label"] or "powered",
            ]
            for c in r["candidates"]
        ],
    )
    out.append("")
    for c in r["candidates"]:
        s = c["forward_spec"]
        out += [
            f"### {c['id']} {c['name']} ({s['version_id']})",
            "",
            f"- Base artifact sha256: {s['base_artifact_sha256']}",
            f"- Data source: {s['data_source']}",
            f"- Fitting rule: {s['fitting_rule']}",
            f"- Metric: {s['metric']}",
            f"- Cohort: {s['cohort']}",
            f"- Minimum n: {s['n_min'] if s['n_min'] is not None else 'n/a'} ({s['n_min_label'] or 'powered'})",
            f"- Pass rule: {s['pass_rule']}",
            f"- Non-interference: {s['non_interference']}",
            f"- Prior tests: {c['prior_tests']}",
            "",
        ]
    return out


def _section_small(r: Mapping[str, Any]) -> list[str]:
    out = [
        "## Too small to read",
        "",
        (
            "Slices under 100 games or 20 dates, the 30 per-team rows, and train-only rows. They are shown with "
            "their sizes and intervals and are never tested or ranked."
        ),
        "",
    ]
    small = [x for x in r["slices"] if x["status"] == "TOO SMALL" and x["role"] == "slice"]
    out += incl(f"cohort C, n = {r['cohort_n']}; slices below the readable rule")
    out += md_table(
        ["cell", "slice", "n", "dates", "RMSE [CI]", "bias [CI]"],
        [[x["cell"], x["key"], x["n"], x["dates"], fci(x["rmse"]), fci(x["bias"], 2, True)] for x in small],
    )
    out.append("")
    teams = [x for x in r["slices"] if x["role"] == "team"]
    out += incl(
        f"cohort C; {len(teams) // 4} teams x 4 cells, games involving the team; full rows in slices.csv"
    )
    rows = []
    for cell in sorted({x["cell"] for x in teams}):
        tt = [x for x in teams if x["cell"] == cell and x["bias"][0] is not None]
        lo = min(tt, key=lambda x: x["bias"][0])
        hi = max(tt, key=lambda x: x["bias"][0])
        rows.append(
            [
                cell,
                len(tt),
                f"{lo['key']} {fnum(lo['bias'][0], 2, True)} (n {lo['n']})",
                f"{hi['key']} {fnum(hi['bias'][0], 2, True)} (n {hi['n']})",
            ]
        )
    out += md_table(["cell", "teams", "lowest team bias", "highest team bias"], rows)
    out.append("")
    wd = r.get("w_descriptives") or []
    if wd:
        out += incl(
            "train window W, regular season only; IN-SAMPLE for player-v10 (its coefficients were fit on these rows); display only, no test"
        )
        out += md_table(
            ["cell", "slice", "n", "train bias", "validation bias", "sign agrees"],
            [
                [
                    x["cell"],
                    x["key"],
                    x["n"],
                    fnum(x["w_bias"], 2, True),
                    fnum(x["val_bias"], 2, True),
                    "n/a" if x["sign_agrees"] is None else ("yes" if x["sign_agrees"] else "no"),
                ]
                for x in wd
            ],
        )
        out.append("")
    out += incl("cohort C; outcome-conditioned, descriptive only, never ranked (the split uses the result)")
    out += md_table(
        ["cell", "group", "n", "RMSE [CI]", "bias [CI]"],
        [
            [x["cell"], x["key"], x["n"], fci(x["rmse"]), fci(x["bias"], 2, True)]
            for x in r["slices"]
            if x["role"] == "descriptive"
        ],
    )
    out.append("")
    return out


def _section_prior(r: Mapping[str, Any]) -> list[str]:
    out = ["## Prior tests of the same ideas", ""]
    out += incl(
        "outputs/nba/nba_improvement_phase1_261127.md, rows by ID; those ran on the lab's B0 model against v9, not on player-v10"
    )
    out += md_table(
        ["candidate", "prior row IDs and outcome"], [[c["id"], c["prior_tests"]] for c in r["candidates"]]
    )
    out += ["", PLACEHOLDER, ""]
    return out


def render_report(r: Mapping[str, Any]) -> str:
    parts: list[list[str]] = [
        ["# NBA player-v10 and v9.1 error diagnosis (validation 2025-11-03 to 2026-02-22)", ""],
        _section_scope(r),
        _section_repro(r),
        _section_headline(r),
        _section_f1(r),
        _section_components(r),
        _section_f2(r),
        _section_shortlist(r),
        _section_specs(r),
        _section_small(r),
        _section_prior(r),
        ["## Reading", "", PLACEHOLDER, ""],
        ["## Deviations", "", PLACEHOLDER, ""],
    ]
    return "\n".join(line for part in parts for line in part).rstrip() + "\n"


def _write_reproduction(loaded: Loaded, rep: Reproduction, out_dir: Path) -> dict[str, Any]:
    n_rows = write_game_rows(out_dir / "game_rows.csv", loaded.games, loaded.cuts)
    payload = {
        "ok": rep.ok,
        "mismatches": rep.mismatches,
        "holdout_rows_seen": loaded.ledger.seen,
        "holdout_rows_skipped_at_read": loaded.ledger.skipped,
        **rep.payload,
        "game_rows_written": n_rows,
        "input_sha256": loaded.input_sha256,
        "artifact_hash": PLAYER_ARTIFACT_HASH,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "reproduction.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return payload


def cmd_reproduce(data_root: Path, out_dir: Path = OUT_DIR) -> int:
    loaded = load_all(data_root)
    rep = reproduce_numbers(loaded.games, loaded.cuts, loaded.oracle)
    payload = _write_reproduction(loaded, rep, out_dir)
    if rep.ok and loaded.ledger.seen == 0:
        print(
            f"reproduce OK: n762={payload['n762']} cohort_n={payload['cohort_n']} "
            f"rows={payload['game_rows_written']}"
        )
        return 0
    print("reproduce FAILED:\n  " + "\n  ".join(rep.mismatches), file=sys.stderr)
    return 1


def assert_pins(result: Mapping[str, Any]) -> None:
    """Fail closed when the analysis does not have the pinned shape (K, readable set, cohort)."""
    if result["k_f1"] != K_F1 or result["k_f2"] != K_F2:
        raise ValueError(f"K mismatch: F1 {result['k_f1']} / F2 {result['k_f2']} vs {K_F1} / {K_F2}")
    if result["readable_keys"] != sorted(PINNED_READABLE):
        raise ValueError(f"readable slice set differs from the pinned 23: {result['readable_keys']}")
    if result["cohort_n"] != 759 or result["holdout_rows_seen"] != 0:
        raise ValueError("cohort size or holdout count differs from the pinned values")


SLICE_CSV_FIELDS = [
    "cell",
    "slice",
    "role",
    "status",
    "n",
    "dates",
    "model_rmse",
    "model_rmse_low",
    "model_rmse_high",
    "model_mae",
    "model_mae_low",
    "model_mae_high",
    "model_bias",
    "model_bias_low",
    "model_bias_high",
    "close_rmse",
    "close_mae",
    "close_bias",
    "v9_rmse",
    "v9_bias",
    "gap",
    "gap_low",
    "gap_high",
    "contribution",
    "contribution_low",
    "contribution_high",
    "rms_over_sigma",
    "train_window_bias",
    "p_bias",
    "p_gap",
    "bh_f1",
    "bh_f2",
    "note",
]


def write_slices_csv(path: Path, result: Mapping[str, Any]) -> None:
    wb = {(x["cell"], x["key"]): x["w_bias"] for x in result.get("w_descriptives") or []}

    def tri(v: Sequence[Any] | None) -> list[Any]:
        return list(v) if v else [None, None, None]

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(SLICE_CSV_FIELDS)
        for x in result["slices"]:
            writer.writerow(
                [
                    x["cell"],
                    x["key"],
                    x["role"],
                    x["status"],
                    x["n"],
                    x["dates"],
                    *tri(x["rmse"]),
                    *tri(x["mae"]),
                    *tri(x["bias"]),
                    x["close_rmse"][0],
                    x["close_mae"][0],
                    x["close_bias"][0],
                    x["v9_rmse"][0],
                    x["v9_bias"][0],
                    *tri(x["gap"]),
                    *tri(x["contrib"]),
                    x["rms_over_sigma"][0],
                    wb.get((x["cell"], x["key"])),
                    x.get("p_bias"),
                    x.get("p_gap"),
                    x.get("bh_f1"),
                    x.get("bh_f2"),
                    x.get("note", ""),
                ]
            )


def cmd_run(data_root: Path, out_dir: Path = OUT_DIR) -> int:
    loaded = load_all(data_root)
    rep = reproduce_numbers(loaded.games, loaded.cuts, loaded.oracle)
    payload = _write_reproduction(loaded, rep, out_dir)
    if not rep.ok or loaded.ledger.seen != 0:
        print("reproduce FAILED, stopping:\n  " + "\n  ".join(rep.mismatches), file=sys.stderr)
        return 1
    result = analyze(
        loaded.games,
        loaded.cuts,
        loaded.coefs,
        loaded.sigmas,
        cv=loaded.cv,
        openings=loaded.openings,
    )
    assert_pins(result)
    end_hashes = hash_inputs(loaded.paths)
    result["reproduction"] = payload
    result["holdout_rows_seen"] = loaded.ledger.seen
    result["input_sha256_start"] = loaded.input_sha256
    result["input_sha256_end"] = end_hashes
    result["inputs_unchanged"] = end_hashes == loaded.input_sha256
    result["artifact_hash"] = PLAYER_ARTIFACT_HASH
    result = clean(result)
    write_slices_csv(out_dir / "slices.csv", result)
    (out_dir / "result.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (out_dir / "ERROR_DIAGNOSIS.md").write_text(render_report(result), encoding="utf-8")
    print(
        f"run OK: K_F1={result['K_F1']} K_F2={result['K_F2']} shortlist={result['shortlist_mode']} "
        f"inputs_unchanged={result['inputs_unchanged']}"
    )
    return 0


def cmd_check(out_dir: Path = OUT_DIR) -> int:
    failures = check_report((out_dir / "ERROR_DIAGNOSIS.md").read_text(encoding="utf-8"))
    if failures:
        print("check FAILED:\n  " + "\n  ".join(failures), file=sys.stderr)
        return 1
    print("check OK")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("reproduce")
    sub.add_parser("run")
    sub.add_parser("check")
    args = parser.parse_args(argv)
    if args.command == "reproduce":
        return cmd_reproduce(args.data_root)
    if args.command == "run":
        return cmd_run(args.data_root)
    return cmd_check()


if __name__ == "__main__":
    sys.exit(main())
