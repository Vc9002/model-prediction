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
from pathlib import Path
from typing import Any

import numpy as np

from model_prediction.models.nba_player_v10 import PlayerV10Coefficients, fit, predict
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
            if f["poss_hat"] > 0:
                pred = pa[1]
                g["PACE_ERR"] = (g["actual_poss"] - g["poss_hat"]) * pred / g["poss_hat"]
                g["EFF_ERR"] = g["actual_poss"] * (g["y_t"] / g["actual_poss"] - pred / g["poss_hat"])
        games.append(g)
    return games


def column(games: Sequence[Mapping[str, Any]], key: str) -> np.ndarray:
    return np.array([g[key] for g in games], dtype=float)


# ---------------------------------------------------------------- slices


def is_readable(n: int, n_dates: int) -> bool:
    return n >= MIN_SLICE_GAMES and n_dates >= MIN_SLICE_DATES


def slice_masks(
    t: Mapping[str, np.ndarray], cuts: Mapping[str, tuple[float, float]], market: str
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
        out[f"D2/{label}"] = month == code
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
    ledger.seen = 0
    return Loaded(games, cuts, coefs, oracle, sigmas, feats, ledger, hashes)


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


def cmd_reproduce(data_root: Path, out_dir: Path = OUT_DIR) -> int:
    loaded = load_all(data_root)
    rep = reproduce_numbers(loaded.games, loaded.cuts, loaded.oracle)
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
    if rep.ok and loaded.ledger.seen == 0:
        print(f"reproduce OK: n762={payload['n762']} cohort_n={payload['cohort_n']} rows={n_rows}")
        return 0
    print("reproduce FAILED:\n  " + "\n  ".join(rep.mismatches), file=sys.stderr)
    return 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("reproduce")
    args = parser.parse_args(argv)
    if args.command == "reproduce":
        return cmd_reproduce(args.data_root)
    return 2


if __name__ == "__main__":
    sys.exit(main())
