"""Pure helpers for the NCAAB feature lab (quick 261127-2zu, research only, outcome-free).

Everything here is a pure function over arrays or records, so the synthetic tests in
``tests/research/test_ncaab_feature_lab_261127.py`` pin the math without touching real data.

Point-in-time contract: a feature for a game on Eastern day ``D`` uses only games whose Eastern day is
strictly before ``D`` (``history_end``), so a same-day earlier tip is excluded.

Lock contract (protocol 261120 seal plus the operator rule of 2026-11-27, "no tests on settled 2026-27
games"): a record whose season year is >= 2027 or whose Eastern day is >= 2026-07-01 is dropped on those two
fields alone, before any other field is read (``is_locked``).
"""

from __future__ import annotations

import bisect
import hashlib
import json
import math
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np

EASTERN = ZoneInfo("America/New_York")
LOCK_SEASON_MIN = 2027
LOCK_DATE_MIN = "2026-07-01"
FT_WEIGHT = 0.44
EARTH_RADIUS_KM = 6371.0088
MU_LAMBDA = 1e-6  # league-mean terms are effectively unpenalised
HCA_LAMBDA = 20.0  # venue term shrunk toward the prior-season value

# Library rows must never carry a target-game outcome. Any column whose name contains one of these tokens is
# refused by ``assert_outcome_free`` (Task 2 joins outcomes by event id inside its own guarded stage).
OUTCOME_TOKENS = ("score", "result", "winner", "margin_actual", "total_actual", "covered", "_won", "graded")
OUTCOME_EXACT = frozenset({"margin", "total", "home_win", "points_home", "points_away", "resid", "residual"})


# ------------------------------------------------------------------------------------------- identity / time
def et_day(start_utc: str) -> str:
    """Eastern calendar day of an ISO UTC timestamp (``Z`` or offset form)."""
    dt = datetime.fromisoformat(start_utc)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(EASTERN).date().isoformat()


def is_locked(season_year: int | None, game_date: str | None) -> bool:
    """True for the sealed 2026-27 window: season >= 2027 or Eastern day >= 2026-07-01."""
    if season_year is not None and int(season_year) >= LOCK_SEASON_MIN:
        return True
    return game_date is not None and str(game_date)[:10] >= LOCK_DATE_MIN


def history_end(sorted_days: Sequence[str], day: str) -> int:
    """Index one past the last history item strictly before ``day`` (same-day games excluded)."""
    return bisect.bisect_left(list(sorted_days), day)


def assert_outcome_free(columns: Iterable[str]) -> None:
    bad = [c for c in columns if c in OUTCOME_EXACT or any(tok in c.lower() for tok in OUTCOME_TOKENS)]
    if bad:
        raise ValueError(f"library carries outcome-like columns: {sorted(bad)}")


# ------------------------------------------------------------------------------------------- hashing
def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def canonical_sha256(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def sha256_file(path: Any) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------- box math
def team_possessions(fga: float, orb: float, tov: float, fta: float) -> float:
    return fga - orb + tov + FT_WEIGHT * fta


def game_possessions(home: dict[str, float], away: dict[str, float]) -> float:
    """Average of both sides' FGA - ORB + TOV + 0.44 FTA."""
    est = [team_possessions(s["fga"], s["orb"], s["tov"], s["fta"]) for s in (home, away)]
    return 0.5 * (est[0] + est[1])


def eb_rate(made: float, att: float, prior_p: float, m: float) -> float:
    """Empirical-Bayes beta shrink of a rate toward ``prior_p`` with prior strength ``m`` attempts."""
    return (made + m * prior_p) / (att + m)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(a)))


def tz_offset_hours(lon: float) -> int:
    """Nominal time zone from longitude (15 degrees per hour); an approximation, not a tz database lookup."""
    return round(lon / 15.0)


def bucket_index(value: float, cuts: Sequence[float]) -> int:
    """Index of the half-open bucket ``[cuts[i-1], cuts[i])``; ``len(cuts)`` for the top bucket."""
    return int(bisect.bisect_right(list(cuts), value))


def ewma_last(values: Sequence[float], half_life: float) -> float:
    """Exponentially weighted mean, newest last, weight 0.5 ** (age / half_life)."""
    v = np.asarray(values, dtype=float)
    age = np.arange(len(v))[::-1]
    w = 0.5 ** (age / half_life)
    return float(np.sum(w * v) / np.sum(w))


# ------------------------------------------------------------------------------------------- ridge systems
def sparse_normal_equations(
    cols: np.ndarray, vals: np.ndarray, w: np.ndarray, Y: np.ndarray, m: int
) -> tuple[np.ndarray, np.ndarray]:
    """``X^T W X`` and ``X^T W Y`` for a design given as per-row (column index, value) pairs.

    ``cols``/``vals`` are (obs, p) with a handful of non-zeros per row, so accumulation by index is far
    cheaper than a dense product over a (obs, m) matrix.
    """
    G = np.zeros((m, m))
    B = np.zeros((m, Y.shape[1]))
    for j in range(cols.shape[1]):
        wv = w * vals[:, j]
        np.add.at(B, cols[:, j], wv[:, None] * Y)
        for k in range(cols.shape[1]):
            np.add.at(G, (cols[:, j], cols[:, k]), wv * vals[:, k])
    return G, B


def side_normal_equations(
    off_idx: np.ndarray, def_idx: np.ndarray, venue_sign: np.ndarray, w: np.ndarray, Y: np.ndarray, n: int
) -> tuple[np.ndarray, np.ndarray]:
    """Weighted normal equations of ``y = mu + O[off] - D[def] + venue_sign * h`` for several stats at once.

    Unknowns are O[0:n], D[n:2n], h (2n) and mu (2n+1). ``Y`` is (obs, k); every stat shares the design, so
    one factorisation serves all columns. ``venue_sign`` is +0.5 for the home side, -0.5 for the away side and
    0 on a neutral floor (the home edge counted once per game across the two sides).
    """
    k = len(off_idx)
    cols = np.stack([off_idx, n + def_idx, np.full(k, 2 * n), np.full(k, 2 * n + 1)], 1).astype(int)
    vals = np.stack([np.ones(k), -np.ones(k), np.asarray(venue_sign, dtype=float), np.ones(k)], 1)
    return sparse_normal_equations(
        cols, vals, np.asarray(w, dtype=float), np.asarray(Y, dtype=float), 2 * n + 2
    )


def solve_side_ridge(
    G: np.ndarray, B: np.ndarray, n: int, lam: float, h0: np.ndarray, mu0: np.ndarray
) -> np.ndarray:
    """Ridge solution (m, k): O and D shrunk to 0 with ``lam``, h toward ``h0`` (HCA_LAMBDA), mu ~free."""
    reg = np.concatenate([np.full(2 * n, lam), [HCA_LAMBDA, MU_LAMBDA]])
    k = B.shape[1]
    target = np.zeros((2 * n + 2, k))
    target[2 * n] = h0
    target[2 * n + 1] = mu0
    return np.linalg.solve(G + np.diag(reg), B + reg[:, None] * target)


def margin_design(
    home_idx: np.ndarray, away_idx: np.ndarray, venue: np.ndarray, n: int
) -> tuple[np.ndarray, np.ndarray]:
    """(cols, vals) of ``margin = R[home] - R[away] + venue * h`` (unknowns R[0:n], h)."""
    k = len(home_idx)
    cols = np.stack([home_idx, away_idx, np.full(k, n)], 1).astype(int)
    vals = np.stack([np.ones(k), -np.ones(k), np.asarray(venue, dtype=float)], 1)
    return cols, vals


def design_predict(cols: np.ndarray, vals: np.ndarray, beta: np.ndarray) -> np.ndarray:
    return np.sum(vals * beta[cols], axis=1)


def solve_margin_ridge(
    design: tuple[np.ndarray, np.ndarray], Y: np.ndarray, w: np.ndarray, n: int, lam: float, h0: float
) -> np.ndarray:
    """Weighted ridge of margins (several targets as columns); ratings shrunk to 0, h toward ``h0``."""
    cols, vals = design
    G, B = sparse_normal_equations(cols, vals, np.asarray(w, dtype=float), np.asarray(Y, dtype=float), n + 1)
    reg = np.concatenate([np.full(n, lam), [HCA_LAMBDA]])
    target = np.zeros(n + 1)
    target[n] = h0
    return np.linalg.solve(G + np.diag(reg), B + (reg * target)[:, None])


def solve_margin_huber(
    design: tuple[np.ndarray, np.ndarray],
    y: np.ndarray,
    w: np.ndarray,
    n: int,
    lam: float,
    h0: float,
    delta: float,
    iters: int = 5,
) -> np.ndarray:
    """Huber-loss rating by iteratively reweighted ridge, started from the squared-loss solution."""
    cols, vals = design
    beta = solve_margin_ridge(design, y[:, None], w, n, lam, h0)[:, 0]
    for _ in range(iters):
        r = np.abs(y - design_predict(cols, vals, beta))
        hw = np.where(r <= delta, 1.0, delta / np.maximum(r, 1e-12))
        beta = solve_margin_ridge(design, y[:, None], w * hw, n, lam, h0)[:, 0]
    return beta


def tempo_ridge(
    home_idx: np.ndarray,
    away_idx: np.ndarray,
    poss: np.ndarray,
    w: np.ndarray,
    n: int,
    lam: float,
    mu0: float,
) -> np.ndarray:
    """``poss = muT + T[home] + T[away]``; T shrunk to 0, muT ~free. Returns T[0:n] and muT."""
    k = len(home_idx)
    cols = np.stack([home_idx, away_idx, np.full(k, n)], 1).astype(int)
    vals = np.ones((k, 3))
    G, B = sparse_normal_equations(
        cols, vals, np.asarray(w, dtype=float), np.asarray(poss, float)[:, None], n + 1
    )
    reg = np.concatenate([np.full(n, lam), [MU_LAMBDA]])
    target = np.zeros(n + 1)
    target[n] = mu0
    return np.linalg.solve(G + np.diag(reg), B[:, 0] + reg * target)


def half_life_weights(team_games_after: np.ndarray, half_life: float | None) -> np.ndarray:
    """Game weight 0.5 ** (age / half_life); age = mean over both teams of their later games. None = flat."""
    if half_life is None:
        return np.ones(len(team_games_after))
    return 0.5 ** (np.asarray(team_games_after, dtype=float) / half_life)


# ------------------------------------------------------------------------------------------- splits
def complete_date_split(
    dates: Iterable[str], train_fraction: float = 0.60, validation_fraction: float = 0.20
):
    """Boundaries of a 60/20/20 split on complete dates (``validation.chronological_split`` semantics).

    Returns (validation_start, holdout_start, n_dates); a date belongs wholly to one cohort.
    """
    uniq = sorted(set(dates))
    if len(uniq) < 5:
        raise ValueError("need at least five distinct dates")
    train_count = max(1, math.floor(len(uniq) * train_fraction))
    validation_count = max(1, math.floor(len(uniq) * validation_fraction))
    holdout_index = min(train_count + validation_count, len(uniq) - 1)
    return uniq[train_count], uniq[holdout_index], len(uniq)


def cohort_of(day: str, validation_start: str, holdout_start: str) -> str:
    if day < validation_start:
        return "train"
    return "validation" if day < holdout_start else "holdout"


# ------------------------------------------------------------------------------------------- prices
def first_near_line_asks(
    rows: Iterable[dict[str, Any]], *, mid_lo: float = 0.45, mid_hi: float = 0.55, max_width: float = 0.05
) -> dict[str, list[tuple[float, float]]]:
    """(ask, bid) per side at each contract's FIRST pre-start observation, near-line two-sided sides only.

    Reads only market_type, market_slug, event_start_utc, observed_at_utc and the long/short bid/ask. A side
    qualifies when both its bid and ask exist, its midpoint is within [mid_lo, mid_hi] and ask - bid <=
    max_width. Returns {market_type: [(ask, bid), ...]} in dollars.
    """
    first: dict[str, tuple[str, str, dict[str, Any]]] = {}
    for r in rows:
        slug, start, obs = r.get("market_slug"), r.get("event_start_utc"), r.get("observed_at_utc")
        if not slug or not start or not obs:
            continue
        t_obs = datetime.fromisoformat(str(obs))
        t_start = datetime.fromisoformat(str(start))
        if t_obs >= t_start:
            continue
        sides = [r.get("long") or {}, r.get("short") or {}]
        if not any(s.get("bid") is not None and s.get("ask") is not None for s in sides):
            continue
        prev = first.get(slug)
        if prev is None or str(obs) < prev[0]:
            first[slug] = (str(obs), str(r.get("market_type") or ""), r)
    out: dict[str, list[tuple[float, float]]] = {}
    for _obs, mtype, r in first.values():
        for side in (r.get("long") or {}, r.get("short") or {}):
            bid, ask = side.get("bid"), side.get("ask")
            if bid is None or ask is None:
                continue
            bid, ask = float(bid), float(ask)
            mid = 0.5 * (bid + ask)
            if mid_lo <= mid <= mid_hi and 0.0 <= ask - bid <= max_width:
                out.setdefault(mtype, []).append((ask, bid))
    return out
