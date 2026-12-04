"""Pure helpers for NCAAF-7 / NCAAF-8 (pin: outputs/ncaaf/total_261204/PIN.md). Research only."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import norm

MAIN = Path("E:/MP")
INPUTS = MAIN / "data" / "research" / "ncaaf_lab_261127" / "inputs"
BASELINE_PARQUET = (
    MAIN / "data" / "research" / "ncaaf_lab_261127" / "baseline" / "baseline_predictions.parquet"
)
QB_ROWS = MAIN / "data" / "research" / "ncaaf_inv_261127" / "qb_team_game.jsonl"
WEATHER_CACHE = MAIN / "data" / "research" / "ncaaf_v6" / "weather_open_meteo"

LAST_SEASON = 2025
KICKOFF_CUTOFF = datetime(2026, 8, 1, tzinfo=UTC)
TRAIN_END = "2022-09-17"
VALIDATION_END = "2024-09-07"
BOOT_N = 10_000
SEED = 261204
PROB_CLIP = 1e-6
QB_K = 150.0
QB_FIRST_MEAN = 7.5
QB_FEATURES = ("backup", "changed", "offseason_new", "never_seen", "log_att", "q_dev", "d_ref")
QB_HINDSIGHT = "d_hind"


def parse_utc(value: str) -> datetime:
    moment = datetime.fromisoformat(value)
    if moment.tzinfo is None:
        raise ValueError(f"naive timestamp {value!r}")
    return moment.astimezone(UTC)


def is_allowed(season: Any, kickoff: str) -> bool:
    """Prior seasons only: both the season and the kickoff instant must qualify."""
    return int(season) <= LAST_SEASON and parse_utc(kickoff) < KICKOFF_CUTOFF


def jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def window_of(eastern_date: str) -> str:
    if eastern_date <= TRAIN_END:
        return "train"
    return "validation" if eastern_date <= VALIDATION_END else "holdout"


def week_label(eastern_date: str) -> str:
    year, week, _ = date.fromisoformat(eastern_date).isocalendar()
    return f"{year}-{week:02d}"


# ------------------------------------------------------------------------------------------------ the V7 head
def v7_columns(rows: Sequence[Mapping[str, Any]]) -> np.ndarray:
    """[home ppd x plays, away ppd x plays, (home + away ppd) x plays]; plays = both sides' expected plays."""
    out = np.empty((len(rows), 3))
    for i, r in enumerate(rows):
        h, a = r["home_e"], r["away_e"]
        plays = float(h["plays"]) + float(a["plays"])
        hp, ap = float(h["ppd"]), float(a["ppd"])
        out[i] = (hp * plays, ap * plays, (hp + ap) * plays)
    return out


@dataclass
class Ridge:
    mean: np.ndarray
    sd: np.ndarray
    beta: np.ndarray
    icpt: float

    def predict(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / self.sd) @ self.beta + self.icpt


def fit_ridge(x: np.ndarray, y: np.ndarray, alpha: float = 1.0) -> Ridge:
    """The feature lab's ridge: columns z-scored on the fit rows, intercept unpenalised. Zero columns allowed."""
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("non-finite value in a ridge fit")
    if x.shape[1] == 0:
        return Ridge(np.zeros(0), np.ones(0), np.zeros(0), float(y.mean()))
    mean, sd = x.mean(axis=0), x.std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    z = (x - mean) / sd
    zm, ym = z.mean(axis=0), y.mean()
    zc = z - zm
    beta = np.linalg.solve(zc.T @ zc + alpha * np.eye(x.shape[1]), zc.T @ (y - ym))
    return Ridge(mean, sd, beta, float(ym - zm @ beta))


def head_from_spec(head: Mapping[str, Any]) -> Ridge:
    if head["kind"] != "ridge" or head["ind"]:
        raise ValueError("unexpected head shape")
    return Ridge(np.array(head["mean"]), np.array(head["sd"]), np.array(head["beta"]), float(head["icpt"]))


def shift_prob(p: np.ndarray, adj: np.ndarray, sd: np.ndarray) -> np.ndarray:
    q = np.clip(np.asarray(p, float), 1e-9, 1 - 1e-9)
    return norm.cdf(norm.ppf(q) + np.asarray(adj, float) / np.maximum(np.asarray(sd, float), 1e-6))


# ------------------------------------------------------------------------------------------------ bootstrap
def cluster_boot(
    columns: np.ndarray,
    labels: Sequence[str],
    stat: Callable[[np.ndarray], np.ndarray],
    n_boot: int = BOOT_N,
    seed: int = SEED,
) -> tuple[float, float, float]:
    """(point, 2.5%, 97.5%) of ``stat`` applied to the column MEANS, resampling whole clusters.

    ``columns`` is (n, k) per-row quantities; ``stat`` maps an (m, k) array of means to m values."""
    columns = np.asarray(columns, float)
    if columns.ndim == 1:
        columns = columns[:, None]
    if len(columns) == 0 or not np.isfinite(columns).all():
        raise ValueError("empty or non-finite bootstrap input")
    _, inv = np.unique(np.asarray(labels).astype(str), return_inverse=True)
    k = int(inv.max()) + 1
    sums = np.zeros((k, columns.shape[1]))
    np.add.at(sums, inv, columns)
    counts = np.bincount(inv, minlength=k).astype(float)
    point = float(stat(columns.mean(axis=0)[None, :])[0])
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    for start in range(0, n_boot, 1000):
        m = min(1000, n_boot - start)
        pick = rng.integers(0, k, size=(m, k))
        means = sums[pick].sum(axis=1) / counts[pick].sum(axis=1)[:, None]
        draws[start : start + m] = stat(means)
    lo, hi = np.quantile(draws, (0.025, 0.975))
    return point, float(lo), float(hi)


def _ci(t: tuple[float, float, float], nd: int) -> list[float]:
    return [round(v, nd) for v in t]


def mae_gain(y: np.ndarray, base: np.ndarray, cand: np.ndarray, labels: Sequence[str]) -> list[float]:
    d = np.abs(y - base) - np.abs(y - cand)
    return _ci(cluster_boot(d, labels, lambda m: m[:, 0]), 4)


def rmse_gain(y: np.ndarray, base: np.ndarray, cand: np.ndarray, labels: Sequence[str]) -> list[float]:
    cols = np.column_stack([(y - base) ** 2, (y - cand) ** 2])
    return _ci(cluster_boot(cols, labels, lambda m: np.sqrt(m[:, 0]) - np.sqrt(m[:, 1])), 4)


def point_metrics(y: np.ndarray, pred: np.ndarray, labels: Sequence[str]) -> dict[str, Any]:
    err = pred - y
    return {
        "mae": round(float(np.abs(err).mean()), 4),
        "rmse": round(float(np.sqrt((err**2).mean())), 4),
        "bias_pred_minus_actual": _ci(cluster_boot(err, labels, lambda m: m[:, 0]), 3),
    }


def brier_rows(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    return (np.clip(p, PROB_CLIP, 1 - PROB_CLIP) - y) ** 2


def logloss_rows(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    q = np.clip(p, PROB_CLIP, 1 - PROB_CLIP)
    return -(y * np.log(q) + (1 - y) * np.log(1 - q))


# ------------------------------------------------------------------------------------------------ quarterbacks
_LEADING_TAGS = re.compile(r"^\s*(\([^)]*\)\s*)+")
_DROPBACK_TYPES = ("pass", "sack", "interception")


def first_passers(body: Mapping[str, Any]) -> dict[str, str]:
    """team id -> athlete id of the passer on the team's first pass, sack or interception play (drive order).

    A play counts only when its text begins with the name of an athlete in that team's box passing list."""
    names: dict[str, list[tuple[str, str]]] = {}
    for block in (body.get("boxscore") or {}).get("players") or []:
        team = str((block.get("team") or {}).get("id") or "")
        for stat in block.get("statistics") or []:
            if stat.get("name") != "passing":
                continue
            for entry in stat.get("athletes") or []:
                athlete = entry.get("athlete") or {}
                name, ident = str(athlete.get("displayName") or ""), str(athlete.get("id") or "")
                if team and name and ident:
                    names.setdefault(team, []).append((name.casefold() + " ", ident))
    for listed in names.values():
        listed.sort(key=lambda pair: -len(pair[0]))
    found: dict[str, str] = {}
    for drive in (body.get("drives") or {}).get("previous") or []:
        for play in drive.get("plays") or []:
            kind = str((play.get("type") or {}).get("text") or "").casefold()
            team = str(((play.get("start") or {}).get("team") or {}).get("id") or "")
            if team in found or team not in names or not any(k in kind for k in _DROPBACK_TYPES):
                continue
            text = _LEADING_TAGS.sub("", str(play.get("text") or "")).casefold()
            for prefix, ident in names[team]:
                if text.startswith(prefix):
                    found[team] = ident
                    break
    return found


def shrunk_ypa(yds: float, att: float, league: float) -> float:
    return (yds + QB_K * league) / (att + QB_K)


def league_means(rows: Sequence[Mapping[str, Any]]) -> dict[int, float]:
    """season -> yards per attempt of top-passer rows in EARLIER seasons."""
    seasons = sorted({int(r["season"]) for r in rows})
    out: dict[int, float] = {}
    yds = att = 0.0
    for s in seasons:
        out[s] = yds / att if att > 0 else QB_FIRST_MEAN
        for r in rows:
            if int(r["season"]) == s:
                yds += float(r["qb_yds"])
                att += float(r["qb_att"])
    return out


def _leader(att_by_qb: Mapping[str, float]) -> str | None:
    return min(att_by_qb, key=lambda q: (-att_by_qb[q], q)) if att_by_qb else None


def qb_features(rows: Sequence[Mapping[str, Any]]) -> dict[tuple[str, str], dict[str, float]]:
    """(event_id, team_id) -> features. From the target game only the passer's identity is read (``d_hind``
    additionally reads OTHER games of the same season, including later ones: hindsight by design). All other state
    comes from rows with a strictly earlier kickoff. A row's optional ``starter_id`` replaces the identity of that
    game only; history is always built from the top passer (``qb_id``)."""
    league = league_means(rows)
    ordered = sorted(rows, key=lambda r: (parse_utc(r["kickoff_utc"]), str(r["event_id"]), str(r["team_id"])))
    season_team: dict[tuple[int, str, str], list[float]] = {}
    for r in ordered:
        cell = season_team.setdefault((int(r["season"]), str(r["team_id"]), str(r["qb_id"])), [0.0, 0.0])
        cell[0] += float(r["qb_yds"])
        cell[1] += float(r["qb_att"])
    career: dict[str, list[float]] = {}
    season_att: dict[tuple[int, str], dict[str, float]] = {}
    last_qb: dict[tuple[int, str], str] = {}
    out: dict[tuple[str, str], dict[str, float]] = {}
    i = 0
    while i < len(ordered):
        j = i
        kick = parse_utc(ordered[i]["kickoff_utc"])
        while j < len(ordered) and parse_utc(ordered[j]["kickoff_utc"]) == kick:
            j += 1
        for r in ordered[i:j]:
            s, t, e = int(r["season"]), str(r["team_id"]), str(r["event_id"])
            q = str(r.get("starter_id") or r["qb_id"])
            m = league[s]
            leader = _leader(season_att.get((s, t), {}))
            previous = last_qb.get((s, t))
            old_leader = _leader(season_att.get((s - 1, t), {}))
            ref = leader if leader is not None else old_leader
            mine = career.get(q)
            q_shr = shrunk_ypa(*(mine or (0.0, 0.0)), m)
            d_ref = d_hind = 0.0
            if ref is not None and ref != q:
                d_ref = q_shr - shrunk_ypa(*career.get(ref, (0.0, 0.0)), m)
                own = season_team.get((s, t, q), [0.0, 0.0])
                other = season_team.get((s, t, ref), [0.0, 0.0])
                here = q == str(r["qb_id"])  # this game is in ``own`` only if the starter was its top passer
                yds = own[0] - (float(r["qb_yds"]) if here else 0.0)
                att = own[1] - (float(r["qb_att"]) if here else 0.0)
                d_hind = shrunk_ypa(yds, att, m) - shrunk_ypa(other[0], other[1], m)
            out[(e, t)] = {
                "backup": float(leader is not None and q != leader),
                "changed": float(previous is not None and q != previous),
                "offseason_new": float(leader is None and old_leader is not None and q != old_leader),
                "never_seen": float(mine is None),
                "log_att": math.log1p(mine[1] if mine else 0.0),
                "q_dev": q_shr - m,
                "d_ref": d_ref,
                "d_hind": d_hind,
            }
        for r in ordered[i:j]:
            s, t, q = int(r["season"]), str(r["team_id"]), str(r["qb_id"])
            cell = career.setdefault(q, [0.0, 0.0])
            cell[0] += float(r["qb_yds"])
            cell[1] += float(r["qb_att"])
            by_qb = season_att.setdefault((s, t), {})
            by_qb[q] = by_qb.get(q, 0.0) + float(r["qb_att"])
            last_qb[(s, t)] = q
        i = j
    return out
