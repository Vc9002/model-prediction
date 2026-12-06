"""NBA injury side test: the v10 line against line + half the player model's injury adjustment.

Spec: ``outputs/nba/v10_injury_side/PREREG.md``. Read-only on the pre-tip forward log and the game
history; accuracy only. Until the single pre-registered read it reports counts and exclusion
reasons and no error figure, so the outcome is not watched while it accumulates.

  MODEL_PREDICTION_RUNTIME_ROOT=E:/model-prediction-runtime \\
  python scripts/nba_research/injury_side/report.py
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src"))

from model_prediction.domain import EASTERN, parse_utc, utc_now
from model_prediction.features.base import FeatureStore
from model_prediction.runtime_paths import RuntimePaths

OUT_DIR = REPO_ROOT / "outputs" / "nba" / "v10_injury_side"
PREREG = OUT_DIR / "PREREG.md"
RESULT = OUT_DIR / "result.json"

COHORT_START = datetime(2026, 12, 4, tzinfo=UTC)
LAST_TIP = datetime(2027, 5, 1, tzinfo=UTC)
N_GAMES = 850
MIN_GAMES_AT_END = 200
SCORE_WAIT = timedelta(hours=72)
# The daily job ingests only yesterday and today, so a day of failed runs loses a slate's finals for
# good until backfilled. Postponements aside, an overdue score is that, and must not be read over.
MAX_OVERDUE_UNSCORED = 10
RESCHEDULE_GAP = timedelta(hours=12)  # history this far after the logged tip: another day's game
PRIMARY_LEAD = (30.0, 120.0)  # minutes before tip, both ends included
NEAREST_LEAD = (0.0, 120.0)  # nearest-tip record, 0 excluded; descriptive
COEFFICIENT = 0.5
ARTIFACT_HASH = "945d35a72f2f861bd720edc039df480c30ca0574a39120e46743aa1731a246d0"
DRAWS = 10_000
SEED = 20261203
MARKETS = {"margin": "spread", "total": "total"}


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def record_values(record: Mapping[str, Any]) -> tuple[dict[str, float] | None, str | None]:
    """(line and adjustment per market, None) for a usable record, else (None, why not)."""
    if record.get("artifact_hash") != ARTIFACT_HASH:
        return None, "ARTIFACT_HASH_MISMATCH"
    if record.get("reason"):
        return None, str(record["reason"])
    variants = record.get("variants") or {}
    avail, without = variants.get("avail") or {}, variants.get("exavail") or {}
    for variant in (avail, without):
        if variant.get("reason"):
            return None, str(variant["reason"])
    values: dict[str, float] = {}
    for key, market in MARKETS.items():
        line = _finite(((record.get("consensus") or {}).get(market) or {}).get("mean"))
        if line is None:
            return None, "NO_CONSENSUS"
        a, b = _finite(avail.get(key)), _finite(without.get(key))
        if a is None or b is None:
            return None, "NO_MODEL_MEAN"
        values[f"line_{key}"] = line
        values[f"adj_{key}"] = a - b
    return values, None


def decisions(
    records: Iterable[Mapping[str, Any]], starts: Mapping[str, datetime] | None = None
) -> dict[str, dict[str, Any]]:
    """Per event: tip, the primary and nearest-tip values, and why there is no primary record.

    Tip is the earlier of the latest-observed record's start and the game history's: if a tip moved
    earlier, the pre-tip worker can keep logging the old later time after the game has begun.
    The log is append-ordered, so every pick is a max-scan."""
    by_event: dict[str, list[tuple[datetime, datetime, Mapping[str, Any]]]] = defaultdict(list)
    for record in records:
        try:
            observed = parse_utc(str(record["observed_at_utc"]))
            start = parse_utc(str(record["event_start_utc"]))
            event_id = str(record["event_id"])
        except (KeyError, ValueError):
            continue
        by_event[event_id].append((observed, start, record))
    out: dict[str, dict[str, Any]] = {}
    for event_id, entries in by_event.items():
        entries.sort(key=lambda e: e[0])
        logged = entries[-1][1]
        history = (starts or {}).get(event_id, logged)
        if history - logged > RESCHEDULE_GAP:
            # Postponed and never logged for the new date: the old records describe a different night.
            out[event_id] = {"tip": history, "primary": None, "nearest": None, "excluded": "RESCHEDULED"}
            continue
        tip = min(logged, history)
        picked: dict[str, dict[str, float] | None] = {"primary": None, "nearest": None}
        why = "NO_RECORD_IN_WINDOW"
        for observed, _, record in entries:
            lead = (tip - observed).total_seconds() / 60.0
            if not NEAREST_LEAD[0] < lead <= NEAREST_LEAD[1]:
                continue
            values, reason = record_values(record)
            in_primary = PRIMARY_LEAD[0] <= lead <= PRIMARY_LEAD[1]
            if values is not None:
                picked["nearest"] = values
                if in_primary:
                    picked["primary"] = values
            elif in_primary:
                why = str(reason)
        out[event_id] = {"tip": tip, **picked, "excluded": None if picked["primary"] else why}
    return out


def cohort(
    records: Iterable[Mapping[str, Any]], games: Iterable[Any], as_of: datetime
) -> tuple[list[dict[str, Any]], list[datetime], Counter]:
    """(scored games with a primary record in tip order, tips of unscored ones, exclusion counts).

    ``games`` are schedule/result rows with ``event_id``, ``start``, ``home_score``, ``away_score``.
    A 0 score is treated as no score: a "final" with empty point totals has been seen in a feed.
    """
    scores: dict[str, tuple[float, float]] = {}
    starts: dict[str, datetime] = {}
    for game in games:
        event_id = str(game.event_id)
        starts[event_id] = game.start
        home, away = _finite(game.home_score), _finite(game.away_score)
        if home and away:
            scores[event_id] = (home, away)
    found = decisions(records, starts)
    scored: list[dict[str, Any]] = []
    unscored: list[datetime] = []
    excluded: Counter = Counter()
    for event_id in sorted(set(found) | set(starts)):
        decision = found.get(event_id)
        tip = decision["tip"] if decision else starts[event_id]
        if not COHORT_START <= tip < min(as_of, LAST_TIP):
            continue
        if decision is None:
            excluded["NO_LOG_RECORD"] += 1
        elif decision["primary"] is None:
            excluded[decision["excluded"]] += 1
        elif event_id not in scores:
            unscored.append(tip)
        else:
            home, away = scores[event_id]
            scored.append(
                {
                    "event_id": event_id,
                    "tip": tip,
                    "date": tip.astimezone(EASTERN).date().isoformat(),
                    "actual_margin": home - away,
                    "actual_total": home + away,
                    "primary": decision["primary"],
                    "nearest": decision["nearest"],
                }
            )
    scored.sort(key=lambda g: (g["tip"], g["event_id"]))
    return scored, sorted(unscored), excluded


def _sample_end(sample: Sequence[Mapping[str, Any]]) -> datetime:
    """The last tip that could still belong to the sample."""
    return sample[-1]["tip"] if len(sample) == N_GAMES else LAST_TIP


def sample_for_read(
    scored: Sequence[dict[str, Any]], unscored: Sequence[datetime], as_of: datetime
) -> list[dict[str, Any]] | None:
    """The pre-registered sample once it is final, else None."""
    if len(scored) >= N_GAMES:
        sample = list(scored[:N_GAMES])
    elif as_of >= LAST_TIP:
        sample = list(scored)
    else:
        return None
    end = _sample_end(sample)
    if any(tip <= end and as_of - tip < SCORE_WAIT for tip in unscored):
        return None  # a late score would change who is in the sample
    return sample


def _cluster_draws(dates: Sequence[str]) -> list[np.ndarray]:
    """Row indices of each bootstrap draw, resampling whole ET dates."""
    rows: dict[str, list[int]] = defaultdict(list)
    for i, day in enumerate(dates):
        rows[day].append(i)
    groups = [np.array(rows[day]) for day in sorted(rows)]
    picks = np.random.default_rng(SEED).integers(0, len(groups), size=(DRAWS, len(groups)))
    return [np.concatenate([groups[j] for j in pick]) for pick in picks]


def _slope(x: np.ndarray, y: np.ndarray) -> float:
    dx = x - x.mean()
    spread = float(dx @ dx)
    return float(dx @ (y - y.mean())) / spread if spread > 0 else math.nan


def market_stats(sample: Sequence[Mapping[str, Any]], key: str, record: str) -> dict[str, Any]:
    games = [g for g in sample if g[record] is not None]
    actual = np.array([g[f"actual_{key}"] for g in games])
    line = np.array([g[record][f"line_{key}"] for g in games])
    adj = np.array([g[record][f"adj_{key}"] for g in games])
    half = line + COEFFICIENT * adj
    miss = actual - line
    diff = np.abs(half - actual) - np.abs(line - actual)
    draws = _cluster_draws([g["date"] for g in games])
    slopes = np.array([_slope(adj[i], miss[i]) for i in draws])
    means = np.array([diff[i].mean() for i in draws])
    out: dict[str, Any] = {
        "n": len(games),
        "slope": _slope(adj, miss),
        "slope_p5": float(np.nanpercentile(slopes, 5)),
        "slope_p95": float(np.nanpercentile(slopes, 95)),
        "corr": float(np.corrcoef(adj, miss)[0, 1]),
        "mae_line": float(np.abs(line - actual).mean()),
        "mae_half": float(np.abs(half - actual).mean()),
        "mae_diff": float(diff.mean()),
        "mae_diff_low": float(np.percentile(means, 2.5)),
        "mae_diff_high": float(np.percentile(means, 97.5)),
        "bias_line": float((line - actual).mean()),
        "bias_half": float((half - actual).mean()),
        "half_closer": int((diff < -1e-9).sum()),
        "line_closer": int((diff > 1e-9).sum()),
        "mean_abs_adj": float(np.abs(adj).mean()),
    }
    if key == "margin":
        out["winner_line"] = float(np.mean((line > 0) == (actual > 0)))
        out["winner_half"] = float(np.mean((half > 0) == (actual > 0)))
    return out


def verdict(margin: Mapping[str, Any]) -> str:
    if margin["n"] < MIN_GAMES_AT_END:
        return "INSUFFICIENT"
    if margin["mae_diff_low"] > 0:
        return "WORSE"
    if margin["slope_p5"] > 0:
        return "PASS" if margin["mae_diff"] <= 0 else "DIRECTION_ONLY"
    return "NO_EVIDENCE"


def build(records: Iterable[Mapping[str, Any]], games: Iterable[Any], as_of: datetime) -> dict[str, Any]:
    scored, unscored, excluded = cohort(records, games, as_of)
    overdue = [tip for tip in unscored if as_of - tip >= SCORE_WAIT]
    out: dict[str, Any] = {
        "as_of": as_of.isoformat(),
        "status": "COLLECTING",
        "games_scored": len(scored),
        "games_needed": N_GAMES,
        "games_unscored": len(unscored),
        "games_unscored_overdue": len(overdue),
        "overdue_dates": sorted({tip.astimezone(EASTERN).date().isoformat() for tip in overdue}),
        "excluded": dict(sorted(excluded.items())),
    }
    sample = sample_for_read(scored, unscored, as_of)
    if sample is None:
        return out
    if sum(tip <= _sample_end(sample) for tip in overdue) > MAX_OVERDUE_UNSCORED:
        out["status"] = "BLOCKED_MISSING_SCORES"
        return out
    out["status"] = "READ"
    out["sample_games"] = len(sample)
    if len(sample) < MIN_GAMES_AT_END:
        out["verdict_margin"] = "INSUFFICIENT"
        return out
    for record in ("primary", "nearest"):
        out[record] = {key: market_stats(sample, key, record) for key in MARKETS}
    out["verdict_margin"] = verdict(out["primary"]["margin"])
    return out


def _commit_of(path: Path) -> str | None:
    """The last commit of ``path``, or None if it was never committed or has uncommitted changes."""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(REPO_ROOT), *args], capture_output=True, text=True, check=True
        ).stdout.strip()

    name = path.relative_to(REPO_ROOT).as_posix()
    if git("status", "--porcelain", "--", name):
        return None
    return git("log", "-1", "--format=%H", "--", name) or None


def _write_once(path: Path, text: str) -> None:
    """Create ``path`` complete or not at all, and never over an existing file."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text, encoding="utf-8")
    try:
        os.link(tmp, path)
    finally:
        tmp.unlink()


def _read_log(path: Path) -> list[dict[str, Any]]:
    out = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                out.append(json.loads(line))
            except ValueError:
                continue  # a line being appended while we read
    return out


def main() -> int:
    if RESULT.exists():
        print(RESULT.read_text(encoding="utf-8"))
        return 0
    commits = {"prereg_commit": _commit_of(PREREG), "scorer_commit": _commit_of(Path(__file__).resolve())}
    if not all(commits.values()):
        sys.exit("PREREG.md and report.py must be committed with no local changes: nothing is scored")
    paths = RuntimePaths.resolve(require_external_runtime=True)
    records = _read_log(paths.research_root / "nba_v10_forward" / "player_log.jsonl")
    games = FeatureStore(REPO_ROOT / "data").load_games("nba")
    if not games:
        sys.exit("no NBA game history under data/: run this from the live checkout")
    report = {**build(records, games, utc_now()), **commits}
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if report["status"] == "READ":
        _write_once(RESULT, text)
    print(text, end="")
    if report["status"] == "READ":
        print(f"first read written to {RESULT}: commit it", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
