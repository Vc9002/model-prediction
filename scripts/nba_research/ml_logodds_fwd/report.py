"""NBA moneyline forward test: log-odds Elo (C0_ELO) against the champion nba-elo-trend-lr-v5.

Spec: ``outputs/nba/ml_logodds_fwd/PREREG.md``. Read-only on the stored game history and raw
scoreboards; accuracy only. Until the single pre-registered read it computes no probability and
reports counts, dates and exclusion reasons, so the outcome is not watched while it accumulates.

  python scripts/nba_research/ml_logodds_fwd/report.py   (from the live checkout, which has data/)
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src"))

from model_prediction.domain import EASTERN, parse_utc, utc_now
from model_prediction.features.base import FeatureStore, GameRecord
from model_prediction.validation import build_walk_forward_rows

OUT_DIR = REPO_ROOT / "outputs" / "nba" / "ml_logodds_fwd"
PREREG = OUT_DIR / "PREREG.md"
RESULT = OUT_DIR / "result.json"

# Not 00:00Z: games of the 2026-12-03 ET slate tipped after it, and the freeze was that evening.
COHORT_START = datetime(2026, 12, 4, 12, tzinfo=UTC)
# The last regular-season date in the stored ESPN calendar is 2027-04-11 ET.
LAST_TIP = datetime(2027, 4, 13, tzinfo=UTC)
SEASON_YEAR = 2027
N_GAMES = 820
MIN_GAMES_AT_END = 600
MIN_DATES = 15
SCORE_WAIT = timedelta(hours=72)
DRAWS = 10_000
SEED = 20261203
EPS = 1e-6

# The serving history starts cold here; an earlier backfill must not warm the ratings up.
HISTORY_START = "2024-01-01"
# Every listed game from here on feeds the ratings, so each one needs a stored final before a read.
GAP_CHECK_FROM = date(2026, 10, 20)
# Loaded games dated 2026-12-02 ET or earlier numbered 3,803 at the freeze. Well below that means a
# truncated store (a few relabelled exhibitions would not take it under the floor).
FREEZE_LAST_DATE = "2026-12-02"
MIN_HISTORY_AT_FREEZE = 3750

ELO_SETTINGS = {"elo_k": 20.0, "elo_home_advantage": 70.0, "elo_offseason_regression": 0.35}
# Fitted on 2,104 games, 2024-01-08 to 2025-06-22 (v5's own coefficient-fit window).
CANDIDATE: dict[str, Any] = {
    "id": "C0_ELO",
    "feature_names": ("elo_logit_probability",),
    "coefficients": (0.7944126764,),
    "intercept": -0.1489597899,
}
CHAMPION: dict[str, Any] = {
    "id": "nba-elo-trend-lr-v5",
    "artifact_hash": "4f4ad2d7dce2b4413a6956432457139a0c9ee122e361d45badb0549ab2723340",
    "feature_names": ("elo_probability", "trend_gap", "defensive_trend_gap"),
    "coefficients": (3.6045522931, -0.0017739393, -0.0114561272),
    "intercept": -1.9376121604,
}

# Both models on the last games of a fixed synthetic history (see canary_games). A change in the
# Elo, trend or row-building code moves these, and a read with moved numbers is not this test.
CANARY: tuple[tuple[float, float], ...] = (
    (0.3947606844460578, 0.396806105910186),
    (0.425204120283758, 0.421414951926414),
    (0.6901352774297361, 0.6850459969182395),
    (0.38235282608142324, 0.3841721276902491),
    (0.6663691784320437, 0.6614931844545457),
    (0.5987428675305501, 0.5759326304452661),
)
CANARY_TOLERANCE = 1e-9

# The study's locked holdout, recomputed at the read: a mismatch means the stored history or the
# code has been revised since the freeze. Reported, not blocking (a governed backfill may do it).
HOLDOUT = ("2026-02-23", "2026-11-28")
HOLDOUT_FROZEN = {
    "n": 752,
    "brier_v5": 0.193904,
    "brier_c0": 0.192547,
    "log_loss_v5": 0.572916,
    "log_loss_c0": 0.567764,
}


@dataclass(frozen=True)
class Listed:
    """One event as a stored raw scoreboard lists it. No score is read from these files."""

    event_id: str
    start: datetime
    season_type: str
    season_year: int | None
    competition_type: str
    off: bool  # terminal without a result: postponed or canceled


def spec_hash() -> str:
    spec = {
        "candidate": CANDIDATE,
        "champion": CHAMPION,
        "elo": ELO_SETTINGS,
        "history_start": HISTORY_START,
        "population": [COHORT_START.isoformat(), LAST_TIP.isoformat(), SEASON_YEAR],
        "read": [N_GAMES, MIN_GAMES_AT_END, MIN_DATES, SCORE_WAIT.total_seconds()],
        "bootstrap": [DRAWS, SEED, EPS],
        "gaps": [GAP_CHECK_FROM.isoformat(), FREEZE_LAST_DATE, MIN_HISTORY_AT_FREEZE],
    }
    return hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _day(moment: datetime) -> str:
    return moment.astimezone(EASTERN).date().isoformat()


def _has_final(game: GameRecord) -> bool:
    # A 0 score is a "final" with empty point totals, which a feed has produced before.
    return game.home_score > 0 and game.away_score > 0 and game.home_score != game.away_score


def _days(first: date, last: date) -> list[str]:
    return [(first + timedelta(days=i)).isoformat() for i in range((last - first).days + 1)]


def read_scoreboards(raw_root: Path, days: Sequence[str]) -> tuple[list[Listed], list[str], list[str]]:
    """(listed events, dates with no readable file, dates whose file lists nothing)."""
    listed: list[Listed] = []
    missing: list[str] = []
    empty: list[str] = []
    for day in days:
        try:
            payload = json.loads((raw_root / day / "scores_nba.json").read_text(encoding="utf-8"))
            found = []
            for event in payload["events"]:
                competition = (event.get("competitions") or [{}])[0]
                status = (competition.get("status") or event.get("status") or {}).get("type") or {}
                season = event.get("season") or {}
                found.append(
                    Listed(
                        event_id=str(event["id"]),
                        start=parse_utc(str(event["date"])),
                        season_type=str(season.get("slug", "unknown")),
                        season_year=season.get("year"),
                        competition_type=str((competition.get("type") or {}).get("abbreviation", "unknown")),
                        off=status.get("state") == "post" and not status.get("completed"),
                    )
                )
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            missing.append(day)
            continue
        listed.extend(found)
        if not found:
            empty.append(day)
    return listed, missing, empty


def _label_problem(season_type: str, season_year: int | None, competition_type: str) -> str | None:
    if competition_type in {"ALLSTAR", "EXHIBITION"} or season_type in {"all-star", "exhibition"}:
        return "ALL_STAR_OR_EXHIBITION"
    if season_type == "unknown":
        return "UNKNOWN_SEASON_LABEL"
    if season_type != "regular-season":
        return "NOT_REGULAR_SEASON"
    if season_year != SEASON_YEAR:
        return "OTHER_SEASON_YEAR"
    return None


def cohort(
    games: Sequence[GameRecord], listed: Sequence[Listed], as_of: datetime
) -> tuple[list[tuple[datetime, str]], list[datetime], list[datetime], Counter]:
    """(eligible games with a final as (tip, id) in tip order, tips of eligible games without one,
    tips of every game the ratings need and the store lacks, exclusion counts)."""
    finals = {g.event_id: g for g in games if _has_final(g)}
    known: dict[str, Any] = {}
    for item in sorted(listed, key=lambda e: e.start):
        known[item.event_id] = item  # a rescheduled game is listed twice; the later start stands
    for game in games:
        if game.event_id in finals or game.event_id not in known:
            known[game.event_id] = game
    scored: list[tuple[datetime, str]] = []
    unscored: list[datetime] = []
    holes: list[datetime] = []
    excluded: Counter = Counter()
    for event_id, item in known.items():
        final = finals.get(event_id)
        tip = final.start if final else item.start
        if tip >= as_of or _day(tip) < GAP_CHECK_FROM.isoformat():
            continue
        off = final is None and getattr(item, "off", False)
        labels = final or item
        # What FeatureStore.load_games drops never feeds the ratings, so its absence is no hole.
        feeds = labels.season_type not in {"preseason", "all-star", "exhibition"} and (
            labels.competition_type not in {"ALLSTAR", "EXHIBITION"}
        )
        if final is None and feeds and not off:
            holes.append(tip)
        if not COHORT_START <= tip < LAST_TIP:
            continue
        problem = _label_problem(labels.season_type, labels.season_year, labels.competition_type)
        if problem:
            excluded[problem] += 1
        elif off:
            excluded["POSTPONED_OR_CANCELED"] += 1
        elif final is None:
            unscored.append(tip)
        else:
            scored.append((tip, event_id))
    return sorted(scored), sorted(unscored), sorted(holes), excluded


class _History:
    def __init__(self, games: Sequence[GameRecord]) -> None:
        self.games = list(games)

    def load_games(self, _sport: str) -> list[GameRecord]:
        return self.games


def _probability(model: Mapping[str, Any], row: Any) -> float:
    z = model["intercept"] + sum(
        c * getattr(row, name) for c, name in zip(model["coefficients"], model["feature_names"], strict=True)
    )
    return 1.0 / (1.0 + math.exp(-z))


def predictions(games: Sequence[GameRecord], last_date: str) -> dict[str, dict[str, Any]]:
    """Both models on every stored game up to ``last_date`` (ET), point in time.

    ``build_walk_forward_rows`` builds a date's features from games of earlier ET dates only, which is
    the serving cut and stricter than "finished before tip"."""
    usable = [g for g in games if _has_final(g) and _day(g.start) >= HISTORY_START]
    end = (date.fromisoformat(last_date) + timedelta(days=1)).isoformat()
    rows = build_walk_forward_rows(_History(usable), "nba", end_date=end, **ELO_SETTINGS)
    return {
        row.event_id: {
            "date": row.date,
            "outcome": row.outcome,
            "v5": _probability(CHAMPION, row),
            "c0": _probability(CANDIDATE, row),
        }
        for row in rows
    }


def canary_games() -> list[GameRecord]:
    """A fixed synthetic history: eight teams, two stretches more than 90 days apart."""
    out = []
    for i in range(100):
        start = datetime(2025, 1, 1, 23, tzinfo=UTC) + timedelta(days=i // 2 + (200 if i >= 70 else 0))
        home, away = (i * 3) % 8, (i * 3 + 1 + i % 5) % 8
        home_score = 100 + (i * 7) % 31
        away_score = 100 + (i * 11) % 29
        out.append(
            GameRecord(
                event_id=f"canary{i:03d}",
                event_start_utc=start.isoformat(),
                league="NBA",
                away_team=f"T{away}",
                home_team=f"T{home}",
                away_score=away_score + (away_score == home_score),
                home_score=home_score,
                season_type="regular-season",
                season_year=2025,
            )
        )
    return out


def canary_values() -> list[tuple[float, float]]:
    got = predictions(canary_games(), "2025-12-31")
    return [(got[key]["v5"], got[key]["c0"]) for key in sorted(got)[-6:]]


def canary_ok() -> bool:
    got = canary_values()
    return len(got) == len(CANARY) and all(
        abs(a - b) <= CANARY_TOLERANCE
        for pair, want in zip(got, CANARY, strict=True)
        for a, b in zip(pair, want, strict=True)
    )


def _losses(p: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    q = np.clip(p, EPS, 1 - EPS)
    log_loss = -(y * np.log(q) + (1 - y) * np.log(1 - q))
    return log_loss, (q - y) ** 2, ((q >= 0.5) == (y == 1)).astype(float)


def _interval(values: np.ndarray, dates: Sequence[str]) -> tuple[float, float]:
    """95% percentile interval of the per-game mean, resampling whole ET dates."""
    unique = sorted(set(dates))
    index = {day: i for i, day in enumerate(unique)}
    block = np.array([index[d] for d in dates])
    counts = np.bincount(block, minlength=len(unique)).astype(float)
    sums = np.bincount(block, weights=values, minlength=len(unique))
    picks = np.random.default_rng(SEED).integers(0, len(unique), size=(DRAWS, len(unique)))
    means = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def statistics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    y = np.array([r["outcome"] for r in rows], dtype=float)
    v5 = _losses(np.array([r["v5"] for r in rows]), y)
    c0 = _losses(np.array([r["c0"] for r in rows]), y)
    dates = [r["date"] for r in rows]
    out: dict[str, Any] = {"n": len(rows), "dates": len(set(dates))}
    for i, name in enumerate(("log_loss", "brier", "winner_correct")):
        diff = c0[i] - v5[i]
        low, high = _interval(diff, dates)
        out[name] = {
            "v5": float(v5[i].mean()),
            "c0": float(c0[i].mean()),
            "diff": float(diff.mean()),
            "diff_low": low,
            "diff_high": high,
        }
    return out


def verdict(stats: Mapping[str, Any]) -> str:
    """On log loss alone; the difference is C0 minus v5, so negative favours the candidate."""
    if stats["log_loss"]["diff_high"] < 0:
        return "C0_BETTER"
    if stats["log_loss"]["diff_low"] > 0:
        return "C0_WORSE"
    return "NOT_CONFIRMED"


def holdout_reproduces(rows: Mapping[str, Mapping[str, Any]]) -> bool:
    part = [r for r in rows.values() if HOLDOUT[0] <= r["date"] <= HOLDOUT[1]]
    if len(part) != HOLDOUT_FROZEN["n"]:
        return False
    y = np.array([r["outcome"] for r in part], dtype=float)
    for model in ("v5", "c0"):
        log_loss, brier, _ = _losses(np.array([r[model] for r in part]), y)
        if abs(float(log_loss.mean()) - HOLDOUT_FROZEN[f"log_loss_{model}"]) > 1e-6:
            return False
        if abs(float(brier.mean()) - HOLDOUT_FROZEN[f"brier_{model}"]) > 1e-6:
            return False
    return True


def build(
    games: Sequence[GameRecord],
    listed: Sequence[Listed],
    missing: Collection[str],
    empty: Collection[str],
    as_of: datetime,
) -> dict[str, Any]:
    """The report. ``missing`` and ``empty`` are scoreboard dates from GAP_CHECK_FROM on."""
    scored, unscored, holes, excluded = cohort(games, listed, as_of)
    overdue = [tip for tip in unscored if as_of - tip >= SCORE_WAIT]
    overdue_holes = [tip for tip in holes if as_of - tip >= SCORE_WAIT]
    settled_date = _day(as_of - SCORE_WAIT)
    season_end = _day(LAST_TIP)
    at_freeze = sum(HISTORY_START <= _day(g.start) <= FREEZE_LAST_DATE for g in games)
    out: dict[str, Any] = {
        "as_of": as_of.isoformat(),
        "status": "COLLECTING",
        "spec_hash": spec_hash(),
        "games_scored": len(scored),
        "games_needed": N_GAMES,
        "games_unscored": len(unscored),
        "games_unscored_overdue": len(overdue),
        "history_games_missing_overdue": len(overdue_holes),
        "overdue_dates": sorted({_day(tip) for tip in overdue_holes}),
        "missing_scoreboard_dates": sorted(d for d in missing if d <= min(settled_date, season_end)),
        # Up to today, not up to the settled date: ingest never refetches a past date whose file is
        # empty and nothing blocks on one, so a person has to see it before the read.
        "empty_scoreboard_dates": sorted(d for d in empty if d <= min(_day(as_of), season_end)),
        "excluded": dict(sorted(excluded.items())),
        "history_games_at_freeze": at_freeze,
    }
    if at_freeze < MIN_HISTORY_AT_FREEZE:
        out["status"] = "BLOCKED_HISTORY_TRUNCATED"
        return out
    if len(scored) >= N_GAMES:
        sample = scored[:N_GAMES]
        end_tip = sample[-1][0]
    elif as_of >= LAST_TIP + SCORE_WAIT:
        sample = scored
        end_tip = LAST_TIP
    else:
        return out
    # A missing earlier final changes who is in the sample and every later rating.
    end_date = _day(end_tip)
    gaps = [tip for tip in holes if tip <= end_tip]
    gap_dates = [d for d in missing if d <= end_date]
    if gaps or gap_dates:
        if any(as_of - tip >= SCORE_WAIT for tip in gaps) or any(d <= settled_date for d in gap_dates):
            out["status"] = "BLOCKED_MISSING_GAMES"
        return out
    dates = {_day(tip) for tip, _ in sample}
    enough = len(sample) >= MIN_GAMES_AT_END and len(dates) >= MIN_DATES
    if enough and not canary_ok():
        out["status"] = "BLOCKED_CODE_DRIFT"
        return out
    out["status"] = "READ"
    out["sample_games"] = len(sample)
    out["sample_dates"] = len(dates)
    if not enough:
        out["verdict"] = "INSUFFICIENT"
        return out
    everything = predictions(games, max(max(dates), HOLDOUT[1]))
    rows = [everything[event_id] for _, event_id in sample]
    out["sample_first_date"], out["sample_last_date"] = min(dates), max(dates)
    out["sample_sha256"] = hashlib.sha256(
        "".join(f"{event_id}:{everything[event_id]['outcome']};" for _, event_id in sample).encode()
    ).hexdigest()
    out["history_reproduces_study_holdout"] = holdout_reproduces(everything)
    out["statistics"] = statistics(rows)
    out["verdict"] = verdict(out["statistics"])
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


def _ever_committed(path: Path) -> bool:
    """Whether any branch holds a commit of ``path``: a checkout switch must not buy a second read."""
    name = path.relative_to(REPO_ROOT).as_posix()
    log = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "log", "--all", "-1", "--format=%H", "--", name],
        capture_output=True,
        text=True,
        check=True,
    )
    return bool(log.stdout.strip())


def _write_once(path: Path, text: str) -> None:
    """Create ``path`` complete or not at all, and never over an existing file."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text, encoding="utf-8")
    try:
        os.link(tmp, path)
    finally:
        tmp.unlink()


def main() -> int:
    if RESULT.exists():
        print(RESULT.read_text(encoding="utf-8"), end="")
        return 0
    commits = {"prereg_commit": _commit_of(PREREG), "scorer_commit": _commit_of(Path(__file__).resolve())}
    if not all(commits.values()):
        sys.exit("PREREG.md and report.py must be committed with no local changes: nothing is scored")
    if spec_hash() not in PREREG.read_text(encoding="utf-8"):
        sys.exit("the scorer's frozen constants no longer match PREREG.md: nothing is scored")
    if _ever_committed(RESULT):
        sys.exit("the single read was already taken and committed: restore result.json instead of rerunning")
    games = FeatureStore(REPO_ROOT / "data").load_games("nba")
    if not games:
        sys.exit("no NBA game history under data/: run this from the live checkout")
    as_of = utc_now()
    days = _days(GAP_CHECK_FROM, min(as_of, LAST_TIP).astimezone(EASTERN).date())
    listed, missing, empty = read_scoreboards(REPO_ROOT / "data" / "raw" / "nba", days)
    report = {**build(games, listed, missing, empty, as_of), **commits}
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if report["status"] == "READ":
        _write_once(RESULT, text)
    print(text, end="")
    if report["status"] == "READ":
        print(f"first read written to {RESULT}: commit it", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
