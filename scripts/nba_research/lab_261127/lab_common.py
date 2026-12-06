"""Shared helpers for the NBA improvement lab (quick-261127-3kr). RESEARCH ONLY, nothing here serves.

The operator hard rule of 2026-11-27 lives here: no outcome of a 2026-27 game (ESPN season_year 2027,
or an ET date on or after 2026-07-01) may reach any fit, screen, holdout or outcome-based statistic.
``join_outcomes`` is the only function in the lab that attaches final scores, and it calls
``assert_prior_season`` on every row before attaching anything. Tasks 2 and 3 import this module
read-only and never edit it.

    python scripts/nba_research/lab_261127/lab_common.py guard-selftest   # exit 0 iff 2026-27 is refused
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
import subprocess
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[3]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from model_prediction.domain import EASTERN, parse_utc
from model_prediction.portfolio.auto_buyer_ledger import taker_fee_per_share

# ------------------------------------------------------------------ current-season guard

BANNED_SEASON_YEAR_MIN = 2027  # ESPN season_year of 2026-27
MAX_PRIOR_SEASON_YEAR = BANNED_SEASON_YEAR_MIN - 1
OUTCOME_DATE_CUTOFF_ET = "2026-07-01"
GUARD_SOURCE = "operator hard rule 2026-11-27"


class CurrentSeasonOutcomeError(Exception):
    """A row that is (or cannot be proven not to be) a 2026-27 game reached an outcome path."""


def et_date_of(event_start_utc: Any) -> str:
    """ET calendar date of a UTC timestamp; accepts the ``Z`` and ``-0500`` forms the ledger stores."""
    text = str(event_start_utc).strip()
    if not text:
        raise ValueError("empty timestamp")
    return parse_utc(text).astimezone(EASTERN).date().isoformat()


def _season_label(row: Mapping[str, Any]) -> int | None:
    value = row.get("season_year")
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise CurrentSeasonOutcomeError(f"unparseable season_year {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise CurrentSeasonOutcomeError(f"unparseable season_year {value!r}") from None
    if not math.isfinite(number) or number != int(number):
        raise CurrentSeasonOutcomeError(f"unparseable season_year {value!r}")
    return int(number)


def _date_label(row: Mapping[str, Any]) -> str | None:
    """ET date from ``event_start_utc`` (parsed, never string-compared), else an ISO ``et_date``."""
    start = row.get("event_start_utc")
    if start not in (None, ""):
        try:
            return et_date_of(start)
        except (TypeError, ValueError):
            raise CurrentSeasonOutcomeError(f"unparseable event_start_utc {start!r}") from None
    et = row.get("et_date")
    if et not in (None, ""):
        try:
            return date.fromisoformat(str(et)).isoformat()
        except ValueError:
            raise CurrentSeasonOutcomeError(f"unparseable et_date {et!r}") from None
    return None


def assert_prior_season(row: Mapping[str, Any]) -> tuple[int | None, str | None]:
    """Refuse any 2026-27 row. Both labels are checked whenever present; neither present fails closed."""
    season = _season_label(row)
    et_day = _date_label(row)
    if season is None and et_day is None:
        raise CurrentSeasonOutcomeError(f"row has neither season_year nor a parseable date: {dict(row)!r}")
    if season is not None and season >= BANNED_SEASON_YEAR_MIN:
        raise CurrentSeasonOutcomeError(f"season_year {season} is banned ({GUARD_SOURCE})")
    if et_day is not None and date.fromisoformat(et_day) >= date.fromisoformat(OUTCOME_DATE_CUTOFF_ET):
        raise CurrentSeasonOutcomeError(
            f"ET date {et_day} is on/after {OUTCOME_DATE_CUTOFF_ET} ({GUARD_SOURCE})"
        )
    return season, et_day


def _scoreboard_lookup(scoreboard: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """event_id -> score record, built ONLY from records that pass the guard themselves."""
    lookup: dict[str, dict[str, Any]] = {}
    for rec in scoreboard:
        try:
            season, et_day = assert_prior_season(rec)
        except CurrentSeasonOutcomeError:
            continue
        if season is None or et_day is None or str(rec.get("status", "completed")) != "completed":
            continue
        try:
            home, away = int(rec["home_score"]), int(rec["away_score"])
        except (KeyError, TypeError, ValueError):
            continue
        lookup[str(rec["event_id"])] = {
            "home_score": home,
            "away_score": away,
            "score_season_year": season,
            "score_et_date": et_day,
        }
    return lookup


def join_outcomes(
    rows: Sequence[Mapping[str, Any]], scoreboard: Iterable[Mapping[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The lab's ONLY score-attaching path. Guards every row first; raises before attaching anything.

    A row whose event id is not in the prior-season lookup is counted unjoinable, never guessed.
    """
    for row in rows:
        assert_prior_season(row)
    lookup = _scoreboard_lookup(scoreboard)
    joined: list[dict[str, Any]] = []
    unjoinable = 0
    for row in rows:
        hit = lookup.get(str(row.get("event_id")))
        if hit is None:
            unjoinable += 1
            continue
        joined.append({**row, **hit})
    seasons = sorted({int(r["score_season_year"]) for r in joined})
    days = sorted(r["score_et_date"] for r in joined)
    audit = {
        "guard": "lab_common.assert_prior_season + prior-season-only scoreboard lookup",
        "rule_source": GUARD_SOURCE,
        "banned_season_year_min": BANNED_SEASON_YEAR_MIN,
        "outcome_date_cutoff_et": OUTCOME_DATE_CUTOFF_ET,
        "n_input": len(rows),
        "n_joined": len(joined),
        "n_unjoinable": unjoinable,
        "min_et_date": days[0] if days else None,
        "max_et_date": days[-1] if days else None,
        "seasons": seasons,
    }
    return joined, audit


def merge_audits(audits: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """One audit over several joins (min/max dates, union of seasons, summed counts)."""
    mins = [a["min_et_date"] for a in audits if a.get("min_et_date")]
    maxs = [a["max_et_date"] for a in audits if a.get("max_et_date")]
    return {
        "guard": "lab_common.assert_prior_season + prior-season-only scoreboard lookup",
        "rule_source": GUARD_SOURCE,
        "banned_season_year_min": BANNED_SEASON_YEAR_MIN,
        "outcome_date_cutoff_et": OUTCOME_DATE_CUTOFF_ET,
        "n_joins": len(audits),
        "n_input": int(sum(a["n_input"] for a in audits)),
        "n_joined": int(sum(a["n_joined"] for a in audits)),
        "n_unjoinable": int(sum(a["n_unjoinable"] for a in audits)),
        "min_et_date": min(mins) if mins else None,
        "max_et_date": max(maxs) if maxs else None,
        "seasons": sorted({int(s) for a in audits for s in a["seasons"]}),
    }


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


# ------------------------------------------------------------------ ledger fields that may never be read

BANNED_LEDGER_FIELDS = frozenset(
    {
        "result",
        "pnl_units",
        "settled_at_utc",
        "away_score",
        "home_score",
        "probability_clv",
        "closing_american_odds",
        "closing_consensus_line",
        "closing_consensus_probability",
        "closing_decimal_odds",
        "closing_implied_probability",
        "closing_line",
        "closing_no_vig_probability",
        "closing_raw_implied_probability",
        "american_odds",
        "decision_american_odds",
        "decimal_odds",
        "decision_decimal_odds",
        "research_pnl_units",
        "research_score_units",
        "research_scored_at_utc",
        "research_scoring_note",
        "loss_cause",
        "loss_classification",
        "void_reason",
        "corrective_action",
    }
)

# ------------------------------------------------------------------ read-only access


def connect_ro(path: Path) -> sqlite3.Connection:
    """SQLite open through a ``mode=ro`` URI; a missing file is an error, never created."""
    resolved = Path(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"sqlite db not found: {resolved}")
    return sqlite3.connect(f"{resolved.resolve().as_uri()}?mode=ro", uri=True, timeout=10.0)


def runtime_root(cli_value: str | None = None) -> Path:
    """Runtime root from ``--runtime-root`` or MODEL_PREDICTION_RUNTIME_ROOT; fail closed when neither."""
    value = cli_value or os.environ.get("MODEL_PREDICTION_RUNTIME_ROOT")
    if not value:
        raise SystemExit("runtime root not set: pass --runtime-root or set MODEL_PREDICTION_RUNTIME_ROOT")
    root = Path(value)
    if not root.is_dir():
        raise SystemExit(f"runtime root does not exist: {root}")
    return root


# ------------------------------------------------------------------ hashing and the pre-registration pin


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def canonical_sha256(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class PinError(Exception):
    """The pre-registered rule is not exactly the committed, stamped copy."""


def _git(*args: str, cwd: Path = REPO) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=False)


def verify_pin(rule_path: Path, sha_path: Path, repo: Path = REPO) -> dict[str, str]:
    """Hash match, committed copy == working copy, and the adding commit is an ancestor of HEAD."""
    rule = json.loads(Path(rule_path).read_text(encoding="utf-8"))
    actual = canonical_sha256(rule)
    stamped = Path(sha_path).read_text(encoding="utf-8").split()[0]
    if actual != stamped:
        raise PinError(f"rule hash {actual} != stamped {stamped}")
    for path in (rule_path, sha_path):
        rel = str(Path(path).resolve().relative_to(repo.resolve())).replace("\\", "/")
        if _git("diff", "--quiet", "HEAD", "--", rel, cwd=repo).returncode != 0:
            raise PinError(f"{rel} differs from HEAD (uncommitted rule edit)")
        if _git("ls-files", "--error-unmatch", rel, cwd=repo).returncode != 0:
            raise PinError(f"{rel} is not committed")
    rel_rule = str(Path(rule_path).resolve().relative_to(repo.resolve())).replace("\\", "/")
    added = _git("log", "--diff-filter=A", "--format=%H", "--", rel_rule, cwd=repo).stdout.split()
    if not added:
        raise PinError(f"no commit adds {rel_rule}")
    commit = added[-1]
    if _git("merge-base", "--is-ancestor", commit, "HEAD", cwd=repo).returncode != 0:
        raise PinError(f"rule commit {commit} is not an ancestor of HEAD")
    return {"rule_sha256": actual, "rule_commit": commit}


# ------------------------------------------------------------------ pinned price (cents per $1 payout)

PINNED_TAKER_ASK = 0.505
PINNED_MAKER_BID = 0.495
FEE_SENSITIVITY_COEFFICIENT = 0.06


def _price_pin() -> dict[str, Any]:
    fee = taker_fee_per_share(PINNED_TAKER_ASK)
    return {
        "taker_ask": PINNED_TAKER_ASK,
        "taker_fee_per_share": round(fee, 6),
        "taker_cost": round(PINNED_TAKER_ASK + fee, 6),
        "taker_fee_source": "portfolio/auto_buyer_ledger.py::taker_fee_per_share (0.07 * p * (1-p))",
        "maker_bid": PINNED_MAKER_BID,
        "maker_fee": 0.0,
        "maker_cost": PINNED_MAKER_BID,
        "maker_label": "UNVERIFIED-MAKER-PREMISE",
        "sensitivity_coefficient": FEE_SENSITIVITY_COEFFICIENT,
        "sensitivity_cost": round(
            PINNED_TAKER_ASK + FEE_SENSITIVITY_COEFFICIENT * PINNED_TAKER_ASK * (1 - PINNED_TAKER_ASK), 6
        ),
        "units": "dollars per $1 payout (x100 = cents)",
    }


PINNED_PRICE = _price_pin()


def flat_roi(wins: np.ndarray, cost: float) -> np.ndarray:
    """Per-bet return on stake for a $1-payout contract bought at ``cost`` (pushes already removed)."""
    return np.where(np.asarray(wins, bool), (1.0 - cost) / cost, -1.0)


# ------------------------------------------------------------------ bootstrap

BOOTSTRAP_DRAWS = 4000
BOOTSTRAP_SEED = 17


def cluster_bootstrap(
    stats: Mapping[str, Sequence[float] | np.ndarray],
    dates: Sequence[str],
    fn: Callable[[Mapping[str, float]], float],
    *,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
    alphas: Sequence[float] = (0.05,),
) -> dict[str, Any]:
    """Percentile CIs by resampling whole ET dates; ``stats`` are per-row additive terms.

    Returns the point estimate and, per two-sided alpha, the (low, high) bounds; one-sided
    K-adjusted bounds are asked for as alpha = 2 * 0.05 / K.
    """
    unique = {d: i for i, d in enumerate(sorted(set(dates)))}
    codes = np.array([unique[d] for d in dates], dtype=np.int64)
    n_dates = len(unique)
    per_date = {
        k: np.bincount(codes, weights=np.asarray(v, float), minlength=n_dates) for k, v in stats.items()
    }
    point = fn({k: float(v.sum()) for k, v in per_date.items()})
    rng = np.random.default_rng(seed)
    values = np.empty(draws)
    for i in range(draws):
        counts = np.bincount(rng.integers(0, n_dates, size=n_dates), minlength=n_dates)
        values[i] = fn({k: float(counts @ v) for k, v in per_date.items()})
    values = values[np.isfinite(values)]
    out: dict[str, Any] = {"point": point, "draws": draws, "seed": seed, "n_dates": n_dates, "bounds": {}}
    out["finite_draws"] = len(values)
    for alpha in alphas:
        if len(values) == 0:  # the statistic is undefined on every resample (e.g. a constant prediction)
            out["bounds"][f"{alpha:.6g}"] = [float("nan"), float("nan")]
            continue
        lo, hi = np.percentile(values, [100 * alpha / 2, 100 * (1 - alpha / 2)])
        out["bounds"][f"{alpha:.6g}"] = [float(lo), float(hi)]
    return out


def ratio(num: str, den: str) -> Callable[[Mapping[str, float]], float]:
    return lambda s: s[num] / s[den] if s[den] else float("nan")


# ------------------------------------------------------------------ split


def split_of(et_date: str, validation_start: str, holdout_start: str) -> str:
    """'train' / 'validation' / 'holdout' for an ISO ET date (boundaries from base_manifest.json)."""
    day = date.fromisoformat(str(et_date)).isoformat()
    if day < validation_start:
        return "train"
    return "validation" if day < holdout_start else "holdout"


# ------------------------------------------------------------------ line conventions

LINE_CONVENTIONS = ("harness", "archive_home_spread", "espn_home_spread", "tr_away_signed")


def to_home_margin_line(value: float, convention: str) -> float:
    """Convert a spread line to the harness convention (+6.5 = home favoured by 6.5).

    - ``archive_home_spread`` / ``espn_home_spread``: negative when home is favoured -> negate.
    - ``tr_away_signed``: teamrankings movement line is AWAY-signed (home_spread = -line), so in the
      harness convention it is the value itself.
    """
    if convention not in LINE_CONVENTIONS:
        raise ValueError(f"unknown line convention {convention!r}")
    number = float(value)
    if convention in ("archive_home_spread", "espn_home_spread"):
        return -number
    return number


# ------------------------------------------------------------------ box helpers


def possessions(fga: float, orb: float, tov: float, fta: float) -> float:
    return float(fga) - float(orb) + float(tov) + 0.44 * float(fta)


def game_possessions(team_a: Mapping[str, float], team_b: Mapping[str, float]) -> float:
    """Possessions per team, averaged over both teams (FGA - ORB + TOV + 0.44 x FTA)."""
    pa = possessions(team_a["fga"], team_a["orb"], team_a["tov"], team_a["fta"])
    pb = possessions(team_b["fga"], team_b["orb"], team_b["tov"], team_b["fta"])
    return (pa + pb) / 2.0


def is_garbage_time(period: int, seconds_left: float, score_diff: float) -> bool:
    """Pinned rule: 4th-quarter play with |diff| >= 25 and 8+ min left, >= 20 with 5-8, >= 15 under 5."""
    if period != 4:
        return False
    diff = abs(score_diff)
    if seconds_left >= 480:
        return diff >= 25
    if seconds_left >= 300:
        return diff >= 20
    return diff >= 15


def is_clutch(period: int, seconds_left: float, score_diff: float) -> bool:
    """Last 5 minutes of the 4th or any OT with |diff| <= 5."""
    return period >= 4 and seconds_left <= 300 and abs(score_diff) <= 5


# ------------------------------------------------------------------ guard self-test CLI


def guard_selftest() -> int:
    banned: list[dict[str, Any]] = [
        {"season_year": 2027},
        {"event_start_utc": "2026-11-21T00:30:00Z"},
        {"event_start_utc": "2026-11-20T19:30:00-0500"},
        {"season_year": 2026, "event_start_utc": "2026-10-25T23:00:00Z"},
        {},
    ]
    for row in banned:
        try:
            assert_prior_season(row)
        except CurrentSeasonOutcomeError:
            continue
        print(f"FAIL: guard accepted {row}")
        return 1
    assert_prior_season({"season_year": 2026, "event_start_utc": "2026-04-12T23:30:00Z"})
    try:
        join_outcomes(
            [{"event_id": "x", "season_year": 2027}],
            [{"event_id": "x", "season_year": 2027, "event_start_utc": "2026-11-21T00:30Z", "home_score": 1}],
        )
    except CurrentSeasonOutcomeError:
        print("guard-selftest ok: synthetic 2026-27 rows refused, 2025-26 row accepted")
        return 0
    print("FAIL: join_outcomes accepted a 2026-27 row")
    return 1


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "guard-selftest":
        raise SystemExit(guard_selftest())
    raise SystemExit("usage: lab_common.py guard-selftest")
