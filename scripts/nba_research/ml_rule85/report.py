"""Scorer for the forward rule of the 2026-11-29 NBA moneyline study, section 8.5.

The rule judges the shadow challengers ``nba-elo-logit-v11`` and ``nba-elo-topband-v5.1`` against
``nba-elo-trend-lr-v5`` on NBA games after 2026-11-28, replayed point in time. Descriptive only: it
never triggers a promotion. The choices made where the rule is silent are in
``outputs/nba/ml_rule85/SCORER_NOTE.md``.

    python scripts/nba_research/ml_rule85/report.py          counts and served parity, no outcomes
    python scripts/nba_research/ml_rule85/report.py read     the single read
    ... read --accept-parity-mismatches                      read despite unexplained served mismatches

Run from the live checkout (it holds ``data/``). Anything that sets a probability against a result
for these games is the read, so only ``read`` calls ``outcomes`` or ``statistics`` on them.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sqlite3
import subprocess
import sys
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from contextlib import closing
from datetime import date, datetime, timedelta
from pathlib import Path
from types import ModuleType
from typing import Any, NamedTuple, NoReturn

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))

from model_prediction.domain import parse_utc, utc_now
from model_prediction.features.base import FeatureStore, GameRecord
from model_prediction.models.learned_market import LearnedMarketArtifact
from model_prediction.validation import build_walk_forward_rows


def _load(key: str, path: Path) -> ModuleType:
    """Load a sibling research script under a unique name (several are called report.py or common.py)."""
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[key] = module
        spec.loader.exec_module(module)
    return sys.modules[key]


# The log-odds test's scoreboard reader, season labels and gap rule; the study's metrics and bootstrap.
fwd = _load("nba_ml_logodds_fwd_report", REPO / "scripts/nba_research/ml_logodds_fwd/report.py")
study = _load("nba_moneyline_accuracy_common", REPO / "scripts/research/nba_moneyline_accuracy/common.py")

CHAMPION = "nba-elo-trend-lr-v5"
CHALLENGERS = ("nba-elo-logit-v11", "nba-elo-topband-v5.1")
MODELS = (CHAMPION, *CHALLENGERS)
ARTIFACT_HASHES = {
    CHAMPION: "4f4ad2d7dce2b4413a6956432457139a0c9ee122e361d45badb0549ab2723340",
    "nba-elo-logit-v11": "2d571d12d83d40e6e568922cd507dec0b7dac8b5232a795d2e2d5f17ade32dd1",
    "nba-elo-topband-v5.1": "3cc2d56a1b00318e4c16fd5aeb024df25755c7a67c4c5a07efe9fec19847a3bb",
}
STUDY_SPEC_SHA256 = "6a9bbdfb5a36858d44776943fc81fcc5e94725a80e30e3c5f4fc24546355baa9"

STUDY_LAST_DAY = "2026-11-28"
FIRST_DAY = "2026-11-29"
MIN_GAMES = 400
# Stored finals dated 2024-01-01 to 2026-11-28 (ET) when this was pinned. Fewer means games were lost.
MIN_HISTORY_TO_STUDY_END = 3767
SAMPLE_RULE = "complete ET dates from FIRST_DAY to max(day before the log-odds read, date of game 400)"
PARITY_TOLERANCE = 1e-6  # the ledger stores six decimals
# Under the git common directory, which every checkout and branch of this repository shares. The read
# log is only visible where the read was taken until it is committed.
MARKER_NAME = "nba-ml-rule85-261204.read-marker"

SCRIPT_REL = "scripts/nba_research/ml_rule85/report.py"
NOTE_REL = "outputs/nba/ml_rule85/SCORER_NOTE.md"
READ_LOG_REL = "outputs/nba/ml_rule85/read_log.jsonl"
RESULT_REL = "outputs/nba/ml_rule85/result.json"
A1_RESULT_REL = "outputs/nba/ml_logodds_fwd/result.json"
STUDY_DOC_REL = "docs/research/nba-moneyline-accuracy-2026-11-29.md"
STUDY_SPEC_REL = "scripts/research/nba_moneyline_accuracy/challengers_spec_261129.json"
STUDY_STAMP_REL = "scripts/research/nba_moneyline_accuracy/challengers_spec_261129.sha256"
# Anything that could move a figure; a dirty file here would decide the single read unseen.
PINNED_PATHS = (
    SCRIPT_REL,
    NOTE_REL,
    STUDY_DOC_REL,
    "scripts/research/nba_moneyline_accuracy",
    "scripts/nba_research/ml_logodds_fwd",
    "outputs/nba/ml_logodds_fwd",
    "src/model_prediction",
    *(f"config/models/{model_id}.json" for model_id in MODELS),
)
DEFAULT_LEDGER = Path("E:/model-prediction-runtime/ledgers/ledgers.db")

# The three models on the last games of the log-odds test's synthetic history, then on one fixed
# top-band input (the synthetic games never reach the stretch).
CANARY: tuple[tuple[float, float, float], ...] = (
    (0.39476068444605783, 0.44768188754868515, 0.39476068444605783),
    (0.425204120283758, 0.453992500668862, 0.425204120283758),
    (0.6901352774297361, 0.6405570330340687, 0.6901352774297361),
    (0.38235282608142324, 0.4181655128437829, 0.38235282608142324),
    (0.6663691784320437, 0.6267323341238783, 0.6663691784320437),
    (0.5987428675305501, 0.5722019906678193, 0.5987428675305501),
    (0.8155843267209528, 0.9465099600786143, 0.8956548457844923),
)
CANARY_BAND_INPUT = {
    "elo_probability": 0.95,
    "trend_gap": 0.0,
    "defensive_trend_gap": 0.0,
    "elo_logit_probability": 2.944,
}
CANARY_TOLERANCE = 1e-9

# The study's locked holdout (2026-02-23 to 2026-11-28), recomputed at the read: a mismatch means the
# stored history has been revised since the study. Reported, not blocking.
HOLDOUT_GAMES = 752
HOLDOUT_FROZEN = {
    CHAMPION: {"brier": 0.193904, "log_loss": 0.572916},
    "nba-elo-logit-v11": {"brier": 0.191512, "log_loss": 0.564971},
    "nba-elo-topband-v5.1": {"brier": 0.192924, "log_loss": 0.569124},
}

Git = Callable[[list[str]], str | None]
Models = Mapping[str, LearnedMarketArtifact]


class Game(NamedTuple):
    """A population game, in tip order. Carries no score."""

    tip: datetime
    event_id: str
    day: str


def refuse(message: str) -> NoReturn:
    raise SystemExit(f"REFUSED: {message}")


def spec_hash() -> str:
    spec = {
        "models": ARTIFACT_HASHES,
        "champion": CHAMPION,
        "study_spec": STUDY_SPEC_SHA256,
        "population": [FIRST_DAY, fwd.SEASON_YEAR, "regular-season", fwd.HISTORY_START],
        "sample": [MIN_GAMES, SAMPLE_RULE],
        "completeness": [fwd.GAP_CHECK_FROM.isoformat(), STUDY_LAST_DAY, MIN_HISTORY_TO_STUDY_END],
        "bootstrap": [study.BOOTSTRAP_DRAWS, study.BOOTSTRAP_SEED, study.EPS],
        "parity": PARITY_TOLERANCE,
        "support": "brier ci95 upper < 0 and log loss delta < 0",
        "parity_block": "a mismatch outside neutral-site games refuses unless accepted and recorded",
    }
    return hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def file_digest(path: Path) -> str:
    """The study's own pin: sha256 with line endings normalised (``challengers.spec_digest``)."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load_models() -> dict[str, LearnedMarketArtifact]:
    """The three frozen artifacts, loaded by serving's own hash-verifying class."""
    out = {m: LearnedMarketArtifact.load(REPO / "config" / "models" / f"{m}.json") for m in MODELS}
    for model_id, artifact in out.items():
        if artifact.hash != ARTIFACT_HASHES[model_id] or artifact.version != model_id:
            refuse(f"{model_id} is not the artifact this scorer was pinned to")
    if out["nba-elo-topband-v5.1"].raw.get("parent_artifact_hash") != out[CHAMPION].hash:
        refuse("the top-band artifact is no longer bound to the champion artifact")
    return out


def _probability(artifact: LearnedMarketArtifact, features: Mapping[str, float]) -> float:
    names = artifact.raw["market_models"]["moneyline"]["feature_names"]
    return artifact.probability("moneyline", {name: features[name] for name in names})


def replay(games: Sequence[GameRecord], last_day: str, models: Models) -> dict[str, dict[str, Any]]:
    """Home-win probability of every model on every stored final up to ``last_day`` (ET). No outcome
    is returned.

    ``build_walk_forward_rows`` builds a date's features from games of earlier ET dates only, which is
    the serving cut, and ``LearnedMarketArtifact.probability`` is the serving arithmetic."""
    usable = [g for g in games if fwd._has_final(g) and fwd._day(g.start) >= fwd.HISTORY_START]
    end = (date.fromisoformat(last_day) + timedelta(days=1)).isoformat()
    built: dict[tuple[Any, ...], list[Any]] = {}
    out: dict[str, dict[str, Any]] = {}
    for model_id, artifact in models.items():
        settings = tuple(artifact.raw.get(k) for k in ("elo_k", "home_advantage", "offseason_regression"))
        if settings not in built:
            built[settings] = build_walk_forward_rows(
                fwd._History(usable),
                "nba",
                end_date=end,
                elo_k=settings[0],
                elo_home_advantage=settings[1],
                elo_offseason_regression=settings[2],
            )
        for row in built[settings]:
            entry = out.setdefault(row.event_id, {"date": row.date})
            entry[model_id] = _probability(artifact, vars(row))
    return out


def canary_values(models: Models) -> list[tuple[float, ...]]:
    got = replay(fwd.canary_games(), "2025-12-31", models)
    values = [tuple(got[key][m] for m in MODELS) for key in sorted(got)[-6:]]
    values.append(tuple(_probability(models[m], CANARY_BAND_INPUT) for m in MODELS))
    return values


def canary_ok(models: Models) -> bool:
    got = canary_values(models)
    return len(got) == len(CANARY) and bool(np.allclose(got, CANARY, rtol=0.0, atol=CANARY_TOLERANCE))


def load_games(data_root: Path) -> list[GameRecord]:
    games = FeatureStore(data_root).load_games("nba")
    if not games:
        refuse(f"no NBA game history under {data_root}: run this from the live checkout")
    return games


def history_to_study_end(games: Sequence[GameRecord]) -> int:
    return sum(fwd.HISTORY_START <= fwd._day(g.start) <= STUDY_LAST_DAY and fwd._has_final(g) for g in games)


def population(
    games: Sequence[GameRecord], listed: Sequence[Any], as_of: datetime
) -> tuple[list[Game], list[Game], Counter]:
    """(2026-27 regular-season games from FIRST_DAY with a final, those tipped without one, exclusions)."""
    finals = {g.event_id: g for g in games if fwd._has_final(g)}
    known: dict[str, Any] = {}
    for item in sorted(listed, key=lambda e: e.start):
        known[item.event_id] = item  # a rescheduled game is listed twice; the later start stands
    for game in games:
        if game.event_id in finals or game.event_id not in known:
            known[game.event_id] = game
    settled: list[Game] = []
    unsettled: list[Game] = []
    excluded: Counter = Counter()
    for event_id, item in known.items():
        final = finals.get(event_id)
        labels = final or item
        tip = labels.start
        entry = Game(tip, event_id, fwd._day(tip))
        if tip >= as_of or entry.day < FIRST_DAY:
            continue
        problem = fwd._label_problem(labels.season_type, labels.season_year, labels.competition_type)
        if problem:
            excluded[problem] += 1
        elif final is None and getattr(item, "off", False):
            excluded["POSTPONED_OR_CANCELED"] += 1
        elif final is None:
            unsettled.append(entry)
        else:
            settled.append(entry)
    return sorted(settled), sorted(unsettled), excluded


def sample_of(settled: Sequence[Game], a1_day: str | None) -> tuple[list[Game], str] | None:
    """(sample, last date it may reach), or None while either trigger is unmet.

    The date is fixed by the two triggers, not by when the read is run: every game up to the day
    before the log-odds read, or up to the date of the 400th game if that is later."""
    if len(settled) < MIN_GAMES or a1_day is None:
        return None
    before_a1 = (date.fromisoformat(a1_day) - timedelta(days=1)).isoformat()
    cut = max(before_a1, settled[MIN_GAMES - 1].day)
    return [g for g in settled if g.day <= cut], cut


def served_rows(ledger: Path) -> list[dict[str, Any]]:
    """Flat moneyline rows of the three models. Only decision-time columns: no result, no score."""
    if not ledger.is_file():
        refuse(f"no ledger at {ledger}: the cross-check against served rows cannot be made")
    marks = ",".join("?" * len(MODELS))
    query = (
        "select pick_id, event_id, model_id, model_artifact_hash, event_start_utc, created_at_utc, "
        "selection, model_probability from ledger_records "
        f"where ledger_tier = 'flat' and market_type = 'moneyline' and model_id in ({marks})"
    )
    try:
        with closing(sqlite3.connect(ledger.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
            connection.row_factory = sqlite3.Row
            return [dict(row) for row in connection.execute(query, MODELS)]
    except sqlite3.Error as error:
        refuse(f"the ledger could not be read ({error})")


def neutral_events(raw_root: Path, days: Sequence[str]) -> set[str]:
    """Events a stored scoreboard flags neutral-site. Serving uses a venue-neutral Elo there."""
    found: set[str] = set()
    for day in days:
        try:
            events = json.loads((raw_root / day / "scores_nba.json").read_text(encoding="utf-8"))["events"]
            found.update(
                str(e["id"]) for e in events if (e.get("competitions") or [{}])[0].get("neutralSite")
            )
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue  # unreadable files are reported by the gap check
    return found


def parity(
    replayed: Mapping[str, Mapping[str, Any]],
    served: Sequence[Mapping[str, Any]],
    sample: Sequence[Game],
    neutral: Collection[str],
) -> dict[str, Any]:
    """Replayed against served home-win probability, on each game's latest row written before tip."""
    tips = {g.event_id: g.tip for g in sample}
    latest: dict[tuple[str, str], tuple[tuple[datetime, str], Mapping[str, Any]]] = {}
    for row in served:
        event_id = str(row["event_id"])
        if event_id not in tips:
            continue
        created = parse_utc(str(row["created_at_utc"]))
        if created >= tips[event_id]:
            continue
        key = (event_id, str(row["model_id"]))
        order = (created, str(row["pick_id"]))
        if key not in latest or order > latest[key][0]:
            latest[key] = (order, row)
    out: dict[str, Any] = {}
    for model_id in MODELS:
        counts: Counter = Counter()
        gaps: list[float] = []
        mismatches: list[dict[str, Any]] = []
        for game in sample:
            found = latest.get((game.event_id, model_id))
            if found is None:
                counts["games_without_a_served_row"] += 1
                continue
            row = found[1]
            if row["model_artifact_hash"] != ARTIFACT_HASHES[model_id]:
                counts["rows_from_another_artifact"] += 1
                continue
            if row["selection"] not in ("home", "away") or row["model_probability"] is None:
                counts["rows_unreadable"] += 1
                continue
            if game.event_id not in replayed:
                counts["games_not_replayed"] += 1
                continue
            p = float(row["model_probability"])
            gap = abs((p if row["selection"] == "home" else 1.0 - p) - replayed[game.event_id][model_id])
            gaps.append(gap)
            if gap > PARITY_TOLERANCE:
                reason = "NEUTRAL_SITE" if game.event_id in neutral else "OTHER"
                counts[f"mismatched_{reason}"] += 1
                mismatches.append(
                    {"event_id": game.event_id, "date": game.day, "gap": round(gap, 6), "reason": reason}
                )
        mismatches.sort(key=lambda m: (m["reason"] == "NEUTRAL_SITE", -m["gap"], m["event_id"]))
        out[model_id] = {
            "compared": len(gaps),
            "matched": sum(g <= PARITY_TOLERANCE for g in gaps),
            "max_abs_gap": max(gaps, default=None),
            **dict(sorted(counts.items())),
            "mismatches": mismatches,
        }
    return out


def unexplained(check: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Parity mismatches that the neutral-site difference does not account for."""
    return [
        {"model_id": model_id, **item}
        for model_id in MODELS
        for item in check[model_id]["mismatches"]
        if item["reason"] != "NEUTRAL_SITE"
    ]


def gaps(
    games: Sequence[GameRecord],
    listed: Sequence[Any],
    missing: Collection[str],
    served: Sequence[Mapping[str, Any]],
    as_of: datetime,
    through: str,
) -> dict[str, list[str]]:
    """What is not there up to ``through`` (ET): scoreboard files, finals, and games the ledger served
    that neither the store nor any scoreboard accounts for."""
    holes = fwd.cohort(games, listed, as_of)[2]
    finals = {g.event_id for g in games if fwd._has_final(g)}
    seen = {item.event_id for item in listed} | {g.event_id for g in games}
    lost = {
        str(row["event_id"])
        for row in served
        if str(row["event_id"]) not in finals
        and str(row["event_id"]) not in seen
        and FIRST_DAY <= fwd._day(parse_utc(str(row["event_start_utc"]))) <= through
    }
    return {
        "missing_scoreboard_dates": sorted(d for d in missing if d <= through),
        "missing_final_dates": sorted({fwd._day(tip) for tip in holes if fwd._day(tip) <= through}),
        "served_games_not_found": sorted(lost),
    }


def _git(args: list[str]) -> str | None:
    done = subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=False)
    return done.stdout.strip() if done.returncode == 0 else None


def a1_read(git: Git) -> tuple[str | None, str]:
    """(ET date of the log-odds test's single read, note). It counts only when its result file is
    committed here, unchanged, with status READ. Nothing else in that file is used."""
    path = REPO / A1_RESULT_REL
    if not path.is_file():
        if git(["log", "--all", "-1", "--format=%H", "--", A1_RESULT_REL]):
            return None, "its result is committed on another branch but is not in this checkout"
        return None, "no result file: the log-odds test has not been read"
    if git(["status", "--porcelain", "--", A1_RESULT_REL]) != "" or not git(
        ["log", "-1", "--format=%H", "--", A1_RESULT_REL]
    ):
        return None, "its result file is not committed cleanly (or git could not be asked)"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload["status"] != "READ":
            return None, "its result file does not record a read"
        return fwd._day(parse_utc(str(payload["as_of"]))), "read and committed"
    except (OSError, ValueError, KeyError, TypeError):
        return None, "its result file could not be understood"


def marker_path(git: Git) -> Path:
    common = git(["rev-parse", "--git-common-dir"])
    if not common:
        refuse("git could not name its common directory, so the shared read marker cannot be checked")
    return (REPO / common).resolve() / MARKER_NAME  # git answers relative to REPO in a main checkout


def guard(git: Git) -> str:
    """Refuse a repeated or unpinned read before anything else happens. Returns HEAD."""
    if (REPO / READ_LOG_REL).exists() or (REPO / RESULT_REL).exists():
        refuse(f"the single read was already taken: see {(REPO / RESULT_REL).parent}")
    marker = marker_path(git)
    if marker.exists():
        refuse(f"the single read was already taken from some checkout: shared marker {marker}")
    for rel in (READ_LOG_REL, RESULT_REL):
        committed = git(["log", "--all", "-1", "--format=%H", "--", rel])
        if committed is None or committed:
            refuse("the single read was already committed on some branch, or git could not be asked")
    if git(["ls-files", "--error-unmatch", SCRIPT_REL, NOTE_REL, STUDY_SPEC_REL, STUDY_STAMP_REL]) is None:
        refuse("the scorer, its note and the study spec must be committed before the read")
    dirty = git(["status", "--porcelain", "--", *PINNED_PATHS])
    if dirty != "":
        refuse(f"uncommitted changes under the pinned paths, or git could not be asked: {dirty}")
    stamp = (REPO / STUDY_STAMP_REL).read_text(encoding="utf-8").split()[0]
    if not (stamp == STUDY_SPEC_SHA256 == file_digest(REPO / STUDY_SPEC_REL)):
        refuse("the study spec no longer matches its pinned sha256")
    if spec_hash() not in (REPO / NOTE_REL).read_text(encoding="utf-8"):
        refuse("the scorer's frozen constants no longer match SCORER_NOTE.md")
    head = git(["rev-parse", "HEAD"])
    if not head:
        refuse("git could not name HEAD")
    return head


def _scoreboards(data_root: Path, as_of: datetime) -> tuple[list[Any], list[str], list[str], list[str]]:
    days = fwd._days(fwd.GAP_CHECK_FROM, as_of.astimezone(fwd.EASTERN).date())
    return (days, *fwd.read_scoreboards(data_root / "raw" / "nba", days))


def _through(last: str) -> str:
    """Games after the regular season feed nothing the sample uses."""
    return min(last, fwd._day(fwd.LAST_TIP))


def status(data_root: Path, ledger: Path, git: Git = _git) -> dict[str, Any]:
    """Counts, dates, exclusion reasons and served parity. Sets nothing against a result."""
    models = load_models()
    games = load_games(data_root)
    as_of = utc_now()
    days, listed, missing, empty = _scoreboards(data_root, as_of)
    settled, unsettled, excluded = population(games, listed, as_of)
    today = fwd._day(as_of)
    yesterday = (date.fromisoformat(today) - timedelta(days=1)).isoformat()
    served = served_rows(ledger)
    a1_day, a1_note = a1_read(git)
    fixed = sample_of(settled, a1_day)
    replayed = replay(games, settled[-1].day, models) if settled else {}
    check = parity(replayed, served, settled, neutral_events(data_root / "raw" / "nba", days))
    return {
        "as_of": as_of.isoformat(),
        "spec_hash": spec_hash(),
        "read_taken": any(p.exists() for p in (REPO / READ_LOG_REL, REPO / RESULT_REL, marker_path(git))),
        "settled_games": len(settled),
        "settled_games_needed": MIN_GAMES,
        "settled_dates": len({g.day for g in settled}),
        "first_settled_date": settled[0].day if settled else None,
        "last_settled_date": settled[-1].day if settled else None,
        "tipped_without_a_final": len(unsettled),
        "excluded": dict(sorted(excluded.items())),
        "log_odds_test": {"read_date": a1_day, "note": a1_note},
        "both_triggers_met": fixed is not None,
        "sample": None
        if fixed is None
        else {"games": len(fixed[0]), "last_date": max(g.day for g in fixed[0]), "cut": fixed[1]},
        "history_games_to_2026_11_28": history_to_study_end(games),
        "history_games_floor": MIN_HISTORY_TO_STUDY_END,
        "code_matches_canary": canary_ok(models),
        **gaps(games, listed, missing, served, as_of, _through(yesterday)),
        "empty_scoreboard_dates": sorted(d for d in empty if d <= _through(today)),
        "unexplained_parity_mismatches": len(unexplained(check)),
        "served_parity": check,
    }


def outcomes(games: Sequence[GameRecord], sample: Sequence[Game]) -> dict[str, int]:
    wanted = {g.event_id for g in sample}
    return {g.event_id: int(g.home_score > g.away_score) for g in games if g.event_id in wanted}


def supports(comparison: Mapping[str, Any]) -> bool:
    """Section 8.5: the Brier interval excludes zero in the good direction (the challenger is lower)
    and the log-loss difference has the same sign."""
    return comparison["brier"]["ci95"][1] < 0 and comparison["log_loss"]["delta"] < 0


def statistics(
    replayed: Mapping[str, Mapping[str, Any]], results: Mapping[str, int], sample: Sequence[Game]
) -> dict[str, Any]:
    ids = [g.event_id for g in sample]
    dates = [replayed[i]["date"] for i in ids]
    y = [results[i] for i in ids]
    p = {m: [replayed[i][m] for i in ids] for m in MODELS}
    out: dict[str, Any] = {"models": {}, "against_champion": {}}
    for model_id in MODELS:
        out["models"][model_id] = {
            **study.metrics(p[model_id], y),
            "calibration": study.calibration_line(p[model_id], y),
            "expected_calibration_error": study.ece(p[model_id], y),
            "favourite_bands": study.favorite_reliability(p[model_id], y),
        }
    for model_id in CHALLENGERS:
        comparison = study.paired_block_bootstrap(dates, y, p[model_id], p[CHAMPION])
        comparison["verdict"] = "FORWARD_SUPPORT" if supports(comparison) else "NO_FORWARD_SUPPORT"
        out["against_champion"][model_id] = comparison
    return out


def rehearse(games: Sequence[GameRecord], models: Models) -> tuple[bool, dict[str, Any]]:
    """The whole scoring path on the study's holdout games, run while a failure still costs nothing:
    (whether the study's holdout figures still reproduce, the statistics). Only games to
    ``STUDY_LAST_DAY`` are passed on."""
    early = [g for g in games if fwd._day(g.start) <= STUDY_LAST_DAY]
    replayed = replay(early, STUDY_LAST_DAY, models)
    part = [Game(g.start, g.event_id, fwd._day(g.start)) for g in early if g.event_id in replayed]
    part = [g for g in part if fwd.HOLDOUT[0] <= g.day <= fwd.HOLDOUT[1]]
    if not part:
        refuse("no study holdout game to rehearse the scoring on")
    out = statistics(replayed, outcomes(early, part), part)
    reproduces = len(part) == HOLDOUT_GAMES and all(
        abs(out["models"][model_id][name] - value) <= 1e-6
        for model_id, frozen in HOLDOUT_FROZEN.items()
        for name, value in frozen.items()
    )
    return reproduces, out


def serialise(out: Mapping[str, Any]) -> str:
    return json.dumps(out, indent=2, sort_keys=True) + "\n"


def probe_result_write(text: str) -> None:
    """Try the write-once path on a throwaway file beside the result, before anything is spent."""
    probe = (REPO / RESULT_REL).with_name(f"write_probe_{os.getpid()}.json")
    try:
        probe.parent.mkdir(parents=True, exist_ok=True)
        fwd._write_once(probe, text)
    except OSError as error:
        refuse(f"a file cannot be written beside {RESULT_REL} ({error})")
    finally:
        probe.unlink(missing_ok=True)
        probe.with_suffix(".tmp").unlink(missing_ok=True)


def take_read(marker: Path, line: Mapping[str, Any]) -> None:
    """Create the shared marker (exclusively) and this checkout's read log, before any figure exists,
    so that neither a crash while scoring nor another checkout can buy a second look."""
    text = json.dumps(line, sort_keys=True) + "\n"
    try:
        handle = marker.open("x", encoding="utf-8", newline="\n")
    except FileExistsError:
        refuse(f"another checkout has just taken the single read: shared marker {marker}")
    log = REPO / READ_LOG_REL
    try:
        with handle:
            handle.write(text)
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("x", encoding="utf-8", newline="\n") as record:
            record.write(text)
    except BaseException:
        if not log.exists():  # nothing was logged or scored, so nothing is spent
            marker.unlink(missing_ok=True)
        raise


def write_result(text: str) -> None:
    """The read is spent by now: if the file cannot be written, print the result rather than lose it."""
    try:
        fwd._write_once(REPO / RESULT_REL, text)
    except (OSError, MemoryError) as error:
        print(text, end="", flush=True)
        raise SystemExit(
            f"THE READ IS SPENT and writing {RESULT_REL} failed ({error}). The result is printed above: "
            "save it there and commit it with read_log.jsonl."
        ) from None


def read(
    data_root: Path, ledger: Path, git: Git = _git, *, accept_parity_mismatches: bool = False
) -> dict[str, Any]:
    """The single read. Every refusal comes before the read log; the log comes before any figure for a
    game after the study."""
    head = guard(git)
    models = load_models()
    a1_day, a1_note = a1_read(git)
    if a1_day is None:
        refuse(f"the read is held until the log-odds moneyline test has been read: {a1_note}")
    games = load_games(data_root)
    kept = history_to_study_end(games)
    if kept < MIN_HISTORY_TO_STUDY_END:
        refuse(
            f"games are missing from the history: {kept} to {STUDY_LAST_DAY}, pinned {MIN_HISTORY_TO_STUDY_END}"
        )
    as_of = utc_now()
    days, listed, missing, empty = _scoreboards(data_root, as_of)
    settled, _, excluded = population(games, listed, as_of)
    fixed = sample_of(settled, a1_day)
    if fixed is None:
        refuse(f"{len(settled)} games after {STUDY_LAST_DAY} have settled; the rule needs {MIN_GAMES}")
    sample, cut = fixed
    if cut >= fwd._day(as_of):
        refuse(f"the sample runs through {cut}, which is not over yet")
    served = served_rows(ledger)
    absent = gaps(games, listed, missing, served, as_of, _through(cut))
    if any(absent.values()):
        refuse(f"games or finals are missing, backfill them and run again: {json.dumps(absent)}")
    if not canary_ok(models):
        refuse("the replay code no longer reproduces its canary values")
    replayed = replay(games, sample[-1].day, models)
    if any(g.event_id not in replayed for g in sample):
        refuse("the replay does not cover every sample game")
    check = parity(replayed, served, sample, neutral_events(data_root / "raw" / "nba", days))
    unchecked = [m for m in MODELS if not check[m]["compared"]]
    if unchecked:
        refuse(f"no served Flat row to cross-check against for: {', '.join(unchecked)}")

    loose = unexplained(check)
    if loose and not accept_parity_mismatches:
        refuse(
            f"{len(loose)} served rows differ from the replay outside neutral-site games, first "
            f"{json.dumps(loose[:5])}: explain or repair them, or pass --accept-parity-mismatches to read "
            "anyway and record them"
        )

    reproduces, rehearsal = rehearse(games, models)
    line = {
        "read_at_utc": utc_now().isoformat(),
        "head": head,
        "spec_hash": spec_hash(),
        "accept_parity_mismatches": accept_parity_mismatches,
        "accepted_parity_mismatches": loose,
    }
    known = {
        **line,
        "log_odds_test_read_date": a1_day,
        "sample_games": len(sample),
        "sample_dates": len({g.day for g in sample}),
        "sample_first_date": sample[0].day,
        "sample_last_date": sample[-1].day,
        "excluded": dict(sorted(excluded.items())),
        "empty_scoreboard_dates": sorted(d for d in empty if d <= _through(cut)),
        "history_reproduces_study_holdout": reproduces,
        "served_parity": check,
        "effect": "informs a future operator decision only; never triggers a promotion",
    }
    probe_result_write(serialise({**known, "statistics": rehearsal}))

    take_read(marker_path(git), line)
    results = outcomes(games, sample)
    digest = "".join(f"{g.event_id}:{results[g.event_id]};" for g in sample)
    out = {
        **known,
        "sample_sha256": hashlib.sha256(digest.encode()).hexdigest(),
        "statistics": statistics(replayed, results, sample),
    }
    write_result(serialise(out))
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", nargs="?", choices=("status", "read"), default="status")
    parser.add_argument("--data-root", type=Path, help="status only: read game data from here")
    parser.add_argument("--ledger", type=Path, help="status only: read served rows from this ledger")
    parser.add_argument(
        "--accept-parity-mismatches",
        action="store_true",
        help="read only: read although served rows differ from the replay; they are recorded",
    )
    args = parser.parse_args(argv)
    if args.command == "status":
        if args.accept_parity_mismatches:
            refuse("--accept-parity-mismatches belongs to the read")
        out = status(args.data_root or REPO / "data", args.ledger or DEFAULT_LEDGER)
        print(serialise(out), end="")
        return 0
    if args.data_root or args.ledger:
        refuse("the read takes this checkout's data and the runtime ledger; no path may be chosen")
    out = read(REPO / "data", DEFAULT_LEDGER, accept_parity_mismatches=args.accept_parity_mismatches)
    print(serialise(out), end="")
    print(f"written to {REPO / RESULT_REL}: commit it with read_log.jsonl", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
