"""Forward test: NBA moneyline priced from the anchor spread line against ``nba-elo-trend-lr-v5``.

Spec: ``outputs/nba/ml_line_fwd/PREREG_DRAFT.md``. PENDING OPERATOR APPROVAL: no approval file exists,
and without one the read refuses. Research only; nothing here serves or promotes.

    python scripts/nba_research/ml_line_fwd/report.py                        # counts only
    ... report.py counts --data-root E:/MP/data                              # counts, from a worktree
    ... report.py counts --data-root E:/MP/data --since 2026-11-21           # capture-coverage dry check
    ... report.py read --allow-outcomes                                      # the single read

``counts`` reads scoreboard listings (no score), ESPN odds captures and, of the v5 Flat rows, identity and
time columns plus two yes/no facts taken from status and payload (withdrawn, backfill). It loads no game
history, selects no model probability and prices nothing. ``read`` is the only path that loads finals.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sqlite3
import sys
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from contextlib import closing
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from statistics import NormalDist
from types import ModuleType
from typing import Any, NamedTuple, NoReturn

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))

import model_prediction
from model_prediction.domain import parse_utc, utc_now
from model_prediction.features.base import FeatureStore, GameRecord
from model_prediction.models.nba_anchor_v10 import AnchorQuote, CapturedAnchorSource
from model_prediction.nba_v10_forward import anchor_mean
from model_prediction.nba_v10_g2 import ConsensusCapture, load_consensus_captures
from model_prediction.runtime_paths import RuntimePaths

# The shared virtualenv also resolves the live tree; scoring with another checkout's code is not this test.
if not Path(model_prediction.__file__).resolve().is_relative_to(REPO):
    raise ImportError(f"model_prediction resolved outside this checkout: {model_prediction.__file__}")


def _load(key: str, rel: str) -> ModuleType:
    """Load a sibling research script under a unique name (several are called report.py or common.py)."""
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, REPO / rel)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[key] = module
        spec.loader.exec_module(module)
    return sys.modules[key]


GUARD_REL = "scripts/ncaab_research/sealed_guard.py"
FWD_REL = "scripts/nba_research/ml_logodds_fwd/report.py"
STUDY_REL = "scripts/research/nba_moneyline_accuracy/common.py"
guard = _load("nba_line_fwd_sealed_guard", GUARD_REL)
# The log-odds test's scoreboard reader, season labels, gap rule, v5 replay and canary.
fwd = _load("nba_ml_logodds_fwd_report", FWD_REL)
study = _load("nba_moneyline_accuracy_common", STUDY_REL)

# --------------------------------------------------------------------------- frozen rules
LINE_SIGMA = 12.475780760081138  # margin-to-win width, fitted by the NBA-2 study on 2016-17 to 2018-19
ANCHOR_SIGMA = 13.792  # nba-anchor-v10's spread width: turns the devigged price pair into a mean
DECISION_LEAD = timedelta(minutes=60)
MAX_CAPTURE_AGE = timedelta(minutes=90)
# A capture whose own start is further than this from the game's tip describes another night.
RESCHEDULE_GAP = timedelta(hours=12)
CHAMPION = "nba-elo-trend-lr-v5"
CHAMPION_HASH = "4f4ad2d7dce2b4413a6956432457139a0c9ee122e361d45badb0549ab2723340"
# Superseded rows were real decisions later replaced. Removed or archived rows were withdrawn from the ledger.
USABLE_STATUSES = ("open", "settled", "superseded")
# ``forecast --force`` stamps a row one second before the start however late it is written, and the NBA
# moneyline path marks it no other way.
FORCE_STAMP_LEAD = timedelta(seconds=1)
FIRST_DAY_FLOOR = "2026-12-05"  # the ET date after the draft was committed
READ_NOT_BEFORE = datetime(2027, 5, 2, 4, tzinfo=UTC)  # 00:00 ET on 2027-05-02
MIN_GAMES = 600
MIN_DATES = 80
MIN_CAPTURE_SHARE = 0.90
PARITY_TOLERANCE = 1e-6
# Anchor construction and candidate at a fixed input; moved numbers mean the served arithmetic changed.
LINE_CANARY = (5.5, 0.45, 7.23312129582518, 0.7189661585745559)  # line, p_low, mean, probability
CANARY_TOLERANCE = 1e-9
# The study's live-capture window, already read by NBA-2: the rehearsal. Nothing past the cut is passed on.
REHEARSAL_DAYS = ("2026-11-21", "2026-12-02")
REHEARSAL_CUT = datetime(2026, 12, 4, tzinfo=UTC)
REHEARSAL_PUBLISHED = {"n": 86, "candidate_brier": 0.2510, "reference_brier": 0.2461}

NAME = "nba_ml_line_fwd"  # the shared marker: <git common dir>/sealed_reads/<NAME>.json
SCRIPT_REL = "scripts/nba_research/ml_line_fwd/report.py"
OUT_REL = "outputs/nba/ml_line_fwd"
SPEC_REL = f"{OUT_REL}/PREREG_DRAFT.md"
APPROVAL_REL = f"{OUT_REL}/APPROVAL.json"  # written and committed only on the operator's approval
READ_LOG_REL = f"{OUT_REL}/read_log.jsonl"
RESULT_REL = f"{OUT_REL}/result.json"
PREREQUISITES = {
    "log_odds_test": "outputs/nba/ml_logodds_fwd/result.json",
    "injury_side_test": "outputs/nba/v10_injury_side/result.json",
}
PINNED_PATHS = (
    SCRIPT_REL,
    SPEC_REL,
    APPROVAL_REL,
    GUARD_REL,
    "scripts/nba_research/ml_logodds_fwd",
    "scripts/research/nba_moneyline_accuracy",
    "src/model_prediction",
)
RUNTIME = Path("E:/model-prediction-runtime")


class Game(NamedTuple):
    """A population game. Carries no score."""

    tip: datetime
    event_id: str
    day: str
    final: bool


def refuse(message: str) -> NoReturn:
    raise SystemExit(f"REFUSED: {message}")


def spec_hash() -> str:
    spec = {
        "candidate": [LINE_SIGMA, ANCHOR_SIGMA, DECISION_LEAD.total_seconds(), MAX_CAPTURE_AGE.total_seconds()],
        "reschedule_gap": RESCHEDULE_GAP.total_seconds(),
        "reference": [CHAMPION, CHAMPION_HASH, "latest pre-tip flat moneyline row, replay where unusable",
                      list(USABLE_STATUSES), "backfill rows unusable", FORCE_STAMP_LEAD.total_seconds()],
        "population": [FIRST_DAY_FLOOR,
                       "or the ET date after approved_on (the ET date git first saw that approval content), if later",
                       fwd.SEASON_YEAR, "regular-season", fwd.LAST_TIP.isoformat()],
        "read": [READ_NOT_BEFORE.isoformat(), sorted(PREREQUISITES.values())],
        "gates": [MIN_GAMES, MIN_DATES, MIN_CAPTURE_SHARE, "spent when unmet"],
        "completeness": [fwd.GAP_CHECK_FROM.isoformat(), fwd.HISTORY_START, fwd.FREEZE_LAST_DATE,
                         fwd.MIN_HISTORY_AT_FREEZE],
        "bootstrap": [study.BOOTSTRAP_DRAWS, study.BOOTSTRAP_SEED, study.EPS],
        "verdict": "FAIL if either delta >= 0; PASS if both ci95 uppers < 0; else NOT_CONFIRMED",
    }  # fmt: skip
    return hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


# --------------------------------------------------------------------------- inputs
def population(
    games: Sequence[GameRecord], listed: Sequence[Any], as_of: datetime, first_day: str
) -> tuple[list[Game], Counter]:
    """(2026-27 regular-season games from ``first_day`` (ET) tipped by ``as_of``, exclusion counts)."""
    finals = {g.event_id: g for g in games if fwd._has_final(g)}
    known: dict[str, Any] = {}
    for item in sorted(listed, key=lambda e: e.start):
        known[item.event_id] = item  # a rescheduled game is listed twice; the later start stands
    for game in games:
        if game.event_id in finals or game.event_id not in known:
            known[game.event_id] = game
    out: list[Game] = []
    excluded: Counter = Counter()
    for event_id, item in known.items():
        final = finals.get(event_id)
        labels = final or item
        tip = labels.start
        day = fwd._day(tip)
        if tip >= min(as_of, fwd.LAST_TIP) or day < first_day:
            continue
        problem = fwd._label_problem(labels.season_type, labels.season_year, labels.competition_type)
        if problem:
            excluded[problem] += 1
        elif final is None and getattr(item, "off", False):
            excluded["POSTPONED_OR_CANCELED"] += 1
        else:
            out.append(Game(tip, event_id, day, final is not None))
    return sorted(out), excluded


def load_captures(runtime: Path, first_day: str) -> tuple[dict[tuple[str, str], list[ConsensusCapture]], dict]:
    earliest = (date.fromisoformat(first_day) - timedelta(days=1)).isoformat()
    files = sorted(
        p for p in (runtime / "odds" / "nba").glob("*/espn_odds.jsonl") if p.parent.name >= earliest
    )
    return load_consensus_captures(files)


def decision_mean(
    captures: Mapping[tuple[str, str], Sequence[ConsensusCapture]], game: Game
) -> tuple[float | None, str | None]:
    """The served anchor mean of the latest spread consensus observed from tip - 150 to tip - 60 minutes,
    or (None, why there is none)."""
    found = captures.get((game.event_id, "spread"), ())
    if not found:
        return None, "NO_SPREAD_CONSENSUS_CAPTURED"
    same_night = [c for c in found if abs(c.event_start_utc - game.tip) <= RESCHEDULE_GAP]
    if not same_night:
        return None, "CAPTURES_FOR_ANOTHER_START"
    quotes = [
        AnchorQuote(
            game.event_id,
            "spread",
            anchor_mean(c.line, c.p_low, ANCHOR_SIGMA),
            "espn_consensus_devig",
            c.observed_at_utc.isoformat(),
            benchmark_only=False,
        )
        for c in same_night
    ]
    source = CapturedAnchorSource({(game.event_id, "spread"): quotes}, max_age=MAX_CAPTURE_AGE)
    quote = source.anchor(game.event_id, "spread", game.tip - DECISION_LEAD)
    return (None, "NO_CAPTURE_IN_WINDOW") if quote is None else (quote.line, None)


def candidate_probability(mean: float) -> float:
    return NormalDist().cdf(mean / LINE_SIGMA)


def canary_ok() -> bool:
    line, p_low, mean, probability = LINE_CANARY
    got = anchor_mean(line, p_low, ANCHOR_SIGMA)
    return (
        abs(got - mean) <= CANARY_TOLERANCE
        and abs(candidate_probability(got) - probability) <= CANARY_TOLERANCE
        and fwd.canary_ok()
    )


def ledger_rows(runtime: Path, *, with_probability: bool) -> list[dict[str, Any]]:
    """v5 Flat moneyline rows, never a result or a return. Of the status and the payload only two yes/no
    facts are taken: whether the row is still a decision of record, and whether it is marked a backfill."""
    ledger = RuntimePaths(repo_root=REPO, runtime_root=runtime).ledgers_db
    if not ledger.is_file():
        refuse(f"no ledger at {ledger}")
    probability = ", model_probability" if with_probability else ""
    usable = ", ".join(f"'{status}'" for status in USABLE_STATUSES)
    flagged = (
        "case when json_valid(decision_payload_json) then "
        "lower(coalesce(json_extract(decision_payload_json, '$.is_backfill'), '')) in ('true', '1') "
        "or instr(lower(coalesce(json_extract(decision_payload_json, '$.record_source'), '')), 'backfill') > 0 "
        "else 0 end"
    )
    query = (
        "select pick_id, event_id, model_artifact_hash, event_start_utc, created_at_utc, selection, "
        f"lower(coalesce(status, '')) in ({usable}) as of_record, {flagged} as flagged_backfill, "
        f"model_probability is not null as has_probability{probability} from ledger_records "
        "where ledger_tier = 'flat' and market_type = 'moneyline' and model_id = ?"
    )
    try:
        with closing(sqlite3.connect(ledger.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
            connection.row_factory = sqlite3.Row
            return [dict(row) for row in connection.execute(query, (CHAMPION,))]
    except sqlite3.Error as error:
        refuse(f"the ledger could not be read ({error})")


def row_time(row: Mapping[str, Any], column: str) -> datetime:
    try:
        return parse_utc(str(row[column] or ""))
    except (TypeError, ValueError):
        refuse(f"ledger row {row['pick_id']} has no usable {column}: explain or repair it, then run again")


def is_backfill(row: Mapping[str, Any], created: datetime) -> bool:
    """Whether ``created`` cannot be trusted as the time the row was written."""
    lead = row_time(row, "event_start_utc") - created
    return bool(row["flagged_backfill"]) or timedelta(0) < lead <= FORCE_STAMP_LEAD


def reference_rows(
    rows: Sequence[Mapping[str, Any]], games: Sequence[Game]
) -> dict[str, tuple[Mapping[str, Any] | None, str | None]]:
    """Per game: v5's latest row stamped before tip, or why the replay has to stand in. An unusable latest
    row is not replaced by an earlier one.

    A max-scan on parsed times: the ledger mixes UTC and offset spellings, and keeps retired rows."""
    tips = {g.event_id: g.tip for g in games}
    latest: dict[str, tuple[tuple[datetime, str], Mapping[str, Any]]] = {}
    for row in rows:
        event_id = str(row["event_id"])
        if event_id not in tips:
            continue
        created = row_time(row, "created_at_utc")
        if created >= tips[event_id]:
            continue
        order = (created, str(row["pick_id"]))
        if event_id not in latest or order > latest[event_id][0]:
            latest[event_id] = (order, row)
    out: dict[str, tuple[Mapping[str, Any] | None, str | None]] = {}
    for event_id in tips:
        if event_id not in latest:
            out[event_id] = (None, "NO_PRE_TIP_ROW")
            continue
        (created, _), row = latest[event_id]
        if is_backfill(row, created):
            out[event_id] = (None, "ROW_FROM_BACKFILL")
        elif not row["of_record"]:
            out[event_id] = (None, "ROW_WITHDRAWN")
        elif row["model_artifact_hash"] != CHAMPION_HASH:
            out[event_id] = (None, "ROW_FROM_ANOTHER_ARTIFACT")
        elif row["selection"] not in ("home", "away") or not row["has_probability"]:
            out[event_id] = (None, "ROW_UNREADABLE")
        else:
            out[event_id] = (row, None)
    return out


def home_probability(row: Mapping[str, Any]) -> float:
    p = float(row["model_probability"])
    return p if row["selection"] == "home" else 1.0 - p


# --------------------------------------------------------------------------- counts
def coverage(
    games: Sequence[Game],
    captures: Mapping[tuple[str, str], Sequence[ConsensusCapture]],
    references: Mapping[str, tuple[Any, str | None]],
) -> dict[str, Any]:
    why = {g.event_id: decision_mean(captures, g)[1] for g in games}
    captured = [g for g in games if why[g.event_id] is None]
    share = len(captured) / len(games) if games else None
    dates = len({g.day for g in captured})
    return {
        "population_games": len(games),
        "population_dates": len({g.day for g in games}),
        "first_date": games[0].day if games else None,
        "last_date": games[-1].day if games else None,
        "games_with_decision_capture": len(captured),
        "dates_with_decision_capture": dates,
        "capture_share": None if share is None else round(share, 4),
        "without_decision_capture": dict(sorted(Counter(r for r in why.values() if r).items())),
        "dates_without_decision_capture": dict(sorted(Counter(g.day for g in games if why[g.event_id]).items())),
        "reference_from_served_row": sum(references[g.event_id][0] is not None for g in captured),
        "reference_needs_replay": dict(
            sorted(Counter(references[g.event_id][1] for g in captured if references[g.event_id][1]).items())
        ),
        "gates": {
            "games": [len(captured), MIN_GAMES],
            "dates": [dates, MIN_DATES],
            "capture_share": [None if share is None else round(share, 4), MIN_CAPTURE_SHARE],
            "met": len(captured) >= MIN_GAMES and dates >= MIN_DATES and share >= MIN_CAPTURE_SHARE
            if games
            else False,
        },
    }


def committed_read(repo: Path, rel: str) -> tuple[bool, str]:
    """Whether another test's single read is committed here, unchanged. Only its status field is used."""
    path = repo / rel
    if not path.is_file():
        return False, "no result file in this checkout: not read"
    clean = guard.git_out(repo, ["status", "--porcelain", "--", rel]) == ""
    if not clean or not guard.git_out(repo, ["log", "-1", "--format=%H", "--", rel]):
        return False, "its result file is not committed cleanly (or git could not be asked)"
    try:
        status = json.loads(path.read_text(encoding="utf-8"))["status"]
    except (OSError, ValueError, KeyError, TypeError):
        return False, "its result file could not be understood"
    return (True, "read and committed") if status == "READ" else (False, "its result records no read")


def approval(repo: Path) -> tuple[str | None, str]:
    """(first cohort date once approved, note). None unless a committed approval pins this very spec."""
    path = repo / APPROVAL_REL
    if not path.is_file():
        return None, "no approval file: pending operator approval"
    reasons = guard.unclean(repo, [APPROVAL_REL, SPEC_REL], [APPROVAL_REL, SPEC_REL])
    if reasons:
        return None, "; ".join(reasons)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        approved = (
            payload["status"] == "APPROVED"
            and bool(str(payload["approved_by"]).strip())
            and payload["spec_hash"] == spec_hash()
            and payload["spec_sha256"] == file_digest(repo / SPEC_REL)
        )
        approved_on = date.fromisoformat(payload["approved_on"])
    except (OSError, ValueError, KeyError, TypeError):
        return None, "the approval file could not be understood (status, approver, hashes, approved_on)"
    if not approved:
        return None, "the approval file does not approve this spec (status, approver, spec_hash, spec_sha256)"
    # When git first saw these exact bytes: a cherry-pick, rebase or merge that carries them later must not
    # move the start, while a re-approval has new bytes. -m also lists a merge that made them itself.
    blob = guard.git_out(repo, ["rev-parse", f"HEAD:{APPROVAL_REL}"])
    if not blob:
        return None, "git could not name the committed approval"
    search = ["log", "--all", "--full-history", "--no-renames", "-m", f"--find-object={blob}", "--format=%cI"]
    seen = guard.git_out(repo, [*search, "--", APPROVAL_REL])
    if not seen:
        return None, "git could not say when this approval was first committed"
    first_seen = fwd._day(min(parse_utc(line) for line in seen.splitlines() if line))
    if first_seen != approved_on.isoformat():
        return None, (
            f"approved_on is {approved_on.isoformat()} but the earliest reachable commit of this approval is "
            f"dated {first_seen} (ET): if history was rewritten, restore the original commit"
        )
    after = (approved_on + timedelta(days=1)).isoformat()
    return max(FIRST_DAY_FLOOR, after), "approved"


def _scoreboards(data_root: Path, first: date, as_of: datetime) -> tuple[list[Any], list[str], list[str]]:
    days = fwd._days(first, min(as_of, fwd.LAST_TIP).astimezone(fwd.EASTERN).date())
    return fwd.read_scoreboards(data_root / "raw" / "nba", days)


def scoreboard_warnings(empty: Sequence[str]) -> list[str]:
    """A file that lists nothing is taken at its word, so a feed gap there is invisible to every check."""
    if not empty:
        return []
    dates = ", ".join(empty)
    message = f"CHECK BY HAND: {len(empty)} ET date(s) have a scoreboard file listing no game, accepted as "
    return [message + f"no games played: {dates}"]


def read_taken(repo: Path) -> bool | None:
    """None when git could not name the shared marker; the read itself refuses in that case."""
    if any((repo / rel).exists() for rel in (READ_LOG_REL, RESULT_REL)):
        return True
    marker = guard.marker_path(repo, NAME)
    return None if marker is None else marker.exists()


def counts(repo: Path, data_root: Path, runtime: Path, as_of: datetime, since: str | None = None) -> dict[str, Any]:
    """Counts, dates and reasons. No game history is loaded, no probability selected or computed."""
    approved_from, note = approval(repo)
    first = since or approved_from or FIRST_DAY_FLOOR
    if since:
        basis = "DRY CHECK from --since: capture coverage only, NOT the cohort"
    elif approved_from:
        basis = "approved cohort"
    else:
        basis = "provisional: not approved, the start may move later"
    listed, missing, empty = _scoreboards(data_root, date.fromisoformat(first), as_of)
    games, excluded = population([], listed, as_of, first)
    captures, diagnostics = load_captures(runtime, first)
    references = reference_rows(ledger_rows(runtime, with_probability=False), games)
    reads = {name: committed_read(repo, rel)[1] for name, rel in PREREQUISITES.items()}
    return {
        "mode": "counts",
        "warnings": scoreboard_warnings(empty),
        "as_of": as_of.isoformat(),
        "spec_hash": spec_hash(),
        "spec_sha256": file_digest(repo / SPEC_REL) if (repo / SPEC_REL).is_file() else None,
        "approval": note,
        "cohort_first_date": first,
        "cohort_basis": basis,
        "excluded": dict(sorted(excluded.items())),
        **coverage(games, captures, references),
        "missing_scoreboard_dates": missing,
        "empty_scoreboard_dates": empty,
        "capture_files": diagnostics.get("files", 0),
        "capture_records": diagnostics.get("records", 0),
        "capture_unparseable_lines": diagnostics.get("unparseable_lines", 0),
        "read_not_before": READ_NOT_BEFORE.isoformat(),
        "prerequisite_reads": reads,
        "read_taken": read_taken(repo),
    }


# --------------------------------------------------------------------------- the read
def statistics(dates: Sequence[str], y: Sequence[int], line: Sequence[float], v5: Sequence[float]) -> dict[str, Any]:
    return {
        "n": len(y),
        "dates": len(set(dates)),
        "candidate": {**study.metrics(line, y), "calibration": study.calibration_line(line, y)},
        "reference": {**study.metrics(v5, y), "calibration": study.calibration_line(v5, y)},
        "candidate_minus_reference": study.paired_block_bootstrap(dates, y, line, v5),
    }


def verdict(difference: Mapping[str, Any]) -> str:
    both = (difference["brier"], difference["log_loss"])
    if any(d["delta"] >= 0 for d in both):
        return "FAIL"
    return "PASS" if all(d["ci95"][1] < 0 for d in both) else "NOT_CONFIRMED"


def replay_v5(games: Sequence[GameRecord], last_day: str) -> dict[str, float]:
    """v5 on stored games, features from earlier ET dates only. The outcome the builder carries is dropped."""
    return {event_id: row["v5"] for event_id, row in fwd.predictions(games, last_day).items()}


def home_wins(games: Sequence[GameRecord], sample: Sequence[Game]) -> dict[str, int]:
    wanted = {g.event_id for g in sample}
    return {g.event_id: int(g.home_score > g.away_score) for g in games if g.event_id in wanted}


def score(
    sample: Sequence[Game], wins: Mapping[str, int], means: Mapping[str, float], v5: Mapping[str, float]
) -> dict[str, Any]:
    ids = [g.event_id for g in sample]
    return statistics(
        [g.day for g in sample],
        [wins[i] for i in ids],
        [candidate_probability(means[i]) for i in ids],
        [v5[i] for i in ids],
    )


def evaluate(
    sample: Sequence[Game],
    wins: Mapping[str, int],
    means: Mapping[str, float],
    v5: Mapping[str, float],
    served: Collection[str],
) -> dict[str, Any]:
    """Everything the result derives from outcomes: figures, the reference split, the digest, the verdict."""
    parts = {
        "served_reference_only": [g for g in sample if g.event_id in served],
        "replayed_reference_only": [g for g in sample if g.event_id not in served],
    }
    overall = score(sample, wins, means, v5)
    digest = "".join(f"{g.event_id}:{wins[g.event_id]};" for g in sample)
    return {
        "sample_sha256": hashlib.sha256(digest.encode()).hexdigest(),
        "statistics": overall,
        "descriptive": {name: score(part, wins, means, v5) if part else None for name, part in parts.items()},
        "verdict": verdict(overall["candidate_minus_reference"]),
    }


def rehearse(games: Sequence[GameRecord], runtime: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """The scoring path on the live-capture window NBA-2 already read, while a failure still costs nothing:
    (what the result records of it, the full evaluation for the write probe)."""
    early = [g for g in games if g.start < REHEARSAL_CUT and fwd._day(g.start) <= REHEARSAL_DAYS[1]]
    window, _ = population(early, [], REHEARSAL_CUT, REHEARSAL_DAYS[0])
    captures, _ = load_captures(runtime, REHEARSAL_DAYS[0])
    means = {g.event_id: decision_mean(captures, g)[0] for g in window}
    v5 = replay_v5(early, REHEARSAL_DAYS[1])
    part = [g for g in window if g.final and means[g.event_id] is not None and g.event_id in v5]
    if not part:
        refuse("no rehearsal game: the scoring path cannot be proved before the read")
    # A split with one game on one side: the cohort's replayed-reference part is likely tiny.
    out = evaluate(part, home_wins(early, part), means, v5, {g.event_id for g in part[1:]})
    reproduces = len(part) == REHEARSAL_PUBLISHED["n"] and all(
        abs(out["statistics"][side]["brier"] - REHEARSAL_PUBLISHED[f"{side}_brier"]) <= 5e-4
        for side in ("candidate", "reference")
    )
    return {"games": len(part), "reproduces_study_window": reproduces}, out


def load_games(data_root: Path) -> list[GameRecord]:
    games = FeatureStore(data_root).load_games("nba")
    if not games:
        refuse(f"no NBA game history under {data_root}: run this from the live checkout")
    return games


def preflight(repo: Path, as_of: datetime) -> tuple[str, str]:
    """Every refusal that needs no data, in order. Returns (first cohort date, HEAD)."""
    if any((repo / rel).exists() for rel in (READ_LOG_REL, RESULT_REL)):
        refuse(f"the single read was already taken: see {repo / OUT_REL}")
    taken = guard.read_once_refusals(repo, NAME, [(READ_LOG_REL, None), (RESULT_REL, None)])
    if taken:
        refuse("; ".join(taken))
    first, note = approval(repo)
    if first is None:
        refuse(f"not approved: {note}")
    if as_of < READ_NOT_BEFORE:
        refuse(f"the read opens at {READ_NOT_BEFORE.isoformat()}")
    for name, rel in PREREQUISITES.items():
        done, why = committed_read(repo, rel)
        if not done:
            refuse(f"held until the {name} has been read: {why}")
    dirty = guard.unclean(repo, [SCRIPT_REL, SPEC_REL, APPROVAL_REL, GUARD_REL], PINNED_PATHS)
    if dirty:
        refuse("; ".join(dirty))
    if spec_hash() not in (repo / SPEC_REL).read_text(encoding="utf-8"):
        refuse("the scorer's frozen constants no longer match the spec")
    head = guard.git_out(repo, ["rev-parse", "HEAD"])
    if not head:
        refuse("git could not name HEAD")
    return first, head


def missing_inputs(
    games: Sequence[GameRecord],
    listed: Sequence[Any],
    missing: Sequence[str],
    rows: Sequence[Mapping[str, Any]],
    first: str,
    as_of: datetime,
) -> dict[str, list[str]]:
    """What the population or the v5 replay needs and the store lacks. No tolerance."""
    holes = fwd.cohort(games, listed, as_of)[2]
    season_end = fwd._day(fwd.LAST_TIP)  # the last ET date a population tip can fall on
    seen = {e.event_id for e in listed} | {g.event_id for g in games}
    lost = {
        str(r["event_id"])
        for r in rows
        if str(r["event_id"]) not in seen
        and first <= fwd._day(row_time(r, "event_start_utc")) <= season_end
    }
    return {
        "missing_scoreboard_dates": sorted(d for d in missing if d <= season_end),
        "missing_final_dates": sorted({fwd._day(t) for t in holes if t < fwd.LAST_TIP}),
        "served_games_not_found": sorted(lost),
    }


def serialise(out: Mapping[str, Any]) -> str:
    return json.dumps(out, indent=2, sort_keys=True) + "\n"


def probe_result_write(repo: Path, text: str) -> None:
    """Try the write-once path on a throwaway file beside the result, before anything is spent."""
    probe = repo / OUT_REL / f"write_probe_{os.getpid()}.json"
    try:
        probe.parent.mkdir(parents=True, exist_ok=True)
        fwd._write_once(probe, text)
    except OSError as error:
        refuse(f"a file cannot be written beside {RESULT_REL} ({error})")
    finally:
        probe.unlink(missing_ok=True)
        probe.with_suffix(".tmp").unlink(missing_ok=True)


def take_read(repo: Path, line: Mapping[str, Any]) -> None:
    """The shared marker, then this checkout's read log, before any outcome is used."""
    marker = guard.claim(repo, NAME, dict(line))
    log = repo / READ_LOG_REL
    try:
        with log.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(line, sort_keys=True) + "\n")
    except BaseException:
        if not log.exists():  # nothing was logged or scored, so nothing is spent
            marker.unlink(missing_ok=True)
        raise


def write_result(repo: Path, out: Mapping[str, Any]) -> None:
    text = serialise(out)
    try:
        fwd._write_once(repo / RESULT_REL, text)
    except (OSError, MemoryError) as error:
        print(text, end="", flush=True)
        raise SystemExit(
            f"THE READ IS SPENT and writing {RESULT_REL} failed ({error}). The result is printed above: "
            "save it there and commit it with read_log.jsonl."
        ) from None


def read(repo: Path, data_root: Path, runtime: Path, as_of: datetime, *, allow_outcomes: bool) -> dict[str, Any]:
    """The single read. Every refusal comes before the marker; the marker comes before any figure for a
    cohort game."""
    if not allow_outcomes:
        refuse("the read needs --allow-outcomes, and is taken once")
    first, head = preflight(repo, as_of)
    if not canary_ok():
        refuse("the anchor, candidate or v5 replay code no longer reproduces its canary values")
    games = load_games(data_root)
    kept = sum(fwd.HISTORY_START <= fwd._day(g.start) <= fwd.FREEZE_LAST_DATE for g in games)
    if kept < fwd.MIN_HISTORY_AT_FREEZE:
        refuse(f"the game history is truncated: {kept} games to {fwd.FREEZE_LAST_DATE}")
    listed, missing, empty = _scoreboards(data_root, fwd.GAP_CHECK_FROM, as_of)
    rows = ledger_rows(runtime, with_probability=True)
    absent = missing_inputs(games, listed, missing, rows, first, as_of)
    if any(absent.values()):
        refuse(f"games or finals are missing, backfill them and run again: {json.dumps(absent)}")
    pop, excluded = population(games, listed, as_of, first)
    if any(not g.final for g in pop):
        refuse("a population game has no stored final")
    captures, diagnostics = load_captures(runtime, first)
    if not diagnostics.get("files"):
        refuse(f"no ESPN capture file under {runtime}: wrong runtime root, not an insufficient sample")
    references = reference_rows(rows, pop)
    counted = coverage(pop, captures, references)

    means = {g.event_id: decision_mean(captures, g)[0] for g in pop}
    sample = [g for g in pop if means[g.event_id] is not None]
    replayed = replay_v5(games, pop[-1].day) if pop else {}
    served = {g.event_id: home_probability(r) for g in sample if (r := references[g.event_id][0]) is not None}
    if any(g.event_id not in served and g.event_id not in replayed for g in sample):
        refuse("a sample game has neither a served v5 row nor a replay")
    v5 = {g.event_id: served.get(g.event_id, replayed.get(g.event_id)) for g in sample}
    gaps = [abs(served[i] - replayed[i]) for i in served if i in replayed]
    rehearsal, rehearsed = rehearse(games, runtime)

    line = {"read_at_utc": as_of.isoformat(), "head": head, "spec_hash": spec_hash()}
    known = {
        **line,
        "status": "READ",
        "warnings": scoreboard_warnings(empty),
        "cohort_first_date": first,
        "counts": counted,
        "excluded": dict(sorted(excluded.items())),
        "empty_scoreboard_dates": empty,
        "served_against_replay": {
            "compared": len(gaps),
            "matched": sum(x <= PARITY_TOLERANCE for x in gaps),
            "max_abs_gap": max(gaps, default=None),
        },
        "rehearsal": rehearsal,
        "effect": "informs a future operator decision only; never triggers a promotion",
    }
    probe_result_write(repo, serialise({**known, **rehearsed}))
    take_read(repo, line)

    if counted["gates"]["met"]:
        out = {**known, **evaluate(sample, home_wins(games, sample), means, v5, served)}
    else:
        out = {**known, "verdict": "INSUFFICIENT"}
    write_result(repo, out)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", nargs="?", choices=("counts", "read"), default="counts")
    parser.add_argument("--data-root", type=Path, help="counts only: scoreboards from here")
    parser.add_argument("--runtime-root", type=Path, help="counts only: captures and ledger from here")
    parser.add_argument("--since", type=date.fromisoformat, help="counts only: dry check from this ET date")
    parser.add_argument("--allow-outcomes", action="store_true", help="read only: opt in to the single read")
    args = parser.parse_args(argv)
    if args.command == "counts":
        if args.allow_outcomes:
            refuse("--allow-outcomes belongs to the read")
        out = counts(
            REPO,
            args.data_root or REPO / "data",
            args.runtime_root or RUNTIME,
            utc_now(),
            args.since.isoformat() if args.since else None,
        )
        print(serialise(out), end="")
        return 0
    if args.data_root or args.runtime_root or args.since:
        refuse("the read takes this checkout's data and the runtime root; no path or date may be chosen")
    out = read(REPO, REPO / "data", RUNTIME, utc_now(), allow_outcomes=args.allow_outcomes)
    print(serialise(out), end="")
    print(f"written to {REPO / RESULT_REL}: commit it with read_log.jsonl", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
