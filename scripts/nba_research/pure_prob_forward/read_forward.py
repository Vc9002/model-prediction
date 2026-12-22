"""The one sealed read of the forward test (outputs/nba/pure_prob_v2/FORWARD_TEST_PLAN.md, section 4).

Run from the frozen snapshot, with its own Python:

  python read_forward.py --manifest-sha256 <hash> --results-data <data> --heads <chain_heads.csv> --list-missing
  python read_forward.py --manifest-sha256 <hash> --results-data <data> --heads <chain_heads.csv>   # once
  (--missing <file.json> {"event_id": "reason"}: saved games never played or with no recoverable result)

There is no override. It refuses before the fixed date below, before the 2027-28 playoffs are over, on a
broken or changed log, while a saved game lacks a result, and after it has written its result. Refusals name
no figure. Order: result file, date, freeze manifest, snapshot, chained log and saved files, results, every
check that can fail, the started marker, figures.

Additions to the plan (none looks at a result):
- the earliest date the read may run, 2028-06-01 (NOT_BEFORE);
- a saved game whose final start is more than 6 hours from the tip it was saved against is excluded as
  TIP_MOVED (MOVED).
Final-read rules added before any test forecast existed (project decision #39):
- every save is written twice; the read uses the copy matching the logged hash, and a game with neither is
  dropped from every comparison and named (DAMAGED_SAVE);
- the read refuses before its marker while an eligible saved game has no final result, unless that game is in
  the hashed --missing list, which is reported; --list-missing shows the IDs and no score;
- a read that stopped after its marker resumes only if no result file exists and the manifest, the log head,
  the saved games' results and the missing list match the marker;
- one marker and one result, beside the log; only the frozen snapshot and its own Python may read;
- backward steps of the log's clock are reported and exclude nothing;
- a game a model calls impossible follows v1's rule and is reported.
Added from the runner's review, also before any test forecast existed (not in decision #39):
- the log must hold every head in the runner's --heads file, so lines cut from its end are caught, after
  trying the second copy of the log; a missing or lagging heads file is only reported.
Added from the review of this reader, also before any test forecast existed (not in decision #39):
- a log or a needed save that cannot be opened (other than not found), a damaged save while the second
  copy's folder is absent, and two sound logs that disagree all refuse before the marker;
- a resume also needs the same scored games, the same saved games dropped for the same reasons and the same
  scored files, all recorded in the marker; a change in the drops of never-saved games is reported, not refused;
- a heads row older than the log that names no line of it shows another log was there: that refuses;
- the report names the log copy used, both lengths, what was wrong with either, and the older heads.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import hashlib
import io
import json
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
if __package__ in (None, ""):
    # Ahead of the editable install, which would load model_prediction from the live tree.
    sys.path[:0] = [str(REPO), str(REPO / "src")]

# Everything the read needs is imported here, none of it later: the freeze lists the modules loaded by
# importing this file, and the stray-code check below refuses any other.
from model_prediction.nba_v10_forward import _schedule_after_holdout
from model_prediction.runtime_paths import RuntimePaths  # noqa: F401 - default_root imports it
from scripts.nba_research.overhaul_261221.joint import MARGIN_MAX, MARGINS, TOTAL_MIN, TOTALS
from scripts.nba_research.pure_prob_forward import chainlog, guard
from scripts.nba_research.pure_prob_forward.run_forward import default_root
from scripts.nba_research.pure_prob_v1 import evaluate
from scripts.nba_research.pure_prob_v1.shape import ScoreDistribution

OUT = REPO / "outputs" / "nba" / "pure_prob_forward"
RESULT_FILES = ("research/nba_v10/games/scoreboard_index.jsonl", "historical/nba_games_all.jsonl")
MARKER = "forward_read_started.json"
RESULT = "forward_read.json"
MANIFEST = OUT / "FREEZE_MANIFEST.json"
# A floor only: the playoffs' end is established from the games below. It keeps an early call from loading
# any file at all.
NOT_BEFORE = datetime(2028, 6, 1, tzinfo=UTC)
LAST_SEASON = 2028  # season_year of 2027-28
SERIES = 15
TEST_AFTER = "2026-12-21"
MOVED = timedelta(hours=6)
MODELS = ("v1", "idea2", "combined")
COMPARISONS = (("idea2", "v1"), ("combined", "v1"), ("combined", "idea2"))
REQUIRED = (
    "scripts/nba_research/pure_prob_forward/read_forward.py",
    "scripts/nba_research/pure_prob_forward/chainlog.py",
    "scripts/nba_research/pure_prob_forward/guard.py",
    "scripts/nba_research/pure_prob_forward/run_forward.py",
    "scripts/nba_research/pure_prob_v1/evaluate.py",
    guard.PIP_FREEZE,
)
WITNESS = (
    "Local chained log only, on this machine's clock. It shows order and later edits of the lines kept; "
    "it is not an outside witness. Lines cut from its end are caught only up to the last head in the "
    "heads file."
)

# (idea 2 - v1 passes, combination - v1 passes, combination - idea 2 is above zero) -> what follows.
_V1_STAYS = "Not shown: v1 stays."
_TAKE_IDEA2 = "Take idea 2 (a candidate only; needs unread games to confirm)."
_COMBINED_ONLY = "Not shown for idea 2; combination passed; the person chooses."
CHOICE: dict[tuple[bool, bool, bool], str] = {
    (False, False, False): _V1_STAYS,
    (False, False, True): _V1_STAYS,
    (False, True, False): _COMBINED_ONLY,
    (False, True, True): _COMBINED_ONLY,
    (True, False, False): _TAKE_IDEA2,
    (True, True, False): _TAKE_IDEA2,
    (True, False, True): "Idea 2 passed and the combination beat it but not v1: the person chooses.",
    (True, True, True): "Prefer the combination (a candidate only; needs unread games to confirm).",
}


class Refused(Exception):
    """The read may not happen, or not yet."""


Results = Callable[[Path], Sequence[Mapping[str, Any]]]


def load_results(data: Path) -> list[dict[str, Any]]:
    """Completed non-preseason games under the data folder: event_id, date, start_utc, season, scores."""
    for name in RESULT_FILES:
        if not (data / name).is_file() or not (data / name).stat().st_size:
            raise Refused(f"results data is missing or empty: {data / name}")
    games = _schedule_after_holdout(data, "2028-10-01")
    if not games:
        raise Refused(f"results data holds no completed game: {data}")
    return games


class Saved(ScoreDistribution):
    """Saved joint distributions as the scoring code wants them: both marginals and the cell that happened.

    The parent is not initialised: there is no `Shape`, only what was written before tip.
    """

    def __init__(self, margin_pmf: np.ndarray, total_pmf: np.ndarray, cell: np.ndarray) -> None:
        self.margin_pmf, self.total_pmf, self.cell = margin_pmf, total_pmf, cell

    def log_pmf(self, margin: Any, total: Any) -> np.ndarray:
        """`cell` was taken at these results; an impossible one holds 0 and reads -inf, as in v1."""
        with np.errstate(divide="ignore"):
            return np.log(self.cell)


def _utc(text: str) -> datetime:
    at = datetime.fromisoformat(str(text))
    if at.tzinfo is None:
        raise Refused("a time without a zone")
    return at


def check_manifest(path: Path, expected: str, repo: Path = REPO) -> None:
    if not path.is_file() or chainlog.sha256_file(path) != expected:
        raise Refused("the freeze manifest is missing or is not the one named")
    files = json.loads(path.read_text(encoding="utf-8"))["files"]
    if absent := [name for name in REQUIRED if name not in files]:
        raise Refused(f"the freeze manifest does not list {absent}")
    changed = [
        name
        for name, want in files.items()
        if not (repo / name).is_file() or chainlog.sha256_file(repo / name) != want["sha256"]
    ]
    if changed:
        raise Refused(f"frozen files changed: {changed}")


def check_snapshot(root: Path, repo: Path = REPO) -> None:
    """This process runs the frozen copy under the test's root, on its own Python and listed packages."""
    if not guard.in_snapshot(repo) or not repo.resolve().is_relative_to(root.resolve()):
        raise Refused(f"the read runs only from the frozen snapshot under {root}")
    if not guard.on_test_venv(root):
        raise Refused(f"the read runs only with the snapshot's own Python: {root / 'venv'}")
    try:
        differs = guard.env_differences(repo / guard.PIP_FREEZE)
    except OSError as error:
        raise Refused(f"the snapshot's package list is unreadable: {error}") from error
    if differs:
        raise Refused(f"installed packages differ from the frozen list: {', '.join(differs[:5])}")


def check_code(repo: Path, manifest: Path) -> None:
    listed = set(json.loads(manifest.read_text(encoding="utf-8"))["files"])
    if outside := guard.strays(sys.modules, repo.resolve(), listed):
        raise Refused(f"code outside the frozen copy was loaded: {', '.join(outside[:5])}")


def read_heads(path: Path) -> tuple[list[tuple[datetime, int, str]], int] | None:
    """The runner's outside record of the log: (time, length, head) a pass, and the rows that made no sense."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return None
    rows, unreadable = [], 0
    for line in text.split("\n")[:-1]:  # what follows the last newline was never finished
        fields = line.strip().split(",")
        if fields == [""] or fields[0] == "utc" or (len(fields) == 6 and fields[3] == "broken"):
            continue
        try:
            if len(fields) != 6:  # a cut row must not be taken for a head
                raise ValueError
            utc, length, head = _utc(fields[0]), int(fields[4]), fields[3]
        except (ValueError, Refused):
            unreadable += 1
            continue
        if length > 0:
            rows.append((utc, length, head))
    return rows, unreadable


def _holds(records: Sequence[Mapping[str, Any]], rows: Sequence[tuple[datetime, int, str]]) -> bool:
    """Every recorded head is a line of this log, so nothing was cut, rewritten or started over."""
    return all(length <= len(records) and records[length - 1]["hash"] == head for _, length, head in rows)


def load_chain(
    root: Path, copy: Path, rows: Sequence[tuple[datetime, int, str]]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The log, or its second copy when the first is broken, shorter or does not hold the recorded heads."""
    logs: dict[str, list[dict[str, Any]]] = {}
    problems = []
    for name, base in (("root", root), ("copy", copy)):
        try:
            if records := chainlog.verify(base):
                logs[name] = records
            else:
                problems.append(f"{name}: no log")
        except chainlog.ChainError as error:
            problems.append(f"{name}: {error}")
        except FileNotFoundError:
            problems.append(f"{name}: no log")
        except OSError as error:  # it may hold lines the other copy lacks
            raise Refused(f"the log under {base} cannot be opened: {error}") from error
    if not logs:
        raise Refused(f"both copies of the log are unusable: {problems}")
    order = list(logs)
    if len(logs) == 2:
        short, long = sorted(order, key=lambda name: len(logs[name]))
        if logs[long][: len(logs[short])] != logs[short]:
            raise Refused("the two copies of the log disagree")
        if len(logs[short]) < len(logs[long]):
            problems.append(f"{short}: {len(logs[long]) - len(logs[short])} lines short")
            order = [long, short]
    for name in order:
        if _holds(logs[name], rows):
            lines = {base: len(logs[base]) if base in logs else None for base in ("root", "copy")}
            return logs[name], {"used": name, "lines": lines, "problems": problems}
    for name in order:
        began = _utc(logs[name][0]["utc"])
        if _holds(logs[name], [row for row in rows if row[0] >= began]):
            raise Refused("the chain heads file shows another log before this one's start line")
    raise Refused("the chain heads file is ahead of the log: lines were cut or rewritten")


def _unopenable(folder: Path) -> OSError | None:
    """Why a file of a save cannot be read now, if it is not simply gone. A later try might succeed."""
    try:
        for path in folder.iterdir():
            path.read_bytes()
    except FileNotFoundError:
        return None
    except OSError as error:
        return error
    return None


def saved_folder(root: Path, copy: Path, record: Mapping[str, Any], expected: str) -> Path | None:
    """The first copy of a saved game that is what the log says; None when both are damaged or gone."""
    blocked = None
    for base in (root, copy):
        try:
            folder = chainlog.verify_game(base, record)
            meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
            if meta.get("freeze_manifest_sha256") == expected and str(meta.get("event_id")) == str(
                record["event_id"]
            ):
                return folder
        except FileNotFoundError:
            continue
        except OSError as error:
            blocked = error
        except (chainlog.ChainError, ValueError, KeyError, AttributeError):
            blocked = _unopenable(base / chainlog.GAMES / str(record["event_id"])) or blocked
    if blocked:
        raise Refused(f"saved game {record['event_id']} cannot be opened: {blocked}")
    if not (copy / chainlog.GAMES).is_dir():
        raise Refused(
            f"saved game {record['event_id']} is damaged and the second copy's folder is absent: {copy} "
            "(give its place with --copy)"
        )
    return None


def check_log(
    root: Path, copy: Path, expected: str, rows: Sequence[tuple[datetime, int, str]]
) -> tuple[list[dict[str, Any]], dict[str, Path | None], dict[str, Any]]:
    """The chain, where each saved game can be read from (None: nowhere) and which copy of the log it is."""
    if (root / "HALT.txt").exists():
        raise Refused("the runner halted the test (HALT.txt): the person decides first")
    records, used = load_chain(root, copy, rows)
    if records[0]["data"].get("in_test") is not True:
        raise Refused("this log is a dry run, not the test")
    if records[0]["data"].get("freeze_manifest_sha256") != expected:
        raise Refused("the log does not start with this freeze manifest")
    saves = {
        str(r["event_id"]): saved_folder(root, copy, r, expected) for r in records if r["kind"] == "saved"
    }
    return records, saves, used


def check_playoffs_over(results: Sequence[Mapping[str, Any]]) -> None:
    """All 15 series of 2027-28 are there and each is decided.

    Scores are only compared to count series wins, so that a feed which stopped during a series refuses.
    """
    wins: dict[frozenset[str], Counter[str]] = {}
    games: Counter[frozenset[str]] = Counter()
    for g in results:
        if int(g["season_year"]) != LAST_SEASON or g["season_type"] != "post-season":
            continue
        pair = frozenset((str(g["home_id"]), str(g["away_id"])))
        home, away = int(g["home_score"]), int(g["away_score"])
        games[pair] += 1
        if home != away:
            wins.setdefault(pair, Counter())[str(g["home_id"] if home > away else g["away_id"])] += 1
    over = (
        len(games) == SERIES
        and all(4 <= n <= 7 for n in games.values())
        and all(max(wins.get(pair, Counter()).values(), default=0) == 4 for pair in games)
        # The champion alone wins four series.
        and max(Counter(t for pair in games for t in pair).values()) == 4
    )
    if not over:
        raise Refused("the 2027-28 playoffs are not established as over")


def _lines_by_game(records: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Mapping[str, Any]]]:
    """Each logged game's last line of each kind."""
    out: dict[str, dict[str, Mapping[str, Any]]] = {}
    for record in records:
        if record["event_id"] is None:
            continue
        kinds = out.setdefault(str(record["event_id"]), {})
        if record["kind"] in ("saved", "excluded") and ("saved" in kinds or "excluded" in kinds):
            raise Refused(f"game {record['event_id']}: more than one final line in the log")
        kinds[record["kind"]] = record
    return out


def _joints(folder: Path, event_id: str) -> tuple[dict[str, np.ndarray], str] | str:
    """The three saved joint distributions (INTERFACE.md "Joint file") and their file's hash, or why the game
    cannot be scored.

    A file that was saved wrong can never be mended, so it costs its game, not the whole read.
    """
    try:
        content = (folder / "distribution.npz").read_bytes()
    except FileNotFoundError:
        return "BAD_DISTRIBUTION"
    except OSError as error:
        raise Refused(f"saved game {event_id} cannot be opened: {error}") from error
    try:
        with np.load(io.BytesIO(content), allow_pickle=False) as blob:
            names = [str(n) for n in blob["model"]]
            if not set(MODELS) <= set(names):
                return "MODEL_MISSING"
            if not (np.array_equal(blob["margins"], MARGINS) and np.array_equal(blob["totals"], TOTALS)):
                return "BAD_DISTRIBUTION"
            if [str(e) for e in blob["event_id"]] != [event_id]:
                return "BAD_DISTRIBUTION"
            stack = np.asarray(blob["joint"], dtype=float)
    except MemoryError:
        raise
    except Exception:  # noqa: BLE001 - the hashes match and these are bytes in memory: saved unreadable, for good
        return "BAD_DISTRIBUTION"
    if stack.shape != (len(names), len(MARGINS), len(TOTALS)):
        return "BAD_DISTRIBUTION"
    for joint in stack:
        good = (
            np.isfinite(joint).all()
            and (joint >= 0).all()
            and abs(joint.sum() - 1.0) <= 1e-6
            and not joint[MARGIN_MAX].any()
        )
        if not good:
            return "BAD_DISTRIBUTION"
    return {name: stack[names.index(name)] for name in MODELS}, hashlib.sha256(content).hexdigest()


def _final(game: Mapping[str, Any] | None) -> bool:
    return game is not None and int(game["home_score"]) != int(game["away_score"])


def missing_results(
    records: Sequence[Mapping[str, Any]],
    saves: Mapping[str, Path | None],
    results: Sequence[Mapping[str, Any]],
) -> list[dict[str, str]]:
    """Saved games that would be scored but have no final result: identity only, never a score."""
    games = {str(g["event_id"]): g for g in results}
    out = []
    for record in records:
        event_id = str(record["event_id"])
        if record["kind"] != "saved" or saves.get(event_id) is None or _final(games.get(event_id)):
            continue
        tip = _utc(record["data"]["tip_utc"])
        if max(_utc(record["data"]["saved_utc"]), _utc(record["utc"])) >= tip:
            continue  # excluded whatever its result
        out.append({"event_id": event_id, "tip_utc": record["data"]["tip_utc"]})
    return out


def read_missing(path: Path | None, gaps: Sequence[Mapping[str, str]]) -> tuple[dict[str, str], str | None]:
    """The listed games with their reasons, and the file's hash. Only a game with no result may be listed."""
    listed: dict[str, str] = {}
    digest = None
    if path is not None:
        try:
            blob = path.read_bytes()
            listed = json.loads(blob)
            good = isinstance(listed, dict) and all(isinstance(v, str) and v.strip() for v in listed.values())
        except (OSError, ValueError):
            good = False
        if not good:
            raise Refused(f"{path} is not a readable list of event IDs with reasons")
        digest = hashlib.sha256(blob).hexdigest()
    lacking = {g["event_id"] for g in gaps}
    if extra := sorted(set(listed) - lacking):
        raise Refused(f"listed as missing but not a saved game without a result: {extra}")
    if unlisted := sorted(lacking - set(listed)):
        raise Refused(f"{len(unlisted)} saved games have no final result (see --list-missing): {unlisted}")
    return listed, digest


def results_hash(saves: Mapping[str, Any], results: Sequence[Mapping[str, Any]]) -> str:
    """Of every saved game's result, whether or not it is scored."""
    keys = ("event_id", "date", "start_utc", "season_year", "home_score", "away_score")
    used = sorted([str(g[k]) for k in keys] for g in results if str(g["event_id"]) in saves)
    return hashlib.sha256(json.dumps(used).encode()).hexdigest()


def clock_steps_back(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for before, after in pairwise(records):
        step = (_utc(before["utc"]) - _utc(after["utc"])).total_seconds()
        if step > 0:
            out.append({"log_line": after["seq"], "seconds": step})
    return out


def collect(
    records: Sequence[Mapping[str, Any]],
    saves: Mapping[str, Path | None],
    results: Sequence[Mapping[str, Any]],
    listed: Mapping[str, str],
) -> tuple[pd.DataFrame, dict[str, Saved], dict[str, Any], dict[str, Any]]:
    """The games all three forecast before tip, their saved distributions, the counts of the rest and what a
    resumed read must find again."""
    lines = _lines_by_game(records)
    saved_at = [_utc(r["utc"]) for r in records if r["kind"] == "saved"]
    if not saved_at:
        raise Refused("no forecast was ever saved")
    first = min(saved_at)
    damaged = sorted(event_id for event_id, folder in saves.items() if folder is None)
    named = {str(g["event_id"]): g for g in results}
    out_of_play = set(damaged) | set(listed)  # counted here, whatever the results say
    played = {
        str(g["event_id"]): g
        for g in results
        if int(g["season_year"]) <= LAST_SEASON
        and str(g["date"]) > TEST_AFTER
        and _utc(g["start_utc"]) > first
        and str(g["event_id"]) not in out_of_play
    }
    # A logged game with no final result (cancelled, or never ingested) is counted, not forgotten.
    finished = set(named) | out_of_play
    unplayed = []
    for event_id, kinds in lines.items():
        tips = [r["data"]["tip_utc"] for r in kinds.values() if "tip_utc" in r["data"]]
        if event_id not in finished and (not tips or _utc(tips[-1]) > first):
            unplayed.append(event_id)
    dropped = dict.fromkeys(unplayed, "NO_FINAL_RESULT")
    dropped |= dict.fromkeys(listed, "LISTED_NO_RESULT") | dict.fromkeys(damaged, "DAMAGED_SAVE")
    files: dict[str, str] = {}
    counted = {
        "NO_FINAL_RESULT": len(unplayed),
        "DAMAGED_SAVE": len(damaged),
        "LISTED_NO_RESULT": len(listed),
    }
    excluded: Counter[str] = Counter({reason: n for reason, n in counted.items() if n})

    def drop(event_id: str, reason: str) -> None:
        excluded[reason] += 1
        dropped[event_id] = reason

    flags: Counter[str] = Counter()
    rows: list[dict[str, Any]] = []
    parts: dict[str, list[tuple[np.ndarray, np.ndarray, float]]] = {name: [] for name in MODELS}
    for event_id, game in sorted(played.items(), key=lambda kv: (kv[1]["date"], kv[1]["start_utc"], kv[0])):
        kinds = lines.get(event_id, {})
        if "saved" not in kinds:
            if "excluded" in kinds:
                drop(event_id, str(kinds["excluded"]["data"]["reason"]))
            else:
                drop(event_id, "SEEN_NEVER_SAVED" if kinds else "NOT_IN_LOG")
            continue
        record = kinds["saved"]
        tip, start = _utc(record["data"]["tip_utc"]), _utc(game["start_utc"])
        written = max(_utc(record["data"]["saved_utc"]), _utc(record["utc"]))
        if written >= min(tip, start):
            drop(event_id, "SAVED_AFTER_TIP")
            continue
        if abs(start - tip) > MOVED:
            drop(event_id, "TIP_MOVED")
            continue
        home, away = int(game["home_score"]), int(game["away_score"])
        if home == away:
            drop(event_id, "NO_FINAL_RESULT")
            continue
        joints = _joints(saves[event_id], event_id)
        if isinstance(joints, str):
            drop(event_id, joints)
            continue
        joints, content = joints
        row, column = home - away + MARGIN_MAX, home + away - TOTAL_MIN
        if not (0 <= row < len(MARGINS) and 0 <= column < len(TOTALS)):
            drop(event_id, "OFF_LATTICE")  # no model has a probability for it
            continue
        files[event_id] = content
        for name, joint in joints.items():
            parts[name].append((joint.sum(axis=1), joint.sum(axis=0), float(joint[row, column])))
        flags.update(record["data"].get("flags") or ())
        rows.append(
            {
                "event_id": event_id,
                "date_et": str(game["date"]),
                "home_score": home,
                "away_score": away,
                "season": int(game["season_year"]),
            }
        )
    if not rows:
        raise Refused("no game was forecast by all three models")
    frame = pd.DataFrame(rows)
    distributions = {
        name: Saved(*(np.array(column) for column in zip(*values, strict=True)))
        for name, values in parts.items()
    }
    counts = {
        "games_scored": len(frame),
        "games_scored_by_season": {str(k): int(v) for k, v in frame["season"].value_counts().items()},
        "games_excluded": int(sum(excluded.values())),
        "excluded_by_reason": dict(sorted(excluded.items())),
        "flags_on_scored_games": dict(sorted(flags.items())),
        "damaged_saves": [_identity(e, lines[e]["saved"], named.get(e)) for e in damaged],
        "listed_without_result": dict(sorted(listed.items())),
        "clock_steps_back": clock_steps_back(records),
    }
    fingerprint = {
        "scored_games": sorted(files),
        "dropped_games": dict(sorted(dropped.items())),
        "scored_files_sha256": hashlib.sha256(json.dumps(sorted(files.items())).encode()).hexdigest(),
    }
    return frame, distributions, counts, fingerprint


def _identity(event_id: str, record: Mapping[str, Any], game: Mapping[str, Any] | None) -> dict[str, str]:
    teams = {k: str(game[k]) for k in ("home_name", "away_name") if game and k in game}
    return {"event_id": event_id, "tip_utc": record["data"]["tip_utc"], **teams}


def _passes(comparison: Mapping[str, Any]) -> bool:
    """The 95% interval of the joint log likelihood difference is above zero."""
    low = comparison.get("log_likelihood", {}).get("low", float("nan"))
    return bool(np.isfinite(low) and low > 0)


def score(frame: pd.DataFrame, distributions: Mapping[str, Saved]) -> dict[str, Any]:
    """The three comparisons in the plan's order, on one common set of games, and the fixed choice."""
    tables = {name: evaluate.game_rows(frame, distributions[name]) for name in MODELS}
    out: dict[str, Any] = {"comparisons": []}
    passed = {}
    for ours, other in COMPARISONS:
        result = evaluate.difference(tables[ours], tables[other])
        passed[ours, other] = _passes(result)
        out["comparisons"].append(
            {"ours": ours, "other": other, "above_zero": passed[ours, other], "measures": result}
        )
    key = tuple(passed[pair] for pair in COMPARISONS)
    out["verdict"] = CHOICE[key]
    return out


def _write_once(path: Path, blob: bytes) -> None:
    """All of the file or none of it, and never over an existing one."""
    temp = path.with_name(f".tmp-{path.name}")
    with open(temp, "wb") as handle:
        handle.write(blob)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.link(temp, path)
    except FileExistsError as error:
        raise Refused(f"the read was already made: {path}") from error
    finally:
        temp.unlink()


def _started(
    marker: Path, now: datetime, inputs: Mapping[str, Any], saves: Mapping[str, Any]
) -> dict[str, Any]:
    """Write the marker, or take up the one a stopped read left if it was made from the same inputs.

    A game that was never saved cannot be scored, so a feed that gains or changes one must not cost the read.
    """
    if not marker.exists():
        started = {"utc": now.isoformat(), **inputs}
        _write_once(marker, json.dumps(started).encode())
        return started
    try:
        started = json.loads(marker.read_text(encoding="utf-8"))
        changed = [key for key, value in inputs.items() if key != "dropped_games" and started[key] != value]
        then, today = started["dropped_games"], inputs["dropped_games"]
        differing = sorted(e for e in {*then, *today} if then.get(e) != today.get(e))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise Refused(f"the read was already started and its marker is unreadable: {marker}") from error
    if any(e in saves for e in differing):
        changed.append("dropped_games")
    if changed:
        raise Refused(f"the read was already started and cannot resume: {changed} changed")
    unsaved = {e: {"marker": then.get(e), "now": today.get(e)} for e in differing}
    return {
        **started,
        "dropped_games": today,
        "resumed_utc": now.isoformat(),
        "unsaved_drops_changed": unsaved,
    }


def _checked(
    manifest_sha256: str,
    root: Path,
    copy: Path,
    heads: Path,
    data: Path,
    results: Results,
    manifest: Path,
    repo: Path,
) -> tuple[list[dict[str, Any]], dict[str, Path | None], Sequence[Mapping[str, Any]], dict[str, Any]]:
    check_manifest(manifest, manifest_sha256, repo)
    check_snapshot(root, repo)
    recorded = read_heads(heads)
    rows, unreadable = recorded or ([], 0)
    records, saves, used = check_log(root, copy, manifest_sha256, rows)
    began = _utc(records[0]["utc"])
    last = max((length for utc, length, _ in rows if utc >= began), default=0)
    state = {
        "chain_heads": {
            "file_found": recorded is not None,
            "log_lines_after_last_head": len(records) - last,
            "rows_before_log_start": sum(utc < began for utc, _, _ in rows),
            "unreadable_rows": unreadable,
        },
        "log_copy": used,
    }
    games = results(data)
    check_code(repo, manifest)
    return records, saves, games, state


def list_missing(
    *,
    manifest_sha256: str,
    root: Path,
    copy: Path,
    heads: Path,
    data: Path,
    results: Results = load_results,
    manifest: Path = MANIFEST,
    repo: Path = REPO,
) -> dict[str, Any]:
    """Counts and IDs only, at any time: what still lacks a result before the read can run."""
    records, saves, games, state = _checked(manifest_sha256, root, copy, heads, data, results, manifest, repo)
    gaps = missing_results(records, saves, games)
    damaged = sorted(e for e, folder in saves.items() if folder is None)
    return {
        "saved_games": len(saves),
        "without_result": gaps,
        "damaged_saves": damaged,
        **state,
    }


def read(
    *,
    manifest_sha256: str,
    now: datetime,
    root: Path,
    copy: Path,
    heads: Path,
    data: Path,
    missing: Path | None = None,
    results: Results = load_results,
    manifest: Path = MANIFEST,
    repo: Path = REPO,
) -> dict[str, Any]:
    """The keyword arguments from `results` on are for tests; the command line exposes none of them."""
    marker, result = root / MARKER, root / RESULT
    if result.exists():
        raise Refused(f"the read was already made: {result}")
    if now < NOT_BEFORE:
        raise Refused(f"sealed until the 2027-28 playoffs are over (not before {NOT_BEFORE.date()})")
    records, saves, games, state = _checked(manifest_sha256, root, copy, heads, data, results, manifest, repo)
    check_playoffs_over(games)
    listed, listed_sha256 = read_missing(missing, missing_results(records, saves, games))
    frame, distributions, counts, fingerprint = collect(records, saves, games, listed)
    inputs = {
        "freeze_manifest_sha256": manifest_sha256,
        "chain_head": records[-1]["hash"],
        "results_sha256": results_hash(saves, games),
        "missing_list_sha256": listed_sha256,
        **fingerprint,
    }
    started = _started(marker, now, inputs, saves)
    report = {**started, "time_witness": WITNESS, **state, **counts}
    report |= score(frame, distributions)
    blob = json.dumps(report, indent=2).encode()
    _write_once(result, blob)
    report["result_sha256"] = hashlib.sha256(blob).hexdigest()
    return report


def logged_copy(root: Path) -> Path:
    """The second copy the runner wrote to, as its start line names it; the usual place if the log is broken."""
    try:
        return Path(chainlog.verify(root)[0]["data"]["copy_root"])
    except (chainlog.ChainError, OSError, IndexError, KeyError, TypeError):
        return chainlog.copy_root(root, root)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest-sha256", required=True, help="hash of the freeze manifest")
    ap.add_argument("--results-data", required=True, type=Path, help="the data folder holding the results")
    ap.add_argument("--heads", required=True, type=Path, help="chain_heads.csv, from the working tree")
    ap.add_argument("--copy", type=Path, help="where the second copy is now, if it has moved")
    ap.add_argument("--missing", type=Path, help="JSON {event_id: reason} of saved games with no result")
    ap.add_argument("--list-missing", action="store_true", help="IDs without a result; no score is shown")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        root = default_root()  # the one root the runner marks as the test
        common = {
            "manifest_sha256": args.manifest_sha256,
            "root": root,
            "heads": args.heads.resolve(),
            "copy": args.copy or logged_copy(root),
            "data": args.results_data.resolve(),
        }
        if args.list_missing:
            report = list_missing(**common)
        else:
            report = read(**common, now=datetime.now(UTC), missing=args.missing)
    except (Refused, chainlog.ChainError) as error:
        print(f"refused: {error}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
