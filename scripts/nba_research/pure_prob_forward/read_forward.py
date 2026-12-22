"""The one sealed read of the forward test (outputs/nba/pure_prob_v2/FORWARD_TEST_PLAN.md, section 4).

  python -m scripts.nba_research.pure_prob_forward.read_forward --manifest-sha256 <hash>    # once

There is no override. It refuses before the fixed date below, before the 2027-28 playoffs are over, on any
changed file or log line, and after it has been started once. Refusals name no figure. Order: marker, date,
freeze manifest, chained log and saved files, results, every check that can fail, the started marker, figures.

Additions to the plan (neither looks at a result):
- the earliest date the read may run, 2028-06-01 (NOT_BEFORE);
- a saved game whose final start is more than 6 hours from the tip it was saved against is excluded as
  TIP_MOVED (MOVED).
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import hashlib
import json
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.nba_research.overhaul_261221.joint import MARGIN_MAX, MARGINS, TOTAL_MIN, TOTALS
from scripts.nba_research.pure_prob_forward import chainlog
from scripts.nba_research.pure_prob_forward.run_forward import default_root
from scripts.nba_research.pure_prob_v1 import evaluate
from scripts.nba_research.pure_prob_v1.shape import ScoreDistribution

OUT = REPO / "outputs" / "nba" / "pure_prob_forward"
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
    "scripts/nba_research/pure_prob_forward/run_forward.py",
    "scripts/nba_research/pure_prob_v1/evaluate.py",
)
WITNESS = (
    "Local chained log only, on this machine's clock. It shows order and later edits of the lines kept; "
    "it is not an outside witness, and lines cut from its end cannot be detected."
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


Results = Callable[[], Sequence[Mapping[str, Any]]]


def load_results() -> list[dict[str, Any]]:
    """Completed non-preseason games: event_id, date, start_utc, season, teams and scores."""
    from model_prediction.nba_v10_forward import _schedule_after_holdout
    from scripts.nba_research.pure_prob_v1.inputs import DATA

    return _schedule_after_holdout(DATA, "2028-10-01")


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


def check_log(root: Path, expected: str) -> list[dict[str, Any]]:
    """The chain, its start line and every saved game's files. Any fault stops the read."""
    if (root / "HALT.txt").exists():
        raise Refused("the runner halted the test (HALT.txt): the person decides first")
    records = chainlog.verify(root)
    if records and records[0]["data"].get("in_test") is not True:
        raise Refused("this log is a dry run, not the test")
    if not records or records[0]["data"].get("freeze_manifest_sha256") != expected:
        raise Refused("the log does not start with this freeze manifest")
    for record in records:
        if record["kind"] != "saved":
            continue
        folder = chainlog.verify_game(root, record)
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        if meta.get("freeze_manifest_sha256") != expected or str(meta.get("event_id")) != str(
            record["event_id"]
        ):
            raise Refused(f"saved game {record['event_id']}: meta.json does not match the log")
    return records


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


def _joints(folder: Path, event_id: str) -> dict[str, np.ndarray] | str:
    """The three saved joint distributions (INTERFACE.md "Joint file"), or why the game cannot be scored.

    A file that was saved wrong can never be mended, so it costs its game, not the whole read.
    """
    with np.load(folder / "distribution.npz", allow_pickle=False) as blob:
        names = [str(n) for n in blob["model"]]
        if not set(MODELS) <= set(names):
            return "MODEL_MISSING"
        if not (np.array_equal(blob["margins"], MARGINS) and np.array_equal(blob["totals"], TOTALS)):
            return "BAD_DISTRIBUTION"
        if [str(e) for e in blob["event_id"]] != [event_id]:
            return "BAD_DISTRIBUTION"
        stack = np.asarray(blob["joint"], dtype=float)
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
    return {name: stack[names.index(name)] for name in MODELS}


def collect(
    root: Path, records: Sequence[Mapping[str, Any]], results: Sequence[Mapping[str, Any]]
) -> tuple[pd.DataFrame, dict[str, Saved], dict[str, Any]]:
    """The games all three forecast before tip, their saved distributions, and the counts of the rest."""
    lines = _lines_by_game(records)
    saved_at = [_utc(r["utc"]) for r in records if r["kind"] == "saved"]
    if not saved_at:
        raise Refused("no forecast was ever saved")
    first = min(saved_at)
    played = {
        str(g["event_id"]): g
        for g in results
        if int(g["season_year"]) <= LAST_SEASON
        and str(g["date"]) > TEST_AFTER
        and _utc(g["start_utc"]) > first
    }
    # A logged game with no final result (cancelled, or never ingested) is counted, not forgotten.
    finished = {str(g["event_id"]) for g in results}
    unplayed = 0
    for event_id, kinds in lines.items():
        tips = [r["data"]["tip_utc"] for r in kinds.values() if "tip_utc" in r["data"]]
        if event_id not in finished and (not tips or _utc(tips[-1]) > first):
            unplayed += 1
    excluded: Counter[str] = Counter({"NO_FINAL_RESULT": unplayed} if unplayed else {})
    flags: Counter[str] = Counter()
    rows: list[dict[str, Any]] = []
    parts: dict[str, list[tuple[np.ndarray, np.ndarray, float]]] = {name: [] for name in MODELS}
    for event_id, game in sorted(played.items(), key=lambda kv: (kv[1]["date"], kv[1]["start_utc"], kv[0])):
        kinds = lines.get(event_id, {})
        if "saved" not in kinds:
            if "excluded" in kinds:
                excluded[str(kinds["excluded"]["data"]["reason"])] += 1
            else:
                excluded["SEEN_NEVER_SAVED" if kinds else "NOT_IN_LOG"] += 1
            continue
        record = kinds["saved"]
        tip, start = _utc(record["data"]["tip_utc"]), _utc(game["start_utc"])
        written = max(_utc(record["data"]["saved_utc"]), _utc(record["utc"]))
        if written >= min(tip, start):
            excluded["SAVED_AFTER_TIP"] += 1
            continue
        if abs(start - tip) > MOVED:
            excluded["TIP_MOVED"] += 1
            continue
        home, away = int(game["home_score"]), int(game["away_score"])
        if home == away:
            excluded["NO_FINAL_RESULT"] += 1
            continue
        joints = _joints(root / chainlog.GAMES / event_id, event_id)
        if isinstance(joints, str):
            excluded[joints] += 1
            continue
        row, column = home - away + MARGIN_MAX, home + away - TOTAL_MIN
        if not (0 <= row < len(MARGINS) and 0 <= column < len(TOTALS)):
            excluded["OFF_LATTICE"] += 1  # no model has a probability for it
            continue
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
    }
    return frame, distributions, counts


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


def read(
    *,
    manifest_sha256: str,
    now: datetime,
    root: Path,
    results: Results = load_results,
    manifest: Path = MANIFEST,
    repo: Path = REPO,
    out: Path = OUT,
) -> dict[str, Any]:
    """The keyword arguments beyond the hash are for tests; the command line exposes none of them."""
    marker = out / MARKER
    if marker.exists():
        raise Refused(f"the read was already started: {marker}")
    if now < NOT_BEFORE:
        raise Refused(f"sealed until the 2027-28 playoffs are over (not before {NOT_BEFORE.date()})")
    check_manifest(manifest, manifest_sha256, repo)
    records = check_log(root, manifest_sha256)
    games = results()
    check_playoffs_over(games)
    frame, distributions, counts = collect(root, records, games)
    head = records[-1]["hash"]
    out.mkdir(parents=True, exist_ok=True)
    started = {"utc": now.isoformat(), "freeze_manifest_sha256": manifest_sha256, "chain_head": head}
    try:
        with open(marker, "x", encoding="utf-8") as handle:
            json.dump(started, handle)
            handle.flush()
            os.fsync(handle.fileno())
    except FileExistsError as error:
        raise Refused(f"the read was already started: {marker}") from error
    report = {**started, "time_witness": WITNESS, **counts, **score(frame, distributions)}
    blob = json.dumps(report, indent=2).encode()
    (out / RESULT).write_bytes(blob)
    report["result_sha256"] = hashlib.sha256(blob).hexdigest()
    return report


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest-sha256", required=True, help="hash of the freeze manifest")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        report = read(
            manifest_sha256=args.manifest_sha256,
            now=datetime.now(UTC),
            root=default_root(),  # the one root the runner marks as the test
        )
    except (Refused, chainlog.ChainError) as error:
        print(f"refused: {error}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
