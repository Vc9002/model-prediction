"""The NCAAB total v6.1 forward test (sealed test A5): section 9 of
``outputs/ncaab/total_v6_1_challenger/REPORT.md``, numbers as frozen in ``holdout_result.json: forward_test``.

A sibling of ``challenger.py`` so that the pinned script stays unchanged; the replay, the bootstrap and the
per-row scores are that script's own functions. Choices made where section 9 is silent are listed in
``FORWARD_READ_NOTES_261204.md`` next to this file.

    counts (default)  cohort and paired-game counts, trigger status and a rehearsal on made-up totals
    read              the SINGLE read. Not before 2027-01-14 and 1,263 paired games; refuses a second run

Run from the live checkout (the read log and the local history file belong to the checkout that runs it):

    python scripts/ncaab_research/total_v6_1/forward_read.py
    python scripts/ncaab_research/total_v6_1/forward_read.py read --allow-forward-outcomes

Games without a total through the cutoff block the read unless ``--accept-unresolved N`` gives exactly the
count that counts mode prints as ``games_without_a_total_through_the_cutoff``.

The read runs only from the main checkout and leaves a marker under the git common directory
(``sealed_guard``). The ledger is opened read-only.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
if str(HERE.parent) not in sys.path:
    sys.path.append(str(HERE.parent))


def _load_pinned() -> Any:
    name = "_ncaab_total_v6_1_pinned"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, HERE / "challenger.py")
        if spec is None or spec.loader is None:
            raise ImportError("cannot load total_v6_1/challenger.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


ch = _load_pinned()

import numpy as np
import sealed_guard

SCRIPT_REL = "scripts/ncaab_research/total_v6_1/forward_read.py"
FORWARD_FIRST_DAY = "2026-12-03"  # ET dates after the 2026-12-02 commit
FORWARD_N_MIN = 1263
FORWARD_EARLIEST = "2027-01-14"
STATUSES = ("settled", "superseded", "open")
# where the log and result are committed, whatever ``ch.OUT`` is pointed at
READ_LOG_REL = "outputs/ncaab/total_v6_1_challenger/read_log.jsonl"
RESULT_REL = "outputs/ncaab/total_v6_1_challenger/forward_result.json"
MARKER_NAME = "ncaab_total_v6_1_forward"
GUARD_REPO = REPO
UNRESOLVED_COUNT = "games_without_a_total_through_the_cutoff"  # printed by counts, recorded when accepted


def refuse(msg: str) -> None:
    print(f"REFUSED: {msg}", file=sys.stderr)
    raise SystemExit(2)


def result_path() -> Path:
    return ch.OUT / "forward_result.json"


# ============================================================================================ cohort
def load_rows(db: Path) -> list[dict[str, Any]]:
    """The pinned Flat v6 total loader, plus the artifact hash and the void marker (a voided pick is stored as
    status 'settled', result 'push': it must neither stand as a game nor supply a total). A row settled from
    the contract resolution stores made-up scores with one side at 0: those are dropped, so the total comes from
    another row or the history file, or stays unresolved."""
    if not Path(db).is_file():
        refuse(f"ledgers db not found: {db}")
    conn = ch.open_ledger_ro(Path(db))
    try:
        rows = ch.load_ledger_rows(conn, statuses=STATUSES)
        extra = {
            pick: (artifact, bool(voided))
            for pick, artifact, voided in conn.execute(
                "SELECT pick_id, model_artifact_hash, "
                "trim(coalesce(json_extract(decision_payload_json, '$.void_reason'), '')) <> '' "
                "FROM ledger_records WHERE ledger_tier = 'flat' AND sport = 'ncaab' "
                "AND model_id = 'ncaab-total-v6' AND market_type = 'total'"
            )
        }
    finally:
        conn.close()
    for r in rows:
        r["artifact"], r["voided"] = extra.get(r["pick_id"], (None, False))
        if r["voided"]:
            r["status"] = "void"
        r["placeholder_score"] = r["home_score"] == 0 or r["away_score"] == 0
        if r["placeholder_score"]:
            r["home_score"] = r["away_score"] = None
    return rows


def build(rows: list[dict[str, Any]], history: dict, today: str) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """One game per event: the final pre-tip row, ET dates 2026-12-03 up to the day before ``today``. ``y`` is
    None while no actual total can be resolved."""
    by_event: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_event[str(r["event_id"])].append(r)
    games: list[dict[str, Any]] = []
    excluded: Counter = Counter()
    for event_id, mine in by_event.items():
        chosen = ch.final_pretip_row(mine)
        if chosen is None:
            excluded["no_pretip_row"] += 1
            continue
        day = ch.et_date_of_utc(chosen["start_utc"])
        if not FORWARD_FIRST_DAY <= day < today:
            excluded["outside_cohort_dates"] += 1
            continue
        if chosen["voided"]:
            excluded["final_pretip_row_voided"] += 1
            continue
        if None in (chosen["E"], chosen["S"], chosen["sample"]) or chosen["line"] is None:
            excluded["missing_projection_or_line"] += 1
            continue
        actual, source = ch.resolve_actual(chosen, mine, history)
        games.append(
            {
                "event_id": event_id,
                "date": day,
                "line": float(chosen["line"]),
                "y": actual or None,  # a total of 0 is an unplayed game stored as final
                "actual_source": source if actual else "none",
                "E": float(chosen["E"]),
                "S": float(chosen["S"]),
                "s": float(chosen["sample"]),
                "raw": chosen["raw"],
                "artifact": chosen["artifact"],
            }
        )
    games.sort(key=lambda g: (g["date"], g["event_id"]))
    return games, dict(sorted(excluded.items()))


def is_paired(g: dict[str, Any]) -> bool:
    """A game with an over-under log loss for both models: it has a total and the total is not the line (the
    ``valid`` mask n_min was sized on)."""
    return g["y"] is not None and g["y"] != g["line"]


def trigger(games: list[dict[str, Any]], today: str) -> dict[str, Any]:
    """Met from 2027-01-14 once 1,263 games are paired. The cohort ends with the whole ET date on which the
    running paired count first reached 1,263."""
    per_day = Counter(g["date"] for g in games if is_paired(g))
    running, cutoff = 0, None
    for day in sorted(per_day):
        running += per_day[day]
        if running >= FORWARD_N_MIN:
            cutoff = day
            break
    paired = sum(per_day.values())
    if today < FORWARD_EARLIEST:
        return {"met": False, "cutoff": cutoff, "paired": paired, "why": f"not before {FORWARD_EARLIEST}"}
    if cutoff is None:
        return {"met": False, "cutoff": None, "paired": paired, "why": f"{paired} of {FORWARD_N_MIN} paired games"}
    return {"met": True, "cutoff": cutoff, "paired": paired, "why": f"paired game {FORWARD_N_MIN} fell on {cutoff}"}


# ============================================================================================ scoring
def score(recs: list[dict[str, Any]]) -> dict[str, Any]:
    """Primary and secondary only, v6.1 (frozen artifact) against v6 rebuilt from the stored projections."""
    c = ch.cohort_from_records(recs)
    old = ch.per_row_scores(c, ch.apply_params(c, ch.identity_params()))
    new = ch.per_row_scores(c, ch.apply_params(c, ch.frozen_params()))
    boot = ch.ClusterBootstrap(c.dates)
    paired = ch.paired_block(old, new, boot, np.ones(len(c), dtype=bool), c.dates)
    ou, mae = paired["ou_log_loss"], paired["mae"]
    valid = old["valid"] & new["valid"]
    return {
        "games_scored": len(c),
        "paired_games": int(valid.sum()),
        "game_days": len(set(c.dates)),
        "primary_over_under_log_loss": {
            "v6": float(old["ou_loss"][valid].mean()),
            "v6_1": float(new["ou_loss"][valid].mean()),
            "v6_1_minus_v6": ou,
        },
        "secondary_total_mae_points": {
            "v6": float(old["abs"].mean()),
            "v6_1": float(new["abs"].mean()),
            "v6_1_minus_v6": mae,
        },
        "pass_rule": "mean difference < 0 and 95% date-cluster upper bound < 0; FAIL is final",
        "verdict": "PASS" if ou["mean"] < 0 and ou["hi"] < 0 else "FAIL",
    }


def rehearse(games: list[dict[str, Any]]) -> int:
    """Run the whole computation on made-up totals (over, under, push), so a code fault surfaces before the read
    is spent."""
    fake = [{**g, "y": g["line"] + (3.5, -3.5, 0.0)[i % 3]} for i, g in enumerate(games)]
    if fake:
        score(fake)
    return len(fake)


# ============================================================================================ guards + commands
def _git(args: list[str]) -> bool:
    done = subprocess.run(["git", *args], cwd=REPO, env=sealed_guard.git_env(), capture_output=True, check=False)
    return done.returncode == 0


def head_commit() -> str:
    """This checkout's HEAD for the read log. Not ``ch.git_head``: the pinned script lets an inherited GIT_DIR
    name another repository's commit."""
    head = sealed_guard.git_out(GUARD_REPO, ["rev-parse", "HEAD"])
    if not head:
        refuse("git could not name HEAD")
    return head


def refusals() -> list[str]:
    """Every pin or one-read reason the read must not run, apart from the trigger itself."""
    reasons: list[str] = []
    module, artifact = ch.PIN_PATHS[1], ch.PIN_PATHS[2]
    if not _git(["diff", "--quiet", "HEAD", "--", *ch.PIN_PATHS, SCRIPT_REL, sealed_guard.SCRIPT_REL]):
        reasons.append("a script, the module or the frozen artifact differs from HEAD")
    for rel in (artifact, SCRIPT_REL, sealed_guard.SCRIPT_REL):
        if not _git(["ls-files", "--error-unmatch", rel]):
            reasons.append(f"{rel} is not committed")
    if not (ch.FIT_PATH.exists() and ch.ARTIFACT_OUT.exists()):
        reasons.append("fit_selection.json or the artifact is missing")
    elif ch.sha256_file(ch.ARTIFACT_OUT) != json.loads(ch.FIT_PATH.read_text(encoding="utf-8")).get("artifact_sha256"):
        reasons.append("the artifact sha256 differs from fit_selection.json")
    entries = ch.read_log_entries()
    holdout = next((e for e in entries if e.get("cmd") == "holdout"), None)
    if holdout is None:
        reasons.append("read_log.jsonl has no holdout read to freeze the module and artifact against")
    elif not _git(["diff", "--quiet", str(holdout.get("head")), "HEAD", "--", module, artifact]):
        reasons.append("the module or the artifact changed since the holdout read")
    if any(e.get("cmd") == "forward" for e in entries):
        reasons.append("read_log.jsonl already records the forward read: it is read once")
    if result_path().exists():
        reasons.append("forward_result.json exists: the forward test is read once")
    spec = {}
    if ch.HOLDOUT_PATH.exists():
        spec = json.loads(ch.HOLDOUT_PATH.read_text(encoding="utf-8")).get("forward_test") or {}
    frozen = (spec.get("n_min"), spec.get("first_game_day"), spec.get("earliest_read_date"))
    if frozen != (FORWARD_N_MIN, FORWARD_FIRST_DAY, FORWARD_EARLIEST):
        reasons.append("holdout_result.json's forward test differs from the numbers in this script")
    if not ch.HISTORY_FILE.exists():  # the pinned loader would silently return no totals
        reasons.append(f"the history file {ch.HISTORY_FILE} does not exist")
    reasons += sealed_guard.read_once_refusals(
        GUARD_REPO, MARKER_NAME, ((RESULT_REL, None), (READ_LOG_REL, '"cmd": "forward"'))
    )
    return reasons


def from_history(games: list[dict[str, Any]]) -> int:
    return sum(1 for g in games if g["actual_source"] == "history_file")


def unresolved_through(games: list[dict[str, Any]], cutoff: str) -> int:
    """Cohort games through the cutoff with no total: the count ``--accept-unresolved`` must give exactly."""
    return sum(1 for g in games if g["y"] is None and g["date"] <= cutoff)


def counts_report(db: Path, today: str) -> dict[str, Any]:
    """Counts only. Games without a total and games whose total is the line are reported together."""
    rows = load_rows(db)
    games, excluded = build(rows, ch.load_history_totals(), today)
    state = trigger(games, today)
    unresolved = unresolved_through(games, state["cutoff"]) if state["cutoff"] else None
    return {
        "as_of_et_date": today,
        "cohort_games_so_far": len(games),
        "paired_games_so_far": state["paired"],
        "not_paired_no_total_or_push": len(games) - state["paired"],
        "game_days": len({g["date"] for g in games}),
        "n_min": FORWARD_N_MIN,
        "earliest_read_date": FORWARD_EARLIEST,
        "trigger_met": state["met"],
        "trigger": state["why"],
        UNRESOLVED_COUNT: unresolved,
        "totals_from_the_history_file": from_history(games),
        "served_artifact_hashes": dict(Counter(str(g["artifact"]) for g in games)),
        "excluded_events": excluded,
        "ledger_rows_with_placeholder_scores_ignored": sum(1 for r in rows if r["placeholder_score"]),
        "read_refusals_other_than_trigger": refusals(),
        "rehearsal_on_made_up_totals": f"ok ({rehearse(games)} games)",
    }


def cmd_read(a: argparse.Namespace) -> int:
    if not a.allow_forward_outcomes:
        refuse("the read needs --allow-forward-outcomes; it can be run once")
    reasons = refusals()
    if reasons:
        refuse("; ".join(reasons))
    today = ch.today_et_date()
    games, excluded = build(load_rows(Path(a.ledger)), ch.load_history_totals(), today)
    state = trigger(games, today)
    if not state["met"]:
        refuse(f"trigger not met: {state['why']}")
    cutoff = state["cutoff"]
    window = [g for g in games if g["date"] <= cutoff]
    unresolved = unresolved_through(games, cutoff)
    given = a.accept_unresolved
    if unresolved != (given or 0):  # no flag accepts zero
        told = "not accepted" if given is None else f"--accept-unresolved {given} was given"
        refuse(
            f"{unresolved} cohort games through {cutoff} have no total yet ({told}): backfill and settle first, "
            f"or give --accept-unresolved exactly the count counts mode prints as {UNRESOLVED_COUNT}"
        )
    accepted = {UNRESOLVED_COUNT: unresolved}
    scored = [g for g in window if g["y"] is not None]
    rehearse(scored)
    # the whole log line, git head included, exists before the marker: nothing that can fail sits between them
    # (``ch.append_read_log`` asks git for the head while it writes)
    line = json.dumps(
        {
            "cmd": "forward",
            "utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "head": head_commit(),
            "artifact_sha256": ch.sha256_file(ch.ARTIFACT_OUT),
            "accepted_gaps": accepted,
        },
        sort_keys=True,
    )
    sealed_guard.claim(GUARD_REPO, MARKER_NAME, {"cutoff_date": cutoff, "read_on_et_date": today})
    with ch.READ_LOG.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(line + "\n")
    result = {
        "read_on_et_date": today,
        "first_date": scored[0]["date"],
        "cutoff_date": cutoff,
        "games_without_a_total_left_out": unresolved,
        "accepted_gaps": accepted,
        "totals_from_the_history_file": from_history(scored),
        "excluded_events_all_dates": excluded,
        **score(scored),
    }
    result_path().write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))
    print(f"wrote {result_path()}; commit it with {ch.READ_LOG.name}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", nargs="?", choices=["counts", "read"], default="counts")
    p.add_argument("--ledger", default=str(ch.LEDGER_DEFAULT))
    p.add_argument("--allow-forward-outcomes", action="store_true", help="required by read")
    p.add_argument(
        "--accept-unresolved", type=int, metavar="N", help="read although exactly N games through the cutoff have no total"
    )
    a = p.parse_args(argv)
    if a.stage == "read":
        return cmd_read(a)
    print(json.dumps(counts_report(Path(a.ledger), ch.today_et_date()), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
