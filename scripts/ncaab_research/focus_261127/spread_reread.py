"""The one read of NCAAB spread v7 against the research ridge on the ten game dates 11-28..12-07.

Registration: ``docs/research/ncaab_spread_v7_clean_reread_261204.md``. Spread only, served against
research only: the research total is the sealed W3 candidate, and the other shadow probabilities belong
to a separate calibration re-read, so neither is computed into the result.

    python spread_reread.py status   # counts only
    python spread_reread.py read     # once, on or after 2026-12-08 ET
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from datetime import datetime, timedelta
from typing import Any

import focus_common as c
import frame
import fullcohort
import model
import numpy as np
import pandas as pd

DOC_REL = "docs/research/ncaab_spread_v7_clean_reread_261204.md"
# anything that could move a figure; a dirty file here would decide the single read unseen
PINNED_PATHS = (
    DOC_REL,
    "scripts/ncaab_research",
    "outputs/ncaab/inv_calibration_261127/frozen_calibrators.json",
    "outputs/ncaab/inv_ensemble_261127/frozen_fits.json",
    "src/model_prediction",
)
SCRIPT_REL = "scripts/ncaab_research/focus_261127/spread_reread.py"
OUT = c.OUT / "spread_reread_261204"
READ_LOG = OUT / "read_log.jsonl"
RESULT = OUT / "result.json"
# 11-27 is left out: the 11-28 full-cohort read already published served against research for it
FIRST_DAY, LAST_DAY = "2026-11-28", "2026-12-07"
READ_FROM = "2026-12-08"
MIN_DATES = 10
# a postponement or an unmatched name is permanent; more than this is a missed box download
MAX_LOST_SHARE = 0.03
MAX_LOST_SHARE_ONE_DATE = 0.25
MIN_LOST_ONE_DATE = 3
# a lost game this close to its tip may simply not be final yet; waiting costs nothing
RECENT_TIP = timedelta(hours=14)
# the research features are built from player boxes; through 12-03 none of 1,807 team boxes lacked one
MAX_NO_PLAYER_BOX_SHARE = 0.01
MARKET = "spread"


def _git(args: list[str]) -> str | None:
    if str(c.RES) not in sys.path:
        sys.path.append(str(c.RES))
    import sealed_guard

    # an inherited GIT_DIR or GIT_INDEX_FILE would answer the guard from somewhere else
    done = subprocess.run(
        ["git", *args], cwd=c.REPO, env=sealed_guard.git_env(), capture_output=True, text=True, check=False
    )
    return done.stdout.strip() if done.returncode == 0 else None


def guard(today: str, git: Callable[[list[str]], str | None] = _git) -> str:
    """Refuse an early, repeated or unpinned read before any outcome is touched. Returns HEAD."""
    if today < READ_FROM:
        c.refuse(f"the read opens on {READ_FROM} ET (today {today})")
    if READ_LOG.exists() or RESULT.exists():
        c.refuse(f"the single read was already taken: see {OUT}")
    for path in (READ_LOG, RESULT):
        committed = git(["log", "--all", "-1", "--format=%H", "--", path.relative_to(c.REPO).as_posix()])
        if committed is None or committed:
            c.refuse("the single read was already committed on some branch, or git could not be asked")
    if git(["ls-files", "--error-unmatch", DOC_REL, SCRIPT_REL]) is None:
        c.refuse("the registration and the scorer must be committed before the read")
    dirty = git(["status", "--porcelain", "--", *PINNED_PATHS])
    if dirty != "":
        c.refuse(f"uncommitted changes under the pinned paths: {dirty}")
    head = git(["rev-parse", "HEAD"])
    if not head:
        c.refuse("git could not name HEAD")
    return head


def check_model() -> str:
    """The frozen research spec, and the ridge artifact it names, unchanged."""
    spec_sha = model.spec_sha()
    if spec_sha != model.SPEC_STAMP.read_text(encoding="utf-8").split()[0]:
        c.refuse("model spec differs from its sha256 stamp")
    pinned = model.load_spec()["components"][MARKET]["bc_artifact"]["content_sha256"]
    artifact = json.loads(model.BC_ART[MARKET].read_text(encoding="utf-8"))
    if c.canonical_sha(artifact) != pinned:
        c.refuse("the spread ridge artifact differs from the one the model spec pins")
    return spec_sha


@contextmanager
def empty_boxes_left_out() -> Iterator[None]:
    """Keep ESPN's empty summaries (a "Final" with no field-goal attempt) out of the research history.

    The shared loader takes them as real 0-0 games, which moves both teams' later research features while
    the served figure, saved at decision time, stays put."""
    original = c.fw.event_from_player_box

    def played_only(record: dict[str, Any], conference: dict[str, bool]) -> dict[str, Any] | None:
        event = original(record, conference)
        if event is None or not (event["home"]["fga"] and event["away"]["fga"]):
            return None
        return event

    c.fw.event_from_player_box = played_only
    try:
        yield
    finally:
        c.fw.event_from_player_box = original


def served_rows(first: str, last: str) -> tuple[pd.DataFrame, dict[str, int]]:
    """Full-cohort rule of the 11-28 read, spread only: the earliest pre-tip served v7 row per game, any
    quote provenance, with the research prediction. No outcome is touched. The second value counts the
    season's ledger rows the rule set aside (rows after tip, archived identity collisions, and so on)."""
    rows, archived = fullcohort.load_rows(c.fw.DEFAULT_LEDGER)
    keys, set_aside = fullcohort.earliest_rows(rows, archived, MARKET, last)
    keys = [k for k in keys if k["game_day"] >= first]
    if not keys:
        return pd.DataFrame(), dict(set_aside)
    by_day: dict[str, list] = {}
    for k in keys:
        by_day.setdefault(k["game_day"], []).append(k)
    schedule = frame.schedule_for(sorted(by_day))
    for day, day_keys in by_day.items():
        c.fw.map_espn(day_keys, {day: schedule[day]})
    for k in keys:
        fullcohort.served_fields(k)
    d = pd.DataFrame(keys)
    d["no_call"] = d["no_call"].where(d["no_call"].notna(), None)
    d["neutral"] = d["espn_neutral"].fillna(False).astype(bool)
    for col in ("mu", "scale", "line_home"):
        d[col] = pd.to_numeric(d.get(col), errors="coerce")
    d["p_served"] = model.p_at(d["mu"], d["scale"], d["line_home"], d["dist"].fillna("t8").to_numpy())
    d["espn_event_id"] = d["espn_event_id"].astype(str).where(d["no_call"].isna(), "")
    d["decision_ts"] = d["created_at_utc"].map(lambda s: c.fw.parse_utc(s).timestamp())
    d["tip_ts"] = d["event_start_utc"].map(lambda s: c.fw.parse_utc(s).timestamp())
    usable = d["no_call"].isna() & d["mu"].notna() & d["line_home"].notna()
    with empty_boxes_left_out():
        parts = [frame.features(g, day) for day, g in d[usable].groupby("decision_day")]
    if parts:
        f = pd.concat(parts, ignore_index=True).drop_duplicates("pick_id")
        d = d.merge(
            f[["pick_id", *[x for x in f.columns if x != "pick_id" and x not in d.columns]]],
            on="pick_id",
            how="left",
        )
    for col in ("mu_r", "mu_r_point", "sd_r", "p_r", "p_r_unshrunk"):
        d[col] = np.nan
    if usable.any():
        predicted = model.predict_frame(d[usable.to_numpy()].reset_index(drop=True))
        for col in predicted.columns:
            d.loc[usable.to_numpy(), col] = predicted[col].to_numpy()
    # one ESPN game once, whatever the ledger called it
    d = d.sort_values(["created_at_utc", "pick_id"])
    repeat = d["espn_event_id"].ne("") & d.duplicated("espn_event_id")
    return d[~repeat].reset_index(drop=True), dict(set_aside)


def cohort(
    rows: pd.DataFrame, games: Mapping[str, Mapping[str, Any]], now: datetime
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """The scored population (completed D1 games) and, per date, what was lost before it."""
    box = rows["espn_event_id"].map(lambda e: games.get(e))
    lost = box.isna()  # unmatched, or no completed box: the way a missed download shows
    d1 = box.map(lambda g: bool(g and g["d1"]))
    per_date = {
        day: {"served": len(part), "lost": int(lost[part.index].sum()), "d1": int(d1[part.index].sum())}
        for day, part in rows.groupby("game_day")
    }
    recent = rows["event_start_utc"].map(lambda s: now - c.fw.parse_utc(s) < RECENT_TIP)
    counts = {
        "served": len(rows),
        "lost": int(lost.sum()),
        "lost_recently_tipped": int((lost & recent).sum()),
        "not_d1": int((~lost & ~d1).sum()),
        "by_date": per_date,
    }
    return rows[d1.to_numpy()].reset_index(drop=True), counts


def check_complete(counts: Mapping[str, Any]) -> None:
    """Refuse, before the read is logged, anything that looks like boxes still to be downloaded."""
    if not counts["served"]:
        c.refuse("no served spread rows in the window")
    if counts["lost_recently_tipped"]:
        c.refuse(
            f"{counts['lost_recently_tipped']} games that tipped recently have no completed box yet: wait"
        )
    bad = sorted(
        day
        for day, n in counts["by_date"].items()
        if n["lost"] == n["served"]
        or (n["lost"] >= MIN_LOST_ONE_DATE and n["lost"] > MAX_LOST_SHARE_ONE_DATE * n["served"])
    )
    share = counts["lost"] / counts["served"]
    if bad or share > MAX_LOST_SHARE:
        c.refuse(
            f"{counts['lost']} of {counts['served']} served games have no completed box (bad dates: {bad}): "
            "backfill the boxes and run again"
        )


def _played(record: Mapping[str, Any]) -> bool:
    """A final player box in which both sides took a shot."""
    if not str(record.get("status_detail") or "").startswith("Final"):
        return False
    return all(((record.get(side) or {}).get("totals") or {}).get("fga") for side in ("home", "away"))


def box_ids(last: str) -> dict[str, tuple[set[str], set[str]]]:
    """Per date: completed team-box games and player-box games that were played. Ids only."""
    out: dict[str, tuple[set[str], set[str]]] = {}
    sources = (
        (c.fw.SERVING_BOXES, lambda r: r.get("status") == "completed"),
        (c.fw.SERVING_PBOXES, _played),
    )
    for side, (base, final) in enumerate(sources):
        for folder in base.iterdir():
            if not folder.is_dir() or not c.fw.SEASON_2027_FIRST_DAY <= folder.name <= last:
                continue
            for file in folder.glob("*.json"):
                record = json.loads(file.read_bytes())
                if final(record):
                    out.setdefault(folder.name, (set(), set()))[side].add(str(record["event_id"]))
    return out


def check_player_boxes(ids: Mapping[str, tuple[set[str], set[str]]]) -> int:
    """The research side must not be run on a history with holes the served side never had."""
    team = sum(len(t) for t, _ in ids.values())
    lacking = {day: len(t - p) for day, (t, p) in ids.items() if t - p}
    bad = sorted(
        day
        for day, n in lacking.items()
        if n >= MIN_LOST_ONE_DATE and n > MAX_LOST_SHARE_ONE_DATE * len(ids[day][0])
    )
    total = sum(lacking.values())
    if not team or bad or total > MAX_NO_PLAYER_BOX_SHARE * team:
        c.refuse(
            f"{total} of {team} completed games have no usable player box (bad dates: {bad}): capture them "
            "first (the daily job treats an existing empty file as done)"
        )
    return total


def real_finals(finals: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Drop any score source holding a zero: a "Final" with empty point totals has been seen here."""
    return {
        event: {name: points for name, points in sources.items() if all(v > 0 for v in points.values())}
        for event, sources in finals.items()
    }


def joined(rows: pd.DataFrame) -> pd.DataFrame:
    out, _ = c.fw.join_outcomes(rows, real_finals(c.fw.index_final_scores(LAST_DAY)), True)
    return out


def check_finals(d: pd.DataFrame) -> int:
    """Completed games that still lack a usable score; refuses when there are too many."""
    if not len(d):
        c.refuse("no completed D1 game to score")
    lacking = d["actual_margin"].isna()
    empty = sorted(day for day, part in lacking.groupby(d["game_day"]) if part.all())
    if empty or lacking.mean() > MAX_LOST_SHARE:
        c.refuse(
            f"{int(lacking.sum())} of {len(d)} completed games have no usable score (dates with none: {empty})"
        )
    return int(lacking.sum())


def check_dates(d: pd.DataFrame) -> None:
    """Every window date must be able to enter the paired figures, which is knowable before any figure."""
    paired = d[d["p_r"].notna() & d["actual_margin"].notna()]
    absent = sorted(set(frame.day_list(FIRST_DAY, LAST_DAY)) - set(paired["game_day"]))
    if absent:
        c.refuse(f"no game with both a research prediction and a score on: {absent} (amend before reading)")


def verdict(acc: Mapping[str, Any]) -> str:
    same = acc.get("same_games") or {}
    mae, brier = same.get("d_mae") or {}, same.get("d_brier") or {}
    if mae.get("n_days", 0) < MIN_DATES or not brier.get("n"):
        return "INSUFFICIENT"
    low, high = mae["ci95"]
    if low > 0 and brier["point"] >= 0:
        return "RESEARCH_MORE_ACCURATE"
    if high < 0:
        return "SERVED_MORE_ACCURATE"
    return "NOT_DISTINGUISHABLE"


def prepare(first: str, last: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Everything up to the join: outcome-free, so it can refuse without spending anything."""
    no_player_box = check_player_boxes(box_ids(last))
    rows, set_aside = served_rows(first, last)
    if not len(rows):
        c.refuse("no served spread rows in the window")
    d, counts = cohort(rows, fullcohort.settled_d1_games(last), c.utc_now())
    check_complete(counts)
    counts.update(
        without_a_research_prediction=int(d["p_r"].isna().sum()),
        season_ledger_rows_set_aside=set_aside,
        season_games_without_a_player_box=no_player_box,
    )
    return d, counts


def read() -> dict[str, Any]:
    head = guard(c.et_today())
    spec_sha = check_model()
    rows, counts = prepare(FIRST_DAY, LAST_DAY)
    scored = joined(rows)
    missing = check_finals(scored)
    check_dates(scored)
    # the log line goes down before any figure exists, so a crash while scoring cannot buy a second look
    OUT.mkdir(parents=True, exist_ok=True)
    line = {
        "read_at_utc": c.utc_now().isoformat(timespec="seconds"),
        "head": head,
        "model_spec_sha256": spec_sha,
    }
    with open(READ_LOG, "x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(line, sort_keys=True) + "\n")
    acc = fullcohort.acc_block(scored)
    out = {
        "window": [FIRST_DAY, LAST_DAY],
        "head": head,
        "model_spec_sha256": spec_sha,
        "population": counts,
        "completed_games_without_a_score": missing,
        "accuracy": acc,
        "verdict": verdict(acc),
    }
    c.write_json(RESULT, out)
    return out


def status() -> dict[str, Any]:
    days = [d for d in frame.day_list(FIRST_DAY, LAST_DAY) if (c.fw.SERVING_BOXES / d).is_dir()]
    return {
        "window": [FIRST_DAY, LAST_DAY],
        "read_opens_et": READ_FROM,
        "dates_with_a_box_directory": len(days),
        "read_taken": READ_LOG.exists() or RESULT.exists(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=("status", "read"))
    args = parser.parse_args(argv)
    out = status() if args.command == "status" else read()
    print(json.dumps(c.clean(out), indent=1, sort_keys=True, default=c._jsonable))
    if args.command == "read":
        print(f"written to {RESULT}: commit it with {READ_LOG.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
