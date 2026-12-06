"""RESEARCH ONLY, corrected rerun of the 261127 S2 study after the 2026-12-02 clock fix.

quick-261202-t3h. The pinned 261127 rule, structure.py and its card are read, never written. The
order is fixed: rule pin, this script committed, input hashes, an outcome-free comparison of first
moves, an exact reproduction of the original S2 numbers on the pre-fix archive, and only then the same
S2 block on the corrected archive. The pinned rule text calls the stored stamps "lineDate UTC", so the
corrected run sits outside that pre-registration: no new verdict is issued.

Exit 0 written, 2 refused (pin, commit, output folder or input hash), 3 reproduction failed.

    python scripts/nba_research/lab_261127/clockfix_s2_rerun_261202.py
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lab_common as lc
import structure as st

from model_prediction.data_sources.nba_backfill_odds import TR_CLOCK_SHIFT_FROM_UTC, correct_tr_line_date
from model_prediction.domain import EASTERN, parse_utc

SCRIPT = Path(__file__).resolve()
OUT = st.OUT / "clockfix_261202"
CARD = st.OUT / "structure_card.json"
MIGRATION = OUT / "migration.json"
PRE_ARCHIVE = st.ESPN_LINES.with_name("espn_lines.pre_clockfix.jsonl")
PRE_SHA = "bacc1ed435e8948e42ca6f07bb304a6c253cb81526c20085df07153a5b5893d8"
MARKETS = ("spread", "total")
LABEL = "CORRECTED RERUN"
CLASSES = ("both_none", "identical", "time_shifted", "added", "removed", "replaced")
SAME_MOVE_KEYS = ("pre_line", "post_line", "direction", "opening_jump")
UNTOUCHED_SEASONS = ("2017", "2018")  # their regular seasons end before the shift instant
TOLERANCE = 1e-12
# Documents that might quote the pre-fix S2 figures; each is searched, and only hits are listed.
CITING_CANDIDATES = (
    "outputs/nba/lab_261127/structure_card.md",
    "outputs/nba/lab_261127/structure_card.json",
    "outputs/nba/nba_improvement_phase1_261127.md",
    ".planning/quick/261127-3kr-nba-model-improvement-phase-1-new-and-im/261127-3kr-SUMMARY.md",
    ".planning/quick/261127-3kr-nba-model-improvement-phase-1-new-and-im/T3-NOTES.md",
    "docs/handoffs/HANDOFF.md",
)
S2_FIGURES = re.compile(r"(?<![\d.,])(?:4,?590|7,?371)(?!\d)|(?<![\d.])(?:53\.3|54\.4)%")
BASE_MANIFEST = "outputs/nba/lab_261127/base_manifest.json"


# ------------------------------------------------------------------ first moves (outcome-free)


def classify(old: Mapping[str, Any] | None, new: Mapping[str, Any] | None) -> str:
    if old is None:
        return "both_none" if new is None else "added"
    if new is None:
        return "removed"
    if any(old[k] != new[k] for k in SAME_MOVE_KEYS):
        return "replaced"
    return "identical" if old["move_utc"] == new["move_utc"] else "time_shifted"


def _stamp(move_utc: str) -> str:
    return parse_utc(move_utc).strftime("%Y-%m-%dT%H:%MZ")


def shift_as_expected(old: Mapping[str, Any], new: Mapping[str, Any], event_start_utc: str) -> bool:
    expected = correct_tr_line_date(_stamp(old["move_utc"]), event_start_utc)
    return expected is not None and parse_utc(expected) == parse_utc(new["move_utc"])


def compare_first_moves(
    old_events: Sequence[Mapping[str, Any]], new_events: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Per event and market, how the first qualifying move changed. Reads lines and times only."""
    new_by_id = {e["event_id"]: e for e in new_events}
    if set(new_by_id) != {e["event_id"] for e in old_events}:
        raise ValueError("the old and corrected archives yield different event universes")
    counts: dict[str, Counter[str]] = {
        m: Counter({k: 0 for k in (*CLASSES, "shift_as_expected", "shift_unexpected")}) for m in MARKETS
    }
    classes: dict[str, dict[str, str]] = {m: {} for m in MARKETS}
    deltas: dict[str, Counter[str]] = {m: Counter() for m in MARKETS}
    exceptions: list[dict[str, Any]] = []
    for old_event in old_events:
        eid, start = old_event["event_id"], old_event["event_start_utc"]
        pre_boundary = parse_utc(start) < TR_CLOCK_SHIFT_FROM_UTC
        for market in MARKETS:
            old = st.first_qualifying_move(old_event[market], start, market)
            new = st.first_qualifying_move(new_by_id[eid][market], start, market)
            kind = classify(old, new)
            classes[market][eid] = kind
            counts[market][kind] += 1
            flag = kind if kind in ("removed", "replaced") else None
            if kind == "time_shifted":
                minutes = (parse_utc(old["move_utc"]) - parse_utc(new["move_utc"])).total_seconds() / 60.0
                deltas[market][f"{minutes:g}"] += 1
                if shift_as_expected(old, new, start):
                    counts[market]["shift_as_expected"] += 1
                else:
                    counts[market]["shift_unexpected"] += 1
                    flag = "shift_unexpected"
            if flag is None and pre_boundary and kind not in ("identical", "both_none"):
                flag = f"pre_boundary_{kind}"
            if flag is not None:
                exceptions.append(
                    {
                        "event_id": eid,
                        "season_year": old_event["season_year"],
                        "event_start_utc": start,
                        "market": market,
                        "class": flag,
                        "old_move": old,
                        "new_move": new,
                    }
                )
    return {
        "counts": {m: dict(c) for m, c in counts.items()},
        "classes": classes,
        "shift_delta_minutes": {m: dict(sorted(c.items())) for m, c in deltas.items()},
        "exceptions": exceptions,
    }


def explain_exceptions(exceptions: list[dict[str, Any]], migration: Mapping[str, Any]) -> None:
    """Attach the raw and corrected stamps around each exceptional move, and the likely cause."""
    if not exceptions:
        return
    wanted = {e["event_id"] for e in exceptions}
    records = {}
    with st.ESPN_LINES.open(encoding="utf-8") as handle:
        for line in handle:
            rec = json.loads(line)
            if str(rec.get("event_id")) in wanted:
                records[str(rec["event_id"])] = rec
    reordered = {(str(r["event_id"]), r["market"]) for r in migration.get("dst_reorders", [])}
    for item in exceptions:
        items = records.get(item["event_id"], {}).get(f"tr_{item['market']}_movement") or []
        moves = [m for m in (item["old_move"], item["new_move"]) if m]
        stamps = {_stamp(m["move_utc"]) for m in moves}
        near: set[int] = set()
        for i, entry in enumerate(items):
            if entry.get("line_date_raw") in stamps or entry.get("line_date_utc") in stamps:
                near |= {i - 1, i, i + 1}
        item["stamps_around_the_move"] = [
            {k: items[i].get(k) for k in ("line_date_raw", "line_date_utc", "line")}
            for i in sorted(near)
            if 0 <= i < len(items)
        ]
        if (item["event_id"], item["market"]) in reordered:
            item["likely_cause"] = "fall-back DST reorder (listed in migration.json dst_reorders)"
        else:
            item["likely_cause"] = "unexplained: no DST reorder recorded for this event and market"


# ------------------------------------------------------------------ the S2 block (structure.py run_prior)


def s2_block(events: Sequence[Mapping[str, Any]], scoreboard: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """structure.run_prior's S2 recomposed for one events list, without a verdict."""
    stats: dict[str, Any] = {}
    kept_rows: dict[str, list[tuple[dict[str, Any], int]]] = {}
    grades: dict[str, dict[str, int | None]] = {}
    audits = []
    for market in MARKETS:
        moves = st.s2_moves(events, market)
        joined, audit = lc.join_outcomes(moves, scoreboard)
        audits.append(audit)
        graded = [(r, st.grade_s2(market, r, r["home_score"], r["away_score"])) for r in joined]
        pushes = sum(g is None for _, g in graded)
        kept = [(r, g) for r, g in graded if g is not None]
        stat = st.boot_stat([g for _, g in kept], [r["et_date"] for r, _ in kept])
        stat["p_one_sided_normal_approx"] = st.p_one_sided(stat, st.BREAK_EVEN)
        stat["n_moves"] = len(moves)
        stat["median_abs_move_pts"] = (
            statistics.median(abs(m["post_line"] - m["pre_line"]) for m in moves) if moves else None
        )
        stat["pushes"] = pushes
        stat["break_even"] = st.BREAK_EVEN
        sub: dict[str, Any] = {}
        for label, pred in (
            ("opening_jump", lambda r: r["opening_jump"]),
            ("later_move", lambda r: not r["opening_jump"]),
            ("move_up", lambda r: r["direction"] == "up"),
            ("move_down", lambda r: r["direction"] == "down"),
        ):
            part = [(r, g) for r, g in kept if pred(r)]
            if part:
                sub[label] = st.boot_stat([g for _, g in part], [r["et_date"] for r, _ in part])
        by_season = defaultdict(list)
        for r, g in kept:
            by_season[r["season_year"]].append(g)
        sub["per_season_hit_rate"] = {
            str(k): {"n": len(v), "hit": round(sum(v) / len(v), 4)} for k, v in sorted(by_season.items())
        }
        sub["median_minutes_before_tip"] = (
            statistics.median(r["minutes_before_tip"] for r, _ in kept) if kept else None
        )
        stat["descriptive"] = sub
        stats[f"S2_{market}"] = stat
        kept_rows[market] = kept
        grades[market] = {r["event_id"]: g for r, g in graded}
    stats["s2_universe"] = len(events)
    return {"stats": json.loads(json.dumps(stats)), "kept": kept_rows, "grades": grades, "audits": audits}


# ------------------------------------------------------------------ reproduction gate


def mismatches(computed: Any, card: Any, path: str = "") -> list[str]:
    """Every field that differs, keys compared both ways. Floats to 1e-12, per-season tables exactly."""
    if isinstance(card, dict) and isinstance(computed, dict):
        out = [f"{path}{k}: only in the card" for k in sorted(set(card) - set(computed))]
        out += [f"{path}{k}: only in the rerun" for k in sorted(set(computed) - set(card))]
        for key in sorted(set(card) & set(computed)):
            out += mismatches(computed[key], card[key], f"{path}{key}.")
        return out
    if isinstance(card, list) and isinstance(computed, list) and len(card) == len(computed):
        return [
            m
            for i, pair in enumerate(zip(computed, card, strict=True))
            for m in mismatches(*pair, f"{path}{i}.")
        ]
    numbers = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (computed, card))
    exact = "per_season_hit_rate." in path or all(isinstance(v, int) for v in (computed, card))
    if numbers and not exact:
        same = math.isclose(computed, card, rel_tol=0.0, abs_tol=TOLERANCE)
    else:
        same = computed == card and (numbers or type(computed) is type(card))
    return [] if same else [f"{path.rstrip('.')}: rerun {computed!r} != card {card!r}"]


def reproduces(computed: Mapping[str, Any], card: Mapping[str, Any]) -> bool:
    return not mismatches(computed, card)


def reproduction_check(old_run: Mapping[str, Any], card: Mapping[str, Any]) -> dict[str, Any]:
    prior = card["prior_season"]
    found: list[str] = []
    out: dict[str, Any] = {"s2_universe": old_run["stats"]["s2_universe"]}
    if out["s2_universe"] != prior["s2_universe"]:
        found.append(f"s2_universe: rerun {out['s2_universe']} != card {prior['s2_universe']}")
    for market in MARKETS:
        key = f"S2_{market}"
        block = dict(old_run["stats"][key])
        block["verdict"] = st.verdict(block, st.BREAK_EVEN, "VALUE-CONFIRMED")
        found += mismatches(block, prior[key], f"{key}.")
        out[key] = block
    return out | {"passed": not found, "mismatches": found}


# ------------------------------------------------------------------ cohorts and lead times


def identity_checks(
    old_run: Mapping[str, Any], new_run: Mapping[str, Any], classes: Mapping[str, Mapping[str, str]]
) -> list[dict[str, Any]]:
    out = []
    for market in MARKETS:
        old, new = old_run["grades"][market], new_run["grades"][market]
        kinds = classes[market]
        key = f"S2_{market}"
        tables = [r["stats"][key]["descriptive"]["per_season_hit_rate"] for r in (old_run, new_run)]
        same_seasons = all(tables[0].get(s) == tables[1].get(s) for s in UNTOUCHED_SEASONS)
        season_of = {r["event_id"]: str(r["season_year"]) for r, _ in old_run["kept"][market]}
        season_of |= {r["event_id"]: str(r["season_year"]) for r, _ in new_run["kept"][market]}
        season_ids = sorted(
            e for e, s in season_of.items() if s in UNTOUCHED_SEASONS and old.get(e) != new.get(e)
        )
        out.append(
            {
                "market": market,
                "check": "seasons 2017 and 2018 give identical per-season n and hit rate",
                "passed": same_seasons,
                "offending_event_ids": [] if same_seasons else season_ids,
            }
        )
        changed = sorted(
            e
            for e, g in old.items()
            if g is not None and kinds[e] in ("identical", "time_shifted") and new.get(e) != g
        )
        out.append(
            {
                "market": market,
                "check": "every event graded in old with a persisting move has an identical grade in new",
                "passed": not changed,
                "offending_event_ids": changed,
            }
        )
        old_set = {e for e, g in old.items() if g is not None}
        new_set = {e for e, g in new.items() if g is not None}
        dropped = {e for e, k in kinds.items() if k in ("removed", "replaced")}
        added = {e for e in new_set if kinds[e] == "added"}
        difference = sorted((new_set - dropped) ^ ((old_set - dropped) | added))
        out.append(
            {
                "market": market,
                "check": "new graded set equals old graded set plus added events, apart from removed or "
                "replaced events",
                "passed": not difference,
                "offending_event_ids": difference,
            }
        )
    return out


def _quartiles(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "p25": None, "median": None, "p75": None}
    p25, median, p75 = (float(q) for q in np.quantile(np.asarray(values, float), (0.25, 0.5, 0.75)))
    return {"n": len(values), "p25": p25, "median": median, "p75": p75}


def lead_times(
    events: Sequence[Mapping[str, Any]], classes: Mapping[str, Mapping[str, str]]
) -> dict[str, Any]:
    """Corrected minutes before tip of every first move (pushes included), by comparison class."""
    out: dict[str, Any] = {}
    for market in MARKETS:
        moves = st.s2_moves(events, market)
        out[market] = {}
        for group in ("time_shifted", "added"):
            part = [m for m in moves if classes[market][m["event_id"]] == group]
            seasons = sorted({m["season_year"] for m in part})
            out[market][group] = {
                "overall": _quartiles([m["minutes_before_tip"] for m in part]),
                "per_season": {
                    str(s): _quartiles([m["minutes_before_tip"] for m in part if m["season_year"] == s])
                    for s in seasons
                },
            }
    return out


def added_subset(new_run: Mapping[str, Any], classes: Mapping[str, Mapping[str, str]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for market in MARKETS:
        ids = {e for e, k in classes[market].items() if k == "added"}
        kept = [(r, g) for r, g in new_run["kept"][market] if r["event_id"] in ids]
        grades = new_run["grades"][market]
        row: dict[str, Any] = {
            "n_first_moves": len(ids),
            "n_graded": len(kept),
            "pushes": sum(e in grades and grades[e] is None for e in ids),
            "unjoinable": len(ids - set(grades)),
            "n_dates": 0,
            "point": None,
            "plain95": None,
        }
        if kept:
            stat = st.boot_stat([g for _, g in kept], [r["et_date"] for r, _ in kept])
            row |= {k: stat[k] for k in ("n_dates", "point", "plain95")}
        out[market] = row
    return out


def citing_documents() -> list[dict[str, Any]]:
    out = []
    for rel in CITING_CANDIDATES:
        path = lc.REPO / rel
        if not path.is_file():
            continue
        lines = [
            i
            for i, text in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
            if S2_FIGURES.search(text)
        ]
        if lines:
            out.append({"path": rel, "lines": lines, "cites": "pre-fix S2 figures"})
    manifest = lc.REPO / BASE_MANIFEST
    lines = [
        i for i, text in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1) if PRE_SHA in text
    ]
    if lines:
        out.append({"path": BASE_MANIFEST, "lines": lines, "cites": "the pre-fix archive sha256 (now stale)"})
    return out


# ------------------------------------------------------------------ report


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def _interval(bounds: Sequence[float] | None) -> str:
    return "n/a" if not bounds else f"[{_pct(bounds[0])}, {_pct(bounds[1])}]"


def _num(x: float | None, digits: int = 0) -> str:
    return "n/a" if x is None else f"{x:,.{digits}f}"


def _table(inclusion: str, header: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    out = [f"Inclusion: {inclusion}", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return [*out, ""]


S2_UNIVERSE_TEXT = (
    "regular-season games 2016-17 to 2022-23 with teamrankings movement and both team ids 30 or below"
)


def _headline_rows(old: Mapping[str, Any], new: Mapping[str, Any]) -> list[list[str]]:
    fields = (
        ("graded n (pushes excluded)", lambda s: _num(s["n"])),
        ("first moves", lambda s: _num(s["n_moves"])),
        ("pushes", lambda s: _num(s["pushes"])),
        ("ET dates", lambda s: _num(s["n_dates"])),
        ("hit rate", lambda s: _pct(s["point"])),
        ("plain 95% interval", lambda s: _interval(s["plain95"])),
        ("K_S-adjusted interval", lambda s: _interval(s["k_adjusted"])),
        ("K_S-adjusted lower bound", lambda s: f"{100 * s['k_adjusted_lower_one_sided']:.2f}%"),
        ("pinned bar", lambda s: f"{100 * s['break_even']:.2f}%"),
        ("date-clustered standard error", lambda s: f"{100 * s['se_clustered']:.2f} pts"),
        ("minimum detectable effect", lambda s: f"{100 * s['mde']:.2f} pts"),
        ("median first move size", lambda s: f"{s['median_abs_move_pts']:g} pts"),
        (
            "median minutes before tip (graded)",
            lambda s: _num(s["descriptive"]["median_minutes_before_tip"]),
        ),
    )
    return [
        [label, *(render(run[f"S2_{m}"]) for m in MARKETS for run in (old, new))] for label, render in fields
    ]


def render_report(r: Mapping[str, Any]) -> str:
    old, new, mig = r["old"], r["corrected"], r["migration"]
    cmp_ = r["comparison"]
    verdicts = r["original_verdicts_on_record"]
    late, close = mig["late_era_post_tip"], mig["last_pre_tip_spread_vs_close"]
    lines = [
        "# S2 stale-line study: CORRECTED RERUN after the teamrankings clock fix (quick-261202-t3h)",
        "",
        f"Generated {r['generated_at_et']}. Research only. Numbers come from result.json beside this file.",
        "",
        "## 1. What was wrong, and the fix",
        "",
        (
            "The teamrankings line history (ESPN provider 1002) labels each entry with a lineDate marked as "
            "UTC. For games starting from 2018-05-10T00:00Z that value runs late by the America/Los_Angeles "
            "UTC offset at the stamp (7 or 8 hours), so entries made well before tip looked as if they came "
            "after it, or closer to it. The import code now keeps the provider value as line_date_raw and "
            "stores the corrected time in line_date_utc. Games before the boundary are unchanged. Games from "
            "2023-07-01 on fail closed (no time), because the offset was never checked there; the archive "
            "holds no movement for them."
        ),
        "",
        f"- Archive before the fix (kept as espn_lines.pre_clockfix.jsonl): sha256 {mig['sha_before']}",
        f"- Archive after the fix (espn_lines.jsonl): sha256 {mig['sha_after']}",
        "",
        "## 2. Standing of this rerun",
        "",
        (
            "This is a corrected rerun of a study whose outcomes were read on 2026-11-27. The pinned rule "
            f"({r['pin']['rule_id']}, sha256 {r['pin']['rule_sha256']}, commit {r['pin']['rule_commit']}) "
            "names the stored stamps as lineDate UTC, so a run on corrected stamps sits outside that "
            "pre-registration. The 261127 verdicts stay on record as issued, computed on stamps that were "
            f"wrong for games from 2018-05-10: S2 spread {verdicts['S2_spread']}, S2 total "
            f"{verdicts['S2_total']}. This rerun issues no verdict of its own."
        ),
        "",
        "## 3. Reproduction of the original numbers",
        "",
        (
            "The same S2 block was first run on the pre-fix archive and compared field by field with "
            "structure_card.json (counts and per-season tables exactly, other numbers within 1e-12). "
            f"Result: {'every field matched' if r['reproduction']['passed'] else 'FAILED'}."
        ),
        "",
    ]
    lines += _table(
        f"pre-fix archive, {S2_UNIVERSE_TEXT}; {r['reproduction']['s2_universe']:,} games; pushes excluded "
        "from n.",
        ["test", "n", "first moves", "pushes", "hit rate", "plain 95%", "K_S-adjusted"],
        [
            [
                f"S2 {m}",
                _num(s["n"]),
                _num(s["n_moves"]),
                _num(s["pushes"]),
                _pct(s["point"]),
                _interval(s["plain95"]),
                _interval(s["k_adjusted"]),
            ]
            for m in MARKETS
            for s in (r["reproduction"][f"S2_{m}"],)
        ],
    )
    lines += ["## 4. Old and corrected results", ""]
    lines += _table(
        f"{S2_UNIVERSE_TEXT}; {old['s2_universe']:,} games (old) and {new['s2_universe']:,} (corrected); one "
        "first qualifying move per game and market; hit rate and intervals exclude pushes.",
        ["measure", "spread old", "spread corrected", "total old", "total corrected"],
        _headline_rows(old, new),
    )
    split_rows = []
    for m in MARKETS:
        for label in ("opening_jump", "later_move", "move_up", "move_down"):
            pair = [run[f"S2_{m}"]["descriptive"].get(label) or {} for run in (old, new)]
            split_rows.append(
                [m, label.replace("_", " ")]
                + [
                    c
                    for s in pair
                    for c in (_num(s.get("n")), _pct(s.get("point")), _interval(s.get("plain95")))
                ]
            )
    lines += _table(
        "the graded rows of the table above, split by a property of the first move; descriptive only.",
        [
            "market",
            "split",
            "old n",
            "old hit",
            "old plain 95%",
            "corrected n",
            "corrected hit",
            "corrected plain 95%",
        ],
        split_rows,
    )
    season_rows = []
    for m in MARKETS:
        tables = [run[f"S2_{m}"]["descriptive"]["per_season_hit_rate"] for run in (old, new)]
        for season in sorted(set(tables[0]) | set(tables[1])):
            cells = [t.get(season) or {} for t in tables]
            season_rows.append(
                [m, f"{int(season) - 1}-{season[2:]}"]
                + [c for s in cells for c in (_num(s.get("n")), _pct(s.get("hit")))]
            )
    lines += _table(
        "graded first moves by season (regular season only), pushes excluded.",
        ["market", "season", "old n", "old hit", "corrected n", "corrected hit"],
        season_rows,
    )
    lines += _table(
        "only the games whose first qualifying move exists on corrected stamps and did not on the old ones.",
        ["market", "added first moves", "graded n", "pushes", "unjoinable", "hit rate", "plain 95%"],
        [
            [
                m,
                _num(a["n_first_moves"]),
                _num(a["n_graded"]),
                _num(a["pushes"]),
                _num(a["unjoinable"]),
                _pct(a["point"]),
                _interval(a["plain95"]),
            ]
            for m in MARKETS
            for a in (r["added_subset"][m],)
        ],
    )
    lead_rows = []
    for m in MARKETS:
        for group, block in r["lead_times"][m].items():
            for season, q in [("all", block["overall"]), *block["per_season"].items()]:
                name = season if season == "all" else f"{int(season) - 1}-{season[2:]}"
                lead_rows.append(
                    [
                        m,
                        group.replace("_", " "),
                        name,
                        _num(q["n"]),
                        _num(q["p25"]),
                        _num(q["median"]),
                        _num(q["p75"]),
                    ]
                )
    lines += _table(
        "corrected lead time (minutes from the first move's later entry to tip) of every first move in the "
        "time-shifted and added groups, pushes included; no outcome is involved.",
        ["market", "group", "season", "moves", "25th pct", "median", "75th pct"],
        lead_rows,
    )
    lines += ["## 5. How the first moves changed", ""]
    lines += _table(
        f"every game of the S2 universe ({old['s2_universe']:,}) per market, first qualifying move on old "
        "against corrected stamps; compared before any outcome was attached.",
        ["class", "spread", "total"],
        [
            [k.replace("_", " "), *(_num(cmp_["counts"][m][k]) for m in MARKETS)]
            for k in (*CLASSES, "shift_as_expected", "shift_unexpected")
        ],
    )
    lines += _table(
        "time-shifted first moves only, by how much earlier the corrected time is.",
        ["market", "shift", "first moves"],
        [
            [m, f"{minutes} min earlier", _num(count)]
            for m in MARKETS
            for minutes, count in cmp_["shift_delta_minutes"][m].items()
        ],
    )
    reorders = len(mig["dst_reorders"])
    order_text = (
        "No daylight-saving fall-back changed the order of any series"
        if reorders == 0
        else f"Apart from {reorders} series reordered by a daylight-saving fall-back (migration.json)"
    )
    why = (
        "Why a first move can only persist at an earlier time or be newly added: the correction only moves "
        f"stamps earlier. {order_text}, so the entries that were usable before (at least 30 minutes before "
        "tip) stay usable, in the same order, at the front of the corrected usable series. The first "
        "qualifying pair found there is the same pair. Only a game with no qualifying pair in the old usable "
        "entries can gain one, from entries that previously looked too late."
    )
    lines += [why, ""]
    if cmp_["exceptions"]:
        lines += [f"Exceptions to that expectation: {len(cmp_['exceptions'])}.", ""]
        lines += _table(
            "every first move that broke the expectation; full stamps are in result.json.",
            ["event", "start", "market", "class", "likely cause"],
            [
                [e["event_id"], e["event_start_utc"], e["market"], e["class"], e["likely_cause"]]
                for e in cmp_["exceptions"]
            ],
        )
    else:
        lines += ["Exceptions to that expectation: none.", ""]
    lines += _table(
        "cohort identity checks over the joined first moves of both runs.",
        ["market", "check", "result", "offending events"],
        [
            [
                c["market"],
                c["check"],
                "pass" if c["passed"] else "FAIL",
                ", ".join(c["offending_event_ids"]) or "none",
            ]
            for c in r["identity_checks"]
        ],
    )
    records = (
        f"- {mig['n_records']:,} records, {mig['n_with_movement']:,} with movement, "
        f"{mig['n_byte_identical']:,} without movement kept byte for byte."
    )
    after_tip = (
        "- Entries of games from the boundary on stamped more than 15 minutes after tip: "
        f"{_num(late['n_late_before'])} of {_num(late['n_items'])} ({100 * late['share_before']:.2f}%) "
        f"before, {_num(late['n_late_after'])} ({100 * late['share_after']:.3f}%) after."
    )
    close_equal = (
        "- Report only: negated last pre-tip spread line equal to the stored close spread in those games: "
        f"{_num(close['n_match_before'])} of {_num(close['n_before'])} ({_pct(close['share_before'])}) "
        f"before, {_num(close['n_match_after'])} of {_num(close['n_after'])} "
        f"({_pct(close['share_after'])}) after."
    )
    lines += [
        "## 6. Archive migration",
        "",
        records,
        after_tip,
        close_equal,
        f"- Series reordered by a daylight-saving fall-back: {reorders}.",
        f"- Entries left without a time (fail closed): {mig['n_fail_closed_items']}.",
        "",
    ]
    lines += _table(
        "every archive record with movement, by ESPN season_year, all season types.",
        [
            "season",
            "games shifted",
            "stamps shifted",
            "spread games with a pre-tip entry, before / after",
            "total games with a pre-tip entry, before / after",
        ],
        [
            [
                f"{int(k) - 1}-{k[2:]}",
                _num(v.get("games_shifted", 0)),
                _num(v.get("stamps_shifted", 0)),
                *(
                    f"{_num(v[f'tr_{m}_pre_tip_games_before'])} / {_num(v[f'tr_{m}_pre_tip_games_after'])}"
                    for m in MARKETS
                ),
            ]
            for k, v in mig["per_season_year"].items()
            if v
        ],
    )
    post = r["postseason_2018_moved"]
    post_text = (
        f"{len(post)} games of ESPN season_year 2018 start at or after 2018-05-10T00:00Z. They sit outside "
        "the regular-season S2 universe and do not change S2."
    )
    lines += ["## 7. 2017-18 post-season games moved by the boundary", "", post_text, ""]
    post_rows = []
    for g in sorted(post, key=lambda g: g["event_start_utc"]):
        cells = []
        for m in MARKETS:
            s = g[m]
            last = s["last"] or {}
            cells += [
                _num(s["stamps_shifted"]),
                f"{_num(s['n_pre_tip_before'])} / {_num(s['n_pre_tip_after'])}",
                f"{last.get('raw', 'n/a')} to {last.get('corrected', 'n/a')}",
            ]
        post_rows.append(
            [g["event_id"], g["event_start_utc"], f"{g['away_team']} at {g['home_team']}", *cells]
        )
    lines += _table(
        "every season_year 2018 record starting at or after the boundary; pre-tip entry counts before / after; "
        "last entry as provider stamp to corrected stamp.",
        [
            "event",
            "start",
            "game",
            "spread shifted",
            "spread pre-tip",
            "spread last entry",
            "total shifted",
            "total pre-tip",
            "total last entry",
        ],
        post_rows,
    )
    lines += ["## 8. Documents still citing pre-fix values (left unedited)", ""]
    lines += _table(
        "candidate documents that contain the original S2 counts or hit rates, plus the manifest holding the "
        "old archive hash; nothing asserts that hash at run time.",
        ["document", "lines", "what it cites"],
        [[d["path"], ", ".join(map(str, d["lines"])), d["cites"]] for d in r["documents_citing_prefix_s2"]],
    )
    closing = (
        "This rerun measures how often the moved-toward side won at the pre-move line, on corrected stamps. "
        "It makes no claim about out-predicting the market, prices or trading, and proposes no execution."
    )
    lines += ["## 9. What this does and does not say", "", closing, ""]
    return "\n".join(lines)


# ------------------------------------------------------------------ run


def _git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=lc.REPO, capture_output=True, text=True, check=False)


def _committed_and_clean(path: Path) -> bool:
    rel = path.relative_to(lc.REPO.resolve()).as_posix()
    return all(
        _git(*args, rel).returncode == 0
        for args in (("ls-files", "--error-unmatch"), ("diff", "--quiet", "HEAD", "--"))
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default=str(OUT))
    args = parser.parse_args(argv)
    try:
        pin = lc.verify_pin(st.RULE, st.RULE_SHA)
    except (lc.PinError, FileNotFoundError) as exc:
        print(f"refused: rule pin failed: {exc}")
        return 2
    out_dir = Path(args.out_dir).resolve()
    if out_dir == st.OUT.resolve():
        print(f"refused: --out-dir {out_dir} holds the committed 261127 outputs")
        return 2
    if not _committed_and_clean(SCRIPT):
        print(f"refused: {SCRIPT.name} is not committed and equal to HEAD")
        return 2
    rule = json.loads(st.RULE.read_text(encoding="utf-8"))
    card = json.loads(CARD.read_text(encoding="utf-8"))
    if card["rule_sha256"] != pin["rule_sha256"]:
        print("refused: structure_card.json was produced under a different rule hash")
        return 2
    migration = json.loads(MIGRATION.read_text(encoding="utf-8"))
    inputs = {
        "pre_clockfix_archive_sha256": lc.file_sha256(PRE_ARCHIVE),
        "corrected_archive_sha256": lc.file_sha256(st.ESPN_LINES),
        "scoreboard_index_sha256": lc.file_sha256(st.SCOREBOARD),
        "structure_card_sha256": lc.file_sha256(CARD),
    }
    for name, expected in (
        ("pre_clockfix_archive_sha256", PRE_SHA),
        ("corrected_archive_sha256", migration["sha_after"]),
    ):
        if inputs[name] != expected:
            print(f"refused: {name} is {inputs[name]}, expected {expected}")
            return 2

    meta = st.regular_season_meta()
    old_events = st.load_tr_events(PRE_ARCHIVE, meta)
    new_events = st.load_tr_events(st.ESPN_LINES, meta)
    comparison = compare_first_moves(old_events, new_events)  # no outcome is attached before this
    explain_exceptions(comparison["exceptions"], migration)
    classes = comparison.pop("classes")
    print(f"first-move comparison: {json.dumps(comparison['counts'])}")
    print(f"first-move exceptions: {len(comparison['exceptions'])}")

    scoreboard = lc.load_jsonl(st.SCOREBOARD)
    old_run = s2_block(old_events, scoreboard)
    reproduction = reproduction_check(old_run, card)
    if not reproduction["passed"]:
        print(f"reproduction FAILED ({len(reproduction['mismatches'])} fields), nothing written:")
        for item in reproduction["mismatches"]:
            print(f"  {item}")
        return 3
    for market in MARKETS:
        s = reproduction[f"S2_{market}"]
        print(f"reproduced S2_{market}: n {s['n']} hit {100 * s['point']:.1f}%")

    new_run = s2_block(new_events, scoreboard)
    result = {
        "label": LABEL,
        "generated_at_et": datetime.now(EASTERN).isoformat(timespec="seconds"),
        "pin": pin
        | {
            "rule_id": rule["id"],
            "script_sha256": lc.file_sha256(SCRIPT),
            "head_commit": _git("rev-parse", "HEAD").stdout.strip(),
        },
        "inputs": inputs,
        "reproduction": reproduction,
        "original_verdicts_on_record": {
            f"S2_{m}": card["prior_season"][f"S2_{m}"]["verdict"] for m in MARKETS
        },
        "old": old_run["stats"],
        "corrected": new_run["stats"],
        "comparison": comparison,
        "identity_checks": identity_checks(old_run, new_run, classes),
        "added_subset": added_subset(new_run, classes),
        "lead_times": lead_times(new_events, classes),
        "migration": {
            k: migration[k]
            for k in (
                "sha_before",
                "sha_after",
                "n_records",
                "n_with_movement",
                "n_byte_identical",
                "n_fail_closed_items",
                "per_season_year",
                "late_era_post_tip",
                "last_pre_tip_spread_vs_close",
                "dst_reorders",
            )
        },
        "postseason_2018_moved": migration["postseason_2018_moved"],
        "documents_citing_prefix_s2": citing_documents(),
        "outcome_join_audit": lc.merge_audits(old_run["audits"] + new_run["audits"]),
    }
    report = render_report(result)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "result.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (out_dir / "REPORT.md").write_text(report, encoding="utf-8")
    for market in MARKETS:
        s = new_run["stats"][f"S2_{market}"]
        print(
            f"corrected S2_{market}: n {s['n']} first moves {s['n_moves']} hit {100 * s['point']:.2f}% "
            f"plain95 {_interval(s['plain95'])}"
        )
    for check in result["identity_checks"]:
        print(f"identity {check['market']}: {'pass' if check['passed'] else 'FAIL'}: {check['check']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
