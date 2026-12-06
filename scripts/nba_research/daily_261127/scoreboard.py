"""Read-only forward daily scoreboard for the pinned NBA daily-profit rules (quick-261127-daily-nba). RESEARCH ONLY.

Scores the rules pinned in ``dev_selection.json`` (plus the served-as-served baseline and anchor-v10) on games
settled AFTER the study window (ET game dates after 2026-11-25), one line per (date, rule), appended to
``outputs/nba/daily_scoreboard_261127.jsonl``. No tuning: the rules, fits and features are frozen; a date
already in the file is never rewritten. Opens the runtime ledger read-only; writes nothing but that file.
Not scheduled. Run it by hand after a slate has settled and the score history is ingested:

    MODEL_PREDICTION_RUNTIME_ROOT=E:/model-prediction-runtime \\
        .venv/Scripts/python scripts/nba_research/daily_261127/scoreboard.py --allow-2026-27-outcomes

Only complete ET dates strictly before today's ET date are scored (NBA slates end by about 01:00 ET).
``--fabricate SEED --out PATH --after DATE`` is a dry run on fabricated scores (no real outcome).
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import common as c
import daily as d

fw, lc = c.fw, c.lc
SCOREBOARD = c.REPO / "outputs" / "nba" / "daily_scoreboard_261127.jsonl"
TRACKED = (
    "P-best",
    "P-spread",
    "P-total",
    "P-moneyline",
    "P-portfolio",
    "P-risk",
    "S-all-one-per-game",
    "A1",
)


def existing_dates(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    return {
        json.loads(line)["date"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    }


def rows_for_day(day: str, named: Mapping[str, Sequence[Mapping[str, Any]]]) -> list[dict[str, Any]]:
    out = []
    for name in TRACKED:
        bets = [b for b in named.get(name, []) if b["et_date"] == day]
        es = c.settle_es(bets, use_ledger_units=name.startswith("S-"))
        live = [b for b in es if b.get("stake_es", 0) > 0]
        out.append(
            {
                "date": day,
                "rule": name,
                "bets": len(bets),
                "wins": sum(1 for b in bets if b["outcome"] == 1),
                "pnl_flat": round(sum(b["pnl_flat"] for b in bets), 4),
                "staked_es": round(sum(b["stake_es"] for b in live), 4),
                "pnl_es": round(sum(b["pnl_es"] for b in live), 4),
            }
        )
    return out


def append_days(path: Path, rows: Sequence[Mapping[str, Any]], meta: Mapping[str, Any]) -> int:
    """Append rows of dates not already in ``path`` (idempotent); returns the number of rows written."""
    have = existing_dates(path)
    new = [r for r in rows if r["date"] not in have]
    if not new:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as h:
        for r in new:
            h.write(json.dumps(dict(r) | dict(meta), sort_keys=True) + "\n")
    return len(new)


TRACKED_MODELS = (c.V9_SPREAD, c.V9_TOTAL, c.V92_TOTAL, c.LR5, c.ANCHOR)


def incomplete_dates(ledger: Sequence[Mapping[str, Any]], completed: set[str]) -> dict[str, list[str]]:
    """ET dates holding a tracked-model ledger event that is not yet a completed game in the score history.
    Such a date is never scored: the scoreboard does not rewrite a date, so a partial day would stay partial."""
    out: dict[str, set[str]] = {}
    for r in ledger:
        if r.get("model_id") not in TRACKED_MODELS or not r.get("event_start_utc"):
            continue
        eid = str(r["event_id"])
        if eid not in completed:
            out.setdefault(lc.et_date_of(r["event_start_utc"]), set()).add(eid)
    return {k: sorted(v) for k, v in sorted(out.items())}


def named_rules(
    data: Mapping[str, Any], sel: Mapping[str, Any], scores, days
) -> dict[str, list[dict[str, Any]]]:
    g = d.grid(data["feature_ids"])
    wanted = {v for k, v in sel.items() if isinstance(v, str)}
    rb = {r["id"]: d.bets_for(r, data) for r in g if r["id"] in wanted}
    graded = d.grade_all(rb, scores, days)
    named = d.pinned_from_selection(sel, graded)
    named["S-all-one-per-game"] = c.grade_bets(
        [b for b in d.served_rules(data)["S-all-one-per-game"] if b["et_date"] in set(days)], scores
    )
    named["A1"] = c.grade_bets([b for b in d.anchor_rules(data)["A1"] if b["et_date"] in set(days)], scores)
    return named


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runtime-root")
    ap.add_argument("--allow-2026-27-outcomes", dest="allow", action="store_true")
    ap.add_argument("--fabricate", type=int, default=None, help="DRY RUN: fabricated scores with this seed")
    ap.add_argument("--out", default=None, help="output path (dry runs must not touch the real scoreboard)")
    ap.add_argument("--after", default=c.STUDY_END, help="score ET dates after this one")
    args = ap.parse_args(argv)
    if args.fabricate is None and not args.allow:
        print(f"REFUSED: scoring settled games needs {fw.OPT_IN_FLAG}")
        return 2
    out = Path(args.out) if args.out else SCOREBOARD
    if args.fabricate is not None and out.resolve() == SCOREBOARD.resolve():
        print("REFUSED: a fabricated dry run may not write the real scoreboard")
        return 2
    try:
        pin = d.verify_pin()
    except fw.ForwardGuardError as exc:
        print(f"REFUSED: {exc}")
        return 2
    sel = json.loads(d.DEV_SELECTION.read_text(encoding="utf-8"))["selection"]
    today_et = datetime.now(UTC).astimezone(c.EASTERN).date().isoformat()
    data = d.load_inputs(lc.runtime_root(args.runtime_root), None)
    dates = sorted(
        {
            o["et_date"]
            for m in ("spread", "total", "moneyline", "anchor_spread", "anchor_total")
            for o in data["u"][m]
        }
    )
    days = [x for x in dates if args.after < x < today_et]
    days = [x for x in days if x not in existing_dates(out)]
    ledger = fw.load_forward_ledger(lc.runtime_root(args.runtime_root) / "ledgers" / "ledgers.db")
    pending = incomplete_dates(ledger, set(fw.load_history_outcome_free()))
    skipped = [x for x in days if x in pending]
    if skipped:
        print(f"not scored (games not yet completed in the score history): {skipped}")
    days = [x for x in days if x not in pending]
    if not days:
        print("nothing new to score")
        return 0
    if args.fabricate is not None:
        scores = d.fabricated_scores(data, args.fabricate)
    else:
        scores, _audit = d.graded_scores(d.all_event_ids(data), data, days[-1])
    named = named_rules(data, sel, scores, days)
    rows = [r for day in days for r in rows_for_day(day, named)]
    meta = {
        "rule_sha256": pin["rule_sha256"],
        "scored_utc": datetime.now(UTC).isoformat(),
        "mode": "fabricated" if args.fabricate is not None else "real",
    }
    n = append_days(out, rows, meta)
    print(f"appended {n} rows for {len(days)} dates to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
