"""Before/after check for the NCAAB resolver (quick task 261126-uwm, T1). Read-only.

Run from the checkout root, BEFORE editing the resolver:
    python -I .planning/quick/261126-uwm-ncaab-step-0-audit-fixes-resolver-mascot/resolver_before_after.py snapshot --out <scratch>/resolver_before.json
and AFTER the edit:
    python -I .planning/quick/261126-uwm-ncaab-step-0-audit-fixes-resolver-mascot/resolver_before_after.py compare --before <scratch>/resolver_before.json

Inputs: every ESPN (location, mascot) pair in data/raw/ncaab/*/scores_ncaab.json (ground truth is the
ESPN displayName), resolved against repo history as of several dates; and every Polymarket moneyline
(school, mascot) pair in <runtime>/odds/ncaab/*/polymarket_snapshots.jsonl (no ground truth; a pair
that resolved into the D1 map before and resolves differently after is reported for hand review).
Each pair is resolved with its mascot and school-only. compare exits 1 on any regression.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path("src").resolve()))
from model_prediction.college_basketball_forward import _normalize_name, _resolve_ncaab_team
from model_prediction.features.base import FeatureStore

ESPN_ASOF = ("2025-11-05", "2026-11-03", "2026-11-08", "2026-11-15", "2026-11-27")


def _espn_pairs() -> dict[tuple[str, str], str]:
    pairs: dict[tuple[str, str], str] = {}
    for path in sorted(glob.glob("data/raw/ncaab/*/scores_ncaab.json")):
        for event in json.loads(Path(path).read_text(encoding="utf-8")).get("events", []):
            for comp in (event.get("competitions") or [{}])[0].get("competitors", []):
                team = comp.get("team") or {}
                pairs[(team.get("location", ""), team.get("name", ""))] = team.get("displayName", "")
    return pairs


def _polymarket_pairs(runtime_root: Path) -> dict[tuple[str, str, str], None]:
    """(snapshot date, school, mascot) from moneyline snapshots, paired by title order.

    The snapshot's ``team`` is the long side's school as Polymarket spells it, which can match neither
    title half ("Central Arkansas vs. Arkansas" carries team "UCA", long "Bears", short "Razorbacks"),
    so pairing the short side with "the other half" of the title by ``team`` mis-pairs. Kept: (team,
    long), (first title half, long), (second title half, short).
    """
    out: dict[tuple[str, str, str], None] = {}
    for path in sorted(glob.glob(str(runtime_root / "odds" / "ncaab" / "*" / "polymarket_snapshots.jsonl"))):
        day = Path(path).parent.name
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                if '"moneyline"' not in line:
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if rec.get("market_type") != "moneyline":
                    continue
                long_desc = str((rec.get("long") or {}).get("description") or "")
                short_desc = str((rec.get("short") or {}).get("description") or "")
                title = str(rec.get("event_title") or "")
                halves = [h.strip() for h in title.split(" vs. ")] if " vs. " in title else []
                if len(halves) != 2 or not all(halves):
                    continue
                team = str(rec.get("team") or "").strip()
                if long_desc:
                    out[(day, halves[0], long_desc)] = None
                    if team:
                        out[(day, team, long_desc)] = None
                if short_desc:
                    out[(day, halves[1], short_desc)] = None
    return out


def _snapshot(runtime_root: Path) -> dict[str, dict[str, object]]:
    d1 = set(json.loads(Path("data/entities/ncaab_conferences.json").read_text(encoding="utf-8")))
    games = FeatureStore("data").games_before("ncaab", "2099-01-01")
    by_asof: dict[str, tuple[set[str], dict[str, str]]] = {}

    def names_for(asof: str) -> tuple[set[str], dict[str, str]]:
        if asof not in by_asof:
            names = {
                n for g in games if str(g.event_start_utc)[:10] < asof for n in (g.home_team, g.away_team)
            }
            by_asof[asof] = (names, {_normalize_name(n): n for n in names})
        return by_asof[asof]

    out: dict[str, dict[str, object]] = {}
    espn = _espn_pairs()
    for asof in ESPN_ASOF:
        names, norm = names_for(asof)
        for (school, mascot), expected in espn.items():
            for m in (mascot, ""):
                result = _resolve_ncaab_team(school, m, names, norm)
                out[f"espn|{asof}|{school}|{m}"] = {
                    "result": result,
                    "expected": expected,
                    "in_d1": result in d1,
                }
    for day, school, mascot in _polymarket_pairs(runtime_root):
        names, norm = names_for(day)
        for m in (mascot, ""):
            result = _resolve_ncaab_team(school, m, names, norm)
            out[f"poly|{day}|{school}|{m}"] = {"result": result, "expected": None, "in_d1": result in d1}
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("snapshot", "compare"))
    parser.add_argument("--out")
    parser.add_argument("--before")
    parser.add_argument("--runtime-root", default="E:/model-prediction-runtime")
    parser.add_argument(
        "--allow",
        action="append",
        default=[],
        help="key prefix of an intended change (e.g. 'poly|2026-11-08|Chicago|Maroons'); not counted for the exit code",
    )
    args = parser.parse_args(argv)
    current = _snapshot(Path(args.runtime_root))
    if args.mode == "snapshot":
        Path(args.out).write_text(json.dumps(current, sort_keys=True), encoding="utf-8")
        print(f"wrote {len(current)} resolutions to {args.out}")
        return 0
    before = json.loads(Path(args.before).read_text(encoding="utf-8"))
    regressions, review, changed = [], [], []
    for key, old in before.items():
        new = current.get(key)
        if new is None or new["result"] == old["result"]:
            continue
        changed.append((key, old["result"], new["result"]))
        if old["expected"] and old["result"] == old["expected"]:
            regressions.append((key, old["result"], new["result"]))
        elif old["expected"] is None and old["in_d1"]:
            review.append((key, old["result"], new["result"]))

    def allowed(row: tuple[str, str, str]) -> bool:
        return any(row[0].startswith(prefix) for prefix in args.allow)

    blocking = [row for row in regressions + review if not allowed(row)]
    print(
        f"pairs {len(before)} changed {len(changed)} regressions {len(regressions)} "
        f"d1_review {len(review)} blocking {len(blocking)}"
    )
    for row in regressions:
        print("  REGRESSION", "(allowed)" if allowed(row) else "", row)
    for row in review:
        print(
            "  D1-REVIEW (polymarket pair left the D1 map or moved)", "(allowed)" if allowed(row) else "", row
        )
    for row in changed:
        if row not in regressions and row not in review:
            print("  changed", row)
    return 1 if blocking else 0


if __name__ == "__main__":
    raise SystemExit(main())
