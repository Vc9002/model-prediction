"""Post-read checks and corrections (quick-261127-daily-nba). Reporting only; nothing here selects or re-tunes.

1. Moneyline-coherent null: the amendment-1 null draws winners from a line-centred margin, so P(home win) is about
   Phi(line / 13.1), close to what the line-implied moneyline rules bet on, and those rules show a small positive
   edge in it. Here moneyline outcomes are drawn from the de-vigged moneyline asks instead (spread and total from the
   same line-centred margin as before) and the best-of-grid null is recomputed. Outcome-free.
2. The 270 held 2026-27 captures are finals: box points and the header score must equal the history score.
3. How often the 10 U daily-loss stop bound in the logged read's edge-scaled sizing (from bet_rows.jsonl).

    python postread.py      # -> outputs/nba/daily_261127/postread_checks.json
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from typing import Any

import common as c
import daily as d
import features_fwd as ff
import numpy as np

fw, lc = c.fw, c.lc
OUT = c.OUT / "postread_checks.json"


def ml_null_scores(data, seed: int) -> dict[str, dict[str, int]]:
    """Winner only (home 1-0 or 0-1), drawn from the de-vigged moneyline asks of the first sighting."""
    rng = np.random.default_rng(5000 + seed)
    out = {}
    for o in data["u"]["moneyline"]:
        p_home = o["ask_a"] / (o["ask_a"] + o["ask_b"])
        out[o["event_id"]] = (
            {"home_score": 1, "away_score": 0}
            if rng.random() < p_home
            else {"home_score": 0, "away_score": 1}
        )
    return out


def coherent_null(data, rb, days) -> dict[str, Any]:
    best, by_rule = [], defaultdict(list)
    for seed in range(d.SHUFFLE_SEEDS):
        line_scores = d.fabricated_scores(data, 1000 + seed)
        ml_scores = ml_null_scores(data, seed)
        graded = {}
        for rid, bets in rb.items():
            scores = ml_scores if rid.startswith("moneyline|") else line_scores
            graded[rid] = c.grade_bets([b for b in bets if b["et_date"] in set(days)], scores)
            by_rule[rid].append(d.criterion(graded[rid], days)[0])
        sel = d.select(graded, days, d.MIN_ACTIVE_DEV_DAYS, d.MIN_DEV_BETS)
        best.append(d.criterion(graded[sel], days)[0] if sel else None)
    markets = defaultdict(list)
    for rid, v in by_rule.items():
        markets[rid.split("|")[0]].append(float(np.mean(v)))
    vals = [x for x in best if x is not None]
    return {
        "best_of_grid_per_seed": best,
        "best_of_grid_mean": float(np.mean(vals)),
        "best_of_grid_p90": float(np.percentile(vals, 90)),
        "mean_rule_units_per_day_by_market": {m: float(np.mean(v)) for m, v in markets.items()},
        "max_rule_mean_by_market": {m: float(np.max(v)) for m, v in markets.items()},
        "p_best_rule_null_mean": float(np.mean(by_rule["moneyline|avg_lr5_lineML|t0.00|any|all"])),
        "lineML_rule_null_mean": float(np.mean(by_rule["moneyline|lineML|t0.00|any|all"])),
    }


def captures_are_finals() -> dict[str, Any]:
    events = ff.forward_events()
    rows = [
        {"event_id": e["event_id"], "event_start_utc": e["event_start_utc"], "season_year": ff.SEASON}
        for e in events
    ]
    joined, _ = fw.join_forward_outcomes(rows, lc.load_jsonl(fw.HISTORY), allow_current_season=True)
    final = {r["event_id"]: (r["home_score"], r["away_score"]) for r in joined}
    bad, checked = [], 0
    for e in events:
        payload = ff.bb._read_json(ff.bb.LIVE_BOX / f"{e['event_id']}.json")["payload"]
        comp = payload["header"]["competitions"][0]
        header = {x["homeAway"]: int(x["score"]) for x in comp["competitors"]}
        ids = {x["homeAway"]: str(x["id"]) for x in comp["competitors"]}
        box = {
            str((t.get("team") or {}).get("id")): ff.bb.team_box(t)["pts"]
            for t in payload["boxscore"]["teams"]
        }
        want = final[e["event_id"]]
        got_header = (header["home"], header["away"])
        got_box = (box.get(ids["home"]), box.get(ids["away"]))
        completed = bool(((comp.get("status") or {}).get("type") or {}).get("completed"))
        checked += 1
        if got_header != want or got_box != want or not completed:
            bad.append(
                {
                    "event_id": e["event_id"],
                    "history": want,
                    "header": got_header,
                    "box": got_box,
                    "completed": completed,
                }
            )
    return {"checked": checked, "mismatched": len(bad), "examples": bad[:5]}


def loss_stop_binding() -> dict[str, Any]:
    rows = [
        json.loads(x)
        for x in (c.OUT / "bet_rows.jsonl").read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]
    by: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by[r["named_rule"]].append(r)
    out = {}
    for name, bets in sorted(by.items()):
        sized = c.settle_es(bets, use_ledger_units=name.startswith("S-"))
        out[name] = dict(Counter(b["es_block"] or "sized" for b in sized))
    return out


def main() -> int:
    data = d.load_inputs(lc.runtime_root(None), c.TEST_START)
    rb = {r["id"]: d.bets_for(r, data) for r in d.grid(data["feature_ids"])}
    sel = json.loads(d.DEV_SELECTION.read_text(encoding="utf-8"))["selection"]
    dev = json.loads(d.DEV_RESULTS.read_text(encoding="utf-8"))
    payload = {
        "label": "POST-READ reporting checks (no selection, no re-tuning)",
        "coherent_null_dev": coherent_null(data, rb, d.DEV_DAYS),
        "p_best_dev_units_per_slate_day": dev["grid_dev"][sel["P-best"]]["units_per_slate_day"],
        "captures_are_finals": captures_are_finals(),
        "loss_stop_blocks": loss_stop_binding(),
    }
    nd = payload["coherent_null_dev"]["best_of_grid_per_seed"]
    payload["share_of_coherent_null_maxima_at_or_above_p_best"] = float(
        np.mean([x >= payload["p_best_dev_units_per_slate_day"] for x in nd if x is not None])
    )
    OUT.write_text(json.dumps(d._jsonable(payload), indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {k: v for k, v in payload.items() if k != "coherent_null_dev"}
            | {
                "null": {
                    k: v for k, v in payload["coherent_null_dev"].items() if k != "best_of_grid_per_seed"
                }
            },
            indent=1,
            default=str,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
