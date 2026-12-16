"""The one-time 500-game read of a frozen December challenger against its base.

    python scripts/nba_research/dec26_accuracy/score.py --model winner
    python scripts/nba_research/dec26_accuracy/score.py --model total

Until 500 cohort games have a record and the ET date holding the 500th is over, this prints counts
and loads no score. After that it claims the read, fetches finals once, and writes the result to
``forward_reads/``. A second run refuses. The rules are docs/research/sealed_tests.md, section A.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any

import forward as fw
import numpy as np
import produce_packets as pp

CLAIMS = fw.HERE / "forward_reads"
DRAWS = 20_000
SEED = 20261216
# Two challengers are read, so each gets a 97.5% interval.
PERCENTILES = (1.25, 98.75)
# Pre-cohort amendment of Dec 16: a pass needs paired records on this share of cohort games.
MIN_PAIRED_PCT = 90


def cohort_records(root: Path, model: str) -> dict[str, dict]:
    rows = {}
    for path in fw.records_dir(root).glob(f"*-{model}-*.json"):
        record = json.loads(path.read_bytes())
        row = record["row"]
        if pp.utc(row["cutoff"]) < fw.COHORT_START:
            continue
        if record["spec_sha256"] != fw.SPECS[model]:
            raise ValueError(f"{path.name} was issued under a different spec")
        rows[row["id"]] = row
    return rows


def last_slate(rows: Mapping[str, Mapping[str, Any]], now: datetime) -> date | None:
    """The ET date holding the 500th recorded game, once that date is over; otherwise None."""
    if len(rows) < fw.TARGET_GAMES:
        return None
    tips = sorted((pp.utc(row["tip"]), key) for key, row in rows.items())
    tip = tips[fw.TARGET_GAMES - 1][0]
    if now < pp.utc(pp.final_known(tip)):
        return None
    return tip.astimezone(pp.ET).date()


def outcome(event: Mapping[str, Any], model: str) -> int | None:
    if fw.final_total(event) is None:
        return None
    score = {c["homeAway"]: int(c["score"]) for c in event["competitions"][0]["competitors"]}
    return score["home"] - score["away"] if model == "winner" else score["home"] + score["away"]


def interval(differences: Sequence[float], days: Sequence[date]) -> tuple[float, float]:
    """Percentile interval for the mean difference, resampling whole ET dates."""
    values = np.asarray(differences, float)
    _, index = np.unique(np.asarray([d.toordinal() for d in days]), return_inverse=True)
    sums, sizes = np.bincount(index, weights=values), np.bincount(index).astype(float)
    picks = np.random.default_rng(SEED).integers(0, len(sums), size=(DRAWS, len(sums)))
    low, high = np.percentile(sums[picks].sum(1) / sizes[picks].sum(1), PERCENTILES)
    return float(low), float(high)


def summarise(model: str, rows: Mapping[str, Mapping[str, Any]], finals: Mapping[str, int]) -> dict[str, Any]:
    """Compare candidate and base on the paired games. ``finals`` defines the population for coverage."""
    reasons: dict[str, int] = {}
    misses: dict[str, str] = {}
    paired = []
    for key in sorted(finals):
        row = rows.get(key)
        if row is None or row["status"] != "PREDICTION":
            label = "no_record" if row is None else row["reason"]
            reasons[label] = reasons.get(label, 0) + 1
            misses[key] = label
        else:
            paired.append((row, finals[key]))
    out: dict[str, Any] = {"model": model, "games": len(finals), "paired": len(paired),
                           "unpaired": reasons, "unpaired_games": misses, "pass": False}
    if not paired:
        return out
    days = [pp.utc(row["tip"]).astimezone(pp.ET).date() for row, _ in paired]
    actual = np.array([value for _, value in paired], float)
    errors = {}
    for label, prefix in (("base", "base_"), ("candidate", "")):
        point = np.array([row[prefix + "point"] for row, _ in paired], float)
        miss = point - actual
        stats = {"mae": float(np.mean(abs(miss))), "bias": float(np.mean(miss))}
        if model == "winner":
            p = np.clip(np.array([row[prefix + "probability"] for row, _ in paired], float), 1e-9, 1 - 1e-9)
            won = (actual > 0).astype(float)
            errors[label] = (p - won) ** 2
            bins = []
            for k in range(10):
                mask = (p >= k / 10) & (p < (k + 1) / 10)
                if mask.any():
                    bins.append({"bin": k, "n": int(mask.sum()), "forecast_pct": float(100 * p[mask].mean()),
                                 "observed_pct": float(100 * won[mask].mean())})
            stats |= {"correct_pct": float(100 * np.mean((p >= 0.5) == won)), "brier": float(errors[label].mean()),
                      "log_loss": float(np.mean(-won * np.log(p) - (1 - won) * np.log1p(-p))),
                      "calibration": bins}
        else:
            errors[label] = abs(miss)
        out[label] = stats
    difference = errors["candidate"] - errors["base"]
    low, high = interval(difference, days)
    covered = 100 * len(paired) >= MIN_PAIRED_PCT * len(finals)
    out |= {
        "metric": "squared probability error" if model == "winner" else "absolute point error",
        "mean_difference": float(difference.mean()), "interval_97_5": [low, high],
        "paired_pct": 100 * len(paired) / len(finals), "coverage_met": covered, "pass": covered and high < 0,
    }
    return out


def read(root: Path, model: str, now: datetime, scoreboard: Callable[[str], Mapping[str, Any]]) -> dict[str, Any]:
    fw.spec_of(model)
    claim = CLAIMS / f"{model}.claim.json"
    if claim.exists():
        raise ValueError(f"the {model} read was already claimed; see {claim}")
    rows = cohort_records(root, model)
    last = last_slate(rows, now)
    if last is None:
        return {"model": model, "read": False, "cohort_games": len(rows), "of": fw.TARGET_GAMES}

    waiting = {"model": model, "read": False, "cohort_games": len(rows), "of": fw.TARGET_GAMES}
    events: dict[str, Mapping[str, Any]] = {}
    tips: dict[str, date] = {}
    day = fw.COHORT_START.astimezone(pp.ET).date()
    # Through the date of the 500th recorded game, then on until 500 games have been completed: a
    # game postponed after its record was written does not count towards the 500.
    while day <= last or len(events) < fw.TARGET_GAMES:
        if now < pp.utc(pp.final_known(datetime.combine(day, time(17), UTC))):
            return waiting
        for game in fw.scheduled_games(scoreboard(day.isoformat())):
            if pp.et_day(game) == day and fw.cutoff_of(game) >= fw.COHORT_START:
                events[game["id"]] = game["event"]
                tips[game["id"]] = day
        last = max(last, day)
        day += timedelta(days=1)
    finals = {key: value for key, event in events.items() if (value := outcome(event, model)) is not None}
    if len(finals) != len(events):
        return waiting | {"games_without_a_final": len(events) - len(finals)}
    # A record made for a date the game was not played on is not a pregame forecast of that game.
    rows = {
        key: row if key not in tips or pp.utc(row["tip"]).astimezone(pp.ET).date() == tips[key]
        else row | {"status": "NO_CALL", "reason": "rescheduled_after_record"}
        for key, row in rows.items()
    }

    # Claimed before any comparison is computed, so a failure after this point is not a free retry.
    CLAIMS.mkdir(exist_ok=True)
    with claim.open("x", encoding="utf-8") as handle:
        json.dump({"model": model, "claimed_at": now.isoformat(), "spec_sha256": fw.SPECS[model],
                   "ids": sorted(finals)}, handle)
    result = summarise(model, rows, finals) | {"read": True, "last_et_date": last.isoformat()}
    with (CLAIMS / f"{model}.result.json").open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
    return result


def main(argv: list[str] | None = None) -> int:
    from model_prediction.data_sources.espn import ESPNClient

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=tuple(fw.SPECS), required=True)
    args = parser.parse_args(argv)
    client = ESPNClient()
    result = read(fw.runtime_root(), args.model, datetime.now(UTC), lambda d: client.scoreboard("NBA", d))
    sys.stdout.write(json.dumps(result, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
