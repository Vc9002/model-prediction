"""What the calibration tournament would choose for each serving champion under other rules.

    python scripts/calibration_tournament_audit.py --ledgers-db <ledgers.db> [--served-dir <.../data/calibration>] [--out file.md]

Read-only: it opens the database read-only, writes nothing but the report, and never writes a calibrator.
Point it at a restored backup rather than the live database.

Four rules, each on the champion's settled Main and Flat rows:

* current: the daily job's own extraction and tournament (Main and Flat fitted apart, the larger kept).
* fallback: current, but when no method passes the slope check, identity included, the lowest
  out-of-fold log loss wins instead of identity (ROADMAP 2.0).
* oof: one row per game (the last decision before the start, both tiers pooled), folds on whole game
  days, each fold fitted only on games finished before its first decision. A method is compared with
  identity only on the held-out rows it was really fitted for (a fitter below its own minimum returns
  identity). Of the methods that beat identity there, the lowest log loss on the rows they all were
  fitted for wins; identity if none does.
* paired: as oof, but a method must also beat identity with a game-day bootstrap interval below zero
  over at least ``MIN_PAIRED_DAYS`` fitted days.

Market-anchor models are never recalibrated under oof and paired: their probability is the devigged
price, and a handful of picks cannot improve on it.
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
import sys
from collections import defaultdict
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import accuracy_scorecard as scorecard

from model_prediction import calibration_pipeline as pipeline
from model_prediction.calibration import (
    BetaCalibrator,
    IdentityCalibrator,
    IsotonicCalibrator,
    TemperatureCalibrator,
    TrainablePlattCalibrator,
)
from model_prediction.ledger import FIELDNAMES, RETIRED_STATUSES
from model_prediction.runtime_ledger_store import RuntimeLedgerStore

MARKET_ANCHOR_MODELS = frozenset({"nba-anchor-v10"})
MIN_SAMPLE = 20  # the pipeline's own floor for evaluating a group
FOLDS = 5
MIN_PAIRED_DAYS = 15
GAME_LENGTH = timedelta(hours=4)  # after this a game's result can enter a fit
FITTERS = {
    "temperature": TemperatureCalibrator,
    "platt": TrainablePlattCalibrator,
    "beta": BetaCalibrator,
    "isotonic": IsotonicCalibrator,
}
METHODS = ("identity", *FITTERS)


@dataclass(frozen=True)
class Sample:
    day: str
    probability: float
    outcome: int
    decided: datetime | None = None
    known: datetime | None = None  # when the result could first be used


@dataclass(frozen=True)
class Choice:
    method: str
    served: str  # "served", or the serving guard's reason for refusing it
    sample: int
    rows: int = 0  # held-out rows the Brier figures rest on
    days: int = 0
    raw_brier: float | None = None
    brier: float | None = None
    note: str = ""
    tier: str = ""
    against_identity: str = ""  # log-loss difference on the fitted held-out rows, with its day interval


def ledger_rows(conn: sqlite3.Connection, tier: str, sport: str, models: tuple[str, ...]) -> list[dict]:
    """The rows a PickLedger would hand the pipeline under sqlite authority, in its order."""
    marks = ",".join("?" * len(models))
    records = [
        dict(record)
        for record in conn.execute(
            "SELECT * FROM ledger_records WHERE ledger_tier = ? AND sport = ? AND status = 'settled' "
            f"AND model_id IN ({marks}) ORDER BY created_at_utc",
            (tier, sport, *models),
        )
    ]
    projected = RuntimeLedgerStore.pick_rows(SimpleNamespace(records=lambda **_: records))
    rows = []
    for source in projected:
        if source.get("status") in RETIRED_STATUSES:
            continue
        row = dict.fromkeys(FIELDNAMES, "")
        row.update({key: "" if value is None else str(value) for key, value in source.items() if key in row})
        rows.append(row)
    return rows


@contextmanager
def _pipeline_reads(main: list[dict], flat: list[dict]) -> Iterator[None]:
    """Feed the pipeline's extraction these rows, so its field and outcome parsing is not copied here."""
    tiers = {False: main, True: flat}

    def stub(_root: object, *, flat: bool = False) -> SimpleNamespace:
        return SimpleNamespace(_ledgers={"rows": SimpleNamespace(rows=lambda: tiers[flat])})

    original = pipeline.MultiSportPickLedger
    pipeline.MultiSportPickLedger = stub
    try:
        yield
    finally:
        pipeline.MultiSportPickLedger = original


def extract(main: list[dict], flat: list[dict]) -> dict:
    with _pipeline_reads(main, flat):
        return pipeline.extract_settled_model_predictions(data_root=ROOT / "data")


def one_per_game(rows: list[dict], sport: str, market: str, model: str) -> list[Sample]:
    """The last decision made before the start of each game, in game order. A game whose last decision
    has no win or loss (a push, a void) gives no sample: an earlier decision does not stand in."""
    latest: dict[str, tuple] = {}
    for row in rows:
        decided = scorecard._instant(row.get("created_at_utc"))
        start = scorecard._instant(row.get("event_start_utc"))
        event = row.get("event_id")
        if decided is None or start is None or decided >= start or not event:
            continue
        if str(row.get("market_type") or "moneyline").strip().lower() != market:
            continue
        if pipeline._calibration_group_model(str(row.get("model_version") or "").strip(), row) != model:
            continue
        if event not in latest or decided > latest[event][0]:
            latest[event] = (decided, start, row)
    samples = []
    for decided, start, row in sorted(latest.values(), key=lambda v: (v[1], v[0])):
        parsed = extract([], [row]).get((sport, market, model, "flat"))
        if parsed and parsed[0]:
            day = start.astimezone(scorecard.EASTERN).date().isoformat()
            samples.append(Sample(day, parsed[0][0], parsed[1][0], decided, start + GAME_LENGTH))
    return samples


def folds(samples: list[Sample]) -> list[tuple[int, int]]:
    """(start, end) validation slices on game-day boundaries, after a warm-up of earlier days."""
    count = len(samples)
    boundaries = [i for i in range(1, count) if samples[i].day != samples[i - 1].day]
    warmup = next((b for b in boundaries if b >= max(MIN_SAMPLE // 2, count // (FOLDS + 1))), None)
    if warmup is None:
        return []
    starts = [warmup]
    for fold in range(1, FOLDS):
        target = warmup + fold * (count - warmup) // FOLDS
        cut = next((b for b in boundaries if b >= target), None)
        if cut is not None and cut > starts[-1]:
            starts.append(cut)
    return list(zip(starts, [*starts[1:], count], strict=True))


def out_of_fold(
    samples: list[Sample], model: str
) -> tuple[list[Sample], dict[str, list[float]], dict[str, list[bool]]]:
    """Each method's prediction for every row after the warm-up, fitted on earlier game days only, and
    whether the method was really fitted for that row."""
    held: list[Sample] = []
    predictions: dict[str, list[float]] = {method: [] for method in METHODS}
    trained: dict[str, list[bool]] = {method: [] for method in METHODS}
    for start, end in folds(samples):
        test = samples[start:end]
        cutoff = min((s.decided for s in test if s.decided is not None), default=None)
        train = [s for s in samples[:start] if cutoff is None or s.known is None or s.known <= cutoff]
        held.extend(test)
        predictions["identity"].extend(s.probability for s in test)
        trained["identity"].extend([True] * len(test))
        for method, fitter in FITTERS.items():
            fitted = fitter.fit([s.probability for s in train], [s.outcome for s in train], model)
            predictions[method].extend(fitted.transform(s.probability) for s in test)
            trained[method].extend([not isinstance(fitted, IdentityCalibrator)] * len(test))
    return held, predictions, trained


def _log_loss(probability: float, outcome: int) -> float:
    p = min(1 - 1e-12, max(1e-12, probability))
    return -math.log(p if outcome else 1 - p)


def _brier(predictions: list[float], samples: list[Sample]) -> float:
    return sum((p - s.outcome) ** 2 for p, s in zip(predictions, samples, strict=True)) / len(samples)


def _guard(sport: str, market: str, model: str, method: str, sample: int, raw: float, brier: float) -> str:
    payload = {
        "sport": sport,
        "market": market,
        "model_version": model,
        "champion_method": method,
        "sample_size": sample,
        "baseline_brier": raw,
        "calibrated_oof_brier": brier,
        "fit_model_versions": [model, *pipeline.CALIBRATION_POOL_SOURCES.get(model, ())],
        "fit_source": pipeline.FIT_SOURCE_SETTLED_LIVE_ROWS,
    }
    return pipeline.serving_guard_reason(payload, model, market) or "served"


def _passes_check(score: Mapping[str, float]) -> bool:
    """The slope, intercept and calibration-error check in ``run_calibration_tournament``."""
    return (
        abs(score["calibration_slope"] - 1.0) <= 0.5
        and abs(score["calibration_intercept"]) <= 0.5
        and score["oof_ece"] <= 0.15
    )


def current_choices(sport: str, market: str, model: str, grouped: dict) -> tuple[Choice, Choice] | None:
    records = []
    for tier in ("main", "flat"):
        data = grouped.get((sport, market, model, tier))
        if data:
            record = pipeline.evaluate_calibration_for_group(
                sport, market, model, tier, data[0], data[1], min_sample=MIN_SAMPLE
            )
            if record is not None:
                records.append(record)
    if not records:
        return None
    best = max(records, key=lambda r: r.sample_size)  # the artifact writer's pick for these sports

    def choice(method: str) -> Choice:
        score = best.scorecard.get(method, {})
        brier = score.get("oof_brier_score", best.brier_score)
        served = _guard(sport, market, model, method, best.sample_size, best.brier_score, brier)
        # The tournament reads an undefined (singular) slope and intercept as exactly 1 and 0.
        singular = (
            method != "identity"
            and score.get("calibration_slope") == 1.0
            and score.get("calibration_intercept") == 0.0
        )
        return Choice(
            method,
            served,
            best.sample_size,
            raw_brier=best.brier_score,
            brier=brier,
            note="slope undefined, read as 1" if singular else "",
            tier=best.tier,
        )

    current = choice(best.champion_calibrator_method)
    if not best.scorecard or any(_passes_check(score) for score in best.scorecard.values()):
        return current, current
    return current, choice(min(best.scorecard, key=lambda m: best.scorecard[m]["oof_log_loss"]))


def pooled_choices(
    sport: str, market: str, model: str, samples: list[Sample]
) -> tuple[Choice, Choice, tuple[int, int]]:
    """The oof and paired choices, and how many rows and game days were held out."""
    held, predictions, trained = out_of_fold(samples, model) if len(samples) >= MIN_SAMPLE else ([], {}, {})
    if not held:
        empty = Choice("identity", "identity_champion", len(samples), note="too few games or game days")
        return empty, empty, (0, 0)
    pool = (len(held), len({s.day for s in held}))
    fitted_rows = {m: [i for i, real in enumerate(trained[m]) if real] for m in METHODS}

    def gains(method: str) -> dict[str, list[float]]:
        """Log loss of ``method`` minus identity's, by game day, on the rows it was fitted for."""
        by_day: dict[str, list[float]] = defaultdict(list)
        for i in fitted_rows[method]:
            sample = held[i]
            mine = _log_loss(predictions[method][i], sample.outcome)
            by_day[sample.day].append(mine - _log_loss(sample.probability, sample.outcome))
        return by_day

    def mean_gain(method: str) -> float:
        return sum(sum(values) for values in gains(method).values()) / len(fitted_rows[method])

    def ranked_first(methods: list[str]) -> str:
        """The lowest log loss on the rows every one of ``methods`` was fitted for: means taken over
        different rows do not compare."""
        shared = sorted(set.intersection(*(set(fitted_rows[m]) for m in methods)))
        if not shared:  # a fit can fail at any size: with no common row there is nothing to rank on
            return "identity"
        return min(methods, key=lambda m: sum(_log_loss(predictions[m][i], held[i].outcome) for i in shared))

    def choice(method: str, note: str = "") -> Choice:
        rows = [held[i] for i in fitted_rows[method]]
        raw = _brier([s.probability for s in rows], rows)
        brier = _brier([predictions[method][i] for i in fitted_rows[method]], rows)
        served = _guard(sport, market, model, method, len(samples), raw, brier)
        days = len({s.day for s in rows})
        against = ""
        if method != "identity":
            interval = scorecard._day_interval(gains(method))
            span = f"[{interval[0]:+.4f}, {interval[1]:+.4f}]" if interval else "(under 5 days)"
            against = f"{method} {mean_gain(method):+.4f} {span}, {len(rows)} rows over {days} days"
        return Choice(
            method, served, len(samples), len(rows), days, raw, brier, note, against_identity=against
        )

    if model in MARKET_ANCHOR_MODELS:
        excluded = choice("identity", "market anchor, excluded")
        return excluded, excluded, pool
    candidates = [m for m in FITTERS if fitted_rows[m]]
    if not candidates:
        nothing = choice("identity", "no method had enough rows to fit")
        return nothing, nothing, pool
    gaining = [m for m in candidates if mean_gain(m) < 0]
    admitted = []
    for method in gaining:
        by_day = gains(method)
        interval = scorecard._day_interval(by_day) if len(by_day) >= MIN_PAIRED_DAYS else None
        if interval is not None and interval[1] < 0:
            admitted.append(method)
    lowest = ranked_first(gaining) if gaining else "identity"
    proven = ranked_first(admitted) if admitted else "identity"
    return choice(lowest), choice(proven), pool


def on_file(served_dir: Path | None, model: str, market: str) -> str:
    if served_dir is None:
        return "-"
    path = served_dir / "models" / f"{model}.{market}_calibrator.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return "no file"
    except (OSError, ValueError):
        return "unreadable"
    method = str(payload.get("champion_method") or "identity")
    reason = pipeline.serving_guard_reason(payload, model, market)
    written = str(payload.get("calibrated_at_utc") or "")[:10]
    return f"{method}: {reason or 'passes guard'} (n {payload.get('sample_size')}, {written})"


def audit(ledgers_db: Path, champions: Mapping[tuple[str, str], str], served_dir: Path | None) -> list[dict]:
    conn = sqlite3.connect(f"{ledgers_db.resolve().as_uri()}?mode=ro", uri=True, timeout=5.0)
    conn.row_factory = sqlite3.Row
    results = []
    try:
        for (sport, market), model in champions.items():
            models = (model, *pipeline.CALIBRATION_POOL_SOURCES.get(model, ()))
            main = ledger_rows(conn, "main", sport, models)
            flat = ledger_rows(conn, "flat", sport, models)
            now = current_choices(sport, market, model, extract(main, flat))
            samples = one_per_game([*main, *flat], sport, market, model)
            oof, paired, held = pooled_choices(sport, market, model, samples)
            results.append(
                {
                    "sport": sport,
                    "market": market,
                    "model": model,
                    "current": now[0] if now else None,
                    "fallback": now[1] if now else None,
                    "oof": oof,
                    "paired": paired,
                    "held": held,
                    "on_file": on_file(served_dir, model, market),
                }
            )
    finally:
        conn.close()
    return results


def _cell(choice: Choice | None) -> str:
    if choice is None:
        return "too few rows"
    text = choice.method + (f" ({choice.note})" if choice.note else "")
    if choice.method == "identity":
        return text
    text += ", " + ("passes guard" if choice.served == "served" else f"refused: {choice.served}")
    return text + (f" ({choice.rows} fitted rows, {choice.days} days)" if choice.rows else "")


def _scores(choice: Choice | None) -> str:
    if choice is None or choice.raw_brier is None:
        return "-"
    return f"{choice.raw_brier:.4f} / {choice.brier:.4f}"


def render(results: list[dict]) -> str:
    lines = [
        "Calibration tournament audit. Nothing was written or served.",
        "",
        (
            "| Champion | Rows (current) | Games (pooled) | Held out: rows, days | current | fallback "
            "| oof | paired | File now |"
        ),
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        current = r["current"]
        rows = f"{current.sample} ({current.tier})" if current else "-"
        lines.append(
            f"| {r['sport'].upper()} {r['market']} `{r['model']}` | {rows} | {r['paired'].sample} | "
            f"{r['held'][0]}, {r['held'][1]} | {_cell(current)} | {_cell(r['fallback'])} | "
            f"{_cell(r['oof'])} | {_cell(r['paired'])} | {r['on_file']} |"
        )
    lines += [
        "",
        (
            "Brier, raw / chosen. current and fallback use the pipeline's own figure, in which warm-up rows "
            "count as raw; oof and paired use only the held-out rows the chosen method was fitted for, one "
            "per game."
        ),
        "",
        "| Champion | current | fallback | oof | paired | oof choice minus identity, log loss (95%) |",
        "|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r['sport'].upper()} {r['market']} | "
            + " | ".join(_scores(r[key]) for key in ("current", "fallback", "oof", "paired"))
            + f" | {r['oof'].against_identity or '-'} |"
        )
    lines += [
        "",
        (
            "Rows are logged picks, not every game priced, so no figure here describes a whole slate. oof and "
            "paired test each method against identity on its own fitted rows and rank those that qualify on "
            "the rows they all were fitted for. The choice is made and reported on the same held-out games, so "
            "the chosen method's figure leans optimistic. NRFI champions are not audited."
        ),
        "",
        (
            "'Passes guard' means serving_guard_reason accepts the artifact, not that anything loads it; "
            "for oof and paired its 100-row floor counts all pooled games. Forecasts that read "
            "data/calibration/models in the checkout: the NFL spread and total slates, the NCAAB forecast, "
            "and the NBA total slate only when a non-anchor engine is routed (not on 12-03). A replay "
            "script (scalar_artifact_replay) reads them too. The auto-buyer looks under the runtime root, "
            "where no calibration folder existed on 12-03."
        ),
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--ledgers-db", type=Path, required=True)
    parser.add_argument("--served-dir", type=Path, help="a calibration folder whose files to describe")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    report = render(audit(args.ledgers_db, scorecard.champions(ROOT), args.served_dir))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
