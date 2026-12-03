"""Accuracy of the serving champions on their own settled Flat-ledger games.

    python scripts/accuracy_scorecard.py --ledgers-db <path to ledgers.db> [--since 2026-08-01] [--out file.md]

One row per game and market: the model's last pre-start decision. Probability figures are for the
selected side (hit rate, mean stated probability, the gap between them with a 95% interval resampled by
game day, Brier and log loss; a coin flip scores 0.250 and 0.693). Margin and total error use the model's
own predicted number where the row stores it. Descriptive only: it reads the database read-only, serves
nothing and promotes nothing. Point it at a restored backup rather than the live database when possible.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sqlite3
import sys
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

EASTERN = ZoneInfo("America/New_York")
SPORTS = ("nba", "ncaaf", "nfl", "mlb", "wnba", "ncaab")
MARKETS = ("moneyline", "spread", "total")
RESAMPLES = 2000


@dataclass(frozen=True)
class Game:
    day: str
    probability: float | None
    won: bool | None  # None for a push or void: no probability score, but the numbers still count
    predicted: float | None  # predicted home margin (spread, moneyline) or total
    actual: float | None


def _number(value: object) -> float | None:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _instant(value: object) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else None


def predicted_number(market: str, snapshot: dict) -> float | None:
    """The model's own predicted total, or home margin, under whichever name its rows store it."""
    features = snapshot.get("features") if isinstance(snapshot.get("features"), dict) else {}
    names = (
        ("expected_total", "projected_total")
        if market == "total"
        else ("expected_margin", "projected_margin_home")
    )
    for name in (*names, "blended_mean"):
        for source in (features, snapshot):
            number = _number(source.get(name))
            if number is not None:
                return number
    return None


def game_from_row(market: str, start: datetime, result: str, payload: dict) -> Game:
    try:
        snapshot = json.loads(payload.get("model_input_snapshot_json") or "{}")
    except (TypeError, json.JSONDecodeError):
        snapshot = {}
    home, away = _number(payload.get("home_score")), _number(payload.get("away_score"))
    actual = None
    if home is not None and away is not None:
        actual = home + away if market == "total" else home - away
    probability = _number(payload.get("model_probability"))
    if probability is not None and not 0.0 < probability < 1.0:
        probability = None
    return Game(
        day=start.astimezone(EASTERN).date().isoformat(),
        probability=probability,
        won={"win": True, "loss": False}.get(result),
        predicted=predicted_number(market, snapshot if isinstance(snapshot, dict) else {}),
        actual=actual,
    )


def last_pregame_games(rows: Iterable[tuple]) -> dict[tuple[str, str, str], list[Game]]:
    """``(sport, market, model, event_id, created, start, result, payload_json)`` rows to one Game per
    event: the newest decision made before the start. Rows decided at or after the start are dropped."""
    latest: dict[tuple, tuple[datetime, Game]] = {}
    for sport, market, model, event_id, created, start, result, payload_json in rows:
        decided, started = _instant(created), _instant(start)
        if decided is None or started is None or decided >= started or not event_id:
            continue
        try:
            payload = json.loads(payload_json or "{}")
        except json.JSONDecodeError:
            continue
        key = (sport, market, model, event_id)
        if key not in latest or decided > latest[key][0]:
            latest[key] = (decided, game_from_row(market, started, str(result or "").lower(), payload))
    grouped: dict[tuple[str, str, str], list[Game]] = defaultdict(list)
    for (sport, market, model, _), (_, game) in latest.items():
        grouped[(sport, market, model)].append(game)
    return grouped


def gap_interval(games: list[Game], seed: int = 7) -> tuple[float, float] | None:
    """95% interval of (mean stated probability - hit rate), resampling whole game days."""
    days: dict[str, list[float]] = defaultdict(list)
    for game in games:
        days[game.day].append(game.probability - (1.0 if game.won else 0.0))  # type: ignore[operator]
    if len(days) < 5:
        return None
    blocks = [(sum(values), len(values)) for values in days.values()]
    rng = random.Random(seed)
    draws = []
    for _ in range(RESAMPLES):
        sample = rng.choices(blocks, k=len(blocks))
        draws.append(sum(total for total, _ in sample) / sum(count for _, count in sample))
    draws.sort()
    return draws[int(0.025 * RESAMPLES)], draws[int(0.975 * RESAMPLES) - 1]


def score(games: list[Game]) -> dict[str, object]:
    scored = [g for g in games if g.probability is not None and g.won is not None]
    numbered = [g for g in games if g.predicted is not None and g.actual is not None]
    out: dict[str, object] = {"games": len(games), "scored": len(scored), "numbered": len(numbered)}
    if scored:
        n = len(scored)
        hit = sum(g.won for g in scored) / n  # type: ignore[misc]
        stated = sum(g.probability for g in scored) / n  # type: ignore[misc]
        out.update(
            wins=sum(bool(g.won) for g in scored),
            hit=hit,
            stated=stated,
            gap=stated - hit,
            interval=gap_interval(scored),
            brier=sum((g.probability - g.won) ** 2 for g in scored) / n,  # type: ignore[operator]
            log_loss=-sum(math.log(g.probability if g.won else 1 - g.probability) for g in scored) / n,  # type: ignore[arg-type,operator]
        )
    if numbered:
        errors = [g.predicted - g.actual for g in numbered]  # type: ignore[operator]
        out.update(mae=sum(map(abs, errors)) / len(errors), bias=sum(errors) / len(errors))
    return out


def champions(root: Path) -> dict[tuple[str, str], str]:
    from model_prediction.production_registry import ProductionModelRegistry

    registry = ProductionModelRegistry.load(root)
    found = {}
    for sport in SPORTS:
        for market in MARKETS:
            entry = registry.champion(sport.upper(), market)
            if entry is not None:
                found[(sport, market)] = entry.model_id
    return found


def read_rows(ledgers_db: Path, serving: dict[tuple[str, str], str], since: str) -> list[tuple]:
    conn = sqlite3.connect(f"{ledgers_db.resolve().as_uri()}?mode=ro", uri=True, timeout=5.0)
    try:
        rows: list[tuple] = []
        for (sport, market), model in serving.items():
            rows.extend(
                conn.execute(
                    "SELECT sport, market_type, model_id, event_id, created_at_utc, event_start_utc, "
                    "result, decision_payload_json FROM ledger_records "
                    "WHERE ledger_tier = 'flat' AND sport = ? AND status = 'settled' AND market_type = ? "
                    "AND model_id = ? AND event_start_utc >= ?",
                    (sport, market, model, since),
                )
            )
        return rows
    finally:
        conn.close()


def render(scores: dict[tuple[str, str, str], dict], since: str) -> str:
    lines = [
        f"Serving champions, settled Flat-ledger games starting since {since}, last pre-start decision per game.",
        "",
        "| Sport | Market | Model | Games | W-L | Hit | Stated | Gap (95%) | Brier | Log loss | Error (n) | Bias |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for (sport, market, model), s in sorted(scores.items()):
        probability = ["-"] * 6
        if s["scored"]:
            interval = s["interval"]
            span = f" [{interval[0]:+.1%}, {interval[1]:+.1%}]" if interval else " (under 5 days)"
            probability = [
                f"{s['wins']}-{s['scored'] - s['wins']}",
                f"{s['hit']:.1%}",
                f"{s['stated']:.1%}",
                f"{s['gap']:+.1%}{span}",
                f"{s['brier']:.4f}",
                f"{s['log_loss']:.4f}",
            ]
        number = [f"{s['mae']:.2f} ({s['numbered']})", f"{s['bias']:+.2f}"] if s["numbered"] else ["-", "-"]
        lines.append(
            "| " + " | ".join([sport.upper(), market, model, str(s["games"]), *probability, *number]) + " |"
        )
    lines += [
        "",
        (
            "Gap is stated probability minus hit rate: above zero with an interval above zero means "
            "overconfident. Error is mean absolute error of the predicted home margin or total, in points; "
            "bias is predicted minus actual."
        ),
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--ledgers-db", type=Path, required=True)
    parser.add_argument("--since", default="2026-08-01")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    grouped = last_pregame_games(read_rows(args.ledgers_db, champions(ROOT), args.since))
    report = render({key: score(games) for key, games in grouped.items()}, args.since)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report, encoding="utf-8")
    print(report, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
