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
    """The served predicted total, or home margin, from wherever the model's rows keep it.

    The replay inputs come first: they are what the probability was priced from. ``features`` can hold a
    raw projection the model then recalibrates (NCAAF), so only the served names are read from it."""

    def section(name: str) -> dict:
        value = snapshot.get(name)
        return value if isinstance(value, dict) else {}

    inputs, features = section("inference_inputs"), section("features")
    home, away = _number(inputs.get("mu_home")), _number(inputs.get("mu_away"))
    if home is not None and away is not None:
        return home + away if market == "total" else home - away
    if market != "moneyline" and (mean := _number(inputs.get("mean"))) is not None:
        return mean
    served = "expected_total" if market == "total" else "expected_margin"
    for value in (features.get(served), snapshot.get("blended_mean"), features.get("blended_mean")):
        if (number := _number(value)) is not None:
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


def _day_interval(days: dict[str, list[float]], seed: int = 7) -> tuple[float, float] | None:
    """95% interval of the mean of per-game values, resampling whole game days."""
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


def gap_interval(games: list[Game]) -> tuple[float, float] | None:
    """95% interval of (mean stated probability - hit rate)."""
    days: dict[str, list[float]] = defaultdict(list)
    for game in games:
        days[game.day].append(game.probability - (1.0 if game.won else 0.0))  # type: ignore[operator]
    return _day_interval(days)


def score(games: list[Game]) -> dict[str, object]:
    scored = [g for g in games if g.probability is not None and g.won is not None]
    numbered = [g for g in games if g.predicted is not None and g.actual is not None]
    out: dict[str, object] = {
        "games": len(games),
        "days": len({g.day for g in games}),
        "scored": len(scored),
        "numbered": len(numbered),
    }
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


SHRINK_MIN_EARLIER_GAMES = 100


def _logit(p: float) -> float:
    return math.log(p / (1.0 - p))


def _shrunk(slope: float, p: float) -> float:
    return min(max(1.0 / (1.0 + math.exp(-slope * _logit(p))), 1e-9), 1.0 - 1e-9)


def fit_slope(pairs: list[tuple[float, bool]]) -> float:
    """The slope on the logit, 0 (always 50%) to 3, with the lowest log loss on these games."""

    def loss(slope: float) -> float:
        return -sum(math.log(q if won else 1.0 - q) for p, won in pairs for q in [_shrunk(slope, p)])

    low, high = 0.0, 3.0
    for _ in range(60):
        left, right = low + (high - low) / 3, high - (high - low) / 3
        if loss(left) < loss(right):
            high = right
        else:
            low = left
    return (low + high) / 2


def walk_forward_shrink(games: list[Game], before: str | None = None) -> dict[str, object] | None:
    """Each game day scored with a slope fitted only on that model's earlier days."""
    days: dict[str, list[tuple[float, bool]]] = defaultdict(list)
    for game in games:
        if game.probability is not None and game.won is not None and (before is None or game.day < before):
            days[game.day].append((game.probability, game.won))
    seen: list[tuple[float, bool]] = []
    served: list[Game] = []
    shrunk: list[Game] = []
    for day in sorted(days):
        if len(seen) >= SHRINK_MIN_EARLIER_GAMES:
            slope = fit_slope(seen)
            served += [Game(day, p, won, None, None) for p, won in days[day]]
            shrunk += [Game(day, _shrunk(slope, p), won, None, None) for p, won in days[day]]
        seen += days[day]
    if not served:
        return None
    by_day: dict[str, list[float]] = defaultdict(list)
    for old, new in zip(served, shrunk, strict=True):
        by_day[old.day].append((new.probability - new.won) ** 2 - (old.probability - old.won) ** 2)  # type: ignore[operator]
    return {
        "served": score(served),
        "shrunk": score(shrunk),
        "interval": _day_interval(by_day),
        "slope": fit_slope(seen),
    }


def render_shrink(results: dict[tuple[str, str, str], dict], before: str | None) -> str:
    lines = [
        "",
        "## Walk-forward rescale of the stated probability (recommendation only)",
        "",
        f"One slope on the logit (below 1 shrinks toward 50%, above 1 sharpens), fitted on earlier days "
        f"(at least {SHRINK_MIN_EARLIER_GAMES} games) and scored on the next"
        + (f"; games from {before} on left out." if before else "."),
        "",
        "| Model, market | Games (days) | Brier served | Brier rescaled | Difference (95%) | Stated served, rescaled, hit | Slope, all rows |",
        "|---|---|---|---|---|---|---|",
    ]
    for (_, market, model), r in sorted(results.items()):
        a, b, interval = r["served"], r["shrunk"], r["interval"]
        span = f" [{interval[0]:+.4f}, {interval[1]:+.4f}]" if interval else " (under 5 days)"
        lines.append(
            f"| `{model}` {market} | {a['scored']} ({a['days']}) | {a['brier']:.4f} | {b['brier']:.4f} | "
            f"{b['brier'] - a['brier']:+.4f}{span} | {a['stated']:.1%}, {b['stated']:.1%}, {a['hit']:.1%} | "
            f"{r['slope']:.2f} |"
        )
    if not results:
        lines.append("| no model has enough earlier games | | | | | | |")
    return "\n".join(lines) + "\n"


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


def render(
    scores: dict[tuple[str, str, str], dict], since: str, serving: dict[tuple[str, str], str] | None = None
) -> str:
    lines = [
        f"Serving champions, settled Flat-ledger games starting since {since}, last pre-start decision per game.",
        "",
        "| Sport | Market | Model | Games | Days | W-L | Hit | Stated | Gap (95%) | Brier | Log loss | Error (n) | Bias |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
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
            "| "
            + " | ".join(
                [sport.upper(), market, model, str(s["games"]), str(s["days"]), *probability, *number]
            )
            + " |"
        )
    lines += [
        "",
        (
            "Gap is stated probability minus hit rate: above zero with an interval above zero means "
            "overconfident. Error is mean absolute error of the predicted home margin or total, in points; "
            "bias is predicted minus actual. An interval resting on few days is likely too narrow."
        ),
        "",
        (
            "What these rows are not. NCAAB Flat rows are not every game priced: moneyline rows exist only "
            "where the model's probability exceeded the price, and spread and total rows beyond the "
            "divergence and per-slate limits are not logged, so NCAAB figures describe the logged picks. "
            "`nba-anchor-v10` gives its own model no weight: its probability and error are the served market "
            "anchor's. `cfb-structural-v5.2` total probabilities sit within half a point of 50% (its logit "
            "slope is 0.0095), so the logged side there mostly follows the price, not the model. A pushed "
            "game counts toward the error but not the probability figures."
        ),
    ]
    scored = {key[:2] for key in scores}
    absent = [
        f"{s.upper()} {m} (`{model}`)" for (s, m), model in (serving or {}).items() if (s, m) not in scored
    ]
    lines += ["", "NRFI is not scored by this script."]
    if absent:
        lines[-1] += f" No settled Flat rows under the serving id since {since}: {', '.join(absent)}."
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--ledgers-db", type=Path, required=True)
    parser.add_argument("--since", default="2026-08-01")
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--shrink", action="store_true", help="add the walk-forward probability-rescale table"
    )
    parser.add_argument("--before", help="leave game days from this date out of the shrink table")
    args = parser.parse_args(argv)
    serving = champions(ROOT)
    grouped = last_pregame_games(read_rows(args.ledgers_db, serving, args.since))
    report = render({key: score(games) for key, games in grouped.items()}, args.since, serving)
    if args.shrink:
        tested = {key: walk_forward_shrink(games, args.before) for key, games in grouped.items()}
        report += render_shrink({key: value for key, value in tested.items() if value}, args.before)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report, encoding="utf-8")
    print(report, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
