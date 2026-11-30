"""Rebuild point-in-time NBA moneyline rows with the project's own walk-forward tooling.

  serving  rows from the repo store (data/processed/nba/games.jsonl, 2024-01 onward): the exact
           construction nba-elo-trend-lr-v5 was fit on and is served with.
  long     the same tooling over a temporary store holding 2016-17 onward (scores from the
           nba_shooting_swings tables). Descriptive only: v5's coefficients postdate most of these
           games and the served Elo starts cold in 2024-01, so this is the v5 formula applied to a
           longer history, not a replay of anything that served.

Research only; writes under E:/model-prediction-runtime/research/nba_moneyline_accuracy/.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from datetime import datetime

from common import ARTIFACT, OUT, REPO, SWINGS, load_jsonl, metrics, v5_probability, window_of, write_jsonl

sys.path.insert(0, str(REPO / "src"))

from model_prediction.domain import EASTERN
from model_prediction.features.base import FeatureStore
from model_prediction.validation import build_walk_forward_rows

KEEP = (
    "date",
    "event_id",
    "outcome",
    "elo_probability",
    "elo_neutral_probability",
    "trend_gap",
    "defensive_trend_gap",
    "rest_disparity",
    "back_to_back_gap",
    "games_last_7_gap",
    "schedule_available",
)


def build(store: FeatureStore, name: str) -> list[dict]:
    artifact = json.loads(ARTIFACT.read_text(encoding="utf-8"))
    games = {g.event_id: g for g in store.load_games("nba")}
    # run_sport_validation calls build_walk_forward_rows with its default minimum history.
    rows = build_walk_forward_rows(store, "nba")
    out = []
    for row in rows:
        record = {k: v for k, v in asdict(row).items() if k in KEEP}
        game = games[row.event_id]
        record.update(
            start_utc=game.event_start_utc,
            home_team=game.home_team,
            away_team=game.away_team,
            home_score=game.home_score,
            away_score=game.away_score,
            season_type=game.season_type,
            season_year=game.season_year,
        )
        record["p_v5"] = v5_probability(record, artifact)
        out.append(record)
    write_jsonl(OUT / f"rows_{name}.jsonl", out)
    return out


def long_store() -> FeatureStore:
    """A FeatureStore-shaped temp tree with every completed game since 2016-17."""
    points: dict[str, dict[str, float]] = {}
    for row in load_jsonl(SWINGS / "team_games.jsonl"):
        points.setdefault(row["event_id"], {})[row["side"]] = row["pts"]
    seen = set()
    records = []
    for game in load_jsonl(SWINGS / "games.jsonl"):
        score = points.get(game["event_id"], {})
        if "home" not in score or "away" not in score:
            continue
        seen.add(str(game["event_id"]))
        records.append(
            {
                "event_id": game["event_id"],
                "event_start_utc": game["start_utc"],
                "league": "NBA",
                "home_team": game["home_name"],
                "away_team": game["away_name"],
                "home_team_id": game["home_id"],
                "away_team_id": game["away_id"],
                "home_score": int(score["home"]),
                "away_score": int(score["away"]),
                "season_type": game["season_type"],
                "season_year": game["season_year"],
                "status": "completed",
            }
        )
    # Games the box tables lack (mostly 2025 and 2026 playoffs) come from the repo store, which
    # has scores for everything since 2024-01.
    for raw in load_jsonl(REPO / "data/processed/nba/games.jsonl"):
        if str(raw["event_id"]) not in seen:
            records.append(raw)
    root = OUT / "long_store"
    write_jsonl(root / "processed" / "nba" / "games.jsonl", records)
    return FeatureStore(root)


def main() -> None:
    mode = sys.argv[1]
    started = datetime.now(EASTERN)
    rows = build(FeatureStore(REPO / "data") if mode == "serving" else long_store(), mode)
    print(
        mode,
        "rows",
        len(rows),
        rows[0]["date"],
        rows[-1]["date"],
        "seconds",
        (datetime.now(EASTERN) - started).seconds,
    )
    if mode == "serving":
        # Gate: reproduce the recorded v5 holdout (636 rows to 2026-11-11, Brier 0.1889, log loss
        # 0.5619, accuracy 71.9%) before anything is compared against it.
        recorded = [r for r in rows if window_of(r["date"]) == "holdout" and r["date"] <= "2026-11-11"]
        print("reproduction", metrics([r["p_v5"] for r in recorded], [r["outcome"] for r in recorded]))
        for name in ("train", "validation"):
            part = [r for r in rows if window_of(r["date"]) == name]
            print(name, len(part), part[0]["date"], part[-1]["date"])


if __name__ == "__main__":
    main()
