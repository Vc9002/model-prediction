"""Join NBA outcomes, v5 probabilities and anchor spread lines into one point-in-time table.

Inputs are read only: the long walk-forward rows of the 2026-11-29 moneyline study, the live game
store (copied, after the cut-off filter, to a local scratch store), the ESPN line archive, the live
pre-tip ESPN consensus captures and the served v5 Flat rows. Everything written goes to ``--work``
(local temp by default) except ``build_meta.json``, the gate record. It is not outcome-free: its
recorded-holdout reproduction holds v5's own accuracy figures (no line figure).

    PYTHONPATH=src python scripts/nba_research/ml_line_261204/build.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from collections import defaultdict
from dataclasses import asdict
from datetime import timedelta
from itertools import pairwise
from pathlib import Path
from typing import Any

import common_paths  # noqa: F401  first: puts this checkout's src on the import path

# isort: split
import core
import numpy as np
from common_paths import ANCHOR_ARTIFACT, DEFAULT_WORK, OUT, load_prior_common

from model_prediction.cli.forecast_nba_anchor_v10 import ANCHOR_MAX_AGE
from model_prediction.domain import parse_utc
from model_prediction.features.base import FeatureStore
from model_prediction.models.nba_anchor_v10 import AnchorParams, AnchorQuote
from model_prediction.nba_v10_forward import anchor_mean
from model_prediction.nba_v10_g2 import load_consensus_captures
from model_prediction.production_registry import compute_artifact_hash
from model_prediction.validation import build_walk_forward_rows

LIVE = Path("E:/MP/data")
RUNTIME = Path("E:/model-prediction-runtime")
LONG_ROWS = RUNTIME / "research/nba_moneyline_accuracy/rows_long.jsonl"
SERVING_ROWS_PRIOR = RUNTIME / "research/nba_moneyline_accuracy/rows_serving.jsonl"
GAME_STORE = LIVE / "processed/nba/games.jsonl"
ESPN_LINES = LIVE / "research/nba_v10/espn_odds/espn_lines.jsonl"
CAPTURE_ROOT = RUNTIME / "odds/nba"
LEDGER = RUNTIME / "ledgers/ledgers.db"

CAPTURE_FIRST_DATE = "2026-11-21"
CAPTURE_LEADS = (360, 180, 60, 10, 0)
TIER_A_SEASONS = range(2017, 2024)  # season_year is the year the season ends


def anchor_sigma() -> float:
    artifact = json.loads(ANCHOR_ARTIFACT.read_text(encoding="utf-8"))
    if artifact.get("artifact_hash") != compute_artifact_hash(artifact):
        raise ValueError("nba-anchor-v10 artifact hash mismatch")
    return AnchorParams.from_artifact(artifact).markets["spread"].sigma


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def game_record(row: dict[str, Any], tier: str, p_v5: float) -> dict[str, Any]:
    return {
        "tier": tier,
        "event_id": str(row["event_id"]),
        "date": row["date"],
        "tip": row["start_utc"],
        "season_year": int(row["season_year"]),
        "season_type": row["season_type"],
        "phase": core.phase_of(row["date"], row["season_type"]),
        "home": row["home_team"],
        "away": row["away_team"],
        "y": int(row["outcome"]),
        "p_v5": p_v5,
        "lines": {},
    }


def long_games(prior: Any) -> list[dict[str, Any]]:
    out = []
    for row in prior.load_jsonl(LONG_ROWS):
        if int(row["season_year"]) in TIER_A_SEASONS and core.in_scope(
            row["date"], parse_utc(row["start_utc"])
        ):
            out.append(game_record(row, "A", float(row["p_v5"])))
    return out


def serving_games(prior: Any, work: Path) -> list[dict[str, Any]]:
    """The exact served construction (live store from 2024-01), with every post-cut-off game removed
    from the store before any rating is built."""
    root = work / "serving_store"
    target = root / "processed/nba/games.jsonl"
    target.parent.mkdir(parents=True, exist_ok=True)
    with GAME_STORE.open(encoding="utf-8") as source, target.open("w", encoding="utf-8") as sink:
        for line in source:
            if line.strip() and parse_utc(json.loads(line)["event_start_utc"]) < core.CUTOFF_TIP_UTC:
                sink.write(line)
    store = FeatureStore(root)
    games = {g.event_id: g for g in store.load_games("nba")}
    artifact = json.loads(prior.ARTIFACT.read_text(encoding="utf-8"))
    out = []
    for row in build_walk_forward_rows(store, "nba"):
        game = games[row.event_id]
        if not core.in_scope(row.date, parse_utc(game.event_start_utc)):
            continue
        record = {
            **asdict(row),
            "start_utc": game.event_start_utc,
            "home_team": game.home_team,
            "away_team": game.away_team,
            "season_type": game.season_type,
            "season_year": game.season_year,
        }
        out.append(game_record(record, "S", prior.v5_probability(record, artifact)))
    return out


def add_archive_lines(games: list[dict[str, Any]], sigma: float) -> dict[str, Any]:
    wanted: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for game in games:
        wanted[game["event_id"]].append(game)
    rejected = {"no_stamp": 0, "no_line": 0, "no_price_pair": 0}
    price_side: list[tuple[float, float]] = []
    mismatched_teams = 0
    with ESPN_LINES.open(encoding="utf-8") as handle:
        for raw_line in handle:
            record = json.loads(raw_line)
            event_id = str(record["event_id"])
            if event_id not in wanted:
                continue
            selected = record.get("selected") or {}
            movement = record.get("tr_spread_movement") or []
            for game in wanted[event_id]:
                if record["home_team"].split()[-1] != game["home"].split()[-1]:
                    mismatched_teams += 1
                    continue
                tip = parse_utc(game["tip"])
                if game["tier"] == "A":
                    quotes, raw, drops = core.movement_quotes(event_id, movement, sigma)
                    for key, value in drops.items():
                        rejected[key] += value
                    for lead in core.LEAD_MINUTES:
                        quote = core.line_at(quotes, event_id, tip, lead)
                        if quote is None:
                            continue
                        observed = parse_utc(quote.observed_at_utc or "")
                        game["lines"][f"tr{lead}"] = {
                            "anchor": quote.line,
                            "raw": raw[quote.observed_at_utc or ""],
                            "observed_at_utc": quote.observed_at_utc,
                            "age_h": (tip - timedelta(minutes=lead) - observed).total_seconds() / 3600,
                        }
                    pre = sorted(
                        (q for q in quotes if parse_utc(q.observed_at_utc or "") < tip),
                        key=lambda q: parse_utc(q.observed_at_utc or ""),
                    )
                    for before, after in pairwise(pre):
                        moved = raw[after.observed_at_utc or ""] - raw[before.observed_at_utc or ""]
                        if moved:
                            tilt = before.line - raw[before.observed_at_utc or ""]
                            price_side.append((tilt, moved))
                # Archive open and close carry no capture time. A record fetched before the game was
                # long over cannot hold a close, so it is dropped.
                if parse_utc(record["fetched_at_utc"]) < tip + timedelta(hours=3):
                    continue
                for name, key, money in (
                    ("open", "open_home_spread_books", "open_ml_devig_home_books"),
                    ("close", "close_home_spread", "close_ml_devig_home"),
                ):
                    spread = selected.get(key)
                    if spread is None and name == "open":
                        continue
                    if spread is not None:
                        margin = -float(spread)
                        game["lines"][name] = {"anchor": margin, "raw": margin, "ml": selected.get(money)}
    tilts = np.array(price_side)
    return {
        "rejected_movement_entries": rejected,
        "team_name_mismatches": mismatched_teams,
        # Outcome-free orientation check of the price pair: if the devigged price already leans the
        # way the line moves next, the correlation is positive.
        "price_side_check": {
            "line_changes": len(tilts),
            "corr_price_tilt_with_next_move": float(np.corrcoef(tilts[:, 0], tilts[:, 1])[0, 1]),
        },
    }


def add_capture_lines(games: list[dict[str, Any]], sigma: float) -> dict[str, Any]:
    files = [
        path
        for path in sorted(CAPTURE_ROOT.glob("*/espn_odds.jsonl"))
        if CAPTURE_FIRST_DATE <= path.parent.name <= core.LAST_ET_DATE
    ]
    captures, diag = load_consensus_captures(files)
    eligible = [g for g in games if g["tier"] == "S" and g["date"] >= CAPTURE_FIRST_DATE]
    for game in eligible:
        event_id, tip = game["event_id"], parse_utc(game["tip"])
        quotes, raw = [], {}
        for cap in captures.get((event_id, "spread"), []):
            stamp = cap.observed_at_utc.isoformat()
            mean = anchor_mean(cap.line, cap.p_low, sigma)
            quotes.append(AnchorQuote(event_id, "spread", mean, "espn_consensus_devig", stamp, False))
            raw[stamp] = cap.line
        for lead in CAPTURE_LEADS:
            quote = core.line_at(quotes, event_id, tip, lead, max_age=ANCHOR_MAX_AGE)
            if quote is None:
                continue
            age = tip - timedelta(minutes=lead) - parse_utc(quote.observed_at_utc or "")
            game["lines"][f"cap{lead}"] = {
                "anchor": quote.line,
                "raw": raw[quote.observed_at_utc or ""],
                "observed_at_utc": quote.observed_at_utc,
                "age_h": age.total_seconds() / 3600,
            }
    return {
        "files": len(files),
        "records": diag.get("records", 0),
        "eligible_games": len(eligible),
        "covered": {str(lead): sum(f"cap{lead}" in g["lines"] for g in eligible) for lead in CAPTURE_LEADS},
    }


def served_v5_check(games: list[dict[str, Any]]) -> dict[str, Any]:
    """Served Flat rows against the replay. Only pre-tip identity and probability columns are read."""
    connection = sqlite3.connect(f"file:{LEDGER.as_posix()}?mode=ro", uri=True)
    try:
        rows = connection.execute(
            "select event_id, selection, model_probability, created_at_utc, event_start_utc "
            "from ledger_records where model_id = 'nba-elo-trend-lr-v5' and ledger_tier = 'flat' "
            "and market_type = 'moneyline'"
        ).fetchall()
    finally:
        connection.close()
    replay = {g["event_id"]: g for g in games if g["tier"] == "S"}
    latest: dict[str, tuple[Any, float]] = {}
    gaps = []
    for event_id, selection, probability, created, start in rows:
        game = replay.get(str(event_id))
        if game is None or probability is None or selection not in ("home", "away"):
            continue
        made = parse_utc(created)
        if made >= parse_utc(start):
            continue
        p_home = float(probability) if selection == "home" else 1.0 - float(probability)
        gaps.append((abs(p_home - game["p_v5"]), game["date"]))
        if str(event_id) not in latest or made > latest[str(event_id)][0]:
            latest[str(event_id)] = (made, p_home)
    for event_id, (_, p_home) in latest.items():
        replay[event_id]["p_v5_served"] = p_home
    return {
        "pre_tip_rows": len(gaps),
        "games": len(latest),
        "rows_within_1e-6": sum(g <= 1e-6 for g, _ in gaps),
        "max_abs_gap": max((g for g, _ in gaps), default=None),
        "dates_with_gap_over_1e-6": sorted({d for g, d in gaps if g > 1e-6}),
        "max_final_row_gap": max((abs(p - replay[e]["p_v5"]) for e, (_, p) in latest.items()), default=None),
    }


def _corr(pairs: list[tuple[float, float]]) -> float | None:
    if len(pairs) < 10:
        return None
    array = np.array(pairs)
    return float(np.corrcoef(array[:, 0], array[:, 1])[0, 1])


def coverage_gates(games: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for game in games:
        groups[f"{game['tier']}-{game['season_year']}"].append(game)
    for name, members in sorted(groups.items()):
        keys = sorted({key for g in members for key in g["lines"]})
        entry: dict[str, Any] = {
            "games": len(members),
            "first": members[0]["date"],
            "last": members[-1]["date"],
        }
        entry["with_line"] = {key: sum(key in g["lines"] for g in members) for key in keys}
        # Orientation, outcome-free: a home-margin line must rise with the devigged home moneyline
        # price of the same snapshot and with v5.
        for key in ("open", "close", "tr60", "cap60"):
            have = [g for g in members if key in g["lines"]]
            if not have:
                continue
            entry[f"corr_{key}_with_p_v5"] = _corr([(g["lines"][key]["anchor"], g["p_v5"]) for g in have])
            money = [
                (g["lines"][key]["anchor"], g["lines"]["close"]["ml"])
                for g in have
                if g["lines"].get("close", {}).get("ml") is not None
            ]
            entry[f"corr_{key}_with_close_moneyline"] = _corr(money)
        pairs = [g for g in members if "tr60" in g["lines"] and "close" in g["lines"]]
        if pairs:
            gap = np.array([g["lines"]["tr60"]["raw"] - g["lines"]["close"]["raw"] for g in pairs])
            entry["tr60_vs_close"] = {
                "n": len(gap),
                "mean_signed": float(gap.mean()),
                "mean_abs": float(np.abs(gap).mean()),
                "share_within_1.5": float((np.abs(gap) <= 1.5).mean()),
            }
        ages = np.array([g["lines"]["tr60"]["age_h"] for g in members if "tr60" in g["lines"]])
        if len(ages):
            entry["tr60_age_hours"] = {
                "median": float(np.median(ages)),
                "p95": float(np.quantile(ages, 0.95)),
                "share_over_24h": float((ages > 24).mean()),
            }
        out[name] = entry
    return out


def v5_reproduction(prior: Any, games: list[dict[str, Any]]) -> dict[str, Any]:
    serving = [g for g in games if g["tier"] == "S"]
    recorded = [g for g in serving if "2026-02-22" < g["date"] <= "2026-11-11"]
    earlier = {str(r["event_id"]): float(r["p_v5"]) for r in prior.load_jsonl(SERVING_ROWS_PRIOR)}
    shared = [abs(g["p_v5"] - earlier[g["event_id"]]) for g in serving if g["event_id"] in earlier]
    return {
        "recorded_holdout": prior.metrics([g["p_v5"] for g in recorded], [g["y"] for g in recorded]),
        "recorded_in_artifact_note": {"n": 636, "brier": 0.1889, "log_loss": 0.5619, "winner_correct": 0.719},
        "shared_with_study_rows": len(shared),
        "max_abs_gap_to_study_rows": max(shared, default=None),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, default=DEFAULT_WORK)
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    prior = load_prior_common()
    sigma = anchor_sigma()
    games = long_games(prior) + serving_games(prior, args.work)
    games.sort(key=lambda g: (g["tier"], g["date"], g["event_id"]))
    meta: dict[str, Any] = {
        "model_prediction_from_this_checkout": True,  # common_paths refuses otherwise
        "cutoff_tip_utc": core.CUTOFF_TIP_UTC.isoformat(),
        "anchor_sigma_spread": sigma,
        "latest_game_date": max(g["date"] for g in games),
        "archive": add_archive_lines(games, sigma),
        "captures": add_capture_lines(games, sigma),
        "served_v5": served_v5_check(games),
        "v5_reproduction": v5_reproduction(prior, games),
        "coverage": coverage_gates(games),
        "inputs": {
            path.as_posix(): {"sha256": sha256(path), "bytes": path.stat().st_size}
            for path in (LONG_ROWS, GAME_STORE, ESPN_LINES)
        },
    }
    if not all(core.in_scope(g["date"], parse_utc(g["tip"])) for g in games):
        raise AssertionError("a game past the cut-off reached the table")
    table = args.work / "games.jsonl"
    prior.write_jsonl(table, games)
    meta["table"] = {"games": len(games), "sha256": sha256(table)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "build_meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in meta.items() if k not in ("coverage", "inputs")}, indent=1))
    for name, entry in meta["coverage"].items():
        print(name, json.dumps(entry))


if __name__ == "__main__":
    main()
