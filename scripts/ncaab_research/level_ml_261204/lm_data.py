"""Loaders for the NCAAB-5 / NCAAB-6 studies: prior seasons only, behind a sealed-season guard.

The source files under the data root also hold 2026-27 games, whose pre-registered tests are unread
(docs/research/sealed_tests.md A3-A6). So the guard works in two layers: a raw line dated in the sealed
window is skipped on its date text alone, before it is parsed, and ``assert_unsealed`` raises on any
parsed record or requested end date that reaches the window anyway. Everything is read only.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SEAL_DAY = "2026-07-01"
SEAL_SEASON = 2027  # ESPN season year: 2026 = 2025-26
LAST_OPEN_DAY = "2026-06-30"

REPO = Path(__file__).resolve().parents[3]
DEFAULT_DATA_ROOT = Path("E:/MP/data/research/ncaab_market")

_DAY_PATTERNS = {
    key: re.compile(rf'"{key}"\s*:\s*"(\d{{4}}-\d{{2}}-\d{{2}})"') for key in ("date", "day", "game_date")
}


class SealedDataError(RuntimeError):
    """A game, or a request, reached the sealed window (2026-27, or any date from 2026-07-01)."""


def assert_unsealed(day: str, season: int | None = None) -> None:
    """Raise on a date on or after ``SEAL_DAY``, a sealed season year, or a date that cannot be read."""
    if not isinstance(day, str) or not re.match(r"\d{4}-\d{2}-\d{2}", day):
        raise SealedDataError(f"unreadable game date {day!r}: refusing (fail closed)")
    if day[:10] >= SEAL_DAY:
        raise SealedDataError(f"game date {day[:10]} is on or after {SEAL_DAY}")
    if season is not None and int(season) >= SEAL_SEASON:
        raise SealedDataError(f"season year {season} is sealed")


def iter_open_records(path: Path, day_key: str) -> Iterator[dict[str, Any]]:
    """Parsed JSONL records dated before the seal. Later lines are dropped unparsed and uncounted."""
    pattern = _DAY_PATTERNS[day_key]
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            found = pattern.search(line)
            if found is None:
                raise SealedDataError(f"{path}: a line has no {day_key!r} date: refusing (fail closed)")
            if found.group(1) >= SEAL_DAY:
                continue
            record = json.loads(line)
            assert_unsealed(record[day_key], record.get("season_year", record.get("season")))
            yield record


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def et_day(start_utc: str) -> str:
    from model_prediction.domain import EASTERN

    stamp = datetime.strptime(start_utc, "%Y-%m-%dT%H:%MZ").replace(tzinfo=UTC)
    return stamp.astimezone(EASTERN).date().isoformat()


def load_scores(path: Path, *, max_season: int) -> dict[str, dict[str, Any]]:
    """event_id -> final score and identity, first completed occurrence, season year <= ``max_season``."""
    if max_season >= SEAL_SEASON:
        raise SealedDataError(f"season year {max_season} is sealed")
    out: dict[str, dict[str, Any]] = {}
    for record in iter_open_records(path, "date"):
        if record.get("http_status") != 200:
            continue
        for ev in record["events"]:
            if int(ev["season_year"]) > max_season:
                continue
            if not ev["completed"] or ev["home_score"] is None or ev["away_score"] is None:
                continue
            day = et_day(ev["start_utc"])
            assert_unsealed(day, ev["season_year"])
            out.setdefault(
                str(ev["event_id"]),
                {
                    "home_score": int(ev["home_score"]),
                    "away_score": int(ev["away_score"]),
                    "home_team": ev["home_team"],
                    "away_team": ev["away_team"],
                    "neutral": bool(ev["neutral"]),
                    "season": int(ev["season_year"]),
                    "day": day,
                },
            )
    return out


def load_d1_ids(path: Path, *, max_season: int) -> dict[str, dict[str, Any]]:
    """Division-I-vs-Division-I component rows (as-of conference map), keyed by event id."""
    if max_season >= SEAL_SEASON:
        raise SealedDataError(f"season year {max_season} is sealed")
    out: dict[str, dict[str, Any]] = {}
    for rec in iter_open_records(path, "day"):
        if int(rec["season_year"]) <= max_season and rec["d1_home"] and rec["d1_away"]:
            out[str(rec["event_id"])] = rec
    return out


def load_total_rows(
    data_root: Path, *, max_season: int, outcomes: bool = True, last_day: str = LAST_OPEN_DAY
) -> list[dict[str, Any]]:
    """v6's point-in-time total replay (seasons 2023..``max_season``), sorted by (date, event_id)."""
    assert_unsealed(last_day, max_season)
    d1 = load_d1_ids(data_root / "v7ms_components.jsonl", max_season=max_season)
    rows = []
    for rec in iter_open_records(data_root / "total_v6_1" / "history_rows.jsonl", "date"):
        if int(rec["season_year"]) > max_season or rec["date"] > last_day:
            continue
        if not outcomes:
            rec.pop("y", None)
        rec["d1"] = str(rec["event_id"]) in d1
        rows.append(rec)
    rows.sort(key=lambda r: (r["date"], str(r["event_id"])))
    return rows


DEV_PREDS = REPO / "outputs" / "ncaab" / "research_261120" / "A_ml_w0" / "A_ml_w0.jsonl"
BACK_PREDS = (
    REPO / "outputs" / "ncaab" / "research_261120" / "confirmation" / "A_ml_w0_confirmation_preds.jsonl"
)
# ESPN backfill scoreboard seasons only; 2014-15 outcomes live in a converted third-party cache and are skipped.
BACKCAST_SEASONS = (2016, 2017, 2018, 2019, 2020, 2022)
DEV_SEASONS = (2023, 2024, 2025, 2026)


def load_ml_predictions(*, max_season: int, last_day: str = LAST_OPEN_DAY) -> list[dict[str, Any]]:
    """The raw v7m (margin-only t8) home probability for every D1-vs-D1 game, no outcome fields."""
    assert_unsealed(last_day, max_season)
    rows = []
    for path, seasons in ((BACK_PREDS, BACKCAST_SEASONS), (DEV_PREDS, DEV_SEASONS)):
        for rec in iter_open_records(path, "game_date"):
            season = int(rec["season"])
            if season in seasons and season <= max_season and rec["game_date"] <= last_day:
                rows.append(rec)
    rows.sort(key=lambda r: (r["game_date"], str(r["event_id"])))
    return rows


def load_ml_rows(data_root: Path, *, max_season: int) -> list[dict[str, Any]]:
    """Predictions joined to the home-win outcome; fails on a missing score or a team or venue mismatch."""
    preds = load_ml_predictions(max_season=max_season)
    scores = load_scores(data_root / "backfill_261120" / "scoreboard.jsonl", max_season=min(max_season, 2022))
    if max_season >= DEV_SEASONS[0]:
        scores.update(
            {
                k: v
                for k, v in load_scores(data_root / "scoreboard.jsonl", max_season=max_season).items()
                if v["season"] >= DEV_SEASONS[0]
            }
        )
    rows = []
    for p in preds:
        s = scores.get(str(p["event_id"]))
        if s is None:
            raise ValueError(f"no final score for predicted event {p['event_id']} ({p['game_date']})")
        for key in ("home_team", "away_team", "neutral"):
            if key in p and p[key] != s[key]:
                raise ValueError(f"event {p['event_id']}: {key} differs between prediction and scoreboard")
        if s["home_score"] == s["away_score"]:
            raise ValueError(f"event {p['event_id']} is tied")
        rows.append(
            {
                "event_id": str(p["event_id"]),
                "day": p["game_date"],
                "season": int(p["season"]),
                "neutral": bool(p["neutral"]),
                "games_played_min": int(p["games_played_min"]),
                "mu": float(p["mu_margin"]),
                "scale": float(p["scale_margin"]),
                "p": float(p["p_home_ml"]),
                "y": int(s["home_score"] > s["away_score"]),
            }
        )
    return rows
