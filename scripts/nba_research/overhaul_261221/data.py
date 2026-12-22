"""One row per NBA game for the `nba-joint-v1` study, with a guard on the final window.

Every other script in this folder reads games through `load_games`. Three rules live here and nowhere
else, so a helper script cannot get them wrong:

* a game that tips at or after 2026-12-04T00:00Z is dropped while reading, always (sealed tests);
* games from 2025-11-03 on are withheld unless `final=True`, and each such call is written to
  `read_log.jsonl` with a reason and the hashes of the plan and of this folder's code;
* every price carries the time it was observed, and the 60-minute line is the newest quote stamped at
  or before tip minus 60 minutes. Closing and opening lines are separate columns with no 60-minute
  meaning.

Signs: a margin line is the expected HOME margin (positive = home favoured). `season` is the year the
season ends in, so 2026 is 2025-26.
"""

from __future__ import annotations

import hashlib
import json
import math
import msvcrt
import os
import pickle
import tempfile
import time
from collections import defaultdict
from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from model_prediction.models import nba_player_v10
from model_prediction.nba_v10_forward import anchor_mean

REPO = Path("E:/MP")
HERE = REPO / "scripts/nba_research/overhaul_261221"
OUT = REPO / "outputs/nba/overhaul_261221"
PLAN = OUT / "PLAN.md"
READ_LOG = OUT / "read_log.jsonl"
PM_TABLE = OUT / "t60_polymarket.jsonl"
# Large caches stay off E:, which the nightly sync commits.
SCRATCH = Path(os.environ.get("NBA_OVERHAUL_SCRATCH", Path(tempfile.gettempdir()) / "nba_overhaul_261221"))

SCOREBOARD = REPO / "data/research/nba_v10/games/scoreboard_index.jsonl"
STORE = REPO / "data/processed/nba/games.jsonl"
TEAM_BOX = REPO / "data/research/nba_v10/games/team_box.jsonl"
ESPN_LINES = REPO / "data/research/nba_v10/espn_odds/espn_lines.jsonl"
KAGGLE = REPO / "data/research/nba_v10/closing_lines/nba_closing_lines_2007_2026.jsonl"
FEATURES = REPO / "data/research/nba_v10/player/features.jsonl"
CACHE = REPO / "outputs/nba/pure_v14/unified_deep_ref_cache.pkl"
PLAYER_ARTIFACT = REPO / "config/models/research/nba-player-v10.json"
CAPTURE_ROOT = Path("E:/model-prediction-runtime/odds/nba")

ET = ZoneInfo("America/New_York")
SEAL_UTC = datetime(2026, 12, 4, tzinfo=UTC)
FINAL_FROM_ET = "2025-11-03"
LEAD_SECONDS = 3600
ANCHOR_SIGMA_SPREAD = 13.792  # served anchor width; only turns an uneven price pair into a centre
ANCHOR_SIGMA_TOTAL = 17.615
CLOSE_MIN_AGE_SECONDS = 3 * 3600  # an archive row fetched sooner after tip cannot hold a close
HIGH_ALTITUDE = {"Denver Nuggets", "Utah Jazz"}
# Played away from the home team's arena: the 2020 restart and the NBA Cup rounds in Las Vegas.
BUBBLE = ("2020-07-30", "2020-10-12")
CUP_DATES = {"2023-12-07", "2023-12-09", "2024-12-14", "2024-12-17", "2025-12-13", "2025-12-16"}
# The scoreboard gives these four games of February 2020 a morning time on the next day. Their lines stop
# the evening before and the closing-line file dates them a day earlier. Twelve hours back gives the
# right date and a decision time before the real one.
LATE_TIPS = {"401161490", "401161528", "401161530", "401161536"}

STUDY_CHAMPION_TOTAL = {"iso90_avail": 0.20, "iso180_avail": 0.35, "v10_avail": 0.30, "v9_1_hl_blend": 0.15}


def parse(text: str) -> datetime:
    return datetime.fromisoformat(text)


def _lines(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for text in handle:
            if text.strip():
                yield json.loads(text)


def _num(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.nan
    return number if math.isfinite(number) else math.nan


def phase_of(day: str, season_type: str) -> str:
    if season_type in ("post-season", "play-in-season"):
        return "playoffs"
    month = int(day[5:7])
    if month >= 10:
        return "early"
    return "mid" if month <= 2 else "late"


def _games() -> dict[str, dict[str, Any]]:
    """Scoreboard index first, then the live store for the weeks the index does not reach."""
    games: dict[str, dict[str, Any]] = {}
    for path in (SCOREBOARD, STORE):
        for r in _lines(path):
            event_id = str(r["event_id"])
            tip = parse(r["event_start_utc"])
            if event_id in LATE_TIPS:
                tip -= timedelta(hours=12)
            if tip >= SEAL_UTC or r["season_type"] == "preseason" or r["competition_type"] == "ALLSTAR":
                continue
            if event_id in games or r["status"] != "completed":
                continue
            day = tip.astimezone(ET).date().isoformat()
            hs, aw = int(r["home_score"]), int(r["away_score"])
            games[event_id] = {
                "event_id": event_id,
                "tip": tip.isoformat(),
                "tip_ts": tip.timestamp(),
                "date_et": day,
                "season": int(r["season_year"]),
                "season_type": r["season_type"],
                "phase": phase_of(day, r["season_type"]),
                "neutral": BUBBLE[0] <= day <= BUBBLE[1] or day in CUP_DATES,
                "home": r["home_team"],
                "away": r["away_team"],
                "home_id": str(r["home_team_id"]),
                "away_id": str(r["away_team_id"]),
                "home_score": hs,
                "away_score": aw,
                "margin": hs - aw,
                "total": hs + aw,
            }
    return games


def _add_overtime(games: dict[str, dict[str, Any]]) -> None:
    for r in _lines(TEAM_BOX):
        game = games.get(str(r["event_id"]))
        quarters = r.get("linescores") or []
        if game is not None and len(quarters) >= 4:
            game["n_ot"] = len(quarters) - 4


def _add_schedule(games: dict[str, dict[str, Any]]) -> None:
    """Rest from the schedule alone; a game date is public long before tip."""
    played: dict[str, list[date]] = defaultdict(list)
    for game in sorted(games.values(), key=lambda g: g["tip_ts"]):
        today = date.fromisoformat(game["date_et"])
        for side in ("home", "away"):
            days = [d for d in played[game[f"{side}_id"]] if (today - d).days <= 10]
            game[f"rest_{side}"] = min((today - d).days for d in days) if days else 10
            game[f"b2b_{side}"] = float(any((today - d).days == 1 for d in days))
            game[f"three_in_four_{side}"] = float(sum((today - d).days <= 3 for d in days) >= 2)
        for side in ("home", "away"):
            played[game[f"{side}_id"]].append(today)
        game["altitude"] = float(
            game["home"] in HIGH_ALTITUDE and game["away"] not in HIGH_ALTITUDE and not game["neutral"]
        )


def _movement_at(items: list[dict[str, Any]], cutoff: float, kind: str) -> dict[str, float]:
    """Newest stamped sportsbook line at or before `cutoff`. An entry without a corrected stamp or
    without both prices is skipped, never guessed. The archive lists entries oldest first, so of two
    with the same stamp the later one in the list is the newer."""
    best: dict[str, float] = {}
    low, high = ("away_implied", "home_implied") if kind == "margin" else ("under_implied", "over_implied")
    sigma = ANCHOR_SIGMA_SPREAD if kind == "margin" else ANCHOR_SIGMA_TOTAL
    for item in items:
        stamp = item.get("line_date_utc")
        if not stamp:
            continue
        at = parse(stamp).timestamp()
        if at > cutoff or (best and at < best["at"]):
            continue
        line, p_low, p_high = _num(item.get("line")), _num(item.get(low)), _num(item.get(high))
        if not math.isfinite(line) or not (0 < p_low < 1 and 0 < p_high < 1):
            continue
        if (kind == "margin" and abs(line) > 40) or (kind == "total" and not 120 < line < 300):
            continue
        p = p_low / (p_low + p_high)
        best = {"at": at, "line": line, "p_low": p, "centre": anchor_mean(line, p, sigma)}
    return best


def _add_archive_lines(games: dict[str, dict[str, Any]]) -> None:
    for r in _lines(ESPN_LINES):
        game = games.get(str(r["event_id"]))
        if game is None or r["home_team"].split()[-1] != game["home"].split()[-1]:
            continue
        cutoff = game["tip_ts"] - LEAD_SECONDS
        for kind, key in (("margin", "tr_spread_movement"), ("total", "tr_total_movement")):
            found = _movement_at(r.get(key) or [], cutoff, kind)
            if found:
                game[f"book_{kind}"] = found["centre"]
                game[f"book_{kind}_line"] = found["line"]
                game[f"book_{kind}_p_low"] = found["p_low"]
                game[f"book_{kind}_age_min"] = (cutoff - found["at"]) / 60
        s = r.get("selected") or {}
        game["open_margin"] = -_num(s.get("open_home_spread_books"))
        game["open_total"] = _num(s.get("open_total_books"))
        game["open_p_home"] = _num(s.get("open_ml_devig_home_books"))
        if parse(r["fetched_at_utc"]).timestamp() >= game["tip_ts"] + CLOSE_MIN_AGE_SECONDS:
            game["close_margin"] = -_num(s.get("close_home_spread"))
            game["close_total"] = _num(s.get("close_total"))
            game["close_p_home"] = _num(s.get("close_ml_devig_home"))


def _add_kaggle_lines(games: dict[str, dict[str, Any]]) -> None:
    """Closing lines for the seasons before the ESPN archive starts; used for result shape only."""
    for r in _lines(KAGGLE):
        game = games.get(str(r["event_id"]))
        if game is None or r.get("date_et") != game["date_et"]:
            continue
        for name, value in (
            ("close_margin", -_num(r.get("home_spread"))),
            ("close_total", _num(r.get("total_line"))),
            ("close_p_home", _num(r.get("ml_devig_prob_home"))),
        ):
            if not math.isfinite(game.get(name, math.nan)):
                game[name] = value


def _add_captures(games: dict[str, dict[str, Any]]) -> None:
    """Our own pre-tip sportsbook captures (from 2026-11-21): a stamped 60-minute line, kept as a
    cross-check, and the last pre-tip one, which stands in for the close the archive lacks."""
    from model_prediction.nba_v10_g2 import load_consensus_captures

    files = [p for p in sorted(CAPTURE_ROOT.glob("*/espn_odds.jsonl")) if p.parent.name <= "2026-12-03"]
    captures, _ = load_consensus_captures(files)
    for event_id, game in games.items():
        for kind, market, sigma in (
            ("margin", "spread", ANCHOR_SIGMA_SPREAD),
            ("total", "total", ANCHOR_SIGMA_TOTAL),
        ):
            seen = sorted(
                (
                    c
                    for c in captures.get((event_id, market), [])
                    if c.observed_at_utc.timestamp() < game["tip_ts"]
                ),
                key=lambda c: c.observed_at_utc,
            )
            if not seen:
                continue
            if not math.isfinite(game.get(f"close_{kind}", math.nan)):
                game[f"close_{kind}"] = anchor_mean(seen[-1].line, seen[-1].p_low, sigma)
            known = [c for c in seen if c.observed_at_utc.timestamp() <= game["tip_ts"] - LEAD_SECONDS]
            if known:
                game[f"capture_{kind}"] = anchor_mean(known[-1].line, known[-1].p_low, sigma)
                game[f"capture_{kind}_age_min"] = (
                    game["tip_ts"] - LEAD_SECONDS - known[-1].observed_at_utc.timestamp()
                ) / 60


def _add_player_layer(games: dict[str, dict[str, Any]], inputs: dict[str, dict[str, Any]]) -> None:
    """Player and injury forecasts already computed at tip minus 60 minutes by the champions' own
    builders. The cache (2018-19 on) is the version the champions read. Totals start there in 2021-22,
    so earlier seasons take the total from the same layer's older feature file, without injuries."""
    with CACHE.open("rb") as handle:
        rows = pickle.load(handle)["rows"]
    for r in rows:
        game = games.get(str(r["event_id"]))
        if game is None:
            continue
        pure = r["pure"]
        game["player_usable"] = float(pure["player_usable"])
        game["injury_covered"] = float(pure["inj_covered"])
        game["player_margin"] = float(r["v10_avail_m"])
        game["player_margin_no_injury"] = float(r["v10_exavail_m"])
        # Raw strength gaps in points: no home edge, rest or altitude inside.
        game["gap_no_injury"] = float(pure["m_exavail"])
        game["gap_injury_v10"] = float(pure["m_v10"]) - float(pure["m_exavail"])
        game["gap_injury_c9"] = float(pure["m_c9"]) - float(pure["m_exavail"])
        totals = r.get("tot_pure")
        if totals:
            # The cache's inj_delta is (iso180 with injuries) - (v10 without), so it mixes rating settings
            # with injuries. It is only used here to recover the v10 total without injuries.
            no_injury = _num(totals["iso180_avail"]) - _num(totals["feats"].get("inj_delta"))
            game["player_total"] = _num(totals["v10_avail"])
            game["player_total_no_injury"] = no_injury
            game["player_total_injury"] = game["player_total"] - no_injury
            game["champion_total_mean"] = sum(w * _num(totals[k]) for k, w in STUDY_CHAMPION_TOTAL.items())
        inputs[str(r["event_id"])] = {
            "pure": pure,
            "deep": r.get("deep") or {},
            "ref": r.get("ref") or {},
            "tot_pure": totals or {},
        }
    artifact = json.loads(PLAYER_ARTIFACT.read_text(encoding="utf-8"))
    coefs = nba_player_v10.PlayerV10Coefficients.from_dict(artifact["coefficients"]["exavail"])
    for r in _lines(FEATURES):
        game = games.get(str(r["event_id"]))
        if game is not None:
            margin, total = nba_player_v10.predict(r, coefs)
            game["old_player_margin_no_injury"] = _num(margin)
            game["old_player_total_no_injury"] = _num(total)


def code_hash() -> str:
    digest = hashlib.sha256()
    for path in sorted(HERE.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _log_final_use(reason: str, rows: int) -> None:
    entry = {
        "at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "reason": reason,
        "rows_from_2025_11_03": rows,
        "plan_sha256": hashlib.sha256(PLAN.read_bytes()).hexdigest(),
        "code_sha256": code_hash(),
    }
    with READ_LOG.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry) + "\n")


def load_polymarket_quotes() -> dict[str, dict[str, Any]]:
    """Stamped 60-minute Polymarket quotes per game, written by `prices_t60.py`."""
    return {str(r["event_id"]): r for r in _lines(PM_TABLE)} if PM_TABLE.exists() else {}


def load_games(
    *, final: bool = False, reason: str | None = None
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """(games sorted by tip, cached model inputs by event id). Rows from 2025-11-03 on are only
    returned when `final=True` with a reason, and that is logged."""
    if final and not reason:
        raise ValueError("the final window needs a stated reason")
    games = _games()
    inputs: dict[str, dict[str, Any]] = {}
    _add_overtime(games)
    _add_schedule(games)
    _add_archive_lines(games)
    _add_kaggle_lines(games)
    _add_captures(games)
    _add_player_layer(games, inputs)
    frame = pd.DataFrame(list(games.values())).sort_values(["tip_ts", "event_id"], ignore_index=True)
    if frame["tip_ts"].max() >= SEAL_UTC.timestamp():
        raise AssertionError("a sealed game reached the table")
    late = frame["date_et"] >= FINAL_FROM_ET
    if final:
        _log_final_use(str(reason), int(late.sum()))
    else:
        frame = frame[~late].reset_index(drop=True)
        kept = set(frame["event_id"])
        inputs = {k: v for k, v in inputs.items() if k in kept}
    return frame, inputs


def load_training() -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """`load_games()` without the final window, from a scratch pickle when nothing it reads has changed."""
    sources = (SCOREBOARD, STORE, TEAM_BOX, ESPN_LINES, KAGGLE, FEATURES, CACHE, PLAYER_ARTIFACT)
    digest = hashlib.sha256(Path(__file__).read_bytes())
    for path in sources:
        stat = path.stat()
        digest.update(f"{path}|{stat.st_size}|{stat.st_mtime_ns}".encode())
    path = SCRATCH / f"training_{digest.hexdigest()[:16]}.pkl"
    SCRATCH.mkdir(parents=True, exist_ok=True)
    # One rebuild at a time: the live game store changes hourly, and several scripts rebuilding at once
    # would each load the large input cache.
    with (SCRATCH / "training.lock").open("a+b") as lock:
        while not path.exists():
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                time.sleep(1.0)
                continue
            try:
                if not path.exists():
                    partial = path.with_suffix(f".{os.getpid()}.tmp")
                    with partial.open("wb") as handle:
                        pickle.dump(load_games(), handle, protocol=5)
                    partial.replace(path)
            finally:
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
    with path.open("rb") as handle:
        frame, inputs = pickle.load(handle)
    if frame["date_et"].max() >= FINAL_FROM_ET:
        raise AssertionError("the training cache holds a final-window game")
    return frame, inputs


def final_window_counts(reason: str) -> pd.DataFrame:
    """Games per month of the final window that have each input. Scores are dropped before anything is
    counted, so this shows coverage and never a result. The call is still logged."""
    frame, _ = load_games(final=True, reason=f"counts only, no scores: {reason}")
    frame = frame.drop(columns=["home_score", "away_score", "margin", "total", "n_ot"], errors="ignore")
    frame = frame[frame["date_et"] >= FINAL_FROM_ET]
    quotes = load_polymarket_quotes()
    flags = pd.DataFrame({"month": frame["date_et"].str[:7], "games": 1})
    for market in ("ml", "spread", "total"):
        flags[f"pm_{market}"] = [bool(quotes.get(e, {}).get(market)) for e in frame["event_id"]]
    for column in (
        "close_margin",
        "close_total",
        "close_p_home",
        "open_margin",
        "open_total",
        "capture_margin",
        "capture_total",
        "player_margin",
        "player_total",
        "champion_total_mean",
        "injury_covered",
        "neutral",
    ):
        values = frame[column].astype(float)
        flags[column] = values.eq(1) if column in ("injury_covered", "neutral") else np.isfinite(values)
    flags["playoffs"] = frame["phase"].eq("playoffs")
    out = flags.groupby("month").sum()
    return pd.concat([out, out.sum().to_frame("all").T]).astype(int)


def coverage(frame: pd.DataFrame) -> pd.DataFrame:
    """Share of games with each input, by season. Counts only, no result is used."""
    columns = [
        c
        for c in frame.columns
        if c.startswith(
            ("book_", "close_", "open_", "capture_", "player_", "old_player", "champion_", "n_ot")
        )
        and not c.endswith(("_line", "_p_low", "_age_min"))
    ]
    out = frame.groupby("season")[columns].agg(lambda s: int(np.isfinite(s.astype(float)).sum()))
    out.insert(0, "games", frame.groupby("season").size())
    return out


if __name__ == "__main__":
    table, cached = load_training()
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(table["date_et"].min(), table["date_et"].max(), len(table), len(cached))
        print(coverage(table).T.to_string())
