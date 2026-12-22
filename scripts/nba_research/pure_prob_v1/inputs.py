"""Inputs for nba-pure-v1 (outputs/nba/pure_prob_v1/DESIGN.md): the only door data comes through.

Nothing here reads a line, a price or anything trained on one. Columns are limited to ``ALLOWED``.

Point in time. A game on ET date D uses results and box scores of games dated before D only, and the
official injury report published at or before tip minus 60 minutes (and at or before ``as_of``).
History and live slates go through the same walk and the same row builder; a slate simply never adds
day D to the state.

``injury_known`` true means ``S_*``/``U_*`` carry availability; false means they fell back to the
ex-availability values. NaN strengths mean the player layer declined (history short, box gap, thin
roster). ``three_in_four_*`` excludes back-to-backs, as in ``features/nba_player_ratings``.

The box prior and play-chance table come from the frozen ``nba-player-v10`` artifact (fitted on games
before 2025-11-03). Its ``coefficients`` (including the line-trained ``g1``) are never read.
"""

from __future__ import annotations

import copy
import gzip
import hashlib
import json
import math
import os
import pickle
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import pandas as pd

from model_prediction.features.nba_player_ratings import (
    DECISION_LEAD,
    HOLDOUT_START,
    BoxPrior,
    GameBox,
    InjuryReportIndex,
    MinutesModel,
    PlayerLayerState,
    RatingParams,
    by_date,
    game_features,
    game_from_row,
    parse_utc,
)
from model_prediction.nba_v10_forward import (
    EASTERN,
    _game_box,
    _schedule_after_holdout,
    summary_box_rows,
    team_minutes_ok,
)

ALLOWED: tuple[str, ...] = (
    "event_id", "season", "date_et", "tip_utc", "phase", "neutral", "home_id", "away_id", "home_team",
    "away_team", "home_score", "away_score", "S_home", "S_away", "U_home", "U_away", "S_home_exavail",
    "S_away_exavail", "U_home_exavail", "U_away_exavail", "injury_known", "report_published_utc",
    "eff_base", "pace_base", "poss_hat", "total_const", "b2b_home", "b2b_away", "three_in_four_home",
    "three_in_four_away", "altitude",
)  # fmt: skip

REPO = Path(__file__).resolve().parents[3]
DATA = REPO / "data"
RUNTIME = Path(os.environ.get("MODEL_PREDICTION_RUNTIME_ROOT") or "E:/model-prediction-runtime")
CACHE = RUNTIME / "research" / "nba_pure_v1" / "cache"
ARTIFACT = REPO / "config" / "models" / "research" / "nba-player-v10.json"
PLAYER = DATA / "research" / "nba_v10" / "player"
RAW_REPORTS = DATA / "research" / "nba_v10" / "injury_reports" / "rows"
BOX_CAPTURES = DATA / "availability" / "nba" / "espn_boxscores"
BOX_CACHE = RUNTIME / "research" / "nba_v10_forward" / "box_cache.jsonl"  # read only
LIVE_REPORTS = RUNTIME / "injury_reports" / "nba"  # read only

MODEL_START = "2017-10-01"  # first output season 2017-18; 2016-17 only warms the ratings up
LIVE_REPORTS_START = "2026-11-21"  # first ET game date of the live report store
GAME_TYPES = frozenset({"regular-season", "play-in-season", "post-season"})
HIGH_ALTITUDE = frozenset({"Denver Nuggets", "Utah Jazz"})
BUBBLE = ("2020-07-30", "2020-10-12")
CUP_DATES = frozenset(
    {"2023-12-07", "2023-12-09", "2024-12-14", "2024-12-17", "2025-12-13", "2025-12-16"}
)  # fallback where no capture carries ESPN's neutralSite flag
LATE_TIPS = frozenset({"401161490", "401161528", "401161530", "401161536"})  # feed tip is 12 h late
FINISH_LAG = timedelta(hours=4)  # a game's result is taken as known this long after its tip
RECENT_DAYS = 7
CACHE_VERSION = 1  # bump when the row builder changes


def check(frame: pd.DataFrame) -> pd.DataFrame:
    """Raise ValueError on any column outside ``ALLOWED``."""
    banned = [c for c in frame.columns if c not in ALLOWED]
    if banned:
        raise ValueError(f"columns outside the nba-pure-v1 allow-list: {banned}")
    return frame


# ------------------------------------------------------------------ games


def _jsonl(path: Path) -> Iterable[dict[str, Any]]:
    opener: Any = gzip.open if path.suffix == ".gz" else open
    try:
        with opener(path, "rt", encoding="utf-8") as handle:
            for raw in handle:
                try:
                    yield json.loads(raw)
                except json.JSONDecodeError:  # a live writer's half-written last line
                    continue
    except FileNotFoundError:
        return


def _capture_players(event_id: str, home: str, away: str) -> list[list[Any]] | None:
    try:
        payload = json.loads((BOX_CAPTURES / f"{event_id}.json").read_text(encoding="utf-8"))["payload"]
        rows = summary_box_rows(payload, home, away)
    except (OSError, ValueError, AttributeError, KeyError, TypeError, IndexError):
        return None
    return rows if rows and team_minutes_ok(rows) else None


@lru_cache(maxsize=1)
def _research_games() -> tuple[GameBox, ...]:
    return tuple(game_from_row(r) for r in _jsonl(PLAYER / "box_games.jsonl") if r["date"] < HOLDOUT_START)


def load_games(through: str | None = None) -> list[GameBox]:
    """Completed games with their boxes, ET date <= ``through``, in walk order."""
    games = [g for g in _research_games() if through is None or g.date <= through]
    if through is None or through >= HOLDOUT_START:
        before = "9999-12-31" if through is None else _shift(through, 1)
        cache = {str(r.get("event_id")): r.get("players") for r in _jsonl(BOX_CACHE)}  # later lines win
        for row in _schedule_after_holdout(DATA, before):
            players = cache.get(row["event_id"]) or _capture_players(
                row["event_id"], row["home_name"], row["away_name"]
            )
            games.append(_game_box(row, players))
    games.sort(key=lambda g: (g.date, g.start_utc, g.event_id))
    return games


def _shift(day: str, days: int) -> str:
    return (date.fromisoformat(day) + timedelta(days=days)).isoformat()


# ------------------------------------------------------------------ injury reports


def _aggregate(
    rows: Iterable[Mapping[str, Any]], time_key: str, *, clean_when_no_rows: bool
) -> list[dict[str, Any]]:
    """Report rows to ``InjuryReportIndex`` rows, as ``player_build_data.py injuries`` does."""
    reports: dict[str, dict[str, set[tuple[str, str]]]] = defaultdict(lambda: defaultdict(set))
    content: dict[tuple[str, str, str], list[list[str]] | None] = {}
    names: dict[str, str] = {}
    for r in rows:
        if not r.get("team_tricode") or not r.get("away_tricode"):
            continue
        gd, obs = str(r["game_date"]), str(r[time_key])
        names[r["team_tricode"]] = r["team"]
        reports[gd][obs].add((r["away_tricode"], r["home_tricode"]))
        key = (gd, obs, str(r["team"]))
        players = content.setdefault(key, [])
        if r["status"] == "NOT YET SUBMITTED":
            content[key] = None
        elif players is not None:
            players.append([str(r["player_name"]), str(r["status"])])
    if clean_when_no_rows:  # a listed team with no rows filed a clean roster (live_injury_index)
        for gd, by_obs in reports.items():
            for obs, matchups in by_obs.items():
                for tri in {t for pair in matchups for t in pair}:
                    if tri in names:
                        content.setdefault((gd, obs, names[tri]), [])
    teams: dict[str, dict[str, list[Any]]] = defaultdict(lambda: defaultdict(list))
    for (gd, obs, team), players in sorted(content.items(), key=lambda kv: (kv[0][0], parse_utc(kv[0][1]))):
        entry = None if players is None else sorted(players)
        history = teams[gd][team]
        if not history or history[-1][1] != entry:
            history.append([obs, entry])
    return [
        {
            "game_date": gd,
            "reports": [
                [obs, sorted(f"{names.get(a, a)}@{names.get(h, h)}" for a, h in m)]
                for obs, m in sorted(by_obs.items())
            ],
            "teams": dict(teams[gd]),
        }
        for gd, by_obs in sorted(reports.items())
    ]


_ROW_KEYS = (
    "game_date", "team", "team_tricode", "away_tricode", "home_tricode", "player_name", "status",
    "observed_at_utc", "published_at_utc",
)  # fmt: skip


def _cached(name: str, sources: Sequence[Path], build: Any) -> Any:
    """``build()``, reused while every source file keeps its size and mtime."""
    key = [CACHE_VERSION]
    for p in sources:
        st = p.stat() if p.exists() else None
        key.append((str(p), st.st_size if st else 0, st.st_mtime_ns if st else 0))
    path = CACHE / f"{name}.pkl"
    try:
        stored_key, value = pickle.loads(path.read_bytes())
        if stored_key == key:
            return value
    except (OSError, EOFError, ValueError, pickle.UnpicklingError):
        pass
    value = build()
    _write_atomic(path, pickle.dumps((key, value)))
    return value


def _raw_rows(path: Path) -> list[dict[str, Any]]:
    return [
        {k: r[k] for k in _ROW_KEYS if k in r}
        for r in _jsonl(path)
        if HOLDOUT_START <= r["game_date"] < LIVE_REPORTS_START
    ]


def _live_rows(day: Path) -> list[dict[str, Any]]:
    """One report-date folder of the live store: rows of each parsed report, first fetch of a file only.
    Selected by PUBLISH time: a report fetched late but published before the decision time was public
    at that time."""
    first: dict[str, str] = {}
    for r in _jsonl(day / "reports.jsonl"):
        if r.get("parse_error") or not r.get("published_at_utc") or not r.get("fetched_at_utc"):
            continue
        name, fetched = str(r["filename"]), str(r["fetched_at_utc"])
        first[name] = min(fetched, first.get(name, fetched))
    return [
        {k: r[k] for k in _ROW_KEYS if k in r}
        for r in _jsonl(day / "rows.jsonl")
        if first.get(str(r.get("report_filename"))) == str(r.get("fetched_at_utc"))
        and str(r.get("game_date")) >= LIVE_REPORTS_START
    ]


class Reports(InjuryReportIndex):
    """All official reports by team name; never looks past ``as_of``."""

    def __init__(self, rows: Iterable[Mapping[str, Any]], as_of: datetime | None = None) -> None:
        super().__init__(rows)
        self.as_of = as_of

    def cutoff(self, decision: datetime) -> datetime:
        return decision if self.as_of is None else min(decision, self.as_of)

    def team_report(self, game_date, away_name, home_name, team_name, decision_utc):
        return super().team_report(game_date, away_name, home_name, team_name, self.cutoff(decision_utc))

    def latest_published(self, game_date: str, decision: datetime) -> datetime | None:
        row = self._dates.get(game_date) or {"reports": []}
        cut = self.cutoff(decision)
        seen = [t for t in (parse_utc(obs) for obs, _ in row["reports"]) if t <= cut]
        return max(seen, default=None)


@lru_cache(maxsize=1)
def _report_rows() -> tuple[dict[str, Any], ...]:
    index = PLAYER / "injury_index.jsonl"
    months = [p for p in sorted(RAW_REPORTS.glob("*.jsonl.gz")) if p.name[:7] >= HOLDOUT_START[:7]]

    def settled() -> list[dict[str, Any]]:
        research = [r for r in _jsonl(index) if r["game_date"] < HOLDOUT_START]
        raw = [r for p in months for r in _raw_rows(p)]
        return research + _aggregate(raw, "observed_at_utc", clean_when_no_rows=False)

    live: list[dict[str, Any]] = []
    for day in sorted(p for p in LIVE_REPORTS.glob("*") if p.is_dir()):
        sources = [day / "reports.jsonl", day / "rows.jsonl"]
        live += _cached(f"live-{day.name}", sources, lambda d=day: _live_rows(d))
    rows = _cached("reports-settled", [index, *months], settled)
    return (*rows, *_aggregate(live, "published_at_utc", clean_when_no_rows=True))


def injury_reports(as_of: datetime | None = None) -> Reports:
    return Reports(_report_rows(), as_of)


# ------------------------------------------------------------------ venue and calendar


def neutral_flags(games: Sequence[GameBox]) -> dict[str, bool]:
    """ESPN's ``neutralSite`` from the box captures (parsed once per file), else the known dates."""
    path = CACHE / "neutral.json"
    try:
        seen: dict[str, bool] = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        seen = {}
    # A played game's venue never changes, so a cached event is not even stat'ed (slow disk).
    captured = {p.removesuffix(".json") for p in os.listdir(BOX_CAPTURES)} if BOX_CAPTURES.is_dir() else set()
    new = [g.event_id for g in games if g.event_id in captured and g.event_id not in seen]
    for i, event_id in enumerate(new, 1):
        try:
            payload = json.loads((BOX_CAPTURES / f"{event_id}.json").read_text(encoding="utf-8"))["payload"]
            seen[event_id] = bool(payload["header"]["competitions"][0].get("neutralSite"))
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            continue
        if i % 200 == 0 or i == len(new):
            _write_atomic(path, json.dumps(seen).encode())
    return {
        g.event_id: BUBBLE[0] <= g.date <= BUBBLE[1] or g.date in CUP_DATES or seen.get(g.event_id, False)
        for g in games
    }


def _write_atomic(path: Path, blob: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.{os.getpid()}.tmp")
    tmp.write_bytes(blob)
    os.replace(tmp, path)


def phase_of(day: str, season_type: str) -> str:
    if season_type in ("post-season", "play-in-season"):
        return "playoffs"
    month = int(day[5:7])
    return "early" if month >= 10 else "mid" if month <= 2 else "late"


def tip_of(game: GameBox) -> datetime:
    tip = parse_utc(game.start_utc)
    return tip - timedelta(hours=12) if game.event_id in LATE_TIPS else tip


# ------------------------------------------------------------------ the walk


def _artifact() -> dict[str, Any]:
    """Only the three rating pieces; the artifact's line-trained coefficients are never returned."""
    full = json.loads(ARTIFACT.read_text(encoding="utf-8"))
    return {k: full[k] for k in ("rating_params", "box_prior", "minutes_model")}


def _new_states() -> dict[str, PlayerLayerState]:
    art = _artifact()
    minutes = MinutesModel.from_dict(art["minutes_model"])
    states = {}
    for market in ("margin", "total"):
        spec = art["rating_params"][market]
        h, ridge = float(spec["half_life_days"]), float(spec["ridge"])
        params = RatingParams(
            h, (ridge if market == "margin" else math.inf,), (ridge if market == "total" else math.inf,)
        )
        prior = BoxPrior.from_dict(art["box_prior"][str(int(h))])
        states[market] = PlayerLayerState(params, prior, minutes)
    return states


def _row(
    states: Mapping[str, PlayerLayerState], game: GameBox, reports: Reports, neutral: bool, *, scores: bool
) -> tuple[dict[str, Any], dict[str, str | None]]:
    """One output row, plus why availability or the strengths are missing (None where they are not)."""
    tip = tip_of(game)
    shifted = game if game.event_id not in LATE_TIPS else _with_start(game, tip)
    margin = game_features(states["margin"], shifted, reports)
    total = game_features(states["total"], shifted, reports)
    ex = _strengths(margin, total, "exavail")
    avail = _strengths(margin, total, "avail")
    reason = None
    if "avail" not in margin["variants"]:
        reason = "NO_CALL_INJURY_REPORT_MISSING"
    elif margin["variants"]["avail"]["reason"] is not None:
        reason = margin["variants"]["avail"]["reason"]
    known = reason is None
    used = avail if known else ex
    published = reports.latest_published(game.date, tip - DECISION_LEAD) if known else None
    row = {
        "event_id": game.event_id,
        "season": game.season_year,
        "date_et": game.date,
        "tip_utc": pd.Timestamp(tip),
        "phase": phase_of(game.date, game.season_type),
        "neutral": neutral,
        "home_id": game.home_id,
        "away_id": game.away_id,
        "home_team": game.home_name,
        "away_team": game.away_name,
        "home_score": float(game.home_score) if scores else math.nan,
        "away_score": float(game.away_score) if scores else math.nan,
        **used,
        **{f"{k}_exavail": v for k, v in ex.items()},
        "injury_known": known,
        "report_published_utc": pd.Timestamp(published) if published else pd.NaT,
        "eff_base": margin["eff_base"],
        "pace_base": margin["pace_base"],
        "poss_hat": margin["poss_hat"],
        "total_const": total["total_const"],
        "b2b_home": margin["home_b2b"],
        "b2b_away": margin["away_b2b"],
        "three_in_four_home": margin["home_3in4"],
        "three_in_four_away": margin["away_3in4"],
        "altitude": game.home_name in HIGH_ALTITUDE and game.away_name not in HIGH_ALTITUDE and not neutral,
    }
    why = {
        "injury": reason,
        "strengths": margin["variants"]["exavail"]["reason"] or total["variants"]["exavail"]["reason"],
    }
    return row, why


def _with_start(game: GameBox, tip: datetime) -> GameBox:
    return replace(game, start_utc=tip.astimezone(UTC).isoformat())


def _strengths(margin: Mapping[str, Any], total: Mapping[str, Any], variant: str) -> dict[str, float]:
    m, t = margin["variants"].get(variant), total["variants"].get(variant)
    if m is None or t is None or m["reason"] is not None or t["reason"] is not None:
        return dict.fromkeys(("S_home", "S_away", "U_home", "U_away"), math.nan)
    return {"S_home": m["S_home"], "S_away": m["S_away"], "U_home": t["U_home"], "U_away": t["U_away"]}


def _is_output(game: GameBox) -> bool:
    return (
        game.date >= MODEL_START
        and game.season_type in GAME_TYPES
        and int(game.home_id) <= 30
        and int(game.away_id) <= 30
    )


def _frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=list(ALLOWED))
    frame["tip_utc"] = pd.to_datetime(frame["tip_utc"], utc=True)
    frame["report_published_utc"] = pd.to_datetime(frame["report_published_utc"], utc=True)
    return check(frame.sort_values(["tip_utc", "event_id"], ignore_index=True))


def _walk(games: Sequence[GameBox], reports: Reports, neutral: Mapping[str, bool]) -> pd.DataFrame:
    states = _new_states()
    rows = []
    for day, day_games in by_date(games):
        wanted = [g for g in day_games if _is_output(g)]
        for state in states.values():
            state.begin_day(day, solve=bool(wanted))
        rows += [_row(states, g, reports, neutral[g.event_id], scores=True)[0] for g in wanted]
        for state in states.values():
            state.add_games(day_games)
    return _frame(rows)


def build_history(through: str) -> pd.DataFrame:
    """One row per completed NBA game with ET date <= ``through``, sorted by tip (cached)."""
    games = load_games(through)
    reports = injury_reports()
    neutral = neutral_flags(games)
    digest = hashlib.sha256()
    digest.update(f"{CACHE_VERSION}|{json.dumps(_artifact(), sort_keys=True)}".encode())
    digest.update(pickle.dumps([repr(g) for g in games]))
    used_reports = [r for r in _report_rows() if r["game_date"] <= through]
    digest.update(json.dumps(used_reports, sort_keys=True).encode())
    digest.update(json.dumps(neutral, sort_keys=True).encode())
    path = CACHE / f"history-{digest.hexdigest()[:20]}.pkl"
    try:
        return check(pd.read_pickle(path))
    except (OSError, EOFError, pickle.UnpicklingError):
        frame = _walk(games, reports, neutral)
        _write_atomic(path, pickle.dumps(frame))
        return frame


# ------------------------------------------------------------------ a slate

_ESPN_SEASON_TYPES = {2: "regular-season", 3: "post-season", 5: "play-in-season"}


def espn_schedule(date_et: str) -> tuple[list[GameBox], dict[str, bool]]:
    """Unplayed games of one ET date from ESPN's scoreboard, and their neutral flags.

    Only identity, time, season and venue fields are read: the payload also carries odds and scores.
    """
    from model_prediction.data_sources.espn import ESPNClient

    games, neutral = [], {}
    for event in ESPNClient().scoreboard("NBA", date_et).get("events") or []:
        season = event.get("season") or {}
        comp = (event.get("competitions") or [{}])[0]
        sides = {c.get("homeAway"): c.get("team") or {} for c in comp.get("competitors") or []}
        home, away = sides.get("home") or {}, sides.get("away") or {}
        tip = parse_utc(str(event["date"]))
        if (
            season.get("type") not in _ESPN_SEASON_TYPES
            or tip.astimezone(EASTERN).date().isoformat() != date_et
        ):
            continue
        game = GameBox(
            str(event["id"]), date_et, tip.astimezone(UTC).isoformat(), int(season["year"]),
            _ESPN_SEASON_TYPES[season["type"]], str(home.get("id")), str(away.get("id")),
            str(home.get("displayName")), str(away.get("displayName")), 0, 0, None,
        )  # fmt: skip
        if _is_output(game):
            games.append(game)
            neutral[game.event_id] = bool(comp.get("neutralSite"))
    return games, neutral


def _unplayed(game: GameBox) -> GameBox:
    return replace(game, home_score=0, away_score=0, players=None)


def build_slate(
    date_et: str,
    as_of_utc: datetime,
    *,
    games: Sequence[GameBox] | None = None,
    schedule: Sequence[GameBox] | None = None,
    neutral: Mapping[str, bool] | None = None,
    reports: Reports | None = None,
) -> pd.DataFrame:
    """``build_history``'s columns, without scores, for the games of ``date_et``.

    Each game is rebuilt as it stood at ``min(tip - 60 min, as_of_utc)``: reports published by then,
    results and boxes of earlier ET dates only, whatever the sources hold by now. An ``as_of_utc``
    before those earlier games had finished raises.

    ``frame.attrs``: ``why`` {event_id: {"injury", "strengths"}} reason codes, ``results_through``.
    The keyword arguments replace the data sources (tests).
    """
    if as_of_utc.tzinfo is None:
        raise ValueError("as_of_utc must be timezone aware")
    past = load_games(_shift(date_et, -1)) if games is None else games
    past = [g for g in past if g.date < date_et]
    if past and as_of_utc < max(tip_of(g) for g in past) + FINISH_LAG:
        raise ValueError(f"as_of {as_of_utc.isoformat()} is before the earlier days' games had finished")
    if schedule is None:
        # The local score sources lag, so a recent date's game list comes from ESPN, not from them.
        recent = _shift(datetime.now(EASTERN).date().isoformat(), -RECENT_DAYS)
        day = [g for g in load_games(date_et) if g.date == date_et] if date_et < recent else []
        schedule = [g for g in day if _is_output(g)]
        if schedule:
            neutral = neutral_flags(schedule) if neutral is None else neutral
        else:
            schedule, found = espn_schedule(date_et)
            neutral = found if neutral is None else neutral
    neutral = neutral or {}
    reports = injury_reports() if reports is None else reports
    reports = _as_of(reports, as_of_utc)

    states = _new_states()
    for day, day_games in by_date(past):
        for state in states.values():
            state.begin_day(day, solve=False)
            state.add_games(day_games)
    for state in states.values():
        state.begin_day(date_et, solve=True)
    rows, why = [], {}
    for game in sorted(schedule, key=lambda g: (g.start_utc, g.event_id)):
        row, reasons = _row(states, _unplayed(game), reports, neutral.get(game.event_id, False), scores=False)
        rows.append(row)
        why[game.event_id] = reasons
    frame = _frame(rows)
    frame.attrs = {"why": why, "results_through": max((g.date for g in past), default=None)}
    return frame


def _as_of(reports: Reports, as_of: datetime) -> Reports:
    clamped = copy.copy(reports)
    clamped.as_of = as_of if reports.as_of is None else min(as_of, reports.as_of)
    return clamped
