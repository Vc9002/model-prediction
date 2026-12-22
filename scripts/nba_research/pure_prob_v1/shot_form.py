"""Shot-luck-adjusted pregame team form for nba-pure-v1 candidate C4 (see DESIGN.md).

Two-point makes, shot volume, free-throw trips, offensive rebounds and turnovers count as they
happened. Three-point and free-throw makes are replaced by what each shooter's own rate from earlier
days predicts, shrunk to the league rate. Opponents' threes are replaced the same way, with the
shooters who took them. Offence, defence and pace are decayed ridge ratings (opponent and home court
adjusted) of those points per 100 possessions; the ``raw_`` columns are the same ratings on the
actual score.

Every rating, shooter rate and league rate used for a game comes from games of earlier ET days.

``build_form(through)`` is the interface. ``python shot_form.py`` prints coverage, the source parity
check, the settings grid and the 2022-23 to 2024-25 comparison. ``--fetch`` first downloads box
scores missing from every local source into data/research/nba_pure_v1/box_fetch/.

Columns per side (``_home``/``_away``), for prefix ``adj`` and ``raw``: ``<p>_off`` and ``<p>_def``
(points per 100 possessions scored and allowed against an average team on a neutral floor),
``<p>_pace`` (possessions per 48 against an average team). Per game: ``<p>_lg_off``, ``<p>_lg_pace``
and ``<p>_hca`` (points per 100 added to the home offence and taken from the away offence). So the
home side's expected points per 100 is ``off_home + def_away - lg_off + hca``.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from model_prediction.data_sources.nba_backfill_box import parse_player_rows

ROOT = Path(__file__).resolve().parents[3]
V10 = ROOT / "data" / "research" / "nba_v10"
PLAYER_BOX = V10 / "games" / "player_box.jsonl"
BOX_GAMES = V10 / "player" / "box_games.jsonl"
CAPTURES = ROOT / "data" / "availability" / "nba" / "espn_boxscores"
SCHEDULE = ROOT / "data" / "historical" / "nba_games_all.jsonl"
OUT = ROOT / "data" / "research" / "nba_pure_v1"
FETCHED = OUT / "box_fetch"
CACHE = OUT / "shot_capture_cache.jsonl"
SETTINGS = OUT / "shot_settings.json"

ET = ZoneInfo("America/New_York")
TEAMS = {str(i): i - 1 for i in range(1, 31)}
SEASON_TYPES = {2: "regular-season", 3: "post-season", 5: "play-in-season"}
BUBBLE = ("2020-07-30", "2020-10-11")  # box_games carries no neutral flag

LEAGUE_HALF_LIFE = 180.0  # days; the league three rate drifts slowly
LEAGUE_PRIOR = {"three": (355.0, 1000.0), "ft": (770.0, 1000.0)}  # makes, attempts before any game
SHRINKS = ((100.0, 20.0), (300.0, 50.0), (1000.0, 100.0))  # pseudo-attempts (three, free throw)
HALF_LIVES = (45.0, 90.0, 180.0)  # days
RIDGES = (4.0, 12.0)  # pseudo team-games pulling each team rating to average
DEFAULT = (300.0, 50.0, 90.0, 12.0)  # only for seasons with no earlier fitting season
FIT_SEASONS = range(2018, 2026)  # ending years: 2017-18 .. 2024-25
EVAL_SEASONS = (2023, 2024, 2025)
NO_SCORING_FROM = "2025-11-03"  # DESIGN.md: no accuracy is printed from here on

PREFIXES = ("adj", "raw")
SIDE_COLS = ("off", "def", "pace")
GAME_COLS = ("lg_off", "lg_pace", "hca")
COLUMNS = ["event_id", "date_et", "season"] + [
    name
    for p in PREFIXES
    for name in [f"{p}_{c}_{s}" for c in SIDE_COLS for s in ("home", "away")]
    + [f"{p}_{c}" for c in GAME_COLS]
]


@dataclass(frozen=True)
class TeamBox:
    fga: float
    fg2m: float
    fta: float
    oreb: float
    tov: float
    shooters: tuple[tuple[str, float, float, float, float], ...]  # id, 3PA, 3PM, FTA, FTM

    @property
    def possessions(self) -> float:
        return self.fga - self.oreb + self.tov + 0.44 * self.fta


@dataclass(frozen=True)
class Game:
    event_id: str
    date_et: str
    season: int
    home_id: str
    away_id: str
    neutral: bool
    home_score: float | None = None
    away_score: float | None = None
    minutes: float = 48.0
    home: TeamBox | None = None
    away: TeamBox | None = None


@dataclass(frozen=True)
class Settings:
    shrink_three: float
    shrink_ft: float
    half_life: float
    ridge: float


def shrunk_rate(made: float, attempts: float, league: float, k: float) -> float:
    return (made + k * league) / (attempts + k)


def _team_box(rows: Sequence[Mapping[str, Any]]) -> TeamBox | None:
    def total(key: str) -> float:
        return float(sum(r[key] or 0.0 for r in rows))

    if total("fga") <= 0:  # some ESPN boxes are all zeros
        return None
    shooters = tuple(
        (str(r["player_id"]), float(r["fg3a"]), float(r["fg3m"]), float(r["fta"]), float(r["ftm"]))
        for r in rows
        if r["fg3a"] or r["fta"]
    )
    return TeamBox(
        total("fga"), total("fgm") - total("fg3m"), total("fta"), total("oreb"), total("turnovers"), shooters
    )


def _game_minutes(rows: Sequence[Mapping[str, Any]]) -> float:
    """48 plus five per overtime, from player minutes (rounded, so the sum is approximate)."""
    per_team = sum(float(r["minutes"] or 0.0) for r in rows) / 2 / 5
    return 48.0 + 5.0 * max(0, round((per_team - 48.0) / 5.0))


def et_date(stamp: str) -> str:
    return datetime.fromisoformat(stamp).astimezone(ET).date().isoformat()


def parse_capture(path: Path) -> dict[str, Any] | None:
    """Metadata and player rows of a completed NBA game from one ESPN summary file.

    Only ``header`` and ``boxscore`` are handed on: the files also hold betting blocks.
    """
    raw = json.loads(path.read_bytes())
    raw = raw.get("payload") or raw
    payload = {"header": raw.get("header") or {}, "boxscore": raw.get("boxscore") or {}}
    header = payload["header"]
    comp = (header.get("competitions") or [{}])[0]
    season = header.get("season") or {}
    if season.get("type") not in SEASON_TYPES or not (comp.get("status") or {}).get("type", {}).get(
        "completed"
    ):
        return None
    sides = {c.get("homeAway"): c for c in comp.get("competitors") or []}
    ids = {side: str((c.get("team") or {}).get("id")) for side, c in sides.items()}
    if ids.get("home") not in TEAMS or ids.get("away") not in TEAMS:
        return None
    keys = (
        "player_id",
        "home_away",
        "minutes",
        "fga",
        "fgm",
        "fg3a",
        "fg3m",
        "fta",
        "ftm",
        "oreb",
        "turnovers",
    )
    return {
        "event_id": path.stem,
        "date_et": et_date(comp["date"]),
        "season": int(season["year"]),
        "home_id": ids["home"],
        "away_id": ids["away"],
        "neutral": bool(comp.get("neutralSite")),
        "home_score": float(sides["home"]["score"]),
        "away_score": float(sides["away"]["score"]),
        "players": [{k: r[k] for k in keys} for r in parse_player_rows(payload, path.stem)],
    }


def _jsonl(path: Path) -> Iterable[dict[str, Any]]:
    if not path.is_file():
        return
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def load_captures() -> dict[str, dict[str, Any]]:
    """Parsed captures (shared folder, then our own fetches), cached on file size and mtime."""
    cache = {r["path"]: r for r in _jsonl(CACHE)}
    todo, keep = [], {}
    for folder in (FETCHED, CAPTURES):  # the shared capture wins over our fetch
        for path in sorted(folder.glob("*.json")):
            st = path.stat()
            key = [st.st_size, st.st_mtime_ns]
            hit = cache.get(str(path))
            if hit is not None and hit["key"] == key:
                keep[str(path)] = hit
            else:
                todo.append((path, key))
    if todo:
        OUT.mkdir(parents=True, exist_ok=True)
        # Appended as parsed (later lines win), so a stopped run keeps its work.
        with ProcessPoolExecutor(max_workers=2) as pool, CACHE.open("a", encoding="utf-8") as handle:
            parsed = pool.map(parse_capture, [p for p, _ in todo], chunksize=4)
            for (path, key), game in zip(todo, parsed, strict=True):
                keep[str(path)] = {"path": str(path), "key": key, "game": game}
                handle.write(json.dumps(keep[str(path)]) + "\n")
                handle.flush()
    ordered = sorted(keep.values(), key=lambda r: Path(r["path"]).parent == CAPTURES)
    return {r["game"]["event_id"]: r["game"] for r in ordered if r["game"]}


def _game(meta: Mapping[str, Any], players: Sequence[Mapping[str, Any]]) -> Game:
    home = _team_box([r for r in players if r["home_away"] == "home"])
    away = _team_box([r for r in players if r["home_away"] == "away"])
    both = home is not None and away is not None
    return Game(
        event_id=meta["event_id"],
        date_et=meta["date_et"],
        season=meta["season"],
        home_id=meta["home_id"],
        away_id=meta["away_id"],
        neutral=meta["neutral"],
        home_score=meta["home_score"],
        away_score=meta["away_score"],
        minutes=_game_minutes(players) if both else 48.0,
        home=home if both else None,
        away=away if both else None,
    )


def load_games() -> list[Game]:
    """Every known game: research boxes to 2023-24, captures after, schedule rows without a box."""
    meta = {
        r["event_id"]: {
            "event_id": r["event_id"],
            "date_et": r["date"],
            "season": int(r["season_year"]),
            "home_id": r["home_id"],
            "away_id": r["away_id"],
            "neutral": BUBBLE[0] <= r["date"] <= BUBBLE[1],
            "home_score": r["home_score"],
            "away_score": r["away_score"],
        }
        for r in _jsonl(BOX_GAMES)
    }
    players: dict[str, list[dict[str, Any]]] = {}
    for r in _jsonl(PLAYER_BOX):
        players.setdefault(r["event_id"], []).append(r)
    games = {e: _game(m, players.get(e, [])) for e, m in meta.items() if m["home_id"] in TEAMS}
    for eid, cap in load_captures().items():
        if eid not in games or games[eid].home is None:
            games[eid] = _game(cap, cap["players"])
    schedule = list(_jsonl(SCHEDULE))
    # Some rows (late 2025-26 among them) carry team names only.
    ids = {
        r.get(f"{side}_team"): str(r[f"{side}_team_id"])
        for r in schedule
        for side in ("home", "away")
        if str(r.get(f"{side}_team_id")) in TEAMS
    }
    for r in schedule:
        eid = str(r.get("event_id"))
        home, away = (
            str(r.get(f"{side}_team_id") or ids.get(r.get(f"{side}_team"))) for side in ("home", "away")
        )
        if eid in games or r.get("season_type") == "preseason" or home not in TEAMS or away not in TEAMS:
            continue
        day = et_date(r["event_start_utc"])
        year = r.get("season_year") or int(day[:4]) + (int(day[5:7]) >= 8)
        games[eid] = Game(eid, day, int(year), home, away, False)
    return sorted(games.values(), key=lambda g: (g.date_et, g.event_id))


class _Ridge:
    """Exponentially decayed ridge regression kept as its normal equations."""

    def __init__(self, size: int, free: int, ridge: float) -> None:
        self.xtx = np.zeros((size, size))
        self.xty = np.zeros(size)
        self.penalty = np.diag([1e-6] * free + [ridge] * (size - free))

    def decay(self, factor: float) -> None:
        self.xtx *= factor
        self.xty *= factor

    def add(self, columns: Sequence[int], values: Sequence[float], y: float) -> None:
        x = np.asarray(values)
        self.xtx[np.ix_(columns, columns)] += np.outer(x, x)
        self.xty[list(columns)] += x * y

    def solve(self) -> np.ndarray:
        return np.linalg.solve(self.xtx + self.penalty, self.xty)


class _Rates:
    """Shooter career totals and decayed league totals, both fed one finished day at a time."""

    def __init__(self) -> None:
        self.players: dict[str, list[float]] = {}
        self.league = {k: list(v) for k, v in LEAGUE_PRIOR.items()}

    def decay(self, factor: float) -> None:
        for totals in self.league.values():
            totals[0] *= factor
            totals[1] *= factor

    def expected_points(self, box: TeamBox, k_three: float, k_ft: float) -> float:
        lg3 = self.league["three"][0] / self.league["three"][1]
        lgf = self.league["ft"][0] / self.league["ft"][1]
        points = 2.0 * box.fg2m
        for pid, a3, _, fta, _ in box.shooters:
            m3_, a3_, mf_, af_ = self.players.get(pid, (0.0, 0.0, 0.0, 0.0))
            points += 3.0 * a3 * shrunk_rate(m3_, a3_, lg3, k_three)
            points += fta * shrunk_rate(mf_, af_, lgf, k_ft)
        return points

    def add(self, box: TeamBox) -> None:
        for pid, a3, m3, fta, ftm in box.shooters:
            totals = self.players.setdefault(pid, [0.0, 0.0, 0.0, 0.0])
            for i, v in enumerate((m3, a3, ftm, fta)):
                totals[i] += v
            for key, made, att in (("three", m3, a3), ("ft", ftm, fta)):
                self.league[key][0] += made
                self.league[key][1] += att


def compute_form(games: Sequence[Game], settings: Settings) -> pd.DataFrame:
    """One row per game, from the state left by all games of earlier days."""
    n = len(TEAMS)
    off = {p: _Ridge(2 + 2 * n, 2, settings.ridge) for p in PREFIXES}
    pace = _Ridge(1 + n, 1, settings.ridge)
    rates = _Rates()
    days: dict[str, list[Game]] = {}
    for g in games:
        days.setdefault(g.date_et, []).append(g)
    rows, last, seen = [], None, False
    for day in sorted(days):
        today = date.fromisoformat(day)
        if last is not None:
            gap = (today - last).days
            for model in (*off.values(), pace):
                model.decay(0.5 ** (gap / settings.half_life))
            rates.decay(0.5 ** (gap / LEAGUE_HALF_LIFE))
        last = today
        coef = {p: off[p].solve() for p in PREFIXES}
        pc = pace.solve()
        for g in days[day]:
            row: dict[str, Any] = {"event_id": g.event_id, "date_et": day, "season": g.season}
            h, a = TEAMS[g.home_id], TEAMS[g.away_id]
            for p in PREFIXES:
                c = coef[p]
                for side, t in (("home", h), ("away", a)):
                    row[f"{p}_off_{side}"] = c[0] + c[2 + t] if seen else np.nan
                    row[f"{p}_def_{side}"] = c[0] + c[2 + n + t] if seen else np.nan
                    row[f"{p}_pace_{side}"] = pc[0] + pc[1 + t] if seen else np.nan
                row[f"{p}_lg_off"] = c[0] if seen else np.nan
                row[f"{p}_lg_pace"] = pc[0] if seen else np.nan
                row[f"{p}_hca"] = c[1] if seen else np.nan
            rows.append(row)
        # Price the whole day with the rates as they stood before it, then learn from it.
        played = [g for g in days[day] if g.home is not None and g.away is not None]
        for g in played:
            poss = 0.5 * (g.home.possessions + g.away.possessions)
            h, a = TEAMS[g.home_id], TEAMS[g.away_id]
            sign = 0.0 if g.neutral else 1.0
            for box, score, t, opp, s in (
                (g.home, g.home_score, h, a, sign),
                (g.away, g.away_score, a, h, -sign),
            ):
                adj = rates.expected_points(box, settings.shrink_three, settings.shrink_ft)
                for p, points in (("adj", adj), ("raw", score)):
                    off[p].add((0, 1, 2 + t, 2 + n + opp), (1.0, s, 1.0, 1.0), 100.0 * points / poss)
            pace.add((0, 1 + h, 1 + a), (1.0, 1.0, 1.0), poss * 48.0 / g.minutes)
            seen = True
        for g in played:
            rates.add(g.home)
            rates.add(g.away)
    return pd.DataFrame(rows, columns=COLUMNS)


def expected(form: pd.DataFrame, p: str) -> dict[str, np.ndarray]:
    """Expected points per 100 by side, game pace, margin and total (neutral flag already in hca)."""
    sign = np.where(form["neutral"], 0.0, 1.0)
    pace = form[f"{p}_pace_home"] + form[f"{p}_pace_away"] - form[f"{p}_lg_pace"]
    ppp = {
        "home": form[f"{p}_off_home"] + form[f"{p}_def_away"] - form[f"{p}_lg_off"] + sign * form[f"{p}_hca"],
        "away": form[f"{p}_off_away"] + form[f"{p}_def_home"] - form[f"{p}_lg_off"] - sign * form[f"{p}_hca"],
    }
    return {
        "ppp_home": ppp["home"].to_numpy(),
        "ppp_away": ppp["away"].to_numpy(),
        "margin": ((ppp["home"] - ppp["away"]) * pace / 100.0).to_numpy(),
        "total": ((ppp["home"] + ppp["away"]) * pace / 100.0).to_numpy(),
    }


def _actuals(games: Sequence[Game]) -> pd.DataFrame:
    rows = []
    for g in games:
        if g.home is None or g.away is None or g.date_et >= NO_SCORING_FROM:
            continue
        poss = 0.5 * (g.home.possessions + g.away.possessions)
        rows.append(
            {
                "event_id": g.event_id,
                "neutral": g.neutral,
                "y_ppp_home": 100.0 * g.home_score / poss,
                "y_ppp_away": 100.0 * g.away_score / poss,
                "y_margin": g.home_score - g.away_score,
                "y_total": g.home_score + g.away_score,
            }
        )
    return pd.DataFrame(rows)


def scored_form(games: Sequence[Game], settings: Settings) -> pd.DataFrame:
    """Form joined to results, for tuning and evaluation. Nothing from NO_SCORING_FROM on."""
    past = [g for g in games if g.date_et < NO_SCORING_FROM]
    return compute_form(past, settings).merge(_actuals(past), on="event_id").dropna(subset=["adj_off_home"])


def grid() -> list[Settings]:
    return [Settings(k3, kf, hl, r) for k3, kf in SHRINKS for hl in HALF_LIVES for r in RIDGES]


def tune(games: Sequence[Game]) -> dict[str, Any]:
    """Squared next-game points-per-100 error by season for every setting, both variants."""
    past = [g for g in games if g.season <= max(FIT_SEASONS)]
    out: list[dict[str, Any]] = []
    for s in grid():
        form = scored_form(past, s)
        for p in PREFIXES:
            if p == "raw" and (s.shrink_three, s.shrink_ft) != SHRINKS[0]:
                continue  # raw makes do not depend on the shrink
            pred = expected(form, p)
            sq = (form["y_ppp_home"] - pred["ppp_home"]) ** 2 + (form["y_ppp_away"] - pred["ppp_away"]) ** 2
            by = sq.groupby(form["season"]).agg(["sum", "count"])
            out.append(
                {
                    "variant": p,
                    "settings": [s.shrink_three, s.shrink_ft, s.half_life, s.ridge],
                    "seasons": {int(k): [float(v["sum"]), int(2 * v["count"])] for k, v in by.iterrows()},
                }
            )
    return {"grid": out}


def chosen(tuning: Mapping[str, Any], variant: str, season: int) -> Settings:
    """Best setting on fitting seasons strictly before ``season``."""
    best, best_mse = Settings(*DEFAULT), math.inf
    for row in tuning["grid"]:
        if row["variant"] != variant:
            continue
        parts = [v for k, v in row["seasons"].items() if int(k) < season and int(k) in FIT_SEASONS]
        if not parts:
            continue
        mse = sum(p[0] for p in parts) / sum(p[1] for p in parts)
        if mse < best_mse:
            best, best_mse = Settings(*row["settings"]), mse
    return best


def select_form(games: Sequence[Game], tuning: Mapping[str, Any]) -> pd.DataFrame:
    """Each variant's columns under the setting chosen for that game's season."""
    cache: dict[Settings, pd.DataFrame] = {}
    seasons = sorted({g.season for g in games})
    parts = []
    for season in seasons:
        frame = None
        for p in PREFIXES:
            s = chosen(tuning, p, season)
            if s not in cache:
                cache[s] = compute_form(games, s)
            full = cache[s]
            own = full[full["season"] == season].reset_index(drop=True)
            if frame is None:
                frame = own.copy()
            else:
                cols = [c for c in COLUMNS if c.startswith(f"{p}_")]
                frame[cols] = own[cols]
        parts.append(frame)
    return pd.concat(parts).sort_values(["date_et", "event_id"]).reset_index(drop=True)


def load_tuning(games: Sequence[Game]) -> dict[str, Any]:
    key = [
        sum(g.home is not None and g.season <= max(FIT_SEASONS) for g in games),
        [list(map(list, SHRINKS)), list(HALF_LIVES), list(RIDGES), LEAGUE_HALF_LIFE],
    ]
    if SETTINGS.is_file():
        stored = json.loads(SETTINGS.read_text(encoding="utf-8"))
        if stored.get("key") == key:
            return stored
    tuning = json.loads(json.dumps({"key": key, **tune(games)}))
    OUT.mkdir(parents=True, exist_ok=True)
    SETTINGS.write_text(json.dumps(tuning), encoding="utf-8")
    return tuning


def build_form(through: str, games: pd.DataFrame | None = None) -> pd.DataFrame:
    """Pregame form for every game with ``date_et <= through``.

    ``games`` adds rows not yet in any local source (a live slate): columns ``event_id, date_et,
    season, home_id, away_id, neutral``. A game without a box score gets a row but teaches nothing,
    so ``stale_form`` should be checked before trusting a live row.
    """
    known = load_games()
    if games is not None:
        have = {g.event_id for g in known}
        known += [
            Game(
                str(r.event_id),
                str(r.date_et),
                int(r.season),
                str(r.home_id),
                str(r.away_id),
                bool(r.neutral),
            )
            for r in games.itertuples()
            if str(r.event_id) not in have
        ]
        known.sort(key=lambda g: (g.date_et, g.event_id))
    tuning = load_tuning(known)
    return select_form([g for g in known if g.date_et <= through], tuning)


def stale_form(games: Sequence[Game], team_id: str, before: str) -> list[str]:
    """Earlier-day games of this team, this season or the last, that have no usable box score."""
    season = int(before[:4]) + (int(before[5:7]) >= 8)
    return [
        g.event_id
        for g in games
        if g.date_et < before
        and g.season >= season - 1
        and g.home is None
        and team_id in (g.home_id, g.away_id)
    ]


def _fetch_missing(games: Sequence[Game], since_season: int) -> None:
    """Box score and header of finished games with no local box, into our own folder."""
    import httpx

    FETCHED.mkdir(parents=True, exist_ok=True)
    today = datetime.now(ET).date().isoformat()
    want = [g for g in games if g.home is None and since_season <= g.season and g.date_et < today]
    url = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary"
    failed = []
    with httpx.Client(timeout=30.0) as client:
        for g in want:
            try:
                payload = client.get(url, params={"event": g.event_id}).raise_for_status().json()
            except (httpx.HTTPError, ValueError) as exc:
                failed.append((g.event_id, type(exc).__name__))
                continue
            keep = {k: payload[k] for k in ("header", "boxscore") if k in payload}
            (FETCHED / f"{g.event_id}.json").write_text(
                json.dumps({"event_id": g.event_id, "payload": keep}), encoding="utf-8"
            )
    print(f"fetched {len(want) - len(failed)} of {len(want)} missing boxes; failed: {failed}")


def _coverage(games: Sequence[Game]) -> None:
    today = datetime.now(ET).date().isoformat()
    done = [g for g in games if g.date_et < today]
    table: dict[int, list[int]] = {}
    for g in done:
        row = table.setdefault(g.season, [0, 0])
        row[0] += 1
        row[1] += g.home is not None
    print("season  games  with box")
    for season, (n, k) in sorted(table.items()):
        print(f"{season}  {n:5d}  {k:5d}")
    recent = [g for g in done if g.date_et >= "2026-10-01"]
    missing = [(g.date_et, g.event_id, g.away_id, g.home_id) for g in recent if g.home is None]
    print(
        f"2026-10-01 on: {len(recent)} games, last {max((g.date_et for g in recent), default=None)}, "
        f"missing {len(missing)}: {missing}"
    )


def _parity() -> None:
    """3PA/3PM/FTM of player_box.jsonl against the captures on shared 2023-24 games."""
    caps = load_captures()
    season = {r["event_id"]: r["season_year"] for r in _jsonl(BOX_GAMES)}
    old: dict[tuple[str, str], tuple[float, ...]] = {}
    for r in _jsonl(PLAYER_BOX):
        if r["event_id"] in caps and season.get(r["event_id"]) == 2024:
            old[r["event_id"], r["player_id"]] = (r["fg3a"], r["fg3m"], r["ftm"])
    shared = {e for e, _ in old}
    new = {(e, r["player_id"]): (r["fg3a"], r["fg3m"], r["ftm"]) for e in shared for r in caps[e]["players"]}
    keys = set(old) | set(new)
    bad = sorted(k for k in keys if old.get(k) != new.get(k))
    print(
        f"parity 2023-24: {len(shared)} shared games, {len(keys)} player rows, {len(bad)} mismatches {bad[:5]}"
    )


def _evaluate(games: Sequence[Game], tuning: Mapping[str, Any]) -> None:
    past = [g for g in games if g.date_et < NO_SCORING_FROM and g.season <= max(EVAL_SEASONS)]
    form = select_form(past, tuning).merge(_actuals(past), on="event_id")
    form = form.dropna(subset=["adj_off_home", "raw_off_home"]).reset_index(drop=True)
    preds = {p: expected(form, p) for p in PREFIXES}
    errors: dict[tuple[str, str], np.ndarray] = {}
    for p in PREFIXES:
        for target in ("margin", "total"):
            fitted = np.full(len(form), np.nan)
            for season in EVAL_SEASONS:
                train = ((form["season"] >= FIT_SEASONS[1]) & (form["season"] < season)).to_numpy()
                test = (form["season"] == season).to_numpy()
                x = np.column_stack([np.ones(len(form)), preds[p][target]])
                beta = np.linalg.lstsq(x[train], form[f"y_{target}"].to_numpy()[train], rcond=None)[0]
                fitted[test] = x[test] @ beta
            errors[p, target] = form[f"y_{target}"].to_numpy() - fitted
    print("season    n   target  adj MAE  raw MAE  adj RMSE  raw RMSE  adj bias  raw bias")
    for label, seasons in [(str(s), (s,)) for s in EVAL_SEASONS] + [("all", EVAL_SEASONS)]:
        mask = form["season"].isin(seasons).to_numpy()
        for target in ("margin", "total"):
            a, r = errors["adj", target][mask], errors["raw", target][mask]
            print(
                f"{label:6s} {mask.sum():5d}  {target:6s}  {np.abs(a).mean():7.3f}  {np.abs(r).mean():7.3f}"
                f"  {np.sqrt((a**2).mean()):8.3f}  {np.sqrt((r**2).mean()):8.3f}"
                f"  {-a.mean():8.3f}  {-r.mean():8.3f}"
            )
    mask = form["season"].isin(EVAL_SEASONS).to_numpy()
    _, day = np.unique(form["date_et"].to_numpy()[mask], return_inverse=True)
    rng = np.random.default_rng(20261221)
    draws = rng.integers(0, day.max() + 1, size=(2000, day.max() + 1))
    count = np.bincount(day)
    for target in ("margin", "total"):
        for name, f in (("MAE", np.abs), ("MSE", np.square)):
            diff = f(errors["adj", target][mask]) - f(errors["raw", target][mask])
            sums = np.bincount(day, weights=diff)
            boot = sums[draws].sum(axis=1) / count[draws].sum(axis=1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            print(f"adj - raw {target} {name}: {diff.mean():+.4f} (95% day-block {lo:+.4f} to {hi:+.4f})")


def _print_grid(tuning: Mapping[str, Any]) -> None:
    print("variant  k3    kft  half-life  ridge  RMSE ppp/100, 2017-18..2024-25")
    for row in tuning["grid"]:
        parts = [v for k, v in row["seasons"].items() if int(k) in FIT_SEASONS]
        rmse = math.sqrt(sum(p[0] for p in parts) / sum(p[1] for p in parts))
        k3, kf, hl, ridge = row["settings"]
        shrink = f"{k3:5.0f} {kf:4.0f}" if row["variant"] == "adj" else "    -    -"
        print(f"{row['variant']:7s} {shrink} {hl:8.0f} {ridge:6.0f}  {rmse:.4f}")
    for season in (*FIT_SEASONS, 2026):
        picks = [chosen(tuning, p, season) for p in PREFIXES]
        print(
            f"season {season}: adj k3={picks[0].shrink_three:.0f} kft={picks[0].shrink_ft:.0f} "
            f"hl={picks[0].half_life:.0f} ridge={picks[0].ridge:.0f}; "
            f"raw hl={picks[1].half_life:.0f} ridge={picks[1].ridge:.0f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fetch", action="store_true", help="download boxes missing locally (2024-25 on)")
    args = parser.parse_args()
    games = load_games()
    if args.fetch:
        _fetch_missing(games, 2025)
        games = load_games()
    _coverage(games)
    _parity()
    tuning = load_tuning(games)
    _print_grid(tuning)
    _evaluate(games, tuning)


if __name__ == "__main__":
    main()
