"""Tries to get later information into an earlier forecast through the `nba-joint-v1` loader and price
code. Made-up records, plus read-only checks of the real training files. The one strict xfail at
the top is a known limit of the price collection that the report states."""

from __future__ import annotations

import json
import math
import random
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from model_prediction.features.nba_player_ratings import InjuryReportIndex
from scripts.nba_research.overhaul_261221 import data, fetch_intl_prices, leak_screen, lines, prices_t60
from scripts.nba_research.overhaul_261221.common import heavy_slot

T = datetime(2022, 1, 15, 23, 0, tzinfo=UTC)
HOME, AWAY = "Boston Celtics", "Miami Heat"


@pytest.fixture(scope="session")
def training() -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    with heavy_slot("leak-tests"):
        games, inputs = data.load_training()
    # No result may appear in a failing assert's output: some of these seasons are not for reading yet.
    return games.drop(columns=["home_score", "away_score", "margin", "total", "n_ot"]), inputs


@pytest.fixture(scope="session")
def quotes() -> dict[str, dict[str, Any]]:
    return data.load_polymarket_quotes()


def _stamp(at: datetime) -> str:
    return at.strftime("%Y-%m-%dT%H:%MZ")


def _entry(at: datetime | None, line: float = -4.0, **prices: float) -> dict[str, Any]:
    out = {"line": line, "home_implied": 0.52, "away_implied": 0.52}
    out |= {"over_implied": 0.52, "under_implied": 0.52} | prices
    return out | ({"line_date_utc": _stamp(at)} if at else {})


def _game(event_id: str, at: datetime, home: str = "1", away: str = "2") -> dict[str, Any]:
    return {
        "event_id": event_id,
        "tip_ts": at.timestamp(),
        "date_et": at.astimezone(data.ET).date().isoformat(),
        "home_id": home,
        "away_id": away,
        "home": HOME,
        "away": AWAY,
        "neutral": False,
    }


def _jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


# --- proven defects -------------------------------------------------------------------------------------


def test_no_team_plays_twice_on_one_date(training: tuple) -> None:
    """Four games of February 2020 carry a wrong morning time in the scoreboard (`data.LATE_TIPS`)."""
    games = training[0]
    played = Counter(
        (day, team)
        for side in ("home", "away")
        for day, team in zip(games["date_et"], games[f"{side}_id"], strict=True)
    )
    assert not [key for key, n in played.items() if n > 1]


def test_game_dates_agree_with_the_kaggle_file(training: tuple) -> None:
    ours = dict(zip(training[0]["event_id"], training[0]["date_et"], strict=True))
    with data.KAGGLE.open(encoding="utf-8") as handle:
        theirs = {str(r["event_id"]): r["date_et"] for r in map(json.loads, handle)}
    assert not sorted(e for e, day in theirs.items() if e in ours and ours[e] != day)


@pytest.mark.parametrize("kind,first,second", [("margin", -4.0, -4.5), ("total", 233.5, 234.0)])
def test_later_entry_wins_when_stamps_are_equal(kind: str, first: float, second: float) -> None:
    items = [_entry(T - timedelta(hours=1), first), _entry(T - timedelta(hours=1), second)]
    assert data._movement_at(items, T.timestamp(), kind)["line"] == second


def test_the_archive_lists_line_moves_oldest_first() -> None:
    """The reason the rule above is right: the order inside a list is the order in time."""
    lists = 0
    for row in data._lines(data.ESPN_LINES):
        for key in ("tr_spread_movement", "tr_total_movement"):
            stamps = [data.parse(i["line_date_utc"]) for i in row.get(key) or [] if i.get("line_date_utc")]
            assert stamps == sorted(stamps)
            lists += len(stamps) > 1
    assert lists > 17_000


def test_scoring_line_is_a_rung_inside_15_to_85() -> None:
    games = pd.DataFrame([{"event_id": "a"}])
    pm = {"a": {"spread": [[-8.5, 0.92, 30.0, None, 0]], "total": [], "ml": []}}
    assert lines.scoring_lines(games, pm)["x_src_margin"].iloc[0] == "none"
    pm["a"]["spread"].append([-2.5, 0.80, 30.0, None, 0])
    assert lines.scoring_lines(games, pm)["x_margin"].iloc[0] == -2.5


class _Feed:
    def __init__(self, lifetime_volume: float) -> None:
        self.volume, self.floors = lifetime_volume, []

    def event(self, game: dict) -> tuple[str, dict]:
        market = {"sportsMarketType": "moneyline", "outcomes": '["Celtics", "Heat"]', "conditionId": "c"}
        return "slug", {"markets": [market | {"volume": self.volume}]}

    def fills(self, conditions: list, oldest: int, newest: int, floor: float) -> tuple[list, bool]:
        self.floors.append(floor)
        return [], True


@pytest.mark.xfail(
    strict=True,
    reason="fetch_intl_prices.cash_floor sets the smallest fill kept from the market's lifetime volume, which "
    "includes trading after the decision time. Every fill kept is still a real earlier trade, and the prices were "
    "within 0.4 to 1.8 cents of one-minute mids (check_prices.py), so this is stated, not repaired",
)
def test_fill_filter_ignores_volume_traded_later() -> None:
    game = {"event_id": "a", "tip": T.isoformat(), "home": HOME, "away": AWAY}
    quiet, busy = _Feed(1.0e6), _Feed(2.0e7)
    fetch_intl_prices.collect(quiet, game)
    fetch_intl_prices.collect(busy, game)
    assert quiet.floors == busy.floors


# --- the final window stays closed ----------------------------------------------------------------------


def test_training_holds_no_final_window_game(training: tuple) -> None:
    games, inputs = training
    assert games["date_et"].max() < "2025-11-03"
    assert games["tip_ts"].max() < datetime(2026, 12, 4, tzinfo=UTC).timestamp()
    assert set(inputs) <= set(games["event_id"])


@pytest.mark.parametrize("reason", [None, ""])
def test_final_without_reason_raises_before_reading(
    reason: str | None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def _read() -> None:
        raise AssertionError("files were read")

    monkeypatch.setattr(data, "_games", _read)
    monkeypatch.setattr(data, "READ_LOG", tmp_path / "reads.jsonl")
    with pytest.raises(ValueError):
        data.load_games(final=True, reason=reason)
    assert not (tmp_path / "reads.jsonl").exists()


def test_sealed_tips_are_dropped_and_dates_are_eastern(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    base = {
        "status": "completed",
        "season_type": "regular-season",
        "competition_type": "STD",
        "season_year": 2027,
    }
    base |= {"home_team": HOME, "away_team": AWAY, "home_team_id": "1", "away_team_id": "2"}
    base |= {"home_score": 1, "away_score": 0}
    rows = [
        base | {"event_id": "late", "event_start_utc": "2026-12-04T00:00Z"},
        base | {"event_id": "after-midnight", "event_start_utc": "2026-01-10T03:30Z"},
    ]
    monkeypatch.setattr(data, "SCOREBOARD", _jsonl(tmp_path / "a.jsonl", rows))
    monkeypatch.setattr(data, "STORE", _jsonl(tmp_path / "b.jsonl", []))
    games = data._games()
    assert list(games) == ["after-midnight"]
    assert games["after-midnight"]["date_et"] == "2026-01-09"


# --- stamped sportsbook lines ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind,line", [("margin", -4.0), ("total", 220.0)])
def test_movement_ignores_later_unstamped_and_unpriced(kind: str, line: float) -> None:
    cutoff = T.timestamp()
    known = [_entry(T - timedelta(hours=5), line - 1), _entry(T - timedelta(hours=2), line)]
    want = data._movement_at(known, cutoff, kind)
    noise = [
        _entry(T + timedelta(minutes=1), line + 3),
        _entry(T + timedelta(days=2), line + 3),
        _entry(None, line + 3),
        _entry(T - timedelta(hours=1), line + 3, home_implied=None, over_implied=None),
        _entry(T - timedelta(hours=1), line + 3, away_implied=0.0, under_implied=1.0),
    ]
    rng = random.Random(1)
    for _ in range(20):
        mixed = known + noise
        rng.shuffle(mixed)
        assert data._movement_at(mixed, cutoff, kind) == want
    assert want["line"] == line
    assert data._movement_at(noise, cutoff, kind) == {}


def test_movement_entry_exactly_at_cutoff_counts() -> None:
    items = [_entry(T - timedelta(hours=2), -4.0), _entry(T, -6.0)]
    assert data._movement_at(items, T.timestamp(), "margin")["line"] == -6.0
    assert data._movement_at(items, T.timestamp() - 1, "margin")["line"] == -4.0


def test_archive_line_cutoff_is_an_hour_before_tip_and_missing_stamps_give_no_line(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    tip = T + timedelta(hours=1)
    movement = [_entry(T - timedelta(minutes=30), -4.0), _entry(T + timedelta(minutes=1), -9.0)]
    record = {"home_team": HOME, "fetched_at_utc": "2024-01-01T00:00:00+00:00", "selected": {}}
    rows = [
        record | {"event_id": "a", "tr_spread_movement": movement},
        record | {"event_id": "b", "tr_spread_movement": [_entry(None)]},
    ]
    monkeypatch.setattr(data, "ESPN_LINES", _jsonl(tmp_path / "lines.jsonl", rows))
    games = {e: _game(e, tip) for e in ("a", "b")}
    data._add_archive_lines(games)
    assert (games["a"]["book_margin_line"], games["a"]["book_margin_age_min"]) == (-4.0, 30.0)
    assert "book_margin_line" not in games["b"]


def test_a_game_that_moved_date_gets_no_kaggle_line(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    rows = [{"event_id": "a", "date_et": "2022-01-14", "home_spread": -3.0, "total_line": 220.0}]
    monkeypatch.setattr(data, "KAGGLE", _jsonl(tmp_path / "k.jsonl", rows))
    games = {"a": _game("a", T)}
    data._add_kaggle_lines(games)
    assert "close_margin" not in games["a"]


def test_300_book_lines_match_an_independent_recount(training: tuple) -> None:
    games = training[0]
    pool = games[games["season"].isin(leak_screen.BOOK_SEASONS)]["event_id"].tolist()
    sample = random.Random(leak_screen.SEED).sample(pool, 300)
    out = leak_screen.compare_books(games, leak_screen.raw_book_lines(set(sample)), sample)
    assert out.compared == 600
    assert out.differ == 0, out.examples


def test_recount_notices_a_wrong_line() -> None:
    games = pd.DataFrame(
        [{"event_id": "a", "book_margin_line": -4.0, "book_margin_p_low": 0.5, "book_margin": -4.0}]
    ).assign(book_margin_age_min=30.0, book_total_line=np.nan, book_total_p_low=np.nan)
    games = games.assign(book_total=np.nan, book_total_age_min=np.nan)
    out = leak_screen.compare_books(games, {("a", "margin"): [(-4.5, 0.5, -4.5, 30.0)]}, ["a"])
    assert (out.compared, out.differ) == (1, 1)


# --- traded prices --------------------------------------------------------------------------------------


def _fill(minutes_before: float, outcome: int, price: float, side: str) -> list[Any]:
    return [T.timestamp() - 60 * minutes_before, outcome, price, 100.0, side]


def test_fills_after_the_decision_time_never_change_a_quote() -> None:
    rng = random.Random(2)

    def _random(low: float, high: float) -> list[Any]:
        return _fill(
            rng.uniform(low, high), rng.randint(0, 1), rng.uniform(0.01, 0.99), rng.choice(["BUY", "SELL"])
        )

    for _ in range(200):
        known = [_random(0, 300) for _ in range(rng.randint(0, 6))]
        later = [_random(-300, -0.02) for _ in range(rng.randint(1, 6))]
        assert prices_t60.quote_at(known + later, T.timestamp()) == prices_t60.quote_at(known, T.timestamp())


def test_a_fill_exactly_at_the_decision_time_counts() -> None:
    assert prices_t60.quote_at([_fill(0, 0, 0.6, "BUY")], T.timestamp())["age"] == 0


@pytest.mark.parametrize("gap,expected", [(60.0, 0.55), (60.1, 0.60)])
def test_the_older_side_is_dropped_beyond_60_minutes(gap: float, expected: float) -> None:
    fills = [_fill(5, 0, 0.60, "BUY"), _fill(5 + gap, 0, 0.50, "SELL")]
    assert prices_t60.quote_at(fills, T.timestamp())["p"] == pytest.approx(expected)


def test_a_stale_quote_keeps_its_real_age() -> None:
    assert prices_t60.quote_at([_fill(2000, 1, 0.3, "BUY")], T.timestamp())["age"] == 2000


@pytest.mark.parametrize(
    "outcomes,line,question,expected",
    [
        (["Celtics", "Heat"], 5.5, "Spread: Celtics (-5.5)", ("spread", 5.5, 1)),
        (["Heat", "Celtics"], 5.5, "Spread: Heat (-5.5)", ("spread", -5.5, -1)),
        (["Celtics", "Heat"], 5.5, "Spread: Celtics (+5.5)", ("spread", -5.5, 1)),
        (["Heat", "Celtics"], 5.5, "Spread: Heat (+5.5)", ("spread", 5.5, -1)),
        (["Celtics", "Heat"], None, "Celtics vs. Heat", ("ml", 0.0, 1)),
        (["Heat", "Celtics"], None, "Heat vs. Celtics", ("ml", 0.0, -1)),
        (["Over", "Under"], 220.5, "O/U 220.5", ("total", 220.5, 1)),
        (["Lakers", "Knicks"], None, "Lakers vs. Knicks", None),
        (["Celtics", "Heat"], 5.5, "Spread: Celtics (-6.5)", None),
    ],
)
def test_contract_orientation(
    outcomes: list[str], line: float | None, question: str, expected: tuple | None
) -> None:
    market = {"outcomes": outcomes, "line": line, "question": question}
    assert prices_t60.oriented(market, HOME, AWAY) == expected


def test_the_thunder_moneyline_filed_under_totals() -> None:
    # The one real contract of this shape: outcome 0 is the away team and the nickname is abbreviated.
    market = {"outcomes": ["Thunder", "T-Wolves"], "line": None, "question": "Thunder vs. Timberwolves"}
    got = prices_t60.oriented(market, "Minnesota Timberwolves", "Oklahoma City Thunder")
    assert got == ("ml", 0.0, -1)


def _record(start: datetime, fills: list[list[Any]]) -> dict[str, Any]:
    market = {"outcomes": ["Celtics", "Heat"], "line": None, "question": "", "game_start": start.isoformat()}
    return {
        "event_id": "a",
        "tip": T.isoformat(),
        "home": HOME,
        "away": AWAY,
        "markets": [market | {"fills": fills}],
    }


def test_an_earlier_venue_start_moves_the_decision_time_earlier() -> None:
    # 70 minutes before the ESPN tip is after "venue start minus 60" when the venue starts 30 minutes early.
    record = _record(T - timedelta(minutes=30), [_fill(70, 0, 0.6, "BUY")])
    row = prices_t60.reduce_game(record)
    assert row["ml"] == []
    assert datetime.fromisoformat(row["decision_utc"]) == T - timedelta(minutes=90)


def test_a_venue_start_on_another_day_drops_the_game() -> None:
    assert prices_t60.reduce_game(_record(T - timedelta(hours=20), [_fill(1500, 0, 0.6, "BUY")])) is None


def test_200_quotes_match_an_independent_recount(quotes: dict) -> None:
    if not leak_screen.FILLS.exists():
        pytest.skip(f"raw fills file is gone: {leak_screen.FILLS}")
    with heavy_slot("leak-tests-fills"):
        records = leak_screen.read_fills()
    picks = random.Random(leak_screen.SEED).sample(leak_screen.stored_contracts(quotes), 200)
    out = leak_screen.compare_quotes(quotes, records, picks)
    assert out.compared == 200
    assert out.differ == 0, out.examples


def test_real_quote_table_has_no_negative_age_and_no_late_decision(training: tuple, quotes: dict) -> None:
    tips = dict(zip(training[0]["event_id"], training[0]["tip_ts"], strict=True))
    for event_id, row in quotes.items():
        assert all(q[2] >= 0 for kind in ("ml", "spread", "total") for q in row[kind])
        if event_id in tips:
            assert datetime.fromisoformat(row["decision_utc"]).timestamp() <= tips[event_id] - 3600


# --- schedule and injury reports ------------------------------------------------------------------------


def test_later_games_never_change_an_earlier_games_rest() -> None:
    rng = random.Random(3)
    teams = ["1", "2", "3", "4"]
    games = [
        _game(str(i), T + timedelta(hours=rng.uniform(0, 600)), *rng.sample(teams, 2)) for i in range(80)
    ]
    games.sort(key=lambda g: g["tip_ts"])
    full = {g["event_id"]: dict(g) for g in games}
    data._add_schedule(full)
    for cut in (1, 13, 40, 79):
        part = {g["event_id"]: dict(g) for g in games[:cut]}
        data._add_schedule(part)
        assert all(part[e] == full[e] for e in part)


def test_a_game_on_the_same_eastern_date_is_not_yesterday() -> None:
    games = {e: _game(e, T + timedelta(hours=h)) for e, h in (("early", -5), ("late", 3))}
    assert games["early"]["date_et"] == games["late"]["date_et"]
    data._add_schedule(games)
    assert (games["late"]["rest_home"], games["late"]["b2b_home"]) == (0, 0.0)


def test_injury_report_after_the_decision_time_is_never_read(tmp_path: Path) -> None:
    early, late = T - timedelta(hours=2), T + timedelta(seconds=1)
    matchup = "Miami Heat@Boston Celtics"
    row = {
        "game_date": "2022-01-15",
        "reports": [[early.isoformat(), [matchup]], [late.isoformat(), [matchup]]],
        "teams": {
            HOME: [[early.isoformat(), [["A B", "Questionable"]]], [late.isoformat(), [["A B", "Out"]]]]
        },
    }
    index = InjuryReportIndex.from_jsonl(_jsonl(tmp_path / "i.jsonl", [row]))
    report = index.team_report("2022-01-15", AWAY, HOME, HOME, T)
    assert report.players is not None and report.players[0][1].lower() == "questionable"


# --- lines.py -------------------------------------------------------------------------------------------


class _Identity:
    def margin_centre(self, x: np.ndarray, p: np.ndarray) -> np.ndarray:
        return x

    def margin_fair(self, a: np.ndarray) -> np.ndarray:
        return a

    def total_centre(self, x: np.ndarray, p: np.ndarray, a: np.ndarray) -> np.ndarray:
        return x

    def total_fair(self, c: np.ndarray, a: np.ndarray) -> np.ndarray:
        return c


def _line_games() -> pd.DataFrame:
    rows = [
        {"event_id": "opener", "open_margin": 3.0, "open_total": 220.0},
        {"event_id": "books", "book_margin_line": 5.0, "book_margin_p_low": 0.5, "book_margin_age_min": 9.0},
        {"event_id": "nothing"},
    ]
    return pd.DataFrame([r | {"season": 2024} for r in rows], index=[7, 3, 5])


@pytest.mark.parametrize("allowed", [False, True])
def test_opener_only_when_allowed_and_books_beat_trades(allowed: bool) -> None:
    pm = {"books": {"spread": [[1.5, 0.5, 1.0, None, 3]], "ml": [[0.0, 0.6, 1.0, None, 3]], "total": []}}
    games = _line_games()
    out = lines.line_centres(games, pm, {2024: _Identity()}, allow_opener=allowed)
    assert list(out.index) == [7, 3, 5] and list(out["event_id"]) == list(games["event_id"])
    assert list(out["src_margin"]) == (["opener"] if allowed else ["none"]) + ["books", "none"]
    assert out.loc[3, "a_line"] == 5.0
    assert math.isnan(out.loc[5, "a_line"]) and math.isnan(out.loc[5, "c_line"])
    assert math.isnan(out.loc[7, "a_line"]) is not allowed


def test_scoring_lines_label_openers_and_keep_the_index() -> None:
    out = lines.scoring_lines(_line_games(), {})
    assert list(out.index) == [7, 3, 5]
    assert list(out["x_src_margin"]) == ["opener", "books", "none"]
    assert math.isnan(out.loc[7, "x_age_margin"]) and math.isnan(out.loc[5, "x_margin"])


def test_real_line_ages_are_never_negative(training: tuple, quotes: dict) -> None:
    out = lines.scoring_lines(training[0], quotes)
    for column in ("x_age_margin", "x_age_total", "ml_age"):
        assert not (out[column] < 0).any()


# --- the feature screen ---------------------------------------------------------------------------------


def test_the_screen_flags_a_planted_result_leak() -> None:
    rng = np.random.default_rng(4)
    residual = rng.normal(0, 13, 2000)
    _, _, z = leak_screen.correlate(residual + rng.normal(0, 40, 2000), residual)
    assert z is not None and z > 8
    assert leak_screen.correlate(np.ones(2000), residual)[2] is None
