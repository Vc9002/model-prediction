"""CFBFeatureExtractor's per-history past-prefix cache matches a fresh extractor exactly."""

from __future__ import annotations

import pytest

from model_prediction.features import cfb_features
from model_prediction.features.cfb_features import CFBFeatureExtractor, CFBGameRecord


def _record(
    event_id: str,
    start: str,
    away: str,
    home: str,
    *,
    away_score: int,
    home_score: int,
) -> CFBGameRecord:
    return CFBGameRecord(
        event_id=event_id,
        event_start_utc=start,
        league="NCAAF",
        away_team=away,
        home_team=home,
        away_score=away_score,
        home_score=home_score,
        season_type="regular",
        season_year=2026,
        competition_type="STD",
        feed_groups=(80,),
    )


ALABAMA = "Alabama Crimson Tide"
GEORGIA = "Georgia Bulldogs"
OHIO_STATE = "Ohio State Buckeyes"
MICHIGAN = "Michigan Wolverines"
TEXAS = "Texas Longhorns"
OKLAHOMA = "Oklahoma Sooners"


def _history() -> list[CFBGameRecord]:
    return [
        _record("h1", "2026-09-05T20:00:00Z", ALABAMA, GEORGIA, away_score=24, home_score=27),
        _record("h2", "2026-09-12T20:00:00Z", OHIO_STATE, MICHIGAN, away_score=31, home_score=17),
        _record("h3", "2026-09-19T20:00:00Z", GEORGIA, OHIO_STATE, away_score=20, home_score=23),
        _record("h4", "2026-09-26T20:00:00Z", MICHIGAN, ALABAMA, away_score=14, home_score=38),
        _record("h5", "2026-10-03T20:00:00Z", TEXAS, OKLAHOMA, away_score=28, home_score=28),
        _record("h6", "2026-10-10T20:00:00Z", ALABAMA, OHIO_STATE, away_score=30, home_score=24),
    ]


def _extract(extractor: CFBFeatureExtractor, history, start: str, event_id: str, away: str, home: str):
    return extractor.extract_features(
        history=history,
        away_team=away,
        home_team=home,
        event_id=event_id,
        game_start_utc=start,
        season_year=2026,
        week=7,
        away_team_id=None,
        home_team_id=None,
    )


def test_cached_extraction_equals_a_fresh_extractor_for_each_game(monkeypatch: pytest.MonkeyPatch) -> None:
    history = _history()
    games = [
        ("u1", "2026-10-03T23:00:00Z", TEXAS, GEORGIA),
        ("u2", "2026-10-10T23:00:00Z", ALABAMA, MICHIGAN),
        ("u3", "2026-10-10T23:00:00Z", GEORGIA, OHIO_STATE),  # same past prefix as u2
    ]
    expected = [_extract(CFBFeatureExtractor(), history, start, event_id, away, home) for event_id, start, away, home in games]
    builds: list[int] = []
    real_from_rows = cfb_features.CFBTeamIdentity.from_rows

    def counting_from_rows(rows):
        builds.append(len(rows))
        return real_from_rows(rows)

    monkeypatch.setattr(cfb_features.CFBTeamIdentity, "from_rows", staticmethod(counting_from_rows))
    shared = CFBFeatureExtractor()
    for (event_id, start, away, home), want in zip(games, expected, strict=True):
        assert _extract(shared, history, start, event_id, away, home) == want
    # 2 distinct strict-past prefixes across the 3 games, so only 2 identity builds (not 3).
    assert builds == [5, 6]  # 2026-10-03 sees h1-h5; 2026-10-10 sees h1-h6


def test_growing_the_history_invalidates_the_cache() -> None:
    history = _history()
    shared = CFBFeatureExtractor()
    start = "2026-10-17T23:00:00Z"
    before = _extract(shared, history, start, "u1", TEXAS, GEORGIA)
    assert before == _extract(CFBFeatureExtractor(), history, start, "u1", TEXAS, GEORGIA)
    history.append(
        _record("h7", "2026-10-17T12:00:00Z", TEXAS, ALABAMA, away_score=21, home_score=35)
    )
    after = _extract(shared, history, start, "u1", TEXAS, GEORGIA)
    assert after == _extract(CFBFeatureExtractor(), history, start, "u1", TEXAS, GEORGIA)
    assert after != before  # the appended completed game is now in the strict past


def test_unsorted_history_falls_back_to_exact_as_of_caching() -> None:
    history = list(reversed(_history()))
    games = [
        ("u1", "2026-10-03T23:00:00Z", TEXAS, GEORGIA),
        ("u2", "2026-10-10T23:00:00Z", ALABAMA, MICHIGAN),
    ]
    shared = CFBFeatureExtractor()
    for event_id, start, away, home in games:
        assert _extract(shared, history, start, event_id, away, home) == _extract(
            CFBFeatureExtractor(), history, start, event_id, away, home
        )
