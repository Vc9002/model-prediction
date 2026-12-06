"""Pregame roster capture must keep its point-in-time boundary."""

import json
from datetime import UTC, datetime

from model_prediction.data_sources.ncaab_pregame_rosters import capture_pregame_rosters


class Client:
    calls = 0

    def scoreboard(self, *_args):
        return {
            "events": [
                {
                    "date": "2026-12-06T18:00:00Z",
                    "competitions": [
                        {
                            "status": {"type": {"state": "pre"}},
                            "competitors": [{"team": {"id": "1"}}, {"team": {"id": "2"}}],
                        }
                    ],
                }
            ]
        }

    def roster(self, _league, team_id, season):
        self.calls += 1
        assert season == 2027
        return {"team": {"id": team_id}, "athletes": [{"id": f"{team_id}0"}]}


def test_first_seen_roster_capture_is_idempotent_and_stamped(tmp_path):
    client = Client()
    observed = datetime(2026, 12, 6, 12, tzinfo=UTC)
    first = capture_pregame_rosters(tmp_path, "2026-12-06", client, clock=lambda: observed)
    second = capture_pregame_rosters(tmp_path, "2026-12-06", client, clock=lambda: observed)
    assert (first["eligible_teams"], first["captured"], first["missing"]) == (2, 2, [])
    assert (second["captured"], second["existing"], client.calls) == (0, 2, 2)
    record = json.loads((tmp_path / "features/ncaab/pregame_rosters/2026-12-06/1.json").read_text())
    assert record["observed_at_utc"] == observed.isoformat()
    assert len(record["source_sha256"]) == 64


def test_game_that_tips_during_fetch_is_not_stored(tmp_path):
    client = Client()
    times = iter(
        [
            datetime(2026, 12, 6, 17, tzinfo=UTC),
            datetime(2026, 12, 6, 19, tzinfo=UTC),
            datetime(2026, 12, 6, 19, tzinfo=UTC),
        ]
    )
    result = capture_pregame_rosters(tmp_path, "2026-12-06", client, clock=lambda: next(times), max_workers=1)
    assert result["captured"] == 0
    assert len(result["missing"]) == 2
    assert not (tmp_path / "features/ncaab/pregame_rosters/2026-12-06").exists()
