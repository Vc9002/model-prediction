"""Pre-game query resolver: game class and neutral site for a game that has not been played (quick 261128-64i, T2b2a).

In the frame the evaluation games' ``game_class`` and ``neutral`` come from the game's own POST-game play-by-play row
(15,607 of 16,477 games; the rest from a history snapshot), so a prediction made for a pick before kickoff cannot use
them. Pre-game sources, in order of authority:

* neutral site: ESPN's scoreboard ``competition.neutralSite`` flag of the event, as captured before kickoff by the
  pre-game capture (``data_sources/espn_cfb_pregame_capture.parse_scoreboard_event`` -> ``neutral_site``); a missing or
  non-boolean flag is NO_CALL, never a default (the frame's ``default_false`` is not acceptable for a live pick);
* game class: the two teams' classes from ADMITTED history only (``ClassTrack`` view at a day no later than the decision
  day); a team with no admitted game is NO_CALL, the label of the pair follows (FBS-FBS, FCS-FCS, else FBS-FCS).

Nothing here reads a score, a play-by-play row or any outcome.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from nf_common import et_date, parse_kickoff
from nf_frame import Query
from nf_model import NoCall
from nf_ratings import ClassView


def resolve_game_class(view: ClassView, home_id: str, away_id: str) -> str:
    """FBS-FBS, FCS-FCS or FBS-FCS (the label is unordered) from the classes known at the view's day."""
    ch, ca = view.get(home_id), view.get(away_id)
    if ch is None or ca is None:
        raise NoCall("NO_CALL_UNKNOWN_TEAM_CLASS")
    return f"{ch}-{ca}" if ch == ca else "FBS-FCS"


def pregame_query(
    event: Mapping[str, Any], view: ClassView, *, season: int, week: int | None, postseason: bool
) -> Query:
    """Outcome-free ``Query`` of an upcoming game from scoreboard fields (fail closed with NoCall).

    ``event`` carries the capture's ``event_id``, ``event_start_utc``, ``home_id``, ``away_id`` and ``neutral_site``;
    ``view`` is a ``ClassTrack`` view at (at most) the game's decision day, e.g. ``engine.re.track.view(et)``.
    """
    kickoff = parse_kickoff(event.get("event_start_utc"))
    if kickoff is None:
        raise NoCall("NO_CALL_NO_KICKOFF")
    home_id, away_id = event.get("home_id"), event.get("away_id")
    if not home_id or not away_id or str(home_id) == str(away_id):
        raise NoCall("NO_CALL_NO_TEAM_ID")
    neutral = event.get("neutral_site")
    if not isinstance(neutral, bool):
        raise NoCall("NO_CALL_NEUTRAL_UNKNOWN")
    return Query(
        str(event["event_id"]),
        season,
        kickoff,
        et_date(kickoff),
        week,
        str(home_id),
        str(away_id),
        resolve_game_class(view, str(home_id), str(away_id)),
        neutral,
        postseason,
    )
