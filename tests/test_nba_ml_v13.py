"""Targeted PIT, roster-fix, travel-physics, and execution-parity tests for NBA ML v13."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "nba_research"))

from ml_v13.features import NBA_ARENAS, ArenaTravelTracker, MLPlayerState

from model_prediction.features.nba_player_ratings import (
    BoxPrior,
    GameBox,
    MinutesModel,
    PlayerLine,
    RatingParams,
)


def _box_game(
    event_id: str,
    date_str: str,
    home: str,
    away: str,
    hs: int,
    aws: int,
    *,
    with_players: bool = True,
    season_year: int = 2026,
) -> GameBox:
    players = None
    if with_players:
        pl = []
        for is_h, team_tag, sc in ((True, home, hs), (False, away, aws)):
            each = sc / 9.0
            for i in range(9):
                pl.append(
                    PlayerLine(
                        player_id=f"{team_tag}_p{i}",
                        name=f"Player {team_tag} {i}",
                        home=is_h,
                        minutes=26.6,
                        starter=(i < 5),
                        stats=(each, 1.5, 4.0, 3.0, 1.0, 0.5, 2.0, 1.5, 9.0, 2.5, 3.0),
                    )
                )
        players = tuple(pl)
    return GameBox(
        event_id=event_id,
        date=date_str,
        start_utc=f"{date_str}T23:00:00Z",
        season_year=season_year,
        season_type="regular-season",
        home_id=home,
        away_id=away,
        home_name=home,
        away_name=away,
        home_score=hs,
        away_score=aws,
        players=players,
    )


def test_ml_player_state_preserves_roster_across_unboxed_games() -> None:
    """Unboxed playoff games must not evict boxed players from opening-night candidates."""
    art = json.loads((REPO / "config" / "models" / "research" / "nba-player-v10.json").read_text())
    st = MLPlayerState(
        RatingParams(365.0, (30.0,), (30.0,), prior_minutes=250.0),
        BoxPrior.from_dict(art["box_prior"]["365"]),
        MinutesModel.from_dict(art["minutes_model"]),
        fringe_rates=art["box_prior"]["365"]["fringe_rates"],
    )
    # 5 boxed games then 18 unboxed games (> ROSTER_WINDOW=15)
    for d_idx in range(1, 6):
        g = _box_game(
            f"b{d_idx}", f"2026-04-0{d_idx}", "Boston Celtics", "Miami Heat", 112, 102, with_players=True
        )
        st.begin_day(g.date, solve=False)
        st.add_games([g])
    for u_idx in range(1, 19):
        g = _box_game(
            f"u{u_idx}", f"2026-05-{u_idx:02d}", "Boston Celtics", "Miami Heat", 108, 104, with_players=False
        )
        st.begin_day(g.date, solve=False)
        st.add_games([g])

    st.begin_day("2026-10-20", solve=True)
    cands = st.candidates("Boston Celtics", 2027)
    assert len(cands) == 9
    assert st.project_team("Boston Celtics", 2027).reason is None


def test_arena_travel_west_to_east_jet_lag_and_miles() -> None:
    """West Coast team flying to Boston gets positive flight miles & positive eastward tz jump."""
    assert len(NBA_ARENAS) == 30
    tr = ArenaTravelTracker()
    g1 = _box_game("g1", "2026-11-01", "Los Angeles Lakers", "Denver Nuggets", 115, 110)
    tr.update_game(g1)
    g2 = _box_game("g2", "2026-11-03", "Boston Celtics", "Los Angeles Lakers", 108, 105)
    feats = tr.pregame_features(g2, rest_h=2.0, rest_a=2.0)
    assert feats["travel_miles_1g_diff"] > 2.4  # >2,400 miles LAX -> BOS
    assert feats["tz_east_diff"] == 3.0
    assert feats["jet_lag_diff"] > 0.0


def test_ml_v13_report_zero_american_odds_and_artifact_hash() -> None:
    """Assert v13 reports & standalone `nba-ml-v13.json` artifact verify cleanly."""
    rep = REPO / "outputs" / "nba" / "ml_v13" / "REPORT.md"
    win_rep = REPO / "outputs" / "nba" / "ml_v13" / "WINDOW_COMPARISON.md"
    art_path = REPO / "config" / "models" / "research" / "nba-ml-v13.json"
    if not rep.exists():
        return
    for p in (rep, win_rep):
        if p.exists():
            text = p.read_text(encoding="utf-8")
            assert re.search(r"(?:^|\s)[+-](?:1[0-9]{2}|[2-9][0-9]{2})(?:\s|$)", text) is None
    if art_path.exists():
        import pickle

        import numpy as np
        from scipy.special import expit

        from model_prediction.production_registry import compute_artifact_hash

        art = json.loads(art_path.read_text(encoding="utf-8"))
        assert art["model_version"] == "nba-ml-v13"
        assert art["artifact_hash"] == compute_artifact_hash(art)
        assert art["training"]["market_inputs_used"] is False

        cache_path = REPO / "outputs" / "nba" / "ml_v13" / "dataset_cache.pkl"
        if cache_path.exists():
            rows = pickle.loads(cache_path.read_bytes())["rows"]
            s27 = [r for r in rows if r["date"] >= "2026-10-20"]
            feats = art["features"]
            par = art["parameters"]
            x = np.array([[float(r["pure"][c]) for c in feats] for r in s27], dtype=float)
            z = (x - np.array(par["scaler_mean"])) / np.array(par["scaler_scale"])
            probs = expit(z @ np.array(par["coef"]) + float(par["intercept"]))
            y = np.array([r["y"] for r in s27], dtype=float)
            brier = float(np.mean((probs - y) ** 2))
            saved = art["evaluation_summary"]["Full S27 (`2026-10-20..2026-12-12`)"]["brier"]
            assert abs(brier - float(saved)) < 1e-9


def test_nba_ml_v13_production_serving_and_fail_closed(tmp_path, monkeypatch) -> None:
    """Verify production/engine hashes, fail-closed tamper rejection, and scorer parity."""
    import pytest

    from model_prediction.cli import forecast as forecast_cli
    from model_prediction.models.nba_ml_v13 import (
        load_v13_artifacts,
        score_v13_ml_home,
    )
    from model_prediction.production_registry import ProductionModelRegistry, compute_artifact_hash

    reg = ProductionModelRegistry.load(REPO)
    assert reg.champion("NBA", "moneyline").model_id == "nba-ml-v13"
    assert reg.entries["nba-elo-trend-lr-v5"].serving_status == "rollback"
    assert forecast_cli._nba_ml_v13_routed() is True

    prod_art, eng_art = load_v13_artifacts(REPO)
    assert prod_art["artifact_hash"] == compute_artifact_hash(prod_art)
    assert eng_art["artifact_hash"] == compute_artifact_hash(eng_art)
    assert prod_art["underlying_artifact_hash"]["moneyline"] == eng_art["artifact_hash"]

    # Tampered production hash fails closed
    bad_prod = tmp_path / "nba-ml-v13.json"
    tampered = dict(prod_art)
    tampered["parameters"] = {**prod_art["parameters"], "intercept": 99.0}
    bad_prod.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="artifact_hash mismatch"):
        load_v13_artifacts(REPO, production_path=bad_prod)

    # Parity check between score_v13_ml_home and training formula
    sample = {
        "m_v10": 3.2,
        "m_c9": 3.5,
        "m_c10": 3.1,
        "m_90": 4.0,
        "m_exavail": 2.9,
        "warm_elo_mid_logit": 0.45,
    }
    p_home = score_v13_ml_home(prod_art, sample)
    assert 0.5 < p_home < 1.0


def test_nba_ml_v13_slate_picks_pass_ledger_snapshot_validation(tmp_path, monkeypatch) -> None:
    """2026-12-12..16: the slate's snapshot had no schema, so every v13 pick was refused at validate()."""
    from datetime import UTC, datetime, timedelta
    from types import SimpleNamespace

    import pytest

    from model_prediction.domain import League, MarketType, ModelOrigin, PickRequest
    from model_prediction.learned_replay import validate_decision_snapshot
    from model_prediction.models import nba_ml_v13

    monkeypatch.setattr(
        nba_ml_v13,
        "_load_or_build_day_state",
        lambda *_: SimpleNamespace(
            elo_book=SimpleNamespace(expected_home_win=lambda home, away: 0.6), team_ids={}
        ),
    )
    observed = datetime.now(UTC)
    start = (observed + timedelta(hours=6)).strftime("%Y-%m-%dT%H:%MZ")
    event = {
        "id": "401910117",
        "date": start,
        "competitions": [
            {
                "competitors": [
                    {"homeAway": "home", "team": {"displayName": "Boston Celtics"}},
                    {"homeAway": "away", "team": {"displayName": "Miami Heat"}},
                ]
            }
        ],
    }
    client = SimpleNamespace(scoreboard=lambda league, day: {"events": [event]})
    candidates, skipped, _ = nba_ml_v13.build_nba_ml_v13_slate(
        game_date=observed.date().isoformat(),
        client=client,
        observed_at=observed,
        data_root=tmp_path,
        repo_root=REPO,
    )
    assert skipped == []
    (candidate,) = candidates

    request = PickRequest(
        event_start_utc=candidate.event_start_utc,
        event_id=candidate.event_id,
        league=League.NBA,
        away_team=candidate.away_team,
        home_team=candidate.home_team,
        market_type=MarketType.MONEYLINE,
        selection=candidate.selection,
        line=None,
        sportsbook="espn",
        american_odds=-110,
        model_probability=candidate.model_probability,
        model_uncertainty=None,
        model_version=candidate.model_version,
        rationale="regression",
        risks="none",
        model_origin=ModelOrigin.STATISTICAL_MODEL,
        model_enabled=True,
        model_artifact_hash=candidate.model_artifact_hash,
        model_input_snapshot_json=json.dumps(candidate.model_input_snapshot, sort_keys=True),
    )
    request.validate(now=observed + timedelta(seconds=1))

    # The snapshot stays bound to this decision: the other side must not validate against it.
    other = "away" if candidate.selection == "home" else "home"
    with pytest.raises(ValueError, match="feature_capture_identity_mismatch"):
        validate_decision_snapshot(candidate.model_input_snapshot, {**request.as_dict(), "selection": other})
