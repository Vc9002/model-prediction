"""Targeted artifact-hash, no-American-odds, registry, and runtime-parity tests for NBA Spread v13."""

from __future__ import annotations

import json
import pickle
import re
from pathlib import Path

import pytest

from model_prediction.domain import (
    League,
    MarketType,
    ModelOrigin,
    PickRequest,
    parse_utc,
)
from model_prediction.features.nba_player_ratings import (
    STAT_KEYS,
    BoxPrior,
    GameBox,
    MinutesModel,
    PlayerLine,
    RatingParams,
)
from model_prediction.models.nba_spread_v13 import (
    _ArenaTravelTracker,
    _EloHorizonTracker,
    _MarginTrendTracker,
    _SpreadMatchupTracker,
    _SpreadV13DayState,
    _SpreadV13PlayerState,
    build_nba_spread_v13_slate,
    load_spread_v13_artifacts,
    score_spread_v13_home,
)
from model_prediction.pricing import probability_to_american
from model_prediction.production_registry import ProductionModelRegistry, compute_artifact_hash

REPO = Path(__file__).resolve().parents[1]


def test_spread_v13_artifact_hash_and_reports() -> None:
    art_path = REPO / "config" / "models" / "research" / "nba-spread-v13.json"
    rep_path = REPO / "outputs" / "nba" / "spread_v13" / "REPORT.md"
    win_path = REPO / "outputs" / "nba" / "spread_v13" / "WINDOW_COMPARISON.md"

    assert art_path.is_file(), f"Missing artifact: {art_path}"
    art = json.loads(art_path.read_text(encoding="utf-8"))
    assert art["model_version"] == "nba-spread-v13"
    assert art["market_type"] == "spread"
    assert art["sport"] == "nba"
    assert art["training"]["pure_margin_market_inputs_used"] is False
    assert art["artifact_hash"] == compute_artifact_hash(art)

    s27_v13 = art["evaluation_summary"]["s27_pm_execution"]["nba-spread-v13"]["maj_all"]
    s27_v12 = art["evaluation_summary"]["s27_pm_execution"]["nba-anchor-v12-spread"]["maj_all"]
    assert s27_v13["wp"] > s27_v12["wp"]
    assert s27_v13["net"] > s27_v12["net"]

    for p in (rep_path, win_path):
        assert p.is_file(), f"Missing report: {p}"
        text = p.read_text(encoding="utf-8")
        # Percentages/cents only: zero American odds strings like -110 or +120
        assert re.search(r"(?:^|\s)[+-](?:1[0-9]{2}|[2-9][0-9]{2})(?:\s|$)", text) is None


def test_spread_v13_production_registry_and_fail_closed(tmp_path: Path) -> None:
    prod, eng = load_spread_v13_artifacts(REPO)
    assert prod["model_version"] == "nba-spread-v13"
    assert eng["model_version"] == "nba-spread-v13-engine"
    assert prod["underlying_artifact_hash"]["spread"] == eng["artifact_hash"]

    reg = ProductionModelRegistry.load(REPO)
    champ = reg.champion("NBA", "spread")
    assert champ is not None and champ.model_id == "nba-spread-v13"
    assert champ.rollback_model == "nba-anchor-v12-spread"
    assert reg.entries["nba-anchor-v12-spread"].serving_status == "rollback"

    # Fail-closed check: tampered engine artifact hash must raise ValueError
    bad_prod = tmp_path / "nba-spread-v13.json"
    bad_eng = tmp_path / "nba-spread-v13-engine.json"
    bad_prod.write_text(json.dumps(prod), encoding="utf-8")
    tampered = dict(eng)
    tampered["artifact_hash"] = "0" * 64
    bad_eng.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="artifact_hash mismatch"):
        load_spread_v13_artifacts(REPO, production_path=bad_prod, engine_path=bad_eng)


def test_spread_v13_runtime_scorer_parity_on_s27() -> None:
    cache_path = REPO / "outputs" / "nba" / "spread_v13" / "dataset_cache.pkl"
    preds_path = REPO / "outputs" / "nba" / "spread_v13" / "s27_model_preds.json"
    if not (cache_path.is_file() and preds_path.is_file()):
        pytest.skip("Research spread_v13 cache absent")
    _, eng = load_spread_v13_artifacts(REPO)
    cache = pickle.loads(cache_path.read_bytes())
    preds = json.loads(preds_path.read_text(encoding="utf-8"))
    s27_pm = [r for r in cache["rows"] if r["date"] >= "2026-10-20" and r.get("spread_mkt") is not None]
    assert len(s27_pm) == 308
    max_diff = 0.0
    for r in s27_pm:
        eid = str(r["event_id"])
        thresh = float(r["spread_mkt"]["threshold_home_margin"])
        scored = score_spread_v13_home(eng, r["pure"], thresh, is_playoff=bool(r.get("is_playoff")))
        max_diff = max(max_diff, abs(scored["p_home"] - float(preds[eid]["nba-spread-v13"])))
    assert max_diff < 1e-6


def test_spread_v13_trackers_picklable() -> None:
    trend = _MarginTrendTracker()
    travel = _ArenaTravelTracker()
    _ = trend.pregame("Boston Celtics", "Brooklyn Nets", 2027)
    _ = travel.pregame("Boston Celtics", "Brooklyn Nets", 2.0, 2.0)
    raw = pickle.dumps((trend, travel), protocol=pickle.HIGHEST_PROTOCOL)
    t2, tr2 = pickle.loads(raw)
    assert t2.pregame("Boston Celtics", "Brooklyn Nets", 2027) == trend.pregame(
        "Boston Celtics", "Brooklyn Nets", 2027
    )
    assert tr2.pregame("Boston Celtics", "Brooklyn Nets", 2.0, 2.0) == travel.pregame(
        "Boston Celtics", "Brooklyn Nets", 2.0, 2.0
    )


def test_spread_v13_player_continuity_and_matchup_features() -> None:
    _, eng = load_spread_v13_artifacts(REPO)
    mm = MinutesModel.from_dict(eng["minutes_model"])
    bp = BoxPrior.from_dict(eng["box_prior"]["365"])
    st = _SpreadV13PlayerState(
        RatingParams(365.0, (30.0,), (30.0,), prior_minutes=250.0),
        bp,
        mm,
        fringe_rates=[float(x) for x in eng["box_prior"]["365"]["fringe_rates"]],
    )
    mt = _SpreadMatchupTracker()
    g1 = GameBox(
        event_id="g1",
        date="2025-11-01",
        start_utc="2025-11-01T23:00:00Z",
        season_year=2026,
        season_type="regular",
        home_id="1",
        away_id="2",
        home_name="Boston Celtics",
        away_name="Brooklyn Nets",
        home_score=112,
        away_score=104,
        players=[
            PlayerLine("p1", "Home One", True, 34.0, True, (24.0,) + (1.0,) * (len(STAT_KEYS) - 1)),
            PlayerLine("p2", "Away One", False, 32.0, True, (20.0,) + (1.0,) * (len(STAT_KEYS) - 1)),
        ],
    )
    st.begin_day("2025-11-01", solve=False)
    st.add_games([g1])
    mt.advance_game(g1)
    g2 = GameBox(
        event_id="g2",
        date="2026-10-25",
        start_utc="2026-10-25T23:00:00Z",
        season_year=2027,
        season_type="regular",
        home_id="1",
        away_id="2",
        home_name="Boston Celtics",
        away_name="Brooklyn Nets",
        home_score=0,
        away_score=0,
        players=None,
    )
    cont_h = st.roster_continuity("1", 2027, {"p1": 34.0})
    assert cont_h == pytest.approx(1.0)
    mf = mt.extract_spread_features(g2)
    assert "pace_mean_f" in mf and "adj_margin_s" in mf and "sea_games_min" in mf


def test_spread_v13_pick_building_uncertainty_validates(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Regression: priced contracts must keep probability-scale model_uncertainty in [0, 0.5)."""
    import model_prediction.models.nba_spread_v13 as mod

    _, eng = load_spread_v13_artifacts(REPO)
    mm = MinutesModel.from_dict(eng["minutes_model"])
    bp365 = BoxPrior.from_dict(eng["box_prior"]["365"])
    bpc10 = BoxPrior.from_dict(eng["box_prior"]["c10"])
    bp90 = BoxPrior.from_dict(eng["box_prior"]["90"])
    fr = [float(x) for x in eng["box_prior"]["365"]["fringe_rates"]]
    st365 = _SpreadV13PlayerState(
        RatingParams(365.0, (30.0,), (30.0,), prior_minutes=250.0), bp365, mm, fringe_rates=fr
    )
    stc10 = _SpreadV13PlayerState(
        RatingParams(1095.0, (30.0,), (30.0,), prior_minutes=400.0), bpc10, mm, fringe_rates=fr
    )
    st90 = _SpreadV13PlayerState(
        RatingParams(90.0, (30.0,), (45.0,), prior_minutes=250.0), bp90, mm, fringe_rates=fr
    )
    day_state = _SpreadV13DayState(
        day="2026-12-13",
        artifact_hash=str(eng["artifact_hash"]),
        fingerprint="test-fp",
        elo_slow=_EloHorizonTracker(k=10.0, home_advantage=90.0, offseason_regression=0.65),
        elo_mid=_EloHorizonTracker(k=16.0, home_advantage=75.0, offseason_regression=0.50),
        elo_fast=_EloHorizonTracker(k=22.0, home_advantage=65.0, offseason_regression=0.35),
        trend=_MarginTrendTracker(),
        travel=_ArenaTravelTracker(),
        matchup=_SpreadMatchupTracker(),
        st365=st365,
        stc10=stc10,
        st90=st90,
        team_ids={"Boston Celtics": "1", "Brooklyn Nets": "2"},
    )
    monkeypatch.setattr(mod, "_load_or_build_day_state", lambda _cfg, _day, _eng: day_state)

    class _FakeClient:
        def scoreboard(self, _sport: str, _day: str) -> dict[str, object]:
            return {
                "events": [
                    {
                        "id": "evt-1",
                        "date": "2026-12-13T23:00:00Z",
                        "competitions": [{"type": {"abbreviation": "STD"}}],
                    }
                ]
            }

    obs = parse_utc("2026-12-13T20:00:00Z")
    snap = [
        {
            "market_type": "spread",
            "team": "Brooklyn Nets",
            "event_start_utc": "2026-12-13T23:00:00Z",
            "line": 5.5,
            "long": {"ask": 0.51, "bid": 0.49},
            "short": {"ask": 0.50, "bid": 0.48},
            "market_slug": "asc-nba-bkn-bos-2026-12-13-pos-5pt5",
            "observed_at_utc": "2026-12-13T19:55:00Z",
        }
    ]
    out = build_nba_spread_v13_slate(
        data_root=tmp_path,
        game_date="2026-12-13",
        client=_FakeClient(),
        observed_at=obs,
        snapshot_rows=snap,
        select_market_fn=lambda cands: cands[0] if cands else None,
        team_matches_fn=lambda a, b: a == b,
        same_start_fn=lambda a, b: a[:16] == b[:16],
        teams_fn=lambda _ev: ("Brooklyn Nets", "Boston Celtics"),
        season_types_fn=lambda _evs: {"evt-1": "regular-season"},
        repo_root=REPO,
    )
    assert out["market_candidates"] == 1
    contract = out["priced_contracts"][0]
    assert contract["model_uncertainty"] is None or 0.0 <= float(contract["model_uncertainty"]) < 0.5
    assert "sigma=" in str(contract["rationale"])

    req = PickRequest(
        event_start_utc=contract["event_start_utc"],
        event_id=contract["event_id"],
        league=League.NBA,
        away_team=contract["away_team"],
        home_team=contract["home_team"],
        market_type=MarketType.SPREAD,
        selection=contract["selection"],
        line=contract["line"],
        sportsbook="polymarket_us",
        american_odds=probability_to_american(contract["executable_ask"]),
        model_probability=contract["model_probability"],
        model_uncertainty=contract["model_uncertainty"],
        model_version=contract["model_version"],
        rationale=f"{contract['rationale']} Executable ask {contract['executable_ask']:.4f} ({contract['market_slug']}).",
        risks="Point-in-time pure basketball spread model.",
        model_origin=ModelOrigin.STATISTICAL_MODEL,
        model_enabled=True,
        observed_at_utc=contract["observed_at_utc"],
        model_artifact_hash=contract["model_artifact_hash"],
        calibration_method="margin_normal",
        calibration_version=contract["model_version"],
        calibration_artifact_hash=contract["model_artifact_hash"],
        feature_schema_version=contract["model_version"],
        code_revision=contract["model_artifact_hash"],
        # What _log_basketball_spread_picks stores; the ledger validates it against the pick row.
        model_input_snapshot_json=json.dumps(
            contract["model_input_snapshot"], sort_keys=True, allow_nan=False
        ),
    )
    req.validate(now=obs)
