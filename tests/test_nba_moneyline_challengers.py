"""Regression tests for the two NBA moneyline shadow challengers (quick 261129-mfu).

Challenger A (nba-elo-logit-v11) serves a logistic regression on the log-odds of a re-tuned Elo;
challenger B (nba-elo-topband-v5.1) is v5's own model with a top-band log-odds stretch. Neither is a
champion; both log Flat-only shadow rows. These tests pin the shared pieces that must stay in literal
sync between research, training rows and serving.
"""

from __future__ import annotations

import json
import math
import random
from datetime import UTC, datetime, timedelta
from itertools import pairwise
from pathlib import Path

import pytest

from model_prediction.features.base import GameRecord
from model_prediction.features.elo_ratings import (
    ELO_LOGIT_PROBABILITY_FEATURE,
    build_elo,
    elo_logit,
)
from model_prediction.models.learned_market import (
    TOP_BAND_LOGIT_STRETCH_METHOD,
    LearnedMarketArtifact,
    artifact_hash,
    top_band_logit_stretch,
)

REPO = Path(__file__).resolve().parents[1]
V5_PATH = REPO / "config" / "models" / "nba-elo-trend-lr-v5.json"


def _logit(p: float) -> float:
    q = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(q / (1 - q))


def _games(sport: str = "NBA", seed: int = 3) -> list[GameRecord]:
    """Two seasons separated by an offseason gap, so regression and K both matter."""
    rng = random.Random(seed)
    teams = [f"team-{i}" for i in range(8)]
    start = datetime(2024, 1, 2, 23, 0, tzinfo=UTC)
    rows: list[GameRecord] = []
    for index in range(160):
        if index == 80:
            start += timedelta(days=160)
        start += timedelta(hours=20)
        home, away = rng.sample(teams, 2)
        home_score = rng.randint(85, 130)
        away_score = home_score + rng.choice([-17, -9, -3, 2, 6, 14])
        rows.append(
            GameRecord(
                event_id=str(index),
                event_start_utc=start.isoformat().replace("+00:00", "Z"),
                league=sport,
                away_team=away,
                home_team=home,
                away_score=away_score,
                home_score=home_score,
            )
        )
    return rows


# ---------------------------------------------------------------- B: the transform


def test_stretch_is_identity_below_threshold_bit_for_bit() -> None:
    for p in (0.5, 0.55, 0.61, 0.699999, 0.31, 0.4, 0.300001):
        assert top_band_logit_stretch(p, 0.70, 1.8) == p


def test_stretch_is_continuous_at_threshold() -> None:
    below = top_band_logit_stretch(0.70 - 1e-9, 0.70, 2.5)
    above = top_band_logit_stretch(0.70 + 1e-9, 0.70, 2.5)
    assert abs(above - below) < 1e-7


def test_stretch_is_monotone_and_symmetric() -> None:
    grid = [i / 200 for i in range(1, 200)]
    values = [top_band_logit_stretch(p, 0.74, 1.6) for p in grid]
    assert all(b >= a for a, b in pairwise(values))
    for p in grid:
        assert top_band_logit_stretch(1 - p, 0.74, 1.6) == pytest.approx(
            1 - top_band_logit_stretch(p, 0.74, 1.6)
        )


def test_stretch_of_one_is_the_identity_and_above_one_moves_the_favourite_out() -> None:
    for p in (0.5, 0.72, 0.81, 0.93, 0.1):
        assert top_band_logit_stretch(p, 0.70, 1.0) == pytest.approx(p, abs=1e-12)
    assert top_band_logit_stretch(0.85, 0.70, 1.5) > 0.85
    assert top_band_logit_stretch(0.15, 0.70, 1.5) < 0.15
    assert top_band_logit_stretch(0.85, 0.70, 0.6) < 0.85


def test_stretch_rejects_bad_parameters() -> None:
    for threshold in (0.5, 0.4, 1.0, 1.2):
        with pytest.raises(ValueError):
            top_band_logit_stretch(0.8, threshold, 1.5)
    for stretch in (0.0, -1.0):
        with pytest.raises(ValueError):
            top_band_logit_stretch(0.8, 0.7, stretch)


# ---------------------------------------------------------------- B: the artifact branch


def _v5_payload() -> dict:
    return json.loads(V5_PATH.read_text(encoding="utf-8"))


def _with_calibration(calibration: dict | None) -> LearnedMarketArtifact:
    payload = _v5_payload()
    if calibration is not None:
        payload["market_models"]["moneyline"]["calibration"] = calibration
    payload["artifact_hash"] = artifact_hash(payload)
    return LearnedMarketArtifact(payload)


def test_artifact_applies_top_band_stretch_to_the_raw_logistic_probability() -> None:
    plain = _with_calibration(None)
    stretched = _with_calibration(
        {"method": TOP_BAND_LOGIT_STRETCH_METHOD, "threshold": 0.72, "stretch": 1.7}
    )
    for elo_p in (0.35, 0.5, 0.62, 0.8, 0.9, 0.97):
        features = {"elo_probability": elo_p, "trend_gap": 0.1, "defensive_trend_gap": -0.2}
        raw = plain.probability("moneyline", features)
        assert stretched.probability("moneyline", features) == top_band_logit_stretch(raw, 0.72, 1.7)


def test_artifact_without_calibration_is_unchanged_on_a_feature_grid() -> None:
    model = _v5_payload()["market_models"]["moneyline"]
    artifact = LearnedMarketArtifact.load(V5_PATH)
    for elo_p in [i / 20 for i in range(1, 20)]:
        for trend in (-1.0, 0.0, 2.0):
            for defence in (-0.5, 0.0, 0.7):
                features = {"elo_probability": elo_p, "trend_gap": trend, "defensive_trend_gap": defence}
                z = model["intercept"] + sum(
                    c * features[n]
                    for c, n in zip(model["coefficients"], model["feature_names"], strict=True)
                )
                expected = min(0.999999, max(0.000001, 1.0 / (1.0 + math.exp(-z))))
                assert artifact.probability("moneyline", features) == pytest.approx(expected, abs=1e-15)


def test_artifact_rejects_bad_top_band_parameters_and_unknown_methods() -> None:
    features = {"elo_probability": 0.8, "trend_gap": 0.0, "defensive_trend_gap": 0.0}
    for bad in (
        {"method": TOP_BAND_LOGIT_STRETCH_METHOD, "threshold": 0.5, "stretch": 1.2},
        {"method": TOP_BAND_LOGIT_STRETCH_METHOD, "threshold": 1.0, "stretch": 1.2},
        {"method": TOP_BAND_LOGIT_STRETCH_METHOD, "threshold": 0.7, "stretch": 0.0},
        {"method": "no_such_method"},
    ):
        with pytest.raises(ValueError):
            _with_calibration(bad).probability("moneyline", features)


def test_existing_temperature_and_identity_paths_are_unchanged() -> None:
    features = {"elo_probability": 0.8, "trend_gap": 0.3, "defensive_trend_gap": -0.1}
    plain = _with_calibration(None).probability("moneyline", features)
    assert _with_calibration({"method": "identity"}).probability("moneyline", features) == plain
    hot = _with_calibration({"method": "temperature", "temperature": 2.0}).probability("moneyline", features)
    assert hot == pytest.approx(1.0 / (1.0 + math.exp(-_logit(plain) / 2.0)), abs=1e-12)


# ---------------------------------------------------------------- A: Elo K and the log-odds feature


@pytest.mark.parametrize("sport", ["nba", "wnba", "generic-sport"])
def test_build_elo_k_none_is_bit_identical_to_the_default(sport: str) -> None:
    games = _games(sport.upper())
    default = build_elo(games, sport)
    explicit_none = build_elo(games, sport, k=None)
    assert default.ratings == explicit_none.ratings
    assert default.k == explicit_none.k


def test_build_elo_k_override_changes_ratings_and_default_k_matches() -> None:
    games = _games()
    default = build_elo(games, "nba")
    assert default.k == 20.0
    same = build_elo(games, "nba", k=20.0)
    assert same.ratings == default.ratings
    tuned = build_elo(games, "nba", k=12.0)
    assert tuned.k == 12.0
    assert tuned.ratings != default.ratings


def test_elo_logit_matches_the_research_logit_including_the_extremes() -> None:
    assert ELO_LOGIT_PROBABILITY_FEATURE == "elo_logit_probability"
    for p in (0.0, 1e-9, 1e-6, 0.01, 0.3, 0.5, 0.64, 0.99, 1 - 1e-6, 1.0):
        assert elo_logit(p) == _logit(p)


# ---------------------------------------------------------------- A and B: serving, training rows, artifacts

A_PATH = REPO / "config" / "models" / "nba-elo-logit-v11.json"
B_PATH = REPO / "config" / "models" / "nba-elo-topband-v5.1.json"
A_ID = "nba-elo-logit-v11"
B_ID = "nba-elo-topband-v5.1"

TEAMS = ("Boston Celtics", "Miami Heat", "Denver Nuggets", "Phoenix Suns")


def _write_store(root: Path, *, target_day: str = "2026-03-20") -> list[dict]:
    """Sixty days of two NBA games per day plus the target day's game, as an on-disk FeatureStore."""
    rng = random.Random(5)
    rows: list[dict] = []
    day = datetime(2026, 1, 15, 23, 0, tzinfo=UTC)
    index = 0
    while day.date().isoformat() < target_day:
        for pair in ((0, 1), (2, 3)):
            home, away = (
                (TEAMS[pair[0]], TEAMS[pair[1]]) if rng.random() < 0.5 else (TEAMS[pair[1]], TEAMS[pair[0]])
            )
            rows.append(
                {
                    "event_id": f"hist-{index}",
                    "event_start_utc": day.isoformat().replace("+00:00", "Z"),
                    "league": "NBA",
                    "away_team": away,
                    "home_team": home,
                    "away_score": 90 + rng.randint(0, 30),
                    "home_score": 92 + rng.randint(0, 30),
                }
            )
            index += 1
        day += timedelta(days=1)
    rows.append(
        {
            "event_id": "target",
            "event_start_utc": f"{target_day}T23:00:00Z",
            "league": "NBA",
            "away_team": TEAMS[1],
            "home_team": TEAMS[0],
            "away_score": 99,
            "home_score": 104,
        }
    )
    path = root / "processed" / "nba" / "games.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return rows


class _TargetESPN:
    def __init__(self, day: str) -> None:
        self.day = day

    def scoreboard(self, league: str, game_date: str) -> dict:
        assert league == "NBA"
        return {
            "events": [
                {
                    "id": "target",
                    "date": f"{self.day}T23:00:00Z",
                    "competitions": [
                        {
                            "competitors": [
                                {"homeAway": "away", "team": {"displayName": TEAMS[1]}},
                                {"homeAway": "home", "team": {"displayName": TEAMS[0]}},
                            ]
                        }
                    ],
                }
            ]
        }


def _artifact_file(tmp_path: Path, name: str, *, feature: str, extra: dict | None = None) -> Path:
    from model_prediction.models.learned_market import build_artifact

    payload = build_artifact(
        sport="nba",
        model_version=name,
        market_models={
            "moneyline": {
                "feature_names": [feature],
                "coefficients": [1.1],
                "intercept": -0.4,
                "confidence_threshold": 0.54,
                "positive_class": "home",
            }
        },
        training={"market_inputs_used": False},
        qualification={"qualified": False},
    )
    payload.update(extra or {})
    payload["artifact_hash"] = artifact_hash(payload)
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _slate(tmp_path: Path, artifact_path: Path, *, day: str = "2026-03-20"):
    from model_prediction.features.base import FeatureStore
    from model_prediction.learned_forward import build_learned_moneyline_slate

    candidates, skipped, scheduled = build_learned_moneyline_slate(
        sport="nba",
        game_date=day,
        store=FeatureStore(tmp_path),
        client=_TargetESPN(day),
        artifact_path=artifact_path,
        observed_at=datetime(2026, 3, 20, 12, tzinfo=UTC),
        minimum_team_history_games=10,
    )
    assert scheduled == 1 and skipped == [] and len(candidates) == 1
    return candidates[0]


def test_serving_passes_the_artifact_elo_k_only_when_it_has_one(tmp_path: Path, monkeypatch) -> None:
    from model_prediction import learned_forward

    _write_store(tmp_path)
    seen: list[dict] = []
    real = learned_forward.build_elo

    def spy(history, sport, **kwargs):
        seen.append(kwargs)
        return real(history, sport, **kwargs)

    monkeypatch.setattr(learned_forward, "build_elo", spy)
    plain = _artifact_file(tmp_path, "plain-v1", feature="elo_probability")
    tuned = _artifact_file(tmp_path, "tuned-v1", feature="elo_probability", extra={"elo_k": 7.0})
    _slate(tmp_path, plain)
    learned_forward._slate_cache.clear()
    _slate(tmp_path, tuned)
    assert "k" not in seen[0]
    assert seen[1]["k"] == 7.0


def test_elo_logit_feature_is_inert_unless_an_artifact_lists_it(tmp_path: Path) -> None:
    _write_store(tmp_path)
    plain = _slate(tmp_path, _artifact_file(tmp_path, "plain-v2", feature="elo_probability"))
    assert ELO_LOGIT_PROBABILITY_FEATURE not in plain.feature_basis
    logit_artifact = _artifact_file(tmp_path, "logit-v2", feature=ELO_LOGIT_PROBABILITY_FEATURE)
    candidate = _slate(tmp_path, logit_artifact)
    assert candidate.feature_basis[ELO_LOGIT_PROBABILITY_FEATURE] == pytest.approx(
        elo_logit(candidate.feature_basis["elo_probability"]), abs=1e-9
    )


def test_train_serve_parity_for_the_elo_logit_feature_and_the_per_artifact_k(tmp_path: Path) -> None:
    """A walk-forward training row and the served slate for the same game must carry the same numbers."""
    from model_prediction import learned_forward
    from model_prediction.features.base import FeatureStore
    from model_prediction.validation import build_walk_forward_rows

    _write_store(tmp_path)
    settings = {"elo_k": 7.0, "home_advantage": 90.0, "offseason_regression": 0.65}
    path = _artifact_file(tmp_path, "parity-v1", feature=ELO_LOGIT_PROBABILITY_FEATURE, extra=settings)
    served = _slate(tmp_path, path)
    rows = build_walk_forward_rows(
        FeatureStore(tmp_path),
        "nba",
        elo_k=settings["elo_k"],
        elo_home_advantage=settings["home_advantage"],
        elo_offseason_regression=settings["offseason_regression"],
    )
    row = next(r for r in rows if r.event_id == "target")
    assert served.feature_basis["elo_probability"] == pytest.approx(row.elo_probability, abs=1e-9)
    assert served.feature_basis[ELO_LOGIT_PROBABILITY_FEATURE] == pytest.approx(
        row.elo_logit_probability, abs=1e-9
    )
    assert row.elo_logit_probability == elo_logit(row.elo_probability)
    # The override matters: the same game without the settings gets a different Elo.
    default_row = next(
        r for r in build_walk_forward_rows(FeatureStore(tmp_path), "nba") if r.event_id == "target"
    )
    assert default_row.elo_probability != pytest.approx(row.elo_probability, abs=1e-6)
    learned_forward._slate_cache.clear()


def test_walk_forward_rows_are_unchanged_for_existing_callers(tmp_path: Path) -> None:
    from model_prediction.features.base import FeatureStore
    from model_prediction.validation import ValidationRow, build_walk_forward_rows

    _write_store(tmp_path)
    store = FeatureStore(tmp_path)
    default = build_walk_forward_rows(store, "nba")
    explicit = build_walk_forward_rows(
        store, "nba", elo_k=None, elo_home_advantage=None, elo_offseason_regression=None
    )
    assert default == explicit
    assert ValidationRow.__dataclass_fields__["elo_logit_probability"].default == 0.0
    # new fields are only ever appended with a default, so positional callers keep working
    assert list(ValidationRow.__dataclass_fields__)[-2:] == [
        "elo_logit_probability",
        "home_favouritism_points",
    ]
    assert ValidationRow("2026-02-01", "end", 0, 0.5, 0, 1, 1, False, False).home_favouritism_points == (
        ValidationRow.__dataclass_fields__["home_favouritism_points"].default
    )
    # An existing positional construction still works and the new field keeps its default.
    assert ValidationRow("2026-02-01", "end", 0, 0.5, 0, 1, 1, False, False).elo_logit_probability == 0.0


def test_a_artifact_is_not_capped_the_way_v5_is() -> None:
    """The defect the research found: v5's formula cannot reach the top band; A's can."""
    a = LearnedMarketArtifact.load(A_PATH)
    v5 = LearnedMarketArtifact.load(V5_PATH)
    elo_p = 0.92
    a_p = a.probability("moneyline", {ELO_LOGIT_PROBABILITY_FEATURE: elo_logit(elo_p)})
    v5_p = v5.probability(
        "moneyline", {"elo_probability": elo_p, "trend_gap": 0.0, "defensive_trend_gap": 0.0}
    )
    assert a_p > 0.84
    assert v5_p < 0.84


def test_artifacts_load_and_both_hash_conventions_agree() -> None:
    from model_prediction.production_registry import compute_artifact_hash

    for path, model_id in ((A_PATH, A_ID), (B_PATH, B_ID)):
        raw = json.loads(path.read_text(encoding="utf-8"))
        artifact = LearnedMarketArtifact.load(path)
        assert artifact.version == model_id
        assert raw["artifact_hash"] == artifact_hash(raw) == compute_artifact_hash(raw)
        assert artifact.qualified is False
        assert raw["market_models"]["moneyline"]["positive_class"] == "home"
    a_raw = json.loads(A_PATH.read_text(encoding="utf-8"))
    assert {k: a_raw[k] for k in ("elo_k", "home_advantage", "offseason_regression")} == {
        "elo_k": 10.0,
        "home_advantage": 90.0,
        "offseason_regression": 0.65,
    }
    # offseason_gap_days is left off on purpose: it would also switch TrendEngine's game counting.
    assert "offseason_gap_days" not in a_raw


def test_b_artifact_is_v5_plus_a_bound_top_band_stretch() -> None:
    v5_raw = _v5_payload()
    b_raw = json.loads(B_PATH.read_text(encoding="utf-8"))
    block = {k: v for k, v in b_raw["market_models"]["moneyline"].items() if k != "calibration"}
    assert block == v5_raw["market_models"]["moneyline"]
    assert b_raw["parent_artifact_hash"] == v5_raw["artifact_hash"]
    assert b_raw["parent_model_version"] == "nba-elo-trend-lr-v5"
    calibration = b_raw["market_models"]["moneyline"]["calibration"]
    assert calibration["method"] == TOP_BAND_LOGIT_STRETCH_METHOD
    b = LearnedMarketArtifact.load(B_PATH)
    v5 = LearnedMarketArtifact.load(V5_PATH)
    for elo_p in (0.3, 0.45, 0.5, 0.58, 0.66, 0.74, 0.82, 0.9, 0.96):
        features = {"elo_probability": elo_p, "trend_gap": 0.05, "defensive_trend_gap": -0.1}
        base = v5.probability("moneyline", features)
        got = b.probability("moneyline", features)
        assert got == top_band_logit_stretch(base, calibration["threshold"], calibration["stretch"])
        if max(base, 1 - base) < calibration["threshold"]:
            assert got == base
    assert b.probability(
        "moneyline", {"elo_probability": 0.96, "trend_gap": 0, "defensive_trend_gap": 0}
    ) > v5.probability("moneyline", {"elo_probability": 0.96, "trend_gap": 0, "defensive_trend_gap": 0})


def test_v5_artifact_file_is_untouched() -> None:
    assert (
        _v5_payload()["artifact_hash"] == "4f4ad2d7dce2b4413a6956432457139a0c9ee122e361d45badb0549ab2723340"
    )


# ---------------------------------------------------------------- Flat-only logger and the forecast hook


class _FakeFlatLedger:
    """Append-only stand-in for the Flat ledger with the real duplicate rule (event, market, book, model)."""

    def __init__(self) -> None:
        self.rows: list[dict] = []

    def exposure(self, request, now=None, canonical_team_ids=None):
        return None

    def append_evaluated(self, request, eligibility, now=None):
        from model_prediction.ledger import DuplicatePickError

        key = (request.event_id, request.market_type.value, request.sportsbook, request.model_version)
        for row in self.rows:
            if row["key"] == key:
                raise DuplicatePickError(row["pick_id"])
        row = {
            "key": key,
            "pick_id": f"pick-{len(self.rows)}",
            "model_version": request.model_version,
            "model_artifact_hash": request.model_artifact_hash,
            "event_id": request.event_id,
            "selection": request.selection,
            "model_probability": request.model_probability,
            "qualified": eligibility.qualified,
            "reason_code": eligibility.reason_code,
            "sportsbook": request.sportsbook,
        }
        self.rows.append(row)
        return row


class _FakeEntities:
    version = "test-entities"

    def resolve(self, league, team, start):
        from types import SimpleNamespace

        return SimpleNamespace(canonical_team_id=f"{league}:{team}")


class _FakeProductionRegistry:
    def __init__(self, ids: list[str], champion_id: str = "nba-elo-trend-lr-v5") -> None:
        from types import SimpleNamespace

        self.ids = ids
        self._champion = SimpleNamespace(model_id=champion_id)

    def challengers_for(self, sport: str, market: str):
        from types import SimpleNamespace

        assert (sport, market) == ("NBA", "moneyline")
        return [SimpleNamespace(model_id=model_id) for model_id in self.ids]

    def champion(self, sport: str, market: str):
        return self._champion


def _candidate(model_id: str, event_id: str = "401"):
    """A candidate whose replay snapshot is real, so PickRequest validation exercises the true contract."""
    from model_prediction.learned_forward import LearnedForwardCandidate
    from model_prediction.learned_replay import build_snapshot

    path = REPO / "config" / "models" / f"{model_id}.json"
    artifact = LearnedMarketArtifact.load(path)
    basis = {"elo_probability": 0.6, "trend_gap": 0.1, "defensive_trend_gap": -0.2}
    features = (
        {ELO_LOGIT_PROBABILITY_FEATURE: elo_logit(0.6)}
        if ELO_LOGIT_PROBABILITY_FEATURE in artifact.raw["market_models"]["moneyline"]["feature_names"]
        else dict(basis)
    )
    home = artifact.probability("moneyline", features)
    assert home >= 0.5
    snapshot = build_snapshot(
        artifact,
        features,
        event_id=event_id,
        observed_at_utc="2026-11-29T20:00:00+00:00",
        event_start_utc="2026-11-30T00:30:00+00:00",
        base_home_probability=home,
        served_home_probability=home,
        adjustment={"method": "identity", "applied": False, "reason": "not_applicable"},
    )
    return LearnedForwardCandidate(
        event_id=event_id,
        event_start_utc="2026-11-30T00:30:00+00:00",
        away_team="Miami Heat",
        home_team="Boston Celtics",
        market_type="moneyline",
        selection="home",
        model_probability=round(home, 6),
        home_probability=round(home, 6),
        confidence_threshold=0.5254,
        call=True,
        action="CALL",
        reason="CALL_LEARNED_CONFIDENCE",
        model_version=model_id,
        model_artifact_hash=artifact.hash,
        model_qualified=False,
        feature_basis={**basis, **features},
        feature_snapshot_hash="f" * 64,
        model_input_snapshot=snapshot,
    )


@pytest.fixture
def challenger_env(monkeypatch, tmp_path):
    """The logger module with its slate, quote and registry dependencies replaced by recording fakes."""
    from model_prediction.cli import forecast as forecast_module
    from model_prediction.cli import forecast_nba_moneyline_challengers as module

    state = {
        "routed": ["nba-elo-logit-v11", "nba-elo-topband-v5.1"],
        "slate_calls": [],
        "slate_raises": set(),
        "quote": {
            "executable_ask": 0.58,
            "timestamp_valid": True,
            "observed_at_utc": "2026-11-29T20:00:00+00:00",
            "market_slug": "nba-bos-mia",
            "no_vig_probability": 0.57,
        },
        "champion_id": "nba-ml-v13",
        "parent_hash_override": None,
    }

    def fake_load(_cls, _root):
        return _FakeProductionRegistry(state["routed"], state["champion_id"])

    def fake_slate(**kwargs):
        model_id = Path(kwargs["artifact_path"]).stem
        state["slate_calls"].append(model_id)
        if model_id in state["slate_raises"]:
            raise RuntimeError("boom")
        return [_candidate(model_id)], [], 1

    def fake_quote(data_root, sport, date, candidate):
        return dict(state["quote"]) if state["quote"] is not None else None

    real_load_exact = forecast_module._load_exact_artifact_contract

    def fake_exact(model_id):
        payload, error = real_load_exact(model_id)
        if model_id == "nba-elo-trend-lr-v5" and state["parent_hash_override"] and payload is not None:
            payload = dict(payload, artifact_hash=state["parent_hash_override"])
        return payload, error

    def fake_eligibility(request, registry, bans, exposure, policy, **kwargs):
        from model_prediction.eligibility import EligibilityResult

        return EligibilityResult(
            qualified=True,
            decision="CALL",
            reason_code="CALL",
            units=1.0,
            confidence_score=1,
            edge=0.0,
            adjusted_edge=0.0,
            away_team=None,
            home_team=None,
        )

    monkeypatch.setattr(module.ProductionModelRegistry, "load", classmethod(fake_load))
    monkeypatch.setattr(module, "build_learned_moneyline_slate", fake_slate)
    monkeypatch.setattr(module, "match_executable_quote", fake_quote)
    monkeypatch.setattr(module, "evaluate_eligibility", fake_eligibility)
    monkeypatch.setattr(module, "unit_policy", lambda config: None)
    monkeypatch.setattr(module, "ledger_path", lambda config: tmp_path / "ledger.xlsx")
    monkeypatch.setattr(module, "ESPNClient", lambda: object())
    monkeypatch.setattr(
        forecast_module,
        "_canonical_market_snapshot_lineage",
        lambda quote, path: {
            "market_quote_observed_at_utc": quote["observed_at_utc"],
            "market_quote_timestamp_valid": True,
            "market_quote_source": "polymarket_us",
            "market_quote_provenance": "decision_time_executable_quote",
            "market_quote_reconstructed": False,
            "market_snapshot_hash": "a" * 64,
            "market_snapshot_archive_path": str(path),
            "market_snapshot_record_id": "a" * 64,
        },
    )
    monkeypatch.setattr(forecast_module, "_load_exact_artifact_contract", fake_exact)
    state["module"] = module
    state["config"] = {"models": {"NBA": {"minimum_team_history_games": 8}}}
    state["observed_at"] = datetime(2026, 11, 29, 21, 0, tzinfo=UTC)
    return state


def _log(env, ledger, **overrides):
    kwargs = {
        "args_date": "2026-11-29",
        "config": env["config"],
        "registry": _FakeEntities(),
        "bans": object(),
        "flat_ledger": ledger,
        "observed_at": env["observed_at"],
    }
    kwargs.update(overrides)
    return env["module"].log_nba_moneyline_challengers(**kwargs)


def test_logger_writes_one_flat_row_per_game_per_challenger_under_its_own_id(challenger_env) -> None:
    ledger = _FakeFlatLedger()
    result = _log(challenger_env, ledger)
    assert result["status"] == "ok"
    for entry in result["challengers"].values():
        assert entry["skipped"] == [] and entry["status"] == "ok", entry
    assert sorted(row["model_version"] for row in ledger.rows) == [
        "nba-elo-logit-v11",
        "nba-elo-topband-v5.1",
    ]
    for row in ledger.rows:
        payload = json.loads(
            (REPO / "config" / "models" / f"{row['model_version']}.json").read_text(encoding="utf-8")
        )
        assert row["model_artifact_hash"] == payload["artifact_hash"]
        assert row["qualified"] is False and row["reason_code"] == "PAPER_CALL_MODEL_UNVALIDATED"
        assert row["sportsbook"] == "polymarket_us"
    for model_id in ("nba-elo-logit-v11", "nba-elo-topband-v5.1"):
        assert result["challengers"][model_id]["logged"] == 1
        assert result["challengers"][model_id]["logged_event_ids"] == ["401"]


def test_logger_follows_the_route_and_only_the_route(challenger_env) -> None:
    challenger_env["routed"] = ["nba-elo-topband-v5.1"]
    ledger = _FakeFlatLedger()
    _log(challenger_env, ledger)
    assert challenger_env["slate_calls"] == ["nba-elo-topband-v5.1"]
    assert [row["model_version"] for row in ledger.rows] == ["nba-elo-topband-v5.1"]


def test_empty_route_logs_nothing_and_says_so(challenger_env) -> None:
    challenger_env["routed"] = []
    ledger = _FakeFlatLedger()
    result = _log(challenger_env, ledger)
    assert result == {"status": "no_challengers_routed", "challengers": {}}
    assert ledger.rows == [] and challenger_env["slate_calls"] == []


def test_game_without_a_valid_quote_is_skipped_with_the_reason_code(challenger_env) -> None:
    challenger_env["quote"] = None
    ledger = _FakeFlatLedger()
    result = _log(challenger_env, ledger)
    assert ledger.rows == []
    for entry in result["challengers"].values():
        assert entry["logged"] == 0
        assert entry["skipped"] == [{"event_id": "401", "reason": "NO_CALL_MONEYLINE_QUOTE_UNAVAILABLE"}]


def test_a_rerun_is_a_duplicate_skip_and_is_not_counted_as_logged(challenger_env) -> None:
    ledger = _FakeFlatLedger()
    first = _log(challenger_env, ledger)
    second = _log(challenger_env, ledger)
    assert len(ledger.rows) == 2
    for model_id in ("nba-elo-logit-v11", "nba-elo-topband-v5.1"):
        assert first["challengers"][model_id]["logged"] == 1
        assert second["challengers"][model_id]["logged"] == 0
        assert second["challengers"][model_id]["logged_event_ids"] == []
        skipped = second["challengers"][model_id]["skipped"]
        assert [s["reason"] for s in skipped] == ["duplicate"] and skipped[0]["existing_pick_id"].startswith(
            "pick-"
        )


def test_topband_parent_hash_is_checked_against_v5_not_the_current_champion(challenger_env) -> None:
    # The NBA moneyline champion moved to nba-ml-v13 on 2026-12-12; topband still extends v5's
    # artifact, so a different serving champion must not block it.
    challenger_env["champion_id"] = "nba-ml-v13"
    ledger = _FakeFlatLedger()
    result = _log(challenger_env, ledger)
    entry = result["challengers"]["nba-elo-topband-v5.1"]
    assert entry["status"] == "ok" and entry["logged"] == 1
    assert "nba-elo-topband-v5.1" in challenger_env["slate_calls"]


def test_a_parent_hash_mismatch_blocks_the_child_and_still_logs_the_independent_challenger(
    challenger_env,
) -> None:
    challenger_env["parent_hash_override"] = "0" * 64
    ledger = _FakeFlatLedger()
    result = _log(challenger_env, ledger)
    blocked = result["challengers"]["nba-elo-topband-v5.1"]
    assert blocked["status"] == "blocked" and blocked["reason"].startswith(
        "NO_CALL_PARENT_ARTIFACT_HASH_MISMATCH"
    )
    assert blocked["logged"] == 0
    assert [row["model_version"] for row in ledger.rows] == ["nba-elo-logit-v11"]
    assert "nba-elo-topband-v5.1" not in challenger_env["slate_calls"]


def test_one_challenger_failing_leaves_the_other_challengers_rows(challenger_env) -> None:
    challenger_env["slate_raises"] = {"nba-elo-logit-v11"}
    ledger = _FakeFlatLedger()
    result = _log(challenger_env, ledger)
    assert result["challengers"]["nba-elo-logit-v11"]["status"] == "error"
    assert result["challengers"]["nba-elo-logit-v11"]["logged"] == 0
    assert [row["model_version"] for row in ledger.rows] == ["nba-elo-topband-v5.1"]


def test_force_decides_each_game_just_before_its_own_start(challenger_env) -> None:
    challenger_env["observed_at"] = datetime(2026, 11, 29, 0, 0, tzinfo=UTC)
    ledger = _FakeFlatLedger()
    result = _log(challenger_env, ledger, force=True)
    assert result["challengers"]["nba-elo-logit-v11"]["logged"] == 1


def test_best_effort_wrapper_never_raises(challenger_env, monkeypatch) -> None:
    module = challenger_env["module"]

    def explode(**kwargs):
        raise RuntimeError("registry unreadable")

    monkeypatch.setattr(module, "log_nba_moneyline_challengers", explode)
    result = module.run_nba_moneyline_challengers_best_effort(args_date="2026-11-29")
    assert result["status"] == "error" and "registry unreadable" in result["reason"]


class _EmptyESPN:
    def scoreboard(self, league, game_date):
        return {"events": []}


def _hook_config(tmp_path: Path) -> dict:
    return {
        "models": {
            "NBA": {
                "production_artifact": "config/models/nba-elo-trend-lr-v5.json",
                "minimum_team_history_games": 8,
                "daily_forecast_enabled": True,
            }
        },
        "project": {"ledger_path": str(tmp_path / "ledger.xlsx")},
    }


def _run_champion_flat_pass(
    monkeypatch, tmp_path, *, flat_mode: bool, log: bool, sport: str = "nba", bans: object | None = object()
):
    from model_prediction.cli import forecast as forecast_module

    monkeypatch.setattr(forecast_module, "build_learned_moneyline_slate", lambda **kw: ([], [], 0))
    monkeypatch.setattr(forecast_module, "build_nba_ml_v13_slate", lambda **kw: ([], [], 0))
    monkeypatch.setattr(forecast_module, "_load_market_residual_model", lambda config: None)
    monkeypatch.setattr(forecast_module, "is_sport_daily_enabled", lambda config, name: True)
    monkeypatch.setattr(forecast_module, "ledger_path", lambda config: tmp_path / "ledger.xlsx")
    monkeypatch.setattr(forecast_module, "ESPNClient", lambda: _EmptyESPN())
    return forecast_module._forecast_learned_sport(
        sport,
        "2026-11-29",
        log,
        _hook_config(tmp_path),
        _FakeEntities(),
        bans,
        _FakeFlatLedger(),
        flat_mode=flat_mode,
        observed_at=datetime(2026, 11, 29, 21, 0, tzinfo=UTC),
    )


def test_hook_adds_only_the_challenger_key_in_nba_flat_logging_and_survives_an_empty_slate(
    monkeypatch, tmp_path
) -> None:
    from model_prediction.cli import forecast as forecast_module

    seen: list[dict] = []

    def record(**kwargs):
        seen.append(kwargs)
        return {"status": "ok", "challengers": {}}

    monkeypatch.setattr(forecast_module, "run_nba_moneyline_challengers_best_effort", record)
    not_logging = _run_champion_flat_pass(monkeypatch, tmp_path, flat_mode=True, log=False)
    assert "moneyline_challengers" not in not_logging and seen == []
    baseline = _run_champion_flat_pass(monkeypatch, tmp_path, flat_mode=True, log=True, bans=None)
    assert "moneyline_challengers" not in baseline and seen == []
    main_pass = _run_champion_flat_pass(monkeypatch, tmp_path, flat_mode=False, log=True)
    assert "moneyline_challengers" not in main_pass and seen == []
    flat = _run_champion_flat_pass(monkeypatch, tmp_path, flat_mode=True, log=True)
    # The slate is empty here (nothing for the champion to log), and the hook still runs and cannot fail the pass.
    assert flat["moneyline_challengers"] == {"status": "ok", "challengers": {}}
    assert {key: value for key, value in flat.items() if key != "moneyline_challengers"} == baseline
    assert seen[0]["args_date"] == "2026-11-29" and seen[0]["force"] is False
    assert seen[0]["observed_at"] == datetime(2026, 11, 29, 21, 0, tzinfo=UTC)
    assert "data_root" not in seen[0]


def test_hook_keeps_the_champions_result_even_when_the_challenger_logger_raises(
    monkeypatch, tmp_path
) -> None:
    from model_prediction.cli import forecast as forecast_module

    def explode(**kwargs):
        raise RuntimeError("challenger logger blew up")

    monkeypatch.setattr(forecast_module, "run_nba_moneyline_challengers_best_effort", explode)
    baseline = _run_champion_flat_pass(monkeypatch, tmp_path, flat_mode=True, log=True, bans=None)
    flat = _run_champion_flat_pass(monkeypatch, tmp_path, flat_mode=True, log=True)
    assert {key: value for key, value in flat.items() if key != "moneyline_challengers"} == baseline
    assert flat["moneyline_challengers"]["status"] == "error"


def test_hook_does_not_run_for_other_sports(monkeypatch, tmp_path) -> None:
    from model_prediction.cli import forecast as forecast_module

    calls: list[dict] = []
    monkeypatch.setattr(
        forecast_module, "run_nba_moneyline_challengers_best_effort", lambda **kw: calls.append(kw) or {}
    )
    config = _hook_config(tmp_path)
    config["models"]["WNBA"] = dict(config["models"]["NBA"])
    config["models"]["WNBA"]["production_artifact"] = "config/models/wnba-elo-trend-lr-v4.json"
    monkeypatch.setattr(forecast_module, "build_learned_moneyline_slate", lambda **kw: ([], [], 0))
    monkeypatch.setattr(forecast_module, "build_nba_ml_v13_slate", lambda **kw: ([], [], 0))
    monkeypatch.setattr(forecast_module, "_load_market_residual_model", lambda config: None)
    monkeypatch.setattr(forecast_module, "is_sport_daily_enabled", lambda config, name: True)
    monkeypatch.setattr(forecast_module, "ledger_path", lambda config: tmp_path / "ledger.xlsx")
    monkeypatch.setattr(forecast_module, "ESPNClient", lambda: _EmptyESPN())
    result = forecast_module._forecast_learned_sport(
        "wnba",
        "2026-11-29",
        True,
        config,
        _FakeEntities(),
        object(),
        _FakeFlatLedger(),
        flat_mode=True,
        observed_at=datetime(2026, 11, 29, 21, 0, tzinfo=UTC),
    )
    assert "moneyline_challengers" not in result and calls == []
