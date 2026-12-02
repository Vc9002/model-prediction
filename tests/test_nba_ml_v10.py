"""Synthetic tests for the nba-ml-v10 feature path (quick 261202-ijd)."""

from __future__ import annotations

import ast
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from model_prediction.domain import EASTERN
from model_prediction.features.base import GameRecord
from model_prediction.features.schedule_load import team_schedule_load
from model_prediction.models import nba_ml_v10 as m

TEAMS = [f"Team {i}" for i in range(6)]


def _record(
    event_id: str,
    day: date,
    home: str,
    away: str,
    hs: int,
    aws: int,
    season: int | None,
    season_type: str = "regular-season",
    hour: int = 23,
) -> GameRecord:
    start = datetime(day.year, day.month, day.day, hour, 30, tzinfo=UTC)
    return GameRecord(
        event_id=event_id,
        event_start_utc=start.strftime("%Y-%m-%dT%H:%MZ"),
        league="NBA",
        away_team=away,
        home_team=home,
        away_score=aws,
        home_score=hs,
        season_type=season_type,
        season_year=season,
    )


def make_history(
    seasons: list[int], days: int = 60, with_season_year: bool = True, postseason_days: int = 0
) -> list[GameRecord]:
    """Three games a day among six teams, deterministic scores."""
    out: list[GameRecord] = []
    n = 0
    for s in seasons:
        first = date(s - 1, 10, 20)
        for d in range(days + postseason_days):
            day = first + timedelta(days=d)
            stype = "regular-season" if d < days else "post-season"
            order = TEAMS[d % 6 :] + TEAMS[: d % 6]
            for k in range(3):
                home, away = order[2 * k], order[2 * k + 1]
                n += 1
                hs = 100 + (n * 7) % 21
                aws = 98 + (n * 11) % 19
                if stype == "post-season":
                    hs, aws = 150, 140  # a recognisable postseason total
                out.append(_record(f"e{n}", day, home, away, hs, aws, s if with_season_year else None, stype))
    return sorted(out, key=lambda g: g.start)


def _target(day: date, home: str = "Team 0", away: str = "Team 1", season: int | None = 2024) -> m.TargetGame:
    start = datetime(day.year, day.month, day.day, 23, 30, tzinfo=UTC)
    return m.TargetGame("t1", start.strftime("%Y-%m-%dT%H:%MZ"), home, away, "regular-season", season)


def _before(history: list[GameRecord], day: date) -> list[GameRecord]:
    cutoff = datetime.combine(day, datetime.min.time(), tzinfo=EASTERN)
    return [g for g in history if g.start < cutoff]


def test_feature_names_pinned() -> None:
    assert len(m.FEATURE_NAMES) == 31
    assert len(set(m.FEATURE_NAMES)) == 31
    assert m.FEATURE_NAMES[0] == "elo_diff"
    assert m.FEATURE_NAMES[-1] == "days_into_season"
    assert m.LINE_AWARE_FEATURE_NAMES == (*m.FEATURE_NAMES, "line_margin", "line_total_rel")


def test_pit_violation_at_and_after_the_cutoff() -> None:
    history = make_history([2022, 2023, 2024])
    target_day = date(2024, 1, 10)
    early = _before(history, target_day)
    m.day_features(early, [_target(target_day)], target_day.isoformat())  # no raise
    midnight = datetime.combine(target_day, datetime.min.time(), tzinfo=EASTERN)
    at_cutoff = GameRecord(
        "x1",
        midnight.astimezone(UTC).strftime("%Y-%m-%dT%H:%MZ"),
        "NBA",
        "Team 1",
        "Team 0",
        100,
        101,
        "regular-season",
        2024,
    )
    with pytest.raises(m.PITViolationError):
        m.day_features([*early, at_cutoff], [_target(target_day)], target_day.isoformat())
    later = _record("x2", target_day + timedelta(days=1), "Team 0", "Team 1", 100, 90, 2024)
    with pytest.raises(m.PITViolationError):
        m.day_features([*early, later], [_target(target_day)], target_day.isoformat())
    just_before = datetime.combine(target_day, datetime.min.time(), tzinfo=EASTERN) - timedelta(minutes=1)
    ok = GameRecord(
        "x3",
        just_before.astimezone(UTC).strftime("%Y-%m-%dT%H:%MZ"),
        "NBA",
        "Team 1",
        "Team 0",
        100,
        101,
        "regular-season",
        2024,
    )
    m.day_features([*early, ok], [_target(target_day)], target_day.isoformat())  # a minute before is allowed


def test_window_membership_and_season_rules() -> None:
    history = make_history([2021, 2022, 2023, 2024])
    day = date(2024, 1, 5)
    rows, calls = m.day_features(_before(history, day), [_target(day)], day.isoformat())
    assert not calls
    row = rows[0]
    in_window = [g for g in _before(history, day) if (g.season_year or 0) >= 2022]
    assert row.window_games == len(in_window)  # season 2021 (Y-3) excluded, 2022 (Y-2) included
    assert row.window_min_season == 2022
    # date rule when season_year is missing: ET month >= 8 gives year + 1
    assert m.season_of(datetime(2020, 10, 15, 23, tzinfo=UTC)) == 2021
    assert m.season_of(datetime(2021, 3, 15, 23, tzinfo=UTC)) == 2021
    # the bubble: an October-2020 game with season_year 2020 stays in season 2020
    assert m.season_of(datetime(2020, 10, 5, 23, tzinfo=UTC), 2020) == 2020
    no_year = make_history([2021, 2022, 2023, 2024], with_season_year=False)
    rows2, calls2 = m.day_features(_before(no_year, day), [_target(day, season=None)], day.isoformat())
    assert not calls2 and rows2[0].window_games == row.window_games


def test_no_call_reasons_and_precedence() -> None:
    day = date(2024, 1, 5)
    # incomplete: no game of season <= 2021 in history
    short = make_history([2023, 2024])
    _, calls = m.day_features(_before(short, day), [_target(day)], day.isoformat())
    assert [c.reason for c in calls] == [m.NO_CALL_WINDOW_INCOMPLETE]
    # thin: complete (a 2021 game exists) but fewer than 300 regular-season games in the window
    thin = [*make_history([2021], days=1), *make_history([2022, 2023, 2024], days=20)]
    thin.sort(key=lambda g: g.start)
    _, calls = m.day_features(_before(thin, day), [_target(day)], day.isoformat())
    assert [c.reason for c in calls] == [m.NO_CALL_THIN_HISTORY]
    # incomplete wins over thin
    both = make_history([2024], days=5)
    _, calls = m.day_features(_before(both, date(2024, 12, 1)), [_target(date(2024, 12, 1))], "2024-12-01")
    assert calls[0].reason == m.NO_CALL_WINDOW_INCOMPLETE
    # team unseen: a team with no game in the window
    full = make_history([2021, 2022, 2023, 2024])
    rows, calls = m.day_features(
        _before(full, day), [_target(day, home="Team 0", away="Nowhere")], day.isoformat()
    )
    assert not rows and [c.reason for c in calls] == [m.NO_CALL_TEAM_UNSEEN]
    assert set(m.NO_CALL_REASONS) == {
        m.NO_CALL_WINDOW_INCOMPLETE,
        m.NO_CALL_THIN_HISTORY,
        m.NO_CALL_TEAM_UNSEEN,
    }


def test_vector_length_and_order() -> None:
    history = make_history([2021, 2022, 2023, 2024])
    day = date(2024, 1, 5)
    rows, _ = m.day_features(_before(history, day), [_target(day)], day.isoformat())
    values = rows[0].values
    assert len(values) == len(m.FEATURE_NAMES)
    named = dict(zip(m.FEATURE_NAMES, values, strict=True))
    assert named["postseason"] == 0.0
    assert named["league_total_baseline"] == rows[0].league_total_baseline
    assert named["days_into_season"] == float((day - date(2023, 10, 20)).days)
    assert all(isinstance(v, float) for v in values)


def test_target_has_no_score_fields_and_scores_cannot_matter() -> None:
    assert not {"home_score", "away_score", "margin", "total"} & set(m.TargetGame.__dataclass_fields__)
    history = make_history([2021, 2022, 2023, 2024])
    day = date(2024, 1, 5)
    a = _record("g", day, "Team 0", "Team 1", 90, 120, 2024)
    b = _record("g", day, "Team 0", "Team 1", 140, 80, 2024)
    assert m.target_from_record(a) == m.target_from_record(b)
    ra, _ = m.day_features(_before(history, day), [m.target_from_record(a)], day.isoformat())
    rb, _ = m.day_features(_before(history, day), [m.target_from_record(b)], day.isoformat())
    assert ra[0].values == rb[0].values


def test_total_baseline_uses_last_300_regular_season_games() -> None:
    history = make_history([2021, 2022, 2023, 2024], postseason_days=3)
    # the dataset has postseason games with total 290 inside seasons 2022..2024
    day = date(2024, 6, 20)
    rows, _ = m.day_features(_before(history, day), [_target(day)], day.isoformat())
    window = [g for g in _before(history, day) if (g.season_year or 0) >= 2022]
    regular = [g for g in window if g.season_type == "regular-season"][-300:]
    assert rows[0].league_total_baseline == pytest.approx(sum(g.total for g in regular) / 300)
    assert rows[0].league_total_baseline < 250  # postseason totals of 290 are ignored


def test_rest_and_back_to_back_match_schedule_load() -> None:
    history = make_history([2021, 2022, 2023, 2024])
    day = date(2024, 1, 5)
    hist = _before(history, day)
    target = _target(day)
    rows, _ = m.day_features(hist, [target], day.isoformat())
    named = dict(zip(m.FEATURE_NAMES, rows[0].values, strict=True))
    window = [g for g in hist if (g.season_year or 0) >= 2022]
    h = team_schedule_load(window, "Team 0", target.start)
    a = team_schedule_load(window, "Team 1", target.start)
    assert named["home_rest_days"] == h.rest_days_capped
    assert named["away_rest_days"] == a.rest_days_capped
    assert named["home_b2b"] == float(h.back_to_back)
    assert named["away_b2b"] == float(a.back_to_back)
    assert named["home_games_last_7"] == h.games_last_7_days
    assert named["away_games_last_7"] == a.games_last_7_days


def test_postgame_elo_canary_differs_from_the_real_feature() -> None:
    history = make_history([2021, 2022, 2023, 2024])
    day = date(2024, 1, 5)
    rec = _record("g", day, "Team 0", "Team 1", 150, 80, 2024)
    hist = _before(history, day)
    rows, _ = m.day_features(hist, [m.target_from_record(rec)], day.isoformat())
    post = m.postgame_elo_diffs(hist, [rec], day.isoformat())["g"]
    assert post is not None and post > rows[0].values[0]  # a big home win raises the home rating


def test_no_other_module_imports_nba_ml_v10() -> None:
    src = Path(__file__).resolve().parents[1] / "src" / "model_prediction"
    me = src / "models" / "nba_ml_v10.py"
    offenders: list[str] = []
    for path in src.rglob("*.py"):
        if path == me:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.ImportFrom):
                names = [node.module or "", *[a.name for a in node.names]]
            elif isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            if any("nba_ml_v10" in n for n in names):
                offenders.append(str(path.relative_to(src)))
    assert not offenders, offenders


# ------------------------------------------------------------------------------------------ heads and factory
import json

import numpy as np


def _r_head(kind: str, d: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    return {
        "family": "R",
        "kind": kind,
        "params": {"alpha": 1.0},
        "scaler_mean": rng.normal(size=d).tolist(),
        "scaler_scale": (np.abs(rng.normal(size=d)) + 0.5).tolist(),
        "coef": (rng.normal(size=d) * 0.3).tolist(),
        "intercept": float(rng.normal() * 0.1),
    }


def _x_head(kind: str, d: int, seed: int) -> dict:
    import xgboost as xgb

    rng = np.random.default_rng(seed)
    x = rng.normal(size=(200, d))
    y = x[:, 0] * 3.0 + rng.normal(size=200)
    model = xgb.XGBRegressor(n_estimators=6, max_depth=2, n_jobs=1, random_state=1).fit(x, y)
    return {
        "family": "X",
        "kind": kind,
        "params": {"max_depth": 2, "min_child_weight": 1, "n_trees": 6},
        "booster": {"b64": m.booster_b64(model.get_booster())},
    }


def make_artifact(tmp_path: Path, sidecar: bool = False) -> Path:
    import base64
    import hashlib

    d, dl = len(m.FEATURE_NAMES), len(m.LINE_AWARE_FEATURE_NAMES)
    margin_x = _x_head("reg", d, 5)
    headline = {
        "margin": _r_head("reg", d, 1),
        "total": margin_x,
        "win": {"family": "D", "kind": "prob", "params": {"s": 12.0}, "s": 12.0},
    }
    line_aware = {
        "margin": _r_head("reg", dl, 2),
        "total": _r_head("reg", dl, 3),
        "win": _r_head("prob", dl, 4),
    }
    if sidecar:
        raw = base64.b64decode(headline["total"]["booster"]["b64"])
        folder = tmp_path / "nba-ml-v10"
        folder.mkdir()
        (folder / "headline_total.ubj").write_bytes(raw)
        headline["total"] = {
            **headline["total"],
            "booster": {"sidecar": "headline_total.ubj", "sha256": hashlib.sha256(raw).hexdigest()},
        }
    payload = {
        "model_id": "nba-ml-v10",
        "model_version": "nba-ml-v10",
        "status": "research_shadow",
        "not_served": True,
        "feature_spec": {"feature_names": list(m.FEATURE_NAMES)},
        "heads": {"headline": headline, "line_aware": line_aware},
        "anchored": {
            "spread": {"lambda_served": 0.25, "sigma": 13.5},
            "total": {"lambda_served": 0.0, "sigma": 17.5},
        },
        "golden": {"rows": [], "expected": []},
    }
    working = json.loads(json.dumps(payload))
    if sidecar:
        m._resolve_sidecars(working, tmp_path / "nba-ml-v10")
    model = m.NBAMLV10Model(working)
    rng = np.random.default_rng(9)
    for i in range(3):
        values = (
            rng.normal(size=d) * 2.0 + 200.0 * (np.arange(d) == m.FEATURE_NAMES.index(m.BASELINE_FEATURE))
        ).tolist()
        row = {
            "event_id": f"g{i}",
            "values": values,
            "line_margin": float(rng.normal() * 5),
            "line_total": 225.0 + float(rng.normal()),
        }
        payload["golden"]["rows"].append(row)
        payload["golden"]["expected"].append(
            model.outputs_from_vector(values, row["line_margin"], row["line_total"])
        )
    payload["artifact_hash"] = m.artifact_digest(payload)
    path = tmp_path / "nba-ml-v10.json"
    path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    return path


def test_factory_loads_a_valid_artifact_and_matches_production_hash(tmp_path: Path) -> None:
    from model_prediction.production_registry import compute_artifact_hash

    path = make_artifact(tmp_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["artifact_hash"] == compute_artifact_hash(payload)
    model = m.nba_ml_v10_model(path)
    assert model.version == "nba-ml-v10"
    out = model.outputs_from_vector(payload["golden"]["rows"][0]["values"])
    assert out["la_margin"] is None and out["anchored_margin"] is None  # no line, no line-aware output
    with_line = model.outputs_from_vector(payload["golden"]["rows"][0]["values"], 3.0, 225.0)
    assert with_line["anchored_margin"] == pytest.approx(3.0 + 0.25 * (with_line["margin"] - 3.0))
    assert with_line["anchored_total"] == pytest.approx(225.0)  # lambda 0 equals the close
    assert 0.0 < with_line["p_home"] < 1.0 and 0.0 < with_line["la_p_home"] < 1.0


def test_factory_fails_closed_on_hash_golden_and_sidecar_mismatch(tmp_path: Path) -> None:
    path = make_artifact(tmp_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    tampered = json.loads(json.dumps(payload))
    tampered["anchored"]["spread"]["lambda_served"] = 0.9
    (tmp_path / "tampered.json").write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="artifact_hash"):
        m.nba_ml_v10_model(tmp_path / "tampered.json")
    wrong_golden = json.loads(json.dumps(payload))
    wrong_golden["golden"]["expected"][0]["margin"] += 1e-3
    wrong_golden["artifact_hash"] = m.artifact_digest(wrong_golden)
    (tmp_path / "golden.json").write_text(json.dumps(wrong_golden), encoding="utf-8")
    with pytest.raises(ValueError, match="golden mismatch"):
        m.nba_ml_v10_model(tmp_path / "golden.json")
    side = tmp_path / "side"
    side.mkdir()
    spath = make_artifact(side, sidecar=True)
    m.nba_ml_v10_model(spath)  # intact sidecar loads
    (side / "nba-ml-v10" / "headline_total.ubj").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="sidecar"):
        m.nba_ml_v10_model(spath)


def test_booster_restored_from_base64_predicts_identically() -> None:
    import xgboost as xgb

    rng = np.random.default_rng(2)
    x = rng.normal(size=(300, 4))
    y = x[:, 0] - x[:, 1] + rng.normal(size=300)
    model = xgb.XGBRegressor(n_estimators=15, max_depth=3, n_jobs=1, random_state=3).fit(x, y)
    head = {"family": "X", "kind": "reg", "booster": {"b64": m.booster_b64(model.get_booster())}}
    assert np.array_equal(m.head_predict(head, x), model.get_booster().predict(xgb.DMatrix(x)))


def test_nba_ml_v10_model_rejects_a_served_or_wrong_artifact(tmp_path: Path) -> None:
    payload = json.loads(make_artifact(tmp_path).read_text(encoding="utf-8"))
    payload["not_served"] = False
    with pytest.raises(ValueError, match="research_shadow"):
        m.NBAMLV10Model(payload)
    payload["model_version"] = "other"
    with pytest.raises(ValueError, match="not an"):
        m.NBAMLV10Model(payload)
