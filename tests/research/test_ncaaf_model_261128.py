"""Tests for the NCAAF research model build (quick 261128-64i).

Run alone, never with the whole suite:
    pytest tests/research/test_ncaaf_model_261128.py -o addopts='' -q -rs

The data tests need the write-once inputs snapshot (``python scripts/ncaaf_research/model_261128/nf_run.py
snapshot``); CI has no data, so they skip there. Locally the verify step requires zero skips.
"""

from __future__ import annotations

import dataclasses
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts" / "ncaaf_research" / "model_261128"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import nf_common
import nf_elo
import nf_eval
import nf_frame
from nf_common import EASTERN, OutcomeKeyError, SealedError, UnlockToken
from nf_elo import EloParams
from nf_frame import Frame, Game, admission_day, admitted, decision_time, truncate_records

PARAMS = EloParams(30.0, 55.0, 0.25)


# ================================================================================================ helpers
def _leaky_same_day(h: Game, q: nf_frame.Query, t: datetime) -> bool:
    """Date-only comparison with the lag removed: the classic same-day leak."""
    return h.final and h.event_id != q.event_id and h.et <= q.et and h.kickoff < q.kickoff


def _leaky_lookahead(h: Game, q: nf_frame.Query, t: datetime) -> bool:
    """Peeks at the following week of results."""
    horizon = (date.fromisoformat(q.et) + timedelta(days=7)).isoformat()
    return h.final and h.event_id != q.event_id and h.et <= horizon


def _game(eid: str, kick: str, home: str, away: str, hs: int, aws: int, **kw) -> dict:
    return {
        "k": "g",
        "event_id": eid,
        "event_start_utc": kick,
        "season_year": kw.get("season", 2024),
        "week": 1,
        "season_type": "regular-season",
        "status": "completed",
        "is_neutral_site": False,
        "home_team": home,
        "away_team": away,
        "home_team_id": home,
        "away_team_id": away,
        "home_score": hs,
        "away_score": aws,
        "feed_groups": [80],
    }


def _hist(eid: str, kick: str, home: str, away: str) -> dict:
    return {
        "k": "h",
        "event_id": eid,
        "home_id": home,
        "away_id": away,
        "game_class": "FBS-FBS",
        "neutral": False,
        "start_utc": kick,
    }


def _synthetic_frame() -> tuple[Frame, Game]:
    """Six FBS teams; game L kicks off 23:30 ET on Nov 9 (EST) so it is NOT final by the Nov 10 09:00Z cutoff."""
    spec = [
        ("e1", "2024-11-02T17:00Z", "1", "2", 30, 20),
        ("e2", "2024-11-02T17:00Z", "3", "4", 17, 24),
        ("e3", "2024-11-02T17:00Z", "5", "6", 45, 3),
        ("e4", "2024-11-09T17:00Z", "1", "3", 10, 14),
        ("eL", "2024-11-10T04:30Z", "2", "5", 21, 28),
    ]
    recs = []
    for eid, kick, h, a, hs, aws in spec:
        recs.append(_game(eid, kick, h, a, hs, aws))
        recs.append(_hist(eid, kick, h, a))
    frame = Frame.from_records(recs)
    return frame, frame.by_id["eL"]


# ================================================================================================ no-data tests
def test_admission_function_rules() -> None:
    frame, late = _synthetic_frame()
    assert late.et == "2024-11-09" and late.adm_day == "2024-11-11"
    base = frame.by_id["e4"]
    q_sun = dataclasses.replace(
        base, event_id="Q1", et="2024-11-10", kickoff=datetime(2024, 11, 10, 18, tzinfo=UTC)
    )
    t = decision_time(q_sun.et)
    assert admitted(base, q_sun.query(), t)  # earlier ET date and 5 h before the cutoff
    assert not admitted(late, q_sun.query(), t)  # kickoff + 5 h is after 09:00Z of Nov 10
    q_mon = dataclasses.replace(q_sun, event_id="Q2", et="2024-11-11")
    assert admitted(late, q_mon.query(), decision_time("2024-11-11"))
    assert not admitted(base, base.query(), t)  # never itself
    same_day = dataclasses.replace(base, event_id="Q3", kickoff=base.kickoff + timedelta(hours=1))
    assert not admitted(same_day, base.query(), decision_time(base.et))  # same ET date
    not_final = dataclasses.replace(base, event_id="Q4", final=False)
    assert not admitted(not_final, q_mon.query(), decision_time("2024-11-11"))
    # 5 h lag boundary, inclusive
    edge = dataclasses.replace(
        base, event_id="Q5", et="2024-11-09", kickoff=datetime(2024, 11, 10, 4, 0, tzinfo=UTC)
    )
    assert admitted(edge, q_sun.query(), t)
    edge_late = dataclasses.replace(edge, event_id="Q6", kickoff=edge.kickoff + timedelta(minutes=1))
    assert not admitted(edge_late, q_sun.query(), t)
    assert admission_day(edge.kickoff, edge.et) == "2024-11-10"


def test_walk_equals_direct_on_synthetic_late_kickoff() -> None:
    frame, late = _synthetic_frame()
    template = frame.by_id["e4"]
    fakes = []
    for i, day in enumerate(("2024-11-10", "2024-11-11")):
        fakes.append(
            dataclasses.replace(
                template,
                event_id=f"FAKE{i}",
                et=day,
                kickoff=datetime.fromisoformat(day + "T18:00:00+00:00"),
                home_id="2",
                away_id="6",
            )
        )
    walked = nf_elo.walk(frame, PARAMS, fakes)
    for fk in fakes:
        direct = nf_elo.predict_direct(frame, fk.query(), decision_time(fk.et), PARAMS)
        assert walked[fk.event_id] == direct
    assert (
        walked["FAKE1"]["n_admitted"] == walked["FAKE0"]["n_admitted"] + 1
    )  # the late game enters a day later
    hist0 = {g.event_id for g in frame.history_as_of(fakes[0].query(), decision_time(fakes[0].et))}
    assert late.event_id not in hist0


def test_sealed_guard_and_token(monkeypatch: pytest.MonkeyPatch) -> None:
    # A valid token needs the issuer handle, which needs a passing spec gate; the gate itself is tested in
    # test_ncaaf_model_261128_predict.py against temp git repos. Here it is stubbed to isolate the guard logic.
    monkeypatch.setattr(nf_common, "_spec_gate", lambda: None)
    row = {"season": 2025, "event_id": "x"}
    with pytest.raises(SealedError):
        nf_eval.score_rows([row])
    with pytest.raises(SealedError):
        nf_eval.score_rows([{"season": 2026, "event_id": "x"}])
    with pytest.raises(SealedError):
        nf_eval.score_rows([{"event_id": "x"}])  # missing season fails closed
    with pytest.raises(SealedError):
        nf_eval.score_rows([row], token="a-string-is-not-a-token")
    with pytest.raises(SealedError):
        UnlockToken("0" * 64, issuer=object())
    with pytest.raises(SealedError):
        UnlockToken("short", issuer=nf_common.issuer())
    token = UnlockToken("a" * 64, issuer=nf_common.issuer())
    synthetic = {
        "season": 2025,
        "game_class": "FBS-FBS",
        "min_gp": 4,
        "postseason": False,
        "lined": False,
        "margin": 3,
        "total": 50,
        "proj_margin": 1.0,
        "proj_total": 48.0,
        "p_home": 0.6,
    }
    assert nf_eval.score_rows([synthetic], token=token, subsets=["all"])["all"]["n"] == 1
    allowed = {**synthetic, "season": 2024}
    assert nf_eval.score_rows([allowed], subsets=["all"])["all"]["margin_mae"] == pytest.approx(2.0)


def test_outcome_keys_rejected() -> None:
    nf_common.assert_no_outcome_keys({"event_id": "1", "mu_margin": 3.0})
    for key in ("home_score", "away_score", "margin", "total", "points_for", "result", "pnl_units"):
        with pytest.raises(OutcomeKeyError):
            nf_common.assert_no_outcome_keys({"event_id": "1", key: 3})


def test_no_american_odds_in_tracer_output_text() -> None:
    nf_common.assert_no_american_odds("p = 52.4%, ask 52 cents")
    with pytest.raises(Exception, match="price token"):
        nf_common.assert_no_american_odds("line -110")


# ================================================================================================ data tests
@pytest.fixture(scope="module")
def snap() -> tuple[list[dict], Frame]:
    if not nf_common.SNAPSHOT.exists():
        pytest.skip("run nf_run.py snapshot")
    records, sha = nf_frame.load_records()
    assert sha == nf_common.read_json(nf_common.MANIFEST)["snapshot_sha256"], (
        "snapshot changed after the manifest"
    )
    return records, Frame.from_records(records)


def _sample(frame: Frame) -> list[tuple[str, Game]]:
    """About 20 real games: per season a week-1, an FBS-FCS, a neutral-site, a late-season Saturday and a bowl."""
    out: dict[str, tuple[str, Game]] = {}
    for season in (2017, 2020, 2024, 2025, 2026):
        gs = [g for g in frame.games if g.season == season and g.final and g.in_universe]

        def pick(cands: list[Game], label: str, season: int = season) -> None:
            if cands:
                g = cands[len(cands) // 3]
                out.setdefault(g.event_id, (f"{season}:{label}", g))

        pick([g for g in gs if g.week == 1 and g.game_class == "FBS-FBS" and not g.neutral], "week1")
        pick([g for g in gs if g.game_class == "FBS-FCS"], "fbs_fcs")
        pick([g for g in gs if g.neutral and not g.postseason], "neutral")
        late = gs[int(len(gs) * 0.8) :]
        pick(
            [g for g in late if not g.postseason and g.kickoff.astimezone(EASTERN).weekday() == 5],
            "late_saturday",
        )
        pick([g for g in gs if g.postseason], "bowl")
    return list(out.values())


def test_sample_covers_every_season_and_category(snap: tuple[list[dict], Frame]) -> None:
    _, frame = snap
    sample = _sample(frame)
    assert len(sample) >= 18
    seasons = {g.season for _, g in sample}
    assert seasons == {2017, 2020, 2024, 2025, 2026}
    labels = {lab.split(":")[1] for lab, _ in sample}
    assert {"week1", "fbs_fcs", "neutral", "late_saturday"} <= labels


def test_truncation_game_form_equal_bit_for_bit(snap: tuple[list[dict], Frame]) -> None:
    records, frame = snap
    sample = _sample(frame)
    by_cut: dict[str, Frame] = {}
    for label, g in sample:
        q = g.query()
        t = decision_time(g.et)
        if g.et not in by_cut:
            by_cut[g.et] = Frame.from_records(truncate_records(records, g.et))
        trunc = by_cut[g.et]
        assert len(trunc.games) < len(frame.games)
        assert g.event_id not in trunc.by_id  # G itself and everything on/after its date are gone
        full = nf_elo.predict_direct(frame, q, t, PARAMS)
        cut = nf_elo.predict_direct(trunc, q, t, PARAMS)
        assert full == cut, label
        if g.season >= 2017:
            assert full["n_admitted"] > 0 and full["total_base"] is not None, label


def test_truncation_row_form_equal_bit_for_bit(snap: tuple[list[dict], Frame]) -> None:
    records, frame = snap
    saturdays = sorted(
        {
            g.et
            for g in frame.games
            if g.season == 2026
            and date.fromisoformat(g.et).weekday() == 5
            and sum(1 for x in frame.games if x.et == g.et) >= 20
        }
    )
    assert len(saturdays) >= 6
    checked = 0
    for sat in (saturdays[2], saturdays[-3]):
        gs = [g for g in frame.games if g.et == sat and g.final and g.game_class == "FBS-FBS"]
        g = gs[len(gs) // 2]
        q = g.query()
        d = date.fromisoformat(sat)
        times = {
            "wed": datetime(d.year, d.month, d.day, 15, tzinfo=UTC) - timedelta(days=3),
            "sat": datetime(d.year, d.month, d.day, 15, tzinfo=UTC),
        }
        n_at_game_time = nf_elo.predict_direct(frame, q, decision_time(sat), PARAMS)["n_admitted"]
        for name, t_decision in times.items():
            t = min(t_decision, decision_time(sat))
            trunc = Frame.from_records(truncate_records(records, sat, t))
            full = nf_elo.predict_direct(frame, q, t, PARAMS)
            cut = nf_elo.predict_direct(trunc, q, t, PARAMS)
            assert full == cut, (sat, name)
            if name == "wed":
                assert (
                    full["n_admitted"] < n_at_game_time
                )  # rows not yet final at the row's time are excluded
            else:
                assert full["n_admitted"] == n_at_game_time
            checked += 1
    assert checked == 4


def test_mutation_proof_leaky_admission_is_caught(snap: tuple[list[dict], Frame]) -> None:
    records, frame = snap
    sample = _sample(frame)
    by_cut: dict[str, Frame] = {}
    differs = {"same_day": 0, "lookahead_ratings": 0}
    real_differs = 0
    for _, g in sample:
        q, t = g.query(), decision_time(g.et)
        if g.et not in by_cut:
            by_cut[g.et] = Frame.from_records(truncate_records(records, g.et))
        trunc = by_cut[g.et]
        # control: the real admission is blind to the deleted rows
        if nf_elo.predict_direct(frame, q, t, PARAMS) != nf_elo.predict_direct(trunc, q, t, PARAMS):
            real_differs += 1
        leak_full = nf_elo.predict_direct(frame, q, t, PARAMS, _leaky_same_day)
        leak_cut = nf_elo.predict_direct(trunc, q, t, PARAMS, _leaky_same_day)
        differs["same_day"] += int(leak_full != leak_cut)
        look_full = nf_elo.predict_direct(frame, q, t, PARAMS, _leaky_lookahead)
        look_cut = nf_elo.predict_direct(trunc, q, t, PARAMS, _leaky_lookahead)
        differs["lookahead_ratings"] += int(
            any(look_full[k] != look_cut[k] for k in ("diff", "r_home", "r_away", "total_base"))
        )
    assert real_differs == 0
    assert differs["same_day"] >= 1  # the test can see a same-day (date-only, no lag) leak
    assert differs["lookahead_ratings"] >= 1  # and a leak that moves ratings


def test_mutation_proof_same_day_score_moves_a_value(snap: tuple[list[dict], Frame]) -> None:
    """Plan test 3 at value level. Teams never play twice in a day, so a same-day leak cannot move a rated team; it
    moves a quantity derived from the whole admitted set. A query for unrated teams starts at the class mean, and a
    same-day FBS-FCS score moves that mean. Perturb that one score: the leaky admission moves the rating, the real
    admission does not."""
    records, frame = snap
    tested = leaky_moved = real_moved = 0
    for _, g in _sample(frame):
        same_day = [
            h
            for h in frame.games
            if h.et == g.et and h.kickoff < g.kickoff and h.final and h.game_class == "FBS-FCS"
        ]
        if not same_day or tested >= 4:
            continue
        h = same_day[0]
        q = dataclasses.replace(g.query(), event_id="PROBE", home_id="UNRATED_A", away_id="UNRATED_B")
        t = decision_time(g.et)
        bumped = [
            {**r, "home_score": r["home_score"] + 60} if r["k"] == "g" and r["event_id"] == h.event_id else r
            for r in records
        ]
        other = Frame.from_records(bumped)
        leak_a = nf_elo.predict_direct(frame, q, t, PARAMS, _leaky_same_day)
        leak_b = nf_elo.predict_direct(other, q, t, PARAMS, _leaky_same_day)
        leaky_moved += int(any(leak_a[k] != leak_b[k] for k in ("r_home", "r_away", "diff")))
        real_moved += int(
            nf_elo.predict_direct(frame, q, t, PARAMS) != nf_elo.predict_direct(other, q, t, PARAMS)
        )
        tested += 1
    assert tested == 4
    assert leaky_moved >= 1
    assert real_moved == 0


def test_perturbing_own_and_future_scores_changes_nothing(snap: tuple[list[dict], Frame]) -> None:
    records, frame = snap
    for _, g in _sample(frame)[:: max(1, len(_sample(frame)) // 6)]:
        q, t = g.query(), decision_time(g.et)
        bumped = []
        for r in records:
            if r["k"] == "g" and nf_common.et_date(r["event_start_utc"]) >= g.et:
                r = {**r, "home_score": r["home_score"] + 30, "away_score": r["away_score"] - 3}
            bumped.append(r)
        other = Frame.from_records(bumped)
        assert nf_elo.predict_direct(frame, q, t, PARAMS) == nf_elo.predict_direct(other, q, t, PARAMS)


def test_walk_equals_direct_including_late_kickoff_days(snap: tuple[list[dict], Frame]) -> None:
    _, frame = snap
    sample = [g for _, g in _sample(frame)]
    fakes: list[Game] = []
    delayed = [
        g
        for g in frame.games
        if g.final and g.adm_day > (date.fromisoformat(g.et) + timedelta(days=1)).isoformat()
    ]
    assert delayed, "no late-kickoff game in the data: the batching edge would be untested"
    for h in delayed:
        template = next(
            g for g in frame.games if g.season == h.season and g.game_class == "FBS-FBS" and g.final
        )
        for k in (1, 2):
            day = (date.fromisoformat(h.et) + timedelta(days=k)).isoformat()
            fakes.append(
                dataclasses.replace(
                    template,
                    event_id=f"FAKE-{h.event_id}-{k}",
                    et=day,
                    kickoff=datetime.fromisoformat(day + "T18:00:00+00:00"),
                )
            )
    walked = nf_elo.walk(frame, PARAMS, [*sample, *fakes])
    for g in [*sample, *fakes]:
        direct = nf_elo.predict_direct(frame, g.query(), decision_time(g.et), PARAMS)
        assert walked[g.event_id] == direct, g.event_id
    for h in delayed:
        day1 = walked[f"FAKE-{h.event_id}-1"]["n_admitted"]
        day2 = walked[f"FAKE-{h.event_id}-2"]["n_admitted"]
        assert day2 >= day1 + 1  # the late game is admitted exactly one day after its ET date + 1


def test_home_away_and_neutral_mapping(snap: tuple[list[dict], Frame]) -> None:
    _, frame = snap
    sample = [g for _, g in _sample(frame) if g.season == 2024 and g.game_class == "FBS-FBS"]
    neutral = next(g for g in sample if g.neutral)
    home_game = next(g for g in sample if not g.neutral)
    scale = 0.07
    q = neutral.query()
    swapped = dataclasses.replace(q, home_id=q.away_id, away_id=q.home_id)
    a = nf_elo.predict_direct(frame, q, decision_time(q.et), PARAMS)
    b = nf_elo.predict_direct(frame, swapped, decision_time(q.et), PARAMS)
    assert nf_elo.project_margin(a, scale) == -nf_elo.project_margin(b, scale)  # exact negation
    assert a["p_home"] + b["p_home"] == pytest.approx(1.0, abs=1e-12)
    q2 = home_game.query()
    swapped2 = dataclasses.replace(q2, home_id=q2.away_id, away_id=q2.home_id)
    c = nf_elo.predict_direct(frame, q2, decision_time(q2.et), PARAMS)
    d = nf_elo.predict_direct(frame, swapped2, decision_time(q2.et), PARAMS)
    assert c["diff"] + d["diff"] == pytest.approx(2 * PARAMS.home, abs=1e-9)  # differ by twice the home term


def test_frame_invariants(snap: tuple[list[dict], Frame]) -> None:
    _, frame = snap
    assert all(g.home_id != g.away_id for g in frame.games)
    assert all(g.game_class in nf_frame.CLASSES for g in frame.games)
    assert all((g.home_score is not None) == (g.away_score is not None) for g in frame.games)
    assert frame.report.get("NO_CALL_NO_CLASS", 0) <= 5  # counted, never silently dropped


def test_issuer_fails_closed_without_a_passing_spec_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Failing:
        @staticmethod
        def assert_gate() -> None:
            raise SealedError("spec does not verify")

    class _Passing:
        calls = 0

        @classmethod
        def assert_gate(cls) -> None:
            cls.calls += 1

    monkeypatch.setitem(sys.modules, "nf_spec", None)  # import raises ImportError: gate unavailable
    with pytest.raises(SealedError, match="spec gate unavailable"):
        nf_common.issuer()
    monkeypatch.setitem(sys.modules, "nf_spec", _Failing)
    with pytest.raises(SealedError, match="does not verify"):
        nf_common.issuer()
    monkeypatch.setitem(sys.modules, "nf_spec", _Passing)
    assert nf_common.issuer() is nf_common._ISSUER
    assert _Passing.calls == 1
