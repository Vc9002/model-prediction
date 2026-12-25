"""The paper buyer's run-time bounds (operator 2026-12-05: a run finishes inside 4 of its 5 minutes)."""

import time
from datetime import timedelta
from types import SimpleNamespace

# At the top on purpose: REAL_REFRESH is read when that file is first imported. Inside a test, conftest has already
# swapped in its stub, so the test then ran the stub unless pytest had collected the other file first.
from test_auto_buyer_live_split import (
    REAL_REFRESH,
    _cycle_harness,
    _open_rows,
    _paper_twin_cohorts,
    _rows,
    _split_state,
)

from model_prediction import auto_buyer_worker
from model_prediction.domain import utc_now
from model_prediction.ledger import iso_utc
from model_prediction.portfolio import auto_executor
from model_prediction.portfolio.auto_executor import (
    AutoExecutionConfig,
    _capture_missing_active_snapshot_slates,
)


class _Client:
    def __init__(self):
        self.requests = []

    def sport_slate(self, sport, game_date, timezone_name="America/New_York"):
        self.requests.append(sport)
        return SimpleNamespace(events={"LOL": [{"markets": []}]}, errors={})


def _capture(tmp_path, **config):
    seen = []

    def capture(_client, _events, _root, _game_date, **kwargs):
        seen.append(kwargs)
        return {"status": "ok", "captured": 1}

    now = utc_now()
    client = _Client()
    result = _capture_missing_active_snapshot_slates(
        [
            {
                "model_id": "lol-tiered-elo-v6",
                "status": "open",
                "league": "LOL",
                "market_type": "moneyline",
                "event_start_utc": iso_utc(now + timedelta(hours=2)),
            }
        ],
        config=AutoExecutionConfig(
            whitelisted_models=("lol-tiered-elo-v6",), blacklisted_models=(), **config
        ),
        now=now,
        data_root=tmp_path,
        client=client,
        capture_fn=capture,
    )
    return result, seen, client


def test_buyer_capture_fetches_no_books_for_games_under_way(tmp_path):
    _result, seen, _client = _capture(tmp_path)
    assert seen[0]["secondary_max_seconds"] == 0.0
    assert "max_capture_seconds" not in seen[0]


def test_capture_is_cut_to_what_is_left_of_the_run_budget(tmp_path):
    _result, seen, _client = _capture(
        tmp_path, capture_max_seconds=60.0, run_deadline=time.monotonic() + 20.0
    )
    assert 15.0 < seen[0]["max_capture_seconds"] <= 20.0


def test_no_capture_or_slate_request_starts_after_the_run_budget(tmp_path):
    result, seen, client = _capture(tmp_path, capture_max_seconds=60.0, run_deadline=time.monotonic() + 1.0)
    assert seen == [] and client.requests == []
    assert [r["status"] for r in result] == ["skipped_run_budget"]


def _pretip_budget(monkeypatch, elapsed):
    seen = {}
    monkeypatch.setattr(
        auto_buyer_worker, "capture_pretip_closes", lambda **kwargs: seen.update(kwargs) or {}
    )
    paths = SimpleNamespace(ledgers_db=None, runtime_root=None)
    auto_buyer_worker._pretip_close_capture(paths, time.monotonic() - elapsed)
    return seen["max_capture_seconds"]


def test_close_capture_gets_what_is_left_of_four_minutes(monkeypatch):
    assert _pretip_budget(monkeypatch, 30.0) == auto_buyer_worker.PRETIP_CAPTURE_MAX_SECONDS
    assert 35.0 < _pretip_budget(monkeypatch, 200.0) <= 40.0


def test_a_late_run_still_gives_the_close_capture_a_short_slot(monkeypatch):
    assert _pretip_budget(monkeypatch, 600.0) == auto_buyer_worker.PRETIP_CAPTURE_MIN_SECONDS


def test_paper_run_budget_leaves_room_inside_four_minutes():
    assert (
        auto_executor.PAPER_ROLE_RUN_BUDGET_SECONDS + 2 * auto_buyer_worker.PRETIP_CAPTURE_MIN_SECONDS < 240.0
    )


def test_paper_role_skips_a_legacy_pass_that_can_buy_nothing(monkeypatch, tmp_path):
    state = {**_split_state(True, _paper_twin_cohorts()), "whitelist_models": []}
    _cycle_harness(monkeypatch, tmp_path, state, _rows())
    monkeypatch.setattr(auto_executor, "_refresh_open_cohort_picks", REAL_REFRESH)
    _open_rows(monkeypatch, _rows())
    passes = []
    original = auto_executor.AutoPolymarketBuyer.evaluate_and_execute

    def spy(self, picks=None):
        passes.append((picks is None, self.config.run_deadline is not None))
        return original(self, picks)

    monkeypatch.setattr(auto_executor.AutoPolymarketBuyer, "evaluate_and_execute", spy)
    summary = auto_executor.run_auto_buyer_cycle(forecast_date="2026-11-28")
    assert summary["cycle_role"] == "paper"
    assert passes and not any(legacy for legacy, _ in passes)  # no read of every pick source
    assert all(bounded for _, bounded in passes)
    assert summary["cohort_passes"]["paper"]["orders_count"] == 1


def test_budget_spent_during_the_slate_fetch_stops_the_capture(tmp_path):
    class _Slow(_Client):
        def sport_slate(self, *args, **kwargs):
            time.sleep(1.2)
            return super().sport_slate(*args, **kwargs)

    seen = []
    now = utc_now()
    result = _capture_missing_active_snapshot_slates(
        [
            {
                "model_id": "lol-tiered-elo-v6",
                "status": "open",
                "league": "LOL",
                "market_type": "moneyline",
                "event_start_utc": iso_utc(now + timedelta(hours=2)),
            }
        ],
        config=AutoExecutionConfig(
            whitelisted_models=("lol-tiered-elo-v6",),
            blacklisted_models=(),
            run_deadline=time.monotonic() + auto_executor.MIN_SLATE_CAPTURE_SECONDS + 1.0,
        ),
        now=now,
        data_root=tmp_path,
        client=_Slow(),
        capture_fn=lambda *a, **k: seen.append(k) or {"status": "ok"},
    )
    assert seen == [] and [r["status"] for r in result] == ["skipped_run_budget"]


def test_only_a_run_bounded_capture_asks_to_stay_incomplete_when_cut(tmp_path):
    _r, bounded, _c = _capture(tmp_path / "a", capture_max_seconds=60.0, run_deadline=time.monotonic() + 100)
    _r, live, _c = _capture(tmp_path / "b", capture_max_seconds=40.0)
    assert bounded[0]["incomplete_if_cut"] is True
    assert "incomplete_if_cut" not in live[0]


def test_a_bounded_capture_is_never_retried_without_its_bounds(tmp_path):
    calls = []

    def broken(*args, **kwargs):
        calls.append(kwargs)
        raise TypeError("boom")

    now = utc_now()
    result = _capture_missing_active_snapshot_slates(
        [
            {
                "model_id": "lol-tiered-elo-v6",
                "status": "open",
                "league": "LOL",
                "market_type": "moneyline",
                "event_start_utc": iso_utc(now + timedelta(hours=2)),
            }
        ],
        config=AutoExecutionConfig(
            whitelisted_models=("lol-tiered-elo-v6",), blacklisted_models=(), capture_max_seconds=40.0
        ),
        now=now,
        data_root=tmp_path,
        client=_Client(),
        capture_fn=broken,
    )
    assert len(calls) == 1 and [r["status"] for r in result] == ["error"]


def test_a_second_pass_of_a_cycle_does_not_capture_the_same_slate_again(tmp_path):
    attempted: set = set()
    _r, first, _c = _capture(tmp_path, attempted_slates=attempted)
    result, second, client = _capture(tmp_path, attempted_slates=attempted)
    assert len(first) == 1 and second == [] and client.requests == []
    assert [r["status"] for r in result] == ["skipped_already_attempted"]
