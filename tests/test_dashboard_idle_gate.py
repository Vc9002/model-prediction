"""The dashboard cache warmer pauses its age-only rebuilds while nobody is viewing."""

from __future__ import annotations

import time

import pytest

import dashboard_server as d
from model_prediction.dashboard import common


@pytest.fixture(autouse=True)
def _isolated_view_state(monkeypatch):
    # A monotonic clock counts from boot: on a fresh runner an entry aged 400 s gets a negative stamp,
    # older than the zeroed woke_at. Offset it, still advancing, so the tests ignore host uptime.
    real_monotonic = time.monotonic
    monkeypatch.setattr(time, "monotonic", lambda: real_monotonic() + 1_000_000.0)
    monkeypatch.setitem(common._VIEW, "last", 0.0)
    monkeypatch.setitem(common._VIEW, "wake", 0.0)
    monkeypatch.setitem(common._VIEW, "woke_at", 0.0)
    monkeypatch.setattr(common, "_CACHE", {})
    monkeypatch.setitem(common._SWR, "on", True)
    monkeypatch.setitem(common._WARMING, "on", False)
    monkeypatch.setattr(common, "_REFRESHING", set())


def test_never_viewed_counts_as_idle():
    assert common._viewers_idle() is True


def test_view_makes_active_and_counts_one_wake_per_idle_spell():
    common._note_view()
    assert common._viewers_idle() is False
    assert common._VIEW["wake"] == 1
    common._note_view()
    assert common._VIEW["wake"] == 1  # still the same active spell
    common._VIEW["last"] -= common.VIEW_IDLE_SECONDS + 1
    assert common._viewers_idle() is True
    common._note_view()
    assert common._VIEW["wake"] == 2


@pytest.mark.parametrize(
    ("idle", "refreshing", "entry_age", "since_built", "due"),
    [
        (False, False, 400, 400, True),  # watched and stale: rebuild as before
        (True, False, 400, 400, False),  # nobody watching: age-only rebuild paused
        (False, True, 400, 400, False),  # a request refresh is already in flight
        (False, False, 100, 400, False),  # a request refresh made it fresh
        (False, False, 400, 100, False),  # error backoff
    ],
)
def test_warm_age_due(idle, refreshing, entry_age, since_built, due):
    assert d._warm_age_due(entry_age, since_built, 300.0, refreshing, idle) is due


def _aged(key: str, seconds: float) -> None:
    common._CACHE[key] = (time.monotonic() - seconds, {"built": "old"})


def test_live_quote_view_is_rebuilt_not_served_stale_after_an_idle_spell():
    # Even an entry only just past its ttl (the warmer's last build before it
    # paused) must be rebuilt for the first viewer back, not served stale.
    _aged("picks", 400)
    common._note_view()  # idle -> active
    value = common._cached("picks", 30, lambda: {"built": "new"})
    assert value == {"built": "new"}


def test_live_quote_view_built_after_the_wake_keeps_stale_while_revalidate(monkeypatch):
    monkeypatch.setattr(common, "_refresh_in_background", lambda *a, **k: None)
    common._VIEW["last"] = time.monotonic()
    common._VIEW["woke_at"] = time.monotonic() - 500
    _aged("picks", 400)  # built 100 s after the wake, past its ttl
    assert common._cached("picks", 30, lambda: {"built": "new"}) == {"built": "old"}


def test_sync_build_marks_the_key_in_flight_for_the_warmer():
    seen = []
    common._cached("picks", 30, lambda: seen.append("picks" in common._REFRESHING) or {"x": 1})
    assert seen == [True]
    assert "picks" not in common._REFRESHING


def test_live_quote_view_still_served_stale_while_the_snapshot_is_warming(monkeypatch):
    monkeypatch.setitem(common._WARMING, "on", True)
    _aged("picks", 400)
    common._note_view()
    assert common._cached("picks", 30, lambda: {"built": "new"}) == {"built": "old"}


def test_live_quote_view_a_few_minutes_old_is_still_served_stale_and_refreshed(monkeypatch):
    monkeypatch.setattr(common, "_refresh_in_background", lambda *a, **k: None)
    _aged("picks", 400)
    assert common._cached("picks", 30, lambda: {"built": "new"}) == {"built": "old"}


def test_other_views_keep_stale_while_revalidate_after_an_idle_spell(monkeypatch):
    monkeypatch.setattr(common, "_refresh_in_background", lambda *a, **k: None)
    _aged("matrix", 4000)
    common._note_view()
    assert common._cached("matrix", 30, lambda: {"built": "new"}) == {"built": "old"}


def test_warm_sleep_returns_early_when_a_viewer_wakes_the_dashboard():
    import threading

    threading.Timer(0.3, common._note_view).start()
    started = time.monotonic()
    d._warm_sleep(10)
    assert time.monotonic() - started < 3


def test_warm_sleep_ignores_a_wake_that_landed_before_it_started():
    seen = common._VIEW["wake"]
    common._note_view()  # wake lands during a long build, before the sleep begins
    started = time.monotonic()
    d._warm_sleep(10, seen)
    assert time.monotonic() - started < 3


def test_live_quote_keys_are_the_fast_warm_keys():
    assert d._WARM_FAST_KEYS == common.LIVE_QUOTE_KEYS == {"picks", "flat-picks", "status"}
