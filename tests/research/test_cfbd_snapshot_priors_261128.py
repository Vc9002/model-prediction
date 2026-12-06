"""CFBD as-published snapshot job (quick-261128-r5g): mocked HTTP only, no network, no real runtime root."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import socket
import subprocess
import sys
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import cfbd_snapshot_priors as job

from model_prediction.daily_lock import acquire_lock, release_lock
from model_prediction.data_sources import college_data_budget as budget
from model_prediction.runtime_paths import RuntimePaths

SECRET = "sk-TEST-SECRET-9f3a"
KEY_ENV = "CFBD_API_KEY"
START = datetime(2026, 11, 28, 12, 0, 0, tzinfo=UTC)
SCRIPT = Path(job.__file__)
REGISTER_PS1 = SCRIPT.with_name("register_cfbd_snapshot_task.ps1")


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("a test attempted a real network connection")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


class Clock:
    """A clock that advances on every read (never one fixed value)."""

    def __init__(self, now: datetime = START, step_seconds: float = 1.0) -> None:
        self.now = now
        self.step = timedelta(seconds=step_seconds)

    def __call__(self) -> datetime:
        value = self.now
        self.now = value + self.step
        return value


class FakeCfbd:
    """Records every request; answers 200 with a distinct JSON list and a falling quota header."""

    def __init__(self, remaining: int = 2500) -> None:
        self.requests: list[httpx.Request] = []
        self.bodies: list[bytes] = []
        self.remaining = remaining
        self.overrides: dict[tuple[str, int], Callable[[httpx.Request], httpx.Response]] = {}
        self.default_status = 200
        self.same_body = False
        self.send_header = True
        self.on_request: Callable[[], None] | None = None

    @staticmethod
    def pair(request: httpx.Request) -> tuple[str, int]:
        return request.url.path.lstrip("/"), int(request.url.params["year"])

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.on_request:
            self.on_request()
        endpoint, season = self.pair(request)
        override = self.overrides.get((endpoint, season))
        if override:
            return override(request)
        self.remaining -= 1
        headers = {job.cfbd.QUOTA_HEADER: str(self.remaining)} if self.send_header else {}
        body = [] if self.same_body else [{"endpoint": endpoint, "season": season, "n": len(self.requests)}]
        response = httpx.Response(self.default_status, json=body, headers=headers)
        self.bodies.append(response.content)
        return response

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self))


@pytest.fixture
def paths(tmp_path: Path) -> RuntimePaths:
    return RuntimePaths.for_test(tmp_path)


@pytest.fixture
def lay(paths: RuntimePaths) -> job.Layout:
    return job.layout_for(paths)


def run(
    paths: RuntimePaths,
    fake: FakeCfbd,
    *args: str,
    clock: Clock | None = None,
    environ: dict[str, str] | None = None,
) -> int:
    return job.main(
        ["run", *args],
        paths=paths,
        http_client=fake.client(),
        environ={KEY_ENV: SECRET} if environ is None else environ,
        clock=clock or Clock(),
    )


def last_run(lay: job.Layout) -> dict:
    return json.loads(lay.last_run.read_text(encoding="utf-8"))


def lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def fetch_rows(lay: job.Layout) -> list[dict]:
    return [r for r in lines(lay.manifest) if r["kind"] == "fetch"]


def seed_calls(root: Path, count: int, when: datetime, name: str = "x") -> Path:
    """An existing tool's _calls.jsonl (CFBDClient shape: no kind field)."""
    path = root / "data" / "research" / name / "cfbd" / "_calls.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for index in range(count):
            at = (when + timedelta(seconds=index)).isoformat()
            handle.write(json.dumps({"at_utc": at, "endpoint": "games", "params": {}, "status": 200}) + "\n")
    return path


def seed_own(lay: job.Layout, *records: dict) -> None:
    lay.counter.parent.mkdir(parents=True, exist_ok=True)
    with lay.counter.open("a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")


def narrow(monkeypatch: pytest.MonkeyPatch, *endpoints: str) -> None:
    monkeypatch.setattr(job, "ENDPOINTS", tuple((e, e) for e in endpoints))


def all_bytes(root: Path) -> bytes:
    return b"".join(p.read_bytes() for p in root.rglob("*") if p.is_file())


# -- tracer ----------------------------------------------------------------------------------------------


def test_tracer_single_pair_stores_body_manifest_and_counter(
    paths: RuntimePaths, lay: job.Layout, monkeypatch: pytest.MonkeyPatch
) -> None:
    narrow(monkeypatch, "ratings/sp")
    fake = FakeCfbd()
    assert run(paths, fake, "--seasons", "2026") == 0
    assert len(fake.requests) == 1
    bodies = [
        p for p in lay.snapshot_root.rglob("*.json") if not p.name.startswith("_") and ".meta" not in p.name
    ]
    assert len(bodies) == 1
    body = bodies[0]
    row = fetch_rows(lay)[0]
    assert body.parent.name == "2026-11-28"
    assert body.read_bytes() == fake.bodies[0]
    assert hashlib.sha256(body.read_bytes()).hexdigest() == row["sha256"]
    assert row["stored"] is True
    assert row["body_path"] == f"2026-11-28/{body.name}"
    assert row["http_status"] == 200 and row["outcome"] == "ok" and row["endpoint"] == "ratings/sp"
    assert row["request_url"] == "https://api.collegefootballdata.com/ratings/sp?year=2026"
    assert row["fetched_at_utc"] > row["requested_at_utc"]
    assert sum(1 for r in lines(lay.manifest) if r["kind"] == "run") == 1
    own = lines(lay.counter)
    assert [r["kind"] for r in own] == ["attempt", "result"]
    assert own[0]["source"] == "cfbd_snapshot_priors" and own[1]["remaining_after"] == 2499
    assert (body.with_name(body.name.removesuffix(".json") + ".meta.json")).exists()
    assert last_run(lay)["exit_code"] == 0


def test_missing_key_fails_closed_and_ignores_env_file(
    paths: RuntimePaths, lay: job.Layout, capsys: pytest.CaptureFixture[str]
) -> None:
    (paths.repo_root / ".env").write_text(f"{KEY_ENV}=from-env-file\n", encoding="utf-8")
    fake = FakeCfbd()
    assert run(paths, fake, environ={}) == 2
    captured = capsys.readouterr()
    assert KEY_ENV in captured.err and "from-env-file" not in captured.err + captured.out
    assert fake.requests == []
    assert not lay.counter.exists() and not lay.manifest.exists()
    status = last_run(lay)
    assert status["reason"] == "API_KEY_MISSING" and status["exit_code"] == 2
    assert "dotenv" not in SCRIPT.read_text(encoding="utf-8").lower()


def test_runtime_root_must_be_set_in_the_environment(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("MODEL_PREDICTION_RUNTIME_ROOT", raising=False)
    fake = FakeCfbd()
    code = job.main(["run"], http_client=fake.client(), environ={KEY_ENV: SECRET})
    assert code == 2 and fake.requests == []
    assert "MODEL_PREDICTION_RUNTIME_ROOT" in capsys.readouterr().err


def test_layout_resolves_everything_from_runtime_paths(paths: RuntimePaths, lay: job.Layout) -> None:
    assert lay.snapshot_root == paths.research_root / "cfbd_snapshots"
    assert lay.counter == paths.research_root / "college_data_api" / "cfbd_snapshot_calls.jsonl"
    assert lay.manifest == lay.snapshot_root / "manifest.jsonl"
    assert lay.lock == paths.lock_root / "cfbd_snapshot.lock"
    assert paths.repo_root / "data" / "research" in lay.search_roots


def test_check_key_reports_presence_only(
    paths: RuntimePaths, lay: job.Layout, capsys: pytest.CaptureFixture[str]
) -> None:
    assert job.main(["check-key"], environ={KEY_ENV: SECRET}) == 0
    out = capsys.readouterr().out
    assert json.loads(out) == {"env_var": KEY_ENV, "key_present": True} and SECRET not in out
    assert job.main(["check-key"], environ={}) == 2
    assert json.loads(capsys.readouterr().out)["key_present"] is False
    assert not lay.snapshot_root.exists()


# -- endpoints, seasons, gates ---------------------------------------------------------------------------


def test_seasons_rule_boundary() -> None:
    assert job.seasons_for(datetime(2027, 7, 31, 23, 59, 59, tzinfo=UTC)) == (2026, 2027)
    assert job.seasons_for(datetime(2027, 8, 1, 0, 0, 0, tzinfo=UTC)) == (2027, 2028)
    assert job.seasons_for(datetime(2026, 11, 28, tzinfo=UTC)) == (2026, 2027)


def test_full_run_requests_every_endpoint_and_season_once(paths: RuntimePaths, lay: job.Layout) -> None:
    fake = FakeCfbd()
    fake.overrides[("ratings/fpi", 2026)] = lambda _r: httpx.Response(404, json={"error": "nope"})
    assert run(paths, fake) == 0
    assert len(fake.requests) == 14
    assert {FakeCfbd.pair(r) for r in fake.requests} == {
        (e, y) for e, _ in job.ENDPOINTS for y in (2026, 2027)
    }
    assert all(dict(r.url.params) == {"year": str(r.url.params["year"])} for r in fake.requests)
    bad = [r for r in fetch_rows(lay) if r["outcome"] == "http_error"]
    assert [(r["endpoint"], r["season"], r["http_status"]) for r in bad] == [("ratings/fpi", 2026, 404)]


def test_monthly_budget_pooled_with_other_tools_stops_before_request(
    paths: RuntimePaths, lay: job.Layout
) -> None:
    """SAFEGUARD budget: 299 calls by other tools this month leave room for exactly one request."""
    seed_calls(paths.repo_root, 299, datetime(2026, 11, 3, tzinfo=UTC))
    seed_calls(paths.repo_root, 400, datetime(2026, 10, 3, tzinfo=UTC), name="old")
    fake = FakeCfbd()
    assert run(paths, fake) == 3
    assert len(fake.requests) == 1
    assert last_run(lay)["reason"] == "BUDGET_EXHAUSTED"


def test_budget_counts_own_attempts_too(paths: RuntimePaths, lay: job.Layout) -> None:
    seed_calls(paths.repo_root, 290, datetime(2026, 11, 3, tzinfo=UTC))
    fake = FakeCfbd()
    assert run(paths, fake, "--max-calls-per-run", "50") == 3
    assert len(fake.requests) == 10  # 290 + 10 own attempts = 300, the eleventh would pass the budget
    assert last_run(lay)["reason"] == "BUDGET_EXHAUSTED"


def test_server_remaining_below_floor_stops_on_own_counter(paths: RuntimePaths, lay: job.Layout) -> None:
    seed_own(lay, {"kind": "result", "at_utc": "2026-11-20T00:00:00+00:00", "remaining_after": 650})
    fake = FakeCfbd()
    assert run(paths, fake) == 3
    assert fake.requests == [] and last_run(lay)["reason"] == "SERVER_REMAINING_BELOW_FLOOR"


def test_server_remaining_below_floor_stops_on_other_tools_quota_file(
    paths: RuntimePaths, lay: job.Layout
) -> None:
    quota = paths.repo_root / "data" / "research" / "cbbd" / "_quota.json"
    quota.parent.mkdir(parents=True)
    quota.write_text(json.dumps({"remaining": 650, "at_utc": "2026-11-27T08:00:00+00:00"}), encoding="utf-8")
    fake = FakeCfbd()
    assert run(paths, fake) == 3
    assert fake.requests == [] and last_run(lay)["reason"] == "SERVER_REMAINING_BELOW_FLOOR"


def test_quota_reading_from_a_previous_month_is_ignored(paths: RuntimePaths) -> None:
    quota = paths.repo_root / "data" / "research" / "cbbd" / "_quota.json"
    quota.parent.mkdir(parents=True)
    quota.write_text(json.dumps({"remaining": 10, "at_utc": "2026-10-30T08:00:00+00:00"}), encoding="utf-8")
    fake = FakeCfbd()
    assert run(paths, fake) == 0 and len(fake.requests) == 14


def test_header_below_floor_stops_the_next_pair(paths: RuntimePaths, lay: job.Layout) -> None:
    fake = FakeCfbd(remaining=700)  # the first response reports 699
    assert run(paths, fake) == 3
    assert len(fake.requests) == 1 and last_run(lay)["reason"] == "SERVER_REMAINING_BELOW_FLOOR"


def test_missing_quota_header_stops_the_run_blind(paths: RuntimePaths, lay: job.Layout) -> None:
    fake = FakeCfbd()
    fake.send_header = False
    assert run(paths, fake) == 3
    assert len(fake.requests) == 1 and last_run(lay)["reason"] == "QUOTA_HEADER_MISSING"
    assert fetch_rows(lay)[0]["stored"] is True  # the body is evidence and is still kept


def test_run_cap_stops_the_run(paths: RuntimePaths, lay: job.Layout) -> None:
    fake = FakeCfbd()
    assert run(paths, fake, "--max-calls-per-run", "3") == 3
    assert len(fake.requests) == 3 and last_run(lay)["reason"] == "RUN_CAP_REACHED"


def test_unreadable_counter_fails_closed(paths: RuntimePaths, lay: job.Layout) -> None:
    """SAFEGUARD strict reader: a malformed line, a directory, a bad _calls.jsonl or a bad _quota.json."""
    seed_own(lay, {"kind": "attempt", "at_utc": "2026-11-20T00:00:00+00:00"})
    with lay.counter.open("a", encoding="utf-8") as handle:
        handle.write("{not json\n")
    fake = FakeCfbd()
    assert run(paths, fake) == 2 and fake.requests == []
    lay.counter.unlink()
    lay.counter.mkdir()
    assert run(paths, fake) == 2 and fake.requests == []
    lay.counter.rmdir()
    calls = seed_calls(paths.repo_root, 2, datetime(2026, 11, 3, tzinfo=UTC))
    with calls.open("a", encoding="utf-8") as handle:
        handle.write('{"at_utc": "yesterday"}\n')
    assert run(paths, fake) == 2 and fake.requests == []
    calls.unlink()
    quota = paths.repo_root / "data" / "research" / "cbbd" / "_quota.json"
    quota.parent.mkdir(parents=True)
    quota.write_text("{broken", encoding="utf-8")
    assert run(paths, fake) == 2 and fake.requests == []
    assert last_run(lay)["reason"] == "COUNTER_OR_MANIFEST_UNREADABLE"


def test_counter_behind_manifest_fails_closed(paths: RuntimePaths, lay: job.Layout) -> None:
    lay.manifest.parent.mkdir(parents=True)
    with lay.manifest.open("a", encoding="utf-8") as handle:
        for index in range(3):
            row = {
                "kind": "fetch",
                "endpoint": "talent",
                "season": 2020,
                "requested_at_utc": f"2026-11-2{index}T00:00:00+00:00",
                "outcome": "http_error",
            }
            handle.write(json.dumps(row) + "\n")
    fake = FakeCfbd()
    assert run(paths, fake) == 2
    assert fake.requests == [] and not lay.counter.exists()
    assert last_run(lay)["reason"] == "COUNTER_BEHIND_MANIFEST"


def test_unreadable_manifest_fails_closed(paths: RuntimePaths, lay: job.Layout) -> None:
    lay.manifest.parent.mkdir(parents=True)
    lay.manifest.write_text("garbage\n", encoding="utf-8")
    fake = FakeCfbd()
    assert run(paths, fake) == 2 and fake.requests == []
    assert (
        lay.manifest.read_text(encoding="utf-8") == "garbage\n"
    )  # nothing appended to a manifest we cannot read


def test_http_429_stops_run_and_sets_cooldown(paths: RuntimePaths, lay: job.Layout) -> None:
    """SAFEGUARD 429: one request after the limit, a cooldown, and a resume that fetches only what is missing."""
    fake = FakeCfbd()
    fake.overrides[("ratings/elo", 2026)] = lambda _r: httpx.Response(429, headers={"retry-after": "120"})
    clock = Clock()
    assert run(paths, fake, clock=clock) == 3
    assert len(fake.requests) == 2 and last_run(lay)["reason"] == "RATE_LIMITED"
    until = datetime.fromisoformat(json.loads(lay.cooldown.read_text(encoding="utf-8"))["until_utc"])
    assert timedelta(seconds=119) < until - START < timedelta(seconds=130)
    again = FakeCfbd()
    assert run(paths, again, clock=Clock(START + timedelta(seconds=30))) == 3
    assert again.requests == [] and last_run(lay)["reason"] == "COOLDOWN_ACTIVE"
    resumed = FakeCfbd()
    assert run(paths, resumed, clock=Clock(until + timedelta(seconds=5))) == 0
    assert len(resumed.requests) == 13
    assert ("ratings/sp", 2026) not in {FakeCfbd.pair(r) for r in resumed.requests}


def test_transport_error_stops_without_retry(paths: RuntimePaths, lay: job.Layout) -> None:
    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("secret detail", request=request)

    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return boom(request)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    code = job.main(["run"], paths=paths, http_client=client, environ={KEY_ENV: SECRET}, clock=Clock())
    assert code == 3 and len(requests) == 1
    row = fetch_rows(lay)[0]
    assert row["outcome"] == "transport_error" and row["error"] == "ConnectError"
    assert "secret detail" not in lay.manifest.read_text(encoding="utf-8")


def test_auth_refused_stops(paths: RuntimePaths, lay: job.Layout) -> None:
    fake = FakeCfbd()
    fake.default_status = 401
    fake.overrides[("ratings/sp", 2026)] = lambda _r: httpx.Response(401, json={"error": "no"})
    assert run(paths, fake) == 2
    assert len(fake.requests) == 1 and last_run(lay)["reason"] == "AUTH_REFUSED"


# -- storage ---------------------------------------------------------------------------------------------


def test_existing_snapshot_file_is_never_overwritten(
    paths: RuntimePaths, lay: job.Layout, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SAFEGUARD never-overwrite: a file already at the exact path keeps its bytes and the run fails closed."""
    narrow(monkeypatch, "ratings/sp")
    body = httpx.Response(200, json=[{"endpoint": "ratings/sp", "season": 2026, "n": 1}]).content
    sha = hashlib.sha256(body).hexdigest()
    clock = Clock()
    # The clock advances one second per read, so predict the fetch time the job will use: read order is
    # main started_at, run start, gate, requested_at, fetched_at.
    fetched = START + timedelta(seconds=4)
    target = (
        lay.snapshot_root
        / fetched.strftime("%Y-%m-%d")
        / job._body_file_name("ratings/sp", 2026, fetched, sha)
    )
    target.parent.mkdir(parents=True)
    target.write_bytes(b"PRE-EXISTING EVIDENCE")
    fake = FakeCfbd()
    assert run(paths, fake, "--seasons", "2026", clock=clock) == 2
    assert target.read_bytes() == b"PRE-EXISTING EVIDENCE"
    assert last_run(lay)["reason"] == "SNAPSHOT_INTEGRITY_ERROR"
    assert fetch_rows(lay)[0]["outcome"] == "integrity_error"


def test_unchanged_body_is_logged_not_restored(
    paths: RuntimePaths, lay: job.Layout, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeCfbd()
    fake.same_body = True
    assert run(paths, fake, "--seasons", "2026", clock=Clock()) == 0
    first_files = sorted(p for p in lay.snapshot_root.rglob("*.json") if p.parent != lay.snapshot_root)
    assert (
        len(first_files) == 14
    )  # 7 endpoints, identical [] bodies, each stored with a sidecar (dedup keys on endpoint)
    week_later = FakeCfbd()
    week_later.same_body = True
    assert run(paths, week_later, "--seasons", "2026", clock=Clock(START + timedelta(days=7))) == 0
    assert (
        sorted(p for p in lay.snapshot_root.rglob("*.json") if p.parent != lay.snapshot_root) == first_files
    )
    second = [r for r in fetch_rows(lay) if r["fetched_at_utc"] > (START + timedelta(days=6)).isoformat()]
    assert len(second) == 7 and all(r["stored"] is False for r in second)
    first_paths = {r["body_path"] for r in fetch_rows(lay) if r["stored"]}
    assert {r["body_path"] for r in second} == first_paths
    assert len(lines(lay.counter)) == 28  # both runs' attempts and results are counted


def test_resume_skips_pairs_ok_within_window(paths: RuntimePaths) -> None:
    assert run(paths, FakeCfbd(), clock=Clock()) == 0
    again = FakeCfbd()
    assert run(paths, again, clock=Clock(START + timedelta(hours=1))) == 0
    assert again.requests == []
    forced = FakeCfbd()
    assert run(paths, forced, "--refresh-after-hours", "0", clock=Clock(START + timedelta(hours=1))) == 0
    assert len(forced.requests) == 14


def test_late_run_does_not_skip_next_week(paths: RuntimePaths, lay: job.Layout) -> None:
    assert run(paths, FakeCfbd(), clock=Clock(START + timedelta(days=2))) == 0  # two days late
    nxt = FakeCfbd()
    assert run(paths, nxt, clock=Clock(START + timedelta(days=7))) == 0  # five days after that
    assert len(nxt.requests) == 14


def test_month_cross_check_uses_requested_at(
    paths: RuntimePaths, lay: job.Layout, monkeypatch: pytest.MonkeyPatch
) -> None:
    narrow(monkeypatch, "talent")
    clock = Clock(datetime(2026, 11, 30, 23, 59, 59, tzinfo=UTC), step_seconds=0)
    fake = FakeCfbd()
    fake.on_request = lambda: setattr(clock, "now", datetime(2026, 12, 1, 0, 0, 1, tzinfo=UTC))
    assert run(paths, fake, "--seasons", "2026", clock=clock) == 0
    row = fetch_rows(lay)[0]
    assert row["requested_at_utc"].startswith("2026-11-30") and row["fetched_at_utc"].startswith("2026-12-01")
    december = FakeCfbd()
    code = run(
        paths,
        december,
        "--seasons",
        "2026",
        "--refresh-after-hours",
        "0",
        clock=Clock(START.replace(month=12)),
    )
    assert code == 0 and len(december.requests) == 1


def test_api_key_never_written_or_logged(
    paths: RuntimePaths,
    lay: job.Layout,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """SAFEGUARD key: happy, 429 and 401 runs leave the secret only in the Authorization header."""
    caplog.set_level(logging.DEBUG)
    happy = FakeCfbd()
    assert run(paths, happy, "--seasons", "2026", clock=Clock()) == 0
    limited = FakeCfbd()
    limited.overrides[("ratings/elo", 2027)] = lambda _r: httpx.Response(429)
    assert run(paths, limited, "--seasons", "2027", clock=Clock(START + timedelta(days=10))) == 3
    refused = FakeCfbd()
    refused.overrides[("ratings/sp", 2028)] = lambda _r: httpx.Response(401)
    assert run(paths, refused, "--seasons", "2028", clock=Clock(START + timedelta(days=20))) == 2
    captured = capsys.readouterr()
    assert SECRET not in captured.out + captured.err and SECRET not in caplog.text
    assert SECRET.encode() not in all_bytes(tmp_path)
    for fake in (happy, limited, refused):
        for request in fake.requests:
            assert request.headers["authorization"] == f"Bearer {SECRET}"
            assert SECRET not in str(request.url)
    assert any("cfbd snapshot" in record.getMessage() for record in caplog.records)


def test_second_concurrent_run_exits_75_without_request(paths: RuntimePaths, lay: job.Layout) -> None:
    """SAFEGUARD lock: a held lock means skip, with no request and no counter change."""
    handle = acquire_lock(lay.lock)
    assert handle is not None
    try:
        fake = FakeCfbd()
        assert run(paths, fake) == 75
        assert fake.requests == [] and not lay.counter.exists() and not lay.manifest.exists()
    finally:
        release_lock(handle)
    assert run(paths, FakeCfbd()) == 0  # released: the next run proceeds


# -- point-in-time helper and status ---------------------------------------------------------------------


def _row(fetched: str, endpoint: str = "ratings/sp", season: int = 2027, outcome: str = "ok") -> dict:
    return {
        "kind": "fetch",
        "endpoint": endpoint,
        "season": season,
        "fetched_at_utc": fetched,
        "outcome": outcome,
    }


def test_eligible_snapshot_point_in_time() -> None:
    t = datetime(2027, 8, 1, 12, 0, 0, tzinfo=UTC)
    rows = [
        _row("2027-08-01T13:00:00+00:00"),  # after T
        _row("2027-08-01T12:00:00+00:00"),  # exactly T: the bound is inclusive
        _row("2027-08-01T11:00:00+00:00"),
        _row("2027-08-01T23:59:00+00:00"),  # same UTC date as T, after it
        _row("2027-08-01T12:00:00+00:00", season=2026),
        _row("2027-08-01T12:00:00+00:00", outcome="http_error"),
    ]
    assert job.eligible_snapshot(rows, endpoint="ratings/sp", season=2027, decision_at_utc=t)[
        "fetched_at_utc"
    ] == ("2027-08-01T12:00:00+00:00")
    cutoff = datetime(
        2027, 8, 1, 12, 0, 0, tzinfo=UTC
    )  # first kickoff: fetched at or after it is never eligible
    got = job.eligible_snapshot(
        rows,
        endpoint="ratings/sp",
        season=2027,
        decision_at_utc=t + timedelta(days=30),
        preseason_cutoff_utc=cutoff,
    )
    assert got["fetched_at_utc"] == "2027-08-01T11:00:00+00:00"
    assert job.eligible_snapshot(rows, endpoint="talent", season=2027, decision_at_utc=t) is None
    with pytest.raises(ValueError):
        job.eligible_snapshot(rows, endpoint="ratings/sp", season=2027, decision_at_utc=datetime(2027, 8, 1))  # noqa: DTZ001 - naive on purpose
    with pytest.raises(ValueError):
        job.eligible_snapshot(
            rows,
            endpoint="ratings/sp",
            season=2027,
            decision_at_utc=t,
            preseason_cutoff_utc=datetime(2027, 8, 1),  # noqa: DTZ001 - naive on purpose
        )


def test_status_reports_without_network(
    paths: RuntimePaths, lay: job.Layout, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    seed_calls(paths.repo_root, 5, datetime(2026, 11, 3, tzinfo=UTC))
    assert run(paths, FakeCfbd(), clock=Clock()) == 0
    capsys.readouterr()
    fake = FakeCfbd()
    assert (
        job.main(["status"], paths=paths, http_client=fake.client(), clock=Clock(START + timedelta(hours=5)))
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert fake.requests == []
    assert report["snapshot_attempts_month"] == 14 and report["other_cfbd_calls_month"] == 5
    assert report["pooled_attempts_month"] == 19 and report["budget_left"] == 281
    assert report["server_remaining"] == 2486
    assert 4.5 < report["newest_ok_fetch_age_hours"] < 5.5
    assert report["latest_run"]["exit_code"] == 0 and report["cooldown"] is None


# -- the counter module ----------------------------------------------------------------------------------


def test_counter_month_usage_strict(tmp_path: Path) -> None:
    path = tmp_path / "c.jsonl"
    path.write_text(
        "\n".join(
            json.dumps(r)
            for r in (
                {"kind": "attempt", "at_utc": "2026-11-30T23:59:59+00:00", "remaining_after": None},
                {"kind": "attempt", "at_utc": "2026-12-01T00:00:00+00:00"},
                {"kind": "result", "at_utc": "2026-11-30T23:59:59+00:00", "remaining_after": 900},
                {"kind": "result", "at_utc": "2026-11-15T00:00:00+00:00", "remaining_after": 111},
            )
        )
        + "\n",
        encoding="utf-8",
    )
    november = budget.read_own_usage(path, "2026-11")
    assert (november.attempts, november.last_remaining) == (1, 900)  # results are not counted
    assert budget.read_own_usage(path, "2026-12").attempts == 1
    assert budget.read_own_usage(tmp_path / "missing.jsonl", "2026-11").attempts == 0
    with path.open("a", encoding="utf-8") as handle:
        handle.write("[1, 2]\n")
    with pytest.raises(budget.BudgetUnreadableError):
        budget.read_own_usage(path, "2026-11")


def test_external_readers_never_write(paths: RuntimePaths) -> None:
    calls = seed_calls(paths.repo_root, 3, datetime(2026, 11, 3, tzinfo=UTC))
    quota = calls.with_name("_quota.json")
    quota.write_text(json.dumps({"remaining": 2700, "at_utc": "2026-11-27T00:00:00+00:00"}), encoding="utf-8")
    before = (calls.read_bytes(), quota.read_bytes(), calls.stat().st_mtime_ns, quota.stat().st_mtime_ns)
    call_files, quota_files = budget.discover_external_files([paths.repo_root / "data" / "research"])
    usage = budget.read_external_usage(call_files, quota_files, "2026-11")
    assert (usage.cfbd_calls, usage.server_remaining) == (3, 2700)
    assert before == (
        calls.read_bytes(),
        quota.read_bytes(),
        calls.stat().st_mtime_ns,
        quota.stat().st_mtime_ns,
    )


# -- registration script (parsed and read, never executed) -----------------------------------------------


def test_register_script_is_opt_in() -> None:
    text = REGISTER_PS1.read_text(encoding="utf-8")
    for needle in (
        "[switch]$Enable",
        "'ModelPrediction-CfbdSnapshot'",
        "cfbd_snapshot_priors.py",
        "-Weekly",
        "S4U",
        "-Priority 7",
        "exit `$LASTEXITCODE",
    ):
        assert needle in text, needle
    for forbidden in ("Unregister-ScheduledTask", "Start-ScheduledTask", "CFBD_API_KEY", "run_supervisor"):
        assert forbidden not in text, forbidden
    dry_run_exit = text.index("exit 0")
    assert text.index("if (-not $Enable)") < dry_run_exit
    for cmdlet in re.findall(r"\b(?:Register|New|Get|Set)-ScheduledTask\w*", text):
        assert text.index(cmdlet) > dry_run_exit, cmdlet
    assert text.index("Register-ScheduledTask -TaskName") > dry_run_exit


@pytest.mark.skipif(shutil.which("powershell") is None, reason="powershell not available")
def test_register_script_parses() -> None:
    command = (
        "$e=$null;$t=$null;"
        f"[void][System.Management.Automation.Language.Parser]::ParseFile('{REGISTER_PS1}',[ref]$t,[ref]$e);"
        "exit $e.Count"
    )
    done = subprocess.run(["powershell", "-NoProfile", "-Command", command], check=False, capture_output=True)
    assert done.returncode == 0, done.stdout + done.stderr
