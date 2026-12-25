import os
from collections.abc import Iterator
from pathlib import Path

import pytest
import yaml

# Dropped here, before any model_prediction import, and not only in the autouse
# fixture below: auto_executor, auto_buyer_ledger and polymarket_execute resolve
# RuntimePaths at import, so with the variable set in the shell their path
# constants bound to the live runtime root during collection. A test that
# missed one patch then wrote there (52 fake LIVE_EXECUTION rows in the live
# auto_buyer_cycle_history.jsonl, 2026-11-07 to 11-13).
# Popping it is not enough on its own: RuntimePaths.resolve() falls back to the
# repo .env, and polymarket_execute loads that file (runtime root and live
# credentials) into os.environ at import. The skip flag turns both off for the
# whole test process.
os.environ["MODEL_PREDICTION_SKIP_DOTENV"] = "1"
os.environ.pop("MODEL_PREDICTION_RUNTIME_ROOT", None)

from model_prediction.audit import AuditLog
from model_prediction.bans import TeamBanList
from model_prediction.entities import EntityRegistry

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _clear_runtime_root_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clear MODEL_PREDICTION_RUNTIME_ROOT for all tests.

    Tests that need the env var set use monkeypatch.setenv() themselves, which
    overrides this autouse clear.  Without this, tests assume a repo-local
    data/ fallback but the env var points to the real runtime on E:, causing
    path-mismatch failures.
    """
    monkeypatch.delenv("MODEL_PREDICTION_RUNTIME_ROOT", raising=False)


@pytest.fixture(autouse=True)
def _capture_websocket_off(monkeypatch: pytest.MonkeyPatch) -> None:
    """The slate CLI hands the capture a real WebSocket fetcher by default; no test may open that
    socket, even from a shell holding credentials. The tests of the switch itself override this."""
    monkeypatch.setenv("POLYMARKET_CAPTURE_WS", "off")


@pytest.fixture(autouse=True)
def _live_cash_check_stubbed(monkeypatch: pytest.MonkeyPatch) -> None:
    """A live buyer cycle reads the account balance once (a real GET). Every test gets ample cash and
    no network; the tests of the check itself override ``_live_cash_check`` or call the executor."""
    from model_prediction.portfolio import auto_executor

    monkeypatch.setattr(
        auto_executor, "_live_cash_check", lambda: {"status": "ok", "available_cash_usd": 1_000_000.0}
    )


@pytest.fixture(autouse=True)
def _hand_order_audit_isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A live buyer pass reads today's hand orders from the CLI's audit chain (the repo's
    data/events.jsonl by default). Every test reads an empty one in its own tmp dir instead; the
    tests of that read point it at a file of their own."""
    from model_prediction.portfolio import auto_executor

    monkeypatch.setattr(
        auto_executor, "_hand_order_audit_path", lambda: tmp_path / "hand-orders-events.jsonl"
    )


@pytest.fixture(autouse=True)
def _open_picks_refresh_follows_the_stubbed_read(monkeypatch: pytest.MonkeyPatch) -> None:
    """The cycle re-reads the open rows from the canonical ledger right before its live pass
    (``_refresh_open_cohort_picks``). Tests that stub ``_read_cohort_candidate_picks`` hand the cycle
    their own rows, so the refresh keeps them; tests/test_auto_buyer_fresh_picks.py restores the real one."""
    from model_prediction.portfolio import auto_executor

    monkeypatch.setattr(auto_executor, "_refresh_open_cohort_picks", lambda snapshot: snapshot)


@pytest.fixture(autouse=True)
def _real_ledger_locks_refused(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> Iterator[list[str]]:
    """Fail any test that locks a ledger under this checkout's own data folder.

    Run from the live folder, such a test takes the lock the scheduled jobs wait on and can rewrite the
    workbook: test_cmd_calibrate_cli read every live Main and Flat ledger this way until 2026-12-24.
    The refusal comes before the lock file or its folder is made. It is an AssertionError because callers
    such as the calibration pipeline skip a ledger on OSError or ValueError; a caller that swallows this
    too is still caught at teardown. Not covered: a ledger opened in a subprocess.
    """
    from model_prediction.ledger import PickLedger
    from model_prediction.model_ledger import ModelLedger

    real_data = (PROJECT_ROOT / "data").resolve()
    refused: list[str] = []

    def _guard(ledger_class: type) -> None:
        real_lock = ledger_class._lock

        def _lock(self):
            # A retired ledger's lock never touches the disk.
            if not getattr(self, "retired", False) and self.lock_path.resolve().is_relative_to(real_data):
                message = (
                    f"{request.node.nodeid} tried to lock a real ledger: {self.lock_path.resolve()}. "
                    "Point the test at tmp_path."
                )
                refused.append(message)
                raise AssertionError(message)
            return real_lock(self)

        monkeypatch.setattr(ledger_class, "_lock", _lock)

    _guard(PickLedger)
    _guard(ModelLedger)
    yield refused
    if refused:
        pytest.fail(refused[0], pytrace=False)


@pytest.fixture(scope="session", autouse=True)
def _dashboard_live_files_redirected(tmp_path_factory: pytest.TempPathFactory) -> None:
    """Keep the whole test session off the live server.log, cache_snapshot.pkl and dashboard_cache.db.

    On 2026-11-22 a test's leaked forever warmer appended to the live server.log
    and overwrote the live cache_snapshot.pkl. A leak like that is a thread that
    outlives its test, so a per-test patch is not enough: it is undone at
    teardown and the thread writes the live files again. `_log` and the snapshot
    helpers read these two names from common's globals at call time, so the
    redirect is set once for the session and deliberately never undone (leaked
    daemon threads keep running through interpreter shutdown). Imported here,
    not looked up in sys.modules, so a test that imports the dashboard lazily is
    covered too. Per-test patches (patch_dash, monkeypatch) restore to the sink.
    """
    from model_prediction.dashboard import common

    sink = tmp_path_factory.mktemp("dashboard-live-guard")
    common.LOG_FILE = sink / "server.log"
    common._SNAPSHOT_FILE = sink / "cache_snapshot.pkl"

    # The shared dashboard cache is built once per process, by whichever test reads picks first.
    from model_prediction import dashboard_cache

    real_get_cache = dashboard_cache.get_cache
    dashboard_cache.get_cache = lambda data_root=None, *, db_path=None: real_get_cache(
        data_root, db_path=sink / "dashboard_cache.db"
    )


@pytest.fixture
def patch_dash(monkeypatch):
    """Patch a dashboard_server attribute everywhere it's bound.

    DD-5 split dashboard_server.py into a dashboard/ package; each submodule
    imports its own copy of shared names (JOBS_FILE, DATA, read_picks, ...),
    so patching only `dashboard_server.X` no longer reaches the submodule
    that actually reads X at call time. Patching every module that binds the
    name is correct regardless of which one executes the code under test.
    """
    import sys

    import dashboard_server
    from model_prediction import dashboard as dashboard_pkg
    from model_prediction.dashboard import common, evidence, jobs, orders, picks, routes

    # status/matrix/backtests collide with same-named functions the package
    # __init__ re-exports (dashboard_pkg.status is the *function*, not the
    # module), so `from model_prediction.dashboard import status` would bind
    # the function -- pull the real submodules straight out of sys.modules.
    status = sys.modules["model_prediction.dashboard.status"]
    matrix = sys.modules["model_prediction.dashboard.matrix"]
    backtests = sys.modules["model_prediction.dashboard.backtests"]

    modules = [
        dashboard_server,
        dashboard_pkg,
        common,
        picks,
        evidence,
        status,
        matrix,
        backtests,
        orders,
        jobs,
        routes,
    ]

    def _patch(name: str, value) -> None:
        for module in modules:
            if hasattr(module, name):
                monkeypatch.setattr(module, name, value)

    return _patch


@pytest.fixture
def registry() -> EntityRegistry:
    return EntityRegistry.from_json(PROJECT_ROOT / "data/entities/teams.json")


@pytest.fixture
def ban_list(tmp_path, registry) -> TeamBanList:
    config = {
        "schema_version": "2",
        "unrelated": {"preserve": True},
        "team_ban_list": {
            "enabled": True,
            "teams": {"MLB": [], "NBA": [], "WNBA": [], "NFL": []},
            "allowed_reasons": ["manual_governance", "data_quality"],
        },
    }
    path = tmp_path / "model.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return TeamBanList(path, registry, AuditLog(tmp_path / "events.jsonl"))
