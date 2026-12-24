"""Scheduled health monitor reads and repairs the canonical runtime odds store."""

import json
import sqlite3
from datetime import datetime, timedelta
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

from model_prediction.data_sources import polymarket_us
from model_prediction.data_sources.market_warehouse import MarketQuoteWarehouse
from model_prediction.runtime_ledger_store import RuntimeLedgerStore
from model_prediction.runtime_paths import RuntimePaths
from scripts import health_and_data_gap_monitor as monitor


def test_odds_audit_reads_runtime_root_and_eastern_date(monkeypatch, tmp_path):
    repo = tmp_path / "repo"
    runtime = tmp_path / "runtime"
    today = datetime.now(ZoneInfo("America/New_York")).date().isoformat()
    old_file = runtime / "odds" / "esports" / "2020-01-01" / "polymarket_snapshots.jsonl"
    old_file.parent.mkdir(parents=True)
    old_file.write_text("{}\n", encoding="utf-8")
    misleading = repo / "data" / "odds" / "esports" / today / "polymarket_snapshots.jsonl"
    misleading.parent.mkdir(parents=True)
    misleading.write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(monitor, "PROJECT_ROOT", repo)

    result = monitor.audit_odds_freshness(RuntimePaths(repo, runtime))
    assert result["status"] == "WARN"
    assert result["stale_active_sports"] == ["esports"]
    assert result["sports"]["esports"]["latest_date"] == "2020-01-01"


def test_switched_off_sports_are_not_stale_odds(monkeypatch, tmp_path):
    """The 'basketball' odds directory is the Euroleague/NBL capture. Both were switched
    off 2026-11-13, so its silence is scope, not a feed gap; an in-scope quiet sport is."""
    import yaml

    repo = tmp_path / "repo"
    runtime = tmp_path / "runtime"
    (repo / "config").mkdir(parents=True)
    (repo / "config" / "model.yaml").write_text(
        yaml.safe_dump(
            {
                "models": {
                    "NBA": {"enabled": True},
                    "EUROLEAGUE": {"enabled": True, "daily_forecast_enabled": False},
                    "NBL": {"enabled": True, "daily_forecast_enabled": False},
                }
            }
        ),
        encoding="utf-8",
    )
    for sport in ("basketball", "nba"):
        f = runtime / "odds" / sport / "2020-01-01" / "polymarket_snapshots.jsonl"
        f.parent.mkdir(parents=True)
        f.write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(monitor, "PROJECT_ROOT", repo)

    assert monitor.switched_off_labels() == {"euroleague", "nbl", "basketball"}
    result = monitor.audit_odds_freshness(RuntimePaths(repo, runtime))

    assert result["sports"]["basketball"]["status"] == "SWITCHED_OFF"
    assert result["sports"]["nba"]["status"] == "STALE"
    assert result["stale_active_sports"] == ["nba"]


def test_auto_heal_uses_sport_slate_and_capture_signature(monkeypatch, tmp_path):
    repo = tmp_path / "repo"
    runtime = tmp_path / "runtime"
    paths = RuntimePaths(repo, runtime)
    monkeypatch.setattr(monitor, "PROJECT_ROOT", repo)
    calls = []

    class FakeClient:
        def __init__(self, *, client, max_attempts):
            assert max_attempts == 1

        def sport_slate(self, sport, game_date):
            calls.append(("slate", sport, game_date.isoformat()))
            return SimpleNamespace(events={"CS2": [{"event_id": "one"}]}, errors={})

    def capture(client, events, data_root, game_date, *, max_workers):
        calls.append(("capture", events, data_root, game_date, max_workers))
        out = runtime / "odds" / "esports" / game_date / "polymarket_snapshots.jsonl"
        out.parent.mkdir(parents=True)
        out.write_text("{}\n", encoding="utf-8")
        return {"captured": 1, "failures": 0}

    monkeypatch.setattr(polymarket_us, "PolymarketUSClient", FakeClient)
    monkeypatch.setattr(polymarket_us, "capture_slate_snapshots", capture)
    result = monitor.auto_heal_data_gaps(paths, {"stale_active_sports": ["esports"]})

    assert calls[0][:2] == ("slate", "esports")
    assert calls[1] == ("capture", {"CS2": [{"event_id": "one"}]}, runtime, calls[0][2], 2)
    assert result["healing_failures"] == []
    assert monitor.audit_odds_freshness(paths)["status"] == "OK"


def test_monitor_reports_failed_daily_worker_from_runtime(tmp_path):
    paths = RuntimePaths(tmp_path / "repo", tmp_path / "runtime")
    assert monitor.audit_daily_worker(paths)["status"] == "UNKNOWN"
    paths.runs_db.parent.mkdir(parents=True)
    with sqlite3.connect(paths.runs_db) as conn:
        conn.execute("CREATE TABLE runs (worker TEXT, status TEXT, exit_code INTEGER, started_at_utc TEXT)")
        conn.executemany(
            "INSERT INTO runs VALUES (?, ?, ?, ?)",
            [
                ("daily", "completed", 0, "2026-10-25T05:00:00Z"),
                ("daily", "failed", 1, "2026-10-26T11:30:00Z"),
            ],
        )
    assert monitor.audit_daily_worker(paths) == {
        "status": "failed",
        "exit_code": 1,
        "started_at_utc": "2026-10-26T11:30:00Z",
    }


def test_warehouse_rows_do_not_hide_stale_active_quotes(tmp_path):
    paths = RuntimePaths(tmp_path / "repo", tmp_path / "runtime")
    paths.market_quotes_db.parent.mkdir(parents=True)
    yesterday = (datetime.now(ZoneInfo("America/New_York")).date() - timedelta(days=1)).isoformat()
    with sqlite3.connect(paths.market_quotes_db) as conn:
        conn.execute(
            "CREATE TABLE market_quotes (sport TEXT, observed_at_utc TEXT, depth_liquidity_usd REAL)"
        )
        conn.execute("INSERT INTO market_quotes VALUES ('nba', '2026-10-24T20:00:00Z', 100)")
    result = monitor.audit_market_quotes_warehouse(paths)
    assert result["status"] == "STALE"
    assert result["stale_active_sports"] == ["nba"]
    with sqlite3.connect(paths.market_quotes_db) as conn:
        conn.execute("INSERT INTO market_quotes VALUES (?, ?, 100)", ("nba", yesterday + "T20:00:00Z"))
    assert monitor.audit_market_quotes_warehouse(paths)["status"] == "HEALTHY"


def test_model_audit_counts_ledger_rows_with_one_query(monkeypatch, tmp_path):
    """One query per model scanned the whole ledger each time (model_id has no index)."""
    paths = RuntimePaths(tmp_path / "repo", tmp_path / "runtime")
    models = []
    (paths.repo_root).mkdir(parents=True)
    for name in ("m1", "m2", "unused"):
        (paths.repo_root / f"{name}.json").write_text("{}", encoding="utf-8")
        models.append({"model_id": name, "artifact": f"{name}.json"})
    paths.ledgers_db.parent.mkdir(parents=True)
    with sqlite3.connect(paths.ledgers_db) as conn:
        conn.execute("CREATE TABLE ledger_records (model_id TEXT, status TEXT)")
        conn.executemany(
            "INSERT INTO ledger_records VALUES (?, ?)",
            [("m1", "open"), ("m1", "settled"), ("m1", "settled"), ("m2", "removed"), (None, "open")],
        )
    monkeypatch.setattr(monitor, "PROJECT_ROOT", paths.repo_root)
    monkeypatch.setattr(
        monitor, "load_production_config", lambda **_: {"prediction_service": {"models": models}}
    )
    statements: list[str] = []
    real_connect = sqlite3.connect

    def traced(*args, **kwargs):
        conn = real_connect(*args, **kwargs)
        conn.set_trace_callback(statements.append)
        return conn

    monkeypatch.setattr(monitor.sqlite3, "connect", traced)
    details = monitor.audit_models_and_ledgers(paths)["details"]

    counts = {name: (d["open_picks"], d["settled_picks"], d["removed_picks"]) for name, d in details.items()}
    assert counts == {"m1": (1, 2, 0), "m2": (0, 0, 1), "unused": (0, 0, 0)}
    assert len([s for s in statements if "ledger_records" in s]) == 1


def test_monitor_queries_are_answered_from_their_indexes(tmp_path):
    """Both read the whole table otherwise: 2.4 GB of ledger and 940 MB of quotes on the live files."""
    paths = RuntimePaths.for_test(tmp_path)

    def plan(conn, sql):
        return " ".join(row[3] for row in conn.execute("EXPLAIN QUERY PLAN " + sql))

    with RuntimeLedgerStore(paths) as store:
        assert "COVERING INDEX idx_ledger_records_model_status" in plan(store._conn, monitor.MODEL_COUNTS_SQL)
        # A query on model_id must not be able to use it: the research scorers read rows unordered.
        other = "SELECT pick_id, result FROM ledger_records WHERE model_id = 'x'"
        assert "idx_ledger_records_model_status" not in plan(store._conn, other)
    quotes = tmp_path / "quotes.db"
    MarketQuoteWarehouse(db_path=quotes).close()
    with sqlite3.connect(quotes) as conn:
        assert "idx_market_quotes_with_depth" in plan(conn, monitor.QUOTES_WITH_DEPTH_SQL)


def test_warehouse_audit_counts_quotes_without_a_second_scan(monkeypatch, tmp_path):
    paths = RuntimePaths(tmp_path / "repo", tmp_path / "runtime")
    paths.market_quotes_db.parent.mkdir(parents=True)
    with sqlite3.connect(paths.market_quotes_db) as conn:
        conn.execute(
            "CREATE TABLE market_quotes (sport TEXT, observed_at_utc TEXT, depth_liquidity_usd REAL)"
        )
    empty = monitor.audit_market_quotes_warehouse(paths)
    assert (empty["status"], empty["total_quotes"], empty["depth_coverage_pct"]) == ("EMPTY", 0, 0.0)
    with sqlite3.connect(paths.market_quotes_db) as conn:
        conn.executemany(
            "INSERT INTO market_quotes VALUES (?, '2026-10-24T20:00:00Z', ?)",
            [("nba", 100), ("nba", None), ("nfl", 100), (None, 100)],
        )

    statements: list[str] = []
    connect = sqlite3.connect

    def traced(*args, **kwargs):
        conn = connect(*args, **kwargs)
        conn.set_trace_callback(statements.append)
        return conn

    monkeypatch.setattr(monitor.sqlite3, "connect", traced)
    # A row with no sport is still a quote; is_sport_off_season only sees the label.
    monkeypatch.setattr(monitor, "is_sport_off_season", lambda sport, today: (True, ""))
    result = monitor.audit_market_quotes_warehouse(paths)
    assert (result["total_quotes"], result["quotes_with_depth"]) == (4, 3)
    # The live table's index is 300 MB; the plain count walked all of it again.
    assert [s for s in statements if s.strip().lower() == "select count(*) from market_quotes"] == []
    assert len([s for s in statements if "GROUP BY sport" in s]) == 1


def _run_monitor(monkeypatch, tmp_path, *, stale=(), warehouse="HEALTHY", heal=None, auto_heal=True):
    """Run the whole monitor with counted audits; the second audit of each kind reports pass 2."""
    repo = tmp_path / "repo"
    paths = RuntimePaths(repo, tmp_path / "runtime")
    passes = {"odds": 0, "warehouse": 0}

    def odds(_paths):
        passes["odds"] += 1
        return {"status": "OK", "stale_active_sports": list(stale), "pass": passes["odds"]}

    def quotes(_paths):
        passes["warehouse"] += 1
        return {"status": warehouse, "pass": passes["warehouse"]}

    monkeypatch.setattr(monitor, "PROJECT_ROOT", repo)
    monkeypatch.setattr(monitor.RuntimePaths, "resolve", lambda *a, **k: paths)
    monkeypatch.setattr(monitor, "audit_odds_freshness", odds)
    monkeypatch.setattr(monitor, "audit_market_quotes_warehouse", quotes)
    monkeypatch.setattr(monitor, "audit_models_and_ledgers", lambda _paths: {"status": "PASS"})
    monkeypatch.setattr(monitor, "audit_daily_worker", lambda _paths: {"status": "completed"})
    if heal is not None:
        monkeypatch.setattr(monitor, "auto_heal_data_gaps", lambda *a, **k: heal)
    summary = monitor.run_health_and_data_gap_monitor(auto_heal=auto_heal)
    written = json.loads((repo / "outputs/health/data_gap_monitor_status.json").read_text(encoding="utf-8"))
    assert written == summary
    assert summary["odds_freshness"]["pass"] == passes["odds"]
    assert summary["market_quotes_warehouse"]["pass"] == passes["warehouse"]
    return summary, passes


def test_second_audit_is_skipped_and_said_so_when_nothing_was_healed(monkeypatch, tmp_path):
    # The read-only soccer check adds a healed_actions line; it must not count as a repair.
    soccer = tmp_path / "repo" / "data" / "soccer_matches.jsonl"
    soccer.parent.mkdir(parents=True)
    soccer.write_text('{"game_date": "2026-12-01"}\n', encoding="utf-8")
    summary, passes = _run_monitor(monkeypatch, tmp_path)

    assert passes == {"odds": 1, "warehouse": 1}
    assert summary["self_healing"]["healed_actions"]
    assert summary["second_audit"]["rerun"] is False
    assert "not rerun" in summary["second_audit"]["note"]
    assert "repeat the first audit" in summary["second_audit"]["note"]
    assert summary["overall_status"] == "HEALTHY"


@pytest.mark.parametrize("ingested", [5, 0])
def test_second_audit_runs_after_a_quote_backfill(monkeypatch, tmp_path, ingested):
    from scripts import backfill_multi_sport_market_quotes as backfill

    monkeypatch.setattr(
        backfill, "backfill_multi_sport_quotes", lambda **_: {"total_quotes_ingested": ingested}
    )
    summary, passes = _run_monitor(monkeypatch, tmp_path, warehouse="STALE")
    assert passes == {"odds": 2, "warehouse": 2}
    assert summary["self_healing"]["repairs_attempted"] == ["market_quotes_backfill"]
    assert summary["second_audit"]["rerun"] is True


def test_second_audit_runs_after_a_failed_heal(monkeypatch, tmp_path):
    class DownClient:
        def __init__(self, **_):
            pass

        def sport_slate(self, sport, game_date):
            raise OSError("exchange down")

    monkeypatch.setattr(polymarket_us, "PolymarketUSClient", DownClient)
    summary, passes = _run_monitor(monkeypatch, tmp_path, stale=["nba"])
    assert passes == {"odds": 2, "warehouse": 2}
    assert summary["self_healing"]["repairs_attempted"] == ["odds_capture:nba"]
    assert summary["self_healing"]["healing_failures"] == [{"sport": "nba", "error": "exchange down"}]
    assert summary["second_audit"]["rerun"] is True
    assert summary["overall_status"] == "WARNING"


@pytest.mark.parametrize(
    "heal",
    [
        {},
        {"healed_actions": [], "healing_failures": []},
        {"repairs_attempted": None, "healing_failures": []},
        {"repairs_attempted": []},
        {"repairs_attempted": [], "healing_failures": [{"sport": "nba"}]},
    ],
)
def test_second_audit_runs_when_the_heal_result_is_unknown(monkeypatch, tmp_path, heal):
    summary, passes = _run_monitor(monkeypatch, tmp_path, heal=heal)
    assert passes == {"odds": 2, "warehouse": 2}
    assert summary["second_audit"]["rerun"] is True


def test_monitor_without_auto_heal_audits_once(monkeypatch, tmp_path):
    summary, passes = _run_monitor(monkeypatch, tmp_path, auto_heal=False)
    assert passes == {"odds": 1, "warehouse": 1}
    assert summary["self_healing"]["status"] == "skipped"
    assert summary["second_audit"]["rerun"] is False
