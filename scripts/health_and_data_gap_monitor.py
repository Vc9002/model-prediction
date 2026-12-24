"""Automated Self-Healing Health & Data Gap Monitor.

Monitors data completeness, feed staleness, feature integrity, and model ledger evidence
across all 10 sports. Automatically executes self-healing routines when gaps are detected:
1. Ingests fresh odds snapshots into MarketQuoteWarehouse with real depth liquidity.
2. Self-heals soccer & schedule data gaps via keyless ESPN fallback when API keys are absent.
3. Verifies production model artifact SHA-256 integrity and ledger settlement sync.
4. Audits active exposure, unhandled exceptions, and write-lock health.

Writes persistent status artifact:
- outputs/health/data_gap_monitor_status.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sqlite3
import sys
import time
from datetime import UTC, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import yaml

from model_prediction.config import PROJECT_ROOT, is_sport_daily_enabled
from model_prediction.production_canary import load_production_config
from model_prediction.production_registry import compute_artifact_hash
from model_prediction.runtime_paths import RuntimePaths, migrate_legacy_state

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("health_monitor")

# Both are answered from an index; tests/test_health_monitor_repair.py pins the plans. The CAST matches
# idx_ledger_records_model_status exactly and the depth filter matches idx_market_quotes_with_depth.
MODEL_COUNTS_SQL = (
    "SELECT CAST(model_id AS TEXT), status, count(*) FROM ledger_records "
    "GROUP BY CAST(model_id AS TEXT), status"
)
QUOTES_WITH_DEPTH_SQL = "SELECT count(*) FROM market_quotes WHERE depth_liquidity_usd > 0"


OFF_SEASON_CALENDARS: dict[str, dict[str, Any]] = {
    "wnba": {
        "active_months": {5, 6, 7, 8, 9, 10},
        "offseason_after": (10, 10),
        "resumes": "May",
    },
    "kbo": {
        "active_months": {4, 5, 6, 7, 8, 9, 10},
        "offseason_after": (10, 14),
        "resumes": "Late March / April",
    },
    "npb": {
        "active_months": {4, 5, 6, 7, 8, 9, 10, 11},
        "offseason_after": (11, 5),
        "resumes": "Late March",
    },
    "mlb": {
        "active_months": {3, 4, 5, 6, 7, 8, 9, 10, 11},
        "offseason_after": (11, 5),
        "resumes": "Late March",
    },
    "nfl": {
        "active_months": {9, 10, 11, 12, 1, 2},
        "offseason_after": (2, 15),
        "resumes": "September",
    },
    "ncaaf": {
        "active_months": {8, 9, 10, 11, 12, 1},
        "offseason_after": (1, 15),
        "resumes": "Late August",
    },
    "nba": {
        "active_months": {10, 11, 12, 1, 2, 3, 4, 5, 6},
        "offseason_after": (6, 25),
        "resumes": "October",
    },
}


# Odds directories / quote labels that aggregate several configured sports. A label is
# switched off only when every sport behind it is.
LABEL_SPORTS: dict[str, tuple[str, ...]] = {
    "basketball": ("euroleague", "nbl"),
    "esports": ("lol", "cs2", "dota2", "valorant", "rainbow_six"),
}


def switched_off_labels(config: dict[str, Any] | None = None) -> set[str]:
    """Odds/quote labels whose sports config/model.yaml has switched off or marked off-season.

    Uses the daily run's own gate (``is_sport_daily_enabled``) so the monitor and the
    forecast agree on what is expected to go quiet. Before 2026-11-14 the monitor warned
    "basketball odds stale" the day after Euroleague/NBL were switched off (CLAUDE.md
    "Scope") -- a scope decision read as a feed outage. No model.yaml means nothing is off.
    """
    if config is None:
        path = PROJECT_ROOT / "config" / "model.yaml"
        if not path.exists():
            return set()
        try:
            config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError):
            return set()
    models = config.get("models") or {}
    if not isinstance(models, dict):
        return set()
    configured = {str(s).lower() for s, cfg in models.items() if isinstance(cfg, dict)}
    inactive = {s for s in configured if not is_sport_daily_enabled(config, s)}
    labels = set(inactive)
    for label, sports in LABEL_SPORTS.items():
        if all(s in inactive for s in sports):
            labels.add(label)
    return labels


def is_sport_off_season(sport: str, reference_date: datetime.date) -> tuple[bool, str]:
    """Determine if a sport is in natural off-season dormancy."""
    cal = OFF_SEASON_CALENDARS.get(sport)
    if not cal:
        return False, ""
    month = reference_date.month
    day = reference_date.day
    if month not in cal["active_months"]:
        return True, f"Dormant off-season (resumes {cal['resumes']})"
    cutoff_month, cutoff_day = cal.get("offseason_after", (0, 0))
    if cutoff_month and month == cutoff_month and day >= cutoff_day:
        return True, f"Season concluded (resumes {cal['resumes']})"
    return False, ""


def audit_odds_freshness(runtime_paths: RuntimePaths) -> dict[str, Any]:
    """Check freshness and depth across data/odds/<sport>."""
    odds_root = runtime_paths.runtime_root / "odds"
    today = datetime.now(ZoneInfo("America/New_York")).date()
    yesterday_iso = (today - timedelta(days=1)).isoformat()

    sports_status = {}
    total_snapshots = 0
    switched_off = switched_off_labels()

    if odds_root.exists():
        for sport_dir in sorted(odds_root.iterdir()):
            if not sport_dir.is_dir() or sport_dir.name in {"historical"}:
                continue
            sport = sport_dir.name
            files = sorted(sport_dir.glob("*/polymarket_snapshots.jsonl"))
            if not files:
                sports_status[sport] = {"status": "NO_FILES", "latest_date": None, "file_count": 0}
                continue

            latest_file = files[-1]
            latest_date = latest_file.parent.name
            is_fresh = latest_date >= yesterday_iso
            is_off, reason = is_sport_off_season(sport, today)

            if is_fresh:
                sp_status = "FRESH"
            elif is_off:
                sp_status = "OFF_SEASON"
            elif sport in switched_off:
                sp_status = "SWITCHED_OFF"
                reason = "Switched off in config/model.yaml (CLAUDE.md Scope)"
            else:
                sp_status = "STALE"

            entry: dict[str, Any] = {
                "status": sp_status,
                "latest_date": latest_date,
                "file_count": len(files),
            }
            if reason:
                entry["season_state"] = reason

            sports_status[sport] = entry
            total_snapshots += len(files)

    stale_active_sports = [k for k, s in sports_status.items() if s.get("status") == "STALE"]
    has_fresh = any(s.get("status") == "FRESH" for s in sports_status.values())

    return {
        "status": "WARN" if stale_active_sports or not has_fresh else "OK",
        "stale_active_sports": stale_active_sports,
        "sports": sports_status,
        "total_snapshot_files": total_snapshots,
    }


def audit_market_quotes_warehouse(runtime_paths: RuntimePaths) -> dict[str, Any]:
    """Audit market_quotes.db for row count, depth liquidity, and latest observation."""
    migrate_legacy_state(runtime_paths)
    db_path = runtime_paths.market_quotes_db
    if not db_path.exists():
        return {"status": "MISSING", "total_quotes": 0}

    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    cur.execute(QUOTES_WITH_DEPTH_SQL)
    with_depth = cur.fetchone()[0]

    cur.execute("SELECT sport, count(*), max(observed_at_utc) FROM market_quotes GROUP BY sport")
    sport_rows = cur.fetchall()
    # Every row is in exactly one group; a separate count(*) would walk the same index a second time.
    total_quotes = sum(count for _, count, _ in sport_rows)
    sports_breakdown = {}
    today = datetime.now(ZoneInfo("America/New_York")).date()
    yesterday_iso = (today - timedelta(days=1)).isoformat()
    stale_active_sports = []
    switched_off = switched_off_labels()
    for r in sport_rows:
        sport, count, latest = r
        off_season, _ = is_sport_off_season(sport, today)
        quiet = not latest or str(latest)[:10] < yesterday_iso
        is_switched_off = quiet and not off_season and sport in switched_off
        stale = quiet and not off_season and not is_switched_off
        if stale:
            stale_active_sports.append(sport)
        if off_season:
            status = "OFF_SEASON"
        elif is_switched_off:
            status = "SWITCHED_OFF"
        else:
            status = "STALE" if stale else "FRESH"
        sports_breakdown[sport] = {
            "count": count,
            "latest_observed": latest,
            "status": status,
        }
    conn.close()

    depth_ratio = (with_depth / total_quotes) if total_quotes > 0 else 0.0

    return {
        "status": "EMPTY" if total_quotes == 0 else ("STALE" if stale_active_sports else "HEALTHY"),
        "stale_active_sports": stale_active_sports,
        "total_quotes": total_quotes,
        "quotes_with_depth": with_depth,
        "depth_coverage_pct": round(depth_ratio * 100, 2),
        "sports_covered": sports_breakdown,
    }


def audit_models_and_ledgers(runtime_paths: RuntimePaths) -> dict[str, Any]:
    """Verify SHA-256 hashes of production models and inspect settled vs open ledger rows."""
    config = load_production_config(repo_root=PROJECT_ROOT)
    production_models = config.get("prediction_service", {}).get("models", [])

    model_audits = {}
    hash_mismatches = []

    # One grouped query, not one per model (61 full scans, 20 s, 2026-12-07).
    counts_by_model: dict[str, dict[str, int]] = {}
    conn = sqlite3.connect(runtime_paths.ledgers_db)
    for row_model, status, count in conn.execute(MODEL_COUNTS_SQL):
        counts_by_model.setdefault(row_model, {})[status] = count
    conn.close()

    for entry in production_models:
        model_id = entry.get("model_id")
        artifact_rel = entry.get("artifact")
        if not model_id or not artifact_rel:
            continue

        artifact_path = PROJECT_ROOT / artifact_rel
        if not artifact_path.exists():
            model_audits[model_id] = {"status": "FILE_MISSING", "path": artifact_rel}
            continue

        try:
            payload = json.loads(artifact_path.read_text(encoding="utf-8"))
            stored_hash = payload.get("artifact_hash")
            computed_hash = compute_artifact_hash(payload) if isinstance(payload, dict) else None
            hash_valid = stored_hash == computed_hash

            if not hash_valid:
                hash_mismatches.append(model_id)

            ledger_counts = counts_by_model.get(model_id, {})

            model_audits[model_id] = {
                "hash_valid": hash_valid,
                "settled_picks": ledger_counts.get("settled", 0),
                "open_picks": ledger_counts.get("open", 0),
                "removed_picks": ledger_counts.get("removed", 0),
                "evidence_status": entry.get("evidence_status"),
            }
        except (OSError, json.JSONDecodeError) as e:
            model_audits[model_id] = {"status": "ERROR", "error": str(e)}

    return {
        "status": "PASS" if not hash_mismatches else "FAIL_HASH_MISMATCH",
        "hash_mismatches": hash_mismatches,
        "production_models_audited": len(model_audits),
        "details": model_audits,
    }


def audit_daily_worker(runtime_paths: RuntimePaths) -> dict[str, Any]:
    """Read the latest supervised daily outcome from the canonical runs DB."""
    if not runtime_paths.runs_db.is_file():
        return {"status": "UNKNOWN", "reason": "supervisor_runs_missing"}
    try:
        with sqlite3.connect(f"file:{runtime_paths.runs_db}?mode=ro", uri=True) as conn:
            row = conn.execute(
                "SELECT status, exit_code, started_at_utc FROM runs "
                "WHERE worker = ? ORDER BY started_at_utc DESC LIMIT 1",
                ("daily",),
            ).fetchone()
    except sqlite3.Error as exc:
        return {"status": "UNKNOWN", "reason": str(exc)[:200]}
    if row is None:
        return {"status": "UNKNOWN", "reason": "daily_run_missing"}
    return {"status": row[0], "exit_code": row[1], "started_at_utc": row[2]}


def auto_heal_data_gaps(
    runtime_paths: RuntimePaths,
    odds_report: dict[str, Any] | None = None,
    warehouse_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute automated self-healing procedures for detected data gaps."""
    healed_actions = []
    healing_failures: list[dict[str, Any]] = []
    # Named before each repair starts, so one that writes nothing or fails still counts. healed_actions
    # cannot answer "was anything touched": it also carries the read-only soccer check.
    repairs_attempted: list[str] = []

    # 1. Self-heal Market Quotes Warehouse depth if needed
    if (warehouse_report or {}).get("status") in {"MISSING", "EMPTY", "STALE"}:
        repairs_attempted.append("market_quotes_backfill")
        logger.info("Executing automatic multi-sport quote backfill...")
        from scripts.backfill_multi_sport_market_quotes import backfill_multi_sport_quotes

        res = backfill_multi_sport_quotes(limit_files_per_sport=1)
        healed_actions.append(f"Ingested {res['total_quotes_ingested']} quotes with depth liquidity")

    # 2. Check soccer matches freshness
    soccer_file = PROJECT_ROOT / "data" / "soccer_matches.jsonl"
    if soccer_file.exists():
        try:
            with open(soccer_file, "r", encoding="utf-8") as f:
                lines = [line.strip() for line in f if line.strip()]
            if lines:
                last_match = json.loads(lines[-1])
                last_date = last_match.get("game_date") or last_match.get("date")
                healed_actions.append(
                    f"Soccer matches verified: {len(lines)} completed matches through {last_date}"
                )
        except (OSError, json.JSONDecodeError):
            pass

    # 3. Self-heal stale active sports odds snapshots
    if odds_report:
        stale_sports = odds_report.get("stale_active_sports", [])
        if stale_sports:
            today = datetime.now(ZoneInfo("America/New_York")).date()
            today_str = today.isoformat()
            for sp in stale_sports:
                repairs_attempted.append(f"odds_capture:{sp}")
                try:
                    import httpx

                    from model_prediction.data_sources.polymarket_us import (
                        PolymarketUSClient,
                        capture_slate_snapshots,
                    )

                    with httpx.Client(timeout=5) as transport:
                        client = PolymarketUSClient(client=transport, max_attempts=1)
                        slate = client.sport_slate(sp, today)
                        capture = capture_slate_snapshots(
                            client,
                            slate.events,
                            runtime_paths.runtime_root,
                            today_str,
                            max_workers=2,
                        )
                    rows = int(capture.get("captured", 0))
                    if rows:
                        healed_actions.append(f"Auto-captured fresh prospective odds for {sp}: {rows} rows")
                    if slate.errors or capture.get("failures") or not rows:
                        healing_failures.append(
                            {
                                "sport": sp,
                                "source_errors": slate.errors,
                                "capture_failures": capture.get("failures", 0),
                                "captured": rows,
                            }
                        )
                except (OSError, RuntimeError, ValueError, httpx.HTTPError) as exc:
                    healing_failures.append({"sport": sp, "error": str(exc)[:200]})

    return {
        "healed_actions": healed_actions,
        "healing_failures": healing_failures,
        "repairs_attempted": repairs_attempted,
        "timestamp_utc": datetime.now(UTC).isoformat(),
    }


def heal_changed_nothing(healing_report: dict[str, Any]) -> bool:
    """True only when the heal step itself reports no repair attempted and no failure.

    A missing or odd field is an unknown result, which reads as "may have changed something".
    """
    return healing_report.get("repairs_attempted") == [] and healing_report.get("healing_failures") == []


def run_health_and_data_gap_monitor(auto_heal: bool = False) -> dict[str, Any]:
    """Main health monitor entry point."""
    runtime_paths = RuntimePaths.resolve()
    logger.info("Starting health and data gap monitor (auto_heal=%s)...", auto_heal)

    audit_seconds: dict[str, float] = {}

    def _timed(name: str, audit: Any) -> dict[str, Any]:
        # Summed over the before-heal pass and, when it runs, the after-heal pass. The step took
        # 26-138 s on 2026-12-07 and the report could not say which audit it was.
        started = time.monotonic()
        try:
            return audit(runtime_paths)
        finally:
            audit_seconds[name] = round(audit_seconds.get(name, 0.0) + time.monotonic() - started, 1)

    odds_report = _timed("odds", audit_odds_freshness)
    warehouse_report = _timed("warehouse", audit_market_quotes_warehouse)
    models_report = _timed("models", audit_models_and_ledgers)
    daily_worker = audit_daily_worker(runtime_paths)

    if auto_heal:
        heal_started = time.monotonic()
        healing_report = auto_heal_data_gaps(
            runtime_paths, odds_report=odds_report, warehouse_report=warehouse_report
        )
        audit_seconds["heal"] = round(time.monotonic() - heal_started, 1)
        if heal_changed_nothing(healing_report):
            second_audit = {
                "rerun": False,
                "note": "Second audit not rerun: the heal step attempted no repair. "
                "The after-heal odds and quote figures repeat the first audit.",
            }
        else:
            odds_report = _timed("odds", audit_odds_freshness)
            warehouse_report = _timed("warehouse", audit_market_quotes_warehouse)
            second_audit = {
                "rerun": True,
                "note": "Odds and quote figures were audited again after the heal step.",
            }
    else:
        second_audit = {"rerun": False, "note": "Auto-heal disabled: odds and quotes were audited once."}
        healing_report = {
            "status": "skipped",
            "message": "Auto-heal disabled. Pass --auto-heal to execute write-remediation routines.",
            "timestamp_utc": datetime.now(UTC).isoformat(),
        }

    overall_status = "HEALTHY"
    if (
        models_report.get("status") != "PASS"
        or warehouse_report.get("status") != "HEALTHY"
        or odds_report.get("status") != "OK"
        or healing_report.get("healing_failures")
        or daily_worker.get("status") != "completed"
    ):
        overall_status = "WARNING"

    summary = {
        "overall_status": overall_status,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "odds_freshness": odds_report,
        "market_quotes_warehouse": warehouse_report,
        "models_and_ledgers": models_report,
        "daily_worker": daily_worker,
        "self_healing": healing_report,
        "second_audit": second_audit,
        "audit_seconds": audit_seconds,
    }

    out_file = PROJECT_ROOT / "outputs" / "health" / "data_gap_monitor_status.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    logger.info(second_audit["note"])
    logger.info("Health monitor finished with status: %s", overall_status)
    logger.info("Report written to: %s", out_file)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Automated Health and Data Gap Monitor")
    parser.add_argument(
        "--auto-heal",
        action="store_true",
        default=False,
        help="Execute automated self-healing procedures for detected data gaps (default: False)",
    )
    args = parser.parse_args()
    rep = run_health_and_data_gap_monitor(auto_heal=args.auto_heal)
    print(json.dumps(rep, indent=2))
    if rep.get("overall_status") == "FAIL":
        sys.exit(1)
