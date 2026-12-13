"""Dashboard routes module (extracted from dashboard_server.py, DD-5).

Part of the dashboard_server.py -> dashboard/ package split. See MASTER.md
DD-5 and dashboard/__init__.py for the re-export shim that keeps the old
`dashboard_server` import path and test-suite symbol references working.
"""

from __future__ import annotations

import gzip
import io
import json
import secrets
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import yaml

try:
    from openpyxl import load_workbook
except ImportError:  # pragma: no cover
    load_workbook = None  # type: ignore[assignment]


from http.server import BaseHTTPRequestHandler

from model_prediction.auto_buyer_lock import (
    AUTO_BUYER_LIVE_LOCK_SETTLE_WAIT_SECONDS,
    auto_buyer_lock_path,
    hold_live_book_lock,
)
from model_prediction.config import load_config, polymarket_edge_enabled
from model_prediction.daily_lock import acquire_lock
from model_prediction.dashboard.backtests import (
    backtests,
    market_snapshots,
    odds_summary,
)
from model_prediction.dashboard.common import (
    _DASHBOARD_TOKEN,
    _WARMING,
    OUTPUTS,
    ROOT,
    _cached,
    _inject_dashboard_token,
    _note_view,
    _set_unit_value_usd,
    _today,
    rebuild_view,
)
from model_prediction.dashboard.data_service import (
    handle as data_service_handle,
)
from model_prediction.dashboard.evidence import (
    _production_canary_status,
    model_ledger_comparison,
    production_evidence,
    record_model_ledger_decision,
)
from model_prediction.dashboard.jobs import (
    _REBUILD_VIEWS,
    job_status,
    start_action,
)
from model_prediction.dashboard.matrix import (
    matrix,
)
from model_prediction.dashboard.orders import (
    InvalidSportError,
    _audit_tail,
    _auto_adjust_unit_value,
    _decorate_pick,
    _load_archive,
    _load_orders,
    _load_portfolio_history,
    _safe_sport,
    archive_action,
    bets_view,
    dashboard_picks,
    dedupe_ledger,
    history_picks,
    live_gateway_slate,
    open_picks,
    preview_order,
    preview_paper_position_close,
    preview_position_sell,
    submit_order,
    submit_paper_position_close,
    submit_position_sell,
    today_picks,
)
from model_prediction.dashboard.picks import (
    explain_pick,
    performance_for_sport,
    read_flat_picks,
    read_picks,
    read_polymarket_picks,
    read_v9_flat_picks,
)
from model_prediction.dashboard.status import (
    _capture_health_summary,
    _clv_summary,
    _drawdown_summary,
    status,
)
from model_prediction.portfolio.auto_buyer_ledger import (
    read_auto_buyer_ledger,
    resolve_auto_buyer_log_path,
    settle_auto_buyer_ledger,
    summarize_auto_buyer_performance,
)
from model_prediction.portfolio.auto_executor import (
    PAPER_AUTO_BUYER_DATA_ROOT,
    LiveAutoBuyerAlarm,
    auto_buyer_status,
    load_auto_buyer_state,
    run_auto_buyer_cycle,
    set_auto_buyer_mode,
    set_auto_buyer_unit_value,
    toggle_auto_buyer,
    toggle_live_trading,
)
from model_prediction.portfolio.manual_bet_ledger import (
    get_manual_bankroll,
    mark_manual_bet_result,
    read_manual_bets,
    record_manual_bet,
    set_manual_bankroll,
    settle_manual_bets,
    sync_manual_bets_from_polymarket,
)
from model_prediction.portfolio.polymarket_scanner import PolymarketSlateScanner
from model_prediction.runtime_paths import RuntimePaths, rerouted_data_root


def _edge_feature_enabled(component: str) -> bool:
    """Read the persistent operator gate; configuration errors fail closed."""
    try:
        return polymarket_edge_enabled(load_config(), component)
    except (OSError, ValueError, TypeError, yaml.YAMLError):
        return False


def _edge_disabled_payload(component: str) -> dict[str, str]:
    return {
        "status": "disabled",
        "component": component,
        "reason": "operator_disabled",
    }


def _read_paper_auto_buyer_ledger() -> list[dict]:
    path = PAPER_AUTO_BUYER_DATA_ROOT / "auto_buyer_ledger.jsonl"
    if not path.exists():
        return []
    return read_auto_buyer_ledger(jsonl_path=path)


def _auto_buyer_run_lock_path() -> Path:
    """auto_buyer.lock: held by the buyer worker's cycle and the daily job's buyer steps."""
    return auto_buyer_lock_path(RuntimePaths.resolve(require_external_runtime=False))


def _settle_under_live_lock(root: Path | None) -> Any:
    """Settle a book from the dashboard. The live book (``root`` None) is also written by the live
    worker (live_pass_split), so it takes auto_buyer_live.lock after auto_buyer.lock; paper never does."""
    if root is not None:
        return settle_auto_buyer_ledger(data_root=root)
    with hold_live_book_lock(AUTO_BUYER_LIVE_LOCK_SETTLE_WAIT_SECONDS) as held:
        if held is None:
            return {
                "status": "refused",
                "error": "the live auto-buyer worker holds the live ledger; retry shortly",
            }
        return settle_auto_buyer_ledger(data_root=None)


def _run_under_auto_buyer_lock(action: Callable[[], Any]) -> tuple[int, Any]:
    """Run a dashboard write to the Auto-Buyer ledgers under auto_buyer.lock, non-blocking.

    A settle or paper-trial run rewrites the same ledger a buyer cycle reads and appends to; racing
    one loses rows or double-counts the caps. A held lock answers 409 instead of waiting.
    """
    lock = acquire_lock(_auto_buyer_run_lock_path())
    if lock is None:
        return 409, {
            "status": "refused",
            "error": "a scheduled auto-buyer or daily run holds the Auto-Buyer lock; retry shortly",
        }
    try:
        return 200, action()
    finally:
        lock.close()


_JSON_LIST_CHUNK = 256  # rows per json.dumps call when a list payload is serialised in pieces
_GZIP_MIN_BYTES = 1024


def _json_pieces(payload: Any):
    """The compact JSON of ``payload`` as byte pieces; their concatenation is exactly
    ``json.dumps(payload, default=str, separators=(",", ":")).encode()``.

    The Main/Flat pick lists are 24-33 MB of JSON, and one dumps() of them is that whole str plus a
    second bytes copy from .encode() at once (plus the gzip input), per request and per concurrent
    tab. Serialised a slice at a time the C encoder is still used and only a slice is ever a str. Only a list is
    cut up: an object's key coercion and ordering are left to dumps().
    """
    if type(payload) is list and len(payload) > _JSON_LIST_CHUNK:
        yield b"["
        for start in range(0, len(payload), _JSON_LIST_CHUNK):
            piece = json.dumps(payload[start : start + _JSON_LIST_CHUNK], default=str, separators=(",", ":"))
            yield (b"," if start else b"") + piece[1:-1].encode()
        yield b"]"
    else:
        yield json.dumps(payload, default=str, separators=(",", ":")).encode()


def _encode_body(payload: Any, accept_gzip: bool) -> tuple[bytes, bool]:
    """The response body and whether it is gzipped. Bytes payloads pass through unchanged.

    Ledger payloads are multi-MB JSON that compress ~8-10x; any body over 1 KB is gzipped when the
    client advertises support. A gzipped body is compressed piece by piece, so the uncompressed
    text never exists whole.
    """
    if isinstance(payload, bytes):
        if accept_gzip and len(payload) > _GZIP_MIN_BYTES:
            return gzip.compress(payload, compresslevel=5), True
        return payload, False
    pieces = _json_pieces(payload)
    head: list[bytes] = []
    size = 0
    for piece in pieces:
        head.append(piece)
        size += len(piece)
        if size > _GZIP_MIN_BYTES:
            break
    else:
        return b"".join(head), False  # whole body is within the limit: never worth compressing
    if not accept_gzip:
        return b"".join([*head, *pieces]), False
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", compresslevel=5) as compressor:
        for piece in head:
            compressor.write(piece)
        for piece in pieces:
            compressor.write(piece)
    return buffer.getvalue(), True


class Handler(BaseHTTPRequestHandler):
    def _send(self, payload, content_type="application/json", code=200) -> None:
        body, gzipped = _encode_body(payload, "gzip" in (self.headers.get("Accept-Encoding") or ""))
        try:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Vary", "Accept-Encoding")
            if gzipped:
                self.send_header("Content-Encoding", "gzip")
            if _WARMING["on"]:
                self.send_header("X-Data-Warming", "1")
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass  # client disconnected — nothing to do (incl. WinError 10053 on Windows)

    def _send_head(self, payload, content_type="application/json", code=200) -> None:
        body = payload if isinstance(payload, bytes) else json.dumps(payload, default=str).encode()
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

    def log_message(self, fmt, *args):  # quiet
        pass

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        params = parse_qs(parsed.query)
        query = {key: values[0] for key, values in params.items()}
        sport_filter = query.get("sport")
        route = parsed.path
        if route != "/api/ping":  # dash.ps1 health probes are not viewers
            _note_view()
        try:
            if route in ("/", "/dashboard.html"):
                page = ROOT / "dashboard.html"
                if page.exists():
                    self._send(_inject_dashboard_token(page.read_bytes()), "text/html; charset=utf-8")
                else:
                    self._send({"error": "dashboard.html missing"}, code=404)
            elif route == "/api/ping":
                self._send({"ok": True})
            elif route == "/api/status":
                self._send(_cached("status", 30, status))
            elif route.startswith("/api/data/"):
                # SQL-backed read-only data service (consolidation C):
                # paginated predictions, counts, runs, promotions, health,
                # and the cheap change fingerprint. No Excel, no mutation.
                data_route = route.removeprefix("/api/data/")
                try:
                    self._send(data_service_handle(data_route, parse_qs(parsed.query)))
                except KeyError:
                    self._send({"error": f"unknown data route: {data_route}"}, code=404)
            elif route == "/api/matrix":
                self._send(_cached("matrix", 60, matrix))
            elif route == "/api/production-evidence":
                self._send(_cached("production-evidence", 30, production_evidence))
            elif route == "/api/production-canary":
                self._send(_cached("production-canary", 15, _production_canary_status))
            elif route == "/api/model-ledgers":
                self._send(_cached("model-ledgers", 30, model_ledger_comparison))
            elif route == "/api/picks":
                self._send(_cached("picks", 30, dashboard_picks))
            elif route == "/api/flat-picks":

                def _flat_picks_decorated():
                    flat = read_flat_picks()
                    orders = _load_orders()
                    portfolio = _load_portfolio_history()
                    archived = set(_load_archive().get("pick_ids", []))
                    return [_decorate_pick(row, orders, portfolio, archived_ids=archived) for row in flat]

                self._send(_cached("flat-picks", 30, _flat_picks_decorated))
            elif route == "/api/v9-picks":

                def _v9_picks_decorated():
                    v9_rows = read_v9_flat_picks()
                    orders = _load_orders()
                    portfolio = _load_portfolio_history()
                    archived = set(_load_archive().get("pick_ids", []))
                    return [_decorate_pick(row, orders, portfolio, archived_ids=archived) for row in v9_rows]

                self._send(_cached("v9-picks", 10, _v9_picks_decorated))
            elif route in ("/api/polymarket-picks", "/api/picks/polymarket"):

                def _poly_picks_decorated():
                    poly_rows = read_polymarket_picks()
                    orders = _load_orders()
                    portfolio = _load_portfolio_history()
                    archived = set(_load_archive().get("pick_ids", []))
                    return [
                        _decorate_pick(row, orders, portfolio, archived_ids=archived) for row in poly_rows
                    ]

                self._send(_cached("polymarket-picks", 10, _poly_picks_decorated))
            elif route == "/api/manual-bets":

                def _manual_bets_summary():
                    rows = read_manual_bets()
                    bankroll = get_manual_bankroll()
                    open_rows = [r for r in rows if str(r.get("status")).lower() == "open"]
                    settled_rows = [r for r in rows if str(r.get("status")).lower() == "settled"]
                    open_exposure = sum(float(r.get("units") or 0.0) for r in open_rows)
                    largest_open = max((float(r.get("units") or 0.0) for r in open_rows), default=0.0)
                    wins = sum(1 for r in settled_rows if r.get("result") == "win")
                    losses = sum(1 for r in settled_rows if r.get("result") == "loss")
                    total_pnl_usd = sum(float(r.get("pnl_units") or 0.0) for r in settled_rows)
                    decided = wins + losses
                    return {
                        "rows": rows,
                        "bankroll_usd": bankroll,
                        "open_exposure_usd": round(open_exposure, 2),
                        "open_exposure_pct": round(100.0 * open_exposure / bankroll, 2) if bankroll else 0.0,
                        "largest_open_usd": round(largest_open, 2),
                        "largest_open_pct": round(100.0 * largest_open / bankroll, 2) if bankroll else 0.0,
                        "settled_count": len(settled_rows),
                        "win_rate": round(wins / decided, 4) if decided else None,
                        "total_pnl_usd": round(total_pnl_usd, 2),
                    }

                self._send(_cached("manual-bets", 10, _manual_bets_summary))
            elif route == "/api/performance":
                sport = str(query.get("sport") or "").strip()
                archived = set(_load_archive().get("pick_ids", []))
                self._send(
                    _cached(
                        f"performance:{sport.casefold() or 'all'}",
                        30,
                        lambda: performance_for_sport(read_picks(), sport, archived_ids=archived),
                    )
                )
            elif route == "/api/flat-performance":
                sport = str(query.get("sport") or "").strip()
                archived = set(_load_archive().get("pick_ids", []))
                # Read inside the builder: it used to be read here, before the cache was consulted,
                # so every poll decoded the whole Flat tier (18,000+ rows) only to throw it away on a hit.
                self._send(
                    _cached(
                        f"flat-performance:{sport.casefold() or 'all'}",
                        30,
                        lambda: performance_for_sport(read_flat_picks(), sport, archived_ids=archived),
                    )
                )
            elif route == "/api/backtests":
                self._send(_cached("backtests", 60, backtests))
            elif route == "/api/backtest":
                name = Path(query.get("file", "")).name
                path = OUTPUTS / name
                if path.exists() and path.suffix == ".json":
                    self._send(path.read_bytes())
                else:
                    self._send({"error": "not found"}, code=404)
            elif route == "/api/market":
                sport = _safe_sport(query.get("sport", "mlb"))
                day = query.get("date") or _today()
                self._send(_cached(f"market:{sport}:{day}", 60, lambda: market_snapshots(sport, day)))
            elif route == "/api/live":
                sport = _safe_sport(query.get("sport", "mlb"))
                day = query.get("date") or _today()
                self._send(_cached(f"live:{sport}:{day}", 120, lambda: live_gateway_slate(sport, day)))
            elif route == "/api/audit":
                self._send(_cached("audit", 60, _audit_tail))
            elif route == "/api/job":
                self._send(job_status(str(query.get("id", ""))))
            elif route == "/api/today":
                day = query.get("date") or _today()
                self._send(_cached(f"today:{day}", 20, lambda: today_picks(day)))
            elif route == "/api/odds":
                odds_sport = query.get("sport")
                self._send(
                    _cached(
                        f"odds:{odds_sport or 'all'}",
                        30,
                        lambda: odds_summary(odds_sport or None),
                    )
                )
            elif route == "/api/open":
                self._send(_cached("open", 15, open_picks))
            elif route == "/api/history":
                days = int(query.get("days", "30"))
                history_sport = query.get("sport")
                self._send(
                    _cached(
                        f"history:{days}:{history_sport or 'all'}",
                        30,
                        lambda: history_picks(days, history_sport),
                    )
                )
            elif route == "/api/bets":
                self._send(_cached("bets", 15, bets_view))
            elif route == "/api/orders":
                self._send(_load_orders())
            elif route == "/api/clv":
                clv_sport = query.get("sport")
                self._send(_cached(f"clv:{clv_sport or 'all'}", 60, lambda: _clv_summary(clv_sport)))
            elif route == "/api/capture_health":
                self._send(_cached("capture_health", 60, _capture_health_summary))
            elif route == "/api/polymarket/scan":
                if not _edge_feature_enabled("scanner"):
                    self._send(_edge_disabled_payload("scanner"), code=503)
                    return
                sport_param = query.get("sport")
                sport_filter = None if not sport_param or sport_param == "all" else sport_param
                date_filter = query.get("date")
                bankroll = float(query.get("bankroll", "1000.0"))
                min_edge = float(query.get("min_edge", "0.025"))
                maker = query.get("maker", "false").lower() in ("true", "1", "yes")
                require_model = query.get("require_model", "true").lower() in ("true", "1", "yes")
                pregame_only = query.get("pregame_only", "true").lower() in ("true", "1", "yes")
                timeframe = query.get("timeframe", "today").lower()
                today_only = timeframe in ("today", "24h", "true", "1")
                max_start_hours = (
                    24.0 if timeframe in ("today", "24h") else (48.0 if timeframe == "48h" else None)
                )
                max_age_param = query.get("max_age", "60")
                try:
                    max_age_minutes = (
                        None
                        if not max_age_param or max_age_param.lower() in ("all", "none")
                        else int(max_age_param)
                    )
                except ValueError:
                    max_age_minutes = 60
                live = query.get("live", "false").lower() in ("true", "1", "yes")

                if live:
                    try:
                        from datetime import date

                        from model_prediction.data_sources.polymarket_us import (
                            PolymarketUSClient,
                            capture_slate_snapshots,
                        )

                        client = PolymarketUSClient()
                        today_utc = datetime.now(UTC).strftime("%Y-%m-%d")
                        sports_to_fetch = (
                            [sport_filter]
                            if sport_filter and sport_filter != "all"
                            else ["mlb", "wnba", "tennis", "soccer", "esports", "kbo", "npb"]
                        )
                        all_events = {}
                        for s in sports_to_fetch:
                            try:
                                res_s = client.sport_slate(s, date.fromisoformat(today_utc))
                                for lg, evs in res_s.events.items():
                                    all_events[lg] = evs
                            except Exception:  # noqa: BLE001, S110
                                pass
                        if all_events:
                            capture_slate_snapshots(
                                client, all_events, rerouted_data_root(ROOT / "data"), today_utc
                            )
                    except Exception:  # noqa: BLE001, S110
                        pass

                def _do_scan():
                    scanner = PolymarketSlateScanner(
                        bankroll=bankroll,
                        min_edge=min_edge,
                    )
                    res = scanner.scan_directory(
                        base_dir=ROOT / "data" / "odds",
                        sport_filter=sport_filter,
                        date_filter=date_filter,
                        prefer_maker=maker,
                        require_model=require_model,
                        pregame_only=pregame_only,
                        today_only=today_only,
                        timeframe=timeframe,
                        max_start_hours=max_start_hours,
                        max_age_minutes=max_age_minutes,
                    )
                    return {
                        "as_of_utc": res.as_of_utc,
                        "total_markets_scanned": res.total_markets_scanned,
                        "actionable_orders_count": res.actionable_orders_count,
                        "total_capital_staked": res.total_capital_staked,
                        "orders": [
                            {
                                "market_id": o.market_id,
                                "question": o.question,
                                "side": o.side,
                                "target_selection": o.target_selection,
                                "target_side": o.target_side,
                                "selection_label": o.selection_label,
                                "home_team": o.home_team,
                                "away_team": o.away_team,
                                "order_price": o.order_price,
                                "model_probability": o.model_probability,
                                "market_price": o.market_price,
                                "edge": o.edge,
                                "ev_pct": o.expected_value_pct,
                                "stake_units": o.stake_units,
                                "kelly_fraction": o.kelly_fraction_recommended,
                                "is_maker": o.is_maker,
                                "reason": o.reason,
                                "event_start_utc": o.event_start_utc,
                                "observed_at_utc": o.observed_at_utc,
                                "depth_imbalance": getattr(o, "depth_imbalance", 0.5),
                                "spread_cents": getattr(o, "spread_cents", 0.0),
                            }
                            for o in res.actionable_orders
                        ],
                    }

                cache_key = f"polymarket:scan:{sport_filter or 'all'}:{date_filter or 'all'}:{bankroll}:{min_edge}:{maker}:{require_model}:{pregame_only}:{timeframe}:{max_age_minutes}"
                if live:
                    self._send(_do_scan())
                else:
                    self._send(_cached(cache_key, 10, _do_scan))
            elif route == "/api/polymarket/rehearsal":
                if not _edge_feature_enabled("scanner"):
                    self._send(_edge_disabled_payload("scanner"), code=503)
                    return
                from dataclasses import asdict

                from model_prediction.portfolio.execution_rehearsal import ExecutionRehearsalRunner

                sport_param = query.get("sport")
                r_sport_filter = None if not sport_param or sport_param == "all" else sport_param
                r_date_filter = query.get("date")
                r_bankroll = float(query.get("bankroll", "1000.0"))
                r_min_edge = float(query.get("min_edge", "0.025"))
                r_maker = query.get("maker", "false").lower() in ("true", "1", "yes")
                r_require_model = query.get("require_model", "false").lower() in ("true", "1", "yes")

                runner = ExecutionRehearsalRunner(bankroll=r_bankroll, min_edge=r_min_edge)
                rehearsal_report = runner.run_rehearsal(
                    sport_filter=r_sport_filter,
                    date_filter=r_date_filter,
                    prefer_maker=r_maker,
                    require_model=r_require_model,
                )
                self._send(asdict(rehearsal_report))
            elif route == "/api/health":
                self._send({"ok": True, "at": datetime.now(UTC).isoformat()[:19]})
            elif route == "/api/auto-buyer/status":
                self._send(auto_buyer_status())
            elif route == "/api/auto-buyer/ncaab-paper/status":
                from model_prediction.portfolio.ncaab_paper_trial import paper_trial_status

                self._send(paper_trial_status())
            elif route == "/api/auto-buyer/summary":
                self._send(_cached("auto-buyer-summary", 5, summarize_auto_buyer_performance))
            elif route == "/api/auto-buyer/ledger":
                self._send(_cached("auto-buyer-ledger", 5, read_auto_buyer_ledger))
            elif route == "/api/auto-buyer/paper-ledger":
                self._send(_cached("auto-buyer-paper-ledger", 5, _read_paper_auto_buyer_ledger))
            elif route == "/api/auto-buyer/paper-summary":
                self._send(
                    _cached(
                        "auto-buyer-paper-summary",
                        5,
                        lambda: summarize_auto_buyer_performance(_read_paper_auto_buyer_ledger()),
                    )
                )
            elif route == "/api/auto-buyer/daily-report":
                # Read-only: built from the ledgers, snapshots and tracking logs; writes no file.
                from datetime import date

                from model_prediction.portfolio import auto_executor
                from model_prediction.portfolio.auto_buyer_report import build_auto_buyer_report

                try:
                    report_day = date.fromisoformat(query.get("date") or _today()).isoformat()
                except ValueError:
                    self._send({"error": "date must be YYYY-MM-DD"}, code=400)
                else:
                    self._send(
                        _cached(
                            f"auto-buyer-daily-report:{report_day}",
                            30,
                            lambda: build_auto_buyer_report(
                                auto_executor.DATA, report_day, day_rows_only=True
                            ),
                        )
                    )
            elif route == "/api/auto-buyer/log":
                log_path = resolve_auto_buyer_log_path()
                if log_path.exists():
                    try:
                        lines = log_path.read_text(encoding="utf-8").splitlines()
                        self._send({"lines": lines[-200:]})
                    except OSError:
                        self._send({"lines": []})
                else:
                    self._send({"lines": []})
            elif route == "/api/drawdown":
                self._send(
                    _cached(f"drawdown:{sport_filter or 'all'}", 10, lambda: _drawdown_summary(sport_filter))
                )
            elif route == "/api/export/picks":
                import csv
                import io

                ledger_type = (params.get("ledger") or ["main"])[0].lower()
                if ledger_type == "flat":
                    raw_rows = read_flat_picks()
                elif ledger_type == "polymarket":
                    raw_rows = read_polymarket_picks()
                else:
                    raw_rows = read_picks()

                output = io.StringIO()
                if raw_rows:
                    fieldnames = list(raw_rows[0].keys())
                    writer = csv.DictWriter(output, fieldnames=fieldnames)
                    writer.writeheader()
                    for r in raw_rows:
                        writer.writerow(r)
                csv_bytes = output.getvalue().encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/csv; charset=utf-8")
                self.send_header("Content-Disposition", f'attachment; filename="{ledger_type}_picks.csv"')
                self.send_header("Content-Length", str(len(csv_bytes)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(csv_bytes)
                return
            elif route == "/api/picks/explanation":
                pick_id = query.get("pick_id")
                if not pick_id:
                    self._send({"error": "pick_id parameter required"}, code=400)
                else:
                    self._send(_cached(f"pick_exp:{pick_id}", 30, lambda: explain_pick(pick_id)))
            elif route.startswith("/api/rebuild/"):
                view = route.removeprefix("/api/rebuild/")
                if view in _REBUILD_VIEWS:
                    self._send(_cached(f"rebuild:{view}", 30, lambda: rebuild_view(view)))
                else:
                    self._send({"error": "unknown route"}, code=404)
            else:
                self._send({"error": "unknown route"}, code=404)
        except InvalidSportError as error:
            self._send({"error": str(error)}, code=400)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass  # client disconnected mid-request — WinError 10053 on Windows
        except Exception as error:  # noqa: BLE001 - route handler boundary, always returns a response
            self._send({"error": f"{type(error).__name__}: {error}"}, code=500)

    def do_HEAD(self) -> None:
        route = urlparse(self.path).path
        _note_view()
        if route.startswith("/api/data/"):
            self._send_head({"ok": True})
            return
        if route.startswith("/api/rebuild/"):
            view = route.removeprefix("/api/rebuild/")
            if view in _REBUILD_VIEWS:
                try:
                    self._send_head(_cached(f"rebuild:{view}", 30, lambda: rebuild_view(view)))
                except Exception as error:  # noqa: BLE001 - route handler boundary, always returns a response
                    self._send_head({"error": f"{type(error).__name__}: {error}"}, code=500)
                return
        self._send_head({"error": "unknown route"}, code=404)

    def _reject_rebuild_mutation(self) -> bool:
        if urlparse(self.path).path.startswith("/api/rebuild/"):
            self._send(
                {"error": "method not allowed", "allowed_methods": ["GET", "HEAD"]},
                code=405,
            )
            return True
        return False

    def _local_origin_ok(self) -> bool:
        """Reject cross-site (CSRF) POSTs: browser requests from any web page
        carry an Origin header; only same-host origins (or none — curl, CLI)
        are allowed to hit state-changing routes on this local server."""
        origin = str(self.headers.get("Origin") or "")
        if not origin:
            return True
        host = str(self.headers.get("Host") or "")
        return origin in (f"http://{host}", f"https://{host}") or origin.startswith(
            ("http://127.0.0.1:", "http://localhost:")
        )

    def do_POST(self) -> None:
        _note_view()
        if self._reject_rebuild_mutation():
            return
        if not self._local_origin_ok():
            self._send({"status": "refused", "error": "cross-origin request rejected"}, code=403)
            return
        if not secrets.compare_digest(str(self.headers.get("X-Dashboard-Token") or ""), _DASHBOARD_TOKEN):
            self._send({"status": "refused", "error": "missing or invalid dashboard session token"}, code=401)
            return
        parsed = urlparse(self.path)
        length = int(self.headers.get("Content-Length") or 0)
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            payload = {}
        if payload.get("confirm") is not True:
            self._send(
                {"status": "refused", "error": "confirmation required: resend with confirm=true"}, code=400
            )
            return
        if parsed.path == "/api/archive":
            action = str(payload.get("action"))
            scope = payload.get("pick_ids") if action == "clear_ids" else str(payload.get("scope", ""))
            self._send(archive_action(action, scope or []))
        elif parsed.path == "/api/dedupe":
            self._send(dedupe_ledger())
        elif parsed.path == "/api/model-ledgers/decision":
            self._send(record_model_ledger_decision(payload))
        elif parsed.path == "/api/action":
            self._send(start_action(str(payload.get("action")), payload))
        elif parsed.path == "/api/order/preview":
            self._send(preview_order(payload))
        elif parsed.path == "/api/order/preview-position":
            self._send(preview_position_sell(payload))
        elif parsed.path == "/api/order/submit-position":
            self._send(submit_position_sell(payload))
        elif parsed.path == "/api/order/preview-paper-close":
            self._send(preview_paper_position_close(payload))
        elif parsed.path == "/api/order/submit-paper-close":
            self._send(submit_paper_position_close(payload))
        elif parsed.path == "/api/order/submit":
            self._send(submit_order(payload))
        elif parsed.path == "/api/settings/unit-value":
            try:
                self._send(_set_unit_value_usd(payload.get("unit_value_usd")))
            except (OSError, RuntimeError, ValueError, yaml.YAMLError) as error:
                self._send({"status": "refused", "error": str(error)}, code=400)
        elif parsed.path == "/api/settings/auto-unit-value":
            pct = float(payload.get("pct", 10))
            self._send(_auto_adjust_unit_value(pct))
        elif parsed.path == "/api/polymarket/record":
            if not _edge_feature_enabled("ledger"):
                self._send(_edge_disabled_payload("ledger"), code=403)
            else:
                from model_prediction.portfolio.polymarket_ledger import record_polymarket_orders

                orders = payload.get("orders") or []
                res = record_polymarket_orders(orders)
                self._send(res)
        elif parsed.path == "/api/polymarket/settle":
            if not _edge_feature_enabled("ledger"):
                self._send(_edge_disabled_payload("ledger"), code=403)
            else:
                from model_prediction.portfolio.polymarket_ledger import settle_polymarket_ledger_rows

                res = settle_polymarket_ledger_rows()
                self._send(res)
        elif parsed.path == "/api/manual-bets/record":
            try:
                self._send(record_manual_bet(payload.get("bet") or {}))
            except ValueError as error:
                self._send({"status": "refused", "error": str(error)}, code=400)
        elif parsed.path == "/api/manual-bets/settle":
            self._send(settle_manual_bets())
        elif parsed.path == "/api/manual-bets/sync":
            self._send(sync_manual_bets_from_polymarket())
        elif parsed.path == "/api/manual-bets/mark-result":
            try:
                self._send(
                    mark_manual_bet_result(
                        str(payload.get("pick_id") or ""), str(payload.get("result") or "")
                    )
                )
            except ValueError as error:
                self._send({"status": "refused", "error": str(error)}, code=400)
        elif parsed.path == "/api/manual-bets/bankroll":
            try:
                self._send(set_manual_bankroll(payload.get("bankroll_usd")))
            except ValueError as error:
                self._send({"status": "refused", "error": str(error)}, code=400)
        elif parsed.path == "/api/auto-buyer/toggle":
            enabled = payload.get("enabled")
            try:
                self._send(toggle_auto_buyer(enabled))
            except (OSError, RuntimeError, TypeError, ValueError) as error:
                self._send({"status": "refused", "error": str(error)}, code=400)
        elif parsed.path == "/api/auto-buyer/live-toggle":
            # Only the real-money book; the master toggle above still stops paper and live alike.
            # An explicit boolean is required: a bare call must never be able to turn real money ON.
            live_value = payload.get("enabled")
            if not isinstance(live_value, bool):
                self._send(
                    {"status": "refused", "error": "live-toggle needs an explicit enabled: true or false"},
                    code=400,
                )
            else:
                try:
                    self._send(toggle_live_trading(live_value))
                except (OSError, RuntimeError, TypeError, ValueError) as error:
                    self._send({"status": "refused", "error": str(error)}, code=400)
        elif parsed.path == "/api/auto-buyer/unit-value":
            try:
                self._send(set_auto_buyer_unit_value(payload.get("unit_value_usd")))
            except (OSError, RuntimeError, TypeError, ValueError) as error:
                self._send({"status": "refused", "error": str(error)}, code=400)
        elif parsed.path == "/api/auto-buyer/mode":
            try:
                self._send(set_auto_buyer_mode(payload.get("mode")))
            except (OSError, RuntimeError, TypeError, ValueError) as error:
                self._send({"status": "refused", "error": str(error)}, code=400)
        elif parsed.path == "/api/auto-buyer/run":
            # Same writer lock as the scheduled worker and the daily run, non-blocking: a manual
            # cycle racing a scheduled one could read the same daily totals and pass the caps twice.
            lock = acquire_lock(_auto_buyer_run_lock_path())
            if lock is None:
                self._send(
                    {
                        "status": "refused",
                        "error": "a scheduled auto-buyer or daily run holds the writer lock; retry shortly",
                    },
                    code=409,
                )
            else:
                try:
                    self._send(run_auto_buyer_cycle())
                except LiveAutoBuyerAlarm as alarm:
                    # The cycle saved its state and history before raising; show the operator why.
                    self._send({"status": "alarm", "alarms": alarm.alarms, "run": alarm.run_summary})
                finally:
                    lock.close()
        elif parsed.path == "/api/auto-buyer/ncaab-paper/toggle":
            from model_prediction.portfolio.ncaab_paper_trial import set_paper_trial_enabled

            try:
                self._send(set_paper_trial_enabled(payload.get("enabled")))
            except (OSError, RuntimeError, TypeError, ValueError) as error:
                self._send({"status": "refused", "error": str(error)}, code=400)
        elif parsed.path == "/api/auto-buyer/ncaab-paper/run":
            from model_prediction.portfolio.ncaab_paper_trial import run_ncaab_spread_paper_trial

            try:
                code, body = _run_under_auto_buyer_lock(run_ncaab_spread_paper_trial)
                self._send(body, code=code)
            except (OSError, TypeError, ValueError, RuntimeError) as error:
                self._send({"status": "error", "error": str(error)}, code=500)
        elif parsed.path == "/api/auto-buyer/settle":
            query = parse_qs(parsed.query)
            req_mode = (query.get("mode") or [None])[0] or (
                payload.get("mode") if isinstance(payload, dict) else None
            )
            if not req_mode:
                state = load_auto_buyer_state()
                req_mode = str(state.get("mode", "paper"))
            req_mode = str(req_mode).lower()
            root = PAPER_AUTO_BUYER_DATA_ROOT if req_mode == "paper" else None
            code, body = _run_under_auto_buyer_lock(lambda: _settle_under_live_lock(root))
            self._send(body, code=code)
        else:
            self._send({"error": "unknown route"}, code=404)

    def do_PUT(self) -> None:
        if not self._reject_rebuild_mutation():
            self._send({"error": "unknown route"}, code=404)

    def do_PATCH(self) -> None:
        if not self._reject_rebuild_mutation():
            self._send({"error": "unknown route"}, code=404)

    def do_DELETE(self) -> None:
        if not self._reject_rebuild_mutation():
            self._send({"error": "unknown route"}, code=404)
