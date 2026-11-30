"""Backfill the devigged edge onto existing NBA anchor-v10 ledger rows (quick 261130-37n).

Operator decision 2026-11-30: the stored ``edge`` of v10 rows is the consensus probability minus the
DEVIGGED Polymarket price of the picked side, so rows written before the forward change match rows
written after it. Each row is re-read against the archived two-sided Polymarket quote it was priced
from (``market_slug`` + ``quote_observed_at_utc`` in ``market_snapshot_archive_path``), the picked side's
ask is paired with the opposite side's ask, and the pair is normalised.

What changes per row: the ``edge`` column, ``decision_payload_json`` (``edge``, ``trade_candidate``,
plus ``raw_edge`` and ``edge_basis`` so the change is reversible),
and a top-level ``devig`` block in ``feature_payload_json``. The signed ``model_input_snapshot`` is NOT
touched (its ``snapshot_hash`` covers it). ``units``, ``pnl_units``, ``result`` and every other column are
unchanged: stakes were sized from the ask and stay that way.

Each row goes through ``RuntimeLedgerStore.apply`` as an ``update`` event, so the hash-linked audit chain
records it. A rerun is a no-op (a row whose edge already equals the devigged value is skipped, and the
operation id is deterministic). ``raw_edge`` is best effort: a later settle/void rewrites the payload and
drops it, so the ``ledger_events`` audit chain is the durable record of the raw edge. Dry run by default; ``--apply`` first copies ``ledgers.db`` aside.

    python -m model_prediction.nba_v10_devig_backfill [--ledgers-db PATH] [--apply]
"""

from __future__ import annotations

import argparse
import json
import logging
import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .cli.forecast_nba_anchor_v10 import NBA_ANCHOR_V10_VERSION, devig_market_probability
from .runtime_ledger_store import LedgerMutation, RuntimeLedgerDuplicateError, RuntimeLedgerStore
from .runtime_paths import RuntimePaths

_logger = logging.getLogger(__name__)

EDGE_BASIS = "devig_v1"
_TOLERANCE = 1e-9
# Real pairs run 1.01-1.02, wide thin books reach ~1.10; outside this is a mis-paired or crossed quote.
_OVERROUND_RANGE = (1.0, 1.25)
_STATUSES = ("open", "settled")
_SAME_EDGE = 2e-6  # edges closer than this are the same devigged value (forward-path rounding)


@dataclass(frozen=True)
class DevigRow:
    pick_id: str
    tier: str
    old_edge: float
    new_edge: float
    ask: float
    opp_ask: float
    devig_prob: float


def _archived_quote(path: str, slug: str, observed: str, cache: dict[str, dict]) -> dict[str, Any] | None:
    """The archived snapshot record for (slug, observed second); files are scanned once each."""
    if path not in cache:
        wanted: dict[tuple[str, str], dict] = {}
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                if '"market_slug"' not in line:
                    continue
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                wanted[(str(record.get("market_slug")), str(record.get("observed_at_utc"))[:19])] = record
        cache[path] = wanted
    return cache[path].get((slug, observed[:19]))


def plan_row(row: sqlite3.Row, cache: dict[str, dict]) -> DevigRow | str:
    """The devig change for one ledger row, or a short reason it must be skipped."""
    decision = json.loads(row["decision_payload_json"] or "{}")
    if decision.get("edge_basis") == EDGE_BASIS:
        return "already_devigged"
    feature = json.loads(row["feature_payload_json"] or "{}")
    snapshot = feature.get("model_input_snapshot") or {}
    slug, observed, ask = (
        snapshot.get("market_slug"),
        snapshot.get("quote_observed_at_utc"),
        snapshot.get("ask"),
    )
    path = row["market_snapshot_archive_path"]
    if not (slug and observed and ask and path and Path(path).exists()):
        return "no_archived_quote"
    record = _archived_quote(path, str(slug), str(observed), cache)
    if record is None:
        return "quote_not_in_archive"
    long_ask = (record.get("long") or {}).get("ask")
    short_ask = (record.get("short") or {}).get("ask")
    if long_ask is None or short_ask is None:
        return "one_sided_quote"
    # The picked side is whichever leg carries the logged ask (a tie means both legs are equal).
    if abs(long_ask - ask) < _TOLERANCE:
        opp_ask = short_ask
    elif abs(short_ask - ask) < _TOLERANCE:
        opp_ask = long_ask
    else:
        return "ask_not_in_quote"
    if not _OVERROUND_RANGE[0] <= ask + opp_ask <= _OVERROUND_RANGE[1]:
        return "implausible_overround"
    devig_prob = devig_market_probability(float(ask), float(opp_ask))
    if devig_prob is None:
        return "devig_failed"
    new_edge = round(float(row["model_probability"]) - devig_prob, 6)
    # Value-based, because the edge_basis marker does not survive a later PickLedger settle/void/archive
    # (it is not a ledger FIELDNAME) and rows written by the forward logger never carry it. The margin
    # covers the 1e-6 rounding gap between the forward path (unrounded probability) and this one.
    if abs(new_edge - float(row["edge"])) < _SAME_EDGE:
        return "already_devigged"
    return DevigRow(
        row["pick_id"], row["ledger_tier"], float(row["edge"]), new_edge, ask, opp_ask, devig_prob
    )


def _mutation(row: sqlite3.Row, plan: DevigRow, *, now: str) -> LedgerMutation:
    decision = json.loads(row["decision_payload_json"] or "{}")
    feature = json.loads(row["feature_payload_json"] or "{}")
    decision.update(
        {
            "raw_edge": decision.get("edge", f"{plan.old_edge:.6f}"),
            "edge": f"{plan.new_edge:.6f}",
            "trade_candidate": str(plan.new_edge > 0),
            "edge_basis": EDGE_BASIS,
        }
    )
    feature["devig"] = {
        "basis": EDGE_BASIS,
        "ask": plan.ask,
        "opp_ask": plan.opp_ask,
        "devig_prob": round(plan.devig_prob, 6),
        "devig_edge": plan.new_edge,
        "raw_edge": plan.old_edge,
    }
    keys = [
        "event_id",
        "canonical_event_id",
        "event_start_utc",
        "market_type",
        "selection",
        "line",
        "model_id",
        "model_artifact_hash",
        "market_snapshot_hash",
        "market_snapshot_archive_path",
        "market_snapshot_record_id",
        "feature_schema_version",
        "model_probability",
        "market_probability",
        "confidence",
        "units",
        "decision",
        "reason_code",
        "status",
        "result",
        "pnl_units",
        "settled_at_utc",
    ]
    return LedgerMutation(
        pick_id=row["pick_id"],
        operation_id=f"op-devig-edge-{row['pick_id']}-{row['ledger_tier']}",
        ledger_tier=row["ledger_tier"],
        sport=row["sport"],
        event_type="update",
        created_at_utc=now,
        edge=plan.new_edge,
        decision_payload=decision,
        feature_payload=feature,
        note="devig edge backfill 2026-11-30",
        **{key: row[key] for key in keys},
    )


def _fresh_row(ledgers_db: Path, row: sqlite3.Row) -> sqlite3.Row | None:
    conn = sqlite3.connect(f"file:{ledgers_db.as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        return conn.execute(
            "SELECT * FROM ledger_records WHERE pick_id = ? AND ledger_tier = ? AND status IN ('open', 'settled')",
            (row["pick_id"], row["ledger_tier"]),
        ).fetchone()
    finally:
        conn.close()


def run(ledgers_db: Path, *, apply: bool, paths: RuntimePaths | None = None) -> dict[str, Any]:
    conn = sqlite3.connect(f"file:{ledgers_db.as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        f"SELECT * FROM ledger_records WHERE model_id = ? AND status IN ({','.join('?' * len(_STATUSES))})"
        " ORDER BY ledger_tier, event_start_utc",
        (NBA_ANCHOR_V10_VERSION, *_STATUSES),
    ).fetchall()
    conn.close()
    cache: dict[str, dict] = {}
    plans: list[tuple[sqlite3.Row, DevigRow]] = []
    skipped: dict[str, int] = defaultdict(int)
    for row in rows:
        outcome = plan_row(row, cache)
        if isinstance(outcome, str):
            skipped[outcome] += 1
        else:
            plans.append((row, outcome))
    summary: dict[str, Any] = {
        "rows": len(rows),
        "to_update": len(plans),
        "skipped": dict(skipped),
        "mean_old_edge": sum(p.old_edge for _, p in plans) / len(plans) if plans else None,
        "mean_new_edge": sum(p.new_edge for _, p in plans) / len(plans) if plans else None,
        "applied": 0,
        "backup": None,
    }
    if not apply or not plans:
        return summary
    paths = paths or RuntimePaths.resolve(require_external_runtime=True)
    if ledgers_db.resolve() != paths.ledgers_db.resolve():
        raise ValueError("--apply writes to the runtime ledger; --ledgers-db must be that file")
    backup = ledgers_db.with_name(f"ledgers.pre_devig_edge_{datetime.now(UTC):%Y%m%dT%H%M%SZ}.db")
    source = sqlite3.connect(ledgers_db)
    target = sqlite3.connect(backup)
    with target:
        source.backup(target)
    source.close()
    target.close()
    summary["backup"] = str(backup)
    store = RuntimeLedgerStore(paths)
    now = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    summary["changed_since_plan"] = 0
    for planned_row, _ in plans:
        # Re-read just before writing: apply() upserts the whole row, so a settle/void that landed after the
        # first read must not be overwritten with the stale copy. Re-plan from the fresh row instead.
        fresh = _fresh_row(ledgers_db, planned_row)
        outcome = plan_row(fresh, cache) if fresh is not None else "gone"
        if isinstance(outcome, str) or fresh is None:
            summary["changed_since_plan"] += 1
            continue
        try:
            if store.apply(_mutation(fresh, outcome, now=now)):
                summary["applied"] += 1
        except RuntimeLedgerDuplicateError:
            summary["changed_since_plan"] += 1
    ok, problems = store.verify_integrity()
    summary["integrity_ok"] = ok
    summary["integrity_problems"] = problems[:5]
    store.close()
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--ledgers-db", type=Path, default=None)
    parser.add_argument("--apply", action="store_true", help="write the update events (default: dry run)")
    args = parser.parse_args(argv)
    paths = RuntimePaths.resolve(require_external_runtime=True)
    db = args.ledgers_db or paths.ledgers_db
    print(json.dumps(run(db, apply=args.apply, paths=paths), indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
