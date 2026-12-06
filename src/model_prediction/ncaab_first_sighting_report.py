"""Read-only first-sighting, fee-netted NCAAB edge-bucket report (quick 261126-uwm T4).

The yardstick for NCAAB model work. Every ledger row is a re-price: one game's pick is saved again on
each daily run with a fresh line and edge, and only the last copy settles. Scoring settled rows
therefore grades the last price the model saw, not the price it first offered. This report counts each
(model, event, market, selection) once, at its earliest row priced off a real two-sided Polymarket book
(``archived_two_sided_bbo``), grades it at that row's own line from the event's final scores, and nets
the Polymarket taker fee off a flat $1 stake.

Only the Flat tier is read: Main copies share pick_ids with Flat and are a gated subset, so counting
both tiers would double-count. Events with any archived NCAAB row (the team-name collision archive of
2026-11-18) are excluded outright. The ledger is opened with a ``mode=ro`` URI; nothing here writes.

    python -m model_prediction.ncaab_first_sighting_report [--ledgers-db PATH] [--out report.md]
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sqlite3
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from .domain import MarketType, PickResult, parse_utc
from .portfolio.auto_buyer_ledger import taker_fee_per_share
from .pricing import grade_pick

_logger = logging.getLogger(__name__)

# (model_id, market_type, earliest created_at_utc or None). Spread v7 is judged only on its own id from
# 2026-11-21 on: v6-id rows of 11-16..11-21 were a different engine and flip the result when pooled
# (operator decision, memory feedback_spread-v7-scope-v7-id-only).
SCOPES: tuple[tuple[str, str, str | None], ...] = (
    ("ncaab-spread-v7", "spread", "2026-11-21T00:00:00Z"),
    ("ncaab-total-v6", "total", None),
    ("ncaab-moneyline-v7m", "moneyline", None),
)
# Half-open [low, high) edge bands of the first-sighting row.
BUCKETS: tuple[tuple[str, float, float], ...] = (
    ("<5%", 0.0, 0.05),
    ("5-8%", 0.05, 0.08),
    ("8-12%", 0.08, 0.12),
    ("12%+", 0.12, math.inf),
)
BELOW_ZERO_LABEL = "below 0%"
BBO_PROVENANCE = "archived_two_sided_bbo"
BLANK_PROVENANCE_LABEL = "(blank)"
SPORT = "ncaab"
LEAGUE = "ncaab"

_SCOPE_BY_MODEL = {model: (market, since) for model, market, since in SCOPES}
_GRADED = {PickResult.WIN.value, PickResult.LOSS.value, PickResult.PUSH.value}


# --------------------------------------------------------------------------- loading (read-only)
def _connect_ro(ledgers_db: Path) -> sqlite3.Connection:
    path = Path(ledgers_db)
    if not path.is_file():
        raise FileNotFoundError(f"ledgers db not found: {path}")
    return sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=10.0)


def _score(value: Any) -> int | None:
    """Payload scores are stored as text ('72'); a non-integral or missing value is no score."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or number != int(number) or number < 0:
        return None
    return int(number)


def load_rows(ledgers_db: Path) -> list[dict[str, Any]]:
    """Flat-tier rows of the three scoped model ids, every status (superseded re-prices included).

    Flat only: Main copies share pick_ids with Flat and are a gated subset, so reading both tiers would
    count a pick twice. A row's own scores are kept only when it is settled."""
    models = [model for model, _, _ in SCOPES]
    placeholders = ", ".join("?" for _ in models)
    conn = _connect_ro(ledgers_db)
    try:
        cursor = conn.execute(
            "SELECT pick_id, model_id, market_type, selection, line, edge, market_probability, status, "
            "created_at_utc, event_id, result, "
            "coalesce(json_extract(decision_payload_json, '$.market_quote_provenance'), ''), "
            "json_extract(decision_payload_json, '$.away_score'), "
            "json_extract(decision_payload_json, '$.home_score') "
            "FROM ledger_records WHERE ledger_tier = 'flat' AND sport = ? "
            f"AND model_id IN ({placeholders})",
            (SPORT, *models),
        )
        fetched = cursor.fetchall()
    finally:
        conn.close()
    rows = []
    for record in fetched:
        (pick_id, model_id, market_type, selection, line, edge, ask, status, created, event_id, result) = (
            record[:11]
        )
        provenance, away, home = record[11:]
        settled = status == "settled"
        rows.append(
            {
                "pick_id": str(pick_id),
                "model_id": model_id,
                "market_type": market_type,
                "selection": selection,
                "line": line,
                "edge": edge,
                "ask": ask,
                "status": status,
                "created_at_utc": created,
                "event_id": None if event_id is None else str(event_id),
                "result": result,
                "provenance": str(provenance or ""),
                "away_score": _score(away) if settled else None,
                "home_score": _score(home) if settled else None,
            }
        )
    return rows


@dataclass(frozen=True)
class EventContext:
    """Final scores seen per event (every distinct pair) and the events with any archived row."""

    scores: dict[str, set[tuple[int, int]]] = field(default_factory=dict)
    archived_event_ids: set[str] = field(default_factory=set)


def load_event_context(ledgers_db: Path) -> EventContext:
    """Scores from settled NCAAB rows of any model and tier; event ids with any archived NCAAB row.

    More than one distinct score pair on an event marks it conflicting (a wrong-game or synthetic
    settlement somewhere on it), so its keys are reported as pending, never graded."""
    conn = _connect_ro(ledgers_db)
    try:
        fetched = conn.execute(
            "SELECT event_id, status, json_extract(decision_payload_json, '$.away_score'), "
            "json_extract(decision_payload_json, '$.home_score') FROM ledger_records "
            "WHERE sport = ? AND status IN ('settled', 'archived') AND event_id IS NOT NULL",
            (SPORT,),
        ).fetchall()
    finally:
        conn.close()
    context = EventContext()
    for event_id, status, away, home in fetched:
        event = str(event_id)
        if status == "archived":
            context.archived_event_ids.add(event)
            continue
        pair = (_score(away), _score(home))
        if pair[0] is not None and pair[1] is not None:
            context.scores.setdefault(event, set()).add((pair[0], pair[1]))
    return context


# --------------------------------------------------------------------------- pure report
def edge_bucket(edge: float) -> str | None:
    """Bucket label of an edge; None below 0 (reported separately, never bucketed)."""
    for label, low, high in BUCKETS:
        if low <= edge < high:
            return label
    return None


def _in_scope(row: Mapping[str, Any]) -> bool:
    scope = _SCOPE_BY_MODEL.get(str(row.get("model_id")))
    if scope is None:
        return False
    market, since = scope
    if str(row.get("market_type") or "").lower() != market:
        return False
    if since is not None:
        try:
            return parse_utc(str(row["created_at_utc"])) >= parse_utc(since)
        except (KeyError, TypeError, ValueError):
            return False
    return True


def _order(row: Mapping[str, Any]) -> tuple[datetime, str]:
    return parse_utc(str(row["created_at_utc"])), str(row["pick_id"])


def _provenance_label(provenance: Any) -> str:
    return str(provenance or "") or BLANK_PROVENANCE_LABEL


def _grade(row: Mapping[str, Any], away: int, home: int) -> str | None:
    try:
        return grade_pick(
            MarketType(str(row["market_type"]).lower()),
            str(row["selection"]),
            None if row.get("line") is None else float(row["line"]),
            away,
            home,
            league=LEAGUE,
        ).value
    except (KeyError, TypeError, ValueError):
        return None


def cell_stats(graded: Sequence[tuple[bool, float]], pushes: int = 0, pending: int = 0) -> dict[str, Any]:
    """Stats over graded (won, ask) first sightings, a flat $1 stake bought at the ask.

    z = (wins - sum ask) / sqrt(sum ask(1 - ask)); roi_net nets taker_fee_per_share off the price paid."""
    n = len(graded)
    wins = sum(1 for won, _ in graded if won)
    out: dict[str, Any] = {
        "n": n,
        "wins": wins,
        "losses": n - wins,
        "pushes": pushes,
        "pending": pending,
        "hit_rate": None,
        "mean_ask": None,
        "z": None,
        "roi_net": None,
        "roi_gross": None,
    }
    if n == 0:
        return out
    asks = [ask for _, ask in graded]
    variance = sum(ask * (1.0 - ask) for ask in asks)
    out["hit_rate"] = wins / n
    out["mean_ask"] = sum(asks) / n
    out["z"] = (wins - sum(asks)) / math.sqrt(variance) if variance > 0 else None
    out["roi_net"] = (
        sum((1.0 / (ask + taker_fee_per_share(ask)) if won else 0.0) - 1.0 for won, ask in graded) / n
    )
    out["roi_gross"] = sum((1.0 / ask if won else 0.0) - 1.0 for won, ask in graded) / n
    return out


def bucket_report(
    rows: Iterable[Mapping[str, Any]],
    archived_event_ids: Iterable[str] = (),
    event_scores: Mapping[str, Iterable[tuple[int, int]]] | None = None,
) -> dict[str, Any]:
    """Per-model, per-bucket first-sighting stats. Pure; ``rows`` as from :func:`load_rows`.

    Event scores are the union of ``event_scores`` and the scores on settled ``rows``; an event with two
    distinct score pairs is conflicting and its keys are pending. A key on an event in
    ``archived_event_ids`` (or with an archived row in ``rows``) is excluded."""
    all_rows = list(rows)
    archived = {str(e) for e in archived_event_ids}
    archived |= {str(r["event_id"]) for r in all_rows if r.get("status") == "archived" and r.get("event_id")}
    scores: dict[str, set[tuple[int, int]]] = defaultdict(set)
    for event, pairs in (event_scores or {}).items():
        scores[str(event)].update((int(a), int(h)) for a, h in pairs)
    for r in all_rows:
        away, home = _score(r.get("away_score")), _score(r.get("home_score"))
        if r.get("status") == "settled" and away is not None and home is not None and r.get("event_id"):
            scores[str(r["event_id"])].add((away, home))

    models = [model for model, _, _ in SCOPES]
    keys: dict[str, dict[tuple[str, str, str], list[Mapping[str, Any]]]] = {
        m: defaultdict(list) for m in models
    }
    raw_rows: dict[str, int] = dict.fromkeys(models, 0)
    for r in all_rows:
        if not _in_scope(r) or not r.get("event_id"):
            continue
        model = str(r["model_id"])
        raw_rows[model] += 1
        key = (str(r["event_id"]), str(r["market_type"]).lower(), str(r["selection"]).lower())
        keys[model][key].append(r)

    per_model: dict[str, Any] = {}
    conflicting_events: set[str] = set()
    for model in models:
        graded: dict[str, list[tuple[bool, float]]] = {label: [] for label, _, _ in BUCKETS}
        pushes: dict[str, int] = dict.fromkeys(graded, 0)
        pending: dict[str, int] = dict.fromkeys(graded, 0)
        unbucketed: dict[str, int] = defaultdict(int)
        excluded = below_zero = earlier_non_bbo = ungradable = bbo_keys = 0
        for (event, _, _), key_rows in keys[model].items():
            if event in archived:
                excluded += 1
                continue
            ordered = sorted(key_rows, key=_order)
            bbo = [r for r in ordered if r.get("provenance") == BBO_PROVENANCE]
            if not bbo:
                unbucketed[_provenance_label(ordered[0].get("provenance"))] += 1
                continue
            bbo_keys += 1
            first = bbo[0]
            if ordered[0] is not first:
                earlier_non_bbo += 1
            try:
                edge, ask = float(first["edge"]), float(first["ask"])
            except (KeyError, TypeError, ValueError):
                ungradable += 1
                continue
            label = edge_bucket(edge)
            if label is None:
                below_zero += 1
                continue
            pairs = scores.get(event, set())
            if len(pairs) != 1:
                pending[label] += 1
                if len(pairs) > 1:
                    conflicting_events.add(event)
                continue
            away, home = next(iter(pairs))
            result = _grade(first, away, home)
            if result is None:
                ungradable += 1
            elif result == PickResult.PUSH.value:
                pushes[label] += 1
            else:
                graded[label].append((result == PickResult.WIN.value, ask))
        buckets = {label: cell_stats(graded[label], pushes[label], pending[label]) for label in graded}
        all_graded = [g for label in graded for g in graded[label]]
        per_model[model] = {
            "raw_rows": raw_rows[model],
            "keys": len(keys[model]),
            "bbo_keys": bbo_keys,
            "buckets": buckets,
            "total": cell_stats(all_graded, sum(pushes.values()), sum(pending.values())),
            "unbucketed_first_sightings": dict(sorted(unbucketed.items())),
            "excluded_collision_keys": excluded,
            "below_zero_first_sightings": below_zero,
            "bbo_first_after_non_bbo_row": earlier_non_bbo,
            "ungradable": ungradable,
        }

    return {
        "models": per_model,
        "excluded_collision_keys": sum(m["excluded_collision_keys"] for m in per_model.values()),
        "pending": sum(m["total"]["pending"] for m in per_model.values()),
        "conflicting_score_events": sorted(conflicting_events),
        # Every event with two score pairs, bucketed or not, so a bad settlement is never invisible just
        # because its keys were unbucketed.
        "conflicting_score_events_all": sorted(e for e, pairs in scores.items() if len(pairs) > 1),
        "regrade_agreement": regrade_agreement(all_rows),
    }


def regrade_agreement(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Regrade every in-scope settled BBO row at its own line from its own stored scores.

    A grading-convention mistake (line sign, side) would show up here as disagreement; each disagreeing
    pick_id is listed so it is explained, never hidden."""
    checked = agree = 0
    disagreements: list[dict[str, Any]] = []
    for r in rows:
        if r.get("status") != "settled" or r.get("provenance") != BBO_PROVENANCE or not _in_scope(r):
            continue
        stored = str(r.get("result") or "").lower()
        away, home = _score(r.get("away_score")), _score(r.get("home_score"))
        if stored not in _GRADED or away is None or home is None:
            continue
        regraded = _grade(r, away, home)
        checked += 1
        if regraded == stored:
            agree += 1
        else:
            disagreements.append(
                {
                    "pick_id": r.get("pick_id"),
                    "model_id": r.get("model_id"),
                    "event_id": r.get("event_id"),
                    "stored": stored,
                    "regraded": regraded,
                }
            )
    return {"checked": checked, "agree": agree, "disagreements": disagreements}


# --------------------------------------------------------------------------- rendering
def _pct(value: float | None, signed: bool = False) -> str:
    if value is None:
        return "-"
    return f"{value * 100:+.1f}%" if signed else f"{value * 100:.1f}%"


def _num(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


def render_markdown(report: Mapping[str, Any]) -> str:
    """One table per model; prices as percent of $1, never in any other price format."""
    lines = [
        "# NCAAB first-sighting edge buckets",
        "",
        (
            "Flat tier. Each (model, event, market, selection) counted once, at its earliest "
            f"`{BBO_PROVENANCE}` row, graded at that row's own line. Flat $1 stake at the ask; ROI net "
            "deducts the Polymarket taker fee (0.07 x p x (1 - p) per share). Hit rate, mean ask and ROI in %."
        ),
        "",
    ]
    for model, data in report["models"].items():
        raw, keys = data["raw_rows"], data["keys"]
        per_key = f"{raw / keys:.1f}" if keys else "-"
        lines += [
            f"## {model}",
            "",
            (
                f"In-scope rows: {raw}; distinct keys: {keys} ({per_key} rows per key); "
                f"keys with a BBO row: {data['bbo_keys']}."
            ),
            "",
            "| Bucket | W-L | Push | Pending | Hit rate | Mean ask | z | ROI net | ROI gross |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        cells = [*data["buckets"].items(), ("all", data["total"])]
        for label, s in cells:
            lines.append(
                f"| {label} | {s['wins']}-{s['losses']} | {s['pushes']} | {s['pending']} | "
                f"{_pct(s['hit_rate'])} | {_pct(s['mean_ask'])} | {_num(s['z'])} | "
                f"{_pct(s['roi_net'], signed=True)} | {_pct(s['roi_gross'], signed=True)} |"
            )
        unbucketed = ", ".join(f"{k} {v}" for k, v in data["unbucketed_first_sightings"].items()) or "none"
        lines += [
            "",
            f"- Unbucketed first sightings (no BBO row) by provenance: {unbucketed}",
            f"- First BBO row {BELOW_ZERO_LABEL} edge (not bucketed): {data['below_zero_first_sightings']}",
            f"- Bucketed keys whose earliest row was not BBO: {data['bbo_first_after_non_bbo_row']}",
            f"- Excluded collision keys: {data['excluded_collision_keys']}",
            f"- Ungradable first sightings: {data['ungradable']}",
            "",
        ]
    agreement = report["regrade_agreement"]
    conflicting = report["conflicting_score_events"]
    conflicting_all = report["conflicting_score_events_all"]
    lines += [
        "## Counts",
        "",
        f"- Excluded collision keys: {report['excluded_collision_keys']}",
        f"- Pending keys (no score, or conflicting scores): {report['pending']}",
        f"- Conflicting score events on bucketed keys: {len(conflicting)}"
        + (f" ({', '.join(conflicting)})" if conflicting else ""),
        f"- Conflicting score events anywhere in the NCAAB ledger: {len(conflicting_all)}"
        + (f" ({', '.join(conflicting_all)})" if conflicting_all else ""),
        f"- Regrade agreement: {agreement['agree']}/{agreement['checked']}",
    ]
    for d in agreement["disagreements"]:
        lines.append(
            f"  - FLAG {d['pick_id']} {d['model_id']} event {d['event_id']}: stored {d['stored']}, "
            f"regraded {d['regraded']}"
        )
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- CLI
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m model_prediction.ncaab_first_sighting_report")
    parser.add_argument(
        "--ledgers-db",
        type=Path,
        default=None,
        help="Default: the external runtime ledgers.db (fails closed without MODEL_PREDICTION_RUNTIME_ROOT).",
    )
    parser.add_argument("--out", type=Path, default=None, help="Markdown path; stdout when omitted.")
    parser.add_argument("--json", action="store_true", help="Also print the report dict as JSON.")
    args = parser.parse_args(argv)
    ledgers_db = args.ledgers_db
    if ledgers_db is None:
        from .runtime_paths import RuntimePaths

        # Resolved lazily: require_external_runtime raises without the env var, so the repo data/ copy or
        # the 4 KB decoy at the runtime root is never read by accident.
        ledgers_db = RuntimePaths.resolve(require_external_runtime=True).ledgers_db
    rows = load_rows(ledgers_db)
    context = load_event_context(ledgers_db)
    print(f"ledgers_db: {Path(ledgers_db).resolve()}")
    print(f"rows: {len(rows)}")
    report = bucket_report(rows, context.archived_event_ids, context.scores)
    agreement = report["regrade_agreement"]
    print(f"regrade_agreement: {agreement['agree']}/{agreement['checked']}")
    markdown = render_markdown(report)
    if args.out is not None:
        Path(args.out).write_text(markdown, encoding="utf-8")
        print(f"wrote: {args.out}")
    else:
        print(markdown)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
