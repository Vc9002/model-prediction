"""Engine gate for auto-buyer cohorts whose model id names a margin engine (quick-261126-uwm T3).

``models/ncaab_spread_v6.py::_v7_margins`` serves v6 numbers under the v7 ids when the v7 engine
raises, is misconfigured, or skips a game (not D1-vs-D1 in v7's own conference map). The per-game
``features.margin_engine`` tag is the only trace of that, and before this gate nothing under
``portfolio/`` read it, so a cohort approved on v7 evidence would buy a v6-priced row (audit WP7
MED-1). Each ledger copy of the pick must carry the required tag, and anything else (an untagged
copy, a v6 tag, an unreadable ledger) refuses the row.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path

_logger = logging.getLogger(__name__)

# model id -> the margin engine its cohort evidence was measured on.
ENGINE_TAGGED_COHORT_MODELS: dict[str, str] = {
    "ncaab-spread-v7": "v7",
    "ncaab-moneyline-v7m": "v7",
    "ncaab-spread-v8": "v8",
    "ncaab-spread-v10": "v10",
    "ncaab-spread-v11": "v11",
}


def required_margin_engine(model_id: str) -> str | None:
    """The margin engine a cohort row of ``model_id`` must be priced by, or None when unconstrained."""
    return ENGINE_TAGGED_COHORT_MODELS.get(str(model_id or ""))


def _engine_tag(payload_json: str | None) -> str:
    try:
        features = (json.loads(payload_json or "{}") or {}).get("features")
    except (TypeError, ValueError, AttributeError):
        return ""
    if not isinstance(features, dict):
        return ""
    return str(features.get("margin_engine") or "").strip().lower()


def load_pick_margin_engines(pick_ids: list[str], ledgers_db: Path) -> dict[str, list[str]] | None:
    """pick_id -> the ``features.margin_engine`` tag of every ledger copy ('' when untagged).

    Main and Flat copies share a pick_id, so each copy is listed. The JSON is parsed in Python, not
    with SQL ``json_extract``, so one malformed payload cannot fail the whole query. Returns None
    when the ledger is missing or unreadable, which the caller treats as a refusal.
    """
    db_path = Path(ledgers_db)
    wanted = sorted({pid for pid in pick_ids if pid})
    engines: dict[str, list[str]] = {}
    if not db_path.exists():
        return None
    if not wanted:
        return engines
    try:
        conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
        try:
            for start in range(0, len(wanted), 500):
                chunk = wanted[start : start + 500]
                marks = ",".join("?" for _ in chunk)
                query = f"SELECT pick_id, feature_payload_json FROM ledger_records WHERE pick_id IN ({marks})"
                for pick_id, payload_json in conn.execute(query, chunk):
                    engines.setdefault(str(pick_id), []).append(_engine_tag(payload_json))
        finally:
            conn.close()
    except sqlite3.Error:
        _logger.warning("auto-buyer could not read pick margin engines from %s", db_path, exc_info=True)
        return None
    return engines


def margin_engine_refusal(model_id: str, pick_id: str, engines: dict[str, list[str]] | None) -> str | None:
    """Why a cohort row of ``model_id`` must not be bought on its engine tags, or None to allow it."""
    required = required_margin_engine(model_id)
    if required is None:
        return None
    if engines is None:
        return "margin_engine_unreadable"
    tags = engines.get(str(pick_id or "")) or []
    if not tags or any(tag == "" for tag in tags):
        return "margin_engine_missing"
    for tag in tags:
        if tag != required:
            return f"margin_engine_{tag}"
    return None
