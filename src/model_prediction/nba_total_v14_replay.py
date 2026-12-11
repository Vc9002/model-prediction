"""Replayable decision snapshot for ``nba-total-v14`` Flat and Main rows.

Every stored ``model_input_snapshot_json`` is replayed by ``learned_replay.validate_decision_snapshot``
before ledger acceptance:

- When ``pm_drift_triggered`` is True, ``P(over) = clamp(0.5 + pm_drift, 0.01, 0.99)``.
- Otherwise, ``P(over) = (1 - logit_weight) * (1 - Phi((contract_line - anchor_mean) / sigma)) + logit_weight * p_cls_over``.
"""

from __future__ import annotations

import hashlib
import json
import math
from statistics import NormalDist
from typing import Any

from .domain import parse_utc

SCHEMA = "nba-total-v14-replay-v1"
_REPLAY_KEYS = (
    "anchor_mean",
    "model_mean",
    "sigma",
    "contract_line",
    "logit_weight",
    "p_cls_over",
    "pm_drift",
)


def snapshot_hash(payload: dict[str, Any]) -> str:
    """Canonical SHA-256 hash over all fields except ``snapshot_hash``."""
    body = {key: value for key, value in payload.items() if key != "snapshot_hash"}
    return hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def replay_probability(payload: dict[str, Any]) -> float:
    """Served probability of ``payload['side']`` recomputed from stored components."""
    values = {key: float(payload[key]) for key in _REPLAY_KEYS}
    if (
        not all(math.isfinite(v) for v in values.values())
        or values["sigma"] <= 0.0
        or not 0.0 <= values["p_cls_over"] <= 1.0
        or not 0.0 <= values["logit_weight"] <= 1.0
    ):
        raise ValueError("nba_total_v14_invalid_components")
    if bool(payload.get("pm_drift_triggered")):
        p_over = max(0.01, min(0.99, 0.5 + values["pm_drift"]))
    else:
        p_anchor_over = 1.0 - NormalDist().cdf(
            (values["contract_line"] - values["anchor_mean"]) / values["sigma"]
        )
        lw = values["logit_weight"]
        p_over = (1.0 - lw) * p_anchor_over + lw * values["p_cls_over"]
    side = str(payload.get("side") or "").lower()
    if side not in {"over", "under"}:
        raise ValueError("nba_total_v14_invalid_side")
    return p_over if side == "over" else 1.0 - p_over


def build_snapshot(
    components: dict[str, Any], *, event_id: str, event_start_utc: str, observed_at_utc: str
) -> dict[str, Any]:
    """Attach canonical schema, features summary, hash, and verify replay parity."""
    payload = {
        **components,
        "schema": SCHEMA,
        "event_id": event_id,
        "event_start_utc": event_start_utc,
        "observed_at_utc": observed_at_utc,
        "features": {key: components[key] for key in _REPLAY_KEYS},
    }
    payload = json.loads(json.dumps(payload, allow_nan=False))
    payload["snapshot_hash"] = snapshot_hash(payload)
    if abs(replay_probability(payload) - float(payload["probability"])) > 2e-6:
        raise ValueError("nba_total_v14_replay_probability_mismatch")
    return payload


def validate_decision_snapshot(payload: dict[str, Any], row: dict[str, Any]) -> float:
    """Verify hash, identity, and exact replay probability parity against stored row."""
    if payload.get("schema") != SCHEMA or payload.get("snapshot_hash") != snapshot_hash(payload):
        raise ValueError("nba_total_v14_snapshot_hash_mismatch")
    if (
        payload["event_id"] != str(row.get("event_id"))
        or payload["model_version"] != row.get("model_version")
        or payload["market"] != row.get("market_type")
        or payload["side"] != str(row.get("selection", "")).lower()
        or str(row.get("league", "")).casefold() != "nba"
        or parse_utc(payload["event_start_utc"]) != parse_utc(str(row.get("event_start_utc")))
    ):
        raise ValueError("nba_total_v14_identity_mismatch")
    probability = replay_probability(payload)
    stored = row.get("model_probability")
    if stored not in (None, "") and abs(probability - float(stored)) > 2e-6:
        raise ValueError("nba_total_v14_probability_mismatch")
    return probability
