"""Shared paths, guards and small helpers for the NCAAF research model build (quick 261128-64i).

Research only. Nothing here writes outside ``outputs/ncaaf/model_261128/``. Pure helpers of the phase-1 module
(``ncaaf_common_261127``) are imported unchanged; its current-season loaders are NOT used because they drop
current-season rows by design and this task must see them as PIT history for 2025/2026 decisions.
"""

from __future__ import annotations

import os

# Host has little virtual memory: one BLAS thread, set before numpy is imported anywhere.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json
import math
import re
import sys
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

CODE = Path(__file__).resolve().parent
REPO = CODE.parents[2]
OUT = REPO / "outputs" / "ncaaf" / "model_261128"
CACHE = OUT / "cache"
SNAPSHOT = CACHE / "inputs_snapshot.jsonl.gz"
MANIFEST = OUT / "frame_manifest.json"

for _p in (REPO / "scripts" / "ncaaf_research", REPO / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import ncaaf_common_261127 as _nc

canonical_sha256 = _nc.canonical_sha256
file_sha256 = _nc.file_sha256
connect_ro = _nc.connect_ro
assert_no_american_odds = _nc.assert_no_american_odds
parse_kickoff = _nc.parse_kickoff
iso_utc = _nc.iso_utc
EASTERN = _nc.EASTERN

SEALED_SEASONS: tuple[int, ...] = (2025, 2026)

# Keys that carry a game outcome; a prediction row must never contain one.
OUTCOME_KEYS = frozenset(
    {
        "margin",
        "total",
        "home_score",
        "away_score",
        "points_for",
        "points_against",
        "result",
        "pnl_units",
        "won",
        "covered",
    }
)


class SealedError(PermissionError):
    """A metric over a sealed season (2025 holdout, 2026 sealed set) was requested without a valid token."""


class OutcomeKeyError(ValueError):
    """A prediction row carries an outcome key."""


_ISSUER = object()  # only nf_compare's pin guard imports this; a tripwire against accidents, not a lock
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")


class UnlockToken:
    """Proof that the comparison addendum was pinned, committed and clean. Built by nf_compare's pin guard only."""

    def __init__(self, addendum_sha: str, *, issuer: object) -> None:
        if issuer is not _ISSUER:
            raise SealedError("UnlockToken can only be issued by the pin guard")
        if not isinstance(addendum_sha, str) or not _SHA_RE.match(addendum_sha):
            raise SealedError("UnlockToken needs the committed addendum sha256")
        self.addendum_sha = addendum_sha


def _spec_gate() -> None:
    """Refuse unless the pinned model spec verifies: stamp equals the canonical sha of the spec, every pinned module
    hashes to the spec, the model files are clean and the spec is committed (``nf_spec.assert_gate``). Fails closed:
    a missing gate module is a refusal, not a pass."""
    try:
        import nf_spec
    except ImportError as exc:  # pragma: no cover - exercised through a monkeypatched module in tests
        raise SealedError(f"spec gate unavailable ({exc}); the sealed seasons stay sealed") from None
    nf_spec.assert_gate()


def issuer() -> object:
    """The issuer handle. Imported by nf_compare.pin_guard only (and by tests that exercise a valid token).

    Handing it out requires a passing spec gate (``_spec_gate``): no token can be built while the model spec is
    unpinned, uncommitted, stale or the model files are dirty."""
    _spec_gate()
    return _ISSUER


def guard_seasons(seasons: Any, token: object | None) -> None:
    """Raise SealedError when any season is sealed, missing or not an int, unless ``token`` is a valid UnlockToken."""
    valid = isinstance(token, UnlockToken)
    for s in seasons:
        if isinstance(s, bool) or not isinstance(s, int):
            raise SealedError(f"season {s!r} is missing or not an int; refused (fail closed)")
        if s in SEALED_SEASONS and not valid:
            raise SealedError(f"season {s} is sealed until the comparison addendum is pinned and committed")


def assert_no_outcome_keys(row: Mapping[str, Any]) -> None:
    bad = sorted(OUTCOME_KEYS.intersection(row.keys()))
    if bad:
        raise OutcomeKeyError(f"prediction row carries outcome key(s) {bad}")


def et_date(kickoff: Any) -> str:
    """America/New_York calendar date of a kickoff, ISO string (date-only comparisons stay explicit)."""
    moment = parse_kickoff(kickoff)
    if moment is None:
        raise ValueError(f"unparseable kickoff {kickoff!r}")
    return moment.astimezone(EASTERN).date().isoformat()


def runtime_root() -> Path:
    from model_prediction.runtime_paths import RuntimePaths

    return RuntimePaths.resolve(require_external_runtime=True).runtime_root


def clean(o: Any) -> Any:
    """Recursively replace NaN/inf floats with None so JSON is valid and shas are stable."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, list | tuple):
        return [clean(v) for v in o]
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if hasattr(o, "item") and callable(o.item) and not isinstance(o, str | bytes):
        try:
            return clean(o.item())
        except (ValueError, TypeError):
            return str(o)
    return o


def write_json(path: Path, obj: Any) -> None:
    """LF-only, sorted, NaN-free JSON (pinned files are hashed on content, not bytes)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(obj), indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def utc_dt(text: str) -> datetime:
    moment = parse_kickoff(text)
    if moment is None:
        raise ValueError(f"unparseable timestamp {text!r}")
    return moment
