"""The ``live_pass_split`` switch: whether the live cohort pass runs in its own worker.

Until 2026-11-28 one worker (``auto_buyer_worker``) did everything: reconcile and settle the live
book, read every pick, run the live cohort pass, then the legacy whitelist pass, the paper cohort and
twin passes, two paper trials and the pre-tip close capture. A busy night made a run 400-973 s long and
``MultipleInstances IgnoreNew`` dropped every trigger meanwhile, so a pick that landed seconds after a
read waited up to 16 minutes for the next live look.

With the key on, ``auto_buyer_live_worker`` (supervisor worker ``auto-buyer-live``, every 2 minutes) runs
only the live pass, under its own ``auto_buyer_live.lock``; every other caller of the cycle skips it.
Exactly one predicate decides the role, here, so the two workers can never both think they own the pass.

Strict like ``live_switch_on``: only the boolean ``true`` turns it on (a string, a number or a typo
reads as off, never as a half-split). It also needs a ``cohorts`` key: the ungoverned ``mode: live``
legacy path buys through the global pass, which is a second live buyer this split does not cover, so
without cohorts the key is inert and today's single-worker behaviour stays in force.

This module imports nothing from the buyer, so ``system_health`` can read it without loading the
executor (which resolves runtime paths at import).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

__all__ = [
    "COHORTS_STATE_KEY",
    "LIVE_PASS_SPLIT_STATE_KEY",
    "live_pass_split_active",
    "live_pass_split_problem",
    "live_pass_split_requested",
    "read_live_pass_split_file",
]

LIVE_PASS_SPLIT_STATE_KEY = "live_pass_split"
# Equal to auto_executor.COHORTS_STATE_KEY (a test pins it); repeated so this module has no imports.
COHORTS_STATE_KEY = "cohorts"


def live_pass_split_requested(state: dict[str, Any]) -> bool:
    """The key is the boolean true. Says nothing about whether the split can take effect."""
    return state.get(LIVE_PASS_SPLIT_STATE_KEY) is True


def live_pass_split_active(state: dict[str, Any]) -> bool:
    """The split is in force: requested, and the state is governed by cohorts."""
    return live_pass_split_requested(state) and COHORTS_STATE_KEY in state


def live_pass_split_problem(state: dict[str, Any]) -> str | None:
    """Why a set key does not take effect, or None. Never raises; for status surfaces and health."""
    if LIVE_PASS_SPLIT_STATE_KEY not in state:
        return None
    value = state[LIVE_PASS_SPLIT_STATE_KEY]
    if not isinstance(value, bool):
        return f"{LIVE_PASS_SPLIT_STATE_KEY} must be true or false, got {value!r}; treated as false"
    if value and COHORTS_STATE_KEY not in state:
        return f"{LIVE_PASS_SPLIT_STATE_KEY} is true but the state has no cohorts key; the split is inactive"
    return None


def read_live_pass_split_file(path: Path) -> bool:
    """Whether the split is active in the state file at ``path``. False when unreadable or missing:
    health and the worker's own early exit must read an unknown state as 'split off', the mode in which
    the full worker keeps the live pass."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and live_pass_split_active(data)
