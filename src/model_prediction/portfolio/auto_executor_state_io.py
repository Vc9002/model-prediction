"""Pure primitives of the versioned auto_buyer_state.json file (keys, errors, version coercion).

Mechanically split out of auto_executor.py; every name here is re-exported from
model_prediction.portfolio.auto_executor so existing imports and test patches keep resolving there.
"""

from __future__ import annotations

import math
from typing import Any

STATE_VERSION_KEY = "_state_version"  # monotonic save counter for read-modify-write conflict detection
# Names the dollar caps load_auto_buyer_state derived from units x 1U because the file lacks them.
# Loader-only (never saved): the live pass refuses a derived cap (see _live_cap_problem).
DERIVED_DOLLAR_CAPS_KEY = "_derived_dollar_caps"
# Hard dollar caps of the live cohort pass. The 1U value never scales them.
LIVE_DOLLAR_CAP_KEYS = ("max_daily_spend_usd", "max_game_stake_usd", "max_daily_loss_usd")


class AutoBuyerStateUnreadableError(RuntimeError):
    """The state file exists but does not parse to a JSON object. Nothing may overwrite it: the
    loader reads it as defaults, and saving those would wipe the operator's cohorts and caps. A
    RuntimeError, so the scheduled worker exits non-zero."""


class StateVersionConflictError(RuntimeError):
    """Raised when a state file's on-disk ``_state_version`` advanced past the
    version this process read, meaning another writer (dashboard, scheduled
    worker, operator hand-edit) saved in between this process's load and save.
    The caller must reload fresh state and retry rather than blindly overwrite it.
    """


def _coerce_state_version(value: Any) -> int:
    """Legacy files have no ``_state_version`` key; a hand-edited or corrupt
    value (string, bool, negative, float) is not a trustworthy version either --
    both cases fall back to 0, the backward-compatible default."""
    if isinstance(value, bool):
        return 0
    if isinstance(value, int) and value >= 0:
        return value
    return 0


# Leaf lock around the state file's compare-and-replace: one small write, so a long wait means a stuck
# writer, and the save fails loudly instead of hanging the caller.
STATE_FILE_LOCK_WAIT_SECONDS = 30.0


def _live_cap_problem(state: dict[str, Any]) -> str | None:
    """Why the live cohort pass may not run on these caps, or None.

    Live caps are hard dollars: each must be a positive number written in the file itself, never one
    the loader derived from units x 1U.
    """
    derived = set(state.get(DERIVED_DOLLAR_CAPS_KEY) or ())
    for key in LIVE_DOLLAR_CAP_KEYS:
        value = state.get(key)
        if key in derived or isinstance(value, bool) or not isinstance(value, (int, float)):
            return f"live cap {key} must be a dollar amount in the state file, got {value!r}"
        if not math.isfinite(float(value)) or float(value) <= 0:
            return f"live cap {key} must be a positive dollar amount, got {value!r}"
    return None
