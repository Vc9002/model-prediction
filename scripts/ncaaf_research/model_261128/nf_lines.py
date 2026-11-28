"""ESPN consensus closes for the fit and validation seasons (quick 261128-64i, T2).

Closes are a benchmark and the contract threshold of the cover / over calibration target; they are never a model
feature. Rows of sealed seasons (2025, 2026) are dropped at parse time, before any other field is read.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from nf_common import REPO, SEALED_SEASONS, file_sha256

ESPN_LINES = REPO / "data" / "research" / "ncaaf_lab_261127" / "inputs" / "espn_lines.jsonl"


@dataclass(frozen=True, slots=True)
class Close:
    home_spread_line: float | None  # home team's line (negative = home favoured); margin close = -line
    total_line: float | None


def load_closes(max_season: int = 2024) -> tuple[dict[str, Close], str]:
    """event_id -> close for seasons <= max_season (sealed seasons never survive the first check), and the file sha."""
    if max_season >= min(SEALED_SEASONS):
        raise PermissionError(f"closes beyond season {min(SEALED_SEASONS) - 1} are sealed")
    out: dict[str, Close] = {}
    with ESPN_LINES.open(encoding="utf-8") as fh:
        for line in fh:
            r: dict[str, Any] = json.loads(line)
            season = r.get("season_year")
            if not isinstance(season, int) or season > max_season:
                continue
            sel = r.get("selected") or {}
            spread, total = sel.get("home_spread_line"), sel.get("total_line")
            if spread is None and total is None:
                continue
            out[str(r["event_id"])] = Close(
                None if spread is None else float(spread), None if total is None else float(total)
            )
    return out, file_sha256(ESPN_LINES)
