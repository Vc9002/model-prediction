"""Slate rows equal the rows the model is fitted on, player strengths included.

Held outside the v1 folder until the v1 manifest is recorded.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import pandas as pd
import pytest

from scripts.nba_research.overhaul_261221.common import free_ram_gb
from scripts.nba_research.pure_prob_v1 import fit, inputs, player_refit, slate

PAST_DAY = "2026-12-20"
PLAYER = player_refit.COLUMNS[1:]

real = pytest.mark.skipif(
    not inputs.BOX_CACHE.exists() or not player_refit.CACHE_DIR.is_dir(),
    reason="untracked research data not present",
)


@real
def test_slate_rows_equal_the_fit_rows_of_a_past_date() -> None:
    assert free_ram_gb() >= 5.0, "under 5 GB free"
    rows = slate.build_rows(PAST_DAY, pd.Timestamp("2030-01-01", tz="UTC").to_pydatetime())
    fitted = fit.load_rows(PAST_DAY)
    past = fitted[fitted["date_et"] == PAST_DAY]
    assert len(PLAYER) == 13 and set(PLAYER) <= set(slate.ROW_COLUMNS)
    assert len(rows) and rows[list(PLAYER)].notna().any().all()  # NaN equals NaN below
    key = "event_id"
    pd.testing.assert_frame_equal(
        rows.sort_values(key).reset_index(drop=True),
        past[list(slate.ROW_COLUMNS)].sort_values(key).reset_index(drop=True),
        check_dtype=False,
        rtol=1e-9,  # float noise of the ridge solve (about 1e-11 relative) passes, a real gap does not
        atol=1e-9,
    )
