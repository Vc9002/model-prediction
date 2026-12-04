"""Not pinned, written after the final read: raw v7m against the symmetric rule on the 2015-16..2021-22
backcast (D1 games, prior seasons only) -> backcast_symmetric.json.

The backcast uses served constants fitted on 2022-23 and 2023-24, so it is not point in time for them.
Run from the worktree root with OPENBLAS_NUM_THREADS=1 and PYTHONPATH=src.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "src"))

import lm_data as data
import lm_ml as ml
import numpy as np
import run

BACKCAST_LAST_SEASON = 2022


def main() -> None:
    run.hashes(data.DEFAULT_DATA_ROOT)
    rows = data.load_ml_rows(data.DEFAULT_DATA_ROOT, max_season=BACKCAST_LAST_SEASON)
    a = ml.arrays(rows)
    probs = {"raw": a["p"], ml.SYMMETRIC: ml._symmetric_arm(rows)}
    windows = {
        "all": np.ones(len(rows), bool),
        "home_site": ~a["neutral"],
        "neutral_site": a["neutral"],
    }
    run.write(
        run.OUT / "backcast_symmetric.json",
        {name: ml.score_window(a, probs, mask) for name, mask in windows.items()},
    )
    print("backcast_symmetric.json written")


if __name__ == "__main__":
    main()
