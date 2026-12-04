"""Paths and import setup shared by the scripts of this study.

Importing this module puts the checkout's own ``src`` first on ``sys.path`` and refuses to go on
if ``model_prediction`` resolves anywhere else (the shared virtualenv also holds the live tree).
"""

from __future__ import annotations

import importlib.util
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))

import model_prediction

if not Path(model_prediction.__file__).resolve().is_relative_to(REPO):
    raise ImportError(f"model_prediction resolved outside this checkout: {model_prediction.__file__}")

OUT = REPO / "outputs/nba/ml_line_261204"
DEFAULT_WORK = Path(tempfile.gettempdir()) / "nba_ml_line_261204"
ANCHOR_ARTIFACT = REPO / "config/models/nba-anchor-v10.json"
PRIOR_COMMON = REPO / "scripts/research/nba_moneyline_accuracy/common.py"


def load_prior_common() -> Any:
    """Metrics, reliability and the date-block bootstrap of the 2026-11-29 moneyline study."""
    name = "nba_ml_line_261204_prior_common"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, PRIOR_COMMON)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]
