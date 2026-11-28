"""Shared paths, imports and helpers for the NCAAB missing-factors study (quick 261128-ncaab-missing-factors).

Research only. Earlier phase modules are imported unchanged (never edited); every runtime DB is opened read-only.
Writes only under ``outputs/ncaab/missing_factors_261128/`` and ``data/research/ncaab_market/missing_factors_261128/``,
plus the two operator documents named below.
"""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

HERE = Path(__file__).resolve().parent
RES = HERE.parent
for _p in (HERE, RES / "focus_261127"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import focus_common as fcm

fw, fp, core, daily = fcm.fw, fcm.fp, fcm.core, fcm.daily
REPO = fw.REPO
OUT = REPO / "outputs" / "ncaab" / "missing_factors_261128"
DATA = REPO / "data" / "research" / "ncaab_market" / "missing_factors_261128"
FRAME = DATA / "frame.parquet"
COVERAGE = OUT / "coverage.json"
ADDENDUM = HERE / "addendum_missing_factors_261128.json"
ADDENDUM_STAMP = HERE / "addendum_missing_factors_261128.sha256"
ADDENDUM_REL = "scripts/ncaab_research/missing_factors_261128/addendum_missing_factors_261128.json"
STAMP_REL = "scripts/ncaab_research/missing_factors_261128/addendum_missing_factors_261128.sha256"
READ_LOG = OUT / "read_log.jsonl"  # this study's own log (never research_261120's)
RESULT = OUT / "missing_factors_result.json"
PLUMBING = OUT / "plumbing.json"
REPORT = REPO / "outputs" / "ncaab" / "ncaab_missing_factors_261128.md"
FACTORS_JSON = REPO / "outputs" / "ncaab" / "missing_factors_261128.json"

SEASON_FIRST = fw.SEASON_2027_FIRST_DAY
LAST_DAY = "2026-11-27"  # last complete Eastern day with local finals
BOOT = {"resamples": 4000, "seed": 17}
N_MIN_DATES = 10  # fewer game-date clusters -> INSUFFICIENT-N (earlier phases' rule)
SPREAD_MODELS = ("ncaab-spread-v5", "ncaab-spread-v6", "ncaab-spread-v7")


def lf_sha_bytes(raw: bytes) -> str:
    """sha256 of LF-normalised content (immune to CRLF/LF checkout drift)."""
    return hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()


def lf_sha_file(path: Path) -> str:
    return lf_sha_bytes(Path(path).read_bytes())


def write_json(path: Path, obj: Any) -> None:
    fcm.write_json(path, obj)


def read_json(path: Path) -> Any:
    return fcm.read_json(path)
