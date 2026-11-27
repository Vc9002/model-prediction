"""quick-261127-inv-ncaaf-new-features: shared paths, the forward opt-in and the 2026 outcome-free loaders.

Separate research path. The phase-1 guard (``ncaaf_common_261127``) and every phase-1 / forward module are imported,
never edited. Prior-season inputs keep going through the phase-1 guarded copies; the 2026 rows are read here, with
outcome fields dropped at parse time, and a 2026 TARGET-game outcome is returned only by ``inv_outcomes_2026`` behind
the explicit opt-in token. 2026 scores of EARLIER games enter the feature walk only as admitted history
(kickoff + 5 h <= the decision being served), the same rule every prior season uses.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
for _p in (
    HERE.parent,
    HERE.parent / "baseline_261127",
    HERE.parent / "feature_lab_261127",
    HERE.parent / "forward_261127",
    HERE.parent / "challenger_261127",
    REPO / "scripts",
    REPO / "src",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import ncaaf_common_261127 as nc

DATA = REPO / "data" / "research" / "ncaaf_inv_261127"  # gitignored raw caches and work files
OUT = REPO / "outputs" / "ncaaf" / "inv_features_261127"
RAW2026 = DATA / "raw2026"  # frozen copies of the 2026 ESPN summaries used here
RAW2026_MANIFEST = OUT / "raw2026_manifest.json"
CFBD_CACHE = DATA / "cfbd"
RESEARCH_RAW_2026 = REPO / "data" / "research" / "ncaaf_v7" / "raw" / "2026"
FREEZE_CUTOFF_UTC = (
    "2026-11-27T12:00:00Z"  # runtime summaries fetched after this are not used (manifest rule)
)
OPT_IN_TOKEN = "I-ACCEPT-NCAAF-INV-FEATURES-2026-READ"
OUTCOME_KEYS = frozenset({"margin", "total", "home_score", "away_score", "completed", "points_for"})


class InvOptInError(PermissionError):
    """A 2026 target-game outcome was requested without the explicit opt-in token."""


def require_opt_in(token: str | None) -> None:
    if token != OPT_IN_TOKEN:
        raise InvOptInError(
            f"2026 target outcomes are read only with the explicit opt-in token ({OPT_IN_TOKEN!r})"
        )


def jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def runtime_root() -> Path:
    from model_prediction.runtime_paths import RuntimePaths

    return Path(RuntimePaths.resolve(require_external_runtime=True).runtime_root)


def raw2026_files() -> dict[str, Path]:
    """event id -> frozen 2026 summary file (manifest order; verified sha at load by ``load_raw``)."""
    man = json.loads(RAW2026_MANIFEST.read_text(encoding="utf-8"))
    out: dict[str, Path] = {}
    for r in man["files"]:
        p = REPO / r["path"]
        if nc.file_sha256(p) != r["file_sha256"]:
            raise nc.PriorSeasonGuardError(f"frozen 2026 raw file changed: {p}")
        out[r["event_id"]] = p
    return out


def inv_outcomes_2026(events: Iterable[str], *, opt_in: str | None) -> dict[str, dict[str, float]]:
    """2026 target-game finals (margin, total) for the one logged read. W2 cohort games (the v7.1 2026 walk
    cohort) come from the sha-pinned v5 replay rows, the source every earlier 2026 forward read used (the local
    finals file lacks a completed row for about a third of them); every other event (W3) from the local finals file."""
    require_opt_in(opt_in)
    import forward_core as fc

    want = {str(e) for e in events}
    cohort = want & set(fc.forward_meta())
    out: dict[str, dict[str, float]] = {}
    if cohort:
        o, _ = fc.forward_outcomes(sorted(cohort), opt_in=fc.OPT_IN_TOKEN)
        out.update(o)
    scores, _ = fc.forward_scores(opt_in=fc.OPT_IN_TOKEN)
    for e in want - set(out):
        if e in scores:
            out[e] = scores[e]
    return out


def drop_outcomes(r: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in r.items() if k not in OUTCOME_KEYS}
