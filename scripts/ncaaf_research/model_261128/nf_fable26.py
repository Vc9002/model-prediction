"""The 2026 game-by-game comparison of the Fable combined model against production as logged (quick 261129-t1d).

Research only. Nothing here touches src/, config/, ledgers (opened mode=ro), buyer state or scheduled tasks.

The model under test is the surviving Fable combined model, unchanged and never refit:
    margin = mu + I12M . [1, mu, v5 raw margin, x_m]      total = mu_t + I1T * x_t
with the frozen coefficients of fable_spec_261129.json. It is scored on the 261128 flat-tier cohort (one decision per game
and market, flat 1 unit at the logged ask) next to production as logged. The pick record is reported because the operator
asked for it; it is never a reason to promote or tune a model (CLAUDE.md research objective: accuracy).

FORBIDDEN before the pin commit: any 2026 or 2025 outcome, ledger result, close value or v5 raw value. The one exception
is the replay-vs-live v5 aggregate of ``preflight`` (aggregates only, never a per-game value). Frame games are reached only
through iteration that reads season, event id, kickoff and the final boolean.

``guard_2026`` is a tripwire against accidents, not a lock: nf_cmpread's loaders accept any valid UnlockToken.

    python nf_fable26.py projections   outcome-free served projections of the pinned keys (ledger, mode=ro, authorizer)
    python nf_fable26.py preflight     outcome-free pre-pin facts and parity checks
    python nf_fable26.py rehearse      the read blocks on synthetic results, plus the accuracy path on real 2024

The read itself is ``nf_fable26_pin.py read``.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
for _p in (HERE, REPO_ROOT / "scripts" / "ncaaf_research" / "forward_261127"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import forward_core
import nf_cmpread
import nf_common  # sets OPENBLAS_NUM_THREADS before numpy loads
import nf_compare
import nf_eval
import nf_fable
import nf_frame
import nf_model
import numpy as np
from nf_common import OUT, SealedError, read_json, write_json
from nf_lines import Close

SEASON_SET = "fable_ideas_2026_261129"
QUICK = "261129-t1d"
READ_SEASON = 2026
THRESHOLDS: tuple[float, ...] = nf_cmpread.THRESHOLDS
HEADLINE_CELL = "flat|ALL_dedup|ALL|ALL"
OUTDIR = OUT / "fable_2026_261129"
WORK = nf_common.CACHE / "fable26_work"
FABLE_SPEC = HERE / "fable_spec_261129.json"
PROJECTIONS = OUTDIR / "production_projections_2026.jsonl"
PREFLIGHT = OUTDIR / "preflight_2026.json"
REHEARSAL = OUTDIR / "rehearsal_2026.json"
REHEARSAL_MD = OUTDIR / "rehearsal_2026.md"
REHEARSAL_CSV = OUTDIR / "rehearsal_game_by_game.csv"
RESULT = OUTDIR / "result_fable26_261129.json"
REPORT = OUTDIR / "report_fable26_261129.md"
CSV_PATH = OUTDIR / "game_by_game_2026.csv"
RESULT_261128 = OUT / "result_261128.json"
RESULT_FABLE_2025 = OUT / "fable_261129" / "result_fable_261129.json"
PRED = nf_fable.PRED
LEDGER_FIRST_DAY = "2026-08-29"

NO_CALL_LAG = "NO_CALL_LAG_CLOSE_NOT_ON_DISK"
NO_CALL_V5 = "NO_CALL_V5_RAW_MISSING"
NO_BASE = "NO_BASE_PREDICTION"
FULL = "FULL"
NO_V5_MARGIN_BASE = "NO_V5_MARGIN_BASE"
LAG_GAP_BASE = "LAG_GAP_BASE"
NO_BASE_PREDICTION = "NO_BASE_PREDICTION"
STATUSES = (FULL, NO_V5_MARGIN_BASE, LAG_GAP_BASE, NO_BASE_PREDICTION)
NOT_EVALUATED = nf_fable.NOT_EVALUATED
BEATS = "BEATS PRODUCTION"
NOT_SHOWN = "NOT SHOWN BETTER"
FLAGS = ("AGREE", "OPPOSITE_PRICED", "OPPOSITE_NO_PRICE", "FABLE_PASS", "NO_PREDICTION")
SIDE_FLAG = {
    "same": "AGREE",
    "opp": "OPPOSITE_PRICED",
    "opp_no_price": "OPPOSITE_NO_PRICE",
    "pass": "FABLE_PASS",
    "no_prediction": "NO_PREDICTION",
}


def thr_key(thr: float) -> str:
    return f"{thr:.3f}"


def thr_label(thr: float) -> str:
    return f"{thr * 100:g}%"


def _scales() -> tuple[float, float]:
    d = read_json(nf_fable.MODEL_SPEC)["fit"]["dist"]
    if d["family"] != "normal" or d["cond_scale"] or d["key_mult"] is not None:
        raise RuntimeError(
            "the base model's distribution is not the constant-scale normal this harness assumes"
        )
    return math.exp(d["gamma_margin"][0]), math.exp(d["gamma_total"][0])


SCALE_MARGIN, SCALE_TOTAL = _scales()  # read from the base spec, never typed in by hand


# ================================================================================================ the narrow unlock
_FABLE26_ISSUER = (
    object()
)  # only nf_fable26_pin.unlock_after_claim takes this: a tripwire against accidents, not a lock


def fable26_issuer() -> object:
    return _FABLE26_ISSUER


class Fable26Unlock:
    """Proof that the 2026 comparison addendum was pinned and its one read claimed. Built by the pin module only."""

    def __init__(
        self, unlock: Any, season_set: str, addendum_sha: str, read_log_path: Path, *, issuer: object
    ) -> None:
        if issuer is not _FABLE26_ISSUER:
            raise SealedError("Fable26Unlock can only be issued by the pin module after the claim")
        if not isinstance(unlock, nf_common.UnlockToken):
            raise SealedError("Fable26Unlock needs the pin guard's UnlockToken")
        self.unlock = unlock
        self.season_set = season_set
        self.addendum_sha = addendum_sha
        self.read_log_path = Path(read_log_path)


def _claim_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [r for r in rows if r.get("season_set") == SEASON_SET]


def guard_2026(seasons: Iterable[Any], unlock: object | None) -> None:
    """Every gated function calls this FIRST, before any file is opened. 2026 needs a Fable26Unlock bound to the claim row;
    2027 and later are refused; 2025 needs a valid UnlockToken; 2024 and earlier pass. Missing, bool or non-int seasons are
    refused (fail closed)."""
    for s in list(seasons):
        if isinstance(s, bool) or not isinstance(s, int):
            raise SealedError(f"season {s!r} is missing or not an int; refused (fail closed)")
        if s >= 2027:
            raise SealedError(f"season {s}: refused, only 2026 is read in quick {QUICK}")
        if s == READ_SEASON:
            ok = isinstance(unlock, Fable26Unlock) and unlock.season_set == SEASON_SET
            if ok:
                assert isinstance(unlock, Fable26Unlock)
                rows = _claim_rows(unlock.read_log_path)
                ok = len(rows) == 1 and rows[0].get("addendum_sha256") == unlock.addendum_sha
            if not ok:
                raise SealedError(
                    f"2026 is unlocked only for season set {SEASON_SET} after its claim; refused (season 2026)"
                )
        elif s == 2025:
            nf_common.guard_seasons([2025], unlock.unlock if isinstance(unlock, Fable26Unlock) else unlock)


def _tok(unlock: object | None) -> Any:
    return unlock.unlock if isinstance(unlock, Fable26Unlock) else None


# ================================================================================================ ungated, outcome-free
def load_base_rows(path: Path = PRED, season: int = READ_SEASON) -> list[dict[str, Any]]:
    """Outcome-free base rows of ``season`` (the season key is read first; no_call rows are dropped)."""
    out: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            s = r.get("season")
            if isinstance(s, bool) or not isinstance(s, int) or s != season:
                continue
            if r.get("no_call") is not None:
                continue
            row = {
                "event_id": str(r["event_id"]),
                "season": s,
                "et_date": r["et_date"],
                "kickoff_utc": r["kickoff_utc"],
                "home_id": str(r["home_id"]),
                "away_id": str(r["away_id"]),
                "mu_margin": float(r["mu_margin"]),
                "mu_total": float(r["mu_total"]),
                "scale_margin": float(r["scale_margin"]),
                "min_gp": int(r["min_gp"]),
                "game_class": r["game_class"],
                "week": r.get("week"),
                "postseason": bool(r.get("postseason")),
            }
            nf_common.assert_no_outcome_keys(row)
            out.append(row)
    return out


def load_base_rows_2026(path: Path = PRED) -> list[dict[str, Any]]:
    return load_base_rows(path, READ_SEASON)


def validate_base_rows(rows: Sequence[Mapping[str, Any]], season: int = READ_SEASON) -> list[str]:
    """nf_fable.validate_base_rows for ``season``, plus: every scale equals the base spec's constant scale."""
    bad: list[str] = []
    seen: set[str] = set()
    for r in rows:
        eid = r.get("event_id")
        if not eid or eid in seen:
            bad.append(f"event_id missing or duplicated: {eid!r}")
        seen.add(str(eid))
        if not r.get("home_id") or not r.get("away_id") or r["home_id"] == r["away_id"]:
            bad.append(f"{eid}: team ids missing or equal")
        try:
            nf_common.utc_dt(r["kickoff_utc"])
        except (ValueError, KeyError, TypeError):
            bad.append(f"{eid}: kickoff_utc does not parse")
        if not r.get("et_date"):
            bad.append(f"{eid}: et_date missing")
        sm = r.get("scale_margin")
        if not isinstance(sm, float) or not math.isfinite(sm) or abs(sm - SCALE_MARGIN) > 1e-12:
            bad.append(f"{eid}: scale_margin is not the constant {SCALE_MARGIN}")
        for k in ("mu_margin", "mu_total"):
            if not isinstance(r.get(k), float) or not math.isfinite(r[k]):
                bad.append(f"{eid}: {k} not finite")
        if r.get("season") != season:
            bad.append(f"{eid}: season {r.get('season')!r} is not {season}")
    return bad


def final_ids(frame: Any, season: int) -> set[str]:
    """Final evaluation-universe games of ``season``: the final boolean only, never a score (mirrors universe_games)."""
    return {g.event_id for g in frame.games if g.season == season and g.final and g.in_universe}


def close_presence(
    base_rows: Iterable[Mapping[str, Any]], paths: Sequence[Path] | None = None
) -> dict[str, str]:
    """event_id -> "close" (a row fetched at or after kickoff + 5 h with a spread or total line) or "unlined" (such a row
    with both lines None). Rows fetched earlier are ignored. Reads only event_id, fetched_at_utc and whether the lines are
    None; never returns a line value."""
    kick = {str(r["event_id"]): nf_fable._kick(r["kickoff_utc"]) for r in base_rows}
    out: dict[str, str] = {}
    for path in forward_core.ESPN_LINES if paths is None else paths:
        with Path(path).open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                eid = str(r.get("event_id"))
                k = kick.get(eid)
                if k is None:
                    continue
                if nf_fable._kick(r["fetched_at_utc"]) < k + nf_frame.ADMIT_LAG:
                    continue
                sel = r.get("selected") or {}
                lined = sel.get("home_spread_line") is not None or sel.get("total_line") is not None
                if lined:
                    out[eid] = "close"
                else:
                    out.setdefault(eid, "unlined")
    return out


def v5_presence(season: int = READ_SEASON, path: Path | None = None) -> set[str]:
    """Event ids with a finite v5 raw margin and total in ``season``. The season key is read first; no value is returned."""
    out: set[str] = set()
    with (path or nf_cmpread.REPLAY).open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            s = r.get("season")
            if isinstance(s, bool) or not isinstance(s, int) or s != season:
                continue
            rm, rt = r.get("raw_margin"), r.get("raw_total")
            if (
                isinstance(rm, int | float)
                and isinstance(rt, int | float)
                and math.isfinite(rm)
                and math.isfinite(rt)
            ):
                out.add(str(r["event_id"]))
    return out


def team_index(final_rows: Iterable[Mapping[str, Any]]) -> dict[tuple[int, str], list[Mapping[str, Any]]]:
    idx: dict[tuple[int, str], list[Mapping[str, Any]]] = defaultdict(list)
    for r in final_rows:
        idx[(r["season"], r["home_id"])].append(r)
        idx[(r["season"], r["away_id"])].append(r)
    return idx


# ================================================================================================ gated loaders
def _parse_v5(seasons: Iterable[int], path: Path) -> tuple[dict[str, dict[str, Any]], int]:
    keep = set(seasons)
    out: dict[str, dict[str, Any]] = {}
    skipped = 0
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            s = r.get("season")
            if isinstance(s, bool) or not isinstance(s, int) or s not in keep:
                continue
            rm, rt = r.get("raw_margin"), r.get("raw_total")
            if not (isinstance(rm, int | float) and isinstance(rt, int | float)) or not (
                math.isfinite(rm) and math.isfinite(rt)
            ):
                skipped += 1
                continue
            row = {
                "event_id": str(r["event_id"]),
                "season": s,
                "raw_margin": float(rm),
                "raw_total": float(rt),
            }
            nf_common.assert_no_outcome_keys(row)
            out[row["event_id"]] = row
    return out, skipped


def load_closes_2026(
    base_rows: Sequence[Mapping[str, Any]], unlock: object | None
) -> tuple[dict[str, Close], dict]:
    guard_2026([READ_SEASON], unlock)
    meta = {str(r["event_id"]): {"start_utc": r["kickoff_utc"]} for r in base_rows}
    closes, audit = forward_core.forward_closes(meta)
    return {e: Close(c["hsl"], c["total"]) for e, c in closes.items()}, audit


def load_v5_raw_2026(unlock: object | None) -> tuple[dict[str, dict[str, Any]], int]:
    guard_2026([READ_SEASON], unlock)
    return _parse_v5([READ_SEASON], nf_cmpread.REPLAY)


def load_outcomes_2026(
    frame: Any, event_ids: Iterable[str], unlock: object | None, *, season: int = READ_SEASON
) -> dict[str, tuple[int, int]]:
    guard_2026([season], unlock)
    want = {str(e) for e in event_ids}
    out: dict[str, tuple[int, int]] = {}
    for g in nf_model.universe_games(frame, [season], _tok(unlock)):
        if g.event_id not in want:
            continue
        assert g.season == season and g.home_score is not None and g.away_score is not None
        out[g.event_id] = (g.home_score - g.away_score, g.home_score + g.away_score)
    return out


def load_ledger_outcomes_2026(
    db: Path, keys: Sequence[str], unlock: object | None
) -> dict[str, dict[str, Any]]:
    guard_2026([READ_SEASON], unlock)
    return nf_cmpread.load_ledger_outcomes(db, keys, token=_tok(unlock))


def load_2025_inputs(frame: Any, event_ids: Iterable[str], unlock: object | None) -> dict[str, Any]:
    """The 2025 descriptive inputs (already read on 2026-11-28 and 2026-11-29)."""
    guard_2026([2025], unlock)
    tok = _tok(unlock)
    outcomes = nf_fable.load_outcomes_2025(frame, event_ids, tok)
    closes = nf_fable.load_closes_for([2025], tok, path=nf_fable.LINES)
    v5, skipped = nf_fable.load_v5_raw([2025], tok, path=nf_fable.REPLAY)
    return {"outcomes": outcomes, "closes": closes, "v5": v5, "v5_skipped": skipped}


def v52_rows(
    preds: Sequence[Mapping[str, Any]], frame: Any, season: int, unlock: object | None
) -> list[dict[str, Any]]:
    guard_2026([season], unlock)
    tok = _tok(unlock)
    replay, _audit = nf_cmpread.load_replay([season], token=tok)
    return nf_cmpread.v52_reference_rows(preds, frame, season, token=tok, replay=replay)


# ================================================================================================ the lag at the row's time
def admit_at(t: datetime) -> nf_fable.Admit:
    """The pinned admission rule tightened to decision time ``t`` (<= the game's own 09:00Z): kickoff + 5 h <= t."""

    def admit(h: Mapping[str, Any], g: Mapping[str, Any]) -> bool:
        return bool(
            nf_fable.admitted_earlier(h, g) and nf_fable._kick(h["kickoff_utc"]) + nf_frame.ADMIT_LAG <= t
        )

    return admit


def has_close(presence: Mapping[str, str], event_id: str) -> bool:
    return presence.get(event_id) is not None


@dataclass(frozen=True, slots=True)
class RowLag:
    term: nf_fable.LagTerm
    gap: bool
    admitted: tuple[str, ...]


def row_lag(
    target: Mapping[str, Any],
    by_team: Mapping[tuple[int, str], Sequence[Mapping[str, Any]]],
    closes: Mapping[str, Close],
    presence: Mapping[str, str],
    t: datetime,
) -> RowLag:
    """The lagged term of ``target`` at decision time ``t``. gap is True when an admitted earlier final game of either team
    has no close row on disk (neither a lined nor an unlined row fetched after it was final)."""
    season = target["season"]
    team_rows = [*by_team.get((season, target["home_id"]), ()), *by_team.get((season, target["away_id"]), ())]
    rows: dict[str, Mapping[str, Any]] = {target["event_id"]: target}
    for h in team_rows:
        rows.setdefault(h["event_id"], h)
    admit = admit_at(t)
    term = nf_fable.lagged_terms(list(rows.values()), closes, admit=admit)[target["event_id"]]
    admitted = sorted({h["event_id"] for h in team_rows if admit(h, target)})
    gap = any(not has_close(presence, e) for e in admitted)
    return RowLag(term, gap, tuple(admitted))


# ================================================================================================ the model
def fable_projection(
    mu_m: float,
    mu_t: float,
    x_m: float,
    x_t: float,
    v5m: float | None,
    coefs: Mapping[str, Any],
    status: str,
    variant: str = "I12",
) -> tuple[float, float]:
    """Fable's margin and total. LAG_GAP_BASE: the base on both heads. NO_V5_MARGIN_BASE: base margin, I1T total (I1M is
    not substituted: it was KILLED in 2025). Variant I1 is the descriptive PIT-clean arm (no v5 input)."""
    if status in (LAG_GAP_BASE, NO_BASE_PREDICTION):
        return mu_m, mu_t
    total = mu_t + coefs["I1T"]["coef"][0] * x_t
    if variant == "I1":
        return mu_m + coefs["I1M"]["coef"][0] * x_m, total
    if status == NO_V5_MARGIN_BASE or v5m is None:
        return mu_m, total
    return mu_m + float(np.dot(coefs["I12M"]["coef"], [1.0, mu_m, v5m, x_m])), total


def pick_probability(market: str, selection: str, line: float | None, margin: float, total: float) -> float:
    """The raw no-push probability of the logged selection from the base model's own integer pmfs at the constant scales
    (normal, no key multipliers): the pipeline that produced the stored p_nopush."""
    mpmf = nf_model.margin_pmf_matrix(np.array([margin]), np.array([SCALE_MARGIN]), "normal", 0.0, None)[0]
    tpmf = nf_model.total_pmf_matrix(np.array([total]), np.array([SCALE_TOTAL]), "normal", 0.0)[0]
    pred = nf_model.Prediction(point=None, params={}, margin_pmf=mpmf, total_pmf=tpmf, calib={})  # type: ignore[arg-type]
    if market == "spread":
        return float(pred.p_spread(selection, float(line), calibrated=False)["p_nopush"])  # type: ignore[arg-type]
    if market == "total":
        return float(pred.p_total(selection, float(line), calibrated=False)["p_nopush"])  # type: ignore[arg-type]
    p_home = pred.p_home_win(False)
    return p_home if selection == "home" else 1.0 - p_home


def row_status(
    row: Mapping[str, Any],
    base_by_id: Mapping[str, Mapping[str, Any]],
    by_team: Mapping[tuple[int, str], Sequence[Mapping[str, Any]]],
    closes: Mapping[str, Close],
    presence: Mapping[str, str],
    v5_has: Callable[[str], bool],
    variant: str = "I12",
) -> tuple[str, RowLag | None]:
    base = base_by_id.get(row["event_id"])
    if (
        not row.get("mapped")
        or row.get("new_no_call") is not None
        or base is None
        or row.get("mu_margin") is None
        or row.get("mu_total") is None
    ):
        return NO_BASE_PREDICTION, None
    lag = row_lag(base, by_team, closes, presence, nf_common.utc_dt(row["T_row"]))
    if lag.gap:
        return LAG_GAP_BASE, lag
    if variant == "I12" and not v5_has(row["event_id"]):
        return NO_V5_MARGIN_BASE, lag
    return FULL, lag


def fable_for_row(
    row: Mapping[str, Any],
    base_by_id: Mapping[str, Mapping[str, Any]],
    by_team: Mapping[tuple[int, str], Sequence[Mapping[str, Any]]],
    closes: Mapping[str, Close],
    presence: Mapping[str, str],
    v5: Mapping[str, Mapping[str, Any]],
    coefs: Mapping[str, Any],
    variant: str = "I12",
) -> dict[str, Any]:
    """The row-level Fable function: works on ANY pinned row (flat or main, dedup or not) at that row's own T_row, from
    that row's own stored base mu, with the pinned fallbacks."""
    status, lag = row_status(row, base_by_id, by_team, closes, presence, lambda e: e in v5, variant)
    if lag is None:
        return {
            "status": status, "fable_margin": None, "fable_total": None, "x_m": None, "x_t": None,
            "v5_raw_margin": None, "lag_admitted_ids": [],
        }  # fmt: skip
    raw = v5.get(row["event_id"])
    v5m = None if raw is None else float(raw["raw_margin"])
    margin, total = fable_projection(
        row["mu_margin"], row["mu_total"], lag.term.x_m, lag.term.x_t, v5m, coefs, status, variant
    )
    return {
        "status": status, "fable_margin": margin, "fable_total": total, "x_m": lag.term.x_m, "x_t": lag.term.x_t,
        "v5_raw_margin": v5m, "lag_admitted_ids": list(lag.admitted),
    }  # fmt: skip


def fable_row_copy(
    row: Mapping[str, Any],
    base_by_id: Mapping[str, Mapping[str, Any]],
    by_team: Mapping[tuple[int, str], Sequence[Mapping[str, Any]]],
    closes: Mapping[str, Close],
    presence: Mapping[str, str],
    v5: Mapping[str, Mapping[str, Any]],
    coefs: Mapping[str, Any],
    variant: str = "I12",
) -> dict[str, Any]:
    f = fable_for_row(row, base_by_id, by_team, closes, presence, v5, coefs, variant)
    out = {
        k: v
        for k, v in row.items()
        if k not in ("p_nopush_cal_close_anchored", "cal_in_fitted_range_cal_close_anchored")
    }
    out["base_p_nopush"] = row.get("p_nopush")
    out["fable_status"] = f["status"]
    for k in ("fable_margin", "fable_total", "x_m", "x_t", "v5_raw_margin", "lag_admitted_ids"):
        out[k] = f[k]
    if f["status"] == NO_BASE_PREDICTION:
        out["p_nopush"] = None
    else:
        out["p_nopush"] = pick_probability(
            row["market"], row["frame_selection"], row.get("line"), f["fable_margin"], f["fable_total"]
        )
    return out


def fable_rows(
    joined_flat: list[dict[str, Any]],
    base_by_id: Mapping[str, Mapping[str, Any]],
    by_team: Mapping[tuple[int, str], Sequence[Mapping[str, Any]]],
    closes: Mapping[str, Close],
    presence: Mapping[str, str],
    v5: Mapping[str, Mapping[str, Any]],
    coefs: Mapping[str, Any],
    variant: str = "I12",
) -> list[dict[str, Any]]:
    """The cohort: the dedup_first rows of the joined flat rows, each with p_nopush replaced by Fable's probability."""
    if not any("dedup_first" in r for r in joined_flat):
        nf_cmpread.attach_dedup(joined_flat)
    return [
        fable_row_copy(r, base_by_id, by_team, closes, presence, v5, coefs, variant)
        for r in joined_flat
        if r["dedup_first"]
    ]


# ================================================================================================ statistics
def cells_for(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """nf_cmpread.one_cell on the cohort: each market and pooled at provenance ALL, plus every provenance at market ALL."""
    cells: dict[str, Any] = {}
    jobs: list[tuple[str, str]] = [(m, "ALL") for m in (*nf_cmpread.MARKETS, "ALL")]
    jobs += [("ALL", p) for p in sorted({r["provenance_rule_label"] for r in rows})]
    for market, prov in jobs:
        crows = [
            r
            for r in rows
            if (market == "ALL" or r["market"] == market)
            and (prov == "ALL" or r["provenance_rule_label"] == prov)
        ]
        if not crows:
            continue
        key = f"flat|ALL_dedup|{market}|{prov}"
        try:
            cells[key] = nf_cmpread.one_cell(crows, "flat", "ALL_dedup", market, prov, False)[0]
        except Exception as exc:  # noqa: BLE001 - an error cell, never a lost read
            cells[key] = nf_cmpread.error_cell(
                crows, "flat", "ALL_dedup", market, prov, False, f"{type(exc).__name__}: {exc}"
            )
    return cells


def _wl(result: str) -> tuple[int, int]:
    return (1, 1) if result == "win" else ((0, 1) if result == "loss" else (0, 0))


def boot_winrate_diff(rows: Sequence[Mapping[str, Any]], thr: float) -> dict[str, Any]:
    """Fable W/(W+L) over its bets minus production W/(W+L), on the rows both can be scored (a prediction exists and it is
    not an opposite side with no executable price). 2000 resamples of whole games, a fresh default_rng(0), 5th and 95th
    percentiles over the resamples with both denominators > 0."""
    cl: list[str] = []
    pw: list[int] = []
    pd: list[int] = []
    fw: list[int] = []
    fd: list[int] = []
    for r in rows:
        d = nf_cmpread.decide(r, thr)
        if d["side"] in ("no_prediction", "opp_no_price"):
            continue
        a, b = _wl(r["result"])
        c, e = (0, 0) if d["side"] == "pass" else _wl(nf_cmpread.bet_result(r, d))
        cl.append(str(r["event_id"]))
        pw.append(a), pd.append(b), fw.append(c), fd.append(e)
    out: dict[str, Any] = {
        "rows": len(cl), "production_wl": [sum(pw), sum(pd) - sum(pw)], "fable_wl": [sum(fw), sum(fd) - sum(fw)],
        "point": None, "lo": None, "hi": None, "n_clusters": 0, "n_boot": nf_cmpread.N_BOOT, "seed": nf_cmpread.SEED,
    }  # fmt: skip
    if not cl or sum(pd) == 0 or sum(fd) == 0:
        return out
    out["point"] = sum(fw) / sum(fd) - sum(pw) / sum(pd)
    ids, inv = np.unique(np.asarray(cl), return_inverse=True)
    k = len(ids)
    out["n_clusters"] = int(k)
    if k < 2:
        return out
    cw, cd, pcw, pcd = (
        np.bincount(inv, weights=np.asarray(x, dtype=float), minlength=k) for x in (fw, fd, pw, pd)
    )
    rng = np.random.default_rng(nf_cmpread.SEED)
    idx = rng.integers(0, k, size=(nf_cmpread.N_BOOT, k))
    a_f, a_p, d_f, d_p = cw[idx].sum(axis=1), pcw[idx].sum(axis=1), cd[idx].sum(axis=1), pcd[idx].sum(axis=1)
    ok = (d_f > 0) & (d_p > 0)
    if not ok.any():
        return out
    diff = a_f[ok] / d_f[ok] - a_p[ok] / d_p[ok]
    out["lo"], out["hi"] = (float(x) for x in np.percentile(diff, [5.0, 95.0]))
    return out


def winrate_diffs(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for market in (*nf_cmpread.MARKETS, "ALL"):
        sub = [r for r in rows if market == "ALL" or r["market"] == market]
        out[market] = {thr_key(t): boot_winrate_diff(sub, t) for t in THRESHOLDS}
    return out


def paired_fable_minus_base(rows: Sequence[Mapping[str, Any]], thr: float) -> dict[str, Any]:
    """Descriptive: per-row flat return of Fable minus the base model's, same decision rule (0 for a pass), on the rows both
    can be scored."""
    cl: list[str] = []
    diffs: list[float] = []
    for r in rows:
        base = {**r, "p_nopush": r.get("base_p_nopush")}
        df, db = nf_cmpread.decide(r, thr), nf_cmpread.decide(base, thr)
        if {df["side"], db["side"]} & {"no_prediction", "opp_no_price"}:
            continue

        def ret(row: Mapping[str, Any], d: Mapping[str, Any]) -> float:
            if d["side"] not in ("same", "opp"):
                return 0.0
            return nf_cmpread.flat_return(nf_cmpread.bet_result(row, d), d["ask"])

        cl.append(str(r["event_id"]))
        diffs.append(ret(r, df) - ret(base, db))
    out: dict[str, Any] = {"pairs": len(diffs)}
    if diffs:
        out["mean_diff_pnl_per_pick"] = float(np.mean(diffs))
        out["ci90_by_game"] = nf_cmpread.boot_ratio(cl, diffs, [1.0] * len(diffs))
    return out


def fable_minus_base(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {thr_key(t): paired_fable_minus_base(rows, t) for t in THRESHOLDS}


def _component(ci: Sequence[float] | None) -> str:
    if ci is None or ci[0] is None or ci[1] is None:
        return NOT_EVALUATED
    return "better" if ci[0] > 0 else ("worse" if ci[1] < 0 else "not distinguishable")


def kill_rule(
    headline_paired_ci: Sequence[float] | None, margin_gain_ci: Sequence[float] | None
) -> dict[str, Any]:
    """BEATS PRODUCTION only when both lower bounds are > 0; otherwise NOT SHOWN BETTER; a missing interval is NOT EVALUATED."""
    comps = {"paired_pnl_thr0": _component(headline_paired_ci), "margin_mae_gain": _component(margin_gain_ci)}
    if NOT_EVALUATED in comps.values():
        label = NOT_EVALUATED
    elif comps["paired_pnl_thr0"] == "better" and comps["margin_mae_gain"] == "better":
        label = BEATS
    else:
        label = NOT_SHOWN
    return {
        "label": label, "components": comps,
        "paired_pnl_ci90": None if headline_paired_ci is None else list(headline_paired_ci),
        "margin_gain_ci90": None if margin_gain_ci is None else list(margin_gain_ci),
    }  # fmt: skip


def confirmation(test_blocks: Mapping[str, Any]) -> dict[str, Any]:
    """I12M and I1T are each CONFIRMED when the lower bound of their paired MAE gain against base is > 0."""
    out: dict[str, Any] = {}
    for arm in ("I12M", "I1T"):
        b = test_blocks.get(arm)
        if not b or not b.get("ci90_by_game"):
            out[arm] = {"label": NOT_EVALUATED, "point": None, "ci90_by_game": None}
            continue
        out[arm] = {
            "label": "CONFIRMED" if b["ci90_by_game"][0] > 0 else "NOT CONFIRMED",
            "point": b["point"], "ci90_by_game": b["ci90_by_game"], "n": b["n"],
        }  # fmt: skip
    return out


# ================================================================================================ production's logged projections
PROJ_PATHS: tuple[tuple[str, str], ...] = (
    ("model_input_snapshot.inference_inputs.mu_home", "mu_home"),
    ("model_input_snapshot.inference_inputs.mu_away", "mu_away"),
    ("features.calibrated_margin_home", "calibrated_margin_home"),
    ("features.calibrated_total", "calibrated_total"),
    ("features.projected_margin_home", "projected_margin_home"),
    ("features.projected_total", "projected_total"),
)
_PROJ_PATH_SET = {p for p, _ in PROJ_PATHS}
_JSON_EXTRACT = re.compile(r"json_extract\(\s*([a-z_]+)\s*,\s*'\$\.([a-z0-9_.]+)'\s*\)")


def projection_sql() -> str:
    sel = ", ".join(f"json_extract(feature_payload_json, '$.{p}') AS {a}" for p, a in PROJ_PATHS)
    return (
        f"SELECT ledger_tier, pick_id, model_id, created_at_utc, {sel} FROM ledger_records "
        f"WHERE sport = 'ncaaf' AND event_start_utc >= '{LEDGER_FIRST_DAY}' ORDER BY ledger_tier, pick_id"
    )


def assert_projection_sql_outcome_free(sql: str) -> None:
    """Every banned outcome word of the compare stage, any json path outside this module's whitelist, and any bare payload
    column are refused."""
    low = sql.lower()
    for word in nf_compare.BANNED_SQL_WORDS:
        if word in low:
            raise nf_compare.OutcomeSelectError(f"projection SQL mentions banned outcome name {word!r}")
    for col, path in _JSON_EXTRACT.findall(low):
        if col != "feature_payload_json" or path not in _PROJ_PATH_SET:
            raise nf_compare.OutcomeSelectError(
                f"projection SQL reads payload path {col}.{path!r} outside the whitelist"
            )
    if "payload_json" in _JSON_EXTRACT.sub("", low):
        raise nf_compare.OutcomeSelectError(
            "projection SQL mentions a payload column outside a whitelisted json_extract"
        )
    if low.count("$.") != len(_JSON_EXTRACT.findall(low)):
        raise nf_compare.OutcomeSelectError(
            "projection SQL has a JSON path outside json_extract(column, '$.path')"
        )


def _f(v: Any) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def served_from_values(vals: Mapping[str, Any]) -> tuple[float | None, float | None, str]:
    """The I-3 field map. inference_inputs mu_home - mu_away and mu_home + mu_away where present, else the v5.1
    calibrated fields, else the v7.1 projected fields; v6.2 and v7 log none. Ledger orientation."""
    mh, ma = _f(vals.get("mu_home")), _f(vals.get("mu_away"))
    if mh is not None and ma is not None:
        return mh - ma, mh + ma, "inference_inputs"
    cm, ct = _f(vals.get("calibrated_margin_home")), _f(vals.get("calibrated_total"))
    if cm is not None and ct is not None:
        return cm, ct, "calibrated"
    pm, pt = _f(vals.get("projected_margin_home")), _f(vals.get("projected_total"))
    if pm is not None and pt is not None:
        return pm, pt, "projected"
    return None, None, "none"


def read_projection_rows(db: Path, keys: set[str]) -> tuple[list[dict[str, Any]], int]:
    sql = projection_sql()
    assert_projection_sql_outcome_free(sql)
    con = nf_compare.connect_ledger_outcome_free(db)
    try:
        cur = con.execute(sql)
        names = [d[0] for d in cur.description]
        raw = [dict(zip(names, rec, strict=True)) for rec in cur.fetchall()]
    finally:
        con.close()
    out: list[dict[str, Any]] = []
    unparseable = 0
    for r in raw:
        key = f"{r['ledger_tier']}|{r['pick_id']}"
        if key not in keys:
            continue
        row: dict[str, Any] = {
            "key": key, "ledger_tier": r["ledger_tier"], "model_id": r["model_id"], "created_at_utc": r["created_at_utc"],
        }  # fmt: skip
        for _, alias in PROJ_PATHS:
            v = _f(r[alias])
            if r[alias] is not None and v is None:
                unparseable += 1
            row[alias] = v
        m, t, src = served_from_values(row)
        row.update({"served_margin_ledger_orientation": m, "served_total": t, "served_source": src})
        out.append(row)
    return sorted(out, key=lambda x: x["key"]), unparseable


def write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "".join(json.dumps(nf_common.clean(dict(r)), sort_keys=True) + "\n" for r in rows)
    path.write_text(body, encoding="utf-8", newline="\n")


def load_production_projections(path: Path = PROJECTIONS) -> dict[str, dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {r["key"]: r for r in rows}


def production_served(proj: Mapping[str, Any] | None, row: Mapping[str, Any]) -> tuple[float, float] | None:
    """Production's served (margin, total) in the frame's home orientation, or None when the row logged no projection."""
    if (
        proj is None
        or proj.get("served_margin_ledger_orientation") is None
        or proj.get("served_total") is None
    ):
        return None
    m = float(proj["served_margin_ledger_orientation"])
    return (-m if row.get("orientation") == "reversed" else m), float(proj["served_total"])


def as_logged_accuracy(
    pinned_rows: Sequence[Mapping[str, Any]],
    game_ids: Iterable[str],
    projections: Mapping[str, Mapping[str, Any]],
    outcomes: Mapping[str, tuple[float, float]],
    base_by_id: Mapping[str, Mapping[str, Any]],
    by_team: Mapping[tuple[int, str], Sequence[Mapping[str, Any]]],
    closes: Mapping[str, Close],
    presence: Mapping[str, str],
    v5: Mapping[str, Mapping[str, Any]],
    coefs: Mapping[str, Any],
    tiers: Sequence[str],
) -> dict[str, Any]:
    """Margin and total MAE of production's logged projection against Fable, game by game. Per game the projection comes from
    the earliest (created_at_utc, key) of ANY pinned row of ``tiers`` that logged one (not only the dedup rows); Fable is
    computed at that same row's T_row from its own base mu. A game with no logged projection, no final score or no Fable
    prediction is excluded and counted, never filled."""
    cand: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in pinned_rows:
        if r["ledger_tier"] in tiers and production_served(projections.get(r["key"]), r) is not None:
            cand[str(r["event_id"])].append(r)
    gmeta: list[tuple[tuple[str, str, str], str]] = []
    excluded = Counter()
    ids = sorted(set(map(str, game_ids)))
    per_game: list[dict[str, Any]] = []
    for eid in ids:
        base = base_by_id.get(eid)
        if eid not in outcomes:
            excluded["not_final"] += 1
            continue
        if eid not in cand:
            excluded["no_logged_projection"] += 1
            continue
        row = min(cand[eid], key=lambda r: (r["created_at_utc"], r["key"]))
        f = fable_for_row(row, base_by_id, by_team, closes, presence, v5, coefs)
        if f["status"] == NO_BASE_PREDICTION or base is None:
            excluded["no_fable_prediction"] += 1
            continue
        served = production_served(projections.get(row["key"]), row)
        assert served is not None
        y_m, y_t = outcomes[eid]
        per_game.append(
            {
                "event_id": eid, "et_date": base["et_date"], "kickoff_utc": base["kickoff_utc"], "status": f["status"],
                "prod_margin": served[0], "prod_total": served[1], "fable_margin": f["fable_margin"],
                "fable_total": f["fable_total"], "y_margin": float(y_m), "y_total": float(y_t), "row_key": row["key"],
                "row_model": row["model_id"],
            }
        )  # fmt: skip
    per_game = list(nf_fable.chronological_rows(per_game))
    del gmeta
    out: dict[str, Any] = {
        "tiers": list(tiers),
        "n_games_requested": len(ids),
        "excluded": dict(sorted(excluded.items())),
    }
    out["n"] = len(per_game)
    out["by_status"] = dict(sorted(Counter(g["status"] for g in per_game).items()))
    out["by_source_model"] = dict(sorted(Counter(g["row_model"] for g in per_game).items()))
    if not per_game:
        return out
    for name, y, p, f_ in (
        ("margin", "y_margin", "prod_margin", "fable_margin"),
        ("total", "y_total", "prod_total", "fable_total"),
    ):
        gains = [abs(g[y] - g[p]) - abs(g[y] - g[f_]) for g in per_game]
        lo, hi = nf_fable.boot_by_game(gains)
        out[name] = {
            "production_mae": float(np.mean([abs(g[y] - g[p]) for g in per_game])),
            "fable_mae": float(np.mean([abs(g[y] - g[f_]) for g in per_game])),
            "gain_point": float(np.mean(gains)), "gain_ci90_by_game": [lo, hi],
        }  # fmt: skip
    return out


# ================================================================================================ all-games accuracy
def _game_results(r: Mapping[str, Any], cm: float | None, ct: float | None) -> tuple[int | None, int | None]:
    """secondary_record's per-game spread and total result at a close (win 1, loss -1, push 0, no bet None)."""
    s = t = None
    if cm is not None and r["proj_margin"] != cm:
        home = r["proj_margin"] > cm
        s = 0 if r["margin"] == cm else (1 if (r["margin"] > cm) == home else -1)
    if ct is not None and r["proj_total"] != ct:
        over = r["proj_total"] > ct
        t = 0 if r["total"] == ct else (1 if (r["total"] > ct) == over else -1)
    return s, t


def all_games_2026(
    base_rows: Sequence[Mapping[str, Any]],
    outcomes: Mapping[str, tuple[float, float]],
    closes: Mapping[str, Close],
    presence: Mapping[str, str],
    v5: Mapping[str, Mapping[str, Any]],
    coefs: Mapping[str, Any],
    unlock: object | None,
    *,
    season: int = READ_SEASON,
    v52: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """The accuracy block over every final game: the 2026 confirmation of I12M and I1T against base (gap games excluded and
    counted), per-arm accuracy (base, Fable with base on gap games, optionally the v5.2 reconstruction), the ESPN close as a
    reference, the tripwire and the 50 cent plain record. The rehearsal calls it with season 2024 and no unlock."""
    guard_2026([season], unlock)
    tok = _tok(unlock)
    res: dict[str, Any] = {"season": season, "errors": {}}
    games = nf_fable.compute_games(base_rows, outcomes, closes, v5, coefs, season=season)
    if not games:
        raise ValueError(f"no scored games for season {season}")
    final_rows = [
        r
        for r in nf_fable.chronological_rows(base_rows)
        if r["season"] == season and r["event_id"] in outcomes
    ]
    by_team = team_index(final_rows)
    by_id = {r["event_id"]: r for r in final_rows}
    gap_ids = {
        g.event_id
        for g in games
        if row_lag(by_id[g.event_id], by_team, closes, presence, nf_frame.decision_time(g.et_date)).gap
    }
    kept = [g for g in games if g.event_id not in gap_ids]
    res.update({"n_games": len(games), "n_gap_excluded": len(gap_ids), "n_with_v5": sum(1 for g in games if g.p_i2m is not None),
                "n_lined_margin": sum(1 for g in games if g.close_m is not None),
                "n_lined_total": sum(1 for g in games if g.close_t is not None)})  # fmt: skip

    def tests(gs: Sequence[nf_fable.GameRow]) -> dict[str, Any]:
        pairs = nf_fable.gains_for(gs)
        blocks: dict[str, Any] = {}
        for a in nf_fable.ARMS:
            try:
                blocks[a] = nf_fable._test_block(a, pairs[a], len(gs))
            except Exception as exc:  # noqa: BLE001
                res["errors"][f"test_{a}"] = f"{type(exc).__name__}: {exc}"
        return blocks

    res["tests"] = tests(kept)
    res["tests_pre_exclusion"] = tests(games)
    res["confirmation"] = confirmation(res["tests"])

    def block(name: str, fn: Callable[[], Any]) -> None:
        try:
            res[name] = fn()
        except Exception as exc:  # noqa: BLE001 - a descriptive block never loses the confirmation
            res["errors"][name] = f"{type(exc).__name__}: {exc}"

    def arm_rows() -> dict[str, list[dict[str, Any]]]:
        arms: dict[str, list[dict[str, Any]]] = {"base": [], "fable": []}
        for g in games:
            lined = g.close_m is not None
            arms["base"].append(nf_fable._eval_row(g, g.mu_m, g.mu_t, lined))
            if g.event_id in gap_ids:
                arms["fable"].append(nf_fable._eval_row(g, g.mu_m, g.mu_t, lined))
            else:
                pm = g.p_i12m if g.p_i12m is not None else g.mu_m
                arms["fable"].append(nf_fable._eval_row(g, pm, g.p_i1t, lined))
        if v52:
            arms["v52_reconstruction"] = [dict(r) for r in v52]
        return arms

    arms = arm_rows()
    block("accuracy", lambda: {k: nf_eval.score_rows(v, token=tok) for k, v in arms.items()})
    cm_map = {g.event_id: g.close_m for g in games}
    ct_map = {g.event_id: g.close_t for g in games}

    def close_reference() -> dict[str, Any]:
        lm = [g for g in games if g.close_m is not None]
        lt = [g for g in games if g.close_t is not None]
        fab = {r["event_id"]: r for r in arms["fable"]}
        return {
            "n_margin": len(lm),
            "close_margin_mae": float(np.mean([abs(g.margin - g.close_m) for g in lm])) if lm else None,
            "base_margin_mae_same_games": float(np.mean([abs(g.margin - g.mu_m) for g in lm])) if lm else None,
            "fable_margin_mae_same_games": float(np.mean([abs(g.margin - fab[g.event_id]["proj_margin"]) for g in lm])) if lm else None,
            "n_total": len(lt),
            "close_total_mae": float(np.mean([abs(g.total - g.close_t) for g in lt])) if lt else None,
            "base_total_mae_same_games": float(np.mean([abs(g.total - g.mu_t) for g in lt])) if lt else None,
            "fable_total_mae_same_games": float(np.mean([abs(g.total - fab[g.event_id]["proj_total"]) for g in lt])) if lt else None,
        }  # fmt: skip

    block("close_reference", close_reference)

    def tripwire() -> dict[str, Any]:
        lined = [r for r in arms["fable"] if cm_map.get(r["event_id"]) is not None]
        if not lined:
            return {"n": 0, "leak_suspect": False}
        a = float(np.mean([abs(r["margin"] - r["proj_margin"]) for r in lined]))
        c = float(np.mean([abs(r["margin"] - cm_map[r["event_id"]]) for r in lined]))
        return {"n": len(lined), "fable_margin_mae": a, "close_margin_mae": c, "leak_suspect": a < c}

    block("tripwire", lambda: tripwire())
    block("secondary_record", lambda: nf_fable.secondary_record(arms, cm_map, ct_map))
    res["gap_event_ids_count"] = len(gap_ids)
    return res


def _pair_records(
    arm_a: Sequence[Mapping[str, Any]],
    arm_b: Sequence[Mapping[str, Any]],
    cm: Mapping[str, float | None],
    ct: Mapping[str, float | None],
) -> dict[str, Any]:
    """Per-game plain-record difference arm_a - arm_b at the 50 cent convention on the common games, 90% by game."""
    by_b = {r["event_id"]: r for r in arm_b}
    out: dict[str, Any] = {}
    for name, idx in (("spread", 0), ("total", 1)):
        diffs: list[tuple[tuple[str, str, str], float]] = []
        for r in arm_a:
            o = by_b.get(r["event_id"])
            if o is None:
                continue
            ra = _game_results(r, cm.get(r["event_id"]), ct.get(r["event_id"]))[idx]
            rb = _game_results(o, cm.get(r["event_id"]), ct.get(r["event_id"]))[idx]
            diffs.append(((r["et_date"], r["event_id"], r["event_id"]), float((ra or 0) - (rb or 0))))
        diffs.sort(key=lambda x: x[0])
        vals = [v for _, v in diffs]
        if vals:
            lo, hi = nf_fable.boot_by_game(vals)
            out[name] = {
                "n": len(vals),
                "mean_diff_units_per_game": float(np.mean(vals)),
                "ci90_by_game": [lo, hi],
            }
    return out


def descriptive_comparison(
    preds: Sequence[Mapping[str, Any]],
    frame: Any,
    season: int,
    base_rows: Sequence[Mapping[str, Any]],
    outcomes: Mapping[str, tuple[float, float]],
    closes: Mapping[str, Close],
    v5: Mapping[str, Mapping[str, Any]],
    coefs: Mapping[str, Any],
    unlock: object | None,
    *,
    committed_secondary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The labelled reconstruction comparison of ``season`` (2025 in the read, 2024 in the rehearsal): the v5.2 walk-forward
    reconstruction against the Fable I12 arm (I12M margin, I1T total) and base at an assumed 50 cent price, restricted to the
    common game set; plus, on the unrestricted I12 and base arms, the equality with the committed l0u record."""
    guard_2026([season], unlock)
    games = nf_fable.compute_games(base_rows, outcomes, closes, v5, coefs, season=season)
    arms_all = nf_fable._arm_rows(games)
    v52 = v52_rows(preds, frame, season, unlock)
    cm = {g.event_id: g.close_m for g in games}
    ct = {g.event_id: g.close_t for g in games}
    out: dict[str, Any] = {
        "label": "RECONSTRUCTION, not as logged: v5.2 walk-forward linear maps fitted on replay seasons before "
        f"{season}; assumed 50 cent price; no executable prices exist for {season}",
        "season": season, "n_v52_rows": len(v52),
        "unrestricted_secondary_record": nf_fable.secondary_record({"base": arms_all["base"], "I12": arms_all["I12"]}, cm, ct),
    }  # fmt: skip
    common = (
        {r["event_id"] for r in v52}
        & {r["event_id"] for r in arms_all["I12"]}
        & {r["event_id"] for r in arms_all["base"]}
    )
    restricted = {
        "base": [r for r in arms_all["base"] if r["event_id"] in common],
        "I12": [r for r in arms_all["I12"] if r["event_id"] in common],
        "v52_reconstruction": [r for r in v52 if r["event_id"] in common],
    }
    out["common_games"] = len(common)
    out["common_games_with_spread_close"] = sum(1 for e in common if cm.get(e) is not None)
    out["restricted_secondary_record"] = nf_fable.secondary_record(restricted, cm, ct)
    out["paired_record_I12_minus_v52"] = _pair_records(
        restricted["I12"], restricted["v52_reconstruction"], cm, ct
    )
    out["paired_record_I12_minus_base"] = _pair_records(restricted["I12"], restricted["base"], cm, ct)
    if committed_secondary is not None:
        mine = out["unrestricted_secondary_record"]["I12"]
        out["equals_committed_l0u"] = {
            "spread": {k: [mine["spread"][k], committed_secondary["I12"]["spread"][k]] for k in ("wins", "losses", "pushes")},
            "total": {k: [mine["total"][k], committed_secondary["I12"]["total"][k]] for k in ("wins", "losses", "pushes")},
        }  # fmt: skip
        out["equals_committed_l0u"]["equal"] = all(
            a == b for part in ("spread", "total") for a, b in out["equals_committed_l0u"][part].values()
        )
    return out


# ================================================================================================ game by game
TKEYS = {0.0: "t0", 0.035: "t3_5", 0.05: "t5"}
GBG_COLUMNS: tuple[str, ...] = (
    "et_date", "kickoff_utc", "event_id", "home", "away", "market", "line", "provenance", "ask_opp_cents",
    "prod_model", "prod_selection", "prod_prob_pct", "prod_ask_cents", "prod_result", "prod_pnl_flat_u", "prod_pnl_as_logged_u",
    "base_side_t0", "base_prob_pct", "base_pnl_t0_u",
    "fable_status", "fable_margin", "fable_total", "x_m", "x_t", "v5_raw_margin", "fable_prob_pct",
    *(f"{c}_{k}" for k in TKEYS.values() for c in ("fable_side", "fable_selection", "fable_ask_cents", "fable_result", "fable_pnl_u", "flag")),
)  # fmt: skip


def row_et(r: Mapping[str, Any]) -> str:
    """The ET date of a pinned row: the frame's for a mapped row, else the one derived from the ledger kickoff."""
    return r.get("et_date_frame") or nf_common.et_date(r["event_start_utc"])


def _pct(p: float | None) -> float | None:
    return None if p is None else round(100.0 * float(p), 4)


def _cents(a: float | None) -> float | None:
    return None if a is None else round(100.0 * float(a), 4)


def _opp_selection(row: Mapping[str, Any]) -> str | None:
    return (row.get("snapshot") or {}).get("opp_selection")


def game_by_game(
    fable_rows_: Sequence[Mapping[str, Any]],
    schedule: Mapping[str, Mapping[str, Any]],
    thresholds: Sequence[float] = THRESHOLDS,
) -> list[dict[str, Any]]:
    """One dict per cohort dedup row: production and Fable side by side. Fable results: same uses the production result, opp
    uses the complement, opp_no_price shows the complement result with no PnL (no executable opposite price)."""
    out: list[dict[str, Any]] = []
    for r in sorted(
        fable_rows_,
        key=lambda x: (row_et(x), x["event_start_utc"], x["event_id"], x["market"], x["key"]),
    ):
        facts = schedule.get(str(r["event_id"])) or {}
        snap = r.get("snapshot") or {}
        base = {**r, "p_nopush": r.get("base_p_nopush")}
        db = nf_cmpread.decide(base, 0.0)
        base_pnl = None
        if db["side"] in ("same", "opp"):
            base_pnl = nf_cmpread.flat_return(nf_cmpread.bet_result(base, db), db["ask"])
        elif db["side"] == "pass":
            base_pnl = 0.0
        p = r.get("p_nopush")
        g: dict[str, Any] = {
            "et_date": row_et(r), "kickoff_utc": r["event_start_utc"], "event_id": r["event_id"],
            "home": facts.get("home_name"), "away": facts.get("away_name"), "market": r["market"], "line": r.get("line"),
            "provenance": r["provenance_rule_label"],
            "ask_opp_cents": _cents(snap.get("ask_opp")) if snap.get("opp_eligible") else None,
            "prod_model": r["model_id"], "prod_selection": r.get("frame_selection") or r["selection"], "prod_prob_pct": _pct(r.get("logged_model_probability")),
            "prod_ask_cents": _cents(r["ask"]), "prod_result": r["result"],
            "prod_pnl_flat_u": nf_cmpread.flat_return(r["result"], r["ask"]), "prod_pnl_as_logged_u": r["pnl_units"],
            "base_side_t0": db["side"], "base_prob_pct": _pct(r.get("base_p_nopush")), "base_pnl_t0_u": base_pnl,
            "fable_status": r["fable_status"], "fable_margin": r["fable_margin"], "fable_total": r["fable_total"],
            "x_m": r["x_m"], "x_t": r["x_t"], "v5_raw_margin": r["v5_raw_margin"], "fable_prob_pct": _pct(p),
        }  # fmt: skip
        for thr in thresholds:
            k = TKEYS[thr]
            d = nf_cmpread.decide(r, thr)
            side = d["side"]
            sel = res = pnl = ask = None
            if side == "same":
                sel, res, ask = r["frame_selection"], r["result"], d["ask"]
            elif side == "opp":
                sel, res, ask = _opp_selection(r), nf_cmpread.complement(r["result"]), d["ask"]
            elif side == "opp_no_price":
                sel, res = _opp_selection(r), nf_cmpread.complement(r["result"])
            if side in ("same", "opp"):
                pnl = nf_cmpread.flat_return(res, ask)
            elif side == "pass":
                pnl = 0.0
            g[f"fable_side_{k}"] = side
            g[f"fable_selection_{k}"] = sel
            g[f"fable_ask_cents_{k}"] = _cents(ask)
            g[f"fable_result_{k}"] = res
            g[f"fable_pnl_u_{k}"] = pnl
            g[f"flag_{k}"] = SIDE_FLAG[side]
        out.append(g)
    return out


def _tally(results: Iterable[str | None]) -> dict[str, int]:
    res = [r for r in results if r is not None]
    return {"W": res.count("win"), "L": res.count("loss"), "P": res.count("push")}


def _flag_stats(sub: Sequence[Mapping[str, Any]], k: str, flag: str) -> dict[str, Any]:
    prod = _tally(g["prod_result"] for g in sub)
    pnl_p = float(sum(g["prod_pnl_flat_u"] for g in sub))
    out: dict[str, Any] = {
        "rows": len(sub), "production": {**prod, "win_rate": (prod["W"] / (prod["W"] + prod["L"])) if prod["W"] + prod["L"] else None,
                                         "pnl_u": pnl_p, "roi": (pnl_p / len(sub)) if sub else None},
    }  # fmt: skip
    if flag in ("AGREE", "OPPOSITE_PRICED", "OPPOSITE_NO_PRICE"):
        f = _tally(g[f"fable_result_{k}"] for g in sub)
        out["fable"] = {**f, "win_rate": (f["W"] / (f["W"] + f["L"])) if f["W"] + f["L"] else None}
        if flag == "OPPOSITE_NO_PRICE":
            out["fable"]["note"] = "no executable opposite price: record only, no PnL"
        else:
            pnl_f = float(sum(g[f"fable_pnl_u_{k}"] for g in sub))
            out["fable"]["pnl_u"] = pnl_f
            out["fable"]["roi"] = (pnl_f / len(sub)) if sub else None
    elif flag == "FABLE_PASS":
        out["fable"] = {"note": "Fable passes: no bet"}
    return out


def disagreement_breakdown(gbg: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Per threshold, per scope (pooled and per market), per flag: the row count, production's record and PnL on those rows and
    Fable's."""
    out: dict[str, Any] = {}
    for thr, k in TKEYS.items():
        per: dict[str, Any] = {}
        for scope in ("ALL", *nf_cmpread.MARKETS):
            rows = [g for g in gbg if scope == "ALL" or g["market"] == scope]
            for flag in FLAGS:
                per[f"{scope}|{flag}"] = _flag_stats([g for g in rows if g[f"flag_{k}"] == flag], k, flag)
        out[thr_key(thr)] = per
    return out


# ================================================================================================ consistency checks
def _eq(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return a is b
    return bool(abs(float(a) - float(b)) <= 1e-9)


def consistency_checks(res: Mapping[str, Any]) -> dict[str, Any]:
    """Every number the committed 261128 / l0u reads already published, reproduced or the mismatch printed. Only the named key
    paths of those files are accessed. Each check is {equal, ours, committed}."""
    out: dict[str, Any] = {}
    committed = read_json(RESULT_261128)["cells"][HEADLINE_CELL]
    ours = res["cells_base"][HEADLINE_CELL]

    def cmp_block(name: str, mine: Mapping[str, Any], theirs: Mapping[str, Any], keys: Sequence[str]) -> None:
        a = {k: mine.get(k) for k in keys}
        b = {k: theirs.get(k) for k in keys}
        out[name] = {"equal": all(_eq(a[k], b[k]) for k in keys), "ours": a, "committed": b}

    cmp_block(
        "production_flat_1u_at_logged_ask", ours["production"]["flat_1u_at_logged_ask"],
        committed["production"]["flat_1u_at_logged_ask"], ("bets", "W", "L", "P", "pnl"),
    )  # fmt: skip
    cmp_block(
        "base_model_thr0",
        ours["new_model"]["0.000"],
        committed["new_model"]["0.000"],
        ("bets", "W", "L", "P", "pnl"),
    )
    a, b = ours["new_model"]["0.000"]["decisions"], committed["new_model"]["0.000"]["decisions"]
    out["base_model_decisions_thr0"] = {"equal": a == b, "ours": a, "committed": b}
    pa, pb = ours["paired_new_minus_production"]["0.000"], committed["paired_new_minus_production"]["0.000"]
    out["base_paired_thr0"] = {
        "equal": pa["pairs"] == pb["pairs"] and _eq(pa["mean_diff_pnl_per_pick"], pb["mean_diff_pnl_per_pick"])
        and _eq(pa["ci90_by_game"]["lo"], pb["ci90_by_game"]["lo"]) and _eq(pa["ci90_by_game"]["hi"], pb["ci90_by_game"]["hi"]),
        "ours": [pa["pairs"], pa["mean_diff_pnl_per_pick"], pa["ci90_by_game"]["lo"], pa["ci90_by_game"]["hi"]],
        "committed": [pb["pairs"], pb["mean_diff_pnl_per_pick"], pb["ci90_by_game"]["lo"], pb["ci90_by_game"]["hi"]],
    }  # fmt: skip
    if res.get("all_games") and res["all_games"].get("accuracy"):
        c26 = read_json(RESULT_261128)["accuracy"]["2026"]["metrics"]["new"]["all"]
        m26 = res["all_games"]["accuracy"]["base"]["all"]
        cmp_block("base_accuracy_2026_all_games", m26, c26, ("n", "margin_mae", "total_mae"))
    d25 = res.get("descriptive_2025") or {}
    if d25.get("equals_committed_l0u"):
        e = d25["equals_committed_l0u"]
        out["fable_2025_i12_50c_record"] = {
            "equal": bool(e["equal"]),
            "ours": {k: e[k] for k in ("spread", "total")},
            "committed": "result_fable_261129.json secondary_record",
        }
    return out


# ================================================================================================ the blocks
@dataclass
class Ctx:
    """Everything the blocks need that comes from ungated, outcome-free loads."""

    pick_rows: list[dict[str, Any]]
    base_rows: list[dict[str, Any]]
    base_rows_2025: list[dict[str, Any]]
    pred_rows: list[dict[str, Any]]
    frame: Any
    final_2026: set[str]
    presence: dict[str, str]
    v5_ids: set[str]
    projections: dict[str, dict[str, Any]]
    schedule: dict[str, dict[str, Any]]
    coefs: dict[str, Any]
    ledger_db: Path
    csv_path: Path = CSV_PATH
    base_by_id: dict[str, dict[str, Any]] = field(default_factory=dict)
    by_team: dict[tuple[int, str], list[Mapping[str, Any]]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.base_by_id = {r["event_id"]: r for r in self.base_rows}
        self.by_team = team_index(r for r in self.base_rows if r["event_id"] in self.final_2026)


class GatedLoaders:
    """The read's loaders: every call goes through a gated function bound to the Fable26Unlock."""

    def __init__(self, unlock: object | None) -> None:
        self.unlock = unlock

    def ledger_outcomes(self, db: Path, keys: Sequence[str]) -> dict[str, dict[str, Any]]:
        return load_ledger_outcomes_2026(db, keys, self.unlock)

    def closes(self, base_rows: Sequence[Mapping[str, Any]]) -> tuple[dict[str, Close], dict]:
        return load_closes_2026(base_rows, self.unlock)

    def v5(self) -> tuple[dict[str, dict[str, Any]], int]:
        return load_v5_raw_2026(self.unlock)

    def outcomes(self, frame: Any, ids: Iterable[str], season: int) -> dict[str, tuple[int, int]]:
        return load_outcomes_2026(frame, ids, self.unlock, season=season)

    def inputs_2025(self, frame: Any, ids: Iterable[str]) -> dict[str, Any]:
        return load_2025_inputs(frame, ids, self.unlock)

    def v52(self, preds: Sequence[Mapping[str, Any]], frame: Any, season: int) -> list[dict[str, Any]]:
        return v52_rows(preds, frame, season, self.unlock)


def run_blocks(
    ctx: Ctx,
    loaders: Any,
    checkpoint: Callable[[dict[str, Any]], None],
    *,
    label: str = "READ",
    skip: Sequence[str] = (),
    result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Blocks B1 to B10 in order, each in its own try: a failure is recorded in ``errors[block]``, the remaining blocks still
    run, ``checkpoint`` is called after EVERY block and nothing is retried. The rehearsal calls this with synthetic loaders and
    skips the blocks that need real sealed seasons (B7, B9, B10)."""
    res: dict[str, Any] = result if result is not None else {}
    res.update({"season_set": SEASON_SET, "label": label, "errors": res.get("errors", {}), "blocks_done": []})
    res.setdefault("seasons_read", [])
    st: dict[str, Any] = {}
    seasons: set[int] = set()

    def block(name: str, fn: Callable[[], None]) -> None:
        if name in skip:
            return
        try:
            fn()
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as exc:  # noqa: BLE001 - MemoryError included; recorded, never retried
            res["errors"][name] = f"{type(exc).__name__}: {exc}"
        res["blocks_done"].append(name)
        res["seasons_read"] = sorted(seasons)
        checkpoint(res)

    def need(*keys: str) -> None:
        missing = [k for k in keys if k not in st]
        if missing:
            raise RuntimeError(f"an earlier block failed: missing {missing}")

    def b1() -> None:  # ledger outcomes and join (flat keys), dedup
        flat = [r for r in ctx.pick_rows if r["ledger_tier"] == "flat"]
        outcomes = loaders.ledger_outcomes(ctx.ledger_db, [r["key"] for r in flat])
        seasons.add(READ_SEASON)
        joined, audit = nf_cmpread.join_outcomes(flat, outcomes)
        nf_cmpread.attach_dedup(joined)
        st["joined"] = joined
        dedup = [r for r in joined if r["dedup_first"]]
        res["join_audit"] = audit
        res["cohort"] = {
            "pinned_flat_rows": len(flat), "joined_rows": len(joined), "dedup_rows": len(dedup),
            "by_market": dict(sorted(Counter(r["market"] for r in dedup).items())),
            "by_provenance": dict(sorted(Counter(r["provenance_rule_label"] for r in dedup).items())),
            "opp_eligible": sum(1 for r in dedup if (r.get("snapshot") or {}).get("opp_eligible")),
            "date_range": [min(row_et(r) for r in dedup), max(row_et(r) for r in dedup)] if dedup else None,
            "by_model": dict(sorted(Counter(r["model_id"] for r in dedup).items())),
        }  # fmt: skip

    def b2() -> None:  # gated 2026 inputs
        closes, audit = loaders.closes(ctx.base_rows)
        v5, skipped = loaders.v5()
        outcomes = loaders.outcomes(ctx.frame, [r["event_id"] for r in ctx.base_rows], READ_SEASON)
        st.update(closes=closes, v5=v5, outcomes=outcomes)
        res["load_counts"] = {
            "base_rows_2026": len(ctx.base_rows), "final_games_with_outcomes": len(outcomes), "closes_2026": len(closes),
            "v5_rows_2026": len(v5), "v5_skipped_non_finite": skipped, "closes_audit": audit,
        }  # fmt: skip

    def b3() -> None:  # the pinned model and the I1 sensitivity rows
        need("joined", "closes", "v5")
        args = (ctx.base_by_id, ctx.by_team, st["closes"], ctx.presence, st["v5"], ctx.coefs)
        st["fable"] = fable_rows(st["joined"], *args)
        st["i1"] = fable_rows(st["joined"], *args, variant="I1")
        counts = Counter(r["fable_status"] for r in st["fable"])
        res["fallback_counts"] = {s: counts.get(s, 0) for s in STATUSES}
        res["fallback_codes"] = {
            NO_CALL_LAG: counts.get(LAG_GAP_BASE, 0), NO_CALL_V5: counts.get(NO_V5_MARGIN_BASE, 0),
            NO_BASE: counts.get(NO_BASE_PREDICTION, 0), "full_inputs": counts.get(FULL, 0),
        }  # fmt: skip

    def b4() -> None:  # headline cells, paired and win-rate-difference intervals
        need("joined", "fable", "i1")
        st["dedup_base"] = [r for r in st["joined"] if r["dedup_first"]]
        res["cells_base"] = cells_for(st["dedup_base"])
        res["cells_fable"] = cells_for(st["fable"])
        res["winrate_diff"] = winrate_diffs(st["fable"])
        res["fable_minus_base"] = fable_minus_base(st["fable"])
        res["tripwire_spread_win_rate"] = nf_cmpread.spread_win_rate_tripwire(res["cells_fable"])
        res["cells_i1_sensitivity"] = cells_for(st["i1"])

    def b5() -> None:  # accuracy against production's logged projections
        need("fable", "closes", "v5", "outcomes")
        common = (ctx.base_by_id, ctx.by_team, st["closes"], ctx.presence, st["v5"], ctx.coefs)
        flat_ids = {r["event_id"] for r in st["fable"]}
        fm_ids = {r["event_id"] for r in ctx.pick_rows if r.get("mapped")}
        res["accuracy_as_logged"] = {
            "flat": as_logged_accuracy(
                ctx.pick_rows, flat_ids, ctx.projections, st["outcomes"], *common, ("flat",)
            ),
            "flat_plus_main_descriptive": as_logged_accuracy(
                ctx.pick_rows, fm_ids, ctx.projections, st["outcomes"], *common, ("flat", "main")
            ),
        }

    def b6() -> None:  # the pinned verdict
        try:
            cell = res["cells_fable"][HEADLINE_CELL]["paired_new_minus_production"]["0.000"]
            ci = cell.get("ci90_by_game")
            pci = None if not ci or ci.get("lo") is None else [ci["lo"], ci["hi"]]
            mg = res["accuracy_as_logged"]["flat"]["margin"]["gain_ci90_by_game"]
        except (KeyError, TypeError):
            pci = mg = None
        res["verdict"] = kill_rule(pci, mg)

    def b7() -> (
        None
    ):  # accuracy over every 2026 final game, confirmation, close reference, tripwire, 50 cent record
        need("closes", "v5", "outcomes")
        v52: list[dict[str, Any]] | None = None
        try:
            v52 = loaders.v52(
                [p for p in ctx.pred_rows if p["season"] == READ_SEASON], ctx.frame, READ_SEASON
            )
            seasons.add(2025)
        except Exception as exc:  # noqa: BLE001
            res["errors"]["B7_v52_reconstruction"] = f"{type(exc).__name__}: {exc}"
        res["all_games"] = all_games_2026(
            ctx.base_rows, st["outcomes"], st["closes"], ctx.presence, st["v5"], ctx.coefs,
            getattr(loaders, "unlock", None), season=READ_SEASON, v52=v52,
        )  # fmt: skip
        res["confirmation"] = res["all_games"]["confirmation"]
        res["tripwire_margin_mae_vs_close"] = res["all_games"].get("tripwire")

    def b8() -> None:  # game by game, disagreement breakdown, CSV
        import nf_fable26_report

        need("fable")
        gbg = game_by_game(st["fable"], ctx.schedule)
        res["game_by_game"] = gbg
        res["disagreement"] = disagreement_breakdown(gbg)
        nf_fable26_report.write_csv(gbg, ctx.csv_path)
        try:
            shown = Path(ctx.csv_path).resolve().relative_to(REPO_ROOT).as_posix()
        except ValueError:
            shown = str(ctx.csv_path)
        res["csv"] = {"path": shown, "rows": len(gbg)}

    def b9() -> None:  # the labelled 2025 reconstruction comparison (2025 already read)
        ids = [r["event_id"] for r in ctx.base_rows_2025]
        seasons.add(2025)
        inp = loaders.inputs_2025(ctx.frame, ids)
        committed = read_json(RESULT_FABLE_2025)["secondary_record"]
        res["descriptive_2025"] = descriptive_comparison(
            [p for p in ctx.pred_rows if p["season"] == 2025], ctx.frame, 2025, ctx.base_rows_2025, inp["outcomes"],
            inp["closes"], inp["v5"], ctx.coefs, getattr(loaders, "unlock", None), committed_secondary=committed,
        )  # fmt: skip

    def b10() -> None:
        need("joined")
        res["consistency"] = consistency_checks(res)

    for name, fn in (
        ("B1", b1),
        ("B2", b2),
        ("B3", b3),
        ("B4", b4),
        ("B5", b5),
        ("B6", b6),
        ("B7", b7),
        ("B8", b8),
        ("B9", b9),
        ("B10", b10),
    ):
        block(name, fn)
    res["seasons_read"] = sorted(seasons)
    checkpoint(res)
    return res


# ================================================================================================ ungated context
def _prediction_rows() -> list[dict[str, Any]]:
    import nf_predict

    return nf_predict.read_rows(PRED)


def build_ctx(frame: Any = None, *, ledger_db: Path | None = None) -> Ctx:
    """Every UNGATED, outcome-free load of the read (nothing here touches a sealed outcome)."""
    from model_prediction.runtime_paths import RuntimePaths

    pick_rows = nf_cmpread.load_pick_rows()
    base = load_base_rows_2026()
    bad = validate_base_rows(base)
    if bad or not base:
        raise RuntimeError("base rows failed validation: " + "; ".join(bad[:5]))
    base25 = nf_fable.load_base_predictions_2025()
    bad25 = nf_fable.validate_base_rows(base25)
    if bad25 or not base25:
        raise RuntimeError("2025 base rows failed validation: " + "; ".join(bad25[:5]))
    if frame is None:
        frame = nf_frame.load_frame()
    coefs = read_json(FABLE_SPEC)["frozen_coefficients"]
    return Ctx(
        pick_rows=pick_rows, base_rows=base, base_rows_2025=base25, pred_rows=_prediction_rows(), frame=frame,
        final_2026=final_ids(frame, READ_SEASON), presence=close_presence(base), v5_ids=v5_presence(READ_SEASON),
        projections=load_production_projections(), schedule=nf_compare.load_schedule_facts(), coefs=coefs,
        ledger_db=ledger_db or RuntimePaths.resolve(require_external_runtime=True).ledgers_db,
    )  # fmt: skip


# ================================================================================================ commands: projections
def _ledger_db() -> Path:
    from model_prediction.runtime_paths import RuntimePaths

    return RuntimePaths.resolve(require_external_runtime=True).ledgers_db


def cmd_projections(_args: argparse.Namespace) -> int:
    keys = {r["key"] for r in nf_cmpread.load_pick_rows()}
    rows, unparseable = read_projection_rows(_ledger_db(), keys)
    write_jsonl(PROJECTIONS, rows)
    print(
        json.dumps(
            {
                "rows": len(rows), "pinned_keys": len(keys), "unparseable_values": unparseable,
                "by_source": dict(sorted(Counter(r["served_source"] for r in rows).items())),
            },
            indent=1,
        )
    )  # fmt: skip
    return 0 if len(rows) == len(keys) else 1


# ================================================================================================ commands: preflight
EXPECTED_DECISIONS = {
    "0.000": {"no_prediction": 3, "opp": 115, "opp_no_price": 145, "pass": 228, "same": 438},
    "0.035": {"no_prediction": 3, "opp": 63, "opp_no_price": 145, "pass": 419, "same": 299},
}


def close_parity_le_2024() -> dict[str, Any]:
    """forward_core.forward_closes (the 2026 close loader) against nf_fable._parse_closes (training and 2025) on the 2018-2024
    table events: event count and mismatches."""
    table = nf_fable.read_table()
    meta = {r["event_id"]: {"start_utc": r["kickoff_utc"]} for r in table}
    fwd, _ = forward_core.forward_closes(meta)
    ref = nf_fable._parse_closes(range(2018, 2025))
    mism = 0
    for eid, c in ref.items():
        f = fwd.get(eid)
        if f is None or f["hsl"] != c.home_spread_line or f["total"] != c.total_line:
            mism += 1
    extra = sum(1 for e in fwd if e not in ref)
    return {
        "events_reference": len(ref),
        "events_forward": len(fwd),
        "mismatches": mism + extra,
        "missing_or_different": mism,
        "extra": extra,
    }


def v5_parity_le_2024() -> dict[str, Any]:
    mine, _ = _parse_v5(range(2018, 2025), nf_cmpread.REPLAY)
    ref, _ = nf_fable.load_v5_raw(range(2018, 2025), None)
    mism = sum(1 for e, r in ref.items() if mine.get(e) != r) + sum(1 for e in mine if e not in ref)
    return {"events": len(ref), "events_mine": len(mine), "mismatches": mism}


def replay_vs_live_v5(
    pick_rows: Sequence[Mapping[str, Any]], projections: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    """AGGREGATES ONLY (n, mean, median, max of the absolute difference and the share within 0.05 points): the replay's raw v5
    values against what v5 / v5.1 / v5.2 logged live, one pair per (event, model) from the earliest row. No per-game value is
    kept."""
    replay, _ = _parse_v5([READ_SEASON], nf_cmpread.REPLAY)
    seen: set[tuple[str, str]] = set()
    dm: list[float] = []
    dt: list[float] = []
    for r in sorted(pick_rows, key=lambda x: (x["created_at_utc"], x["key"])):
        if not r.get("mapped") or r["model_id"] not in (
            "cfb-structural-v5",
            "cfb-structural-v5.1",
            "cfb-structural-v5.2",
        ):
            continue
        k = (str(r["event_id"]), r["model_id"])
        if k in seen:
            continue
        seen.add(k)
        p = projections.get(r["key"]) or {}
        pm, pt = p.get("projected_margin_home"), p.get("projected_total")
        rep = replay.get(str(r["event_id"]))
        if pm is None or pt is None or rep is None:
            continue
        pm = -pm if r.get("orientation") == "reversed" else pm
        dm.append(abs(pm - rep["raw_margin"]))
        dt.append(abs(pt - rep["raw_total"]))

    def agg(v: list[float]) -> dict[str, Any]:
        if not v:
            return {"n": 0}
        a = np.asarray(v)
        return {
            "n": len(v),
            "mean": float(a.mean()),
            "median": float(np.median(a)),
            "max": float(a.max()),
            "share_within_0_05": float((a <= 0.05).mean()),
        }

    return {"margin": agg(dm), "total": agg(dt)}


def ledger_snapshot(pinned_keys: set[str], db: Path) -> dict[str, Any]:
    """A TIMESTAMPED snapshot of a live ledger: status only (ledger_tier, pick_id, status), through the authorizer."""
    con = nf_compare.connect_ledger_outcome_free(db)
    try:
        rows = con.execute(
            "SELECT ledger_tier, pick_id, status FROM ledger_records "
            f"WHERE sport = 'ncaaf' AND event_start_utc >= '{LEDGER_FIRST_DAY}'"
        ).fetchall()
    finally:
        con.close()
    status = {f"{t}|{p}": s for t, p, s in rows}
    flat_keys = {k for k in pinned_keys if k.startswith("flat|")}
    return {
        "as_of_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "label": "timestamped snapshot of a live ledger, not recounted",
        "settled_since_pin": sum(1 for k, s in status.items() if k.startswith("flat|") and k not in pinned_keys and s == "settled"),
        "ledger_key_presence": {
            "pinned_flat_keys": len(flat_keys),
            "found": len(flat_keys & set(status)),
            "found_settled": sum(1 for k in flat_keys if status.get(k) == "settled"),
        },
    }  # fmt: skip


def preflight_facts(ctx: Ctx) -> dict[str, Any]:
    import nf_predict

    out: dict[str, Any] = {"errors": {}}

    def part(name: str, fn: Callable[[], Any]) -> None:
        try:
            out[name] = fn()
        except Exception as exc:  # noqa: BLE001
            out["errors"][name] = f"{type(exc).__name__}: {exc}"

    flat = [r for r in ctx.pick_rows if r["ledger_tier"] == "flat"]
    nf_cmpread.attach_dedup(flat)
    dedup = [r for r in flat if r["dedup_first"]]

    part(
        "cohort",
        lambda: {
            "flat_rows": len(flat), "dedup_rows": len(dedup), "pinned_rows_all_tiers": len(ctx.pick_rows),
            "by_market": dict(sorted(Counter(r["market"] for r in dedup).items())),
            "by_provenance": dict(sorted(Counter(r["provenance_rule_label"] for r in dedup).items())),
            "opp_eligible": sum(1 for r in dedup if (r.get("snapshot") or {}).get("opp_eligible")),
            "opp_missing": sum(1 for r in dedup if not (r.get("snapshot") or {}).get("opp_eligible")),
            "date_range": [min(row_et(r) for r in dedup), max(row_et(r) for r in dedup)],
        },
    )  # fmt: skip

    def decisions() -> dict[str, Any]:
        return {
            thr_key(t): dict(sorted(Counter(nf_cmpread.decide(r, t)["side"] for r in dedup).items()))
            for t in THRESHOLDS
        }

    part("decision_counts_by_thr", decisions)
    out["decision_counts_reproduce_261128"] = all(
        out.get("decision_counts_by_thr", {}).get(k) == v for k, v in EXPECTED_DECISIONS.items()
    )

    def parity() -> dict[str, Any]:
        diffs = [
            abs(
                pick_probability(r["market"], r["frame_selection"], r["line"], r["mu_margin"], r["mu_total"])
                - r["p_nopush"]
            )
            for r in ctx.pick_rows
            if r.get("mapped") and r.get("p_nopush") is not None and r.get("mu_margin") is not None
        ]
        return {"n": len(diffs), "max_abs_diff": max(diffs) if diffs else None}

    part("probability_parity", parity)

    def availability() -> dict[str, Any]:
        v5_has = ctx.v5_ids.__contains__
        cohort = Counter(
            row_status(r, ctx.base_by_id, ctx.by_team, {}, ctx.presence, v5_has)[0] for r in dedup
        )
        games = Counter()
        for b in ctx.base_rows:
            if b["event_id"] not in ctx.final_2026:
                continue
            pseudo = {
                "event_id": b["event_id"], "mapped": True, "new_no_call": None, "mu_margin": b["mu_margin"],
                "mu_total": b["mu_total"], "T_row": nf_frame.decision_time(b["et_date"]).isoformat(),
            }  # fmt: skip
            games[row_status(pseudo, ctx.base_by_id, ctx.by_team, {}, ctx.presence, v5_has)[0]] += 1
        return {
            "cohort_rows": {s: cohort.get(s, 0) for s in STATUSES},
            "all_2026_final_games": {s: games.get(s, 0) for s in STATUSES},
            "closes_presence": dict(sorted(Counter(ctx.presence.values()).items())),
            "games_with_no_close_row": sum(1 for b in ctx.base_rows if b["event_id"] in ctx.final_2026 and b["event_id"] not in ctx.presence),
            "v5_ids_2026": len(ctx.v5_ids), "final_games_2026": len(ctx.final_2026), "base_rows_2026": len(ctx.base_rows),
        }  # fmt: skip

    part("availability", availability)

    def admission_diff() -> int:
        n = 0
        for r in dedup:
            b = ctx.base_by_id.get(r["event_id"])
            if not r.get("mapped") or b is None or r.get("T_row") is None:
                continue
            a = row_lag(b, ctx.by_team, {}, ctx.presence, nf_common.utc_dt(r["T_row"])).admitted
            g = row_lag(b, ctx.by_team, {}, ctx.presence, nf_frame.decision_time(b["et_date"])).admitted
            n += int(a != g)
        return n

    part("t_row_admission_differences", admission_diff)
    part("close_parity_le_2024", close_parity_le_2024)
    part("v5_parity_le_2024", v5_parity_le_2024)
    part("replay_vs_live_v5", lambda: replay_vs_live_v5(ctx.pick_rows, ctx.projections))

    def proj_counts() -> dict[str, Any]:
        src = Counter(p["served_source"] for p in ctx.projections.values())
        with_proj_flat = {
            r["event_id"]
            for r in flat
            if (ctx.projections.get(r["key"]) or {}).get("served_source", "none") != "none"
        }
        with_proj_all = {
            r["event_id"]
            for r in ctx.pick_rows
            if (ctx.projections.get(r["key"]) or {}).get("served_source", "none") != "none"
        }
        return {
            "keys": len(ctx.projections), "by_source": dict(sorted(src.items())),
            "flat_games_mapped": len({r["event_id"] for r in dedup if r.get("mapped")}),
            "flat_games_mapped_with_projection": len({r["event_id"] for r in dedup if r.get("mapped")} & with_proj_flat),
            "flat_plus_main_games_mapped": len({r["event_id"] for r in ctx.pick_rows if r.get("mapped")}),
            "flat_plus_main_games_mapped_with_projection": len(
                {r["event_id"] for r in ctx.pick_rows if r.get("mapped")} & with_proj_all
            ),
        }  # fmt: skip

    part("projections", proj_counts)
    part("ledger_snapshot", lambda: ledger_snapshot({r["key"] for r in ctx.pick_rows}, ctx.ledger_db))
    part(
        "input_file_shas",
        lambda: {
            "pick_predictions_2026_content_sha256": nf_predict.jsonl_content_sha(nf_compare.PICK_PRED),
            "predictions_2025_2026_content_sha256": nf_predict.jsonl_content_sha(PRED),
            "production_projections_content_sha256": nf_predict.jsonl_content_sha(PROJECTIONS),
        },
    )
    return out


def cmd_preflight(_args: argparse.Namespace) -> int:
    ctx = build_ctx()
    facts = preflight_facts(ctx)
    write_json(PREFLIGHT, facts)
    keep = {
        k: facts.get(k)
        for k in (
            "decision_counts_reproduce_261128",
            "probability_parity",
            "availability",
            "t_row_admission_differences",
            "close_parity_le_2024",
            "v5_parity_le_2024",
            "errors",
        )
    }
    print(json.dumps(nf_common.clean(keep), indent=1))
    return 0 if not facts["errors"] else 1


# ================================================================================================ commands: rehearse
class SyntheticLoaders:
    """Synthetic closes, v5 raw values, outcomes and ledger results with the REAL presence and id sets: the fallback counts of the
    rehearsal are real, every value is random. Rehearsal only."""

    unlock = None

    def __init__(self, ctx: Ctx, synth_db: Path, seed: int = 261129) -> None:
        self.ctx, self.synth_db, self.seed = ctx, synth_db, seed

    def ledger_outcomes(self, db: Path, keys: Sequence[str]) -> dict[str, dict[str, Any]]:
        return nf_cmpread.load_ledger_outcomes(self.synth_db, keys, token=None, synthetic=True)

    def closes(self, base_rows: Sequence[Mapping[str, Any]]) -> tuple[dict[str, Close], dict]:
        rng = np.random.default_rng(self.seed)
        out: dict[str, Close] = {}
        for r in sorted(base_rows, key=lambda x: x["event_id"]):
            if self.ctx.presence.get(r["event_id"]) == "close":
                out[r["event_id"]] = Close(
                    -(r["mu_margin"] + float(rng.normal(0, 2))), r["mu_total"] + float(rng.normal(0, 2))
                )
        return out, {"synthetic": True}

    def v5(self) -> tuple[dict[str, dict[str, Any]], int]:
        rng = np.random.default_rng(self.seed + 1)
        out = {}
        for r in sorted(self.ctx.base_rows, key=lambda x: x["event_id"]):
            if r["event_id"] in self.ctx.v5_ids:
                out[r["event_id"]] = {"event_id": r["event_id"], "season": READ_SEASON, "raw_margin": r["mu_margin"] + float(rng.normal(0, 2)), "raw_total": r["mu_total"]}  # fmt: skip
        return out, 0

    def outcomes(self, frame: Any, ids: Iterable[str], season: int) -> dict[str, tuple[int, int]]:
        rng = np.random.default_rng(self.seed + 2)
        want = set(ids)
        out = {}
        for r in sorted(self.ctx.base_rows, key=lambda x: x["event_id"]):
            if r["event_id"] in want and r["event_id"] in self.ctx.final_2026:
                out[r["event_id"]] = (
                    round(r["mu_margin"] + float(rng.normal(0, 13))),
                    round(r["mu_total"] + float(rng.normal(0, 13))),
                )
        return out


def sealed_refusals() -> dict[str, bool]:
    """Every gated function, for 2026 and 2025, with no unlock and with a stand-in that is not a Fable26Unlock, must raise
    SealedError before opening a file. Recorded as "fn|season|unlock": true."""
    standin = object()
    calls: dict[str, Callable[[int, Any], Any]] = {
        "load_closes_2026": lambda s, u: load_closes_2026([], u),
        "load_v5_raw_2026": lambda s, u: load_v5_raw_2026(u),
        "load_outcomes_2026": lambda s, u: load_outcomes_2026(None, [], u, season=s),
        "load_ledger_outcomes_2026": lambda s, u: load_ledger_outcomes_2026(Path("nonexistent.db"), [], u),
        "load_2025_inputs": lambda s, u: load_2025_inputs(None, [], u),
        "v52_rows": lambda s, u: v52_rows([], None, s, u),
        "all_games_2026": lambda s, u: all_games_2026([], {}, {}, {}, {}, {}, u, season=s),
        "descriptive_comparison": lambda s, u: descriptive_comparison([], None, s, [], {}, {}, {}, {}, u),
    }
    only = {
        "load_closes_2026": (2026,),
        "load_v5_raw_2026": (2026,),
        "load_ledger_outcomes_2026": (2026,),
        "load_2025_inputs": (2025,),
    }
    out: dict[str, bool] = {}
    for name, fn in calls.items():
        for s in only.get(name, (2025, 2026)):
            for uname, u in (("none", None), ("standin", standin)):
                try:
                    fn(s, u)
                    out[f"{name}|{s}|{uname}"] = False
                except SealedError:
                    out[f"{name}|{s}|{uname}"] = True
                except Exception:  # noqa: BLE001 - any other failure means the refusal did not come from the guard
                    out[f"{name}|{s}|{uname}"] = False
    return out


def lab_presence(season: int) -> dict[str, str]:
    """Presence of every event of ``season`` in the lab lines file: "close" with a line, "unlined" without."""
    out: dict[str, str] = {}
    with nf_fable.LINES.open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            s = r.get("season_year")
            if isinstance(s, bool) or s != season:
                continue
            sel = r.get("selected") or {}
            lined = sel.get("home_spread_line") is not None or sel.get("total_line") is not None
            out[str(r["event_id"])] = "close" if lined else "unlined"
    return out


def rehearse_accuracy_2024(frame: Any) -> dict[str, Any]:
    """The accuracy and descriptive paths of the read on real, unsealed 2024 (coefficients fitted on 2018-2023)."""
    table = nf_fable.read_table()
    base = nf_fable.to_base_rows(table)
    terms = nf_fable.lagged_terms(base, nf_fable.closes_from_table(table))
    coefs = nf_fable.fit_frozen([r for r in table if r["season"] <= 2023], terms)
    s24 = [b for b in base if b["season"] == 2024]
    outcomes = {r["event_id"]: (r["margin"], r["total"]) for r in table if r["season"] == 2024}
    v5 = {
        r["event_id"]: {"raw_margin": r["v5_raw_margin"]} for r in table if r.get("v5_raw_margin") is not None
    }
    closes = nf_fable._parse_closes([2024])
    presence = lab_presence(2024)
    preds24 = [
        {"season": 2024, "event_id": b["event_id"], "no_call": None, "game_class": b["game_class"], "min_gp": b["min_gp"],
         "week": b["week"], "postseason": b["postseason"], "et_date": b["et_date"]}
        for b in s24
    ]  # fmt: skip
    v52 = v52_rows(preds24, frame, 2024, None)
    res = all_games_2026(s24, outcomes, closes, presence, v5, coefs, None, season=2024, v52=v52)
    desc = descriptive_comparison(preds24, frame, 2024, s24, outcomes, closes, v5, coefs, None)
    l0u = nf_fable.rehearse_result()
    match: dict[str, Any] = {}
    for a in ("I12M", "I1T"):
        mine, ref = res["tests_pre_exclusion"][a], l0u["tests"][a]
        match[a] = {
            "point_equal": abs(mine["point"] - ref["point"]) <= 1e-12,
            "n_equal": mine["n"] == ref["n"],
            "ours": mine["point"],
            "l0u": ref["point"],
        }
    return {
        "accuracy": res, "descriptive": desc, "l0u_match_by_arm": match,
        "accuracy_2024_matches_l0u": all(v["point_equal"] and v["n_equal"] for v in match.values()),
        "gap_games_2024": res["n_gap_excluded"], "l0u_matches_fable_2024_row": l0u["matches_fable_2024_row"],
    }  # fmt: skip


def rehearse_result(*, with_accuracy: bool = True) -> dict[str, Any]:
    import nf_fable26_report

    WORK.mkdir(parents=True, exist_ok=True)
    frame = nf_frame.load_frame()
    synth = WORK / "synthetic_ledger.db"
    ctx = build_ctx(frame, ledger_db=synth)
    ctx.csv_path = REHEARSAL_CSV
    nf_cmpread.synthetic_ledger(synth, [r for r in ctx.pick_rows if r["ledger_tier"] == "flat"])
    loaders = SyntheticLoaders(ctx, synth)
    res = run_blocks(
        ctx,
        loaders,
        lambda _r: None,
        label="REHEARSAL (synthetic results, no 2026 or 2025 data)",
        skip=("B7", "B9", "B10"),
    )
    rep: dict[str, Any] = {**res, "sealed_refusals": sealed_refusals()}
    if with_accuracy:
        rep["accuracy_2024_path"] = rehearse_accuracy_2024(frame)
    rep["accuracy_2024_matches_l0u"] = (
        bool(rep.get("accuracy_2024_path", {}).get("accuracy_2024_matches_l0u")) if with_accuracy else None
    )
    rep["ok"] = bool(
        not res["errors"]
        and all(rep["sealed_refusals"].values())
        and (rep["accuracy_2024_matches_l0u"] if with_accuracy else True)
        and res.get("cohort", {}).get("dedup_rows")
    )
    rep["report_check_failures"] = None
    del nf_fable26_report
    return rep


def cmd_rehearse(_args: argparse.Namespace) -> int:
    import nf_fable26_report

    rep = nf_fable.result_json(rehearse_result())
    write_json(REHEARSAL, rep)
    REHEARSAL_MD.write_text(
        nf_fable26_report.render(rep, label="REHEARSAL (synthetic results, no 2026 or 2025 data)"),
        encoding="utf-8",
        newline="\n",
    )
    fails = nf_fable26_report.check(
        REHEARSAL_MD, csv_path=REHEARSAL_CSV, expected_rows=rep.get("cohort", {}).get("dedup_rows")
    )
    rep["report_check_failures"] = fails
    rep["ok"] = bool(rep["ok"] and not fails)
    write_json(REHEARSAL, rep)
    print(
        json.dumps(
            {
                k: rep.get(k)
                for k in (
                    "ok",
                    "errors",
                    "accuracy_2024_matches_l0u",
                    "report_check_failures",
                    "fallback_counts",
                )
            },
            indent=1,
            default=str,
        )
    )
    print("refusals all true:", all(rep["sealed_refusals"].values()), "n =", len(rep["sealed_refusals"]))
    return 0 if rep["ok"] else 1


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("projections", "preflight", "rehearse"))
    args = ap.parse_args(argv)
    return {"projections": cmd_projections, "preflight": cmd_preflight, "rehearse": cmd_rehearse}[args.cmd](
        args
    )


_ = (sqlite3,)

if __name__ == "__main__":
    raise SystemExit(main())
