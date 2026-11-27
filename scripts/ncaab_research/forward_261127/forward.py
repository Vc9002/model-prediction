"""NCAAB forward read of the phase-1 pinned rules on settled 2026-27 games (quick 261127-fwd-ncaab-forward-read).

Operator go-ahead 2026-11-27, verbatim: "NO IM TELLING U TO TEST ON 26-27 SETTLED GAMES". The phase-1 rule
(``ncaab-feature-lab-rule-1``, amendment A1, sha 58833750...), its guards and its lock stay UNEDITED: this
module never patches ``lab_common.is_locked``. It reads 2026-27 data through its OWN loaders, behind two
explicit opt-ins:

    --allow-2027-history    2026-27 prior-game box scores as point-in-time feature inputs (N3 build)
    --allow-2027-outcomes   the one logged join of 2026-27 target-game outcomes (``read``)

Stages (repo root, OPENBLAS_NUM_THREADS=1, ``.venv/Scripts/python <this file> <stage>``):

    extract      outcome-free first-sighting row set from the ledger (read-only, explicit columns only)
    fits         frozen ARM A fits (exact phase-1 train-window fits) + reproduction of holdout.json points
    n3-build     2026-27 N3 feature rows (needs --allow-2027-history; target outcomes never read)
    coverage     outcome-free coverage + MDE report
    pin          addendum JSON + sha256 stamp           verify-pin   exit 0 iff stamp and file agree
    read         ONE logged read (needs --allow-2027-outcomes): read-log line, join, shuffled plumbing,
                 then scoring of ARM A, ARM B and the descriptive extras
    card         renders the verdict doc from the result JSON (no outcome read)

Research only. Never writes the runtime root, config/, src/, a calibrator, a ledger or buyer state; the
ledger is opened with a ``mode=ro`` URI. Prices are percent or cents only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
import re
import sqlite3
import subprocess
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
LAB = REPO / "scripts" / "ncaab_research" / "feature_lab_261127"
for _p in (REPO / "src", LAB, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import evaluate as ev  # phase-1 Task 2 module, imported unchanged
import lab_common as lc

ADDENDUM_PATH = HERE / "addendum_forward_261127.json"
STAMP_PATH = HERE / "addendum_forward_261127.sha256"
A2_PATH = HERE / "addendum_forward_261127_A2.json"
A2_STAMP = HERE / "addendum_forward_261127_A2.sha256"
A2_REL = "scripts/ncaab_research/forward_261127/addendum_forward_261127_A2.json"
A2_STAMP_REL = "scripts/ncaab_research/forward_261127/addendum_forward_261127_A2.sha256"
ADDENDUM_REL = "scripts/ncaab_research/forward_261127/addendum_forward_261127.json"
STAMP_REL = "scripts/ncaab_research/forward_261127/addendum_forward_261127.sha256"
OUT = REPO / "outputs" / "ncaab" / "forward_261127"
ROWS_PATH = OUT / "forward_rows.jsonl"
ROWS_MANIFEST = OUT / "forward_rows_manifest.json"
FITS_PATH = OUT / "frozen_fits.json"
N3_PATH = OUT / "n3_forward_features.jsonl"
N3_MANIFEST = OUT / "n3_forward_manifest.json"
COVERAGE_PATH = OUT / "coverage_mde.json"
COVERAGE_MD = OUT / "coverage_mde.md"
READ_LOG = OUT / "read_log.jsonl"
RESULT_PATH = OUT / "forward_result.json"
VERDICT_DOC = REPO / "outputs" / "ncaab" / "ncaab_forward_261127.md"

PHASE1_RULE_SHA = "58833750c854d0de6f119c406e231c2bcf945ec1479431bfa9d1469cc4a3c615"
PHASE1_HOLDOUT = REPO / "outputs" / "ncaab" / "feature_lab_261127" / "holdout.json"
PHASE1_SCREEN = REPO / "outputs" / "ncaab" / "feature_lab_261127" / "validation_screen.json"
PHASE1_CACHE = REPO / "data" / "research" / "ncaab_market" / "feature_lab_261127" / "cache"
SERVING_BOXES = REPO / "data" / "features" / "ncaab" / "boxscores"
SERVING_PBOXES = REPO / "data" / "features" / "ncaab" / "player_boxes"
EXT = REPO / "data" / "research" / "ncaab_market" / "pm_gap_261127"
EXT_SCOREBOARD = EXT / "scoreboard_2027_ext.jsonl"
EXT_LINES = EXT / "espn_lines_2027_ext.jsonl"
DEFAULT_LEDGER = Path(r"E:/model-prediction-runtime/ledgers/ledgers.db")
DEFAULT_RUNTIME = Path(r"E:/model-prediction-runtime")

# The forward window (pinned before any join). Spread v7 is judged on its own id from 2026-11-21 only.
SCOPES: tuple[tuple[str, str, str | None], ...] = (
    ("ncaab-spread-v7", "spread", "2026-11-21T00:00:00Z"),
    ("ncaab-total-v6", "total", None),
    ("ncaab-moneyline-v7m", "moneyline", None),
)
BBO = "archived_two_sided_bbo"
LAST_GAME_DAY = "2026-11-26"  # Eastern game day; outcomes are ingested locally through this day
SEASON_2027_FIRST_DAY = "2026-11-02"
REPRO_TOL = 0.005  # |recomputed - stored serving probability| above this -> NO_CALL (sign / dist error)
GAME_LENGTH_H = 3.0  # a game counts as ended 3 h after tip (PIT for history and ARM B)
ARM_B_BUFFER_H = 3.0  # ARM B pool: tip + GAME_LENGTH_H + buffer <= refit anchor
ARM_B_ANCHOR_UTC_HOUR = 9  # daily refit anchors at 09:00 UTC (04:00 ET)
K_FAMILY = 5  # a:spread V10, a:total V10, a:spread J1, a:total N3, ARM B contrast (a:spread V10 B vs A)
N_MIN_DATES = 10  # fewer Eastern-date clusters than this -> INSUFFICIENT-N
BOOT = {"resamples": 4000, "seed": 17}
PLUMB_SEEDS = (1, 2, 3, 4, 5)
LEAK_SHARE = 0.10
FEE = 0.07


def refuse(msg: str) -> None:
    print(f"REFUSED: {msg}", file=sys.stderr)
    raise SystemExit(2)


def require_opt_in(flag: bool, what: str) -> None:
    """Fail closed: 2026-27 data is read only with the explicit opt-in for that use."""
    if not flag:
        refuse(f"{what} needs its explicit opt-in flag (operator go-ahead 2026-11-27)")


def taker_fee(p: float) -> float:
    return FEE * p * (1.0 - p)


def parse_utc(s: str) -> datetime:
    s = str(s).replace("Z", "+00:00")
    if len(s) == 16 + 6 and s[16] == "+":  # 2026-11-21T17:00+00:00
        s = s[:16] + ":00" + s[16:]
    dt = datetime.fromisoformat(s)
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def et_day(ts: str) -> str:
    return parse_utc(ts).astimezone(lc.EASTERN).date().isoformat()


def norm_name(s: Any) -> str:
    return " ".join(str(s or "").casefold().split())


def sha_file(p: Path) -> str:
    return lc.sha256_file(p)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ev._jsonable(obj), indent=1, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.writelines(json.dumps(ev._jsonable(r), sort_keys=True) + "\n" for r in rows)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


# ============================================================================================ extract
# Explicit outcome-free columns. Never status, result, pnl, settle time, scores or a stored close.
_PAYLOAD_KEYS = (
    "market_quote_provenance",
    "serving_probability",
    "model_probability_raw",
    "calibration_method",
    "calibration_version",
    "calibration_artifact_hash",
    "home_team",
    "away_team",
    "rationale",
)
_FEATURE_KEYS = (
    "expected_margin",
    "margin_scale",
    "margin_engine",
    "expected_total",
    "raw_model_total",
    "effective_total_sd",
    "research_quote_join.market_slug",
    "research_quote_join.executable_ask",
)


def _connect_ro(db: Path) -> sqlite3.Connection:
    if not Path(db).is_file():
        refuse(f"ledgers db not found: {db}")
    return sqlite3.connect(f"{Path(db).resolve().as_uri()}?mode=ro", uri=True, timeout=10.0)


def load_ledger_rows(db: Path) -> tuple[list[dict[str, Any]], set[str]]:
    """Flat-tier rows of the three scoped ids, explicit outcome-free columns; plus archived event ids."""
    models = [m for m, _, _ in SCOPES]
    sel = ", ".join(f"json_extract(decision_payload_json, '$.{k}')" for k in _PAYLOAD_KEYS)
    feat = ", ".join(
        f"json_extract(json_extract(decision_payload_json, '$.model_input_snapshot_json'), '$.features.\"{k}\"')"
        for k in _FEATURE_KEYS
    )
    q = (
        "SELECT pick_id, model_id, market_type, selection, line, edge, market_probability, model_probability, "
        f"created_at_utc, event_id, event_start_utc, model_artifact_hash, {sel}, {feat} FROM ledger_records "
        f"WHERE ledger_tier = 'flat' AND sport = 'ncaab' AND model_id IN ({', '.join('?' for _ in models)})"
    )
    conn = _connect_ro(db)
    try:
        fetched = conn.execute(q, models).fetchall()
        # 'archived' marks the 2026-11-18 team-name collision rows: an identity fact, not an outcome
        archived = {
            str(e)
            for (e,) in conn.execute(
                "SELECT DISTINCT event_id FROM ledger_records WHERE sport = 'ncaab' AND status = 'archived' "
                "AND event_id IS NOT NULL"
            )
        }
    finally:
        conn.close()
    base = (
        "pick_id",
        "model_id",
        "market_type",
        "selection",
        "line",
        "edge",
        "ask",
        "model_probability",
        "created_at_utc",
        "event_id",
        "event_start_utc",
        "model_artifact_hash",
    )
    cols = base + _PAYLOAD_KEYS + tuple(f"f_{k.replace('.', '_')}" for k in _FEATURE_KEYS)
    return [dict(zip(cols, r, strict=True)) for r in fetched], archived


def first_sightings(rows: list[dict[str, Any]], archived: set[str]) -> tuple[list[dict[str, Any]], dict]:
    """One row per (model, event, market, selection): the earliest archived_two_sided_bbo row."""
    scope = {m: (mk, since) for m, mk, since in SCOPES}
    keys: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        mk, since = scope[r["model_id"]]
        if str(r["market_type"]).lower() != mk or not r.get("event_id"):
            continue
        if since is not None and parse_utc(r["created_at_utc"]) < parse_utc(since):
            continue
        keys[(r["model_id"], str(r["event_id"]), mk, str(r["selection"]).lower())].append(r)
    out, stats = [], Counter()
    for (model, event, _mk, _sel), krows in keys.items():
        stats[f"{model}:keys"] += 1
        bbo = sorted(
            (r for r in krows if r.get("market_quote_provenance") == BBO),
            key=lambda r: (parse_utc(r["created_at_utc"]), str(r["pick_id"])),
        )
        if not bbo:
            stats[f"{model}:no_bbo"] += 1
            continue
        first = dict(bbo[0])
        if event in archived:
            stats[f"{model}:archived_collision"] += 1
            continue
        start = first.get("event_start_utc")
        if not start:
            stats[f"{model}:no_start"] += 1
            continue
        gd = et_day(start)
        if gd > LAST_GAME_DAY:
            stats[f"{model}:after_window"] += 1
            continue
        if parse_utc(first["created_at_utc"]) >= parse_utc(start):
            stats[f"{model}:first_bbo_after_tip"] += 1
            continue
        first["game_day"] = gd
        first["decision_day"] = et_day(first["created_at_utc"])
        out.append(first)
        stats[f"{model}:first_sightings_in_window"] += 1
    out.sort(key=lambda r: (r["model_id"], r["game_day"], str(r["event_id"]), str(r["selection"])))
    return out, dict(sorted(stats.items()))


def load_ext_schedule() -> dict[str, list[dict[str, Any]]]:
    """2026-27 ESPN schedule by Eastern day (outcome-free ext scoreboard: no score field exists in it)."""
    by_day: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in read_jsonl(EXT_SCOREBOARD):
        for e in rec.get("events") or []:
            if e.get("start_utc"):
                by_day[et_day(e["start_utc"])].append(e)
    return by_day


def map_espn(rows: list[dict[str, Any]], schedule: dict[str, list[dict[str, Any]]]) -> Counter:
    """Ledger event -> ESPN event by team identity (unordered name pair) on the Eastern game day.

    Unmatched or ambiguous -> NO_CALL. ``espn_reversed`` marks a pair whose home label differs (phase 1
    found reversed keys only on neutral floors); outcomes are always oriented by team NAME."""
    stats = Counter()
    for r in rows:
        h, a = norm_name(r.get("home_team")), norm_name(r.get("away_team"))
        cands = [
            e
            for e in schedule.get(r["game_day"], [])
            if {norm_name(e.get("home_team")), norm_name(e.get("away_team"))} == {h, a}
        ]
        if len(cands) != 1:
            r["espn_event_id"] = None
            r["no_call"] = "NO_CALL_ESPN_UNMATCHED" if not cands else "NO_CALL_ESPN_AMBIGUOUS"
            stats[r["no_call"]] += 1
            continue
        e = cands[0]
        r["espn_event_id"] = str(e["event_id"])
        r["espn_reversed"] = norm_name(e.get("home_team")) != h
        r["espn_neutral"] = bool(e.get("neutral"))
        r["espn_home_team_id"] = str(e["home_team_id"])
        r["espn_away_team_id"] = str(e["away_team_id"])
        r["espn_conference_competition"] = bool(e.get("conference_competition"))
        stats["matched"] += 1
        stats["matched_reversed"] += int(r["espn_reversed"])
    return stats


def _float(x: Any) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def home_line(selection: str, line: float) -> float:
    """Ledger handicap is selection-oriented (selection covers iff its margin + line > 0); returns the home
    margin the home side must exceed (phase-1 ``line_spread_home`` semantics)."""
    return -line if selection == "home" else line


def served_reproduction(r: dict[str, Any]) -> None:
    """Recompute the served probability from the recorded mean/scale; NO_CALL on mismatch (fail closed)."""
    p_srv = _float(r.get("serving_probability"))
    line = _float(r.get("line"))
    r["p_serving"] = p_srv
    mk, sel = r["market_type"], str(r["selection"]).lower()
    if p_srv is None or (mk != "moneyline" and line is None):
        r["no_call"] = r.get("no_call") or "NO_CALL_MISSING_SERVED"
        return
    if mk == "spread":
        mu, sc = _float(r.get("f_expected_margin")), _float(r.get("f_margin_scale"))
        if mu is None or sc is None or sel not in ("home", "away"):
            r["no_call"] = r.get("no_call") or "NO_CALL_MISSING_SERVED"
            return
        lh = home_line(sel, line)
        p_home = float(ev.p_above_line(np.array([mu]), np.array([sc]), np.array([lh]), np.array(["t8"]))[0])
        r.update(mu=mu, scale=sc, dist="t8", line_home=lh)
        r["p_home_or_over_served"] = p_srv if sel == "home" else 1.0 - p_srv
        r["repro_abs_err"] = abs((p_home if sel == "home" else 1.0 - p_home) - p_srv)
    elif mk == "total":
        mu, sc = _float(r.get("f_expected_total")), _float(r.get("f_effective_total_sd"))
        if mu is None or sc is None or sel not in ("over", "under"):
            r["no_call"] = r.get("no_call") or "NO_CALL_MISSING_SERVED"
            return
        p_over = float(
            ev.p_above_line(np.array([mu]), np.array([sc]), np.array([line]), np.array(["normal"]))[0]
        )
        r.update(mu=mu, scale=sc, dist="normal", line_home=line)
        r["p_home_or_over_served"] = p_srv if sel == "over" else 1.0 - p_srv
        r["repro_abs_err"] = abs((p_over if sel == "over" else 1.0 - p_over) - p_srv)
    else:
        r["repro_abs_err"] = None
        return
    if r["repro_abs_err"] > REPRO_TOL:
        r["no_call"] = r.get("no_call") or "NO_CALL_SERVED_NOT_REPRODUCED"


def cmd_extract(a: argparse.Namespace) -> int:
    rows, archived = load_ledger_rows(Path(a.ledgers_db))
    fs, stats = first_sightings(rows, archived)
    sched = load_ext_schedule()
    mstats = map_espn(fs, sched)
    for r in fs:
        served_reproduction(r)
        m = re.search(r"token_side=(long|short)", str(r.get("rationale") or ""))
        r["token_side"] = m.group(1) if m else None
    keep = [
        "pick_id",
        "model_id",
        "market_type",
        "selection",
        "line",
        "edge",
        "ask",
        "model_probability",
        "created_at_utc",
        "event_id",
        "event_start_utc",
        "model_artifact_hash",
        "serving_probability",
        "model_probability_raw",
        "calibration_method",
        "calibration_version",
        "calibration_artifact_hash",
        "home_team",
        "away_team",
        "game_day",
        "decision_day",
        "espn_event_id",
        "espn_reversed",
        "espn_neutral",
        "espn_home_team_id",
        "espn_away_team_id",
        "espn_conference_competition",
        "p_serving",
        "p_home_or_over_served",
        "mu",
        "scale",
        "dist",
        "line_home",
        "repro_abs_err",
        "no_call",
        "f_research_quote_join_market_slug",
        "f_research_quote_join_executable_ask",
        "f_raw_model_total",
        "f_margin_engine",
        "token_side",
    ]
    out = [{k: r.get(k) for k in keep} for r in fs]
    write_jsonl(ROWS_PATH, out)
    by = Counter((r["model_id"], r.get("no_call") or "OK") for r in out)
    errs = [r["repro_abs_err"] for r in out if r.get("repro_abs_err") is not None]
    manifest = {
        "id": "ncaab-forward-261127-rows",
        "extracted_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "ledger": str(a.ledgers_db),
        "ledger_open_mode": "sqlite mode=ro URI; explicit outcome-free columns only",
        "window": {"last_game_day_et": LAST_GAME_DAY, "scopes": SCOPES},
        "rows_sha256": sha_file(ROWS_PATH),
        "rows": len(out),
        "first_sighting_stats": stats,
        "espn_mapping": dict(mstats),
        "status_by_model": {f"{m}|{s}": n for (m, s), n in sorted(by.items())},
        "repro_abs_err": {
            "n": len(errs),
            "max": max(errs) if errs else None,
            "p99": float(np.quantile(errs, 0.99)) if errs else None,
        },
        "calibration_method_by_model": {
            m: dict(Counter(str(r.get("calibration_method")) for r in out if r["model_id"] == m))
            for m, _, _ in SCOPES
        },
        "ext_schedule_sha256": sha_file(EXT_SCOREBOARD),
    }
    write_json(ROWS_MANIFEST, manifest)
    print(json.dumps(manifest, indent=1, default=str))
    return 0


# ============================================================================================ frozen fits
@dataclass
class Beta:
    """Phase-1 V10 beta calibration: logistic regression on [ln p, -ln(1-p)]."""

    a: float
    b: float
    c: float

    def __call__(self, p: np.ndarray) -> np.ndarray:
        q = np.clip(np.asarray(p, float), ev.EPS, 1 - ev.EPS)
        z = self.a * np.log(q) + self.b * (-np.log(1 - q)) + self.c
        return 1.0 / (1.0 + np.exp(-z))


def fit_beta(p: np.ndarray, o: np.ndarray) -> Beta:
    """Identical estimator to ``evaluate.fit_v10(..., 'beta')``, with the coefficients kept."""
    from sklearn.linear_model import LogisticRegression

    q = np.clip(np.asarray(p, float), ev.EPS, 1 - ev.EPS)
    x = np.column_stack([np.log(q), -np.log(1 - q)])
    lr = LogisticRegression(penalty=None, max_iter=1000).fit(x, np.asarray(o).astype(int))
    return Beta(float(lr.coef_[0, 0]), float(lr.coef_[0, 1]), float(lr.intercept_[0]))


@dataclass
class Ridge:
    mu: np.ndarray
    sd: np.ndarray
    ymean: float
    beta: np.ndarray

    def predict(self, x: np.ndarray) -> np.ndarray:
        z = (x - self.mu) / self.sd
        z = np.where(np.isnan(z), 0.0, z)
        return self.ymean + z @ self.beta

    @classmethod
    def from_fit(cls, f: Any) -> Ridge:
        return cls(f.scaler.mu.copy(), f.scaler.sd.copy(), float(f.ymean), np.asarray(f.beta, float).copy())

    def to_json(self) -> dict[str, Any]:
        return {
            "mu": self.mu.tolist(),
            "sd": self.sd.tolist(),
            "ymean": self.ymean,
            "beta": self.beta.tolist(),
        }

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> Ridge:
        return cls(np.array(d["mu"]), np.array(d["sd"]), float(d["ymean"]), np.array(d["beta"]))


def phase1_joined() -> tuple[dict[str, Any], pd.DataFrame]:
    """The phase-1 library joined to its <= 2025-26 outcomes through the guarded phase-1 code path."""
    rule, sha = ev.guard()
    if sha != PHASE1_RULE_SHA:
        refuse("phase-1 rule sha changed")
    df = ev.add_window(ev.load_library(REPO / rule["library"]["path"]), rule)
    wanted = dict(zip(df["event_id"], df["home_team_id"], strict=True))
    scores, _ = ev.load_outcomes(wanted)
    joined = ev.attach_outcomes(df, scores)
    if (joined["season"] >= lc.LOCK_SEASON_MIN).any():
        raise AssertionError("2027 rows in the phase-1 frame")
    return rule, joined


def _shortlist_entry(cid: str) -> dict[str, Any]:
    screen = json.loads(PHASE1_SCREEN.read_text(encoding="utf-8"))
    for s in screen["shortlist"]:
        if s["id"] == cid:
            return s
    raise KeyError(cid)


def v10_pool(rows: pd.DataFrame, market: str) -> tuple[np.ndarray, np.ndarray]:
    pb, _, o = ev.served_prob(rows, market, np.zeros(len(rows)))
    ok = ~np.isnan(o)
    return pb[ok], o[ok]


def cmd_fits(_a: argparse.Namespace) -> int:
    rule, joined = phase1_joined()
    cands = {c.cid: c for c in ev.build_candidates(rule)}
    holdout = json.loads(PHASE1_HOLDOUT.read_text(encoding="utf-8"))
    bt = ev.Boot(joined.loc[joined["window"] == "holdout", "game_date"], 4000, 17)
    out: dict[str, Any] = {"phase1_rule_sha256": PHASE1_RULE_SHA, "members": {}, "arm_b_hist": {}}
    for cid in ("a:spread:V10", "a:total:V10", "a:total:N3", "a:spread:J1"):
        s = _shortlist_entry(cid)
        c = cands[cid]
        k0 = ev.train_const(joined, c)
        fit = ev.fit_cand(c, joined, s["grid"], s["alpha"], rule)
        ch = ev.Choice(s["grid"], s["alpha"], fit, float("nan"))
        res = ev.score(c, ch, joined, "holdout", bt, rule, k0, market=c.market)
        prim = s["primary_metric"]
        pinned = holdout["results"][cid]
        rep = {
            m: {"reproduced": res[m]["point"], "pinned": pinned[m]["point"]}
            for m in (prim, "over_brier" if c.market == "total" else "cover_brier")
            if m in res and m in pinned
        }
        for m, v in rep.items():
            if not math.isclose(v["reproduced"], v["pinned"], rel_tol=1e-9, abs_tol=1e-12):
                refuse(f"{cid} {m} reproduction {v['reproduced']} != pinned {v['pinned']}")
        entry: dict[str, Any] = {
            "grid": s["grid"],
            "alpha": s["alpha"],
            "k0_train_mean_residual": k0,
            "reproduction_of_phase1_holdout_points": rep,
            "fit_window": rule["split"]["train"],
        }
        # per-row SD of the primary diff on the <= 2025-26 holdout (outcome-free for 2026-27; MDE input)
        rows = ev.window_rows(joined, c, c.grids[s["grid"]], "holdout")
        pred = ev.predict_cand(c, fit, rows, c.market)
        if c.kind == "v10":
            tr = ev.window_rows(joined, c, [], "train")
            beta = fit_beta(*v10_pool(tr.df, c.market))
            grid = np.linspace(0.02, 0.98, 49)
            if not np.allclose(beta(grid), fit(grid), atol=1e-9):
                refuse(f"{cid}: kept beta coefficients do not reproduce evaluate.fit_v10")
            entry["beta"] = {"a": beta.a, "b": beta.b, "c": beta.c}
            pb = ev.served_prob(rows.df, c.market, np.zeros(len(rows.y)), k0)[0]
            _, _, o = ev.served_prob(rows.df, c.market, np.zeros(len(rows.y)))
            ok = ~np.isnan(o)
            d = ev.brier_diff(pb[ok], pred[ok], o[ok])
            praw = ev.served_prob(rows.df, c.market, np.zeros(len(rows.y)))[0]
            d_raw = ev.brier_diff(praw[ok], pred[ok], o[ok])
            entry["holdout_row_sd"] = {
                "vs_a1_baseline": float(d.std(ddof=1)),
                "vs_raw_served": float(d_raw.std(ddof=1)),
            }
            entry["holdout_point"] = {"vs_a1_baseline": float(d.mean()), "vs_raw_served": float(d_raw.mean())}
            # ARM B historical pool fit (all <= 2025-26 eligible rows, every window): B at its first anchor
            allr = joined.loc[ev.eligible(joined, c)]
            bh = fit_beta(*v10_pool(allr, c.market))
            out["arm_b_hist"][cid] = {"a": bh.a, "b": bh.b, "c": bh.c, "n_rows": len(allr)}
        else:
            entry["ridge"] = Ridge.from_fit(fit).to_json()
            pb, pc, o = ev.served_prob(rows.df, c.market, pred, k0)
            ok = ~np.isnan(o)
            d_brier = ev.brier_diff(pb[ok], pc[ok], o[ok])
            d_mae = np.abs(rows.y - k0) - np.abs(rows.y - pred)
            entry["holdout_row_sd"] = {"brier": float(d_brier.std(ddof=1)), "mae": float(d_mae.std(ddof=1))}
            entry["holdout_point"] = {"brier": float(d_brier.mean()), "mae": float(d_mae.mean())}
            entry["design_names"] = ev.design(joined.iloc[:1], c.grids[s["grid"]], c, c.market)[1]
            allr = joined.loc[ev.eligible(joined, c)]
            x, _ = ev.design(allr, c.grids[s["grid"]], c, c.market)
            y = allr[ev.y_col(c.target, c.market)].to_numpy(float)
            out["arm_b_hist"][cid] = {
                **Ridge.from_fit(ev.fit_ridge(x, y, float(s["alpha"]))).to_json(),
                "n_rows": len(allr),
            }
        entry["fit_sha256"] = lc.canonical_sha256(
            ev._jsonable({k: entry.get(k) for k in ("beta", "ridge", "k0_train_mean_residual")})
        )
        out["members"][cid] = entry
    write_json(FITS_PATH, out)
    print(
        json.dumps(
            {k: {kk: vv for kk, vv in v.items() if kk not in ("ridge",)} for k, v in out["members"].items()},
            indent=1,
            default=str,
        )
    )
    return 0


# ============================================================================================ N3 build (2026-27)
def _team_side(s: dict[str, Any]) -> dict[str, float]:
    """``build_library.load_team_boxes.side`` copied verbatim (that loader is lock-filtered)."""
    return {
        "team": str(s.get("team_id")),
        "fga": float(s["field_goal_attempts"]),
        "fta": float(s["free_throw_attempts"]),
        "orb": float(s["offensive_rebounds"]),
        "tov": float(s["turnovers"]),
        "pts": float(s["points"]),
    }


def player_box_record(r: dict[str, Any]) -> dict[str, Any]:
    """``build_library.load_player_boxes`` per-file body, copied verbatim (same output shape)."""
    rec: dict[str, Any] = {"d1_vs_d1": bool(r.get("d1_vs_d1"))}
    for s in ("home", "away"):
        t = r.get(s) or {}
        if not t.get("player_box_available"):
            rec[s] = None
            continue
        sums: Counter = Counter()
        players = []
        for p in t.get("players") or []:
            if not p.get("has_stats") or p.get("did_not_play"):
                continue
            for k in ("fga", "fta", "fgm", "ftm", "fg3a", "fg3m", "oreb", "dreb", "stl", "blk", "tov", "pf"):
                sums[k] += int(p.get(k) or 0)
            mins = float(p.get("minutes") or 0)
            sums["minutes"] += mins
            usage = (
                float(p.get("fga") or 0) + lc.FT_WEIGHT * float(p.get("fta") or 0) + float(p.get("tov") or 0)
            )
            players.append((str(p.get("athlete_id")), mins, bool(p.get("starter")), usage))
        tot = t.get("totals") or {}
        tot_fga, tot_fta = _float(tot.get("fga")), _float(tot.get("fta"))
        rec[s] = {
            "team": str(t.get("team_id")),
            "sums": dict(sums),
            "tot_fga": tot_fga,
            "tot_fta": tot_fta,
            "tot_pts": _float(tot.get("points")),
            "complete": tot_fga is not None
            and tot_fta is not None
            and sums.get("fga", 0) == tot_fga
            and sums.get("fta", 0) == tot_fta,
            "tot_orb": _float(tot.get("oreb")),
            "tot_tov": _float(tot.get("tov")),
            "tot_stl": _float(tot.get("stl")),
            "tot_blk": _float(tot.get("blk")),
            "tot_pf": _float(tot.get("pf")),
            "players": players,
        }
    return rec


def event_from_player_box(r: dict[str, Any], conf_game: dict[str, bool]) -> dict[str, Any] | None:
    """A ``build_library.load_events`` event dict from a final ESPN player-box file (2026-27 has no
    research scoreboard with box stats; the player-box totals block carries the same ESPN team totals)."""
    if not str(r.get("status_detail") or "").startswith("Final"):
        return None
    side = {}
    for s in ("home", "away"):
        t = r.get(s) or {}
        tot = t.get("totals") or {}
        if tot.get("points") is None:
            return None
        side[s] = {
            "team": str(t.get("team_id")),
            "name": t.get("team_name"),
            "conf": str(t.get("conference_id") or ""),
            "pts": float(tot["points"]),
            "fgm": _float(tot.get("fgm")),
            "fga": _float(tot.get("fga")),
            "tpm": _float(tot.get("fg3m")),
            "tpa": _float(tot.get("fg3a")),
            "ftm": _float(tot.get("ftm")),
            "fta": _float(tot.get("fta")),
            "reb": _float(tot.get("reb")),
        }
    eid = str(r["event_id"])
    start = str(r["event_start_utc"])
    return {
        "eid": eid,
        "season": int(r["season_year"]),
        "day": et_day(start),
        "start": start,
        "neutral": bool(r.get("neutral")),
        "conf_game": bool(conf_game.get(eid, False)),
        "home": side["home"],
        "away": side["away"],
    }


def load_2027_history(opt_in: bool, last_day: str) -> tuple[list[dict], dict, dict, dict[str, str]]:
    require_opt_in(opt_in, "2026-27 prior-game box scores")
    conf_game = {}
    for rec in read_jsonl(EXT_SCOREBOARD):
        for e in rec.get("events") or []:
            conf_game[str(e["event_id"])] = bool(e.get("conference_competition"))
    events, pboxes, boxes = [], {}, {}
    digest = hashlib.sha256()
    for d in sorted(SERVING_PBOXES.iterdir()):
        if not d.is_dir() or not (SEASON_2027_FIRST_DAY <= d.name <= last_day):
            continue
        for f in sorted(d.glob("*.json")):
            raw = f.read_bytes()
            digest.update(f.name.encode() + raw)
            r = json.loads(raw)
            if int(r.get("season_year") or 0) != 2027:
                continue
            e = event_from_player_box(r, conf_game)
            if e is None or e["day"] > last_day:
                continue
            events.append(e)
            pboxes[e["eid"]] = player_box_record(r)
    bdig = hashlib.sha256()
    for d in sorted(SERVING_BOXES.iterdir()):
        if not d.is_dir() or not (SEASON_2027_FIRST_DAY <= d.name <= last_day):
            continue
        for f in sorted(d.glob("*.json")):
            raw = f.read_bytes()
            bdig.update(f.name.encode() + raw)
            r = json.loads(raw)
            if r.get("status") != "completed":
                continue
            try:
                boxes[str(r["event_id"])] = {"home": _team_side(r["home"]), "away": _team_side(r["away"])}
            except (KeyError, TypeError, ValueError):
                continue
    return (
        events,
        boxes,
        pboxes,
        {
            "data/features/ncaab/player_boxes/(2026-27)": digest.hexdigest(),
            "data/features/ncaab/boxscores/(2026-27)": bdig.hexdigest(),
        },
    )


def season_2026_finals() -> tuple[dict, dict, set[str]]:
    """2025-26 end-of-season ratings (2026 finals were never cached: phase 1's LAST_FINALS_SEASON = 2025)."""
    import build_library as bl

    code = sha_file(LAB / "build_library.py")[:10] + sha_file(LAB / "lab_common.py")[:6]
    cache = PHASE1_CACHE / code
    fin25 = pickle.loads((cache / "finals_2025.pkl").read_bytes())
    fin26_path = REPO / "data" / "research" / "ncaab_market" / "forward_261127" / f"finals_2026_{code}.pkl"
    if fin26_path.exists():
        obj = pickle.loads(fin26_path.read_bytes())
        return obj["fin26"], fin25, set(obj["d1"])
    digests: dict[str, str] = {}
    events = [e for e in bl.load_events(digests).values() if e["season"] == 2026]
    boxes = bl.load_team_boxes(digests)
    pboxes = bl.load_player_boxes(digests, bl.LAB_DATA / "cache")
    rule = json.loads((LAB / "rule_feature_lab_261127.json").read_text(encoding="utf-8"))
    orb = rule["fixed_definitions"]["orb_tov"]
    S = bl.Season(2026, events, boxes, pboxes, orb)
    fin26 = bl.season_finals(S, fin25)
    fin26_path.parent.mkdir(parents=True, exist_ok=True)
    fin26_path.write_bytes(pickle.dumps({"fin26": fin26, "d1": S.d1}))
    return fin26, fin25, set(S.d1)


def pit_cut(day: str, decision: datetime, S: Any) -> str:
    """Latest history cut day <= ``day`` such that every 2026-27 history game (Eastern day < cut) had ended
    (tip + GAME_LENGTH_H) by the decision time. The 00:30 ET run decides before the previous evening's late
    tips end, so its cut steps back one day (finished games of that day are dropped too: conservative)."""
    ends = defaultdict(lambda: datetime.min.replace(tzinfo=UTC))
    for x in S.games:
        ends[x["day"]] = max(ends[x["day"]], parse_utc(x["start"]) + timedelta(hours=GAME_LENGTH_H))
    cut = day
    for _ in range(7):
        last = max((t for d, t in ends.items() if d < cut), default=None)
        if last is None or last <= decision:
            return cut
        cut = (datetime.fromisoformat(cut) - timedelta(days=1)).date().isoformat()
    return cut


def build_n3(rows: list[dict[str, Any]], opt_in: bool) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """2026-27 N3 rows through ``build_library.Season`` / ``build_season_rows``, history cut at the decision.

    D1 set: teams D1 in 2025-26 (``Season.d1`` of 2026; the >= 8-game rule is season-final and early 2026-27
    teams have 6-7 games). History: 2026-27 games on Eastern days strictly before min(decision day, game
    day). Fail closed: any null N3 input -> NO_CALL_N3_MISSING."""
    import build_library as bl

    fin26, fin25, d1 = season_2026_finals()
    events, boxes, pboxes, dig = load_2027_history(opt_in, LAST_GAME_DAY)
    rule = json.loads((LAB / "rule_feature_lab_261127.json").read_text(encoding="utf-8"))
    orb = rule["fixed_definitions"]["orb_tov"]
    keep = [e for e in events if e["home"]["team"] in d1 and e["away"]["team"] in d1]
    saved = bl.D1_MIN_GAMES
    bl.D1_MIN_GAMES = 1  # D1 membership is fixed by the 2025-26 set above, not the season-final count
    try:
        S = bl.Season(2027, keep, boxes, pboxes, orb)
    finally:
        bl.D1_MIN_GAMES = saved
    cb = bl.load_cbbd(2027)
    arenas = bl.load_arenas({})
    starts = {e["eid"]: e["start"] for e in keep}
    cohort, meta = [], {}
    for r in rows:
        if r["model_id"] != "ncaab-total-v6" or r.get("no_call") or not r.get("espn_event_id"):
            continue
        cut = pit_cut(min(r["game_day"], r["decision_day"]), parse_utc(r["created_at_utc"]), S)
        eid = r["espn_event_id"]
        th, ta = r["espn_home_team_id"], r["espn_away_team_id"]
        key = f"{eid}|{cut}"
        meta[r["pick_id"]] = key
        cohort.append(
            {
                "eid": key,
                "day": cut,
                "home": th,
                "away": ta,
                "neutral": bool(r.get("espn_neutral")),
                "conf_game": bool(r.get("espn_conference_competition")),
                "identity": {
                    "event_id": eid,
                    "season": 2027,
                    "game_date": r["game_day"],
                    "history_cut_day": cut,
                },
            }
        )
    uniq = list({c["eid"]: c for c in cohort}.values())
    built = bl.build_season_rows(S, uniq, fin26, fin25, {}, arenas, cb)
    by_key = {f"{b['event_id']}|{b['history_cut_day']}": b for b in built}
    n3_cols = rule["design_columns"]["N3"]["total"][:-1]
    out, stats = [], Counter()
    for r in rows:
        key = meta.get(r["pick_id"])
        if key is None:
            continue
        b = by_key.get(key)
        rec = {
            "pick_id": r["pick_id"],
            "espn_event_id": r["espn_event_id"],
            "history_cut_day": key.split("|")[1],
        }
        if b is None:
            rec["no_call"] = "NO_CALL_N3_TEAM_NOT_RATED"
        else:
            vals = {c: b.get(c) for c in n3_cols}
            rec.update(vals)
            rec["n_box_min"] = b.get("n_box_min")
            if any(v is None or (isinstance(v, float) and math.isnan(v)) for v in vals.values()):
                rec["no_call"] = "NO_CALL_N3_MISSING"
            else:
                # PIT: every history game had ended (tip + GAME_LENGTH_H) before the decision
                cut = rec["history_cut_day"]
                last = max((parse_utc(starts[x["eid"]]) for x in S.games if x["day"] < cut), default=None)
                if last is not None and last + timedelta(hours=GAME_LENGTH_H) > parse_utc(
                    next(x for x in rows if x["pick_id"] == r["pick_id"])["created_at_utc"]
                ):
                    rec["no_call"] = "NO_CALL_N3_HISTORY_NOT_ENDED"
                else:
                    rec["miss_N3"] = 0.0
        stats[rec.get("no_call") or "OK"] += 1
        out.append(rec)
    manifest = {
        "d1_set_2026": len(d1),
        "events_2027_d1_vs_d1": len(keep),
        "season_2027_teams_rated": S.n,
        "box_ok_games": int(S.box_ok.sum()),
        "status": dict(stats),
        "input_sha256": dig,
        "orb_tov_source": dict(S.orb_source),
        "cbbd_2027_cached": bool(cb.get("polls") or cb.get("players")),
    }
    return out, manifest


def cmd_n3_build(a: argparse.Namespace) -> int:
    rows = read_jsonl(ROWS_PATH)
    out, manifest = build_n3(rows, a.allow_2027_history)
    write_jsonl(N3_PATH, out)
    manifest["n3_rows_sha256"] = sha_file(N3_PATH)
    manifest["forward_rows_sha256"] = sha_file(ROWS_PATH)
    write_json(N3_MANIFEST, manifest)
    print(json.dumps(manifest, indent=1, default=str))
    return 0


# ============================================================================================ frame
MEMBERS = ("a:spread:V10", "a:total:V10", "a:spread:J1", "a:total:N3")
ARM_B_PRIMARY = "B:a:total:V10"
J1_NO_CALL = "NO_CALL_J1_DATA_GAP"


def load_frame() -> pd.DataFrame:
    """Forward rows + N3 features, both checked against their committed manifests."""
    man = json.loads(ROWS_MANIFEST.read_text(encoding="utf-8"))
    if sha_file(ROWS_PATH) != man["rows_sha256"]:
        refuse("forward_rows.jsonl differs from its manifest")
    n3m = json.loads(N3_MANIFEST.read_text(encoding="utf-8"))
    if sha_file(N3_PATH) != n3m["n3_rows_sha256"] or n3m["forward_rows_sha256"] != man["rows_sha256"]:
        refuse("n3_forward_features.jsonl differs from its manifest")
    df = pd.DataFrame(read_jsonl(ROWS_PATH))
    n3 = pd.DataFrame(read_jsonl(N3_PATH)).rename(columns={"no_call": "n3_no_call"})
    n3 = n3.drop(columns=["espn_event_id"])
    df = df.merge(n3, on="pick_id", how="left")
    df["decision_utc"] = df["created_at_utc"].map(parse_utc)
    df["tip_utc"] = df["event_start_utc"].map(parse_utc)
    return df


def member_mask(df: pd.DataFrame, member: str) -> np.ndarray:
    ok = df["no_call"].isna().to_numpy()
    if member in ("a:spread:V10",):
        return ok & (df["model_id"] == "ncaab-spread-v7").to_numpy()
    if member in ("a:total:V10", ARM_B_PRIMARY):
        return ok & (df["model_id"] == "ncaab-total-v6").to_numpy()
    if member == "a:total:N3":
        return ok & (df["model_id"] == "ncaab-total-v6").to_numpy() & df["n3_no_call"].isna().to_numpy()
    if member == "a:spread:J1":
        return np.zeros(len(df), bool)  # NO_CALL: 2026-27 N7/N8 PIT player features and N13/N15 CBBD absent
    raise KeyError(member)


def _z(q: float) -> float:
    from scipy import stats

    return float(stats.norm.ppf(q))


def mde(sd: float, n: int, k: int = K_FAMILY, power: float = 0.80, two_sided: bool = False) -> float | None:
    if n <= 1 or not math.isfinite(sd):
        return None
    alpha = 0.05 / k / (2 if two_sided else 1)
    return (_z(1 - alpha) + _z(power)) * sd / math.sqrt(n)


# ============================================================================================ coverage
def cmd_coverage(_a: argparse.Namespace) -> int:
    df = load_frame()
    fits = json.loads(FITS_PATH.read_text(encoding="utf-8"))
    out: dict[str, Any] = {
        "outcome_free": True,
        "forward_rows_sha256": sha_file(ROWS_PATH),
        "n3_rows_sha256": sha_file(N3_PATH),
        "k_family": K_FAMILY,
        "alpha_one_sided_bonferroni": 0.05 / K_FAMILY,
        "power": 0.80,
        "n_min_dates": N_MIN_DATES,
        "members": {},
    }
    for member in (*MEMBERS, ARM_B_PRIMARY):
        m = member_mask(df, member)
        sub = df.loc[m]
        days = sorted(set(sub["game_day"]))
        rec: dict[str, Any] = {
            "n_rows_pre_join": int(m.sum()),
            "n_game_dates": len(days),
            "date_range": [days[0], days[-1]] if days else None,
            "n_events": int(sub["espn_event_id"].nunique()) if len(sub) else 0,
        }
        if member == "a:spread:J1":
            rec["no_call"] = J1_NO_CALL
            rec["reason"] = (
                "J1's design includes N7/N8 (2026-27 PIT player features: none built) and N13/N15 (CBBD 2027 "
                "roster / AP poll: not cached; fetching is new scraping). Whole groups would be imputed, which "
                "is not the fitted model; fail closed."
            )
            rec["mde"] = None
            rec["phase1_effect"] = fits["members"][member]["holdout_point"]["mae"]
        elif member == ARM_B_PRIMARY:
            sd = arm_b_sd_outcome_free(df.loc[m], fits)
            rec["paired_sd_proxy"] = sd
            rec["mde"] = mde(sd, int(m.sum()), two_sided=True)
            rec["effect_bar"] = fits["members"]["a:total:V10"]["holdout_point"]["vs_a1_baseline"]
            rec["sd_source"] = (
                "outcome-free proxy: sqrt(mean((pA - pB_hist)^2 * 4 p (1 - p))) on forward rows"
            )
        else:
            f = fits["members"][member]
            key = "vs_a1_baseline" if "V10" in member else "brier"
            sd, eff = f["holdout_row_sd"][key], f["holdout_point"][key]
            rec.update(
                primary_metric="cover_brier" if "spread" in member else "over_brier",
                holdout_row_sd=sd,
                phase1_effect=eff,
                mde=mde(sd, int(m.sum())),
                n_needed_for_mde_eq_effect=math.ceil(((_z(1 - 0.05 / K_FAMILY) + _z(0.8)) * sd / eff) ** 2),
            )
            rec["effect_bar"] = eff
        bar = rec.get("effect_bar")
        rec["insufficient_n_pre_join"] = bool(
            rec["n_rows_pre_join"] == 0
            or len(days) < N_MIN_DATES
            or rec.get("mde") is None
            or (bar is not None and rec["mde"] > bar)
        )
        out["members"][member] = rec
    write_json(COVERAGE_PATH, out)
    COVERAGE_MD.write_text(render_coverage_md(out), encoding="utf-8")
    print(COVERAGE_MD.read_text(encoding="utf-8"))
    return 0


def arm_b_sd_outcome_free(sub: pd.DataFrame, fits: dict[str, Any]) -> float:
    fa = fits["members"]["a:total:V10"]["beta"]
    fb = fits["arm_b_hist"]["a:total:V10"]
    p = sub["p_home_or_over_served"].to_numpy(float)
    pa, pb = Beta(fa["a"], fa["b"], fa["c"])(p), Beta(fb["a"], fb["b"], fb["c"])(p)
    return float(np.sqrt(np.mean((pa - pb) ** 2 * 4 * p * (1 - p)))) if len(p) else float("nan")


def _fmt(x: Any, nd: int = 4) -> str:
    if x is None:
        return "n/a"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def render_coverage_md(c: dict[str, Any]) -> str:
    lines = [
        "# NCAAB forward read 2026-27: outcome-free coverage and MDE (quick 261127-fwd-ncaab-forward-read)",
        "",
        "Written before any 2026-27 target outcome is joined. n is the pre-join row count (pushes and games",
        (
            "without a local final drop out at the join). MDE: one-sided Bonferroni alpha 0.05/K, K = "
            f"{c['k_family']}, power 80%, per-row SD from the <= 2025-26 phase-1 holdout, no cluster inflation"
        ),
        "(the date-clustered CI will be wider). ARM B is two-sided.",
        "",
        "| Member | n rows | dates | range | per-row SD | MDE | phase-1 effect (bar) | n for MDE = bar | pre-join |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for k, r in c["members"].items():
        rng = "-" if not r["date_range"] else f"{r['date_range'][0]} .. {r['date_range'][1]}"
        sd = r.get("holdout_row_sd", r.get("paired_sd_proxy"))
        lines.append(
            f"| {k} | {r['n_rows_pre_join']} | {r['n_game_dates']} | {rng} | {_fmt(sd)} | {_fmt(r.get('mde'))} | "
            f"{_fmt(r.get('effect_bar'))} | {r.get('n_needed_for_mde_eq_effect', '-')} | "
            f"{'INSUFFICIENT-N' if r['insufficient_n_pre_join'] else 'powered'} |"
        )
    lines += [
        "",
        f"INSUFFICIENT-N rule (pinned): n = 0, or fewer than {c['n_min_dates']} Eastern game dates, or MDE above",
        "the bar. It takes precedence over the CI: an underpowered member is INSUFFICIENT-N even if its",
        "adjusted bound clears 0 (then reported as an underpowered positive, never a confirmation).",
        "",
        "J1: " + c["members"]["a:spread:J1"].get("reason", ""),
        "",
    ]
    return "\n".join(lines)


# ============================================================================================ addendum pin
def build_addendum() -> dict[str, Any]:
    fits = json.loads(FITS_PATH.read_text(encoding="utf-8"))
    rows_man = json.loads(ROWS_MANIFEST.read_text(encoding="utf-8"))
    n3_man = json.loads(N3_MANIFEST.read_text(encoding="utf-8"))
    return {
        "id": "ncaab-forward-261127-addendum-1",
        "extends_rule": {"id": "ncaab-feature-lab-rule-1", "sha256": PHASE1_RULE_SHA, "amendment": "A1"},
        "quick_task": "261127-fwd-ncaab-forward-read",
        "date": "2026-11-27",
        "operator_go_ahead": {
            "quote": "NO IM TELLING U TO TEST ON 26-27 SETTLED GAMES",
            "date": "2026-11-27",
            "supersedes_reading": "phase 1 read 'NO TEST ON SETTLED 26-27 GAMES' as a ban; it was a go-ahead",
        },
        "seal_spend": (
            "Protocol 261120 sealed season 2027 (2026-27) as its confirmation window (OUTCOME_JOIN_2027 = no). "
            "This read SPENDS the 2026-27 games with Eastern game day <= 2026-11-26 (one logged read). The "
            "phase-1 rule JSON, its stamp, its guards and lab_common.is_locked stay unedited; 2026-27 data "
            "enters only through forward.py's own loaders behind --allow-2027-history / --allow-2027-outcomes."
        ),
        "family": {
            "K": K_FAMILY,
            "members": [
                "a:spread:V10 (cover Brier, ARM A frozen fit)",
                "a:total:V10 (over Brier, ARM A frozen fit)",
                "a:spread:J1 (margin MAE, ARM A frozen fit)",
                "a:total:N3 (over Brier only, ARM A frozen fit)",
                "B:a:total:V10 (ARM B walk-forward vs ARM A, over Brier, two-sided)",
            ],
            "multiplicity": "Holm over the K = 5 p-values (members one-sided, ARM B two-sided); J1 at p = 1 if n = 0",
            "everything_else": "DESCRIPTIVE only and labelled so (ARM B contrasts other than total V10, MAE, raw-served deltas, ROI, CLV, extras)",
            "arm_b_primary_choice": (
                "a:total:V10 was pre-named as the single ARM B contrast because it is the only member with >= "
                f"{N_MIN_DATES} forward game dates (spread v7 rows from 2026-11-21 span 5 dates); chosen outcome-free"
            ),
        },
        "arm_a_frozen_fits": {
            "definition": (
                "the exact phase-1 holdout fits: train window game_date < 2023-12-18, grid/alpha from "
                "validation_screen.json's shortlist; refit with the identical code (fits were not persisted), "
                "reproducing holdout.json's points to 1e-9 (a reproduction of an already-read holdout, not a new read)"
            ),
            "frozen_fits_sha256": sha_file(FITS_PATH),
            "fit_sha256": {k: v["fit_sha256"] for k, v in fits["members"].items()},
            "k0_a1_intercepts": {k: v["k0_train_mean_residual"] for k, v in fits["members"].items()},
            "no_refit_no_threshold_on_2026_27": True,
        },
        "arm_b_walk_forward": {
            "same_code": "V10: identical beta estimator; N3: evaluate.fit_ridge at the shortlisted alpha 1.0; no tuning",
            "pool": (
                "all <= 2025-26 phase-1 library rows eligible for the member (every window: train, validation, "
                "holdout) PLUS forward first-sighting rows of the same member whose tip + "
                f"{GAME_LENGTH_H:g} h (game end) + {ARM_B_BUFFER_H:g} h buffer <= the refit anchor"
            ),
            "anchors": f"daily at {ARM_B_ANCHOR_UTC_HOUR:02d}:00 UTC; a row is scored with the latest anchor <= its decision time",
            "never_on_scored_game": "the scored row's tip is after its decision >= its anchor, so it is never in its own pool",
            "2026_27_rows_in_pool": "only forward ledger rows (the served probability exists only there), not every 2026-27 game",
            "arm_b_hist_fit_sha256": lc.canonical_sha256(ev._jsonable(fits["arm_b_hist"])),
        },
        "rows": {
            "baseline": (
                "what was SERVED: Flat-tier first sighting per (model, event, market, selection) among "
                "archived_two_sided_bbo rows; spread ncaab-spread-v7 from 2026-11-21 only (never v6-id rows), "
                "total ncaab-total-v6, moneyline ncaab-moneyline-v7m; Eastern game day <= 2026-11-26; first "
                "sighting before tip; events with any archived NCAAB row (2026-11-18 collision) excluded"
            ),
            "forward_rows_sha256": rows_man["rows_sha256"],
            "n3_rows_sha256": n3_man["n3_rows_sha256"],
            "espn_mapping": "team identity (unordered name pair) on the Eastern game day; unmatched/ambiguous -> NO_CALL",
            "served_probability": (
                "the row's serving_probability, re-oriented to home cover / over before any map; recomputed from "
                "expected_margin + margin_scale (t8) or expected_total + effective_total_sd (normal) at the row's "
                f"own line; |diff| > {REPRO_TOL} -> NO_CALL_SERVED_NOT_REPRODUCED (max seen 0.00018)"
            ),
            "metric_line": "the row's own decision line (Polymarket), not the ESPN close",
            "stale_close_filter": "clv_exclusions.is_pre_fix_ncaab_close applies to stored closes; this read never uses a stored close",
        },
        "metrics": {
            "baseline": "A1: served mean + frozen k0 (spread +0.066 points, total -1.787 points) at served scale/dist; raw served = labelled companion",
            "a:spread:V10": "cover Brier(A1 baseline) - Brier(V10(p_served)); outcome = home margin > home line, push excluded",
            "a:total:V10": "over Brier(A1 baseline) - Brier(V10(p_served)); outcome = total > line, push excluded",
            "a:total:N3": "over Brier(A1 baseline) - Brier(served + N3 adjustment); over Brier only",
            "a:spread:J1": "margin MAE; NO_CALL on every row (data gap), INSUFFICIENT-N with n = 0",
            "B:a:total:V10": "Brier(ARM A V10) - Brier(ARM B V10), paired on the same rows; > 0 means B better",
            "ci": "date-clustered bootstrap (Eastern game day), 4000 resamples, seed 17 (phase-1 Boot)",
        },
        "verdicts": {
            "member": "CONFIRMED-FORWARD iff Holm-adjusted one-sided p < 0.05 (K = 5) and not INSUFFICIENT-N; else NOT-CONFIRMED",
            "arm_b": "B-BETTER / A-BETTER iff Holm-adjusted two-sided p < 0.05 with that sign; else NO-DIFFERENCE; INSUFFICIENT-N first",
            "insufficient_n": f"n = 0, or < {N_MIN_DATES} Eastern game dates, or MDE (alpha 0.05/K, power 80%) above the bar; takes precedence over the CI",
            "bars": "members: the phase-1 holdout point effect; ARM B: the phase-1 total V10 gain 0.0072",
            "provisional": "every member is PROVISIONAL: phase-1 holdouts overlapping earlier grids were already read",
        },
        "pit": {
            "n3_history": (
                "2026-27 games on Eastern days strictly before the cut; cut = min(decision day, game day), stepped "
                f"back a day while any history game had not ended (tip + {GAME_LENGTH_H:g} h) by the decision"
            ),
            "n3_d1_set": "teams D1 in 2025-26 (Season.d1 of 2026); 2026 finals computed from 2025-26 data with the phase-1 code",
            "n3_sources": "data/features/ncaab/player_boxes + boxscores (ESPN finals, backfilled: observed_at is fetch time, finals are immutable)",
            "fail_closed": "any null N3 input -> NO_CALL (stricter than phase-1 imputation)",
        },
        "plumbing": {
            "check": "residual (actual - served mean) shuffled within game date per market, seeds 1-5, after the read-log line and join",
            "candidates": "a:spread:V10, a:total:V10, a:total:N3, B:a:total:V10 (V10 counts like any candidate)",
            "pass": "plain 95% CI excludes 0 in the favourable direction (ARM B: either direction)",
            "stop": f"> {LEAK_SHARE:.0%} of candidate-seeds pass -> LEAK_SUSPECT, no real scoring",
        },
        "descriptive_extras": {
            "1_calibrator": "every forward row's calibration_method; current calibrator files read read-only for their champion_method only (applying today's file to past rows would be a PIT error)",
            "2_roi": "first-sighting taker-fee-netted ROI per model (flat $1 at the ask, fee 0.07 p (1 - p)), plus V10-gated (V10 side prob > ask + fee) and N3-gated subsets",
            "3_clv": "close = last two-sided snapshot of the same slug and token side observed after the decision and before tip; stale if > 120 min before tip (excluded); CLV = close mid - ask (and net of fee)",
        },
        "disclosures": [
            (
                "Pre-pin schema probe (2026-11-27, this executor) printed one settled 2026-11-27 spread v7 row's "
                "full payload, including pnl_units, status and settle time (scores were redacted). That game day "
                "(11-27) is outside this read's window."
            ),
            "Phase-1 V10 beta coefficients are about 0.06 on both terms: V10 maps served probabilities close to 50%.",
        ],
        "read_log": "outputs/ncaab/forward_261127/read_log.jsonl (one line; outputs/ncaab/research_261120/read_log.jsonl is not touched)",
        "price_format": "percent or cents only",
    }


def cmd_pin(_a: argparse.Namespace) -> int:
    add = build_addendum()
    ADDENDUM_PATH.write_text(json.dumps(add, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    sha = lc.canonical_sha256(json.loads(ADDENDUM_PATH.read_text(encoding="utf-8")))
    STAMP_PATH.write_text(f"{sha}  addendum_forward_261127.json\n", encoding="utf-8")
    print(sha)
    return 0


def build_a2(addendum1_sha: str) -> dict[str, Any]:
    return {
        "id": "ncaab-forward-261127-addendum-A2",
        "amends": {"id": "ncaab-forward-261127-addendum-1", "sha256": addendum1_sha, "commit": "b25719ae"},
        "date": "2026-11-27",
        "pre_join": (
            "made BEFORE any 2026-27 target outcome was joined: no read_log.jsonl line exists; the trigger is a "
            "dry run of the read pipeline on SYNTHETIC outcomes (served mean + scale x t8 noise), not real data"
        ),
        "change": (
            "plumbing.candidates = a:spread:V10, a:total:V10, a:total:N3 (the ARM A members); the leak share and "
            "the > 10% stop rule count these 15 candidate-seeds only. B:a:total:V10's shuffled result is still "
            "computed and reported, but not counted"
        ),
        "reason": (
            "ARM B is a paired contrast of two calibration maps (A and walk-forward B). Under any within-date "
            "residual permutation its expected Brier difference is (pA - pB)(pA + pB - 2 E[o]), not 0, so its "
            "'pass' tracks the realized base rate, not leakage: on 4 synthetic outcome sets it passed 5/5, 0/5, "
            "5/5, 0/5 seeds, which alone would stop the read at LEAK_SUSPECT half the time. ARM B leakage is "
            "guarded instead by the walk-forward cutoff (unit test: flipping outcomes of games not ended by the "
            "anchor never changes an ARM B prediction)"
        ),
        "unchanged": "everything else in addendum-1: K = 5 family, verdict rules, MDE rule, rows, fits, metrics",
        "one_shot": "the read log stays keyed on addendum-1's sha; the read line records both shas",
    }


def cmd_pin_a2(_a: argparse.Namespace) -> int:
    a2 = build_a2(addendum_sha())
    A2_PATH.write_text(json.dumps(a2, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    sha = lc.canonical_sha256(json.loads(A2_PATH.read_text(encoding="utf-8")))
    A2_STAMP.write_text(f"{sha}  addendum_forward_261127_A2.json\n", encoding="utf-8")
    print(sha)
    return 0


def a2_sha() -> str:
    sha = lc.canonical_sha256(json.loads(A2_PATH.read_text(encoding="utf-8")))
    if sha != A2_STAMP.read_text(encoding="utf-8").split()[0]:
        refuse("amendment A2 sha differs from its stamp")
    if json.loads(A2_PATH.read_text(encoding="utf-8"))["amends"]["sha256"] != addendum_sha():
        refuse("amendment A2 does not amend this addendum")
    return sha


def addendum_sha() -> str:
    return lc.canonical_sha256(json.loads(ADDENDUM_PATH.read_text(encoding="utf-8")))


def cmd_verify_pin(_a: argparse.Namespace) -> int:
    sha = addendum_sha()
    stamp = STAMP_PATH.read_text(encoding="utf-8").split()[0]
    ok = sha == stamp
    print(f"{'OK' if ok else 'MISMATCH'} {sha}")
    return 0 if ok else 1


def _git(args: list[str]) -> bool:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, check=False).returncode == 0


def guard_read(git: Callable[[list[str]], bool] | None = _git) -> str:
    sha = addendum_sha()
    if sha != STAMP_PATH.read_text(encoding="utf-8").split()[0]:
        refuse("addendum sha differs from its stamp")
    add = json.loads(ADDENDUM_PATH.read_text(encoding="utf-8"))
    if add["rows"]["forward_rows_sha256"] != sha_file(ROWS_PATH):
        refuse("forward rows differ from the pinned sha")
    if add["rows"]["n3_rows_sha256"] != sha_file(N3_PATH):
        refuse("N3 rows differ from the pinned sha")
    if add["arm_a_frozen_fits"]["frozen_fits_sha256"] != sha_file(FITS_PATH):
        refuse("frozen fits differ from the pinned sha")
    a2_sha()
    if git is not None:
        for rel in (
            ADDENDUM_REL,
            STAMP_REL,
            A2_REL,
            A2_STAMP_REL,
            "outputs/ncaab/forward_261127/coverage_mde.json",
        ):
            if not git(["ls-files", "--error-unmatch", rel]) or not git(
                ["diff", "--quiet", "HEAD", "--", rel]
            ):
                refuse(f"{rel} is not committed clean (pin and coverage must be committed before the join)")
    return sha


# ============================================================================================ outcomes
def index_final_scores(last_day: str = LAST_GAME_DAY) -> dict[str, dict[str, Any]]:
    """ESPN finals by event id from the locally ingested 2026-27 box trees (no new fetch)."""
    out: dict[str, dict[str, Any]] = {}
    for d in sorted(SERVING_BOXES.iterdir()):
        if not d.is_dir() or not (SEASON_2027_FIRST_DAY <= d.name <= last_day):
            continue
        for f in d.glob("*.json"):
            r = json.loads(f.read_bytes())
            if r.get("status") != "completed":
                continue
            out[str(r["event_id"])] = {
                "box": {
                    norm_name(r["home"]["team_name"]): float(r["home"]["points"]),
                    norm_name(r["away"]["team_name"]): float(r["away"]["points"]),
                }
            }
    for d in sorted(SERVING_PBOXES.iterdir()):
        if not d.is_dir() or not (SEASON_2027_FIRST_DAY <= d.name <= last_day):
            continue
        for f in d.glob("*.json"):
            r = json.loads(f.read_bytes())
            if not str(r.get("status_detail") or "").startswith("Final"):
                continue
            try:
                pts = {
                    norm_name(r[s]["team_name"]): float(r[s]["totals"]["points"]) for s in ("home", "away")
                }
            except (KeyError, TypeError, ValueError):
                continue
            out.setdefault(str(r["event_id"]), {})["pbox"] = pts
    return out


def join_outcomes(
    df: pd.DataFrame, finals: dict[str, dict[str, Any]], opt_in: bool
) -> tuple[pd.DataFrame, Counter]:
    """Home/away points in LEDGER orientation by team name; conflicting sources -> no outcome."""
    require_opt_in(opt_in, "2026-27 target-game outcomes")
    hp, ap, stats = [], [], Counter()
    for r in df.itertuples():
        rec = finals.get(str(r.espn_event_id)) if r.espn_event_id else None
        h, a = norm_name(r.home_team), norm_name(r.away_team)
        cand = [
            src for src in ((rec or {}).get("box"), (rec or {}).get("pbox")) if src and h in src and a in src
        ]
        if not cand:
            hp.append(np.nan), ap.append(np.nan)
            stats["no_local_final"] += 1
            continue
        pairs = {(src[h], src[a]) for src in cand}
        if len(pairs) != 1:
            hp.append(np.nan), ap.append(np.nan)
            stats["conflicting_sources"] += 1
            continue
        ((x, y),) = pairs
        hp.append(x), ap.append(y)
        stats["joined"] += 1
    d = df.copy()
    d["pts_home"], d["pts_away"] = hp, ap
    d["actual_margin"] = d["pts_home"] - d["pts_away"]
    d["actual_total"] = d["pts_home"] + d["pts_away"]
    return d, stats


# ============================================================================================ scoring
def outcome_vec(d: pd.DataFrame, market: str, actual: np.ndarray | None = None) -> np.ndarray:
    line = d["line_home"].to_numpy(float)
    if actual is None:
        actual = d["actual_margin" if market == "spread" else "actual_total"].to_numpy(float)
    return np.where(
        np.isnan(actual), np.nan, np.where(actual > line, 1.0, np.where(actual < line, 0.0, np.nan))
    )


def p_at(d: pd.DataFrame, shift: np.ndarray | float) -> np.ndarray:
    mu = d["mu"].to_numpy(float) + shift
    return ev.p_above_line(
        mu, d["scale"].to_numpy(float), d["line_home"].to_numpy(float), d["dist"].to_numpy()
    )


def n3_design(d: pd.DataFrame, fits: dict[str, Any]) -> np.ndarray:
    rule = json.loads((LAB / "rule_feature_lab_261127.json").read_text(encoding="utf-8"))
    c = next(x for x in ev.build_candidates(rule) if x.cid == "a:total:N3")
    x, names = ev.design(d.assign(served_mu_total=d["mu"]), c.grids["single"], c, "total")
    if names != fits["members"]["a:total:N3"]["design_names"]:
        raise AssertionError(f"N3 design names {names} differ from the frozen fit")
    return x


def anchor_of(t: datetime) -> datetime:
    a = t.astimezone(UTC).replace(hour=ARM_B_ANCHOR_UTC_HOUR, minute=0, second=0, microsecond=0)
    return a if a <= t else a - timedelta(days=1)


def arm_b_pool_mask(tips: np.ndarray, anchor: datetime) -> np.ndarray:
    """Forward rows whose game had ended (tip + GAME_LENGTH_H) plus the buffer by the refit anchor."""
    lag = timedelta(hours=GAME_LENGTH_H + ARM_B_BUFFER_H)
    return np.array([t + lag <= anchor for t in tips], bool)


def arm_b_predict(
    decisions: np.ndarray,
    tips: np.ndarray,
    o_fwd: np.ndarray,
    fit_fn: Callable[[np.ndarray], Any],
    pred_fn: Callable[[Any, np.ndarray], np.ndarray],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Walk-forward ARM B: for each row, the fit at its latest anchor on history + strictly ended rows.

    ``fit_fn(pool_mask)`` fits on the historical pool plus the forward rows in ``pool_mask`` with a known
    outcome (``o_fwd`` not NaN); ``pred_fn(fit, row_mask)`` predicts those rows."""
    anchors = np.array([anchor_of(t) for t in decisions])
    out = np.full(len(decisions), np.nan)
    info: dict[str, Any] = {"anchors": [], "pool_sizes": []}
    for a in sorted(set(anchors)):
        pool = arm_b_pool_mask(tips, a) & ~np.isnan(o_fwd)
        rows = anchors == a
        if (pool & rows).any():
            raise AssertionError("a scored row is inside its own ARM B pool")
        fit = fit_fn(pool)
        out[rows] = pred_fn(fit, rows)
        info["anchors"].append(a.isoformat())
        info["pool_sizes"].append(int(pool.sum()))
    return out, info


def stat(bt: ev.Boot, dates: np.ndarray, diff: np.ndarray, alpha_adj: float | None = None) -> dict[str, Any]:
    ok = ~np.isnan(diff)
    alphas = {"adj": alpha_adj} if alpha_adj else None
    s = ev.mean_stat(bt, dates[ok], diff[ok], alphas)
    s["n_dates"] = len(set(dates[ok].tolist()))
    neg = ev.mean_stat(bt, dates[ok], -diff[ok]) if ok.any() else {"p_one_sided": 1.0}
    s["p_two_sided"] = min(1.0, 2 * min(s["p_one_sided"], neg["p_one_sided"]))
    return s


@dataclass
class Scored:
    sub: pd.DataFrame
    o: np.ndarray
    p_base: np.ndarray
    p_raw: np.ndarray
    p_cand: np.ndarray


def score_member(
    d: pd.DataFrame, member: str, fits: dict[str, Any], actual: np.ndarray | None = None
) -> Scored:
    m = member_mask(d, member)
    sub = d.loc[m].reset_index(drop=True)
    market = "spread" if "spread" in member else "total"
    act = None if actual is None else actual[m]
    o = outcome_vec(sub, market, act)
    f = fits["members"][member.replace("B:", "")]
    k0 = f["k0_train_mean_residual"]
    p_raw = sub["p_home_or_over_served"].to_numpy(float)
    p_base = p_at(sub, k0)
    if "V10" in member:
        b = f["beta"]
        p_cand = Beta(b["a"], b["b"], b["c"])(p_raw)
    else:
        rg = Ridge.from_json(f["ridge"])
        p_cand = p_at(sub, rg.predict(n3_design(sub, fits)))
    return Scored(sub, o, p_base, p_raw, p_cand)


def brier_d(pb: np.ndarray, pc: np.ndarray, o: np.ndarray) -> np.ndarray:
    return np.where(np.isnan(o), np.nan, (pb - o) ** 2 - (pc - o) ** 2)


def hist_pools(fits: dict[str, Any]) -> dict[str, Any]:
    """<= 2025-26 ARM B historical pools (phase-1 guarded path); checked against the pinned B_hist fits."""
    rule, joined = phase1_joined()
    cands = {c.cid: c for c in ev.build_candidates(rule)}
    pools: dict[str, Any] = {}
    for cid in ("a:spread:V10", "a:total:V10", "a:total:N3"):
        c = cands[cid]
        allr = joined.loc[ev.eligible(joined, c)]
        if c.kind == "v10":
            p, o = v10_pool(allr, c.market)
            b = fit_beta(p, o)
            pin = fits["arm_b_hist"][cid]
            if not np.allclose([b.a, b.b, b.c], [pin["a"], pin["b"], pin["c"]], atol=1e-9):
                raise AssertionError(f"{cid}: ARM B historical pool does not reproduce the pinned fit")
            pools[cid] = (p, o)
        else:
            x, _ = ev.design(allr, c.grids["single"], c, c.market)
            y = allr[ev.y_col(c.target, c.market)].to_numpy(float)
            pools[cid] = (x, y)
    return pools


def arm_b_member(d: pd.DataFrame, member: str, fits: dict, pools: dict, actual: np.ndarray | None = None):
    """(Scored for ARM A, p_B, info) on the same rows."""
    sc = score_member(d, member, fits, actual)
    sub, o = sc.sub, sc.o
    tips = sub["tip_utc"].to_numpy()
    dec = sub["decision_utc"].to_numpy()
    if "V10" in member:
        hp, ho = pools[member]
        p_raw = sc.p_raw

        def fit_fn(pool: np.ndarray) -> Beta:
            return fit_beta(np.concatenate([hp, p_raw[pool]]), np.concatenate([ho, o[pool]]))

        def pred_fn(fit: Beta, rows: np.ndarray) -> np.ndarray:
            return fit(p_raw[rows])

    else:
        hx, hy = pools[member]
        xf = n3_design(sub, fits)
        market_actual = (
            sub["actual_total"].to_numpy(float) if actual is None else actual[member_mask(d, member)]
        )
        yf = market_actual - sub["mu"].to_numpy(float)
        alpha = float(fits["members"][member]["alpha"])

        def fit_fn(pool: np.ndarray) -> Any:
            return ev.fit_ridge(np.vstack([hx, xf[pool]]), np.concatenate([hy, yf[pool]]), alpha)

        def pred_fn(fit: Any, rows: np.ndarray) -> np.ndarray:
            return p_at(sub.loc[rows], fit.predict(xf[rows]))

    p_b, info = arm_b_predict(dec, tips, o, fit_fn, pred_fn)
    return sc, p_b, info


def shuffled_actuals(d: pd.DataFrame, seed: int) -> dict[str, np.ndarray]:
    """Per market: actual = served mean + residual permuted within game date (phase-1 shuffle semantics)."""
    rng = np.random.default_rng(seed)
    out = {}
    for market, col in (("spread", "actual_margin"), ("total", "actual_total")):
        act = d[col].to_numpy(float).copy()
        res = act - d["mu"].to_numpy(float)
        mk = (d["market_type"] == market).to_numpy()
        new = act.copy()
        for day in sorted(set(d.loc[mk, "game_day"])):
            idx = np.flatnonzero(mk & (d["game_day"] == day).to_numpy() & ~np.isnan(res))
            new[idx] = d["mu"].to_numpy(float)[idx] + res[rng.permutation(idx)]
        out[market] = new
    return out


def plumbing(d: pd.DataFrame, fits: dict, pools: dict) -> dict[str, Any]:
    # Amendment A2 (pre-join): the leak share counts the three ARM A members only. ARM B's paired contrast
    # of two calibration maps has a non-zero expected difference under any residual permutation (it passed
    # 5 of 5 or 0 of 5 seeds per synthetic dataset), so its shuffled result is reported, not counted.
    res: dict[str, Any] = {
        "seeds": {},
        "candidates": ["a:spread:V10", "a:total:V10", "a:total:N3"],
        "descriptive_not_counted": [ARM_B_PRIMARY],
    }
    passes = total = 0
    for seed in PLUMB_SEEDS:
        sh = shuffled_actuals(d, seed)
        rec = {}
        for member in res["candidates"] + res["descriptive_not_counted"]:
            market = "spread" if "spread" in member else "total"
            act = sh[market]
            if member == ARM_B_PRIMARY:
                sc, p_b, _ = arm_b_member(d, "a:total:V10", fits, pools, act)
                diff = brier_d(sc.p_cand, p_b, sc.o)
            else:
                sc = score_member(d, member, fits, act)
                diff = brier_d(sc.p_base, sc.p_cand, sc.o)
            dates = sc.sub["game_day"].to_numpy()
            bt = ev.Boot(dates[~np.isnan(diff)], BOOT["resamples"], BOOT["seed"])
            s = stat(bt, dates, diff)
            lo, hi = s["ci95"]
            ok = (lo > 0 or hi < 0) if member == ARM_B_PRIMARY else lo > 0
            rec[member] = {"point": s["point"], "ci95": s["ci95"], "pass": bool(ok)}
            if member in res["candidates"]:
                passes += int(ok)
                total += 1
        res["seeds"][str(seed)] = rec
    res["share_pass"] = passes / total if total else 0.0
    res["verdict"] = "LEAK_SUSPECT" if res["share_pass"] > LEAK_SHARE else "NO_LEAK"
    return res


# ============================================================================================ extras
def side_prob(sub: pd.DataFrame, p_home_or_over: np.ndarray) -> np.ndarray:
    sel = sub["selection"].str.lower().to_numpy()
    return np.where(np.isin(sel, ["home", "over"]), p_home_or_over, 1.0 - p_home_or_over)


def grade_rows(d: pd.DataFrame) -> np.ndarray:
    """+1 win, -1 loss, 0 push, NaN no outcome, at the row's own line (selection-oriented handicap)."""
    sel = d["selection"].str.lower().to_numpy()
    line = d["line"].astype(float).to_numpy()
    mt = d["market_type"].to_numpy()
    am, at = d["actual_margin"].to_numpy(float), d["actual_total"].to_numpy(float)
    v = np.full(len(d), np.nan)
    sp = mt == "spread"
    v[sp] = np.where(sel[sp] == "home", am[sp], -am[sp]) + line[sp]
    tt = mt == "total"
    v[tt] = np.where(sel[tt] == "over", at[tt] - line[tt], line[tt] - at[tt])
    ml = mt == "moneyline"
    v[ml] = np.where(sel[ml] == "home", am[ml], -am[ml])
    return np.where(np.isnan(v), np.nan, np.sign(v))


def roi_block(sub: pd.DataFrame) -> dict[str, Any]:
    g = grade_rows(sub)
    ask = sub["ask"].astype(float).to_numpy()
    allin = ask + FEE * ask * (1 - ask)
    take = (g == 1) | (g == -1)
    profit = np.where(g == 1, 1.0 / allin - 1.0, -1.0)
    out: dict[str, Any] = {
        "n": int(take.sum()),
        "wins": int((g == 1).sum()),
        "losses": int((g == -1).sum()),
        "pushes": int((g == 0).sum()),
        "no_outcome": int(np.isnan(g).sum()),
        "mean_ask_cents": float(100 * ask[take].mean()) if take.any() else None,
    }
    if take.any():
        dates = sub["game_day"].to_numpy()[take]
        bt = ev.Boot(dates, BOOT["resamples"], BOOT["seed"])
        s = ev.mean_stat(bt, dates, profit[take])
        out["hit_rate_pct"] = 100.0 * out["wins"] / out["n"]
        out["roi_net_pct"] = 100.0 * s["point"]
        out["roi_net_ci95_pct"] = [100.0 * s["ci95"][0], 100.0 * s["ci95"][1]]
        out["n_dates"] = len(set(dates.tolist()))
    return out


def extra_roi(d: pd.DataFrame, fits: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    ok = d["no_call"].isna().to_numpy()
    for model, _mk, _s in SCOPES:
        sub = d.loc[ok & (d["model_id"] == model).to_numpy()].reset_index(drop=True)
        rec: dict[str, Any] = {"all": roi_block(sub)}
        ask = sub["ask"].astype(float).to_numpy()
        allin = ask + FEE * ask * (1 - ask)
        if model in ("ncaab-spread-v7", "ncaab-total-v6"):
            member = "a:spread:V10" if model == "ncaab-spread-v7" else "a:total:V10"
            b = fits["members"][member]["beta"]
            pv = side_prob(sub, Beta(b["a"], b["b"], b["c"])(sub["p_home_or_over_served"].to_numpy(float)))
            rec["v10_gated"] = roi_block(sub.loc[pv > allin])
            rec["v10_gated_rule"] = "V10 side probability > ask + taker fee"
            ps = sub["p_serving"].astype(float).to_numpy()
            band = (ps - ask >= 0.05) & (ps - ask < 0.12)
            rec["served_edge_5_12"] = roi_block(sub.loc[band])
        if model == "ncaab-total-v6":
            m3 = sub["n3_no_call"].isna().to_numpy() & sub["n3_par3_o_h"].notna().to_numpy()
            s3 = sub.loc[m3].reset_index(drop=True)
            rg = Ridge.from_json(fits["members"]["a:total:N3"]["ridge"])
            p3 = side_prob(s3, p_at(s3, rg.predict(n3_design(s3, fits))))
            a3 = s3["ask"].astype(float).to_numpy()
            rec["n3_gated"] = roi_block(s3.loc[p3 > a3 + FEE * a3 * (1 - a3)])
            rec["n3_gated_rule"] = "served + N3 adjustment side probability > ask + taker fee"
        out[model] = rec
    out["j1_gated"] = "not run: J1 NO_CALL on every forward row (data gap)"
    return out


def extra_calibrator(d: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {
        "served_calibration_method_by_model": {
            m: dict(Counter(d.loc[d["model_id"] == m, "calibration_method"].astype(str)))
            for m, _, _ in SCOPES
        }
    }
    for name in ("ncaab-spread-v7.spread_calibrator.json", "ncaab-total-v6.total_calibrator.json"):
        p = REPO / "data" / "calibration" / "models" / name
        if p.exists():
            c = json.loads(p.read_text(encoding="utf-8"))  # read-only
            out[name] = {
                k: c.get(k) for k in ("champion_method", "calibrated_at_utc", "sample_size", "fit_source")
            }
    return out


def _side_quote(raw: Any) -> dict[str, Any]:
    import ast

    if isinstance(raw, dict):
        return raw
    try:
        return ast.literal_eval(raw) if isinstance(raw, str) else {}
    except (ValueError, SyntaxError):
        return {}


def extra_clv(d: pd.DataFrame, runtime: Path) -> dict[str, Any]:
    """Descriptive CLV from archived BBO snapshots (read-only): close = last two-sided quote of the same slug
    and token side after the decision and before tip; a close > 120 min before tip is stale (excluded)."""
    ok = d["no_call"].isna().to_numpy() & d["f_research_quote_join_market_slug"].notna().to_numpy()
    sub = d.loc[ok].reset_index(drop=True)
    slugs = set(sub["f_research_quote_join_market_slug"])
    days = sorted(set(sub["game_day"]))
    if not days:
        return {"n": 0}
    first = (datetime.fromisoformat(days[0]) - timedelta(days=2)).date().isoformat()
    snaps: dict[str, list[tuple[datetime, dict, dict]]] = defaultdict(list)
    pat = re.compile(r'"market_slug":\s*"([^"]+)"')
    for f in sorted((runtime / "odds" / "ncaab").glob("*/polymarket_snapshots.jsonl")):
        if not (first <= f.parent.name <= days[-1]):
            continue
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                m = pat.search(line)
                if not m or m.group(1) not in slugs:
                    continue
                r = json.loads(line)
                snaps[r["market_slug"]].append(
                    (parse_utc(r["observed_at_utc"]), _side_quote(r.get("long")), _side_quote(r.get("short")))
                )
    recs, stats = [], Counter()
    for r in sub.itertuples():
        s = sorted(snaps.get(r.f_research_quote_join_market_slug, []), key=lambda x: x[0])
        dec, tip, ask = r.decision_utc, r.tip_utc, float(r.ask)
        before = [x for x in s if x[0] <= dec]
        if not before:
            stats["no_decision_snapshot"] += 1
            continue
        _, lo, sh = before[-1]
        match = [
            k
            for k, q in (("long", lo), ("short", sh))
            if q.get("ask") is not None and abs(float(q["ask"]) - ask) < 0.005
        ]
        side = match[0] if len(match) == 1 else (r.token_side if r.token_side in ("long", "short") else None)
        if side is None:
            stats["side_ambiguous"] += 1
            continue
        after = [x for x in s if dec < x[0] < tip]
        quote = None
        for t, lo2, sh2 in reversed(after):
            q = lo2 if side == "long" else sh2
            if q.get("bid") is not None and q.get("ask") is not None:
                quote = (t, float(q["bid"]), float(q["ask"]))
                break
        if quote is None:
            stats["no_close"] += 1
            continue
        if quote[0] < tip - timedelta(minutes=120):
            stats["stale_close_excluded"] += 1
            continue
        mid = 0.5 * (quote[1] + quote[2])
        recs.append((r.model_id, r.game_day, 100 * (mid - ask), 100 * (mid - ask - FEE * ask * (1 - ask))))
        stats["ok"] += 1
    out: dict[str, Any] = {"stats": dict(stats)}
    for model, _mk, _s in SCOPES:
        rows = [x for x in recs if x[0] == model]
        if not rows:
            out[model] = {"n": 0}
            continue
        dates = np.array([x[1] for x in rows])
        bt = ev.Boot(dates, BOOT["resamples"], BOOT["seed"])
        g = ev.mean_stat(bt, dates, np.array([x[2] for x in rows]))
        n = ev.mean_stat(bt, dates, np.array([x[3] for x in rows]))
        out[model] = {
            "n": len(rows),
            "clv_gross_cents": g["point"],
            "clv_gross_ci95_cents": g["ci95"],
            "clv_net_fee_cents": n["point"],
            "clv_net_ci95_cents": n["ci95"],
        }
    return out


# ============================================================================================ read
def read_log_has(sha: str) -> bool:
    if not READ_LOG.exists():
        return False
    return any(
        json.loads(x).get("addendum_sha256") == sha
        for x in READ_LOG.read_text(encoding="utf-8").splitlines()
        if x.strip()
    )


def verdict_member(n: int, n_dates: int, mde_v: float | None, bar: float, holm_p: float, point: float) -> str:
    if n == 0 or n_dates < N_MIN_DATES or mde_v is None or mde_v > bar:
        return "INSUFFICIENT-N"
    return "CONFIRMED-FORWARD" if holm_p < 0.05 and point > 0 else "NOT-CONFIRMED"


def verdict_arm_b(n: int, n_dates: int, mde_v: float | None, bar: float, holm_p: float, point: float) -> str:
    if n == 0 or n_dates < N_MIN_DATES or mde_v is None or mde_v > bar:
        return "INSUFFICIENT-N"
    if holm_p < 0.05:
        return "B-BETTER" if point > 0 else "A-BETTER"
    return "NO-DIFFERENCE"


def cmd_read(a: argparse.Namespace) -> int:
    require_opt_in(a.allow_2027_outcomes, "2026-27 target-game outcomes")
    sha = guard_read()
    if read_log_has(sha):
        refuse("a forward read under this addendum sha is already logged (one-shot)")
    fits = json.loads(FITS_PATH.read_text(encoding="utf-8"))
    df = load_frame()
    READ_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(READ_LOG, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(
            json.dumps(
                {
                    "addendum_sha256": sha,
                    "amendment_a2_sha256": a2_sha(),
                    "phase1_rule_sha256": PHASE1_RULE_SHA,
                    "kind": "forward_2026_27",
                    "at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                    "forward_rows_sha256": sha_file(ROWS_PATH),
                    "family": [*MEMBERS, ARM_B_PRIMARY],
                    "forward_py_sha256": sha_file(Path(__file__)),
                },
                sort_keys=True,
            )
            + "\n"
        )
    finals = index_final_scores()
    d, jstats = join_outcomes(df, finals, True)
    pools = hist_pools(fits)
    res: dict[str, Any] = {
        "addendum_sha256": sha,
        "amendment_a2_sha256": a2_sha(),
        "join": dict(jstats),
        "rows": len(d),
    }
    res["plumbing"] = plumbing(d, fits, pools)
    if res["plumbing"]["verdict"] == "LEAK_SUSPECT":
        write_json(RESULT_PATH, res)
        print("LEAK_SUSPECT: real scoring not run")
        return 3
    alpha = 0.05 / K_FAMILY
    cov = json.loads(COVERAGE_PATH.read_text(encoding="utf-8"))["members"]
    members: dict[str, Any] = {}
    for member in ("a:spread:V10", "a:total:V10", "a:total:N3"):
        sc = score_member(d, member, fits)
        dates = sc.sub["game_day"].to_numpy()
        prim = brier_d(sc.p_base, sc.p_cand, sc.o)
        ok = ~np.isnan(prim)
        bt = ev.Boot(dates[ok], BOOT["resamples"], BOOT["seed"])
        rec: dict[str, Any] = {
            "primary_metric": "cover_brier" if "spread" in member else "over_brier",
            "primary": stat(bt, dates, prim, alpha),
            "vs_raw_served_descriptive": stat(bt, dates, brier_d(sc.p_raw, sc.p_cand, sc.o)),
            "baseline_a1_vs_raw_descriptive": stat(bt, dates, brier_d(sc.p_raw, sc.p_base, sc.o)),
            "brier_levels": {
                "raw_served": float(np.nanmean(np.where(ok, (sc.p_raw - sc.o) ** 2, np.nan))),
                "a1_baseline": float(np.nanmean(np.where(ok, (sc.p_base - sc.o) ** 2, np.nan))),
                "candidate": float(np.nanmean(np.where(ok, (sc.p_cand - sc.o) ** 2, np.nan))),
                "outcome_mean": float(np.nanmean(sc.o)),
                "p_raw_mean": float(np.mean(sc.p_raw[ok])),
                "p_cand_mean": float(np.mean(sc.p_cand[ok])),
            },
            "n_pre_join": cov[member]["n_rows_pre_join"],
        }
        if member == "a:total:N3":
            y = sc.sub["actual_total"].to_numpy(float) - sc.sub["mu"].to_numpy(float)
            rg = Ridge.from_json(fits["members"][member]["ridge"])
            adj = rg.predict(n3_design(sc.sub, fits))
            k0 = fits["members"][member]["k0_train_mean_residual"]
            yy = ~np.isnan(y)
            rec["mae_descriptive"] = stat(bt, dates[yy], (np.abs(y - k0) - np.abs(y - adj))[yy])
        n = rec["primary"]["n"]
        f = fits["members"][member]
        key = "vs_a1_baseline" if "V10" in member else "brier"
        rec["mde_post_join"] = mde(f["holdout_row_sd"][key], n)
        rec["bar"] = f["holdout_point"][key]
        members[member] = rec
    members["a:spread:J1"] = {
        "primary_metric": "mae",
        "n": 0,
        "no_call": J1_NO_CALL,
        "primary": {"n": 0, "p_one_sided": 1.0},
    }
    arm_b: dict[str, Any] = {}
    for member in ("a:total:V10", "a:spread:V10", "a:total:N3"):
        sc, p_b, info = arm_b_member(d, member, fits, pools)
        diff = brier_d(sc.p_cand, p_b, sc.o)
        dates = sc.sub["game_day"].to_numpy()
        ok = ~np.isnan(diff)
        bt = ev.Boot(dates[ok], BOOT["resamples"], BOOT["seed"])
        s = stat(bt, dates, diff, alpha / 2)
        arm_b[member] = {
            "a_minus_b_brier": s,
            "b_vs_a1_baseline_descriptive": stat(bt, dates, brier_d(sc.p_base, p_b, sc.o)),
            "mean_abs_pA_minus_pB": float(np.mean(np.abs(sc.p_cand - p_b))),
            "refits": len(info["anchors"]),
            "forward_rows_in_pool_by_anchor": info["pool_sizes"],
            "role": "PRIMARY (K member)" if member == "a:total:V10" else "descriptive",
        }
    # Holm over K = 5
    pv = [
        members["a:spread:V10"]["primary"]["p_one_sided"],
        members["a:total:V10"]["primary"]["p_one_sided"],
        1.0,
        members["a:total:N3"]["primary"]["p_one_sided"],
        arm_b["a:total:V10"]["a_minus_b_brier"]["p_two_sided"],
    ]
    names = ["a:spread:V10", "a:total:V10", "a:spread:J1", "a:total:N3", ARM_B_PRIMARY]
    adj = ev.holm(pv, m=K_FAMILY)
    res["holm"] = {nm: {"p": p, "holm_p": h} for nm, p, h in zip(names, pv, adj, strict=True)}
    for nm in ("a:spread:V10", "a:total:V10", "a:total:N3"):
        r = members[nm]
        r["holm_p"] = res["holm"][nm]["holm_p"]
        r["verdict"] = verdict_member(
            r["primary"]["n"],
            r["primary"]["n_dates"],
            r["mde_post_join"],
            r["bar"],
            r["holm_p"],
            r["primary"]["point"],
        )
    members["a:spread:J1"].update(holm_p=1.0, verdict="INSUFFICIENT-N")
    pb = arm_b["a:total:V10"]
    sb = pb["a_minus_b_brier"]
    pb["mde_post_join"] = mde(cov[ARM_B_PRIMARY]["paired_sd_proxy"], sb["n"], two_sided=True)
    pb["bar"] = cov[ARM_B_PRIMARY]["effect_bar"]
    pb["holm_p"] = res["holm"][ARM_B_PRIMARY]["holm_p"]
    pb["verdict"] = verdict_arm_b(
        sb["n"], sb["n_dates"], pb["mde_post_join"], pb["bar"], pb["holm_p"], sb["point"]
    )
    res["members"], res["arm_b"] = members, arm_b
    res["extras"] = {
        "1_calibrator": extra_calibrator(d),
        "2_roi": extra_roi(d, fits),
        "3_clv": extra_clv(d, Path(a.runtime_root)),
    }
    write_json(RESULT_PATH, res)
    print(
        json.dumps(
            {k: v.get("verdict") for k, v in members.items()} | {ARM_B_PRIMARY: pb["verdict"]}, indent=1
        )
    )
    return 0


# ============================================================================================ main
def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=list(STAGES))
    p.add_argument("--ledgers-db", default=str(DEFAULT_LEDGER))
    p.add_argument("--runtime-root", default=str(DEFAULT_RUNTIME))
    p.add_argument("--allow-2027-history", action="store_true")
    p.add_argument("--allow-2027-outcomes", action="store_true")
    a = p.parse_args(argv)
    return STAGES[a.stage](a)


STAGES: dict[str, Callable[[argparse.Namespace], int]] = {
    "extract": cmd_extract,
    "fits": cmd_fits,
    "n3-build": cmd_n3_build,
    "coverage": cmd_coverage,
    "pin": cmd_pin,
    "pin-a2": cmd_pin_a2,
    "verify-pin": cmd_verify_pin,
    "read": cmd_read,
}

if __name__ == "__main__":
    raise SystemExit(main())
