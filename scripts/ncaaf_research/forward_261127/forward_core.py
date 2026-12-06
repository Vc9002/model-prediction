"""Forward read of the NCAAF phase-1 pinned rules on SETTLED 2026-season games (quick-261127-fwd-ncaaf-forward-read).

A SEPARATE path. The phase-1 guard (``ncaaf_common_261127``: CURRENT_SEASON, KICKOFF_CUTOFF, ``join_outcomes``,
``guard_path``, ``write_result_json``) is imported, never edited and never patched: every 2026 row here is read by
this module's own loaders, and every 2026 OUTCOME is read only through ``forward_outcomes`` /
``forward_scores``, which raise ``ForwardOptInError`` unless the caller passes the exact opt-in token. Prior-season
inputs keep going through the phase-1 guarded copies and ``join_outcomes``.

Everything here is read-only on its inputs (runtime DBs opened ``mode=ro``). Prices are probabilities or cents.
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import sys
import time
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
for _p in (
    HERE.parent,
    HERE.parent / "baseline_261127",
    HERE.parent / "feature_lab_261127",
    HERE.parent / "structural_261127",
    REPO / "scripts",
    REPO / "src",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import ncaaf_common_261127 as nc

RES = REPO / "data" / "research"
FORWARD_SEASON = 2026
COHORT_KICKOFF_FROM = "2026-08-01T00:00:00Z"
COHORT_KICKOFF_TO = "2026-11-22T00:00:00Z"  # the v7.1 walk's last 2026 kickoff is 2026-11-21T02:00Z
CLOSE_FINAL_BUFFER_HOURS = (
    5.0  # an ESPN line counts as the close only if fetched >= kickoff + 5 h (game final)
)
ARM_B_SETTLE_BUFFER_HOURS = (
    5.0  # a 2026 game enters an ARM B fit only if kickoff + 5 h <= the week's decision
)
OPT_IN_TOKEN = "I-ACCEPT-NCAAF-2026-FORWARD-READ"

V71_WALK_HOLDOUT = RES / "ncaaf_v71_work" / "walk_cfbd_portal_m0.5_hl45.holdout.jsonl"
V5_REPLAY = RES / "ncaaf_v7_work" / "v5_replay_rows.jsonl"
V5_REPLAY_SHA_PREFIX = "68caa21f0fc0f4e3"
ESPN_LINES = (RES / "ncaaf_v6" / "espn_lines.jsonl", RES / "ncaaf_v6" / "espn_lines_20261114.jsonl")
CFBD_LINES_RAW = RES / "ncaaf_v7" / "cfbd" / "lines.jsonl"
SCORES = REPO / "data" / "processed" / "ncaaf" / "games.jsonl"
OUTCOME_KEYS = frozenset({"margin", "total", "home_score", "away_score", "completed", "points_for"})
CFBD_LINE_FIELDS = (
    "espn_event_id",
    "espn_match_status",
    "provider",
    "season",
    "start_utc",
    "spread_home_close",
    "spread_espn_home_close",
    "total_close",
    "home_ml_novig_prob_close",
    "ml_spread_sign_conflict",
    "open_close_sign_conflict",
)


class ForwardOptInError(PermissionError):
    """A 2026 outcome was requested without the explicit forward opt-in token."""


class ForwardLeakError(RuntimeError):
    """An ARM B fit set holds a game that was not settled strictly before the week's decision time."""


def require_opt_in(token: str | None) -> None:
    if token != OPT_IN_TOKEN:
        raise ForwardOptInError(
            "2026 outcomes are read only on the forward path with the explicit opt-in token "
            f"({OPT_IN_TOKEN!r}); the phase-1 guard is unchanged"
        )


def _kick(v: Any) -> datetime:
    k = nc.parse_kickoff(v)
    if k is None:
        raise ValueError(f"unparseable kickoff {v!r}")
    return k


def in_cohort(kickoff: Any) -> bool:
    k = nc.parse_kickoff(kickoff)
    return k is not None and _kick(COHORT_KICKOFF_FROM) <= k < _kick(COHORT_KICKOFF_TO)


def _jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


# ================================================================================================ outcome-free loaders
def forward_meta() -> dict[str, dict[str, Any]]:
    """2026 cohort games from the v5 replay rows, outcome fields dropped at parse time (id -> meta)."""
    out: dict[str, dict[str, Any]] = {}
    for r in _jsonl(V5_REPLAY):
        if r.get("season") != FORWARD_SEASON or not in_cohort(r.get("start_utc")):
            continue
        out[str(r["event_id"])] = {k: v for k, v in r.items() if k not in OUTCOME_KEYS}
    return out


def forward_walk() -> list[dict[str, Any]]:
    """2026 v7.1 walk rows (selected combo), outcome fields dropped at parse time, kickoff from the v5 meta."""
    meta = forward_meta()
    rows = []
    for r in _jsonl(V71_WALK_HOLDOUT):
        eid = str(r["event_id"])
        if r.get("season") != FORWARD_SEASON or eid not in meta:
            continue
        rec = {k: v for k, v in r.items() if k not in OUTCOME_KEYS}
        rec["event_id"] = eid
        rec["start_utc"] = meta[eid]["start_utc"]
        rows.append(rec)
    return rows


def forward_closes(meta: Mapping[str, Mapping[str, Any]]) -> tuple[dict[str, dict[str, Any]], dict]:
    """ESPN core-odds lines (phase-1 source, espn-lines-rule-1 ``selected``) that are CLOSES: fetched at or after
    kickoff + CLOSE_FINAL_BUFFER_HOURS. The first file wins where both hold an event."""
    out: dict[str, dict[str, Any]] = {}
    audit: dict[str, Any] = {}
    for path in ESPN_LINES:
        a = {"sha256": nc.file_sha256(path), "rows_2026": 0, "kept": 0, "not_final_at_fetch": 0, "no_line": 0}
        for r in _jsonl(path):
            eid = str(r.get("event_id"))
            if eid not in meta:
                continue
            a["rows_2026"] += 1
            sel = r.get("selected") or {}
            if sel.get("home_spread_line") is None and sel.get("total_line") is None:
                a["no_line"] += 1
                continue
            kick = _kick(meta[eid]["start_utc"])
            if _kick(r["fetched_at_utc"]) < kick + timedelta(hours=CLOSE_FINAL_BUFFER_HOURS):
                a["not_final_at_fetch"] += 1
                continue
            if eid in out:
                continue
            sp, tt = sel.get("home_spread_line"), sel.get("total_line")
            out[eid] = {
                "hsl": None if sp is None else float(sp),
                "total": None if tt is None else float(tt),
                "source": path.name,
            }
            a["kept"] += 1
        audit[path.name] = a
    return out, audit


def cfbd_lines_2026(meta: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Whitelisted CFBD line fields of 2026 cohort events (scores and ``completed`` are never kept)."""
    out = []
    for r in _jsonl(CFBD_LINES_RAW):
        if r.get("season") != FORWARD_SEASON or str(r.get("espn_event_id")) not in meta:
            continue
        out.append({k: r.get(k) for k in CFBD_LINE_FIELDS})
    return out


def cfbd_consensus_2026(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """``cfb_v7_fit.load_cfbd_lines`` (median close margin / total) plus phase-1's no-vig ML median and the
    low-liquidity dispersion (structural ``_dispersion``), on the whitelisted 2026 fields."""
    import statistics

    acc: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    prov: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    ml: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        eid = r.get("espn_event_id")
        status = str(r.get("espn_match_status", ""))
        if not eid or status.startswith("NO_CALL"):
            continue
        eid = str(eid)
        if r.get("provider") != "consensus" and r.get("spread_home_close") is not None:
            prov[eid][str(r["provider"])].append(float(r["spread_home_close"]))
        if r.get("home_ml_novig_prob_close") is not None and not r.get("ml_spread_sign_conflict"):
            p = float(r["home_ml_novig_prob_close"])
            ml[eid].append(1.0 - p if status == "MATCHED_HOME_AWAY_SWAPPED" else p)
        if r.get("ml_spread_sign_conflict") or r.get("open_close_sign_conflict"):
            continue
        if r.get("spread_espn_home_close") is not None:
            acc[eid]["margin"].append(-float(r["spread_espn_home_close"]))
        if r.get("total_close") is not None:
            acc[eid]["total"].append(float(r["total_close"]))
    out: dict[str, dict[str, Any]] = {}
    for eid in set(acc) | set(ml) | set(prov):
        rec: dict[str, Any] = {k: (statistics.median(v) if v else None) for k, v in acc.get(eid, {}).items()}
        rec["ml_novig_home"] = statistics.median(ml[eid]) if ml.get(eid) else None
        if len(prov.get(eid, {})) >= 2:
            meds = [statistics.median(v) for v in prov[eid].values()]
            rec["dispersion"] = max(meds) - min(meds)
        out[eid] = rec
    return out


# ================================================================================================ outcome loaders (opt-in)
def forward_outcomes(
    event_ids: Iterable[str], *, opt_in: str | None
) -> tuple[dict[str, dict[str, float]], dict]:
    """2026 cohort outcomes (home-perspective margin and total) from the pinned v5 replay rows. Opt-in only."""
    require_opt_in(opt_in)
    sha = nc.file_sha256(V5_REPLAY)
    if not sha.startswith(V5_REPLAY_SHA_PREFIX):
        raise nc.PriorSeasonGuardError(f"v5 replay sha256 {sha[:16]} != pinned {V5_REPLAY_SHA_PREFIX}")
    wanted = {str(e) for e in event_ids}
    out: dict[str, dict[str, float]] = {}
    for r in _jsonl(V5_REPLAY):
        eid = str(r["event_id"])
        if eid in wanted and r.get("season") == FORWARD_SEASON and in_cohort(r.get("start_utc")):
            out[eid] = {"margin": float(r["margin"]), "total": float(r["total"])}
    missing = sorted(wanted - set(out))
    if missing:
        raise KeyError(f"{len(missing)} forward event id(s) without an outcome, e.g. {missing[:3]}")
    return out, {
        "source": str(V5_REPLAY),
        "source_sha256": sha,
        "n_joined": len(out),
        "season": FORWARD_SEASON,
    }


def forward_scores(*, opt_in: str | None) -> tuple[dict[str, dict[str, Any]], dict]:
    """Locally ingested 2026 finals (data/processed/ncaaf/games.jsonl): status completed with both scores present;
    one row per event (a completed row wins). Opt-in only. A missing score is never read as 0."""
    require_opt_in(opt_in)
    out: dict[str, dict[str, Any]] = {}
    seen = 0
    for g in _jsonl(SCORES):
        start = g.get("event_start_utc") or g.get("game_start_utc")
        k = nc.parse_kickoff(start)
        if k is None or k < _kick(COHORT_KICKOFF_FROM):
            continue
        seen += 1
        status = str(g.get("status") or g.get("state") or "").lower()
        hs, as_ = g.get("home_score"), g.get("away_score")
        if status != "completed" or hs is None or as_ is None:
            continue
        out[str(g["event_id"])] = {
            "home_score": float(hs),
            "away_score": float(as_),
            "margin": float(hs) - float(as_),
            "total": float(hs) + float(as_),
            "start_utc": start,
        }
    return out, {
        "source": str(SCORES),
        "source_sha256": nc.file_sha256(SCORES),
        "rows_2026": seen,
        "final": len(out),
    }


# ================================================================================================ v7.1 arms
def v71():
    import baseline as b

    v7, v71m = b.v71_modules()  # asserts v7.project is v7.1's project (neutral intercept)
    return v7, v71m


def spec() -> dict[str, Any]:
    import baseline as b

    return json.loads(b.V71_SPEC.read_text(encoding="utf-8"))


@dataclass
class ArmFit:
    """One arm's v7.1 pieces (stage 2, margin pmf, total SDs) and its V6 beta calibrator coefficients."""

    s2: dict[str, Any]
    pmf: dict[str, Any]
    tsd: list[float]
    cal: tuple[float, float, float] | None = None  # (a on log p, b on -log(1-p), intercept)
    info: dict[str, Any] | None = None


def arm_a() -> ArmFit:
    s = spec()
    return ArmFit(s["stage2"], s["margin_pmf"], s["total_sds"])


def arm_probs(rows: Sequence[Mapping[str, Any]], fit: ArmFit) -> dict[str, np.ndarray]:
    v7, _ = v71()
    if not rows:
        return {"mu": np.zeros(0), "tot": np.zeros(0)}
    pr = v7.v7_probabilities(list(rows), fit.s2, fit.pmf, fit.tsd)
    pr["tpmf"] = v7.total_pmf(pr["tot"], pr["tsd"])
    return pr


def cover_prob(pmf_row: np.ndarray, home_margin_line: float, side: str = "home") -> float:
    """P(side covers | no push) from a margin pmf: home covers when margin > home_margin_line (= -home spread)."""
    v7, _ = v71()
    up = float(pmf_row[v7.M_GRID > home_margin_line].sum())
    dn = float(pmf_row[v7.M_GRID < home_margin_line].sum())
    if up + dn <= 0:
        return math.nan
    return up / (up + dn) if side == "home" else dn / (up + dn)


def over_prob(tpmf_row: np.ndarray, line: float, side: str = "over") -> float:
    v7, _ = v71()
    up = float(tpmf_row[v7.T_GRID > line].sum())
    dn = float(tpmf_row[v7.T_GRID < line].sum())
    if up + dn <= 0:
        return math.nan
    return up / (up + dn) if side == "over" else dn / (up + dn)


def home_cover_at_close(
    rows: Sequence[Mapping[str, Any]], pr: Mapping[str, np.ndarray], closes: Mapping[str, Mapping]
) -> np.ndarray:
    out = np.full(len(rows), np.nan)
    for i, r in enumerate(rows):
        c = closes.get(str(r["event_id"])) or {}
        if c.get("hsl") is not None:
            out[i] = cover_prob(pr["pmf"][i], -float(c["hsl"]))
    return out


# ------------------------------------------------------------------------------------------------ V6 beta calibrator
def fit_beta(p: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """``feature_lab evaluate.fit_calibrator(method='beta')`` exactly (LogisticRegression C=1e6, max_iter 500 on
    [log p, -log(1-p)]), returning its coefficients so the fit can be pinned and re-applied."""
    from sklearn.linear_model import LogisticRegression

    q = np.clip(p, 1e-6, 1 - 1e-6)
    lr = LogisticRegression(C=1e6, max_iter=500).fit(np.column_stack([np.log(q), -np.log(1 - q)]), y)
    return float(lr.coef_[0][0]), float(lr.coef_[0][1]), float(lr.intercept_[0])


def apply_beta(cal: Sequence[float], p: np.ndarray) -> np.ndarray:
    s = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    z = cal[0] * np.log(s) + cal[1] * (-np.log(1 - s)) + cal[2]
    return 1.0 / (1.0 + np.exp(-z))


# ------------------------------------------------------------------------------------------------ ARM B refit
def fit_margin_pmf_warm(
    mu: np.ndarray,
    tot: np.ndarray,
    early: np.ndarray,
    fcs: np.ndarray,
    y: np.ndarray,
    x0: np.ndarray,
    maxiter: int,
) -> dict[str, Any]:
    """``cfb_v7_fit.fit_margin_pmf(balanced=False)`` with the identical objective (MLE of the SD model and key
    multipliers, ridge KEY_RIDGE on theta), started at ``x0`` (ARM A's fit) and capped at ``maxiter``."""
    from scipy.optimize import minimize

    v7, _ = v71()
    idx = (np.clip(y, -v7.MARGIN_SUPPORT, v7.MARGIN_SUPPORT) + v7.MARGIN_SUPPORT).astype(int)
    xd = v7.sd_design(mu, tot, early, fcs)
    n_sd = xd.shape[1]

    def nll(x: np.ndarray) -> float:
        sd = np.exp(xd @ x[:n_sd])
        p = v7.margin_pmf(mu, sd, v7.key_multipliers(x[n_sd:]), balanced=False)
        return float(
            -np.log(np.maximum(p[np.arange(len(mu)), idx], 1e-300)).sum()
            + v7.KEY_RIDGE * (x[n_sd:] ** 2).sum()
        )

    t0 = time.time()
    res = minimize(nll, np.asarray(x0, dtype=float), method="L-BFGS-B", options={"maxiter": int(maxiter)})
    return {
        "sd_coef": [float(v) for v in res.x[:n_sd]],
        "sd_terms": ["const", "abs_mu/10", "(total-55)/10", "early", "fbs_vs_fcs"],
        "theta": [float(v) for v in res.x[n_sd:]],
        "neg_ll": float(res.fun),
        "converged": bool(res.success),
        "nit": int(res.nit),
        "seconds": round(time.time() - t0, 1),
    }


def assert_settled_before(
    fit_kickoffs: Sequence[datetime], decision: datetime, scored_ids: Iterable[str], fit_ids: Iterable[str]
) -> None:
    """The ARM B cutoff: every current-season fit game kicked off at least ARM_B_SETTLE_BUFFER_HOURS before the
    week's decision time, and no scored game is in the fit set. Raises ForwardLeakError otherwise."""
    late = [k for k in fit_kickoffs if k + timedelta(hours=ARM_B_SETTLE_BUFFER_HOURS) > decision]
    if late:
        raise ForwardLeakError(f"{len(late)} fit game(s) not settled before {nc.iso_utc(decision)}")
    both = set(map(str, scored_ids)) & set(map(str, fit_ids))
    if both:
        raise ForwardLeakError(f"{len(both)} scored game(s) in the fit set, e.g. {sorted(both)[:3]}")


def select_fit_rows(
    current_rows: Sequence[Mapping[str, Any]], decision: datetime, *, enforce_cutoff: bool = True
) -> list[Mapping[str, Any]]:
    """Current-season rows admissible in a fit at ``decision`` (settled strictly before it, with the buffer).
    ``enforce_cutoff=False`` exists only for the leak test, which must then see assert_settled_before raise."""
    if not enforce_cutoff:
        return list(current_rows)
    return [
        r
        for r in current_rows
        if _kick(r["start_utc"]) + timedelta(hours=ARM_B_SETTLE_BUFFER_HOURS) <= decision
    ]


def refit_arm(
    fit_rows: Sequence[Mapping[str, Any]],
    closes: Mapping[str, Mapping],
    x0: np.ndarray | None = None,
    maxiter: int = 0,
) -> ArmFit:
    """ARM B's pieces on ``fit_rows`` (called walk rows with margin and total): v7.1 stage 2 (``cfb_v71_fit.
    fit_stage2``, identical features), the total bucket SDs (``cfb_v7_fit.fit_total_sds``) and the V6 beta
    calibrator of the refit's own P(home cover) at the close. The margin pmf's SD model and key multipliers are
    ARM A's (pinned: the warm-started 33-parameter MLE took 318 s and ended at its start point, nit 0, in the 2025
    timing run); ``maxiter > 0`` with ``x0`` re-enables the warm-started refit for diagnostics only."""
    v7, v71m = v71()
    rows = [r for r in fit_rows if "no_call" not in r]
    names = tuple(spec()["stage2"]["features"])
    s2 = v71m.fit_stage2(rows, names)
    m, t = v71m.project(rows, s2)
    ym = np.array([float(r["margin"]) for r in rows])
    yt = np.array([float(r["total"]) for r in rows])
    if maxiter > 0 and x0 is not None:
        early = np.array([float(min(r["home_games"], r["away_games"]) < v7.EARLY_GAMES) for r in rows])
        fcs = np.array([float(r["is_fcs"]) for r in rows])
        pmf = fit_margin_pmf_warm(m, t, early, fcs, ym, x0, maxiter)
    else:
        pmf = dict(spec()["margin_pmf"], nit=0, seconds=0.0, source="arm_a_fixed")
    tsd = v7.fit_total_sds(t, yt)
    fit = ArmFit(s2, pmf, tsd)
    pr = arm_probs(rows, fit)
    pc = home_cover_at_close(rows, pr, closes)
    hsl = np.array([(closes.get(str(r["event_id"])) or {}).get("hsl") for r in rows], dtype=float)
    res = ym + hsl  # margin minus close home margin (close home margin = -hsl)
    ok = np.isfinite(pc) & np.isfinite(res) & (res != 0)
    fit.cal = fit_beta(pc[ok], (res[ok] > 0).astype(float))
    fit.info = {
        "n_fit": len(rows),
        "n_cal": int(ok.sum()),
        "pmf_nit": pmf["nit"],
        "pmf_seconds": pmf["seconds"],
    }
    return fit


def arm_fit_hash(fit: ArmFit) -> str:
    return nc.canonical_sha256({"s2": fit.s2, "pmf": fit.pmf, "tsd": fit.tsd, "cal": fit.cal})


# ================================================================================================ statistics
def boot(labels: np.ndarray, n_boot: int = 4000, seed: int = 17) -> tuple[np.ndarray, np.ndarray]:
    import baseline as b

    return b.boot_weights(np.asarray(labels).astype(str), n_boot, seed)


def boot_dist(values: np.ndarray, labels: np.ndarray, weights: tuple[np.ndarray, np.ndarray] | None = None):
    inv, w = weights if weights is not None else boot(labels)
    d = w.shape[1]
    s = w @ np.bincount(inv, weights=values, minlength=d)
    n = w @ np.bincount(inv, weights=np.ones_like(values), minlength=d)
    return s / np.maximum(n, 1)


def summarise(values: np.ndarray, labels: np.ndarray, *, two_sided: bool, alpha: float) -> dict[str, Any]:
    """Cluster-bootstrap summary of a per-row mean (4000 resamples, seed 17): plain 95% CI, the bound(s) at
    ``alpha`` (one-sided lower, or a two-sided interval), and the p-value of the matching test."""
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return {"n": 0, "n_clusters": 0}
    dist = boot_dist(v, labels)
    b = len(dist)
    le, ge = float(np.sum(dist <= 0)), float(np.sum(dist >= 0))
    out = {
        "n": len(v),
        "n_clusters": len(np.unique(np.asarray(labels).astype(str))),
        "estimate": float(v.mean()),
        "ci95": [float(np.quantile(dist, 0.025)), float(np.quantile(dist, 0.975))],
        "alpha": alpha,
        "two_sided": two_sided,
    }
    if two_sided:
        out["interval_at_alpha"] = [
            float(np.quantile(dist, alpha / 2)),
            float(np.quantile(dist, 1 - alpha / 2)),
        ]
        out["p"] = min(1.0, 2.0 * (1 + min(le, ge)) / (b + 1))
    else:
        out["lower_bound_at_alpha"] = float(np.quantile(dist, alpha))
        out["p"] = (1 + le) / (b + 1)
    return out


def holm(pvals: Sequence[float]) -> list[float]:
    order = np.argsort(pvals)
    adj = [0.0] * len(pvals)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = run
    return adj


def z(q: float) -> float:
    import statistics

    return float(statistics.NormalDist().inv_cdf(q))


def taker_fee(p: Any) -> Any:
    """0.07 x p x (1 - p) (``portfolio.auto_buyer_ledger.taker_fee_per_share``; phase-1 ``structural.fee``)."""
    q = np.clip(np.asarray(p, dtype=float), 0.0, 1.0)
    return 0.07 * q * (1.0 - q)


def roi_returns(won: np.ndarray, ask: np.ndarray) -> np.ndarray:
    cost = np.asarray(ask, dtype=float) + taker_fee(ask)
    return np.where(np.asarray(won, bool), 1.0 / cost, 0.0) - 1.0


# ================================================================================================ ledger (read-only)
LEDGER_SELECT = (
    "pick_id, ledger_tier, model_id, event_id, market_type, selection, line, market_probability, created_at_utc, "
    "event_start_utc, json_extract(decision_payload_json, '$.market_quote_provenance'), "
    "json_extract(decision_payload_json, '$.market_quote_source'), "
    "json_extract(decision_payload_json, '$.market_quote_timestamp_valid'), "
    "json_extract(decision_payload_json, '$.market_quote_reconstructed'), "
    "json_extract(decision_payload_json, '$.market_snapshot_record_id'), "
    "json_extract(decision_payload_json, '$.market_snapshot_archive_path'), "
    "json_extract(decision_payload_json, '$.canonical_home_team_name'), "
    "json_extract(decision_payload_json, '$.canonical_away_team_name')"
)
LEDGER_NAMES = (
    "pick_id",
    "ledger_tier",
    "model_id",
    "event_id",
    "market_type",
    "selection",
    "line",
    "market_probability",
    "created_at_utc",
    "event_start_utc",
    "provenance",
    "source",
    "timestamp_valid",
    "reconstructed",
    "record_id",
    "archive_path",
    "home_name",
    "away_name",
)


def first_sightings(ledgers_db: Path) -> list[dict[str, Any]]:
    """Earliest row per (tier, model, event, market, selection) among verified Polymarket executable quotes
    (provenance decision_time_executable_quote, source polymarket_us, timestamp_valid 'True', reconstructed not
    'True'; the flags are stored as strings). No result, pnl, score or close field is selected."""
    conn = sqlite3.connect(f"{Path(ledgers_db).resolve().as_uri()}?mode=ro", uri=True, timeout=10.0)
    try:
        rows = conn.execute(
            f"SELECT {LEDGER_SELECT} FROM ledger_records WHERE sport = 'ncaaf' AND created_at_utc >= ?",
            (COHORT_KICKOFF_FROM[:10],),
        ).fetchall()
    finally:
        conn.close()
    best: dict[tuple, dict[str, Any]] = {}
    for rec in rows:
        r = dict(zip(LEDGER_NAMES, rec, strict=True))
        if r["provenance"] != "decision_time_executable_quote" or r["source"] != "polymarket_us":
            continue
        if str(r["timestamp_valid"]).strip().lower() not in ("true", "1"):
            continue
        if str(r["reconstructed"]).strip().lower() in ("true", "1"):
            continue
        mt = str(r["market_type"]).lower()
        if mt not in ("moneyline", "spread", "total") or not r["event_id"]:
            continue
        key = (r["ledger_tier"], r["model_id"], str(r["event_id"]), mt, str(r["selection"]).lower())
        cur = best.get(key)
        if cur is None or (str(r["created_at_utc"]), str(r["pick_id"])) < (
            str(cur["created_at_utc"]),
            str(cur["pick_id"]),
        ):
            best[key] = r
    return sorted(best.values(), key=lambda x: (str(x["created_at_utc"]), str(x["pick_id"])))


def snapshot_digest(row: Mapping[str, Any]) -> str:
    """phase-1 inventory ``_digest``: sha256 of the canonical snapshot row (keys starting '_' dropped)."""
    payload = {k: v for k, v in row.items() if not str(k).startswith("_")}
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


_QUALIFIERS = frozenset(
    {
        "state",
        "tech",
        "international",
        "am",
        "south",
        "north",
        "east",
        "west",
        "southern",
        "northern",
        "eastern",
        "western",
        "central",
        "atlantic",
    }
)


_GENERIC = frozenset({"new", "san", "old", "the", "of", "university", "college"})


def _toks(name: str) -> list[str]:
    import unicodedata

    text = str(name or "").replace("&", "")
    folded = "".join(
        "" if unicodedata.combining(c) else (c.lower() if c.isalnum() else " ")
        for c in unicodedata.normalize("NFKD", text)
    )
    alias = {"st": "state", "la": "louisiana"}
    return [alias.get(t, t) for t in folded.split()]


def name_match(pm: str, espn: str) -> bool:
    """Polymarket short team name vs ESPN canonical name. The qualifier tokens (state, tech, A&M, compass words,
    central, atlantic) must agree ('Oklahoma' is not 'Oklahoma State', 'South Florida' is not 'Florida
    Atlantic'); then a shared distinctive token, a prefix ('LA' / 'Louisiana', 'App' / 'Appalachian', 'K' /
    'Kansas' when a qualifier also matched), the ESPN initials ('NM' / New Mexico) or 'U'+prefix ('UMass')."""
    la, lb = _toks(pm), _toks(espn)
    a, b = set(la), set(lb)
    qa, qb = a & _QUALIFIERS, b & _QUALIFIERS
    if not a or not b or qa != qb:
        return False
    core_a = [t for t in la if t not in _QUALIFIERS]
    core_b = [t for t in lb if t not in _QUALIFIERS]
    if not core_a:
        return False
    initials = "".join(t[0] for t in core_b)
    core_a = [t for t in core_a if t not in _GENERIC] or core_a
    core_b = [t for t in core_b if t not in _GENERIC]
    if {t for t in core_a if len(t) >= 3} & set(core_b):
        return True
    for t in core_a:
        if len(t) >= 2 and initials.startswith(t):
            return True
        if any((len(t) >= 2 or qa) and x.startswith(t) for x in core_b):
            return True
        if core_b and len(core_b[0]) >= 2 and t.startswith(core_b[0]):  # 'ULM' / 'UL Monroe'
            return True
        if t.startswith("u") and len(t) >= 4 and any(x.startswith(t[1:]) for x in core_b):
            return True
    return False


def snapshot_contract(r: Mapping[str, Any], snap: Mapping[str, Any], side: str) -> dict[str, Any]:
    """The contract a snapshot side pays on, in ledger terms (selection, line), and the event identity check.

    Spread: long pays when ``team`` covers ``line``; short when the other team covers ``-line``. Moneyline: long
    pays when ``team`` wins. Total: the side whose description starts with Over / Under at ``line``."""
    title = str(snap.get("event_title") or "")
    parts = title.split(" vs. ")
    out: dict[str, Any] = {"snap_title": title, "snap_start": snap.get("event_start_utc")}
    home, away = str(r.get("home_name") or ""), str(r.get("away_name") or "")
    if len(parts) != 2:
        out["identity"] = "unresolved"
        return out
    x, y = parts
    straight = name_match(x, away) and name_match(y, home)
    swapped = name_match(x, home) and name_match(y, away)
    out["identity"] = (
        "match"
        if (straight or swapped) and not (straight and swapped)
        else ("unresolved" if straight and swapped else "mismatch")
    )
    mt = str(r["market_type"]).lower()
    if out["identity"] != "match":
        return out
    team = str(snap.get("team") or "")
    t_side = None
    if name_match(team, away) and not name_match(team, home):
        t_side = "away"
    elif name_match(team, home) and not name_match(team, away):
        t_side = "home"
    other = {"home": "away", "away": "home"}
    if mt == "total":
        desc = str((snap.get(side) or {}).get("description") or "").lower()
        sel = "over" if desc.startswith("o") else "under" if desc.startswith("u") else None
        line = snap.get("line")
        out["contract"] = None if sel is None or line is None else (sel, float(line))
        return out
    if t_side is None:
        out["identity"] = "unresolved"
        return out
    sel = t_side if side == "long" else other[t_side]
    if mt == "moneyline":
        out["contract"] = (sel, None)
        return out
    line = snap.get("line")
    if line is None:
        out["identity"] = "unresolved"
        return out
    out["contract"] = (sel, float(line) if side == "long" else -float(line))
    return out


def orientation(r: Mapping[str, Any], contract: tuple[str, float | None] | None) -> str:
    if contract is None:
        return "unresolved"
    sel = str(r["selection"]).lower()
    if contract[0] != sel:
        return "disagree"
    if contract[1] is None:
        return "agree"
    try:
        return "agree" if abs(float(r["line"]) - contract[1]) < 1e-6 else "disagree"
    except (TypeError, ValueError):
        return "unresolved"


def recover_asks(rows: Sequence[dict[str, Any]], runtime_root: Path) -> dict[str, Any]:
    """Attach the executable ask and the market family to each first-sighting row from its snapshot record
    (matched by digest in the archive date's runtime snapshot file). The ask is the snapshot side whose ask is
    within 0.6 cents of the stored market_probability (the stored value is the ask passed through a rounding
    conversion); otherwise the row is flagged ask_unrecovered and dropped from ROI."""
    import structural as st

    want: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if r.get("record_id"):
            date = Path(str(r.get("archive_path") or "").replace("\\", "/")).parent.name
            want[date].append(r)
    counts = {"rows": len(rows), "record_found": 0, "ask_recovered": 0, "no_record_id": 0}
    counts["no_record_id"] = sum(1 for r in rows if not r.get("record_id"))
    for date, rs in want.items():
        path = runtime_root / "odds" / "ncaaf" / date / "polymarket_snapshots.jsonl"
        if not path.is_file():
            continue
        ids = {r["record_id"] for r in rs}
        found: dict[str, dict[str, Any]] = {}
        for snap in _jsonl(path):
            d = snapshot_digest(snap)
            if d in ids:
                found[d] = snap
        for r in rs:
            snap = found.get(r["record_id"])
            if snap is None:
                continue
            counts["record_found"] += 1
            r["family"] = st.market_family(
                str(snap.get("market_slug") or ""), str(snap.get("market_type") or "")
            )[0]
            mp = float(r["market_probability"]) if r.get("market_probability") is not None else math.nan
            [
                float((snap.get(s) or {}).get("ask"))
                for s in ("long", "short")
                if (snap.get(s) or {}).get("ask") is not None
            ]
            sides = [
                sd
                for sd in ("long", "short")
                if (snap.get(sd) or {}).get("ask") is not None and abs(float(snap[sd]["ask"]) - mp) <= 0.006
            ]
            if not sides:
                continue
            # both sides within 0.6 cents (a 50/50 book): take the side whose contract is the ledger's selection
            info = {sd: snapshot_contract(r, snap, sd) for sd in sides}
            agree = [sd for sd in sides if orientation(r, info[sd].get("contract")) == "agree"]
            side = agree[0] if agree else min(sides, key=lambda sd: abs(float(snap[sd]["ask"]) - mp))
            r.update(info[side])
            r["snap_side"] = side
            r["ask"] = float(snap[side]["ask"])
            r["orientation"] = (
                orientation(r, info[side].get("contract")) if r["identity"] == "match" else "n/a"
            )
            counts["ask_recovered"] += 1
    for r in rows:
        key = f"{r.get('identity', 'no_snapshot')}:{r.get('orientation', 'n/a')}"
        counts[key] = counts.get(key, 0) + 1
    return counts


def grade_contract(contract: tuple[str, float | None], market: str, score: Mapping[str, Any]) -> bool | None:
    """Grade the contract the ask actually pays on (selection, line) with the ledger convention."""
    return grade({"market_type": market, "selection": contract[0], "line": contract[1]}, score)


def grade(row: Mapping[str, Any], score: Mapping[str, Any]) -> bool | None:
    """Won (True/False) or None for a push / unparseable row; ledger convention: ``line`` is the selected side's
    line (spread: selected margin + line > 0 covers; total: over when total > line)."""
    mt, sel = str(row["market_type"]).lower(), str(row["selection"]).lower()
    m = float(score["margin"])
    if mt == "moneyline":
        if m == 0:
            return None
        return (m > 0) if sel == "home" else (m < 0)
    try:
        line = float(row["line"])
    except (TypeError, ValueError):
        return None
    if mt == "spread":
        v = (m if sel == "home" else -m) + line
        return None if v == 0 else (v > 0) if sel in ("home", "away") else None
    t = float(score["total"])
    if t == line:
        return None
    return (t > line) if sel == "over" else (t < line) if sel == "under" else None


def runtime_paths() -> Any:
    from model_prediction.runtime_paths import RuntimePaths

    return RuntimePaths.resolve(require_external_runtime=True)
