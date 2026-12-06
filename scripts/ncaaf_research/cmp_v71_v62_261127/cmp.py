"""quick-261127-cmp-ncaaf-v71-v62: NCAAF cfb-structural-v7.1 vs cfb-structural-v6.2 on every settled 2026 game.

DESCRIPTIVE comparison addendum (operator 2026-11-27: "compare 7.1 and v6 on all settled games"). No discovery, no
tuning, no fit: every number comes from a frozen artifact or a phase-1 fit through 2025. Read-only on the runtime
ledger and stores; nothing is served, promoted or written outside this script's output directory.

Sources
- v6.2: the Flat-tier challenger's own ledger rows (read-only). Its rationale string carries the fair margin, total
  and the two SDs it priced with; probabilities at any line are rebuilt with the read-only src pmf
  (``CFBStructuralV62Model.margin_pmf`` balanced, ``total_pmf``) and must reproduce every stored ledger probability
  within PARITY_TOL (hard stop otherwise). v6.2's margin and total ARE the timestamped market line (blend w = 1).
- v7.1: the production serving path's inputs captured in ``outputs/ncaaf/challenger_261127/w3_rows.jsonl`` (sha
  pinned; ``price_v7_slate`` read-only, each game fit at its research decision time) priced by the phase-1 research
  reproduction of the frozen v7.1 spec; the served v7.1 ledger rows must reproduce within PARITY_TOL (hard stop).
  Its own full 2026 set adds the phase-1 forward walk (games to 2026-11-21T01:00Z, ARM A).
- V6: the phase-1 V6 calibrators fit on the prior-season train window (spread beta, total isotonic, ML beta),
  applied to v7.1 ("V6-calibrated v7.1").

``build``      OUTCOME-FREE: cohort A, the v7.1 own-set index, the PnL keys with every bet decision, parity gates.
``coverage``   OUTCOME-FREE n, MDE (prior-season proxy), decision-time gaps, bet counts and ROI MDE.
``rule``       addendum rule JSON + sha256.   ``verify-pin``  recompute it.
``run``        --opt-in token: the one logged read (refused when the addendum is not committed or already read).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sqlite3
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "forward_261127"))

import accuracy as acc

pnl = acc.pnl
fw = pnl.fw
fc = fw.fc
nc = fc.nc
REPO = fw.REPO
OUT = REPO / "outputs" / "ncaaf" / "cmp_v71_v62_261127"
COHORT = OUT / "cohort_A.jsonl"
V71_B = OUT / "v71_own_set.jsonl"
KEYS = OUT / "keys.jsonl"
MANIFEST = OUT / "manifest.json"
COVERAGE = OUT / "coverage.json"
RESULT = OUT / "result.json"
CARD = OUT / "card.md"
READ_LOG = OUT / "read_log.jsonl"
RULE_PATH = HERE / "rule_cmp_v71_v62_261127.json"
RULE_SHA_PATH = HERE / "rule_cmp_v71_v62_261127.sha256"
W3_ROWS = REPO / "outputs" / "ncaaf" / "challenger_261127" / "w3_rows.jsonl"
W3_MANIFEST = REPO / "outputs" / "ncaaf" / "challenger_261127" / "w3_manifest.json"
ACC_RESULT = REPO / "outputs" / "ncaaf" / "forward_261127" / "acc_result.json"
V62, V71 = "cfb-structural-v6.2", "cfb-structural-v7.1"
PARITY_TOL = 1e-3  # probability; both parities measured below 1e-4 at build
EARLY_SEASON_LAST_WEEK = 6  # v7.1 own set: season weeks 1-6 early, 7+ late
A_EARLY_WEEK = "2026-W47"  # cohort A: ISO week 2026-W47 early, later weeks late
MIN_N, ALPHA, POWER_Z = 100, 0.05, 0.8416212335729143
SMALLEST = {
    "margin_abs": 0.25,
    "total_abs": 0.25,
    "ml_brier": 0.0043,
    "cover_brier": 0.0043,
    "over_brier": 0.0043,
}
RX = re.compile(r"fair margin ([-+]?\d+\.\d+), total (\d+\.\d+), SD (\d+\.\d+)/(\d+\.\d+)")
RULES = ("v71", "v71_V6", "v62")
OTHER = {"home": "away", "away": "home", "over": "under", "under": "over"}


def t(s: Any) -> datetime:
    return datetime.fromisoformat(str(s))


def week_of(start: str) -> str:
    return pnl.iso_week(nc.eastern_date(start))


# ================================================================================================ v6.2 (ledger)
class V62Pricer:
    """Rebuild v6.2 probabilities from the parameters a ledger row was priced with (read-only src pmfs)."""

    def __init__(self) -> None:
        from model_prediction.models.cfb_structural_v62 import cfb_structural_v62_model

        self.m = cfb_structural_v62_model()

    def pmfs(self, prm: Mapping[str, float]) -> tuple[np.ndarray, np.ndarray]:
        return (
            self.m.margin_pmf(prm["mu"], prm["sdm"], balanced=True),
            self.m.total_pmf(prm["tot"], prm["sdt"]),
        )

    def p_home(self, prm: Mapping[str, float]) -> float:
        pm, _ = self.pmfs(prm)
        g = self.m.margin_grid
        up, dn = float(pm[g > 0].sum()), float(pm[g < 0].sum())
        return up / (up + dn)

    def p_home_cover(self, prm: Mapping[str, float], hsl: float) -> float:
        """P(home covers home spread line ``hsl`` | no push)."""
        pm, _ = self.pmfs(prm)
        g, thr = self.m.margin_grid, -float(hsl)
        up, dn = float(pm[g > thr].sum()), float(pm[g < thr].sum())
        return up / (up + dn) if up + dn > 0 else math.nan

    def p_over(self, prm: Mapping[str, float], line: float) -> float:
        _, pt = self.pmfs(prm)
        tg = self.m.total_grid
        up, dn = float(pt[tg > line].sum()), float(pt[tg < line].sum())
        return up / (up + dn) if up + dn > 0 else math.nan

    def contract(self, prm: Mapping[str, float], market: str, sel: str, line: float | None) -> float:
        if market == "moneyline":
            ph = self.p_home(prm)
            return ph if sel == "home" else 1 - ph
        if market == "spread":
            ph = self.p_home_cover(prm, line if sel == "home" else -line)
            return ph if sel == "home" else 1 - ph
        po = self.p_over(prm, line)
        return po if sel == "over" else 1 - po


def parse_params(rationale: str) -> dict[str, float]:
    m = RX.search(str(rationale or ""))
    if not m or "anchor-blended" not in rationale:
        raise ValueError(f"unparseable or non-anchored v6.2 rationale: {rationale[:120]!r}")
    mu, tot, sdm, sdt = map(float, m.groups())
    return {"mu": mu, "tot": tot, "sdm": sdm, "sdt": sdt}


def v62_ledger(db: Path) -> dict[str, dict[str, Any]]:
    """Every pre-kickoff v6.2 row per event. No result, pnl, status or score field is selected."""
    conn = sqlite3.connect(f"{Path(db).resolve().as_uri()}?mode=ro", uri=True, timeout=10.0)
    try:
        rows = conn.execute(
            "SELECT event_id, event_start_utc, market_type, selection, line, model_probability, created_at_utc, "
            "pick_id, json_extract(decision_payload_json, '$.rationale') FROM ledger_records "
            "WHERE sport = 'ncaaf' AND model_id = ?",
            (V62,),
        ).fetchall()
    finally:
        conn.close()
    out: dict[str, dict[str, Any]] = {}
    for e, start, mt, sel, line, p, ts, pid, rat in sorted(rows, key=lambda x: (x[6], x[7])):
        if t(ts) >= t(start):
            continue
        rec = out.setdefault(str(e), {"start": start, "rows": [], "runs": {}, "first_by_market": {}})
        prm = parse_params(rat)
        mt = str(mt).lower()
        row = {
            "created": ts,
            "market": mt,
            "sel": str(sel).lower(),
            "line": None if line is None or mt == "moneyline" else float(line),
            "p": float(p),
            **prm,
        }
        rec["rows"].append(row)
        rec["runs"].setdefault(ts, prm)
        rec["first_by_market"].setdefault(mt, row)
    for rec in out.values():
        rec["runs"] = [{"created": k, **v} for k, v in sorted(rec["runs"].items())]
    return out


def v62_at(rec: Mapping[str, Any], when: str) -> dict[str, Any] | None:
    """v6.2's latest run created at or before ``when`` (None: v6.2 had not priced the game yet)."""
    best = None
    for r in rec["runs"]:
        if t(r["created"]) <= t(when):
            best = r
    return best


def v62_parity(ev: Mapping[str, Any], pr: V62Pricer) -> dict[str, Any]:
    dev = [
        abs(pr.contract(r, r["market"], r["sel"], r["line"]) - r["p"]) for e in ev.values() for r in e["rows"]
    ]
    return {"rows": len(dev), "max_abs_dev": max(dev) if dev else None, "tol": PARITY_TOL}


# ================================================================================================ v7.1
def v71_parity(db: Path) -> dict[str, Any]:
    """Served v7.1 ledger rows vs the research reproduction on the row's own captured inputs."""
    conn = sqlite3.connect(f"{Path(db).resolve().as_uri()}?mode=ro", uri=True, timeout=10.0)
    try:
        rows = conn.execute(
            "SELECT market_type, selection, line, model_probability, "
            "json_extract(decision_payload_json, '$.model_input_snapshot_json') FROM ledger_records "
            "WHERE sport = 'ncaaf' AND model_id = ?",
            (V71,),
        ).fetchall()
    finally:
        conn.close()
    recs, meta = [], []
    for mt, sel, line, p, snap in rows:
        f = json.loads(snap)["features"]
        recs.append(
            {
                "home_e": f["model_inputs.home_expected"],
                "away_e": f["model_inputs.away_expected"],
                "home_games": f["model_inputs.home_games"],
                "away_games": f["model_inputs.away_games"],
                "is_fcs": bool(f["is_fbs_vs_fcs"]),
                "neutral": bool(f["model_inputs.neutral_site"]),
                "week": 0,
                "season": 2026,
            }
        )
        meta.append((str(mt).lower(), str(sel).lower(), line, float(p), float(f["projected_margin_home"])))
    if not recs:
        return {"rows": 0}
    pr = fc.arm_probs(recs, fc.arm_a())
    dp = [abs(pnl.contract_prob(pr, i, m[0], m[1], m[2]) - m[3]) for i, m in enumerate(meta)]
    dmu = [abs(float(pr["mu"][i]) - m[4]) for i, m in enumerate(meta)]
    return {"rows": len(dp), "max_abs_dev": max(dp), "max_abs_mu_dev": max(dmu), "tol": PARITY_TOL}


def v6_calibrators() -> dict[str, Any]:
    hz = json.loads(pnl.HEADS.read_text(encoding="utf-8"))["heads"]
    c = fw.frozen()["v6_frozen_calibrator"]
    beta = [c["coef_log_p"], c["coef_neg_log_1mp"], c["intercept"]]
    spec = json.loads((W3_ROWS.parent / "candidate_spec.json").read_text(encoding="utf-8"))
    if [round(x, 12) for x in beta] != [round(x, 12) for x in spec["cover"]["coefs"]]:
        raise RuntimeError("V6 spread beta differs between frozen_fit.json and the challenger spec")
    return {
        "spread": {"beta": beta},
        "total": {"isotonic": hz["a_total:V6"]["isotonic"]},
        "moneyline": {"beta": hz["a_moneyline:V6"]["beta"]},
    }


class V71Book:
    """v7.1 (raw and V6-calibrated) probabilities for walk-like rows, indexed by event id."""

    def __init__(self, rows: Sequence[Mapping[str, Any]], v6: Mapping[str, Any]) -> None:
        self.rows = list(rows)
        self.pos = {str(r["event_id"]): i for i, r in enumerate(self.rows)}
        self.pr = fc.arm_probs(self.rows, fc.arm_a())
        self.v6 = v6

    def raw(self, e: str, market: str, sel: str, line: float | None) -> float:
        return float(pnl.contract_prob(self.pr, self.pos[e], market, sel, line))

    def cal(self, e: str, market: str, sel: str, line: float | None) -> float:
        i = self.pos[e]
        if market == "moneyline":
            base, home_side = float(self.pr["p_home"][i]), sel == "home"
        elif market == "spread":
            base = fc.cover_prob(self.pr["pmf"][i], -line if sel == "home" else line)
            home_side = sel == "home"
        else:
            base, home_side = fc.over_prob(self.pr["tpmf"][i], line), sel == "over"
        if not math.isfinite(base):
            return math.nan
        q = pnl.apply_v6(self.v6, market, base)
        return q if home_side else 1 - q

    def game(self, e: str, hsl: float | None, tl: float | None) -> dict[str, float]:
        i = self.pos[e]
        pc = fc.cover_prob(self.pr["pmf"][i], -hsl) if hsl is not None else math.nan
        po = fc.over_prob(self.pr["tpmf"][i], tl) if tl is not None else math.nan
        ph = float(self.pr["p_home"][i])
        return {
            "mu": float(self.pr["mu"][i]),
            "tot": float(self.pr["tot"][i]),
            "p_home": ph,
            "p_cover": pc,
            "p_over": po,
            "V6_p_home": pnl.apply_v6(self.v6, "moneyline", ph),
            "V6_p_cover": pnl.apply_v6(self.v6, "spread", pc) if math.isfinite(pc) else math.nan,
            "V6_p_over": pnl.apply_v6(self.v6, "total", po) if math.isfinite(po) else math.nan,
        }


def w3_rows() -> list[dict[str, Any]]:
    man = json.loads(W3_MANIFEST.read_text(encoding="utf-8"))
    if nc.file_sha256(W3_ROWS) != man["rows_sha256"]:
        raise RuntimeError("w3_rows.jsonl does not match its manifest sha")
    return [r for r in fc._jsonl(W3_ROWS) if r["status"] == "ok"]


def walk_rows() -> list[dict[str, Any]]:
    return [r for r in fc.forward_walk() if "no_call" not in r]


def v71_rows_B() -> list[dict[str, Any]]:
    """v7.1's own 2026 set: the forward walk (to 2026-11-21T01:00Z) plus the W3 serving-path rows (after)."""
    out = []
    for r in walk_rows():
        out.append({**r, "src": "walk", "decision": r["decision_utc"], "season_week": int(r["week"])})
    for r in w3_rows():
        out.append({**r, "src": "w3", "decision": r["fit_decision_utc"], "season_week": None})
    ids = [str(r["event_id"]) for r in out]
    if len(ids) != len(set(ids)):
        raise RuntimeError("walk and W3 rows overlap")
    return out


# ================================================================================================ timing
def schedule_kickoffs() -> list[datetime]:
    root = Path(fc.runtime_paths().runtime_root)
    ks = []
    for r in fc._jsonl(root / "research" / "ncaaf_v7" / "schedule.jsonl"):
        k = nc.parse_kickoff(r.get("kickoff_utc"))
        if k is not None:
            ks.append(k)
    return sorted(set(ks))


def v71_known_at(quote: str, decision: str, kicks: Sequence[datetime]) -> bool:
    """True when v7.1's prediction carries no information newer than the quote: its decision is at or before the
    quote, or no scheduled game becomes admitted (kickoff + 5 h) between the quote and the decision."""
    from model_prediction.features.cfb_features_v7 import admitted

    q, d = t(quote), t(decision)
    if d <= q:
        return True
    return not any(admitted(k, d) and not admitted(k, q) for k in kicks if k <= d)


# ================================================================================================ completion
def completed_ids() -> set[str]:
    """Events final in the local finals file. Only the completion flag is kept; no score is retained."""
    out = set()
    for g in fc._jsonl(fc.SCORES):
        st = str(g.get("status") or g.get("state") or "").lower()
        if st == "completed" and g.get("home_score") is not None and g.get("away_score") is not None:
            out.add(str(g["event_id"]))
    return out


def ledger_settled_events(db: Path, model: str) -> set[str]:
    conn = sqlite3.connect(f"{Path(db).resolve().as_uri()}?mode=ro", uri=True, timeout=10.0)
    try:
        return {
            str(e)
            for (e,) in conn.execute(
                "SELECT DISTINCT event_id FROM ledger_records WHERE sport = 'ncaaf' AND model_id = ? "
                "AND status = 'settled'",
                (model,),
            )
        }
    finally:
        conn.close()


# ================================================================================================ build
class _Shim:
    def __init__(self, ledger: list[dict[str, Any]]) -> None:
        self.ledger = ledger


def _key_out(k: Mapping[str, Any], set_name: str) -> dict[str, Any]:
    return {
        "set": set_name,
        "key": k["key"],
        "event_id": str(k["event_id"]),
        "market": k["market"],
        "sel": k["sel"],
        "cline": k["cline"],
        "ask": float(k["ask"]),
        "quote_created_utc": k["created_at_utc"],
        "first_model": k["model_id"],
        "tier": k["ledger_tier"],
        "start": k["start"],
        "week": k["week"],
        "date": k["date"],
    }


def _decide(rec: dict[str, Any], probs: Mapping[str, float | None]) -> None:
    hurdle = rec["ask"] + float(fc.taker_fee(rec["ask"]))
    rec["hurdle"] = hurdle
    for name, p in probs.items():
        rec[f"p_{name}"] = p
        rec[f"bet_{name}"] = bool(p is not None and math.isfinite(p) and p >= hurdle)


def cmd_build(_: argparse.Namespace) -> int:
    from pathlib import Path as _P

    OUT.mkdir(parents=True, exist_ok=True)
    rp = fc.runtime_paths()
    db = rp.ledgers_db
    pr62 = V62Pricer()
    ev62 = v62_ledger(db)
    par62 = v62_parity(ev62, pr62)
    par71 = v71_parity(db)
    if par62["max_abs_dev"] is None or par62["max_abs_dev"] > PARITY_TOL:
        print(f"STOP: v6.2 reconstruction parity {par62}", file=sys.stderr)
        return 2
    if par71.get("rows") and par71["max_abs_dev"] > PARITY_TOL:
        print(f"STOP: v7.1 reproduction parity {par71}", file=sys.stderr)
        return 2
    v6 = v6_calibrators()
    rows_b = v71_rows_B()
    book = V71Book(rows_b, v6)
    by_id = {str(r["event_id"]): r for r in rows_b}
    w3 = {str(r["event_id"]): r for r in w3_rows()}
    done = completed_ids()
    kicks = schedule_kickoffs()

    # ---- cohort A: every v6.2 game final locally that the v7.1 serving path priced (W3 rows)
    cohort = []
    for e, rec in sorted(ev62.items(), key=lambda x: (x[1]["start"], x[0])):
        if e not in done or e not in w3:
            continue
        w = w3[e]
        first = rec["runs"][0]
        fbm = rec["first_by_market"]
        sp, tt = fbm.get("spread"), fbm.get("total")
        hsl = None if sp is None else (sp["line"] if sp["sel"] == "home" else -sp["line"])
        tl = None if tt is None else tt["line"]
        aligned = v62_at(rec, w["fit_decision_utc"])
        prm_ml = fbm.get("moneyline") or first
        g71 = book.game(e, hsl, tl)
        v62p = {
            "mu": first["mu"],
            "tot": first["tot"],
            "p_home": pr62.p_home(prm_ml),
            "p_cover": pr62.p_home_cover(sp, hsl) if sp is not None else math.nan,
            "p_over": pr62.p_over(tt, tl) if tt is not None else math.nan,
        }
        v62al = (
            None
            if aligned is None
            else {
                "mu": aligned["mu"],
                "tot": aligned["tot"],
                "p_home": pr62.p_home(aligned),
                "p_cover": pr62.p_home_cover(aligned, hsl) if hsl is not None else math.nan,
                "p_over": pr62.p_over(aligned, tl) if tl is not None else math.nan,
            }
        )
        cohort.append(
            {
                "event_id": e,
                "start_utc": rec["start"],
                "date": nc.eastern_date(rec["start"]),
                "week": week_of(rec["start"]),
                "v71_fit_decision_utc": w["fit_decision_utc"],
                "v62_first_created_utc": first["created"],
                "v62_first_ml_created_utc": None if "moneyline" not in fbm else fbm["moneyline"]["created"],
                "v62_aligned_created_utc": None if aligned is None else aligned["created"],
                "gap_hours_v71_fit_minus_v62_first": (
                    t(w["fit_decision_utc"]) - t(first["created"])
                ).total_seconds()
                / 3600,
                "score_hsl": hsl,
                "score_total_line": tl,
                "score_line_source": "v6.2 earliest pre-kickoff Polymarket spread / total contract line",
                "v71": g71,
                "v62": v62p,
                "v62_aligned": v62al,
                "game_class": w.get("game_class"),
            }
        )
    a_ids = {r["event_id"] for r in cohort}

    # ---- PnL keys (verified first sightings, recovered ask, full-game family, identity match)
    led = fc.first_sightings(db)
    ask_counts = fc.recover_asks(led, _P(rp.runtime_root))
    # walk games are settled by construction (the pinned v5 replay outcome set); W3 games need a local final
    b_ids = {e for e, r in by_id.items() if r["src"] == "walk" or e in done}
    keys: list[dict[str, Any]] = []

    def v71_probs(e: str, k: Mapping[str, Any], quote: str) -> dict[str, float | None]:
        ok = v71_known_at(quote, by_id[e]["decision"], kicks)
        if not ok:
            return {"v71": None, "v71_V6": None}
        return {
            "v71": book.raw(e, k["market"], k["sel"], k["cline"]),
            "v71_V6": book.cal(e, k["market"], k["sel"], k["cline"]),
        }

    # A primary: earliest sighting at or after v6.2's first pre-kickoff row for the event
    aligned_led = [
        r
        for r in led
        if str(r["event_id"]) in a_ids
        and t(r["created_at_utc"]) >= t(ev62[str(r["event_id"])]["runs"][0]["created"])
    ]
    for k in pnl.key_rows(_Shim(aligned_led), per_model=False):
        e = str(k["event_id"])
        rec = _key_out(k, "A_aligned")
        p62src = v62_at(ev62[e], k["created_at_utc"])
        probs = v71_probs(e, k, k["created_at_utc"])
        probs["v62"] = None if p62src is None else pr62.contract(p62src, k["market"], k["sel"], k["cline"])
        rec["v62_src_created_utc"] = None if p62src is None else p62src["created"]
        rec["v71_known_at_quote"] = probs["v71"] is not None
        _decide(rec, probs)
        keys.append(rec)
    # A look-ahead: the original all-model first sightings, v6.2 earliest run and v7.1 regardless of timing
    for k in pnl.key_rows(_Shim(led), per_model=False):
        e = str(k["event_id"])
        if e not in a_ids:
            continue
        rec = _key_out(k, "A_lookahead")
        first = ev62[e]["runs"][0]
        rec["quote_before_v62_first"] = t(k["created_at_utc"]) < t(first["created"])
        rec["v71_known_at_quote"] = v71_known_at(k["created_at_utc"], by_id[e]["decision"], kicks)
        _decide(
            rec,
            {
                "v71": book.raw(e, k["market"], k["sel"], k["cline"]),
                "v71_V6": book.cal(e, k["market"], k["sel"], k["cline"]),
                "v62": pr62.contract(first, k["market"], k["sel"], k["cline"]),
            },
        )
        keys.append(rec)
    # v7.1 own set: every verified first sighting on its final 2026 games, timing rule applied
    for k in pnl.key_rows(_Shim(led), per_model=False):
        e = str(k["event_id"])
        if e not in b_ids:
            continue
        rec = _key_out(k, "B_v71")
        rec["season_week"] = by_id[e]["season_week"]
        rec["src"] = by_id[e]["src"]
        probs = v71_probs(e, k, k["created_at_utc"])
        rec["v71_known_at_quote"] = probs["v71"] is not None
        _decide(rec, probs)
        keys.append(rec)
    # as served: each model's own first-sighting rows (the model called them), any final game
    for k in pnl.key_rows(_Shim(led), per_model=True):
        if k["model_id"] not in (V62, V71) or str(k["event_id"]) not in done:
            continue
        rec = _key_out(k, f"served_{k['model_id']}")
        rec["model_id"] = k["model_id"]
        keys.append(rec)

    own = []
    for r in rows_b:
        e = str(r["event_id"])
        own.append(
            {
                "event_id": e,
                "src": r["src"],
                "start_utc": r["start_utc"],
                "decision_utc": r["decision"],
                "season_week": r["season_week"],
                "week": week_of(r["start_utc"]),
                "final_at_build": e in b_ids,
                "capture_hsl": (w3.get(e, {}).get("line") or {}).get("hsl"),
                "capture_total": (w3.get(e, {}).get("line") or {}).get("total"),
            }
        )
    nc.write_jsonl(COHORT, cohort)
    nc.write_jsonl(KEYS, keys)
    nc.write_jsonl(V71_B, own)
    settled62 = ledger_settled_events(db, V62)
    man = {
        "id": "ncaaf-cmp-v71-v62-build-261127",
        "as_of_utc": fw.now_iso(),
        "outcome_free": True,
        "parity": {"v62": par62, "v71": par71},
        "w3_rows_sha256": nc.file_sha256(W3_ROWS),
        "walk_sha256": nc.file_sha256(fc.V71_WALK_HOLDOUT),
        "v71_spec_sha256": nc.file_sha256(fw._b().V71_SPEC),
        "v62_artifact_hash": pr62.m.artifact_hash,
        "v6_calibrators": v6,
        "v62_events_pre_kickoff": len(ev62),
        "cohort_A_games": len(cohort),
        "v62_events_not_final_locally": sorted(e for e in ev62 if e not in done),
        "v62_ledger_settled_without_local_final": sorted(e for e in settled62 if e in ev62 and e not in done),
        "v62_final_not_in_w3": sorted(e for e in ev62 if e in done and e not in w3),
        "v71_own_set": {
            "walk": sum(1 for r in own if r["src"] == "walk"),
            "w3": sum(1 for r in own if r["src"] == "w3"),
            "final_at_build": sum(1 for r in own if r["final_at_build"]),
        },
        "ask_recovery": ask_counts,
        "keys_by_set": dict(Counter(k["set"] for k in keys)),
        "cohort_sha256": nc.file_sha256(COHORT),
        "keys_sha256": nc.file_sha256(KEYS),
        "v71_own_set_sha256": nc.file_sha256(V71_B),
        "code_sha256": nc.file_sha256(Path(__file__)),
    }
    nc.write_json(MANIFEST, man)
    print(json.dumps({k: v for k, v in man.items() if k not in ("v6_calibrators", "ask_recovery")}, indent=1))
    return 0


# ================================================================================================ coverage
def w1_proxy() -> dict[str, dict[str, float]]:
    """Prior-season (phase-1 holdout, read before) per-game SD and week design effect of the paired loss
    'v6.2 on the ESPN close minus v7.1' per metric; v6.2 is rebuilt with its own pmfs at the close (its anchor)."""
    pr62 = V62Pricer()
    fr = pnl._ev().load_frame()
    m = fr.window == "holdout"
    ids = fr.event_id[m]
    outcomes, _ = nc.join_outcomes(list(ids))
    base = fr.base[m]
    ym = np.array([outcomes[e]["margin"] for e in ids], dtype=float)
    yt = np.array([outcomes[e]["total"] for e in ids], dtype=float)
    cm, ct = base["close_home_margin"].to_numpy(float), base["close_total"].to_numpy(float)
    hsl = -cm
    v62 = {"mu": cm, "tot": ct, "p_home": [], "p_cover": [], "p_over": []}
    for mu, tot in zip(cm, ct, strict=True):
        if not (np.isfinite(mu) and np.isfinite(tot)):
            for k in ("p_home", "p_cover", "p_over"):
                v62[k].append(np.nan)
            continue
        prm = {"mu": mu, "tot": tot, "sdm": pr62.m.margin_sd(mu, tot), "sdt": pr62.m.total_sd(tot)}
        v62["p_home"].append(pr62.p_home(prm))
        v62["p_cover"].append(pr62.p_home_cover(prm, -mu))
        v62["p_over"].append(pr62.p_over(prm, tot))
    v62 = {k: np.asarray(v, float) for k, v in v62.items()}
    v71 = {
        "mu": base["v71_mu"].to_numpy(float),
        "tot": base["v71_tot"].to_numpy(float),
        "p_home": base["v71_p_home_win"].to_numpy(float),
        "p_cover": base["v71_p_home_cover"].to_numpy(float),
        "p_over": base["v71_p_over"].to_numpy(float),
    }
    l62 = acc.losses(v62, ym, yt, hsl, ct)
    l71 = acc.losses(v71, ym, yt, hsl, ct)
    weeks = np.array([f"{s}-{w:02d}" for s, w in zip(fr.season[m], fr.week[m], strict=True)])
    out = {}
    for k in SMALLEST:
        d = l62[k] - l71[k]
        ok = np.isfinite(d)
        sd = float(np.std(d[ok], ddof=1))
        se = sd / math.sqrt(ok.sum())
        out[k] = {
            "n": int(ok.sum()),
            "mean": float(d[ok].mean()),
            "sd": sd,
            "deff_week": float(np.std(fc.boot_dist(d[ok], weeks[ok]))) / se,
        }
    return out


def mde(n: int, p: Mapping[str, float]) -> float:
    if n <= 0:
        return math.inf
    return (fc.z(1 - ALPHA / 2) + POWER_Z) * p["sd"] * max(1.0, p["deff_week"]) / math.sqrt(n)


def roi_mde(asks: Sequence[float]) -> float | None:
    """Outcome-free iid ROI MDE (points) at fair prices: win probability = ask, 1 unit at ask + fee."""
    if len(asks) < 2:
        return None
    a = np.asarray(asks, float)
    c = a + fc.taker_fee(a)
    var = a * (1 - a) / c**2
    return 100 * pnl.Z_MDE * float(np.sqrt(var.mean())) / math.sqrt(len(a))


def cmd_coverage(_: argparse.Namespace) -> int:
    proxy = w1_proxy()
    cohort = list(fc._jsonl(COHORT))
    keys = list(fc._jsonl(KEYS))
    n = {
        "margin_abs": len(cohort),
        "total_abs": len(cohort),
        "ml_brier": len(cohort),
        "cover_brier": sum(1 for r in cohort if r["score_hsl"] is not None),
        "over_brier": sum(1 for r in cohort if r["score_total_line"] is not None),
    }
    gaps = sorted(r["gap_hours_v71_fit_minus_v62_first"] for r in cohort)
    bets: dict[str, Any] = {}
    for s in ("A_aligned", "A_lookahead", "B_v71"):
        ks = [k for k in keys if k["set"] == s]
        cell: dict[str, Any] = {"keys": len(ks), "keys_by_market": dict(Counter(k["market"] for k in ks))}
        for rule in RULES:
            if f"bet_{rule}" not in (ks[0] if ks else {}):
                continue
            for mk in ("moneyline", "spread", "total", "all"):
                b = [k for k in ks if k[f"bet_{rule}"] and (mk == "all" or k["market"] == mk)]
                cell[f"{rule}:{mk}"] = {"n_bets": len(b), "roi_mde_pts": roi_mde([k["ask"] for k in b])}
        if s == "A_aligned":
            cell["v62_no_call_no_prior_row"] = sum(1 for k in ks if k["p_v62"] is None)
            cell["v71_no_call_timing"] = sum(1 for k in ks if not k["v71_known_at_quote"])
        if s == "A_lookahead":
            cell["quote_before_v62_first_row"] = sum(1 for k in ks if k["quote_before_v62_first"])
            cell["v71_not_known_at_quote"] = sum(1 for k in ks if not k["v71_known_at_quote"])
        if s == "B_v71":
            cell["v71_no_call_timing"] = sum(1 for k in ks if not k["v71_known_at_quote"])
        bets[s] = cell
    for s in (f"served_{V62}", f"served_{V71}"):
        ks = [k for k in keys if k["set"] == s]
        bets[s] = {
            mk: {"n_bets": len(b), "roi_mde_pts": roi_mde([k["ask"] for k in b])}
            for mk in ("moneyline", "spread", "total")
            for b in [[k for k in ks if k["market"] == mk]]
        }
    out = {
        "id": "ncaaf-cmp-v71-v62-coverage-261127",
        "as_of_utc": fw.now_iso(),
        "outcome_free_for_2026": True,
        "proxy_prior_season_holdout": proxy,
        "cohort_A": {
            k: {
                "n_games_max": v,
                "mde": mde(v, proxy[k]),
                "smallest": SMALLEST[k],
                "label_if_not_significant": "INSUFFICIENT-N"
                if (v < MIN_N or mde(v, proxy[k]) > SMALLEST[k])
                else "NO-DIFFERENCE",
            }
            for k, v in n.items()
        },
        "cohort_A_by_date": dict(Counter(r["date"] for r in cohort)),
        "cohort_A_by_week": dict(Counter(r["week"] for r in cohort)),
        "cohort_A_game_class": dict(Counter(str(r.get("game_class")) for r in cohort)),
        "decision_gap_hours_v71_fit_minus_v62_first": {
            "min": gaps[0],
            "median": gaps[len(gaps) // 2],
            "max": gaps[-1],
            "v62_first_after_v71_fit": sum(1 for g in gaps if g < 0),
        }
        if gaps
        else {},
        "cohort_A_no_aligned_v62_row": sum(1 for r in cohort if r["v62_aligned"] is None),
        "pnl": bets,
    }
    nc.write_json(COVERAGE, out)
    print(json.dumps(out, indent=1))
    return 0


# ================================================================================================ addendum
def build_rule() -> dict[str, Any]:
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    return {
        "id": "ncaaf-cmp-v71-v62-addendum-261127",
        "operator": "2026-11-27: 'compare 7.1 and v6 on all settled games'",
        "kind": "DESCRIPTIVE comparison: no discovery, no tuning, no fit, no confirmatory family, no promotion input",
        "interpretation": "'7.1' = cfb-structural-v7.1 (production serving path inputs, frozen spec through 2025); "
        "'v6' = cfb-structural-v6.2, the Flat-tier v6 challenger with settled ledger rows. Because 'v6' could also "
        "mean the phase-1 V6 calibration, V6-calibrated v7.1 is reported in the same tables",
        "by_construction": "v6.2's margin and total equal the timestamped DraftKings line at its decision time (blend "
        "w = 1.000), so v7.1 vs v6.2 is v7.1 vs that line; v6.2's cover / over probability at a line equal to its "
        "anchor is 50% (balanced pmf)",
        "sources": {
            "v62": "earliest pre-kickoff ledger row per game and market (read-only); probabilities rebuilt from the "
            "row's rationale parameters with the src pmfs; parity with every stored v6.2 probability <= 1e-3",
            "v71": "W3 serving-path inputs (challenger_261127/w3_rows.jsonl, sha pinned), frozen v7.1 spec, research "
            "reproduction; parity with every served v7.1 ledger probability <= 1e-3. Own set adds the phase-1 walk",
            "V6": "phase-1 V6 calibrators (spread beta, total isotonic, ML beta; prior-season train window)",
        },
        "game_sets": {
            "A": "every v6.2 game with a pre-kickoff v6.2 row, final in the local finals file at build, and priced "
            "by the v7.1 serving path (frozen list: cohort_A.jsonl)",
            "B_v62": "v6.2's own full set = A (every final v6.2 game is in W3)",
            "B_v71": "v7.1's own full 2026 set: forward walk (764, to 2026-11-21T01:00Z) + W3 (121), final ones",
        },
        "metrics": "margin MAE / RMSE / bias, total MAE / RMSE / bias, winner accuracy, ML Brier / log-loss, cover "
        "Brier and over Brier at v6.2's earliest Polymarket contract line (pushes excluded, no-push conditional "
        "probabilities), calibration bins (10 points); paired per game v6.2 loss minus v7.1 loss (positive = v7.1 "
        "more accurate) and v6.2 minus V6-calibrated v7.1 for probabilities",
        "secondary_accuracy": "v6.2 aligned: its latest run at or before v7.1's fit time",
        "cis": "bootstrap 4000 seed 17 clustered by game (primary for A), Eastern date and ISO week, with n_clusters; "
        "a CI on fewer than 5 clusters is shown but marked not usable",
        "labels": "IMPROVES-ACCURACY / WORSE only if n >= 100 and p < 0.05; else INSUFFICIENT-N if n < 100 or MDE > "
        "smallest effect (MAE 0.25 points, Brier 0.0043); else NO-DIFFERENCE. MDE from the prior-season proxy "
        "(v6.2 rebuilt on the ESPN close vs v7.1, phase-1 holdout). DESCRIPTIVE",
        "early_late": f"A: ISO week {A_EARLY_WEEK} early, later late. B_v71: season weeks 1-{EARLY_SEASON_LAST_WEEK} "
        "early, later (and every W3 game) late",
        "pnl": {
            "stake": "1 unit flat at the recovered real snapshot ask, fee 0.07 p (1 - p), push 0",
            "rule": "same for both: bet the key's contract when probability - ask - fee >= 0 (v7.1 raw, V6-calibrated "
            "v7.1, v6.2)",
            "keys_primary_A": "time-aligned: earliest verified sighting per (event, market, contract) at or after "
            "v6.2's first pre-kickoff row for the event; v6.2 priced from its latest run at or before the quote; "
            "v7.1 priced only if no scheduled game is admitted (kickoff + 5 h) between the quote and its fit, else "
            "NO_CALL",
            "keys_lookahead_A": "the original all-model first sightings; v6.2 earliest run and v7.1 regardless of "
            "timing: LOOK-AHEAD, shown for reference only",
            "keys_B_v71": "all-model first sightings on v7.1's own final games, same v7.1 timing rule",
            "as_served": "each model's own first-sighting Flat rows (verified quote, recovered ask)",
            "report": "by market, all, early / late; paired per key v7.1 minus v6.2; ROI MDE; descriptive",
        },
        "shuffle": "within-ISO-week derangement of v7.1 margin and total on A (5 seeds each); LEAK_SUSPECT if more "
        "than 10% of trials give a 97.5% game-bootstrap lower bound above 0",
        "plumbing": "v7.1 on the 764 walk games must reproduce acc_result.json (margin MAE / RMSE, ML Brier) to "
        "1e-6; a mismatch is a bug",
        "reads": "one logged read under this sha in outputs/ncaaf/cmp_v71_v62_261127/read_log.jsonl",
        "inputs": {
            "manifest_sha256": nc.file_sha256(MANIFEST),
            "cohort_sha256": man["cohort_sha256"],
            "keys_sha256": man["keys_sha256"],
            "v71_own_set_sha256": man["v71_own_set_sha256"],
            "coverage_sha256": nc.file_sha256(COVERAGE),
            "code_sha256": man["code_sha256"],
            "w3_rows_sha256": man["w3_rows_sha256"],
        },
    }


def rule_sha() -> tuple[bool, str]:
    sha = nc.canonical_sha256(json.loads(RULE_PATH.read_text(encoding="utf-8")))
    stamp = RULE_SHA_PATH.read_text(encoding="utf-8").split()[0] if RULE_SHA_PATH.exists() else ""
    return sha == stamp, sha


def cmd_rule(_: argparse.Namespace) -> int:
    r = build_rule()
    nc.write_json(RULE_PATH, r)
    sha = nc.canonical_sha256(r)
    RULE_SHA_PATH.write_text(f"{sha}  {RULE_PATH.name}" + chr(10), encoding="utf-8", newline=chr(10))
    print(sha)
    return 0


def verify_pin() -> tuple[bool, str]:
    ok, sha = rule_sha()
    r = json.loads(RULE_PATH.read_text(encoding="utf-8"))["inputs"]
    ok = (
        ok
        and nc.file_sha256(MANIFEST) == r["manifest_sha256"]
        and nc.file_sha256(COHORT) == r["cohort_sha256"]
        and nc.file_sha256(KEYS) == r["keys_sha256"]
        and nc.file_sha256(V71_B) == r["v71_own_set_sha256"]
        and nc.file_sha256(COVERAGE) == r["coverage_sha256"]
        and nc.file_sha256(Path(__file__)) == r["code_sha256"]
        and nc.file_sha256(W3_ROWS) == r["w3_rows_sha256"]
    )
    return ok, sha


def cmd_verify_pin(_: argparse.Namespace) -> int:
    ok, sha = verify_pin()
    print(("OK " if ok else "MISMATCH ") + sha)
    return 0 if ok else 2


def claim(sha: str, log: Path = READ_LOG) -> dict[str, Any]:
    if fw.read_log_has(sha, log):
        raise SystemExit("this addendum was already read once; a second read is refused")
    entry = {
        "rule_sha256": sha,
        "read_at_utc": fw.now_iso(),
        "head": fw._git("rev-parse", "HEAD"),
        "what": "v7.1 vs v6.2 descriptive comparison read",
    }
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")
    return entry


def committed(paths: Sequence[Path]) -> bool:
    rel = [p.relative_to(REPO).as_posix() for p in paths]
    return all(fw._git("log", "-1", "--format=%H", "--", p) for p in rel) and not fw._git(
        "status", "--porcelain", "--", *rel
    )


# ================================================================================================ the read
def _stats(d: np.ndarray, games: np.ndarray, dates: np.ndarray, weeks: np.ndarray) -> dict[str, Any]:
    ok = np.isfinite(d)
    if ok.sum() < 2:
        return {"n": int(ok.sum())}
    out: dict[str, Any] = {"n": int(ok.sum()), "estimate": float(d[ok].mean())}
    for lab, cl in (("game", games), ("date", dates), ("week", weeks)):
        s = fc.summarise(d[ok], cl[ok], two_sided=True, alpha=ALPHA)
        out[f"ci95_{lab}"] = s["ci95"]
        out[f"n_{lab}_clusters"] = s["n_clusters"]
        out[f"ci95_{lab}_usable"] = s["n_clusters"] >= 5
        if lab == "game":
            out["p_game"] = s["p"]
    return out


def _label(s: Mapping[str, Any], mde_v: float, smallest: float) -> str:
    if s.get("estimate") is None:
        return "INSUFFICIENT-N"
    return acc.label(s["estimate"], s["p_game"], s["n"], mde_v, smallest)


def _frame(cohort: Sequence[Mapping[str, Any]], which: str) -> dict[str, np.ndarray]:
    def g(r: Mapping[str, Any], k: str) -> float:
        src = r[which]
        v = None if src is None else src.get(k)
        return math.nan if v is None else float(v)

    keys = ("mu", "tot", "p_home", "p_cover", "p_over")
    return {k: np.array([g(r, k) for r in cohort], dtype=float) for k in keys}


def accuracy_A(
    cohort: Sequence[Mapping[str, Any]], outcomes: Mapping[str, Mapping[str, float]], proxy
) -> dict:
    ids = np.array([r["event_id"] for r in cohort])
    ym = np.array([outcomes[e]["margin"] for e in ids], dtype=float)
    yt = np.array([outcomes[e]["total"] for e in ids], dtype=float)
    hsl = np.array([math.nan if r["score_hsl"] is None else r["score_hsl"] for r in cohort], dtype=float)
    tl = np.array(
        [math.nan if r["score_total_line"] is None else r["score_total_line"] for r in cohort], dtype=float
    )
    v71 = _frame(cohort, "v71")
    v6c = {
        "p_home": np.array([r["v71"]["V6_p_home"] for r in cohort], dtype=float),
        "p_cover": np.array([r["v71"]["V6_p_cover"] for r in cohort], dtype=float),
        "p_over": np.array([r["v71"]["V6_p_over"] for r in cohort], dtype=float),
    }
    v62 = _frame(cohort, "v62")
    v62a = _frame(cohort, "v62_aligned")
    L = {
        "v71": acc.losses(v71, ym, yt, hsl, tl),
        "v71_V6": acc.losses(v6c, ym, yt, hsl, tl),
        "v62": acc.losses(v62, ym, yt, hsl, tl),
        "v62_aligned": acc.losses(v62a, ym, yt, hsl, tl),
    }
    games = ids
    dates = np.array([r["date"] for r in cohort])
    weeks = np.array([r["week"] for r in cohort])
    metric_keys = (
        "margin_abs",
        "margin_sq",
        "total_abs",
        "total_sq",
        "ml_brier",
        "ml_logloss",
        "ml_wrong",
        "cover_brier",
        "over_brier",
    )
    paired: dict[str, dict[str, Any]] = {}
    for comp, a, b in (
        ("v62_minus_v71", "v62", "v71"),
        ("v62_minus_v71_V6", "v62", "v71_V6"),
        ("v71_minus_v71_V6", "v71", "v71_V6"),
        ("v62_aligned_minus_v71", "v62_aligned", "v71"),
    ):
        rows = {}
        for k in metric_keys:
            if k not in L[a] or k not in L[b]:
                continue
            s = _stats(L[a][k] - L[b][k], games, dates, weeks)
            base = k.replace("_sq", "_abs").replace("_logloss", "_brier").replace("_wrong", "_brier")
            mde_v = mde(s["n"], proxy[base]) if base in proxy else math.inf
            s["mde"] = mde_v
            s["label"] = _label(s, mde_v, SMALLEST.get(base, 0.0043))
            rows[k] = s
        paired[comp] = rows
    split = {}
    for part, mask in (("early", weeks == A_EARLY_WEEK), ("late", weeks != A_EARLY_WEEK)):
        if not mask.any():
            continue
        sub = {m: {k: v[mask] for k, v in L[m].items()} for m in ("v71", "v71_V6", "v62")}
        split[part] = {
            "n_games": int(mask.sum()),
            "metrics": acc.metric_table(sub),
            "v62_minus_v71": {
                k: _stats(sub["v62"][k] - sub["v71"][k], games[mask], dates[mask], weeks[mask])
                for k in ("margin_abs", "total_abs", "ml_brier", "cover_brier", "over_brier")
            },
        }
    yw = (ym > 0).astype(float)
    yc = np.where(np.isfinite(hsl) & (ym + hsl != 0), (ym + hsl > 0).astype(float), np.nan)
    yo = np.where(np.isfinite(tl) & (yt != tl), (yt > tl).astype(float), np.nan)
    calib = {
        "ml": {m: acc.calib_bins(p["p_home"], yw) for m, p in (("v71", v71), ("v71_V6", v6c), ("v62", v62))},
        "cover": {
            m: acc.calib_bins(p["p_cover"], yc) for m, p in (("v71", v71), ("v71_V6", v6c), ("v62", v62))
        },
        "over": {
            m: acc.calib_bins(p["p_over"], yo) for m, p in (("v71", v71), ("v71_V6", v6c), ("v62", v62))
        },
    }
    # shuffled-outcome plumbing: derange v7.1's margin / total within ISO week
    trials = []
    for key, loss in (("mu", "margin_abs"), ("tot", "total_abs")):
        for seed in (101, 102, 103, 104, 105):
            perm = fw.within_week_derangement(weeks, np.ones(len(ids), bool), np.random.default_rng(seed))
            l2 = acc.losses({key: v71[key][perm]}, ym, yt, hsl, tl)
            d = L["v62"][loss] - l2[loss]
            ok = np.isfinite(d)
            s = fc.summarise(d[ok], games[ok], two_sided=False, alpha=0.025)
            trials.append(
                {
                    "metric": loss,
                    "seed": seed,
                    "estimate": s["estimate"],
                    "pass": s["lower_bound_at_alpha"] > 0,
                }
            )
    share = sum(x["pass"] for x in trials) / max(len(trials), 1)
    return {
        "n_games": len(ids),
        "metrics": acc.metric_table(L),
        "paired": paired,
        "early_late": split,
        "calibration": calib,
        "shuffle": {
            "trials": trials,
            "pass_share": share,
            "status": "LEAK_SUSPECT" if share > 0.10 else "OK",
        },
    }


def accuracy_B(own: Sequence[Mapping[str, Any]], v6: Mapping[str, Any], outcomes_w, outcomes_s) -> dict:
    rows = v71_rows_B()
    book = V71Book(rows, v6)
    closes, _ = fc.forward_closes(fc.forward_meta())
    idx = {r["event_id"]: r for r in own}
    out_rows, ym, yt, hsl, tl, wk, sw, srcs, ids = [], [], [], [], [], [], [], [], []
    for r in rows:
        e = str(r["event_id"])
        o = outcomes_w.get(e) if r["src"] == "walk" else outcomes_s.get(e)
        if o is None:
            continue
        if r["src"] == "walk":
            c = closes.get(e) or {}
            h, tt = c.get("hsl"), c.get("total")
        else:
            h, tt = idx[e]["capture_hsl"], idx[e]["capture_total"]
        out_rows.append(book.game(e, None if h is None else float(h), None if tt is None else float(tt)))
        ym.append(o["margin"])
        yt.append(o["total"])
        hsl.append(math.nan if h is None else float(h))
        tl.append(math.nan if tt is None else float(tt))
        wk.append(idx[e]["week"])
        sw.append(r["season_week"] if r["season_week"] is not None else 99)
        srcs.append(r["src"])
        ids.append(e)
    ym, yt, hsl, tl = (np.array(x, dtype=float) for x in (ym, yt, hsl, tl))
    sw_a, src_a = np.array(sw), np.array(srcs)

    def block(mask: np.ndarray) -> dict[str, Any]:
        sub = [x for x, m in zip(out_rows, mask, strict=True) if m]
        raw = {
            k: np.array([x[k] for x in sub], dtype=float)
            for k in ("mu", "tot", "p_home", "p_cover", "p_over")
        }
        cal = {
            k[3:]: np.array([x[k] for x in sub], dtype=float)
            for k in ("V6_p_home", "V6_p_cover", "V6_p_over")
        }
        a = (ym[mask], yt[mask], hsl[mask], tl[mask])
        return {
            "n_games": int(mask.sum()),
            "metrics": acc.metric_table({"v71": acc.losses(raw, *a), "v71_V6": acc.losses(cal, *a)}),
        }

    res = {
        "all": block(np.ones(len(ids), bool)),
        "walk": block(src_a == "walk"),
        "w3": block(src_a == "w3"),
        "early": block(sw_a <= EARLY_SEASON_LAST_WEEK),
        "late": block(sw_a > EARLY_SEASON_LAST_WEEK),
        "lines": "walk: ESPN close (forward_closes); W3: last ESPN pre-kickoff capture (62 games)",
    }
    ref = json.loads(ACC_RESULT.read_text(encoding="utf-8"))
    res["plumbing_vs_acc_result"] = _plumbing(res["walk"]["metrics"]["v71"], ref)
    return res


def _plumbing(mine: Mapping[str, Any], ref: Mapping[str, Any]) -> dict[str, Any]:
    """The walk games' v7.1 metrics against acc_result.json's ARM A row (same games, same frozen spec)."""
    r = ref["metrics"]["A"]
    keys = ("margin_abs", "margin_rmse", "total_abs", "ml_brier", "cover_brier", "over_brier")
    cmp = {k: (mine.get(k), r.get(k)) for k in keys}
    ok = all(a is not None and b is not None and abs(a - b) < 1e-6 for a, b in cmp.values())
    return {"status": "OK" if ok else "MISMATCH", "values_mine_vs_ref": cmp}


def pnl_read(
    keys: Sequence[Mapping[str, Any]], outcomes: Mapping[str, Mapping[str, float]]
) -> dict[str, Any]:
    def bets_for(ks, rule):
        out = []
        for k in ks:
            if rule is not None and not k.get(f"bet_{rule}"):
                continue
            g = pnl.graded(k, outcomes)
            if g is not None:
                out.append({**g, "market": k["market"], "part": k.get("_part")})
        return out

    res: dict[str, Any] = {}
    for s in ("A_aligned", "A_lookahead", "B_v71"):
        ks = [dict(k) for k in keys if k["set"] == s]
        for k in ks:
            if s == "B_v71":
                sw = k.get("season_week")
                k["_part"] = "early" if (sw is not None and sw <= EARLY_SEASON_LAST_WEEK) else "late"
            else:
                k["_part"] = "early" if k["week"] == A_EARLY_WEEK else "late"
        graded_keys = [k for k in ks if str(k["event_id"]) in outcomes]
        cell: dict[str, Any] = {"keys": len(ks), "graded_keys": len(graded_keys)}
        rules = [r for r in RULES if ks and f"bet_{r}" in ks[0]]
        per_rule = {}
        for rule in rules:
            b = bets_for(ks, rule)
            per_rule[rule] = b
            for mk in ("moneyline", "spread", "total", "all"):
                for part in ("all", "early", "late"):
                    sel = [
                        x
                        for x in b
                        if (mk == "all" or x["market"] == mk) and (part == "all" or x["part"] == part)
                    ]
                    cell[f"{rule}|{mk}|{part}"] = pnl.summary(sel)
        if "v62" in per_rule and "v71" in per_rule:
            for mk in ("moneyline", "spread", "total", "all"):
                kk = [
                    {"key": k["key"], "week": k["week"]}
                    for k in graded_keys
                    if mk == "all" or k["market"] == mk
                ]
                b62 = [x for x in per_rule["v62"] if mk == "all" or x["market"] == mk]
                b71 = [x for x in per_rule["v71"] if mk == "all" or x["market"] == mk]
                cell[f"paired_v71_minus_v62|{mk}"] = pnl.paired(b62, b71, kk)
        res[s] = cell
    for s in (f"served_{V62}", f"served_{V71}"):
        ks = [dict(k, _part="early" if k["week"] == A_EARLY_WEEK else "late") for k in keys if k["set"] == s]
        b = bets_for(ks, None)
        res[s] = {
            f"{mk}|{part}": pnl.summary(
                [x for x in b if (mk == "all" or x["market"] == mk) and (part == "all" or x["part"] == part)]
            )
            for mk in ("moneyline", "spread", "total", "all")
            for part in ("all", "early", "late")
        }
        res[s]["keys"] = len(ks)
    return res


def cmd_run(args: argparse.Namespace) -> int:
    fc.require_opt_in(args.opt_in)
    ok, sha = verify_pin()
    if not ok:
        print("MISMATCH: the addendum pin does not verify", file=sys.stderr)
        return 2
    if not committed([RULE_PATH, RULE_SHA_PATH, MANIFEST, COHORT, KEYS, V71_B, COVERAGE, Path(__file__)]):
        print("addendum inputs not committed (or dirty)", file=sys.stderr)
        return 2
    entry = claim(sha)
    cohort = list(fc._jsonl(COHORT))
    keys = list(fc._jsonl(KEYS))
    own = list(fc._jsonl(V71_B))
    proxy = json.loads(COVERAGE.read_text(encoding="utf-8"))["proxy_prior_season_holdout"]
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    scores, audit_s = fc.forward_scores(opt_in=args.opt_in)
    outcomes = {e: {"margin": s["margin"], "total": s["total"]} for e, s in scores.items()}
    a_ids = [r["event_id"] for r in cohort]
    missing = [e for e in a_ids if e not in outcomes]
    cohort_ok = [r for r in cohort if r["event_id"] in outcomes]
    walk_ids = [str(r["event_id"]) for r in own if r["src"] == "walk"]
    outcomes_w, audit_w = fc.forward_outcomes(walk_ids, opt_in=args.opt_in)
    res = {
        "id": "ncaaf-cmp-v71-v62-result-261127",
        "rule_sha256": sha,
        "read": entry,
        "cohort_A_missing_final_at_read": missing,
        "accuracy_A": accuracy_A(cohort_ok, outcomes, proxy),
        "accuracy_B_v71": accuracy_B(own, man["v6_calibrators"], outcomes_w, outcomes),
        "pnl": pnl_read(keys, {**outcomes_w, **outcomes}),
        "outcome_audit": {"finals": audit_s, "walk": audit_w},
    }
    nc.write_json(RESULT, res)
    CARD.write_text(render(res), encoding="utf-8", newline="\n")
    nc.assert_no_american_odds(CARD.read_text(encoding="utf-8"))
    print(
        json.dumps(
            {
                "n_A": res["accuracy_A"]["n_games"],
                "shuffle": res["accuracy_A"]["shuffle"]["status"],
                "plumbing": res["accuracy_B_v71"]["plumbing_vs_acc_result"],
            },
            indent=1,
        )
    )
    return 0


# ================================================================================================ render
def _f(x: Any, nd: int = 3) -> str:
    return "" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{nd}f}"


def _ci(s: Mapping[str, Any], lab: str, nd: int = 3) -> str:
    c = s.get(f"ci95_{lab}")
    if not c:
        return ""
    flag = "" if s.get(f"ci95_{lab}_usable") else " (not usable)"
    return f"[{c[0]:.{nd}f}, {c[1]:.{nd}f}] k={s.get(f'n_{lab}_clusters')}{flag}"


def render(r: Mapping[str, Any]) -> str:
    a = r["accuracy_A"]
    L = ["# card: v7.1 vs v6.2 (generated)", ""]
    cols = (
        "margin_abs",
        "margin_rmse",
        "margin_bias",
        "total_abs",
        "total_rmse",
        "total_bias",
        "ml_accuracy_pct",
        "ml_brier",
        "ml_logloss",
        "cover_brier",
        "over_brier",
    )
    L.append("| Model (A) | " + " | ".join(cols) + " | n margin / ml / cover / over |")
    L.append("|---" * (len(cols) + 2) + "|")
    for m, row in a["metrics"].items():
        L.append(
            f"| {m} | "
            + " | ".join(_f(row.get(c)) for c in cols)
            + f" | {row.get('n_margin', '')} / {row.get('n_ml', '')} / {row.get('n_cover', '')} / "
            f"{row.get('n_over', '')} |"
        )
    for comp, rows in a["paired"].items():
        L += [
            "",
            f"## paired {comp}",
            "",
            "| metric | n | estimate | CI game | CI date | CI week | MDE | label |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for k, s in rows.items():
            L.append(
                f"| {k} | {s.get('n')} | {_f(s.get('estimate'), 4)} | {_ci(s, 'game', 4)} | {_ci(s, 'date', 4)} "
                f"| {_ci(s, 'week', 4)} | {_f(s.get('mde'), 4)} | {s.get('label')} |"
            )
    L += ["", "## early / late (A)", ""]
    for part, blk in a["early_late"].items():
        L.append(f"### {part} (n {blk['n_games']})")
        for m, row in blk["metrics"].items():
            L.append(f"- {m}: " + ", ".join(f"{c} {_f(row.get(c))}" for c in cols if c in row))
        for k, s in blk["v62_minus_v71"].items():
            L.append(f"- v62 minus v71 {k}: {_f(s.get('estimate'), 4)} n {s.get('n')} {_ci(s, 'game', 4)}")
    L += ["", "## calibration (A)", ""]
    for kind, d in a["calibration"].items():
        for m, bins in d.items():
            L.append(
                f"- {kind} {m}: "
                + "; ".join(
                    f"{b['bin']} n{b['n']} pred {b['mean_pred_pct']:.1f}% real {b['realised_pct']:.1f}%"
                    for b in bins
                )
            )
    L += ["", f"shuffle: {a['shuffle']['status']} ({a['shuffle']['pass_share']:.2f})", ""]
    b = r["accuracy_B_v71"]
    L += ["## v7.1 own set", "", f"plumbing: {b['plumbing_vs_acc_result']}", ""]
    for part in ("all", "walk", "w3", "early", "late"):
        blk = b[part]
        for m, row in blk["metrics"].items():
            L.append(
                f"- {part} (n {blk['n_games']}) {m}: "
                + ", ".join(f"{c} {_f(row.get(c))}" for c in cols if c in row)
            )
    L += [
        "",
        "## PnL",
        "",
        "| set | rule | market | part | n | W-L-P | units net | ROI net % | CI game | ROI MDE |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s, cell in r["pnl"].items():
        for k, v in cell.items():
            if not isinstance(v, Mapping) or "n" not in v or k.startswith("paired"):
                continue
            parts = k.split("|")
            rule, mk, part = parts if len(parts) == 3 else ["as served", *parts]
            if not v["n"]:
                L.append(f"| {s} | {rule} | {mk} | {part} | 0 | | | | | |")
                continue
            ci = v.get("ci95_game_pct")
            L.append(
                f"| {s} | {rule} | {mk} | {part} | {v['n']} | {'-'.join(map(str, v['w_l_p']))} | "
                f"{v['units_net']:+.2f} | {v['roi_net_pct']:+.1f} | "
                f"{'' if not ci else f'[{ci[0]:.1f}, {ci[1]:.1f}]'} | {_f(v.get('iid_roi_mde_pts'), 1)} |"
            )
    L += ["", "## paired PnL v7.1 minus v6.2", ""]
    for s, cell in r["pnl"].items():
        for k, v in cell.items():
            if k.startswith("paired"):
                L.append(f"- {s} {k}: {json.dumps(v)}")
    return "\n".join(L) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (
        ("build", cmd_build),
        ("coverage", cmd_coverage),
        ("rule", cmd_rule),
        ("verify-pin", cmd_verify_pin),
    ):
        sub.add_parser(name).set_defaults(fn=fn)
    r = sub.add_parser("run")
    r.add_argument("--opt-in", default=None)
    r.set_defaults(fn=cmd_run)
    a = ap.parse_args(argv)
    return int(a.fn(a))


if __name__ == "__main__":
    raise SystemExit(main())
