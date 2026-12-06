"""Shared pieces of the NBA daily-profit rerun (quick-261127-daily-nba). RESEARCH ONLY, read-only on runtime data.

Builds the outcome-free bet universe (one decision per game and market, first sighting, both sides' REAL asks
recovered from the archived snapshot), the candidate probabilities, the bet rules, both sizings (1 U flat, and
the ledger + auto-buyer edge-scaled rule with its caps) and the daily statistics. Nothing here attaches a score:
grading takes a score dict that only ``daily.py`` (dev days, then the one logged test read) and ``scoreboard.py``
(fresh days) build through the phase-2 opt-in join ``forward.join_forward_outcomes``.
"""

from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
FWD = HERE.parent / "forward_261127"
sys.path.insert(0, str(FWD))
import forward as fw
import pnl as fp

lc, inventory = fw.lc, fw.inventory
parse_utc, EASTERN = fw.parse_utc, fw.EASTERN
REPO = fw.REPO
OUT = REPO / "outputs" / "nba" / "daily_261127"

STUDY_START, DEV_END, TEST_START, STUDY_END = "2026-11-08", "2026-11-18", "2026-11-19", "2026-11-25"
TOTAL_V92_FROM = "2026-11-24"  # v9.2 serves totals from this ET game date (v9 before)
V9_SPREAD, V9_TOTAL, V92_TOTAL = "nba-spread-margin-v9", "nba-total-margin-v9", "nba-total-margin-v9.2"
LR5, ANCHOR = "nba-elo-trend-lr-v5", "nba-anchor-v10"
SIDE_A = {"spread": "home", "total": "over", "moneyline": "home"}
SIDE_B = {"spread": "away", "total": "under", "moneyline": "away"}
TOTAL_SD = 18.0
V92_SHRINK = 0.105
PROB_TOL = 0.0015
FROZEN_FITS = REPO / "outputs" / "nba" / "forward_261127" / "frozen_fits.json"
ACCURACY_FITS = REPO / "outputs" / "nba" / "forward_261127" / "accuracy" / "accuracy_fits.json"
UNITS_SQL = "SELECT pick_id, units FROM ledger_records WHERE ledger_tier = 'flat' AND sport = 'nba'"

# Auto-buyer state (read 2026-11-27, read-only): $5 a unit; 5 U a game shared across markets; 100 U spend a
# day; the $50 daily-loss stop is 10 U; edge-scaled sizing 0.5 .. 1.0 of the capped stake between 3.5% and 12%.
BUYER = {
    "unit_value_usd": 5.0,
    "max_game_stake_units": 5.0,
    "max_daily_spend_units": 100.0,
    "max_daily_loss_units": 10.0,
    "min_edge": 0.035,
    "max_edge": 0.12,
    "edge_scaling_min_fraction": 0.5,
}
# units.UnitPolicy / ledger._edge_sized_units constants (1.0 .. 2.0 U, 0.25 U increments)
LEDGER_UNITS = {
    "min": 1.0,
    "max": 2.0,
    "increment": 0.25,
    "uncertainty": 0.02,
    "span": 0.15,
    "bump_div": 0.08,
}
SETTLE_LAG = timedelta(hours=3)  # a game's result is known about 3 h after tip (loss-stop approximation)
REBATE_FEE_COEF = 0.0695 * 0.30  # fee sensitivity: 30% of the 0.0695 coefficient


# ------------------------------------------------------------------ price arithmetic


def fee(ask: float, coef: float = 0.07) -> float:
    return coef * ask * (1.0 - ask)


def cost_of(ask: float, coef: float = 0.07) -> float:
    if abs(coef - 0.07) < 1e-12:
        return float(ask) + float(fw.taker_fee_per_share(float(ask)))
    return float(ask) + fee(float(ask), coef)


def payout(outcome: int | None, ask: float, stake: float = 1.0, coef: float = 0.07) -> float:
    """Stake ``stake`` U all-in (fee included): win stake x (1 - cost) / cost, loss -stake, push 0."""
    if outcome is None:
        return 0.0
    c = cost_of(ask, coef)
    return stake * (1.0 - c) / c if outcome else -stake


# ------------------------------------------------------------------ the outcome-free universe


def load_units(ledgers_db: Path) -> dict[str, float]:
    conn = lc.connect_ro(ledgers_db)
    try:
        return {str(p): float(u) for p, u in conn.execute(UNITS_SQL).fetchall() if u is not None}
    finally:
        conn.close()


def _model_input(row: Mapping[str, Any]) -> dict[str, Any]:
    mi = row.get("model_input")
    try:
        return json.loads(mi) if isinstance(mi, str) else dict(mi or {})
    except (TypeError, ValueError):
        return {}


def side_a_line(market: str, selection: str, line: Any) -> float | None:
    """Side-A line: spread L (home covers iff margin > L, + = home favoured); total line; ML None."""
    if market == "moneyline" or line in (None, ""):
        return None
    v = float(line)
    if market == "spread":
        return -v if selection == "home" else v
    return v


def selection_line(market: str, side: str, line_a: float | None) -> float | None:
    if market == "spread":
        return -line_a if side == "home" else line_a
    return line_a


def opportunities(
    ledger: Sequence[Mapping[str, Any]],
    history: Mapping[str, Any],
    models: Sequence[str],
    market: str,
    units: Mapping[str, float] | None = None,
) -> tuple[list[dict[str, Any]], Counter]:
    """One decision per (event, market): the earliest qualifying pre-tip row of ``models`` (first sighting),
    both sides' real asks from its archived snapshot. Ties at the first instant prefer the side-A row."""
    snaps, causes, out = inventory.SnapshotIndex(), Counter(), []
    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in ledger:
        if r["model_id"] not in models or str(r["market_type"]).lower() != market:
            continue
        if str(r["event_id"]) not in history or not inventory.is_qualifying(r):
            continue
        if parse_utc(str(r["created_at_utc"])) >= parse_utc(str(r["event_start_utc"])):
            continue
        groups[str(r["event_id"])].append(r)
    for eid, rows in sorted(groups.items()):
        rows.sort(key=lambda r: (str(r["created_at_utc"]), str(r["selection"]).lower() != SIDE_A[market]))
        first = rows[0]
        snap, why = snaps.lookup(str(first["snapshot_path"]), str(first["snapshot_record_id"]))
        if snap is None:
            causes[why] += 1
            continue
        ask, other = fp._side_asks(first, snap)
        if ask is None or other is None or first.get("model_probability") is None:
            causes["NO_CALL_ASK_UNRESOLVED"] += 1
            continue
        sel = str(first["selection"]).lower()
        p_sel = float(first["model_probability"])
        is_a = sel == SIDE_A[market]
        mi = _model_input(first)
        inp = mi.get("inference_inputs") or {}
        out.append(
            {
                "event_id": eid,
                "market": market,
                "model_id": str(first["model_id"]),
                "pick_id": str(first["pick_id"]),
                "et_date": lc.et_date_of(first["event_start_utc"]),
                "event_start_utc": str(first["event_start_utc"]),
                "decision_utc": str(first["created_at_utc"]),
                "served_selection": sel,
                "line_a": side_a_line(market, sel, first.get("line")),
                "ask_a": ask if is_a else other,
                "ask_b": other if is_a else ask,
                "p_served_a": p_sel if is_a else 1.0 - p_sel,
                "served_mean": inp.get("mean"),
                "served_sd": inp.get("sd"),
                "ledger_units": (units or {}).get(str(first["pick_id"])),
                "stored_market_probability": first.get("market_probability"),
            }
        )
        causes["ok"] += 1
    return out, causes


def latest_spread_line(ledger: Sequence[Mapping[str, Any]]) -> Callable[[str, str], float | None]:
    """PIT lookup: home line L of the latest qualifying v9 spread row whose QUOTE was observed at or before
    ``t`` (the same scheduled run writes its moneyline row a moment before its spread rows, so the row's own
    creation time would miss a quote that was already known)."""
    by_event: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for r in ledger:
        if r["model_id"] != V9_SPREAD or not inventory.is_qualifying(r) or r.get("line") in (None, ""):
            continue
        if not r.get("quote_observed_at_utc"):
            continue
        by_event[str(r["event_id"])].append(
            (str(r["quote_observed_at_utc"]), side_a_line("spread", str(r["selection"]).lower(), r["line"]))
        )
    for v in by_event.values():
        v.sort()

    def lookup(event_id: str, t: str) -> float | None:
        best = None
        for created, line in by_event.get(event_id, []):
            if parse_utc(created) <= parse_utc(t):
                best = line
        return best

    return lookup


def build_universe(root: Path) -> dict[str, Any]:
    """Every market's decisions plus the served-as-served first-sighting keys. Outcome-free."""
    ledger = fw.load_forward_ledger(root / "ledgers" / "ledgers.db")
    history = fw.load_history_outcome_free()
    units = load_units(root / "ledgers" / "ledgers.db")
    spread, c_s = opportunities(ledger, history, [V9_SPREAD], "spread", units)
    tot_all, c_t = opportunities(ledger, history, [V9_TOTAL, V92_TOTAL], "total", units)
    # the served total is the champion of the game's ET date: v9 before 11-24, v9.2 from 11-24
    v9t, _ = opportunities(ledger, history, [V9_TOTAL], "total", units)
    v92t, _ = opportunities(ledger, history, [V92_TOTAL], "total", units)
    total = [o for o in v9t if o["et_date"] < TOTAL_V92_FROM] + [
        o for o in v92t if o["et_date"] >= TOTAL_V92_FROM
    ]
    ml, c_m = opportunities(ledger, history, [LR5], "moneyline", units)
    anchor_s, c_as = opportunities(ledger, history, [ANCHOR], "spread", units)
    anchor_t, c_at = opportunities(ledger, history, [ANCHOR], "total", units)
    lookup = latest_spread_line(ledger)
    for o in ml:
        o["pit_spread_line"] = lookup(o["event_id"], o["decision_utc"])
    priced, _ = fw.priced_first_sightings(ledger)
    created = {str(r["pick_id"]): str(r["created_at_utc"]) for r in ledger}
    keys = []
    for r in priced:
        r = r | {"created": created[str(r["pick_id"])]}
        if r["event_id"] not in history:
            continue
        served = (
            (r["model_id"] == V9_SPREAD and r["market_type"] == "spread")
            or (r["model_id"] == LR5 and r["market_type"] == "moneyline")
            or (r["model_id"] == V9_TOTAL and r["et_date"] < TOTAL_V92_FROM)
            or (r["model_id"] == V92_TOTAL and r["et_date"] >= TOTAL_V92_FROM)
        )
        if served:
            keys.append(r | {"ledger_units": units.get(str(r["pick_id"]))})
    anchor_first, c_af = fp.anchor_game_rows(ledger, history, "first")
    return {
        "spread": spread,
        "total": total,
        "moneyline": ml,
        "anchor_spread": anchor_s,
        "anchor_total": anchor_t,
        "served_keys": keys,
        "anchor_first_pnl_unit": anchor_first,
        "causes": {
            "spread": dict(c_s),
            "total_any": dict(c_t),
            "moneyline": dict(c_m),
            "anchor_spread": dict(c_as),
            "anchor_total": dict(c_at),
            "anchor_first_pnl_unit": dict(c_af),
        },
        "n_total_v9_v92_any": len(tot_all),
    }


# ------------------------------------------------------------------ candidate probabilities (side A)


def logit(p: float) -> float:
    q = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(q / (1 - q))


def total_p_over(mean: float, line: float, model_id: str, shift: float = 0.0) -> float:
    p = 1.0 - float(norm.cdf((line - (mean + shift)) / TOTAL_SD))
    if model_id == V92_TOTAL:
        p = 1.0 / (1.0 + math.exp(-V92_SHRINK * logit(p)))
    return p


def candidate_probs(
    u: Mapping[str, Any], fits: Mapping[str, Any], acc_fits: Mapping[str, Any]
) -> dict[str, Any]:
    """{market: {candidate: [p_side_a or None per opportunity]}} plus reproduction counts."""
    out: dict[str, dict[str, list[float | None]]] = {"spread": {}, "total": {}, "moneyline": {}}
    repro: Counter = Counter()
    la, v10 = fits["margin_on_line_a"], fits["v10_arm_a"]
    sp = u["spread"]
    p = np.asarray([o["p_served_a"] for o in sp], float)
    lines = np.asarray([o["line_a"] for o in sp], float)
    out["spread"]["v9"] = list(p)
    out["spread"]["V10"] = list(fw.apply_logit_slope(v10, p))
    out["spread"]["lineA"] = list(fw.margin_line_cover(la, lines))
    served, shifted = [], []
    for o in u["total"]:
        served.append(o["p_served_a"])
        try:
            mean, sd = float(o["served_mean"]), float(o["served_sd"])
        except (TypeError, ValueError):
            shifted.append(None)
            repro["total_no_mean"] += 1
            continue
        rep = total_p_over(mean, o["line_a"], o["model_id"])
        if abs(sd - TOTAL_SD) > 1e-9 or abs(rep - o["p_served_a"]) > PROB_TOL:
            shifted.append(None)  # fail closed: the served probability is not reproduced from mean / sd
            repro["total_not_reproduced"] += 1
            continue
        repro["total_reproduced"] += 1
        shift = acc_fits["v92_total" if o["model_id"] == V92_TOTAL else "v9_total"]["intercept"]
        shifted.append(total_p_over(mean, o["line_a"], o["model_id"], shift))
    out["total"]["served"] = served
    out["total"]["bias_shift"] = shifted
    lr5, line_ml, avg = [], [], []
    for o in u["moneyline"]:
        lr5.append(o["p_served_a"])
        L = o.get("pit_spread_line")
        if L is None:
            line_ml.append(None)
            avg.append(None)
            repro["ml_no_pit_spread_line"] += 1
            continue
        q = float(norm.cdf((la["a"] + la["b"] * L) / la["sigma"]))
        line_ml.append(q)
        avg.append(0.5 * (q + o["p_served_a"]))
    out["moneyline"]["lr5"] = lr5
    out["moneyline"]["lineML"] = line_ml
    out["moneyline"]["avg_lr5_lineML"] = avg
    return {"probs": out, "repro": dict(repro)}


# ------------------------------------------------------------------ rules


def side_edges(p_a: float, ask_a: float, ask_b: float, coef: float = 0.07) -> dict[str, float]:
    """Net (fee-included) edge per side: probability minus all-in cost."""
    return {"a": p_a - cost_of(ask_a, coef), "b": (1.0 - p_a) - cost_of(ask_b, coef)}


def preferred_side(p_a: float | None, ask_a: float, ask_b: float) -> str | None:
    if p_a is None:
        return None
    e = side_edges(p_a, ask_a, ask_b)
    return "a" if e["a"] >= e["b"] else "b"


def apply_rule(
    opps: Sequence[Mapping[str, Any]],
    probs: Sequence[float | None],
    *,
    threshold: float = 0.0,
    band: tuple[float, float] | None = None,
    agree: Sequence[float | None] | None = None,
    label: str = "",
) -> list[dict[str, Any]]:
    """At most one bet per opportunity: the side with the larger net edge, if that edge >= threshold, its ask
    inside ``band`` and (optionally) the ``agree`` model prefers the same side."""
    bets = []
    for i, o in enumerate(opps):
        p = probs[i]
        if p is None:
            continue
        e = side_edges(p, o["ask_a"], o["ask_b"])
        s = "a" if e["a"] >= e["b"] else "b"
        if e[s] < threshold:
            continue
        ask = o["ask_a"] if s == "a" else o["ask_b"]
        if band is not None and not (band[0] <= ask <= band[1]):
            continue
        if agree is not None and preferred_side(agree[i], o["ask_a"], o["ask_b"]) != s:
            continue
        side = SIDE_A[o["market"]] if s == "a" else SIDE_B[o["market"]]
        bets.append(
            {
                "rule": label,
                "event_id": o["event_id"],
                "et_date": o["et_date"],
                "event_start_utc": o["event_start_utc"],
                "decision_utc": o["decision_utc"],
                "market": o["market"],
                "selection": side,
                "line": selection_line(o["market"], side, o["line_a"]),
                "ask": float(ask),
                "p": float(p if s == "a" else 1.0 - p),
                "edge_net": float(e[s]),
                "ledger_units": None,
            }
        )
    return bets


def served_key_bets(keys: Sequence[Mapping[str, Any]], dedupe: bool, label: str) -> list[dict[str, Any]]:
    """Served as served: every first-sighting key (both sides can appear), or one per game and market
    (earliest key; on a same-instant tie the lexically first selection; no tie occurred in 2026-11-08 .. 11-25)."""
    rows = sorted(keys, key=lambda r: (r["event_id"], r["market_type"], r.get("created", ""), r["selection"]))
    out, seen = [], set()
    for r in rows:
        k = (r["event_id"], r["market_type"])
        if dedupe and k in seen:
            continue
        seen.add(k)
        out.append(
            {
                "rule": label,
                "event_id": r["event_id"],
                "et_date": r["et_date"],
                "event_start_utc": r["event_start_utc"],
                "decision_utc": r.get("created", r["event_start_utc"]),
                "market": r["market_type"],
                "selection": r["selection"],
                "line": r["line"],
                "ask": float(r["ask"]),
                "p": float(r["model_probability"]),
                "edge_net": float(r["model_probability"]) - cost_of(float(r["ask"])),
                "ledger_units": r.get("ledger_units"),
            }
        )
    return out


# ------------------------------------------------------------------ sizing


def ledger_rule_units(p: float, market_p: float) -> float:
    """ledger._edge_sized_units with units.edge_scaled_units, in probability space (no odds conversion):
    1.0 + adjusted edge x (1.0 / 0.15), adjusted edge = p - 0.02 - market price, clipped to 1.0 .. 2.0 and
    rounded to 0.25; a result at 1.0 U with a raw edge above 1% gets 1 + min(1, edge / 0.08)."""
    L = LEDGER_UNITS
    adj = max(0.0, p - L["uncertainty"] - market_p)
    raw = L["min"] + adj * (L["max"] - L["min"]) / L["span"]
    units = max(L["min"], min(L["max"], raw))
    units = min(round(units / L["increment"]) * L["increment"], L["max"])
    edge = max(0.0, p - market_p)
    if units <= 1.0 and edge > 0.01:
        units = round(1.0 + min(1.0, edge / L["bump_div"]), 2)
    return units


def buyer_scale(edge: float) -> float:
    b = BUYER
    frac = max(0.0, min(1.0, (edge - b["min_edge"]) / (b["max_edge"] - b["min_edge"])))
    return b["edge_scaling_min_fraction"] + (1.0 - b["edge_scaling_min_fraction"]) * frac


def size_edge_scaled(bets: Sequence[Mapping[str, Any]], *, use_ledger_units: bool) -> list[dict[str, Any]]:
    """Edge-scaled stakes in decision order within each ET day: ledger units (stored, or the ledger rule on the
    real ask) x the buyer's 0.5 .. 1.0 edge fraction, after the 5 U per-game cap shared across markets, the
    100 U daily spend cap, and the 10 U daily-loss stop (a game counts as settled 3 h after tip)."""
    out = []
    by_day: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for b in bets:
        by_day[b["et_date"]].append(b)
    for day in sorted(by_day):
        game_spend: dict[str, float] = defaultdict(float)
        spent, settled = 0.0, []
        for b in sorted(by_day[day], key=lambda x: (x["decision_utc"], x["event_id"], x["market"])):
            t = parse_utc(b["decision_utc"])
            realized = sum(x["pnl_es"] for x in settled if parse_utc(x["event_start_utc"]) + SETTLE_LAG <= t)
            if realized <= -BUYER["max_daily_loss_units"]:
                out.append(b | {"stake_es": 0.0, "es_block": "daily_loss_stop"})
                continue
            raw = b["ledger_units"] if use_ledger_units and b.get("ledger_units") else None
            if raw is None:
                raw = ledger_rule_units(b["p"], b["ask"])
            room_game = BUYER["max_game_stake_units"] - game_spend[b["event_id"]]
            stake = min(raw, room_game) * buyer_scale(b["p"] - b["ask"])
            stake = min(stake, BUYER["max_daily_spend_units"] - spent)
            if stake < 0.1:
                out.append(b | {"stake_es": 0.0, "es_block": "cap"})
                continue
            stake = round(stake, 4)
            game_spend[b["event_id"]] += stake
            spent += stake
            nb = b | {"stake_es": stake, "es_block": None}
            if "outcome" in b:
                nb["pnl_es"] = payout(b["outcome"], b["ask"], stake)
                settled.append(nb)
            out.append(nb)
    return out


# ------------------------------------------------------------------ grading (needs a score dict)


def grade_bets(
    bets: Sequence[Mapping[str, Any]], scores: Mapping[str, Mapping[str, Any]]
) -> list[dict[str, Any]]:
    out = []
    for b in bets:
        s = scores.get(b["event_id"])
        if s is None:
            raise fw.ForwardGuardError(f"no score for event {b['event_id']}")
        g = fw.grade_selection(b["market"], b["selection"], b["line"], s["home_score"], s["away_score"])
        out.append(
            b
            | {
                "outcome": g,
                "pnl_flat": payout(g, b["ask"]),
                "pnl_flat_rebate": payout(g, b["ask"], coef=REBATE_FEE_COEF),
            }
        )
    return out


def settle_es(bets: Sequence[Mapping[str, Any]], *, use_ledger_units: bool = False) -> list[dict[str, Any]]:
    """Graded bets -> edge-scaled stakes and PnL (the loss stop needs outcomes, so sizing runs after grading)."""
    return size_edge_scaled(bets, use_ledger_units=use_ledger_units)


# ------------------------------------------------------------------ daily statistics


def daily_series(bets: Sequence[Mapping[str, Any]], days: Sequence[str], key: str) -> list[dict[str, Any]]:
    by: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for b in bets:
        by[b["et_date"]].append(b)
    rows = []
    for d in days:
        v = by.get(d, [])
        stake_key = "stake_es" if key == "pnl_es" else None
        live = [b for b in v if stake_key is None or b.get(stake_key, 0) > 0]
        rows.append(
            {
                "date": d,
                "bets": len(live),
                "staked": float(sum((b[stake_key] if stake_key else 1.0) for b in live)),
                "pnl": float(sum(b.get(key, 0.0) for b in live)),
                "wins": sum(1 for b in live if b["outcome"] == 1),
            }
        )
    return rows


def _streak(vals: Sequence[float]) -> int:
    best = cur = 0
    for v in vals:
        cur = cur + 1 if v < 0 else 0
        best = max(best, cur)
    return best


def day_stats(series: Sequence[Mapping[str, Any]], draws: int = 4000, seed: int = 17) -> dict[str, Any]:
    """Daily metrics over ACTIVE days (>= 1 bet); bootstrap CIs resample active days."""
    act = [r for r in series if r["bets"] > 0]
    if not act:
        return {"active_days": 0, "slate_days": len(series)}
    pnl = np.asarray([r["pnl"] for r in act], float)
    staked = float(sum(r["staked"] for r in act))
    cum = np.cumsum([r["pnl"] for r in series])
    peak = np.maximum.accumulate(np.concatenate([[0.0], cum]))[1:]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(pnl), size=(draws, len(pnl)))
    means = pnl[idx].mean(axis=1)
    pos = (pnl[idx] > 0).mean(axis=1)
    st = np.asarray([r["staked"] for r in act], float)
    rois = pnl[idx].sum(axis=1) / np.maximum(st[idx].sum(axis=1), 1e-9)
    sd = float(np.std(pnl, ddof=1)) if len(pnl) > 1 else float("nan")
    return {
        "slate_days": len(series),
        "active_days": len(act),
        "bets": int(sum(r["bets"] for r in act)),
        "bets_per_day": float(np.mean([r["bets"] for r in act])),
        "staked": staked,
        "units": float(pnl.sum()),
        "roi": float(pnl.sum() / staked) if staked else float("nan"),
        "roi_ci95": [float(np.percentile(rois, 2.5)), float(np.percentile(rois, 97.5))],
        "mean_day": float(pnl.mean()),
        "mean_day_ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
        "median_day": float(np.median(pnl)),
        "pct_pos_days": float(np.mean(pnl > 0)),
        "pct_pos_ci95": [float(np.percentile(pos, 2.5)), float(np.percentile(pos, 97.5))],
        "worst_day": float(pnl.min()),
        "best_day": float(pnl.max()),
        "max_drawdown": float(np.max(peak - cum)) if len(cum) else 0.0,
        "sd_day": sd,
        "sharpe_day": float(pnl.mean() / sd) if sd and sd > 0 else float("nan"),
        "longest_losing_streak": _streak(pnl),
        "hit_rate": float(sum(r["wins"] for r in act) / max(1, sum(r["bets"] for r in act))),
    }


def p_positive_day(n_bets: int, hit: float, mean_cost: float) -> float:
    """P(day PnL > 0) for n flat 1 U bets at win probability ``hit`` and all-in cost ``mean_cost``."""
    from scipy.stats import binom

    if n_bets <= 0:
        return float("nan")
    b = (1.0 - mean_cost) / mean_cost
    k_min = math.floor(n_bets / (1.0 + b)) + 1  # wins k with k x b - (n - k) > 0
    return float(1.0 - binom.cdf(k_min - 1, n_bets, hit))


def days_needed(sd_day: float, edge_per_day: float, z_alpha: float = 1.96, z_power: float = 0.8416) -> float:
    if not edge_per_day or not math.isfinite(sd_day):
        return float("nan")
    return float(((z_alpha + z_power) * sd_day / edge_per_day) ** 2)
