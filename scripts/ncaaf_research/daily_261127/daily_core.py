"""quick-261127-daily-ncaaf: pure helpers (sizing, rule grid, day statistics). No I/O, no outcomes loaded here.

Sizing mirrors the live code read-only (2026-11-27):
* Ledger units (``ledger._edge_sized_units`` over ``eligibility._call_result`` / ``units.edge_scaled_units``): first
  ``edge_scaled_units(p, u, ask)``; when that is exactly 1.0, ``edge_scaled_units(p, u, ask)`` again (the model's
  uncertainty is set, so the 0.02 fallback never applies); when the result is still <= 1.0 and the raw edge
  p - ask exceeds 1 point, the bump 1 + min(1, edge / 0.08) rounded to 0.01. ``edge_scaled_units`` =
  clamp(1 + max(0, p - u - ask) / 0.15, 1, 2) rounded to the nearest 0.25; u = 0.05 (the ``or 0.05`` default).
  Parity on the champion's own rows since the 2026-11-25 sizing directive: 303 of 305 within 0.01U (the two
  misses carry a stored model uncertainty of 0.06).
* Buyer caps (``portfolio.auto_executor`` + the runtime ``auto_buyer_state.json``): 5U per game shared across
  markets (``max_game_stake_units``), 100U per day (``max_daily_spend_units``), a pick skipped when less than
  0.1U of game room is left ($0.50 at the $5 unit).
* The buyer's own NCAAF gate (comparator only): p >= 50%, edge = p - ask rounded to the cent in [2%, 12%],
  moneyline ask <= 65c, spread |line| <= 21.5, stake = min(ledger units, game room) x (0.5 + 0.5 x
  clip((edge - 2%) / 10%)).
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from itertools import product
from typing import Any

import numpy as np

FEE_RATE = 0.07
REBATED_FEE_RATE = 0.0695 * 0.30  # the 70% rebate premise, as a sensitivity
GAME_CAP_UNITS = 5.0
DAILY_CAP_UNITS = 100.0
MIN_ROOM_UNITS = 0.10
BUYER = {
    "min_p": 0.50,
    "min_edge": 0.02,
    "max_edge": 0.12,
    "max_ml_ask": 0.65,
    "max_abs_spread": 21.5,
    "min_fraction": 0.5,
}
MODELS = ("S", "R", "C", "ENS", "AGREE")
MARKETS = ("all", "moneyline", "spread", "total", "ml+spread")
MIN_EDGES = (0.0, 0.02, 0.04, 0.06)
PRICE_BANDS = ("any", "20-80", "35-65")
DEDUPES = ("game-market", "game")
SIZINGS = ("flat", "edge")
MIN_BETS, MIN_ACTIVE_DAYS = 20, 4
N_BOOT, SEED = 4000, 17


def fee(p: float, rate: float = FEE_RATE) -> float:
    q = min(1.0, max(0.0, float(p)))
    return rate * q * (1.0 - q)


def edge_scaled_units(p: float, unc: float, ask: float) -> float:
    adj = max(0.0, max(0.0, p - unc) - ask)
    raw = 1.0 + adj * (2.0 - 1.0) / 0.15
    u = max(1.0, min(2.0, raw))
    u = round(u / 0.25) * 0.25
    return min(u, 2.0)


def ledger_units(p: float, ask: float) -> float:
    u = edge_scaled_units(p, 0.05, ask)
    if not (u > 0 and u != 1.0):
        u = edge_scaled_units(p, 0.05, ask)
    edge = max(0.0, p - ask)
    if u <= 1.0 and edge > 0.01:
        u = round(1.0 + min(1.0, edge / 0.08), 2)
    return u


def bet_return(won: bool | None, ask: float, rate: float = FEE_RATE) -> float:
    """Units per 1 unit staked at ask + fee: win 1/cost - 1, loss -1, push 0."""
    if won is None:
        return 0.0
    cost = ask + fee(ask, rate)
    return (1.0 / cost - 1.0) if won else -1.0


# ================================================================================================ rules
def grid() -> list[dict[str, Any]]:
    return [
        {"model": m, "market": mk, "min_edge": e, "band": b, "dedupe": dd}
        for m, mk, e, b, dd in product(MODELS, MARKETS, MIN_EDGES, PRICE_BANDS, DEDUPES)
    ]


def rule_id(r: Mapping[str, Any]) -> str:
    return f"{r['model']}|{r['market']}|e{r['min_edge']:.2f}|{r['band']}|{r['dedupe']}"


def model_prob(k: Mapping[str, Any], model: str) -> float | None:
    """The probability a model bets with on a key, or None (NO_CALL / not qualifying by construction)."""
    p = k.get("p", {})
    s, r, c = p.get("S"), p.get("R"), p.get("C")
    if model in ("S", "R", "C"):
        return p.get(model)
    if model == "ENS":
        return None if s is None or c is None else 0.5 * (s + c)
    if model == "AGREE":
        if s is None or r is None:
            return None
        h = k["hurdle"]
        return s if (s >= h and r >= h) else None
    return p.get(model)


def _market_ok(market: str, want: str) -> bool:
    if want == "all":
        return True
    if want == "ml+spread":
        return market in ("moneyline", "spread")
    return market == want


def _band_ok(ask: float, band: str) -> bool:
    if band == "any":
        return True
    lo, hi = (0.20, 0.80) if band == "20-80" else (0.35, 0.65)
    return lo <= ask <= hi


def select(keys: Iterable[Mapping[str, Any]], rule: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Keys a rule bets (net edge p - ask - fee >= min_edge), deduped: earliest qualifying key per (event, market);
    with dedupe 'game', then the highest-edge one per event."""
    cand = []
    for k in keys:
        if not _market_ok(k["market"], rule["market"]) or not _band_ok(k["ask"], rule["band"]):
            continue
        p = model_prob(k, rule["model"])
        if p is None or not math.isfinite(p):
            continue
        e = p - k["hurdle"]
        if e < rule["min_edge"]:
            continue
        cand.append({**k, "bet_p": p, "bet_edge": e})
    first: dict[tuple, dict[str, Any]] = {}
    for c in sorted(cand, key=lambda x: (x["quote_utc"], -x["bet_edge"], x["key"])):
        first.setdefault((c["event_id"], c["market"]), c)
    out = list(first.values())
    if rule["dedupe"] == "game":
        best: dict[str, dict[str, Any]] = {}
        for c in out:
            b = best.get(c["event_id"])
            if b is None or (c["bet_edge"], c["quote_utc"]) > (b["bet_edge"], b["quote_utc"]):
                best[c["event_id"]] = c
        out = list(best.values())
    return sorted(out, key=lambda x: (x["quote_utc"], x["key"]))


def size(bets: Sequence[Mapping[str, Any]], sizing: str) -> list[dict[str, Any]]:
    """Stake per bet: flat 1U, or ledger units under the buyer's per-game 5U and per-day 100U caps
    (applied in quote-time order)."""
    out = []
    game_used: dict[str, float] = defaultdict(float)
    day_used: dict[str, float] = defaultdict(float)
    for b in sorted(bets, key=lambda x: (x["quote_utc"], x["key"])):
        if sizing == "flat":
            stake = 1.0
        else:
            u = ledger_units(b["bet_p"], b["ask"])
            room = min(GAME_CAP_UNITS - game_used[b["event_id"]], DAILY_CAP_UNITS - day_used[b["date"]])
            if room < MIN_ROOM_UNITS:
                continue
            stake = min(u, room)
        game_used[b["event_id"]] += stake
        day_used[b["date"]] += stake
        out.append({**b, "stake": stake})
    return out


def buyer_bets(keys: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The live buyer's NCAAF gate on the served champion's probability (comparator, not tuned here)."""
    cand = []
    for k in keys:
        p = k.get("p", {}).get("S")
        if p is None or p < BUYER["min_p"]:
            continue
        lim = max(0.01, min(0.99, round(k["ask"], 2)))
        edge = p - lim
        if not (BUYER["min_edge"] <= edge <= BUYER["max_edge"]):
            continue
        if k["market"] == "moneyline" and k["ask"] > BUYER["max_ml_ask"]:
            continue
        if (
            k["market"] == "spread"
            and k.get("cline") is not None
            and abs(float(k["cline"])) > BUYER["max_abs_spread"]
        ):
            continue
        cand.append({**k, "bet_p": p, "bet_edge": p - k["hurdle"], "buyer_edge": edge})
    first: dict[tuple, dict[str, Any]] = {}
    for c in sorted(cand, key=lambda x: (x["quote_utc"], x["key"])):
        first.setdefault((c["event_id"], c["market"]), c)
    return sorted(first.values(), key=lambda x: (x["quote_utc"], x["key"]))


def size_buyer(bets: Sequence[Mapping[str, Any]], sizing: str) -> list[dict[str, Any]]:
    if sizing == "flat":
        return size(bets, "flat")
    out = []
    game_used: dict[str, float] = defaultdict(float)
    day_used: dict[str, float] = defaultdict(float)
    span = BUYER["max_edge"] - BUYER["min_edge"]
    for b in bets:
        room = min(GAME_CAP_UNITS - game_used[b["event_id"]], DAILY_CAP_UNITS - day_used[b["date"]])
        if room < MIN_ROOM_UNITS:
            continue
        frac = max(0.0, min(1.0, (b["buyer_edge"] - BUYER["min_edge"]) / span))
        scale = BUYER["min_fraction"] + (1 - BUYER["min_fraction"]) * frac
        stake = round(min(ledger_units(b["bet_p"], b["ask"]), room) * scale, 2)
        game_used[b["event_id"]] += stake
        day_used[b["date"]] += stake
        out.append({**b, "stake": stake})
    return out


def settle(bets: Sequence[Mapping[str, Any]], won: Mapping[str, bool | None], rate: float = FEE_RATE):
    """Attach won / pnl (stake x per-unit return). Bets whose key has no outcome are dropped (not final)."""
    out = []
    for b in bets:
        if b["key"] not in won:
            continue
        w = won[b["key"]]
        out.append({**b, "won": w, "pnl": b["stake"] * bet_return(w, b["ask"], rate)})
    return out


# ================================================================================================ day statistics
def daily_series(bets: Sequence[Mapping[str, Any]], days: Sequence[str]) -> list[dict[str, Any]]:
    by: dict[str, list] = defaultdict(list)
    for b in bets:
        by[b["date"]].append(b)
    out = []
    for dte in days:
        bs = by.get(dte, [])
        out.append(
            {
                "date": dte,
                "bets": len(bs),
                "staked": round(sum(b["stake"] for b in bs), 4),
                "pnl": round(sum(b["pnl"] for b in bs), 4),
                "wins": sum(1 for b in bs if b["won"] is True),
                "losses": sum(1 for b in bs if b["won"] is False),
            }
        )
    return out


def _boot_idx(n: int, seed: int = SEED, n_boot: int = N_BOOT) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def max_drawdown(pnl: Sequence[float]) -> float:
    cum = np.cumsum(np.asarray(pnl, float))
    peak = np.maximum.accumulate(np.concatenate([[0.0], cum]))[1:]
    return float(np.max(peak - cum)) if len(cum) else 0.0


def longest_losing_streak(pnl: Sequence[float]) -> int:
    best = run = 0
    for v in pnl:
        run = run + 1 if v < 0 else 0
        best = max(best, run)
    return best


def p_positive_day(n_bets: int, hit: float, mean_cost: float) -> float | None:
    """P(a day of n flat 1U bets at mean cost c is positive) when each wins with probability ``hit``:
    P(W x (1/c - 1) - (n - W) > 0) = P(W > n c)."""
    from scipy.stats import binom

    if n_bets <= 0 or not (0 < mean_cost < 1) or not (0 <= hit <= 1):
        return None
    return float(1.0 - binom.cdf(math.floor(n_bets * mean_cost), n_bets, hit))


def days_needed(
    sd_daily: float, edge_daily: float, z_alpha: float = 1.6448536, z_beta: float = 0.8416212
) -> float:
    if not (edge_daily > 0) or not (sd_daily > 0):
        return math.inf
    return ((z_alpha + z_beta) * sd_daily / edge_daily) ** 2


def day_stats(series: Sequence[Mapping[str, Any]], bets: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Daily PnL statistics over the calendar ``series`` (zero-bet days count 0) and over active days."""
    pnl_all = np.array([s["pnl"] for s in series], float)
    act = [s for s in series if s["bets"] > 0]
    pnl = np.array([s["pnl"] for s in act], float)
    n_bets = int(sum(s["bets"] for s in series))
    staked = float(sum(s["staked"] for s in series))
    out: dict[str, Any] = {
        "days": len(series),
        "active_days": len(act),
        "bets": n_bets,
        "staked": round(staked, 4),
        "pnl": round(float(pnl_all.sum()), 4),
        "roi_pct": 100 * float(pnl_all.sum()) / staked if staked > 0 else None,
        "mean_daily_pnl": float(pnl_all.mean()) if len(pnl_all) else None,
        "mean_active_daily_pnl": float(pnl.mean()) if len(pnl) else None,
        "median_active_daily_pnl": float(np.median(pnl)) if len(pnl) else None,
        "positive_days": int((pnl > 0).sum()),
        "pct_positive_active_days": 100 * float((pnl > 0).mean()) if len(pnl) else None,
        "worst_day": float(pnl.min()) if len(pnl) else None,
        "best_day": float(pnl.max()) if len(pnl) else None,
        "max_drawdown": max_drawdown(pnl_all),
        "longest_losing_streak_active_days": longest_losing_streak(pnl),
        "sd_active_daily_pnl": float(pnl.std(ddof=1)) if len(pnl) > 1 else None,
    }
    sd = out["sd_active_daily_pnl"]
    out["daily_sharpe_active"] = (out["mean_active_daily_pnl"] / sd) if sd else None
    if len(pnl) >= 2:
        idx = _boot_idx(len(pnl))
        means = pnl[idx].mean(axis=1)
        pos = (pnl[idx] > 0).mean(axis=1) * 100
        out["ci95_mean_active_daily_pnl_by_day"] = [
            float(np.quantile(means, 0.025)),
            float(np.quantile(means, 0.975)),
        ]
        out["ci95_pct_positive_days_by_day"] = [
            float(np.quantile(pos, 0.025)),
            float(np.quantile(pos, 0.975)),
        ]
        out["p_one_sided_mean_daily_le_0"] = float((1 + np.sum(means <= 0)) / (len(means) + 1))
    if bets:
        ev = defaultdict(float)
        st = defaultdict(float)
        for b in bets:
            ev[b["event_id"]] += b["pnl"]
            st[b["event_id"]] += b["stake"]
        ids = sorted(ev)
        e_p = np.array([ev[i] for i in ids])
        e_s = np.array([st[i] for i in ids])
        if len(ids) >= 2:
            idx = _boot_idx(len(ids))
            roi = 100 * e_p[idx].sum(axis=1) / np.maximum(e_s[idx].sum(axis=1), 1e-9)
            out["ci95_roi_pct_by_game"] = [float(np.quantile(roi, 0.025)), float(np.quantile(roi, 0.975))]
        graded = [b for b in bets if b["won"] is not None]
        hit = float(np.mean([b["won"] for b in graded])) if graded else None
        out["hit_rate_pct"] = None if hit is None else 100 * hit
        mean_cost = float(np.mean([b["ask"] + fee(b["ask"]) for b in bets]))
        out["mean_cost_cents"] = 100 * mean_cost
        bpd = round(n_bets / len(act)) if act else 0
        out["bets_per_active_day"] = n_bets / len(act) if act else None
        out["implied_p_positive_day_flat"] = None if hit is None else p_positive_day(bpd, hit, mean_cost)
        out["implied_p_positive_day_at_breakeven_hit"] = p_positive_day(bpd, mean_cost, mean_cost)
    if sd:
        out["days_needed_observed_edge"] = days_needed(sd, out["mean_active_daily_pnl"] or 0.0)
        out["days_needed_1u_per_day"] = days_needed(sd, 1.0)
    weekly: dict[str, float] = defaultdict(float)
    for b in bets:
        weekly[b["week"]] += b["pnl"]
    out["weekly_pnl"] = {w: round(v, 4) for w, v in sorted(weekly.items())}
    return out


# ================================================================================================ selection
def criterion(series: Sequence[Mapping[str, Any]]) -> tuple[bool, tuple[float, float, float]]:
    """(eligible, sort key): eligible needs >= MIN_BETS bets on >= MIN_ACTIVE_DAYS days; rank by mean daily PnL
    over the calendar days, then % positive active days, then fewer bets."""
    bets = sum(s["bets"] for s in series)
    act = [s for s in series if s["bets"] > 0]
    ok = bets >= MIN_BETS and len(act) >= MIN_ACTIVE_DAYS
    mean = sum(s["pnl"] for s in series) / max(1, len(series))
    pos = sum(1 for s in act if s["pnl"] > 0) / max(1, len(act))
    return ok, (mean, pos, -bets)


def choose(
    per_rule_series: Mapping[str, Sequence[Mapping[str, Any]]],
) -> tuple[str | None, dict[str, Any]]:
    best, best_key = None, None
    n_ok = 0
    for rid in sorted(per_rule_series):
        ok, key = criterion(per_rule_series[rid])
        if not ok:
            continue
        n_ok += 1
        if best_key is None or key > best_key:
            best, best_key = rid, key
    return best, {"eligible_rules": n_ok, "sort_key": best_key}


def expected_max_sharpe(k: int, n_days: int) -> float:
    """Approximate expected maximum of K independent null daily Sharpe estimates over n days (Bailey-Lopez de
    Prado style): sqrt(2 ln K) / sqrt(n). Overlapping rules make the true value smaller; it is a yardstick."""
    if k < 2 or n_days < 2:
        return 0.0
    return math.sqrt(2 * math.log(k)) / math.sqrt(n_days)
