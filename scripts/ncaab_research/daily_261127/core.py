"""Pure money, sizing and daily-statistics helpers for the NCAAB daily-profit rerun (quick 261127-daily-ncaab).

No I/O and no outcome access: every function takes arrays and returns arrays or dicts, so the tests can pin them.

Sizing reproduces the served chain read-only from the code (2026-11-27):

1. NCAAB model units (``college_basketball_forward`` + ``models/ncaab_{spread,total}_v6.compute_dynamic_units``,
   artifact ``base_units`` 1.0 / ``max_units`` 2.0 / ``max_edge`` 0.08, policy ``min_edge`` 0.035):
   1 + (edge - 0.035) / 0.045, clipped to [1, 2], rounded to 0.01; capped at 1.0U when p >= 0.80.
2. Ledger ``_edge_sized_units``: a model size other than 1.0 is kept; a 1.0 is re-sized by
   ``units.edge_scaled_units`` (1 + max(0, p - unc - q) / 0.15, clipped [1, 2], 0.25 steps) and then the raw-edge
   bump 1 + min(1, edge / 0.08) when still <= 1.0 and edge > 0.01; the units cap binds last.
3. Auto-buyer (``portfolio/auto_executor``, live ``auto_buyer_state.json``): spend = units x $5, capped by the
   per-game room of $25 (5U) shared across markets, then x (0.5 + 0.5 x clip((edge - 0.035) / 0.085, 0, 1)); a
   game room under $0.50 (0.1U) buys nothing. Daily spend cap $500 (100U); daily loss stop $50 (10U).

Ledger check (2026-11-27): with the ledger's rounded American odds the chain reproduces stored ``units`` on
2,928 of 2,933 archived-BBO spread/total rows from 2026-11-10. This module prices the fallback at the exact ask,
which matches 2,886 of 3,152 rows (spread, total, moneyline from 2026-11-25 12Z) to 0.005U, max 0.13U, mean
0.001U. Moneyline rows before 2026-11-25 carry the then-current 1.0U moneyline cap (150 of 558 match), so served
rows use their STORED units and candidate rules use the current (post-cap-removal) chain.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

FEE = 0.07  # taker fee coefficient: fee = FEE x p x (1 - p) per contract
FEE_REBATED = 0.0695 * 0.30  # API taker 0.0695 with the 70% rebate (through 2026-12-31): sensitivity only
MODEL_MIN_EDGE, MODEL_MAX_EDGE = 0.035, 0.08
HIGH_P_FLOOR, HIGH_P_CAP = 0.80, 1.0
BUYER = {
    "unit_usd": 5.0,
    "game_cap_u": 5.0,
    "daily_spend_cap_u": 100.0,
    "daily_loss_stop_u": 10.0,
    "min_edge": 0.035,
    "max_edge": 0.12,
    "min_fraction": 0.5,
    "min_room_u": 0.1,
}
GAME_HOURS = 3.0  # a game counts as settled tip + 3 h (intraday loss stop)


def fee(p: Any, coef: float = FEE) -> np.ndarray:
    p = np.asarray(p, float)
    return coef * p * (1.0 - p)


def pnl_per_unit(won: Any, ask: Any, coef: float = FEE) -> np.ndarray:
    """Per unit of COST at the ask plus fee: win 1/(ask + fee) - 1, loss -1, push / no outcome 0."""
    won, ask = np.asarray(won, float), np.asarray(ask, float)
    price = ask + fee(ask, coef)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(won == 1.0, 1.0 / price - 1.0, np.where(won == 0.0, -1.0, 0.0))
    return np.where(np.isnan(ask), 0.0, out)


# ============================================================================================ sizing
def _edge_scaled_units(p: float, unc: float, q: float) -> float:
    """``units.edge_scaled_units`` in probability space (q = the price's implied probability)."""
    adj = max(0.0, max(0.0, p - max(0.0, unc)) - q)
    raw = 1.0 + adj * (2.0 - 1.0) / 0.15
    u = max(1.0, min(2.0, raw))
    return min(round(u / 0.25) * 0.25, 2.0)


def ledger_units(p: float, edge: float, ask: float, unc: float | None) -> float:
    """Units the NCAAB forward + ledger chain would stake on a side with probability ``p`` at ``ask``."""
    u = 1.0
    if edge > MODEL_MIN_EDGE:
        u = round(min(2.0, max(1.0, 1.0 + (edge - MODEL_MIN_EDGE) / (MODEL_MAX_EDGE - MODEL_MIN_EDGE))), 2)
    cap = HIGH_P_CAP if p >= HIGH_P_FLOOR else None
    if cap is not None:
        u = min(u, cap)
    if u != 1.0:
        units = u
    else:
        units = _edge_scaled_units(p, 0.02 if unc is None or not math.isfinite(unc) else unc, ask)
        ce = max(0.0, p - ask)
        if units <= 1.0 and ce > 0.01:
            units = round(1.0 + min(1.0, ce / 0.08), 2)
    if cap is not None:
        units = min(units, cap)
    return float(units)


def buyer_scale(edge: float, cfg: dict[str, float] = BUYER) -> float:
    span = max(1e-9, cfg["max_edge"] - cfg["min_edge"])
    frac = max(0.0, min(1.0, (edge - cfg["min_edge"]) / span))
    mf = min(1.0, max(0.0, cfg["min_fraction"]))
    return mf + (1.0 - mf) * frac


def buyer_stakes(
    units: Sequence[float],
    edge: Sequence[float],
    game: Sequence[str],
    day: Sequence[str],
    decision_ts: Sequence[float],
    tip_ts: Sequence[float],
    pnl_unit: Sequence[float],
    cfg: dict[str, float] = BUYER,
    loss_stop: bool = True,
) -> np.ndarray:
    """Stake (cost units) per bet under the buyer's caps, bets processed in decision-time order.

    Per-game room shared across markets; daily spend cap; the daily loss stop counts realised losses on the same
    Eastern day from bets whose game had ended (tip + GAME_HOURS) by the decision time. ``units`` 0 = no bet."""
    n = len(units)
    order = sorted(range(n), key=lambda i: (decision_ts[i], i))
    stake = np.zeros(n)
    game_spent: dict[str, float] = {}
    day_spent: dict[str, float] = {}
    placed: dict[str, list[int]] = {}
    for i in order:
        u = float(units[i])
        if not (u > 0):
            continue
        d = day[i]
        if loss_stop:
            realised = sum(
                stake[j] * pnl_unit[j]
                for j in placed.get(d, [])
                if tip_ts[j] + GAME_HOURS * 3600 <= decision_ts[i]
            )
            if -realised >= cfg["daily_loss_stop_u"]:
                continue
        room_game = cfg["game_cap_u"] - game_spent.get(game[i], 0.0)
        if room_game < cfg["min_room_u"]:
            continue
        s = min(u, cfg["game_cap_u"], room_game) * buyer_scale(float(edge[i]), cfg)
        s = min(s, cfg["daily_spend_cap_u"] - day_spent.get(d, 0.0))
        s = round(s * cfg["unit_usd"], 2) / cfg["unit_usd"]  # whole cents
        if s < cfg["min_room_u"]:
            continue
        stake[i] = s
        game_spent[game[i]] = game_spent.get(game[i], 0.0) + s
        day_spent[d] = day_spent.get(d, 0.0) + s
        placed.setdefault(d, []).append(i)
    return stake


# ============================================================================================ daily statistics
def daily_series(
    days: Sequence[str], stake: np.ndarray, pnl: np.ndarray, all_days: Sequence[str]
) -> list[dict]:
    """One record per day in ``all_days`` (zero-bet days included): bets, units staked, net PnL."""
    acc: dict[str, list[float]] = {d: [0, 0.0, 0.0] for d in all_days}
    for d, s, p in zip(days, stake, pnl, strict=True):
        if s > 0 and d in acc:
            acc[d][0] += 1
            acc[d][1] += float(s)
            acc[d][2] += float(p)
    return [{"date": d, "bets": int(v[0]), "staked": v[1], "pnl": v[2]} for d, v in sorted(acc.items())]


def _streak(x: np.ndarray) -> int:
    best = cur = 0
    for v in x:
        cur = cur + 1 if v < 0 else 0
        best = max(best, cur)
    return best


def _drawdown(x: np.ndarray) -> float:
    if not len(x):
        return 0.0
    c = np.cumsum(x)
    peak = np.maximum.accumulate(np.concatenate([[0.0], c]))[1:]
    return float(np.max(peak - c))


def day_stats(series: list[dict], resamples: int = 4000, seed: int = 17) -> dict[str, Any]:
    """Daily PnL statistics with bootstrap CIs resampled BY DAY (days with a bet only for % positive; both
    conventions reported)."""
    pnl_all = np.array([r["pnl"] for r in series], float)
    bet_days = np.array([r["bets"] > 0 for r in series], dtype=bool)
    x = pnl_all[bet_days]
    n_bets = int(sum(r["bets"] for r in series))
    staked = float(sum(r["staked"] for r in series))
    out: dict[str, Any] = {
        "days": len(series),
        "bet_days": int(bet_days.sum()),
        "bets": n_bets,
        "staked": staked,
        "units_net": float(pnl_all.sum()),
        "roi_pct": 100 * float(pnl_all.sum()) / staked if staked else None,
    }
    if not len(x):
        return out
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(resamples, len(x)))
    bm = x[idx].mean(axis=1)
    bp = (x[idx] > 0).mean(axis=1)
    sd = float(x.std(ddof=1)) if len(x) > 1 else float("nan")
    out.update(
        mean_daily=float(x.mean()),
        mean_daily_ci95=[float(np.quantile(bm, 0.025)), float(np.quantile(bm, 0.975))],
        median_daily=float(np.median(x)),
        pct_positive_bet_days=100 * float((x > 0).mean()),
        pct_positive_bet_days_ci95=[100 * float(np.quantile(bp, 0.025)), 100 * float(np.quantile(bp, 0.975))],
        pct_positive_all_days=100 * float((pnl_all > 0).mean()),
        worst_day=float(x.min()),
        best_day=float(x.max()),
        max_drawdown=_drawdown(x),
        sd_daily=sd,
        sharpe_daily=float(x.mean() / sd) if sd and math.isfinite(sd) and sd > 0 else None,
        longest_losing_streak_days=_streak(x),
    )
    return out


def p_positive_day(n_bets: int, hit: float, win_payout: float) -> float:
    """P(day PnL > 0) for n flat 1U bets with hit rate ``hit`` and win payout ``win_payout`` (units per 1U)."""
    if n_bets <= 0:
        return 0.0
    tot = 0.0
    for k in range(n_bets + 1):
        if k * win_payout - (n_bets - k) > 0:
            tot += math.comb(n_bets, k) * hit**k * (1 - hit) ** (n_bets - k)
    return float(tot)


def days_needed(
    sd_daily: float, delta: float, power: float = 0.80, alpha_two_sided: float = 0.05
) -> float | None:
    """Days needed to tell a true mean daily PnL ``delta`` from 0 at the given daily SD (normal approximation)."""
    from statistics import NormalDist

    if not (sd_daily and delta and sd_daily > 0 and delta > 0):
        return None
    z = NormalDist().inv_cdf(1 - alpha_two_sided / 2) + NormalDist().inv_cdf(power)
    return float((z * sd_daily / delta) ** 2)


def holm(ps: Sequence[float | None]) -> list[float | None]:
    idx = [i for i, p in enumerate(ps) if p is not None]
    order = sorted(idx, key=lambda i: ps[i])  # type: ignore[arg-type,return-value]
    m = len(order)
    out: list[float | None] = [None] * len(ps)
    running = 0.0
    for r, i in enumerate(order):
        running = max(running, min(1.0, (m - r) * float(ps[i])))  # type: ignore[arg-type]
        out[i] = running
    return out


def boot_p_mean_gt0(x: np.ndarray, resamples: int = 4000, seed: int = 17) -> float | None:
    """One-sided bootstrap p for mean(x) > 0 over day-level values x (share of resampled means <= 0)."""
    x = np.asarray(x, float)
    if len(x) < 2:
        return None
    rng = np.random.default_rng(seed)
    bm = x[rng.integers(0, len(x), size=(resamples, len(x)))].mean(axis=1)
    return float(max((bm <= 0).mean(), 1.0 / resamples))
