"""Pinned definitions for the NCAAB missing-factors study: what a 'big miss' is, and the pre-game factor tests.

Every factor is a deterministic flag computed from columns that existed at the decision time of the served row
(point in time: the phase-1 library is cut at the decision day, 2026-27 player rows end the day before). Nothing here
touches a score, a box-score statistic, a price or a line.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import mf_common as lc
import numpy as np
import pandas as pd

BIG_MISS_QUANTILE = (
    0.85  # big miss = |actual - served mean| at or above this quantile of the market's own cohort
)
MARKETS = ("total", "spread")


def _g(d: pd.DataFrame, col: str) -> pd.Series:
    return pd.to_numeric(d[col], errors="coerce") if col in d else pd.Series(np.nan, index=d.index)


def _any(*parts: pd.Series) -> pd.Series:
    out = pd.Series(False, index=parts[0].index)
    for p in parts:
        out = out | p.fillna(False).astype(bool)
    return out


def _all_avail(d: pd.DataFrame, *cols: str) -> pd.Series:
    ok = pd.Series(True, index=d.index)
    for c in cols:
        ok &= _g(d, c).notna()
    return ok


def f_early_rating(d: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    n = _g(d, "n_min")
    return n <= 2, n.notna()


def f_rest(d: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    rh, ra = _g(d, "rest_days_h"), _g(d, "rest_days_a")
    return (np.minimum(rh, ra) <= 1) | ((rh - ra).abs() >= 4), rh.notna() & ra.notna()


def f_travel(d: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    km, tz = _g(d, "n11_travel_km_a"), _g(d, "n11_tz_change_a")
    return (km >= 1500) | (tz >= 2), km.notna()


def f_altitude(d: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    e = _g(d, "n11_elev_diff_a")
    return e.abs() >= 3000, e.notna()


def f_player_out(d: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    h, a = _g(d, "n7_top7_n_out_prev1_h"), _g(d, "n7_top7_n_out_prev1_a")
    return (h.fillna(0) + a.fillna(0)) >= 1, h.notna() & a.notna()


def f_form(d: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    h, a = _g(d, "n9_ewma_minus_mean_h"), _g(d, "n9_ewma_minus_mean_a")
    return (h.abs() >= 3) | (a.abs() >= 3), h.notna() & a.notna()


def f_turnover(d: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    h, a = _g(d, "n8_continuity_same_team_h"), _g(d, "n8_continuity_same_team_a")
    return (h <= 0.10) | (a <= 0.10), h.notna() & a.notna()


def f_tempo(d: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    t = _g(d, "n5_tempo_absdiff")
    return t >= 4, t.notna()


def f_neutral(d: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    return d["neutral"].astype(bool), pd.Series(True, index=d.index)


def f_density(d: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    h, a = _g(d, "n11_games_last7_h"), _g(d, "n11_games_last7_a")
    return np.maximum(h, a) >= 3, h.notna() & a.notna()


def f_extreme(d: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    mu = _g(d, "mu")
    spread = d["market_type"].eq("spread")
    flag = np.where(spread, mu.abs() >= 15, (mu < 130) | (mu > 160))
    return pd.Series(flag, index=d.index), mu.notna()


def f_tier(d: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    t = d["tier_pair"].astype(object) if "tier_pair" in d else pd.Series(None, index=d.index, dtype=object)
    return t.eq("HL"), t.notna()


# id, short plain name, definition, PIT source, data status, does the data exist locally, fixability when missing
FACTORS: list[dict[str, Any]] = [
    {"id": "early_rating", "name": "Early-season rating not yet settled",
     "definition": "the less-experienced team has played 2 or fewer games this season",
     "pit_source": "phase-1 library n_min (box scores of earlier games, cut at the decision day)",
     "data_status": "EXISTS", "fn": f_early_rating},
    {"id": "rest", "name": "Short rest or a big rest gap",
     "definition": "a team on 0-1 days of rest, or the two teams' rest differs by 4 or more days",
     "pit_source": "schedule days since each team's previous game (rest_days_h / rest_days_a)",
     "data_status": "EXISTS", "fn": f_rest},
    {"id": "travel", "name": "Long trip or time-zone change for the visitor",
     "definition": "away team travelled 1500 km or more, or crossed 2 or more time zones",
     "pit_source": "n11_travel_km_a / n11_tz_change_a from today's arena coordinates applied to past venues",
     "data_status": "EXISTS", "fn": f_travel},
    {"id": "altitude", "name": "Altitude swing",
     "definition": "arena elevations differ by 3000 ft or more",
     "pit_source": "n11_elev_diff_a",
     "data_status": "EXISTS", "fn": f_altitude},
    {"id": "player_out", "name": "A rotation player was missing (proxy for injury or suspension)",
     "definition": "a top-7 player (by minutes) of either team did not play the team's previous game",
     "pit_source": "n7_top7_n_out_prev1_h/_a from the earlier games' player boxes; a real injury report or "
     "late scratch list is NOT stored (DATA GAP)",
     "data_status": "PROXY ONLY", "fn": f_player_out},
    {"id": "form", "name": "Team playing above or below its rating (hot or cold)",
     "definition": "a team's recent-game margin (EWMA) differs from its season average by 3 or more points",
     "pit_source": "n9_ewma_minus_mean_h/_a from earlier games",
     "data_status": "EXISTS", "fn": f_form},
    {"id": "turnover", "name": "Roster turnover: mostly new faces",
     "definition": "10% or less of a team's minutes so far come from players who played for it last season",
     "pit_source": "n8_continuity_same_team_h/_a from earlier games plus last season's player boxes",
     "data_status": "EXISTS", "fn": f_turnover},
    {"id": "tempo", "name": "Pace clash",
     "definition": "the two teams' possessions per game differ by 4 or more",
     "pit_source": "n5_tempo_absdiff from earlier games' box scores",
     "data_status": "EXISTS", "fn": f_tempo},
    {"id": "neutral", "name": "Neutral-site game",
     "definition": "game played at a neutral venue (tournament or showcase)",
     "pit_source": "ESPN schedule neutral flag (known before tip)",
     "data_status": "EXISTS", "fn": f_neutral},
    {"id": "density", "name": "Congested schedule",
     "definition": "either team has played 3 or more games in the last 7 days",
     "pit_source": "n11_games_last7_h/_a",
     "data_status": "EXISTS", "fn": f_density},
    {"id": "extreme", "name": "Extreme prediction (model in its tails)",
     "definition": "spread: predicted margin of 15 or more; total: predicted total below 130 or above 160",
     "pit_source": "the served mean itself (a model-range property, not outside information)",
     "data_status": "EXISTS", "fn": f_extreme},
    {"id": "tier", "name": "Conference-tier mismatch",
     "definition": "a high-tier conference team against a low-tier one",
     "pit_source": "conference tier map (tier_pair = HL)",
     "data_status": "EXISTS", "fn": f_tier},
]  # fmt: skip
FACTOR_IDS = [f["id"] for f in FACTORS]
K = len(FACTORS) * len(MARKETS)

# facts that would matter but are not stored locally: DATA GAP, never tested
DATA_GAPS = [
    {"id": "injury_report", "name": "Real injury report / confirmed starting lineup / late scratch",
     "why": "no timestamped pre-tip availability source is stored; 'player_out' is only last-game absence"},
    {"id": "referee", "name": "Referee crew", "why": "no assignment source with a verifiable timestamp"},
    {"id": "coach_change", "name": "Coaching change or lineup/style change announced pre-game", "why": "no source"},
    {"id": "recent_shooting", "name": "Shooting luck regression (3P%/FT% far from norm)",
     "why": "the phase-1 library has a version (v7r_3p/ft) but it is a model-input regression, not a stored flag; "
     "not tested here"},
    {"id": "external_ratings", "name": "Outside power ratings (Torvik, KenPom) and AP poll for 2026-27",
     "why": "not cached for 2026-27; fetching is new scraping"},
    {"id": "roster_height_experience", "name": "Roster height / class experience", "why": "needs the 2027 CBBD roster, not cached"},
]  # fmt: skip


def compute_flags(d: pd.DataFrame) -> pd.DataFrame:
    """flag_<id> (bool) and avail_<id> (bool) for every factor."""
    out = pd.DataFrame(index=d.index)
    for f in FACTORS:
        fn: Callable = f["fn"]
        flag, avail = fn(d)
        out[f"flag_{f['id']}"] = flag.fillna(False).astype(bool) & avail.astype(bool)
        out[f"avail_{f['id']}"] = avail.astype(bool)
    return out


def mark_big_miss(d: pd.DataFrame) -> pd.DataFrame:
    """big = |err| >= the 85th percentile of the market's own cohort (games with an outcome only)."""
    d = d.copy()
    d["abs_err"] = d["err"].abs()
    d["big_miss"] = False
    for mk in MARKETS:
        m = d["market_type"].eq(mk) & d["err"].notna()
        if m.any():
            cut = float(np.quantile(d.loc[m, "abs_err"], BIG_MISS_QUANTILE))
            d.loc[m, "big_miss"] = d.loc[m, "abs_err"] >= cut
            d.loc[m, "big_cut"] = cut
    d["big_dir"] = np.where(
        d["big_miss"], np.where(d["err"] > 0, "higher_than_predicted", "lower_than_predicted"), ""
    )
    return d


# ----------------------------------------------------------------------------------------------- inference
def enrichment(
    days: np.ndarray,
    flag: np.ndarray,
    big: np.ndarray,
    resamples: int = lc.BOOT["resamples"],
    seed: int = lc.BOOT["seed"],
) -> dict[str, Any]:
    """share flagged among big misses minus share flagged among the other games; game-date cluster bootstrap."""
    flag, big = flag.astype(float), big.astype(float)
    if not len(flag):
        return {"n_games": 0, "n_days": 0, "n_big": 0, "n_big_flagged": 0, "n_other_flagged": 0, "n_other": 0,
                "point": None, "ci95": [None, None], "p_two_sided": None, "insufficient_n": True}  # fmt: skip
    u = sorted(set(days.tolist()))
    idx = {x: i for i, x in enumerate(u)}
    di = np.array([idx[x] for x in days])
    k = len(u)
    sb, nb = np.bincount(di, weights=flag * big, minlength=k), np.bincount(di, weights=big, minlength=k)
    sn, nn = (
        np.bincount(di, weights=flag * (1 - big), minlength=k),
        np.bincount(di, weights=1 - big, minlength=k),
    )
    out: dict[str, Any] = {"n_games": len(flag), "n_days": k, "n_big": int(big.sum()), "n_big_flagged": int((flag * big).sum()),
                           "n_other_flagged": int((flag * (1 - big)).sum()), "n_other": int((1 - big).sum())}  # fmt: skip
    if nb.sum() == 0 or nn.sum() == 0:
        return {**out, "point": None, "ci95": [None, None], "p_two_sided": None, "insufficient_n": True}
    point = sb.sum() / nb.sum() - sn.sum() / nn.sum()
    rng = np.random.default_rng(seed)
    w = rng.multinomial(k, np.full(k, 1 / k), size=resamples).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        bm = (w @ sb) / (w @ nb) - (w @ sn) / (w @ nn)
    bm = bm[np.isfinite(bm)]
    p2 = float(min(1.0, 2 * min((bm <= 0).mean(), (bm >= 0).mean())))
    return {**out, "point": float(point), "ci95": [float(np.quantile(bm, 0.025)), float(np.quantile(bm, 0.975))],
            "p_two_sided": max(p2, 1 / resamples), "insufficient_n": bool(k < lc.N_MIN_DATES)}  # fmt: skip


def holm(ps: list[float | None]) -> list[float | None]:
    idx = [i for i, p in enumerate(ps) if p is not None]
    order = sorted(idx, key=lambda i: ps[i])
    out: list[float | None] = [None] * len(ps)
    run, m = 0.0, len(order)
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * float(ps[i])))
        out[i] = run
    return out


def evaluate_factors(d: pd.DataFrame) -> list[dict[str, Any]]:
    """One record per (market, factor) in pinned order, with Holm over K and the pinned verdict."""
    rows: list[dict[str, Any]] = []
    flags = compute_flags(d)
    for mk in MARKETS:
        sub = d["market_type"].eq(mk) & d["err"].notna()
        for f in FACTORS:
            ok = sub & flags[f"avail_{f['id']}"]
            x = d[ok]
            e = enrichment(
                x["game_day"].to_numpy(),
                flags.loc[ok, f"flag_{f['id']}"].to_numpy(),
                x["big_miss"].to_numpy(),
            )
            e.update(market=mk, factor=f["id"], n_cohort=int(sub.sum()), n_available=int(ok.sum()))
            rows.append(e)
    adj = holm([r["p_two_sided"] for r in rows])
    for r, p in zip(rows, adj, strict=True):
        r["holm_p"] = p
        lo = r["ci95"][0]
        if r["point"] is None:
            r["verdict"] = "NOT TESTABLE"
        elif r["n_big_flagged"] < 10 or r["insufficient_n"]:
            r["verdict"] = "INSUFFICIENT-N"
        elif p is not None and p < 0.05 and lo is not None and lo > 0:
            r["verdict"] = "EXPLAINS MORE THAN CHANCE"
        elif p is not None and p < 0.05 and r["ci95"][1] is not None and r["ci95"][1] < 0:
            r["verdict"] = "PROTECTIVE (fewer big misses)"
        else:
            r["verdict"] = "NOT DISTINGUISHABLE"
    return rows


def describe(r: pd.Series, fid: str) -> str:
    """Plain-language pre-game reason for one game and factor (values as known before the game)."""

    def n(c: str) -> float:
        return float(pd.to_numeric(r.get(c), errors="coerce"))

    if fid == "early_rating":
        return f"the less-experienced team had played only {int(n('n_min'))} game(s), so its rating was mostly last year's"
    if fid == "rest":
        return f"rest days: home {n('rest_days_h'):.0f}, away {n('rest_days_a'):.0f}"
    if fid == "travel":
        return f"visitor travelled {n('n11_travel_km_a'):.0f} km, {n('n11_tz_change_a'):.0f} time zone(s)"
    if fid == "altitude":
        return f"elevation difference {abs(n('n11_elev_diff_a')):.0f} ft"
    if fid == "player_out":
        return f"{int(np.nansum([n('n7_top7_n_out_prev1_h'), n('n7_top7_n_out_prev1_a')]))} top-7 player(s) missed the previous game"
    if fid == "form":
        return f"recent form vs season average: home {n('n9_ewma_minus_mean_h'):+.1f}, away {n('n9_ewma_minus_mean_a'):+.1f} points"
    if fid == "turnover":
        return f"share of minutes from last year's players: home {n('n8_continuity_same_team_h'):.2f}, away {n('n8_continuity_same_team_a'):.2f}"
    if fid == "tempo":
        return f"pace gap of {n('n5_tempo_absdiff'):.1f} possessions between the teams"
    if fid == "neutral":
        return "neutral-site game (no true home court)"
    if fid == "density":
        return f"{int(max(n('n11_games_last7_h'), n('n11_games_last7_a')))} games in the last 7 days for one team"
    if fid == "extreme":
        return f"model centre {n('mu'):.1f} is in its tail range"
    if fid == "tier":
        return "high-tier conference team against a low-tier one"
    return fid
