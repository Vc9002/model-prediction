"""The line each game had 60 minutes before tip, and the numbers every forecaster is scored at.

Two outputs, one row per game and in the order of the games frame:

* `scoring_lines`: the raw reference quote per market (amendments 5 and 6 of PLAN.md). The baselines and
  the cover and over scores use it. It needs no joint table.
* `line_centres`: all usable quotes of a game turned into one margin centre and one total centre through
  the forecast's own table (amendment 2). Only the main forecast uses it.

A quote is `(x, p, age)`: P(home margin > x | no push) or P(total > x | no push) = p, observed `age`
minutes before the decision time. The moneyline is the margin quote at x = 0.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
import pandas as pd
from scipy.special import ndtri

RUNG_LOW, RUNG_HIGH = 0.15, 0.85
WEIGHT_POWER = 6.0  # frozen in PLAN.md amendment 2, chosen on prices alone
AGE_SCALE_MIN = 30.0
SIGMA_MONEYLINE = 12.48  # existing anchor: P(home) = Phi(margin / 12.48)

Quote = tuple[float, float, float]


class CentreTable(Protocol):
    """The part of `joint.JointTable` used here."""

    def margin_centre(self, x: np.ndarray, p: np.ndarray) -> np.ndarray: ...
    def margin_fair(self, a: np.ndarray) -> np.ndarray: ...
    def total_centre(self, x: np.ndarray, p: np.ndarray, a: np.ndarray) -> np.ndarray: ...
    def total_fair(self, c: np.ndarray, a: np.ndarray) -> np.ndarray: ...


@dataclass
class GameQuotes:
    """Usable quotes of one game and where they came from: books, pm, pm_ml, opener or none."""

    margin: list[Quote] = field(default_factory=list)
    total: list[Quote] = field(default_factory=list)
    margin_source: str = "none"
    total_source: str = "none"


def quote_weight(p: np.ndarray, age: np.ndarray) -> np.ndarray:
    """Quotes near 50% and fresh quotes count most. An opener has no age and is always alone."""
    return (4 * p * (1 - p)) ** WEIGHT_POWER / (1 + np.nan_to_num(age, nan=0.0) / AGE_SCALE_MIN)


def _finite(value: Any) -> bool:
    return value is not None and math.isfinite(value)


def game_quotes(game: Mapping[str, Any], pm: Mapping[str, Any] | None, *, allow_opener: bool) -> GameQuotes:
    """Stamped sportsbook line, else Polymarket trades, else (only where allowed) the opener."""
    out = GameQuotes()
    pm = pm or {}
    if _finite(game.get("book_margin_line")):
        out.margin = [(game["book_margin_line"], 1 - game["book_margin_p_low"], game["book_margin_age_min"])]
        out.margin_source = "books"
    else:
        rungs = [(q[0], q[1], q[2]) for q in pm.get("spread", []) if RUNG_LOW <= q[1] <= RUNG_HIGH]
        moneyline = [(0.0, q[1], q[2]) for q in pm.get("ml", [])]
        out.margin = rungs + moneyline
        out.margin_source = "pm" if rungs else "pm_ml" if moneyline else "none"
        if not out.margin and allow_opener and _finite(game.get("open_margin")):
            out.margin, out.margin_source = [(game["open_margin"], 0.5, math.nan)], "opener"
    if _finite(game.get("book_total_line")):
        out.total = [(game["book_total_line"], 1 - game["book_total_p_low"], game["book_total_age_min"])]
        out.total_source = "books"
    else:
        out.total = [(q[0], q[1], q[2]) for q in pm.get("total", []) if RUNG_LOW <= q[1] <= RUNG_HIGH]
        out.total_source = "pm" if out.total else "none"
        if not out.total and allow_opener and _finite(game.get("open_total")):
            out.total, out.total_source = [(game["open_total"], 0.5, math.nan)], "opener"
    return out


def _nearest_even(quotes: list[list[float]]) -> Quote | None:
    if not quotes:
        return None
    x, p, age = min(quotes, key=lambda q: (abs(q[1] - 0.5), q[2]))[:3]
    return x, p, age


def scoring_lines(games: pd.DataFrame, pm: Mapping[str, Mapping[str, Any]]) -> pd.DataFrame:
    """Per game: `x_*` the number cover and over are scored at, `p_*` its quoted chance of the result
    being above it, `x_src_*` and `x_age_*`, and the quoted moneyline where one existed.

    Rungs priced outside 15% to 85% are not used, as in `game_quotes`: a far rung says little about the
    centre, and a poor "line itself" would flatter whatever is compared with it. An opener is a
    legitimate number to score at, but it is not a 60-minute line, so the source column must be used to
    keep it out of comparisons with "the line" and "the anchor".
    """
    rows = []
    for game in games.to_dict("records"):
        quotes = pm.get(game["event_id"]) or {}
        row: dict[str, Any] = {"event_id": game["event_id"]}
        for kind, market in (("margin", "spread"), ("total", "total")):
            x, p, age, source = math.nan, math.nan, math.nan, "none"
            rung = _nearest_even([q for q in quotes.get(market, []) if RUNG_LOW <= q[1] <= RUNG_HIGH])
            if _finite(game.get(f"book_{kind}_line")):
                x, p, age = (
                    game[f"book_{kind}_line"],
                    1 - game[f"book_{kind}_p_low"],
                    game[f"book_{kind}_age_min"],
                )
                source = "books"
            elif rung is not None:
                (x, p, age), source = rung, "pm"
            elif _finite(game.get(f"open_{kind}")):
                x, p, source = game[f"open_{kind}"], 0.5, "opener"
            row |= {f"x_{kind}": x, f"p_{kind}": p, f"x_age_{kind}": age, f"x_src_{kind}": source}
        moneyline = quotes.get("ml") or []
        row["p_ml"] = moneyline[0][1] if moneyline else math.nan
        row["ml_age"] = moneyline[0][2] if moneyline else math.nan
        rows.append(row)
    return pd.DataFrame(rows, index=games.index)


def anchor_lines(scoring: pd.DataFrame, sigma_margin: float, sigma_total: float) -> pd.DataFrame:
    """Centres of the existing anchor on the same quotes: `anchor_mean` with the served widths. Where the
    moneyline is the only margin quote (2024-25), its margin is `12.48 * Phi^-1(moneyline)`."""
    stamped_margin = scoring["x_src_margin"].isin(["books", "pm"])
    stamped_total = scoring["x_src_total"].isin(["books", "pm"])
    margin = (scoring["x_margin"] + sigma_margin * ndtri(scoring["p_margin"])).where(stamped_margin)
    margin = margin.fillna(pd.Series(SIGMA_MONEYLINE * ndtri(scoring["p_ml"]), index=scoring.index))
    total = (scoring["x_total"] + sigma_total * ndtri(scoring["p_total"])).where(stamped_total)
    return pd.DataFrame(
        {"event_id": scoring["event_id"], "anchor_margin": margin, "anchor_total": total},
        index=scoring.index,
    )


def _average(centre: np.ndarray, weight: np.ndarray, owner: np.ndarray, size: int) -> np.ndarray:
    top = np.bincount(owner, weights=weight * centre, minlength=size)
    bottom = np.bincount(owner, weights=weight, minlength=size)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(bottom > 0, top / bottom, np.nan)


def line_centres(
    games: pd.DataFrame,
    pm: Mapping[str, Mapping[str, Any]],
    tables: Mapping[int, CentreTable],
    *,
    allow_opener: bool,
) -> pd.DataFrame:
    """One margin centre `a_line` and one total centre `c_line` per game, their fair lines `L_margin` and
    `L_total`, and the sources. `tables` holds the joint table of each season in `games`.

    `allow_opener` is for the 2023-24 and 2024-25 display rows only. The final window never uses one:
    there, a game without a stamped quote has source `none` and the main forecast is the own view.
    """
    quotes = [
        game_quotes(g, pm.get(g["event_id"]), allow_opener=allow_opener) for g in games.to_dict("records")
    ]
    out = pd.DataFrame(
        {
            "event_id": games["event_id"].to_numpy(),
            "src_margin": [q.margin_source for q in quotes],
            "src_total": [q.total_source for q in quotes],
            "n_margin_quotes": [len(q.margin) for q in quotes],
            "n_total_quotes": [len(q.total) for q in quotes],
        }
    )
    for name in ("a_line", "c_line", "L_margin", "L_total"):
        out[name] = np.nan
    seasons = games["season"].to_numpy()
    for season in np.unique(seasons):
        table, where = tables[int(season)], np.flatnonzero(seasons == season)
        flat = [(i, *q) for i, k in enumerate(where) for q in quotes[k].margin]
        a = np.full(len(where), np.nan)
        if flat:
            owner, x, p, age = (np.asarray(v, dtype=float) for v in zip(*flat, strict=True))
            a = _average(table.margin_centre(x, p), quote_weight(p, age), owner.astype(int), len(where))
        flat = [(i, *q) for i, k in enumerate(where) for q in quotes[k].total]
        c = np.full(len(where), np.nan)
        a_known = np.nan_to_num(a, nan=0.0)  # only sets the small overtime share inside the total
        if flat:
            owner, x, p, age = (np.asarray(v, dtype=float) for v in zip(*flat, strict=True))
            index = owner.astype(int)
            c = _average(table.total_centre(x, p, a_known[index]), quote_weight(p, age), index, len(where))
        out.loc[where, "a_line"], out.loc[where, "c_line"] = a, c
        out.loc[where, "L_margin"] = table.margin_fair(a)
        out.loc[where, "L_total"] = table.total_fair(c, a_known)
    out.index = games.index
    return out
