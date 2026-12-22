"""Joint forecasts. All joins are on event id, never on the caller's pandas index."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from scripts.nba_research.overhaul_261221.baselines import MARGIN_STEPS, TOTAL_STEPS
from scripts.nba_research.overhaul_261221.joint import JointShape, JointTable, widen
from scripts.nba_research.overhaul_261221.lines import line_centres

MARKETS = ("margin", "total")


@dataclass(frozen=True)
class Frozen:
    label: str
    shapes: dict[str, JointShape]
    own_extra_sd: dict[str, tuple[float, float]]
    blend_weight: dict[str, dict[str, float]]


def aligned(frame: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    out = frame.set_index("event_id", verify_integrity=True).reindex(games.event_id)
    out.index = games.index
    return out


def own_gap(own: pd.DataFrame, games: pd.DataFrame, before_season: int | None) -> tuple[float, float]:
    history = games[games.season >= 2019]
    if before_season is not None:
        history = history[history.season < before_season]
    view = aligned(own, history)

    def rms(m: str) -> float:
        return float(np.sqrt(((view["own_" + m] - history["close_" + m]) ** 2).mean()))

    return rms("margin"), rms("total")


def blend_weight(own_fair: Any, line_fair: Any, result: Any, prior_sd: float = 0.1) -> tuple[float, float]:
    """The caller supplies only stamped lines."""
    x = np.asarray(own_fair, float) - np.asarray(line_fair, float)
    y = np.asarray(result, float) - np.asarray(line_fair, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if not ok.any():
        return 0.0, prior_sd
    x, y = x[ok], y[ok]
    s2 = np.mean(y * y)
    denominator = x @ x + s2 / prior_sd**2
    if denominator == 0:
        return 0.0, prior_sd
    return float((x @ y) / denominator), float(np.sqrt(s2 / denominator))


def read_offs(
    name: str, table: JointTable, scoring: pd.DataFrame, games: pd.DataFrame, a: np.ndarray, c: np.ndarray
) -> pd.DataFrame:
    x = aligned(scoring, games)
    out = games[["event_id"]].assign(
        name=name,
        p_home=table.p_home(a),
        margin_point=table.margin_fair(a),
        total_point=table.total_fair(c, a),
    )
    for col, step in MARGIN_STEPS.items():
        out[col] = table.p_margin_over(a, x.x_margin.to_numpy() + step)
    for col, step in TOTAL_STEPS.items():
        out[col] = table.p_total_over(c, a, x.x_total.to_numpy() + step)
    out["log_pmf"] = (
        table.log_pmf(a, c, games.margin, games.total) if {"margin", "total"} <= set(games) else np.nan
    )
    return out


def _forecast(
    name: str,
    frozen_by_season: dict[int, Frozen],
    version: str,
    games: pd.DataFrame,
    scoring: pd.DataFrame,
    own: pd.DataFrame,
    pm: dict | None,
    blend: bool,
    allow_opener: bool,
) -> pd.DataFrame:
    # Main names identify W1-W3, so carry the selected own id explicitly on their input.
    games = games.reset_index(drop=True)
    view = aligned(own, games)
    parts = []
    for year, g in games.groupby("season"):
        fixed = frozen_by_season[int(year)]
        key = own.attrs.get("name", name)
        if key not in fixed.own_extra_sd:
            if len(fixed.own_extra_sd) != 1:
                raise ValueError("set own.attrs['name'] to the selected own version")
            key = next(iter(fixed.own_extra_sd))
        shape = fixed.shapes[version]
        extra = fixed.own_extra_sd[key]
        if pm is None:
            lines = pd.DataFrame(index=g.index)
            for m in MARKETS:
                lines["L_" + m] = np.nan
                lines["src_" + m] = "none"
        else:
            lines = line_centres(g, pm, {int(year): JointTable(shape)}, allow_opener=allow_opener)
        missing = lines[["L_margin", "L_total"]].isna()
        for (wm, wt), idx in missing.groupby(["L_margin", "L_total"]).groups.items():
            table = JointTable(widen(shape, extra[0] if wm else 0.0, extra[1] if wt else 0.0))
            block = lines.loc[idx]
            fair = {}
            sources = {}
            changed = np.zeros(len(idx), bool)
            for m in MARKETS:
                line = block["L_" + m]
                value = view.loc[idx, "own_" + m]
                weight = fixed.blend_weight[key][m] if blend else 0.0
                use = line.notna() & value.notna() & (weight != 0)
                changed |= use.to_numpy()
                fair[m] = line.where(~use, line + weight * (value - line)).fillna(value).to_numpy()
                sources["centre_src_" + m] = np.where(
                    line.notna(), block["src_" + m], np.where(value.notna(), "own", "none")
                )
            a = table.margin_centre(fair["margin"])
            if not wm:
                a = np.where(changed, a, block.a_line)
            c = table.total_centre(fair["total"], 0.5, a)
            # A total-only quote was inverted at a=0. Preserve its fair line under
            # the overtime mix implied by the replacement margin.
            if not wt and not wm:
                c = np.where(changed, c, block.c_line)
            parts.append(read_offs(name, table, scoring, g.loc[idx], a, c).assign(**sources))
    return pd.concat(parts).sort_index()


def main_forecast(
    name: str,
    frozen_by_season: dict[int, Frozen],
    version: str,
    games: pd.DataFrame,
    pm: dict,
    scoring: pd.DataFrame,
    own: pd.DataFrame,
    *,
    blend: bool,
    allow_opener: bool,
) -> pd.DataFrame:
    return _forecast(name, frozen_by_season, version, games, scoring, own, pm, blend, allow_opener)


def own_forecast(
    name: str,
    frozen_by_season: dict[int, Frozen],
    version: str,
    games: pd.DataFrame,
    scoring: pd.DataFrame,
    own: pd.DataFrame,
) -> pd.DataFrame:
    return _forecast(name, frozen_by_season, version, games, scoring, own, None, False, False)
