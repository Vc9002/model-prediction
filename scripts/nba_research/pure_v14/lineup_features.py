"""PIT Availability-Weighted Lineup Archetype, Rim-Protection, 3PT-Spacing & Star-Shock Features.

Computes strictly pre-game basketball features from player trailing per-48 box rates
(`pts, fg3m, fga, fta, ast, tov, oreb, dreb, stl, blk, pf`) weighted by:
  - `exavail` projected minutes (baseline expected rotation), and
  - `avail` projected minutes (incorporating PIT pre-tip injury reports).

Zero market, odds, ESPN, or Polymarket inputs enter any computation.
"""

from __future__ import annotations

from typing import Any

from model_prediction.features.nba_player_ratings import STAT_KEYS

_IDX = {k: i for i, k in enumerate(STAT_KEYS)}


def _proj_profile(state: Any, proj: Any) -> dict[str, float]:
    """Aggregate minute-weighted box rates and star concentration for one team projection."""
    empty = {
        "valid": 0.0,
        "pts": 0.0,
        "fg3m": 0.0,
        "fga": 0.0,
        "fta": 0.0,
        "ast": 0.0,
        "tov": 0.0,
        "oreb": 0.0,
        "dreb": 0.0,
        "stl": 0.0,
        "blk": 0.0,
        "pf": 0.0,
        "top1_pts": 0.0,
        "top2_pts": 0.0,
        "top2_share": 0.45,
        "rim_prot": 0.0,
        "fg3_rate": 0.35,
        "fta_rate": 0.25,
    }
    if proj is None or getattr(proj, "reason", None) is not None or not getattr(proj, "minutes", None):
        return empty

    sums = [0.0] * len(STAT_KEYS)
    pts_list: list[float] = []
    for pid, mins in proj.minutes.items():
        if mins <= 0:
            continue
        r = state.box_rates_of(pid)
        w = float(mins) / 48.0
        for i in range(len(STAT_KEYS)):
            sums[i] += w * float(r[i])
        pts_list.append(w * float(r[_IDX["pts"]]))

    pts_list.sort(reverse=True)
    pts = float(sums[_IDX["pts"]])
    fga = max(1.0, float(sums[_IDX["fga"]]))
    top1 = float(pts_list[0]) if pts_list else 0.0
    top2 = float(sum(pts_list[:2]))
    return {
        "valid": 1.0,
        "pts": pts,
        "fg3m": float(sums[_IDX["fg3m"]]),
        "fga": float(sums[_IDX["fga"]]),
        "fta": float(sums[_IDX["fta"]]),
        "ast": float(sums[_IDX["ast"]]),
        "tov": float(sums[_IDX["tov"]]),
        "oreb": float(sums[_IDX["oreb"]]),
        "dreb": float(sums[_IDX["dreb"]]),
        "stl": float(sums[_IDX["stl"]]),
        "blk": float(sums[_IDX["blk"]]),
        "pf": float(sums[_IDX["pf"]]),
        "top1_pts": top1,
        "top2_pts": top2,
        "top2_share": float(top2 / max(1.0, pts)),
        "rim_prot": float(sums[_IDX["blk"]] + 0.30 * sums[_IDX["dreb"]]),
        "fg3_rate": float(sums[_IDX["fg3m"]] / fga),
        "fta_rate": float(sums[_IDX["fta"]] / fga),
    }


def _star_creator_loss(state: Any, ex_proj: Any, av_proj: Any) -> float:
    """Largest individual missing-creator shock: max_p ((lost_min/48) * (pts + 1.5*ast))."""
    if (
        ex_proj is None
        or av_proj is None
        or getattr(ex_proj, "reason", None) is not None
        or getattr(av_proj, "reason", None) is not None
    ):
        return 0.0
    ex_m = getattr(ex_proj, "minutes", None) or {}
    av_m = getattr(av_proj, "minutes", None) or {}
    best = 0.0
    for pid, em in ex_m.items():
        if em <= 0:
            continue
        lost_frac = max(0.0, float(em) - float(av_m.get(pid, 0.0))) / 48.0
        if lost_frac <= 0.0:
            continue
        r = state.box_rates_of(pid)
        shock = lost_frac * (float(r[_IDX["pts"]]) + 1.5 * float(r[_IDX["ast"]]))
        best = max(best, shock)
    return float(best)


def extract_lineup_archetype_features(
    state: Any,
    ex_h: Any,
    ex_a: Any,
    av_h: Any,
    av_a: Any,
) -> dict[str, float]:
    """Return 16 PIT pure-basketball lineup-availability matchup features (0 market inputs)."""
    eh = _proj_profile(state, ex_h)
    ea = _proj_profile(state, ex_a)
    ah = _proj_profile(state, av_h)
    aa = _proj_profile(state, av_a)

    if eh["valid"] < 0.5 or ea["valid"] < 0.5 or ah["valid"] < 0.5 or aa["valid"] < 0.5:
        return {k: 0.0 for k in LINEUP_ARCHETYPE_KEYS}

    lost_rim_h = max(0.0, eh["rim_prot"] - ah["rim_prot"])
    lost_rim_a = max(0.0, ea["rim_prot"] - aa["rim_prot"])
    lost_ast_h = max(0.0, eh["ast"] - ah["ast"])
    lost_ast_a = max(0.0, ea["ast"] - aa["ast"])
    lost_fg3_h = eh["fg3m"] - ah["fg3m"]
    lost_fg3_a = ea["fg3m"] - aa["fg3m"]
    lost_dreb_sum = max(0.0, eh["dreb"] - ah["dreb"]) + max(0.0, ea["dreb"] - aa["dreb"])

    cr_loss_h = _star_creator_loss(state, ex_h, av_h)
    cr_loss_a = _star_creator_loss(state, ex_a, av_a)

    return {
        # Spread / ML asymmetries
        "av_rim_prot_diff": float(ah["rim_prot"] - aa["rim_prot"]),
        "rim_loss_vs_opp_fta_diff": float((lost_rim_h * aa["fta_rate"]) - (lost_rim_a * ah["fta_rate"])),
        "av_spacing_3pt_diff": float(ah["fg3_rate"] - aa["fg3_rate"]),
        "av_reb_battle_diff": float((ah["oreb"] - aa["dreb"]) - (aa["oreb"] - ah["dreb"])),
        "star_creator_lost_diff": float(cr_loss_h - cr_loss_a),
        "lost_bh_vs_stl_diff": float((lost_ast_h * aa["stl"]) - (lost_ast_a * ah["stl"])),
        "star_conc_diff": float(eh["top2_share"] - ea["top2_share"]),
        # Totals / Pace / Volatility sums
        "av_box_pts_sum": float(ah["pts"] + aa["pts"]),
        "av_star_top2_pts_sum": float(ah["top2_pts"] + aa["top2_pts"]),
        "inj_lost_pts_sum": float((eh["pts"] - ah["pts"]) + (ea["pts"] - aa["pts"])),
        "inj_lost_fg3_sum": float(lost_fg3_h + lost_fg3_a),
        "rim_loss_vs_opp_fta_sum": float((lost_rim_h * aa["fta_rate"]) + (lost_rim_a * ah["fta_rate"])),
        "av_foul_fta_collision_sum": float((ah["fta"] * aa["pf"] + aa["fta"] * ah["pf"]) / 100.0),
        "av_reb_chaos_sum": float(
            (ah["oreb"] / max(1.0, aa["dreb"])) + (aa["oreb"] / max(1.0, ah["dreb"])) + 0.05 * lost_dreb_sum
        ),
        "av_tov_stl_pressure_sum": float(
            (lost_ast_h * aa["stl"] + lost_ast_a * ah["stl"])
            + 0.02 * (ah["tov"] * aa["stl"] + aa["tov"] * ah["stl"])
        ),
        "star_conc_sum": float(eh["top2_share"] + ea["top2_share"]),
    }


LINEUP_ARCHETYPE_KEYS: tuple[str, ...] = (
    "av_rim_prot_diff",
    "rim_loss_vs_opp_fta_diff",
    "av_spacing_3pt_diff",
    "av_reb_battle_diff",
    "star_creator_lost_diff",
    "lost_bh_vs_stl_diff",
    "star_conc_diff",
    "av_box_pts_sum",
    "av_star_top2_pts_sum",
    "inj_lost_pts_sum",
    "inj_lost_fg3_sum",
    "rim_loss_vs_opp_fta_sum",
    "av_foul_fta_collision_sum",
    "av_reb_chaos_sum",
    "av_tov_stl_pressure_sum",
    "star_conc_sum",
)
