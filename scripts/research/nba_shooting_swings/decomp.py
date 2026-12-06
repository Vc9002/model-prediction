"""Variance decomposition of NBA margin and total into prior-skill, shooting luck and pace.

Exact identity per team-game:  pts = 3*fg3m + 2*fg2m + ftm.  With a PRIOR-ONLY expected
make rate p3, p2, pft (point-in-time, from features.py) and the realised attempts,

    pts = E + L3 + L2 + LFT
    E   = 3*fg3a*p3 + 2*fg2a*p2 + fta*pft      expected points given the attempts taken
    L3  = 3*(fg3m - fg3a*p3)                   3P make-rate surprise vs prior skill
    L2  = 2*(fg2m - fg2a*p2)                   2P surprise
    LFT = ftm - fta*pft                        FT surprise

The surprise terms are "unpredicted by prior skill", an UPPER bound on pure luck (they also
hold shot quality, defence on the night, in-season skill change). The binomial floor
sqrt(p(1-p)/n) is the LOWER bound. Variance shares use Cov(component, target)/Var(target),
which sum to one and do not depend on the order of entry.

Run: python scripts/research/nba_shooting_swings/decomp.py [--through val|hold]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import OUT


def load(window: str) -> list[dict]:
    split = json.loads((OUT / "split_tierA.json").read_text())
    with open(OUT / "features.jsonl", encoding="utf-8") as h:
        rows = [json.loads(line) for line in h]
    rows = [r for r in rows if r["date"] >= "2018-10-01" and r["n_h"] >= 10 and r["n_a"] >= 10]
    if window == "trainval":
        return [r for r in rows if r["date"] < split["hold_start"]]
    if window == "hold":
        return [r for r in rows if r["date"] >= split["hold_start"]]
    return rows


def components(rows: list[dict], skill: str = "team") -> dict[str, np.ndarray]:
    """Per game arrays for both sides. skill: 'team' prior or 'league' (constant) prior."""
    out: dict[str, list[float]] = {k: [] for k in ("L3h", "L3a", "L2h", "L2a", "LFh", "LFa", "Eh", "Ea")}
    for r in rows:
        x = r["x_exp"]
        f = r["f"]
        for side in ("h", "a"):
            a = r["act"][side]
            opp = "a" if side == "h" else "h"
            mu3 = x[f"x3_{side}"] - f[f"off3_{side}"] - f[f"def3_{opp}"]
            mu2 = x[f"x2_{side}"] - f[f"off2_{side}"] - f[f"def2_{opp}"]
            muft = x[f"xft_{side}"] - f[f"offft_{side}"] - f[f"defft_{opp}"]
            if skill == "team":
                p3, p2, pft = x[f"x3_{side}"], x[f"x2_{side}"], x[f"xft_{side}"]
            elif skill == "player":
                p3 = mu3 + f[f"pl3_{side}"] + f[f"def3_{opp}"]
                p2, pft = x[f"x2_{side}"], muft + f[f"plft_{side}"]
            else:
                p3, p2, pft = mu3, mu2, muft
            fg2a, fg2m = a["fga"] - a["fg3a"], a["fgm"] - a["fg3m"]
            e = 3 * a["fg3a"] * p3 + 2 * fg2a * p2 + a["fta"] * pft
            out[f"L3{side}"].append(3 * (a["fg3m"] - a["fg3a"] * p3))
            out[f"L2{side}"].append(2 * (fg2m - fg2a * p2))
            out[f"LF{side}"].append(a["ftm"] - a["fta"] * pft)
            out[f"E{side}"].append(e)
    return {k: np.asarray(v) for k, v in out.items()}


def share_table(c: dict[str, np.ndarray], target: np.ndarray, sign: int) -> dict[str, dict[str, float]]:
    """Cov(component, target)/Var(target) for target = home-away (sign=-1) or home+away (+1)."""
    var = float(np.var(target))
    tab = {}
    for name, h, a in (("E volume x skill", "Eh", "Ea"), ("3P surprise", "L3h", "L3a"),
                       ("2P surprise", "L2h", "L2a"), ("FT surprise", "LFh", "LFa")):  # fmt: skip
        comp = c[h] + sign * c[a]
        tab[name] = {
            "sd": float(np.std(comp)),
            "share_of_var": float(np.cov(comp, target, bias=True)[0, 1] / var),
        }
    return tab


def r2(y: np.ndarray, cols: list[np.ndarray]) -> float:
    x = np.column_stack([np.ones(len(y)), *cols])
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    res = y - x @ beta
    return float(1 - res.var() / y.var())


def main() -> None:
    through = sys.argv[sys.argv.index("--through") + 1] if "--through" in sys.argv else "trainval"
    rows = load(through)
    n = len(rows)
    margin = np.array([r["y_margin"] for r in rows], float)
    total = np.array([r["y_total"] for r in rows], float)
    poss = np.array([r["act"]["poss"] for r in rows], float)
    expp = np.array([r["x_exp"]["exp_poss"] for r in rows], float)
    res: dict = {"window": through, "games": n, "dates": [rows[0]["date"], rows[-1]["date"]],
                 "sd_margin": float(margin.std()), "sd_total": float(total.std()),
                 "mean_total": float(total.mean())}  # fmt: skip
    for skill in ("team", "player", "league"):
        c = components(rows, skill)
        res[f"margin_shares_{skill}"] = share_table(c, margin, -1)
        res[f"total_shares_{skill}"] = share_table(c, total, +1)
        lsum = c["L3h"] + c["L2h"] + c["LFh"]
        lsa = c["L3a"] + c["L2a"] + c["LFa"]
        res[f"luck_{skill}"] = {
            "sd_team_game_luck_pts": float(np.std(np.r_[lsum, lsa])),
            "sd_margin_luck_pts": float(np.std(lsum - lsa)),
            "sd_total_luck_pts": float(np.std(lsum + lsa)),
            "r2_margin_on_luck": r2(margin, [lsum - lsa]),
            "r2_total_on_luck": r2(total, [lsum + lsa]),
            "r2_margin_on_luck_components": r2(
                margin, [c["L3h"] - c["L3a"], c["L2h"] - c["L2a"], c["LFh"] - c["LFa"]]
            ),
            "r2_total_on_luck_components": r2(
                total, [c["L3h"] + c["L3a"], c["L2h"] + c["L2a"], c["LFh"] + c["LFa"]]
            ),
        }
        if skill == "team":
            lm, lt = lsum - lsa, lsum + lsa
            res["pace_total"] = {
                "r2_total_on_actual_poss": r2(total, [poss]),
                "r2_total_on_prior_expected_poss": r2(total, [expp]),
                "r2_total_on_luck_then_actual_poss": r2(total, [lt, poss]),
                "r2_total_on_actual_poss_then_luck": r2(total, [poss, lt]),
                "r2_total_on_luck_only": r2(total, [lt]),
                "sd_actual_poss": float(poss.std()),
                "sd_prior_expected_poss": float(expp.std()),
                "corr_actual_vs_prior_poss": float(np.corrcoef(poss, expp)[0, 1]),
            }
            res["pace_margin"] = {"r2_margin_on_luck_and_poss": r2(margin, [lm, poss])}
    # single-game 3P% noise: observed vs binomial floor, and how much prior skill explains
    p_obs, p_exp, att = [], [], []
    p_pl, p_lg = [], []
    for r in rows:
        x, f = r["x_exp"], r["f"]
        for side in ("h", "a"):
            opp = "a" if side == "h" else "h"
            a = r["act"][side]
            if a["fg3a"] < 5:
                continue
            p_obs.append(a["fg3m"] / a["fg3a"])
            p_exp.append(x[f"x3_{side}"])
            mu3 = x[f"x3_{side}"] - f[f"off3_{side}"] - f[f"def3_{opp}"]
            p_pl.append(mu3 + f[f"pl3_{side}"] + f[f"def3_{opp}"])
            p_lg.append(mu3)
            att.append(a["fg3a"])
    p_obs, p_exp, att, p_pl, p_lg = map(np.asarray, (p_obs, p_exp, att, p_pl, p_lg))
    binom_var = float(np.mean(p_exp * (1 - p_exp) / att))
    res["fg3_noise"] = {
        "team_games": len(p_obs),
        "mean_attempts": float(att.mean()),
        "mean_3p_pct": float(p_obs.mean()),
        "sd_observed_3p_pct": float(p_obs.std()),
        "sd_binomial_floor_3p_pct": float(np.sqrt(binom_var)),
        "excess_sd_over_binomial": float(np.sqrt(max(p_obs.var() - binom_var, 0.0))),
        "sd_prior_expected_3p_pct_team": float(p_exp.std()),
        "sd_prior_expected_3p_pct_player": float(p_pl.std()),
        "r2_next_game_3p_on_team_prior": r2(p_obs, [p_exp]),
        "r2_next_game_3p_on_player_prior": r2(p_obs, [p_pl]),
        "r2_next_game_3p_on_team_and_player": r2(p_obs, [p_exp, p_pl]),
        "slope_on_team_prior": float(np.polyfit(p_exp, p_obs, 1)[0]),
        "slope_on_player_prior": float(np.polyfit(p_pl, p_obs, 1)[0]),
        "r2_league_constant": 0.0,
    }
    # points implied by the SPREAD of prior shooting skill (at average attempt volume)
    a3 = np.mean([r["act"][s]["fg3a"] for r in rows for s in ("h", "a")])
    a2 = np.mean([r["act"][s]["fga"] - r["act"][s]["fg3a"] for r in rows for s in ("h", "a")])
    af = np.mean([r["act"][s]["fta"] for r in rows for s in ("h", "a")])
    sk = {"h": [], "a": []}
    for r in rows:
        x, f = r["x_exp"], r["f"]
        for side in ("h", "a"):
            opp = "a" if side == "h" else "h"
            sk[side].append(
                3 * a3 * (f[f"off3_{side}"] + f[f"def3_{opp}"])
                + 2 * a2 * (f[f"off2_{side}"] + f[f"def2_{opp}"])
                + af * (f[f"offft_{side}"] + f[f"defft_{opp}"])
            )
    skh, ska = np.array(sk["h"]), np.array(sk["a"])
    res["skill_spread_points"] = {
        "sd_team_game_pts": float(np.std(np.r_[skh, ska])),
        "sd_margin_pts": float(np.std(skh - ska)),
        "sd_total_pts": float(np.std(skh + ska)),
        "corr_margin_with_realised_margin": float(np.corrcoef(skh - ska, margin)[0, 1]),
        "corr_total_with_realised_total": float(np.corrcoef(skh + ska, total)[0, 1]),
        "var_share_margin": float(np.var(skh - ska) / margin.var()),
        "var_share_total": float(np.var(skh + ska) / total.var()),
    }
    (OUT / f"decomp_{through}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
