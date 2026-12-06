"""Print the markdown tables used in docs/research/nba-shooting-swings-<date>.md from the saved
result files (decomp_*.json, val_results.json, holdout_results.json, flip_*.json)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import OUT


def load(name: str) -> dict:
    return json.loads((OUT / name).read_text())


def decomposition() -> None:
    print("### decomposition")
    for window in ("trainval", "hold"):
        d = load(f"decomp_{window}.json")
        print(
            f"\n{window}: {d['games']} games {d['dates'][0]}..{d['dates'][1]}, SD margin {d['sd_margin']:.2f}, SD total {d['sd_total']:.2f}"
        )
        print("| target | component | SD (pts) | share of variance |\n|---|---|---|---|")
        for t in ("margin", "total"):
            for k, v in d[f"{t}_shares_team"].items():
                print(f"| {t} | {k} | {v['sd']:.2f} | {v['share_of_var']:.1%} |")
        lk, lg = d["luck_team"], d["luck_league"]
        print(
            f"R2 margin on shooting surprise: team prior {lk['r2_margin_on_luck']:.1%}, league-constant prior {lg['r2_margin_on_luck']:.1%}"
        )
        print(
            f"R2 total on shooting surprise: team prior {lk['r2_total_on_luck']:.1%}, league-constant prior {lg['r2_total_on_luck']:.1%}"
        )
        p = d["pace_total"]
        print(
            f"total on actual possessions {p['r2_total_on_actual_poss']:.1%}; on prior-expected possessions "
            f"{p['r2_total_on_prior_expected_poss']:.1%}; luck + possessions {p['r2_total_on_luck_then_actual_poss']:.1%}"
        )
        n = d["fg3_noise"]
        print(
            f"3P%: team-games {n['team_games']}, attempts {n['mean_attempts']:.1f}, SD observed {n['sd_observed_3p_pct']:.4f}, "
            f"binomial floor {n['sd_binomial_floor_3p_pct']:.4f}, excess {n['excess_sd_over_binomial']:.4f}; "
            f"R2 next-game 3P% on prior: team {n['r2_next_game_3p_on_team_prior']:.2%}, player {n['r2_next_game_3p_on_player_prior']:.2%}"
        )
        s = d["skill_spread_points"]
        print(
            f"skill spread: SD margin {s['sd_margin_pts']:.2f} pts ({s['var_share_margin']:.1%} of var), "
            f"SD total {s['sd_total_pts']:.2f} pts ({s['var_share_total']:.1%})"
        )


def models(fname: str, label: str) -> None:
    res = load(fname)
    print(f"\n### {label}")
    for key, r in res.items():
        m = r["models"]
        ref = r["reference"]
        print(f"\n{key}: n={r['n_test']}, ref={ref}")
        is_margin = r["target"] == "margin"
        head = "| model | MAE | bias | " + (
            "winner-correct | Brier | logloss | cal slope | ECE | " if is_margin else "RMSE | cal slope | "
        )
        print(head + "dMAE vs ref [95% CI] |")
        print("|" + "---|" * (head.count("|") + 0))
        for name, e in m.items():
            x = e["metrics"]
            d = e.get("delta_vs_ref", {}).get("abs")
            ds = f"{d['delta']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]" if d else ""
            if is_margin:
                mid = f"{x['winner_correct']:.3f} | {x['brier']:.4f} | {x['logloss']:.4f} | {x['cal_slope']:.2f} | {x['ece']:.3f}"
            else:
                mid = f"{x['rmse']:.2f} | {x['cal_slope_y_on_pred']:.2f}"
            print(f"| {name} | {x['mae']:.3f} | {x['bias']:+.2f} | {mid} | {ds} |")
        if is_margin:
            print("paired deltas (candidate minus ref):")
            for name in ("ridge_all", "hgb_all"):
                if name in m and "delta_vs_ref" in m[name]:
                    dd = m[name]["delta_vs_ref"]
                    print(
                        f"  {name}: winner-correct {dd['wc']['delta']:+.3f} [{dd['wc']['lo']:+.3f}, {dd['wc']['hi']:+.3f}], "
                        f"Brier {dd['brier']['delta']:+.4f} [{dd['brier']['lo']:+.4f}, {dd['brier']['hi']:+.4f}]"
                    )
        if "placebo" in r:
            print(
                "placebo:", {k: round(v, 4) if isinstance(v, float) else v for k, v in r["placebo"].items()}
            )
        if "recalibration" in r:
            print("recalibration", r["recalibration"])
        print("frozen" if "frozen" in r else "", r.get("frozen", ""))


def flips() -> None:
    print("\n### flips")
    for w in ("val", "hold"):
        d = load(f"flip_{w}.json")
        for k in ("A_margin", "A_total", "B_margin", "B_total"):
            v = d[k]
            parts = []
            for t, nm in (
                ("resid_on_decision_minutes", "decision"),
                ("resid_on_late_flip", "late flip"),
                ("resid_on_hindsight_surprise", "hindsight"),
            ):
                e = v[t]
                parts.append(
                    f"{nm}: {e['coef'][0]:+.3f} [{e['lo'][0]:+.3f}, {e['hi'][0]:+.3f}] R2 {e['r2']:.2%}"
                )
            print(f"{w} {k} n={v['n']}: " + "; ".join(parts))
    print(json.dumps(load("flip_runtime.json"), indent=1))


if __name__ == "__main__":
    decomposition()
    models("val_results.json", "validation")
    if (OUT / "holdout_results.json").exists():
        models("holdout_results.json", "holdout")
    flips()
