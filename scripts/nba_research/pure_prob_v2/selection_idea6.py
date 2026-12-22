"""Idea 6, after the verdict and for information only: the selection loss at every weight.

  python -m scripts.nba_research.pure_prob_v2.selection_idea6

Each fold sees only the seasons before its target, so no target season is forecast with the discount on.
It also checks that the weights reach the filter's inputs. It cannot change the verdict.
"""

from __future__ import annotations

import json
import sys

import numpy as np

from scripts.nba_research.pure_prob_v2 import common
from scripts.nba_research.pure_prob_v2 import garbage as g


def main() -> None:
    out = common.OUT / "selection_idea6.json"
    if out.exists():
        raise SystemExit(f"{out} exists")
    sys.dont_write_bytecode = True
    with common.writes_only_under(g.CACHE_DIR, common.OUT):
        locked = common.load_locked()
        splits, counts = g.read_all(g.games_of(locked.frame))
        g.require_coverage(counts)
        folds = {}
        for target in g.fit.CHOOSE_SEASONS:
            before = (locked.frame["season"] < target).to_numpy()
            frame, d = locked.frame[before], locked.d[before]
            assert int(frame["season"].max()) < target
            systems = {}
            for name in g.md.system_names(locked.candidate):
                common.guard()
                system = g.fit._system(name, locked.columns)
                settings = locked.settings[target][name]
                real = g.ce.score_matrix(system, frame)
                parts = {w: g.walk(name, settings, frame, d, locked.columns, splits, w) for w in g.WEIGHTS}
                losses = {w: g.loss(system, settings, frame, d, parts[w]) for w in g.WEIGHTS}

                # Control: the discounted path with nothing discounted must equal v1's own walk.
                mean, variance, _ = g.ce.run_filter(
                    system,
                    [settings],
                    g.ce.build_rows(system, d, frame, {}),
                    frame,
                    d["usable"].to_numpy(),
                    g.learning_scores(system, frame, splits, 1.0),
                )
                control = max(
                    float(np.nanmax(np.abs(mean[0] - parts[1.0]["mean"]))),
                    float(np.nanmax(np.abs(variance[0] - parts[1.0]["variance"]))),
                )

                learned = g.learning_scores(system, frame, splits, 0.0)
                gap = np.where(np.isfinite(real), np.abs(learned - real), 0.0)
                changed = (gap > 1e-9).any(axis=1)
                points = np.array(
                    [
                        np.abs(np.subtract(splits[e].reading(0.0), (h, a)))
                        for e, h, a in zip(
                            frame["event_id"].astype(str),
                            frame["home_score"],
                            frame["away_score"],
                            strict=True,
                        )
                        if e in splits
                    ]
                )
                best_other = min((w for w in g.WEIGHTS if w != 1.0), key=losses.__getitem__)
                ordered = sorted(losses.values())
                systems[name] = {
                    "loss": {str(w): losses[w] for w in g.WEIGHTS},
                    "best_other_weight": best_other,
                    "best_other_minus_off": losses[best_other] - losses[1.0],
                    "any_tie": bool(np.min(np.diff(ordered)) <= 1e-9),
                    "chosen": g.choose_weight(name, settings, frame, d, target, locked.columns, splits),
                    "markets": list(system.markets),
                    "games_before_target": len(frame),
                    "games_with_learned_scores_changed_at_0": int(changed.sum()),
                    "mean_absolute_change_in_filter_units": [float(v) for v in gap[changed].mean(axis=0)],
                    "games_with_decided_time": len(points),
                    "mean_absolute_change_in_points_home_away": [float(v) for v in points.mean(axis=0)],
                    "largest_change_in_forecast_mean_off_to_0": [
                        float(v) for v in np.nanmax(np.abs(parts[0.0]["mean"] - parts[1.0]["mean"]), axis=0)
                    ],
                    "control_path_at_1_minus_v1_walk": control,
                }
            folds[str(target)] = systems
        record = {
            "note": "made after the verdict (idea 6 not adopted); for information only",
            "seasons": "each fold uses only seasons before its target",
            "loss": "garbage.loss: one-day-ahead Gaussian loss against final scores, lower is better",
            "folds": folds,
            "sha256": common.v2_hashes(),
        }
        text = json.dumps(record, indent=1)
        out.write_text(text + "\n", encoding="utf-8")
        print(json.dumps(folds, indent=1))


if __name__ == "__main__":
    main()
