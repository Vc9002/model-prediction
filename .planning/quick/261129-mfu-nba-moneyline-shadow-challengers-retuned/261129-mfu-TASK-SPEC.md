# Quick task 261129-mfu: NBA moneyline shadow challengers

Operator request (2026-11-29, in-session): build BOTH (1) the retuned log-odds Elo as a shadow challenger and (2) a narrow top-band recalibration of v5 as a separate shadow challenger. "do both here".

## Task text (verbatim from the /gsd-quick invocation)

Build two SHADOW challengers for the NBA moneyline market (champion nba-elo-trend-lr-v5 keeps serving; nothing is promoted and no champions: route changes). Evidence: docs/research/nba-moneyline-accuracy-2026-11-29.md, scripts/research/nba_moneyline_accuracy/ (common.py, features.py, build_rows.py, study.py), tests/research/test_nba_moneyline_accuracy.py, results in E:\model-prediction-runtime\research\nba_moneyline_accuracy\ (frozen.json holds the tuned C1_TUNED settings). These research files are uncommitted; commit them first as the base (stage by explicit path only).

(1) Challenger A: Elo on log-odds scale with the retuned settings (research candidates C1_TUNED, default-settings C0_ELO as the fallback reference): holdout Brier -0.0024 [-0.0043,-0.0006] and log loss -0.0081 vs v5 on 752 holdout games, validation same sign; it did NOT pass a ten-test multiple-comparison correction except log loss (Holm p 0.018), and the tuned settings sit on the edge of the tuning grid, so first widen the grid on validation only and re-check before freezing.

(2) Challenger B: v5 unchanged plus a narrow recalibration of the top probability band only (favourites rated 80%+ won 91% on 166 games vs ~predicted lower, every season; the middle is well calibrated and a full Platt recalibration made things worse, +0.0011), fit on train, thresholds on validation only, evaluate on the locked holdout once, with a bootstrap CI on Brier/log-loss difference vs v5; the research found served probability equals the raw regression on all 109 settled Flat rows (live calibrator not applied there), so first confirm how served probabilities are produced for NBA moneyline and place the recalibration where it will actually take effect for the challenger only.

Register each as a challenger via the existing mechanism (config/production.yaml schema v3 challengers route / production_registry), no champion change, no model_promotion command, no auto_buyer_state.json edits. config/production.yaml and src/model_prediction/portfolio/auto_executor.py contain OTHER sessions' uncommitted hunks: never reset/stash/reformat them; stage only your own hunks by blob (git apply --cached of a patch), and verify the commit in a detached worktree.

Keep train/serve parity: any new feature or transform must be mirrored in validation.py and learned_forward.py behind its own feature-name constant, inert until an artifact lists it; do not alter tests/test_validation.py::test_train_serve_parity_for_v9_features or existing serving behaviour; stable-seed pins untouched. Point-in-time correctness is binding (observed_at_utc <= decision time; fail closed with NO_CALL_* reason codes). Judge only on accuracy (winner-correct, Brier, log loss, calibration) on all settled games, never profit or beating the market.

Tests: micro-targeted only (pytest <file> -o addopts='' -q with MODEL_PREDICTION_* unset; research tests via pytest tests/research/test_nba_moneyline_accuracy.py -o addopts='' -q), plus tests/test_production_registry.py entry-count pins updated if entries are added (registry pins 99 entries / 59 available / 40 disabled as of 2026-11-23; recheck current counts), ruff check on touched files. Add a regression test for each challenger that proves it catches the bug (revert, fail, restore). Write the result into docs/research/nba-moneyline-accuracy-2026-11-29.md as an addendum plus a quick record under .planning/quick/.

Final report: what was built, holdout deltas with CIs, whether the challengers actually run in shadow (show a real forecast row for each from a manual `python -m model_prediction forecast --sport nba` style run or the production canary, not a synthetic fixture), commit hashes, and anything unverified.

## Orchestrator notes

- Execution is SEQUENTIAL on the shared main checkout (no worktree isolation): the research files and other sessions' work are uncommitted, and a worktree agent would see only committed history (root CLAUDE.md, "Working with subagents").
- The shared tree has many other sessions' uncommitted changes (data/calibration/*.json, config/production.yaml, auto_executor.py, CLAUDE.md files). Never touch them. Stage by explicit path; for config/production.yaml stage only your own hunk through a patch applied with `git apply --cached`.
- Root CLAUDE.md binds: accuracy not market-beating; point-in-time; promotion is a governed one-command decision (do NOT run it); no whole-suite pytest; no American odds in anything written.
- Commit trailer for commits: `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>`.
