# NCAAB investigation: find ways to improve accuracy and profitability, then test (shared brief)

Operator (2026-11-27): "investigate NCAAB, and find ways and test accuracy and profitability". Standing: the
settled 2026-27 games are the PRIMARY test set ("test on 26-27 settled games"); goal is ACCURACY of predicted
results first (beating the market is not required), then PnL; change nothing served/promoted/config/
calibrator/ledger/buyer state/src; research only under scripts/ncaab_research/<your_dir>/ and outputs/ncaab/<your_dir>/.
Read phase-1 + forward docs first: outputs/ncaab/ncaab_improvement_phase1_261127.md,
ncaab_forward_261127.md, ncaab_forward_accuracy_261127.md, ncaab_forward_pnl_261127.md,
ncaab_challenger_261127.md, and the BRIEF.md in this directory (protocol, traps, provenance rules).
Reuse scripts/ncaab_research/feature_lab_261127 + forward_261127 + challenger_261127 code by import; do not edit them.

Known so far (do not re-derive): served spread v7 / total v6 / moneyline v7m have no market skill; served total v6
over-predicts by ~2.0 pts on 2026-27 (bias -2.01, prior seasons +0.26); spread v7 margin bias -0.85; served cover
and over probabilities are overconfident vs the close (V10 shrink to ~50% fixes Brier, no edge); phase-1 library
features add little beyond the bias fix; J1 not buildable (2026-27 player features/CBBD missing); candidate
total-v6-bc was +0.164 MAE [-0.047, +0.344] on 497 settled games, PnL no different from control; in-season refit adds
almost nothing because 2026-27 is ~500 rows vs 23k-39k prior; v7m moneyline -12.5% net first-sighting.

## Protocol (blocking order)
1. DISCOVERY on PRIOR SEASONS ONLY (walk-forward / chronological 60/20/20, thresholds on validation only; the
   phase-1 holdout is already read: label PROVISIONAL). Explore freely here, log every idea tried (the count is K
   for Holm; state it).
2. PIN the chosen spec(s) + sha in a NEW addendum committed BEFORE any 2026-27 outcome is read by you. Fits frozen on
   <=2025-26 (or the pinned prior window). Family of pinned confirmatory tests K stated; everything else descriptive.
3. Outcome-free coverage + MDE report committed before the join.
4. ONE logged read of settled 2026-27 games (all settled games with a served prediction through the latest settled
   game day you can build PIT; one row per game for accuracy; first-sighting key at the real two-sided ask for PnL;
   fee 0.07*p*(1-p); stale-close filter; spread = ncaab-spread-v7 rows from 2026-11-21 only). Own read_log.jsonl;
   do NOT touch outputs/ncaab/research_261120/read_log.jsonl. Shuffled-outcome plumbing check.
5. Report vs SERVED on the same games: accuracy (margin/total MAE, RMSE, bias, cover/over/ML Brier, log-loss, hit rate,
   calibration bins) AND PnL (1U flat, same bet rule for served and candidate, plus the CONTROL: same bet rule with
   your correction set to neutral, so any PnL gain is attributable), CIs clustered by date, ROI MDE. Labels:
   IMPROVES-ACCURACY / NO-DIFFERENCE / WORSE / INSUFFICIENT-N and, separately, PnL: descriptive only.
6. Tests (including one-read guard that fails when removed), ruff clean, doc outputs/ncaab/<your_dir>/... .md with the
   served-vs-candidate table at the top, then the log of ideas tried, recommendation only, shadow-wiring plan if
   any (no code changes).
7. Host has memory pressure: n_jobs=1, <=2 workers. Other sessions have dirty files: commit by explicit pathspec
   (`git add -- <paths>` then `git commit --only ... -- <paths>`), never `git add .planning` wholesale. Trailer:
   Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>. No pricing in American odds. Write SUMMARY.md in your
   quick dir if the harness allows; otherwise say so. Do not spawn code-simplifier/critical-reviewer.
