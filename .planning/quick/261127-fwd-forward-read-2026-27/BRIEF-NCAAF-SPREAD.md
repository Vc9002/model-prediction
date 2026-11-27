# NCAAF spread investigation (shared brief)

Operator (2026-11-27): do four things for NCAAF spread: (A) check whether the 2026 gap to the close is an
early-season problem (weekly breakdown); (B) add the features we could not build for 2026 (play-by-play N1-N6,
CFBD data, returning production/transfer portal, QB status) which needs new data; (C) rebuild margin as the line plus a
correction; (D) maker execution (resting orders, 49% vs 52.75% break-even; fill premise unverified).
Operator has authorised fetching the missing data for (B) and the Polymarket fee/market documentation for (D):
public endpoints already used in phase 1 (ESPN site/core APIs; CFBD official API only if a key already exists in
the project's .env/env vars: never print it, never ask for one; if absent, say CFBD is not available and skip),
paced >=0.6 s/request, a generic User-Agent, cache raw responses under data/research/ncaaf_inv_261127/ (gitignored),
record every source in a SOURCE register (ESPN/Polymarket terms flag: automated extraction; note it). NO orders, no
real-money action, no order-book writes of any kind (D is simulation on archived quotes + public docs only).

Standing: primary test set is the settled 2026 NCAAF games (v7.1 cohort through 2026-11-21 plus fresh games after
as buildable PIT); goal is ACCURACY of predicted margin/results first, then PnL; change nothing served/promoted/
config/calibrator/ledger/buyer state/src. Code in scripts/ncaaf_research/<your_dir>/, outputs in
outputs/ncaaf/<your_dir>/, quick dir .planning/quick/261127-inv-ncaaf-<slug>/. Read first: outputs/ncaaf/
ncaaf_improvement_phase1_261127.md, ncaaf_forward_261127.md, ncaaf_forward_accuracy_261127.md,
ncaaf_forward_pnl_261127.md, ncaaf_challenger_261127.md, and BRIEF.md in this directory (protocol and traps).
Reuse scripts/ncaaf_research/* by import; do not edit them.

Known: v7.1 margin MAE 12.93 vs close 11.87 on 764 settled 2026 games (gap 1.02; prior-season holdout gap 0.43);
served v5.2 13.74; V6 cover shrink fixes calibration only; raw v7.1 spreads lose ~25% at the real ask; served v5
flat spread +7.5% n=102 (noise); 16 structural rules mostly NO-GO; features N1-N6 need 2026 PBP (never extracted),
V4/N7/N9-N11 need 2026 CFBD (not held); ARM B refit made no difference; Polymarket asks only exist for 2026.

Protocol (blocking order): discovery on PRIOR SEASONS only (chronological 60/20/20, thresholds on validation only,
log every idea tried = K) -> pin spec + sha in a NEW addendum committed BEFORE any 2026 outcome read -> outcome-free
coverage + MDE committed -> ONE logged read on the settled 2026 games (own read_log; shuffled-outcome check) vs SERVED
(v5.2/v5 engine as in phase 1) and vs the close, on the same games, accuracy (margin MAE/RMSE/bias, cover Brier,
ML Brier) and PnL (1U flat, first-sighting key, real snapshot ask, fee 0.07*p*(1-p), same rule for served/candidate +
CONTROL with correction neutral; one row per key; verified quotes only; ROI MDE) -> tests with one-read guard that fails
when removed -> doc with the served-vs-candidate table at the top, ideas log, recommendation only. Host memory
pressure: n_jobs=1, <=2 workers (a prior NCAAF job hit MemoryError at 7 workers). Commit by explicit pathspec
(`git add -- <paths>` then `git commit --only ... -- <paths>`), never wholesale. Trailer: Co-Authored-By: Claude
Sonnet 5.5 <noreply@anthropic.com>. Prices as percentages/cents, never American odds. Do not touch outputs/ncaab or
other sessions' dirty files. No code-simplifier/critical-reviewer. Write SUMMARY.md if the harness allows.
