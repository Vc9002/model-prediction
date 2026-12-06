# T4 executor notes (quick 261127-2zu, Task 4 only; UNCOMMITTED by instruction)

Started 2026-11-27T10:09Z (HEAD 6737aa98, branch refactor/cleanup-2026-11-11). Operator asleep.

## Precondition (read-only checks)

- Task 2 result commit 5f7bd9b1 and Task 3 result commits 5aa02aaa / 2a4ea58a exist (git log).
- holdout.json rule_sha256 58833750... = rule_feature_lab_261127.sha256 stamp. pm_gap_card.json rule_sha256
  b7946dc8... = rule_pm_gap_261127.sha256 stamp. read_log.jsonl has exactly one holdout line (09:55:49Z).
- No outcome read, no analysis rerun, no DB opened. Only the result JSON/MD files were read.

## Decisions

1. Holm m = 21: 12 scored holdout tests + 3 empty b:total slots at p = 1 (the card's own K15 convention;
   reproducing the card's holm_p_kh for all 12 scored tests confirmed the convention) + 6 Stream A rules
   (pinned p_one_sided = 1.000 each). p = each candidate's PRIMARY metric p_one_sided as pinned. Only arithmetic:
   the Holm step-down.
2. Two Holm-vs-verdict disagreements stated, not resolved: a:spread:J2 Holm 0.0315 (< 0.05) but pinned verdict
   "no" (rule tests J2 at 0.05/45 with the union prior K; Holm m=21 carries no prior K). a:total:N3 Holm 0.115 on
   its primary MAE p, but a pinned PASS via over Brier (p 2/4001). Pinned verdicts govern.
3. Gap to the line: holdout numbers only. J1 RMSE 11.453 -> 11.353 (pinned rmse_base / rmse_cand). Close-line
   RMSE 11.162 = sqrt(124.59), my own arithmetic on the pinned b:spread mse_baseline (same n 7,407; identical row
   set not shown). 11.13 from the plan is a different window: not used. No holdout line MSE pinned for totals.
4. Verdict labels mapped to the dispatch set; execution / coherence have no verdict tests: execution mapped to
   INSUFFICIENT-N (card: UNVERIFIED / UNRESOLVABLE AT THIS CADENCE), coherence to NO-GO (0 executable
   arbitrages); stated as a mapping.
5. Next step: plan branch 1 (target (a) improved, provisionally). Single step = shadow-only forward log of V10
   probabilities beside served, with an explicit precondition: live calibrators
   data/calibration/models/ncaab-spread-v7.spread_calibrator.json and ncaab-total-v6.total_calibrator.json exist
   (ls only); whether the lab's served probability (t8/normal CDF of the exported mu/scale) sits before or after an
   equivalent live shrink is UNVERIFIED. Not investigated (no src read).
6. Exactly seven ## headers; everything else under ###.
7. T3 scratch-probe disclosure carried from the dispatch (T3 executor report); not in T3-NOTES.md.
8. Commit trailer: dispatch's Sonnet line, exactly (harness reminder said Opus 5.5; dispatch wins).

## Commits

- 22eebb10 synthesis + SUMMARY (2 files). 9b79ffd0 fix-up after advisor review (same 2 files): Holm result now says
  four below 0.05; scratch-probe disclosure sourced to dispatch only, auto-buyer parsing to pm_gap_card Seal note;
  1m8 2026 holdout spent by this read (plan dates); dropped unpinned "Brier near 0.25"; BPI attributed to dispatch,
  Torvik keeps the register's "strongest external-rating candidate"; "repo copies" of calibrators; SUMMARY actuals.
- Plan verify printed ok both times. STATE.md / ROADMAP.md not touched (orchestrator).
