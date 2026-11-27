---
phase: quick-261127-2zu
plan: 1
subsystem: ncaab-research
tags: [ncaab, feature-lab, polymarket, calibration, research-only, shadow-first]
status: complete
requires:
  - 261126-uwm step-0 first-sighting baseline
  - protocol 261120 seal (season 2026-27)
provides:
  - outcome-free PIT feature library (39,346 games) and pinned feature-lab rule (amendment A1, sha 58833750c854...)
  - one-shot holdout card for targets (a) and (b)
  - Polymarket ask vs ESPN fair gap card with execution and coherence appendix
  - phase 1 synthesis and verdict (outputs/ncaab/ncaab_improvement_phase1_261127.md)
affects:
  - nothing served: no src/, config/, calibrator, auto_buyer_state.json, ledger or runtime-root write; no promotion
tech-stack:
  added: []
  patterns: [pre-registered rule with sha256 stamp, day-clustered bootstrap, Bonferroni K_h plus prior-K charging, Holm m=21 in synthesis]
key-files:
  created:
    - outputs/ncaab/ncaab_improvement_phase1_261127.md
    - .planning/quick/261127-2zu-ncaab-model-improvement-phase-1-consensu/261127-2zu-SUMMARY.md
  modified: []
decisions:
  - "Stream B ran under amended rule A1 (sha 58833750...; target (a) baseline = served + train mean residual); post-hoc for train/validation, clean for the single holdout read"
  - "Verdicts: a:spread and a:total IMPROVES-MODEL-PROVISIONAL (V10 calibration; J1 small spread margin gain); a:moneyline NO-IMPROVEMENT; all target (b) and all Stream A NO-GO"
  - "Holm m=21 over pinned primary p: four below 0.05; J1 spread, V10 spread, V10 total (0.0052) are pinned passes; J2 spread 0.0315 keeps its pinned 'no' (prior-K charge governs); N3 is a pinned PASS via over Brier only, Holm 0.115 on its primary p"
  - "Next step: shadow-only forward log of V10 beside served probabilities, after a read-only check that the live v7 spread / v6 total calibrators do not already apply an equivalent shrink"
metrics:
  duration: "about 20 min (Task 4)"
  completed: 2026-11-27
actuals:
  tasks: 4
  commits: 16   # counted from `git log --grep quick-261127-2zu` (plan, T1-T4 incl. notes and the T4 fix-up); rev-list is unusable because other sessions' commits interleave on this branch
  tokens: not measured  # no chars/4 count taken over the realized diff
plan_head_before: not recorded  # no gsd-plan-head-before-*2zu* ledger exists in the git dir
plan_head_after: see the T4 fix-up commit (a SUMMARY cannot carry its own hash)
---

# Quick 261127-2zu Plan 1: NCAAB model improvement phase 1 Summary

Nothing beat the ESPN close or the Polymarket price. Two provisional model gains remain: beta calibration (V10) of the
served cover and over probabilities, and a small joint-ridge (J1) spread margin gain. No serving change is made or
recommended.

## Commits

| Task | Commit(s) | What |
|---|---|---|
| plan | 6a60daf7 | plan |
| 1 (B library + pin) | 6e280bb0, a588382c, a1be8c98 (+ notes 82b267ed, 6b950e59) | inventory, source register, outcome-free library, pinned rule, pre-outcome amendment |
| 2 (B evaluation) | fdcdbeb4, 5b4c2758 (LEAK_SUSPECT stop), 83ae2e69 (amendment A1), 14c645d2, 5f7bd9b1 | evaluator, plumbing, screen, one-shot holdout, card |
| 3 (A price gap) | a5258d62, 5aa02aaa, 2a4ea58a | pinned gap rule, ESPN 2026-27 line extension (outcome-free), card |
| 4 (synthesis) | 22eebb10 (`docs(ncaab-research): phase 1 synthesis and verdict (quick-261127-2zu T4)`), plus one fix-up commit | synthesis + this SUMMARY |

Each Task 4 commit holds exactly two files: `outputs/ncaab/ncaab_improvement_phase1_261127.md` and this SUMMARY.
The fix-up corrects wording in the synthesis: the Holm result now counts four tests below 0.05; the disclosure
sourcing; the 1m8 holdout wording; the Brier-scale claim was dropped; the BPI-vs-Torvik attribution; and "repo copies"
of the calibrators.

## Verdicts (from the synthesis)

| Cell | Verdict |
|---|---|
| B a:spread | IMPROVES-MODEL-PROVISIONAL (V10 cover Brier +0.0071 [0.0047, 0.0096]; J1 MAE +0.066 [0.030, 0.101], adj LB +0.013) |
| B a:total | IMPROVES-MODEL-PROVISIONAL (V10 over Brier +0.0072 [0.0051, 0.0092]; N3 not counted) |
| B a:moneyline | NO-IMPROVEMENT |
| B b:spread | NO-GO (J1 59.0% on 210 bets, taker ROI +11.9% [-0.8%, +24.0%], ROI adj LB -9.7%) |
| B b:total | NO-GO (nothing shortlisted) |
| A spread / total / moneyline | NO-GO (CLV after fee negative on every rule; Bonferroni LB -2.01c to -3.38c) |
| A execution | INSUFFICIENT-N (mapping of UNVERIFIED maker fee / UNRESOLVABLE fill cadence) |
| A coherence | NO-GO (mapping: 0 executable arbitrages after fees) |

## Verification

Plan verify command (`.venv/Scripts/python -c "...seven headers...SUMMARY exists..."`): see the run output below.

```
ok
```

## Deviations from Plan

- Holm uses each test's pinned primary-metric p; the three empty b:total slots enter at p = 1 (the card's own K15
  convention, reproduced exactly). Two Holm-vs-pinned-verdict disagreements (J2 spread, N3 total) are stated and not
  resolved; the pinned verdicts govern.
- The plan's reference close-line RMSE 11.13 is from a different window and was not used. The holdout close-line
  RMSE 11.162 is my square root of the pinned b:spread `mse_baseline` 124.59 (labelled in the document).
- Execution and coherence have no verdict tests; the dispatch's verdict labels are applied to them as a stated mapping.
- The Task 3 scratch-probe disclosure (2026-27 ESPN winner flags of one played game printed) comes only from the
  Task 3 executor's report via the dispatch, not from a committed card. The auto-buyer row parsing is recorded in
  `pm_gap_card.md`'s Seal note.

## Auth gates

None.

## Known Stubs

None.

## Could not verify

- Whether the live `ncaab-spread-v7.spread_calibrator.json` / `ncaab-total-v6.total_calibrator.json` calibrators already
  shrink cover/over probabilities the way V10 does (precondition of the next step; not investigated).
- Applicability of the Polymarket "70% API taker rebate through Dec 31" banner to our orders.
- Whether ESPN's APIs are governed by the Disney Terms of Use clause (x).
- Which calibrator copy serving reads (repo `data/calibration/models/` was listed, the runtime root was not).
- Whether the J1 RMSE rows and the b:spread close-line MSE rows are the identical set (same n, 7,407).
- The scratch-probe disclosure, which has no committed source.

## Self-Check

- outputs/ncaab/ncaab_improvement_phase1_261127.md: FOUND (seven required headers present per the verify run).
- Result inputs: holdout.json rule sha = stamp 58833750...; pm_gap_card.json rule sha = stamp b7946dc8...; one
  holdout read_log line.

## Self-Check: PASSED
