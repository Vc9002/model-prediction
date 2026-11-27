# 261127-fwd-ncaaf SUMMARY: forward read of the pinned NCAAF phase-1 rules on settled 2026 games

Date: 2026-11-27. Research only. No served, promoted, config, calibrator, ledger or buyer-state change.
Operator go-ahead (2026-11-27): "NO IM TELLING U TO TEST ON 26-27 SETTLED GAMES". Phase 1 had misread the
earlier message as a ban.

## Result (K=2, Holm; PROVISIONAL because the 2026-11-22 v7.1 holdout read already scored these games)
| Item | n | Estimate | 95% CI | Holm p | Verdict |
|---|---|---|---|---|---|
| F1 frozen V6 cover Brier improvement over raw v7.1 | 737 (47 dates) | +0.0161 | [0.0083, 0.0229] | 0.0005 | CONFIRMED-FORWARD (PROVISIONAL) |
| F2 ARM B (weekly refit) vs ARM A, V6 cover Brier | 737 (12 weeks) | +0.00018 | [-0.00036, 0.00066] | 0.48 | NO-DIFFERENCE |

F1 is calibration, not edge: v7.1's cover probabilities are overconfident against the ESPN close and V6 moves
them 10.8 points toward 50%. At a Polymarket ask plus fee, V6-calibrated v7.1 makes 13-17 bets at about -4%.
ARM B is a partial refit: stage-2 means, total SDs and the V6 calibrator were refit weekly; the margin pmf was
held at ARM A's fit (warm-start ended at its starting point). Pinned before the read.

## Commits
370b8865 (addendum rule, frozen fit, code), 037f1fa2 (coverage/MDE, outcome-free), 34f9a7d9 (amendment A1,
shuffle-check fix), d70f044c (amendment A2, quote-identity precheck), ce9ebe76 (the one logged read),
2771db1f and d4e3b492 (verdict doc and fix-ups; 2771db1f's message has an erratum, the doc carries it).

## Descriptive
- 2026 margin MAE (n 747): v7.1 12.89, v5.2 13.68, close 11.87. v7.1 beats v5.2 by 0.79 [0.21, 1.36] but trails
  the close by 1.02 [0.60, 1.38], more than double the phase-1 holdout gap (0.43). Totals 12.90 / 12.88 / 12.25.
- 16 structural rules on 2026: 9 NO-GO, 4 INSUFFICIENT-N, 3 DATA-GAP (no 2026 CFBD games file); iid ROI MDE
  18.6-38.1 points, so NO-GO means no large effect.
- Served baseline (asks from snapshots): v5 Flat spreads +7.5% (n 102, 8 dates), totals -11.4% (n 104).
  Raw v7.1 at the served ask loses about 25-30% (4 week clusters).
- Quote identity: 25 served rows priced on another game's quote (v3, 10-24 slate) and 4 on the other team's
  contract (NM State 10-21; Arizona at Kansas State 11-21): the bugs already in docs/DEBUG.md 2026-11-22, fixed.

## Deviations and disclosures
Cohort ends 2026-11-21 (v7.1 predictions stop); ESPN closes exist through 11-15 (747 of 764 games); no new
scraping. A guard-removal test run loaded the real 2026 finals into the test process (nothing printed or
scored; test now redirected). Commit trailer is Opus 5.5, not Sonnet 5.5. task-observer not invoked.

## Verification
42 research tests pass; removing the opt-in token and removing the ARM B cutoff each fail their test;
phase-1 verify-pin x3 pass; forward addendum, A1, A2 verify; shuffled-outcome check 0 of 10; ruff clean.
