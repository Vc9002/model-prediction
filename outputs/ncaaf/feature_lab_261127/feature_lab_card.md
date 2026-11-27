# NCAAF feature lab card (quick-261127-3kq Task 2)

Rule `ncaaf-feature-lab-rule-1`, sha256 `ab1c496a81b95c50a8174b9f418f85bf3db12e296ad3db6cb56d25a35a01f39c`. Status OK. K screen = 71, K_h = 15 (one-sided alpha 0.05/15 on the locked holdout, Holm over 15 reported alongside). Prior seasons only (2016-2025); no current-season game is used anywhere.

## Verdict per cell

| Cell | Verdict | Shortlist |
|---|---|---|
| a_spread | IMPROVES-MODEL-PROVISIONAL | V2, N4, V6 |
| a_total | NO-IMPROVEMENT | V6 |
| a_moneyline | NO-IMPROVEMENT | none passed the screen |
| b_spread | NO-GO | none passed the screen |
| b_total | NO-GO | none passed the screen |

Every IMPROVES-MODEL or GO here is PROVISIONAL: every lined window 2016-2025 has been read before. Confirmation is the never-read 2014-2015 backcast where the inputs exist (the ESPN play-by-play for 2013-2015 is not held, so play-by-play groups cannot be backcast), then a new 2027 forward gate `ncaaf-feature-lab-2027-gate-1`. v7.1's 2027 gate is not edited.

## Locked holdout (one logged read)

| Cell | Candidate | Improvement [95% CI] | Lower bound at 0.05/15 | p | Holm p (15) | Extra | Verdict |
|---|---|---|---|---|---|---|---|
| a_spread | V2 | -0.0028 [-0.0173, 0.0124] | -0.0236 | 0.6591 | 1.0000 | MDE at n 1691: 0.0269 | NO-IMPROVEMENT |
| a_spread | V6 | 0.0086 [0.0035, 0.0144] | 0.0015 | 0.0010 | 0.0150 | MDE at n 1642: 0.0099 | IMPROVES-MODEL-PROVISIONAL |
| a_spread | N4 | 0.0013 [-0.0168, 0.0198] | -0.0246 | 0.4579 | 1.0000 | MDE at n 1691: 0.0332 | NO-IMPROVEMENT |
| a_total | V6 | 0.0051 [0.0001, 0.0102] | -0.0012 | 0.0217 | 0.3044 | MDE at n 1651: 0.0092 | NO-IMPROVEMENT |

No joint model (J1/J2) was shortlisted in a spread or total cell, so no drop-one-group ablation ran.

## K, coverage and multiplicity

- Coverage decisions (pre-pin, null rates only): N8 DROPPED; every other group KEEP.
- Holdout family K_h = 15 is fixed whatever the shortlist size (alpha 0.05/15 one-sided; Holm over 15).

## Honest gap statement (holdout, identical rows)

- Margin MAE: v7.1 12.2441, served v5.2 12.7676, ESPN close 11.8115 (n 1642).
- Total MAE: v7.1 12.8061, v5.2 12.9226, ESPN close 12.5849 (n 1651).
- a_spread V2: candidate MAE 12.2947 vs v7.1 12.2919 on its rows.
- a_spread N4: candidate MAE 12.2906 vs v7.1 12.2919 on its rows.

## Shuffled plumbing

Worst share of candidates with a plain 95% lower bound above 0 under within-date permutation: 0.042 (leak threshold 0.1).

## Caveats

- No v7.1 number in the train or validation windows is out-of-sample: the train window lies inside v7.1's own stage-2 fit window (to 2022-11-11), and the validation window is fit sample up to that date and v7.1's grid selection sample after it. Both favour the v7.1 comparator.
- CFBD values (SP+, polls, priors, coaches, venues) are current-revised, not as-published.
- ESPN lines are closes with no quote timestamp; 2024 onward is a single book.
- Every lined window 2016-2025 has been read before (v6, v7, v7.1, totals sources).
- The EP model behind N6 is fit on train-window plays only and frozen.
- Prices are shown as percent or cents only; the verdict price is 51 cents plus a 1.749-cent taker fee (52.75 cents all-in); the maker reference (49 cents, zero fee) is fill not assured.

## Prior reads charged

v6 residual (NO PICK), v6 market/v6.1/v6.2 (no edge), v7 holdout (PASS vs v5, NO_MARKET_SKILL), v7.1 (NOT_CONFIRMED), totals sources (NOT_WORTH_BUILDING, INSUFFICIENT_DATA), v5.1 prereg.

## Interpretation (added by hand after the single read; computed from predictions only, no further outcome use)

- The only cell verdict above NO-IMPROVEMENT / NO-GO is a_spread V6: a beta calibration of v7.1's P(home cover) at
  the ESPN close, fit on train. It improves holdout cover Brier by 0.0086 [0.0035, 0.0144], one-sided bound at
  0.05/15 = 0.0015, Holm p 0.015 over 15. It is PROVISIONAL.
- What the calibrator does: on the holdout rows it moves v7.1's cover probability from a mean distance of 8.1
  points from 50% to 0.7 points (totals V6: 7.3 to 1.2 points). It is close to a constant 50% at the close.
- So the "improvement" says v7.1's cover and over probabilities at the close carry no usable information beyond
  the close, and pricing them near 50% scores better. It does not improve the margin or total forecast (no MAE
  candidate passed; V2 cap35 and N4 luck passed the validation screen and failed the holdout), and it creates no
  market edge (both target (b) cells NO-GO; nothing passed the (b) validation screen).
- Every new play-by-play group (N1-N7, N9-N12), the ladder walks (V1, V2), V3, V4, V5, V7 and both joint models
  produced no holdout pass. N8 (QB continuity) was dropped before the pin for lack of pre-2022 data.
