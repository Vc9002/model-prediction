# NCAAB feature lab card (quick 261127-2zu, Task 2)

Rule `ncaab-feature-lab-rule-1` sha256 `58833750c854d0de6f119c406e231c2bcf945ec1479431bfa9d1469cc4a3c615` (amended rule, commit 83ae2e69; supersedes `f03973e4968c...`). Research only; no serving change, no promotion. Prices in cents or percent only.

## Verdicts

| target | market | verdict |
|---|---|---|
| a | moneyline | NO-IMPROVEMENT |
| a | spread | IMPROVES-MODEL |
| a | total | IMPROVES-MODEL |
| b | spread | NO-GO |
| b | total | NO-GO |

Target (a) = our served number (v7 spread, v6/v7-export total, v7m moneyline) moved toward the outcome. Under the amended rule every target (a) delta is against a BIAS-CORRECTED served baseline: served + the train-window mean residual on the candidate's own train rows (the same intercept the candidate fits), for MAE, RMSE, cover / over Brier and moneyline Brier alike. Deltas against the raw served number are descriptive only. Any IMPROVES-MODEL is PROVISIONAL like any GO.
Target (b) = an edge against the ESPN closing line at the pinned taker price (52.749c all-in: 51.0c median ask + taker fee).
Any GO is PROVISIONAL: the holdout (from 2025-02-09) lies inside 2024-25 / 2025-26, windows earlier grids read. Confirmation needs the sealed 2026-27 forward check, not before 2027-04-15 without an operator go-ahead.

## Multiplicity

- Screen: 97 validation tests (shortlist only, Holm p reported, no verdict).
- Holdout: K_h = 15 fixed Bonferroni denominator, one-sided alpha 0.05/15; ALREADY-TESTED families and the joint models use 0.05/(15 + prior K): joint K 30 spread, 29 total, 14 moneyline.
- Prior reads charged: 1m8 ncaab-residual-rule-1 (K 9 per market); protocol 261120 (K 21 spread / 20 total / 14 moneyline).
- Bootstrap: day-clustered, 4000 resamples, seed 17. The adjusted bound rests on about 13 (0.05/15) down to about 4 (0.05/45) tail draws.

## Rule amendment (POST-HOC for train and validation; clean for the holdout)

The first plumbing run under rule `f03973e4968c...` (commit fdcdbeb4) stopped at LEAK_SUSPECT: share of candidates with plain 95% LB > 0 per seed 1: 24.7%, 2: 21.6%, 3: 24.7%, 4: 26.8%, 5: 24.7% (stop above 10%). The a:total cell had 22, 21, 22, 21, 21 of 24 per seed; every other cell together 12 of 365 candidate-seeds.
Diagnosis: a baseline-intercept asymmetry on the total cell, not feature leakage. Each target (a) candidate is a ridge with an intercept (the train mean residual) while the baseline was the raw served number; the within-date shuffle keeps the residual mean, so a served-total bias survives it. Train mean residual of served totals -1.79 points; the intercept-only reference improved validation MAE by 0.101 [0.060, 0.144] points (seed 1, shuffled); 0 of 23 ridge candidates had an excess over intercept-only with a plain 95% LB above 0. This was seen on shuffled data and the train / validation windows only, never on the holdout.
Amendment (operator option 1): the target (a) baseline is served + the train-window mean residual, the same train-only intercept the candidates get, for the spread, total and moneyline cells. K and every prior-read charge are unchanged. This amendment is POST-HOC with respect to the train and validation windows: their outcomes were joined under the superseded sha and the amendment was motivated by what that run showed. It is clean for the locked holdout: no holdout outcome was loaded and no read_log.jsonl line exists under the superseded sha, so the holdout read below is the first and only one.

## Shuffled plumbing (amended rule)

Verdict: **NO_LEAK**. Residual targets permuted within game date, seeds [1, 2, 3, 4, 5]; share of candidates with plain 95% LB > 0 per seed: 1: 0.021, 2: 0.021, 3: 0.021, 4: 0.072, 5: 0.052 (stop above 0.10).

| cell | tests | LB > 0 per seed |
|---|---|---|
| a:moneyline | 1 | 0, 0, 0, 0, 0 |
| a:spread | 25 | 1, 1, 1, 1, 4 |
| a:total | 24 | 0, 1, 0, 1, 0 |
| b:spread | 24 | 0, 0, 1, 5, 1 |
| b:total | 23 | 1, 0, 0, 0, 0 |

## Validation shortlist

| id | cell | grid | alpha | threshold | rank value |
|---|---|---|---|---|---|
| a:moneyline:J1@spread-fit | a:moneyline | single | 10.0 | None | 0.0024 |
| a:moneyline:J2@spread-fit | a:moneyline | single | None | None | 0.0019 |
| a:moneyline:N7@spread-fit | a:moneyline | single | 1000.0 | None | 0.0005 |
| a:spread:V10 | a:spread | beta | None | None | 8.5048 |
| a:spread:J1 | a:spread | single | 10.0 | None | 4.1974 |
| a:spread:J2 | a:spread | single | None | None | 3.9699 |
| a:total:V10 | a:total | beta | None | None | 7.0993 |
| a:total:N4 | a:total | single | 1000.0 | None | 3.4598 |
| a:total:N3 | a:total | single | 1.0 | None | 2.5780 |
| b:spread:J1 | b:spread | single | 1000.0 | 2.0 | 0.4597 |
| b:spread:N1 | b:spread | single | 1.0 | 0.5 | 0.2975 |
| b:spread:V5 | b:spread | k50 | 1.0 | 0.5 | 0.1608 |

## One-shot holdout results

| id | n | primary | point [95% CI] | adj LB | alpha | p | Bonferroni p | Holm p (K 15) |
|---|---|---|---|---|---|---|---|---|
| a:moneyline:J1@spread-fit | 7407 | ml_brier | 0.0015 [0.0003, 0.0027] | -0.0003 | 0.00172 | 0.0070 | 0.2029 | 0.0742 |
| a:moneyline:J2@spread-fit | 7407 | ml_brier | 0.0010 [0.0002, 0.0018] | -0.0003 | 0.00172 | 0.0100 | 0.2899 | 0.0900 |
| a:moneyline:N7@spread-fit | 7407 | ml_brier | 0.0003 [-0.0001, 0.0007] | -0.0003 | 0.00172 | 0.0532 | 1.0000 | 0.4259 |
| a:spread:V10 | 7407 | cover_brier | 0.0071 [0.0047, 0.0096] | 0.0035 | 0.00139 | 0.0002 | 0.0090 | 0.0037 |
| a:spread:J1 | 7407 | mae | 0.0661 [0.0297, 0.1008] | 0.0133 | 0.00111 | 0.0002 | 0.0112 | 0.0037 |
| a:spread:J2 | 7407 | mae | 0.0426 [0.0154, 0.0682] | -0.0005 | 0.00111 | 0.0017 | 0.0787 | 0.0210 |
| a:total:V10 | 7412 | over_brier | 0.0072 [0.0051, 0.0092] | 0.0041 | 0.00143 | 0.0002 | 0.0087 | 0.0037 |
| a:total:N4 | 7412 | mae | 0.0232 [-0.0135, 0.0610] | -0.0288 | 0.00333 | 0.1032 | 1.0000 | 0.6928 |
| a:total:N3 | 7412 | mae | 0.0350 [0.0078, 0.0639] | -0.0017 | 0.00333 | 0.0067 | 0.1012 | 0.0742 |
| b:spread:J1 | 7407 | mse_delta | 0.0914 [-0.3368, 0.4942] | -0.5418 | 0.00111 | 0.3359 | 1.0000 | 1.0000 |
| b:spread:N1 | 7407 | mse_delta | 0.1110 [-0.0551, 0.2757] | -0.1143 | 0.00333 | 0.0990 | 1.0000 | 0.6928 |
| b:spread:V5 | 7407 | mse_delta | -0.1768 [-0.3316, -0.0177] | -0.3904 | 0.00333 | 0.9865 | 1.0000 | 1.0000 |

Per-candidate holdout verdicts (a pass needs the K-adjusted LB of a verdict metric above 0; the raw-served column is descriptive and carries no verdict):

| id | pass | verdict metrics: K-adjusted LB | raw-served plain 95% CI of the passing metrics |
|---|---|---|---|
| a:moneyline:J1@spread-fit | no | ml_brier -0.0003 | n/a |
| a:moneyline:J2@spread-fit | no | ml_brier -0.0003 | n/a |
| a:moneyline:N7@spread-fit | no | ml_brier -0.0003 | n/a |
| a:spread:J1 | PASS | cover_brier 0.0007; mae 0.0133 | cover_brier 0.0026 [0.0013, 0.0039]; mae 0.0661 [0.0300, 0.1009] |
| a:spread:J2 | no | cover_brier -0.0000; mae -0.0005 | n/a |
| a:spread:V10 | PASS | cover_brier 0.0035 | cover_brier 0.0071 [0.0047, 0.0097] |
| a:total:N3 | PASS | mae -0.0017; over_brier 0.0002 | over_brier 0.0007 [-0.0003, 0.0018] |
| a:total:N4 | no | mae -0.0288; over_brier -0.0006 | n/a |
| a:total:V10 | PASS | over_brier 0.0041 | over_brier 0.0070 [0.0053, 0.0087] |
| b:spread:J1 | no | taker ROI -0.0968; mse_delta -0.5418 | n/a (target b) |
| b:spread:N1 | no | taker ROI -0.0771; mse_delta -0.1143 | n/a (target b) |
| b:spread:V5 | no | taker ROI -0.1900; mse_delta -0.3904 | n/a (target b) |

Secondary holdout metrics (point [95% CI]; deltas are baseline minus candidate, positive = candidate better):

- a:moneyline:J1@spread-fit: mae 0.0661 [0.0297, 0.1008]; rmse 0.0999 [0.0621, 0.1352]; ml_brier 0.0015 [0.0003, 0.0027]; mae vs RAW served (descriptive) 0.0661 [0.0300, 0.1009]; ml_brier vs RAW served (descriptive) 0.0016 [0.0004, 0.0027]; intercept alone mae vs RAW served (descriptive) 0.0000 [-0.0014, 0.0015]; intercept alone ml_brier vs RAW served (descriptive) 0.0001 [0.0000, 0.0001]
- a:moneyline:J2@spread-fit: mae 0.0426 [0.0154, 0.0682]; rmse 0.0535 [0.0252, 0.0808]; ml_brier 0.0010 [0.0002, 0.0018]; mae vs RAW served (descriptive) 0.0426 [0.0156, 0.0684]; ml_brier vs RAW served (descriptive) 0.0011 [0.0002, 0.0019]; intercept alone mae vs RAW served (descriptive) 0.0000 [-0.0014, 0.0015]; intercept alone ml_brier vs RAW served (descriptive) 0.0001 [0.0000, 0.0001]
- a:moneyline:N7@spread-fit: mae 0.0185 [0.0053, 0.0322]; rmse 0.0234 [0.0096, 0.0372]; ml_brier 0.0003 [-0.0001, 0.0007]; mae vs RAW served (descriptive) 0.0185 [0.0056, 0.0321]; ml_brier vs RAW served (descriptive) 0.0004 [-0.0000, 0.0008]; intercept alone mae vs RAW served (descriptive) 0.0000 [-0.0014, 0.0015]; intercept alone ml_brier vs RAW served (descriptive) 0.0001 [0.0000, 0.0001]
- a:spread:V10: cover_brier 0.0071 [0.0047, 0.0096]; cover_brier vs RAW served (descriptive) 0.0071 [0.0047, 0.0097]; intercept alone cover_brier vs RAW served (descriptive) -0.0000 [-0.0001, 0.0000]
- a:spread:J1: mae 0.0661 [0.0297, 0.1008]; rmse 0.0999 [0.0621, 0.1352]; cover_brier 0.0026 [0.0013, 0.0039]; ml_brier 0.0015 [0.0003, 0.0027]; cover_brier vs RAW served (descriptive) 0.0026 [0.0013, 0.0039]; mae vs RAW served (descriptive) 0.0661 [0.0300, 0.1009]; intercept alone cover_brier vs RAW served (descriptive) -0.0000 [-0.0001, 0.0000]; intercept alone mae vs RAW served (descriptive) 0.0000 [-0.0014, 0.0015]
- a:spread:J2: mae 0.0426 [0.0154, 0.0682]; rmse 0.0535 [0.0252, 0.0808]; cover_brier 0.0016 [0.0005, 0.0026]; ml_brier 0.0010 [0.0002, 0.0018]; cover_brier vs RAW served (descriptive) 0.0016 [0.0005, 0.0026]; mae vs RAW served (descriptive) 0.0426 [0.0156, 0.0684]; intercept alone cover_brier vs RAW served (descriptive) -0.0000 [-0.0001, 0.0000]; intercept alone mae vs RAW served (descriptive) 0.0000 [-0.0014, 0.0015]
- a:total:V10: over_brier 0.0072 [0.0051, 0.0092]; over_brier vs RAW served (descriptive) 0.0070 [0.0053, 0.0087]; intercept alone over_brier vs RAW served (descriptive) -0.0002 [-0.0011, 0.0008]
- a:total:N4: mae 0.0232 [-0.0135, 0.0610]; rmse 0.0295 [-0.0119, 0.0759]; over_brier 0.0005 [-0.0003, 0.0013]; mae vs RAW served (descriptive) 0.0019 [-0.0486, 0.0532]; over_brier vs RAW served (descriptive) 0.0003 [-0.0009, 0.0016]; intercept alone mae vs RAW served (descriptive) -0.0213 [-0.0632, 0.0196]; intercept alone over_brier vs RAW served (descriptive) -0.0002 [-0.0011, 0.0008]
- a:total:N3: mae 0.0350 [0.0078, 0.0639]; rmse 0.0482 [0.0140, 0.0904]; over_brier 0.0009 [0.0004, 0.0015]; mae vs RAW served (descriptive) 0.0137 [-0.0315, 0.0599]; over_brier vs RAW served (descriptive) 0.0007 [-0.0003, 0.0018]; intercept alone mae vs RAW served (descriptive) -0.0213 [-0.0632, 0.0196]; intercept alone over_brier vs RAW served (descriptive) -0.0002 [-0.0011, 0.0008]
- b:spread:J1: cover_brier -0.0002 [-0.0009, 0.0004]; mse_delta 0.0914 [-0.3368, 0.4942]; bets at 2.0 pts: 210 (59.0% hit), taker ROI 0.119 [-0.008, 0.240]
- b:spread:N1: cover_brier 0.0001 [-0.0001, 0.0004]; mse_delta 0.1110 [-0.0551, 0.2757]; bets at 0.5 pts: 1140 (52.8% hit), taker ROI 0.001 [-0.052, 0.049]
- b:spread:V5: cover_brier -0.0003 [-0.0006, -0.0000]; mse_delta -0.1768 [-0.3316, -0.0177]; bets at 0.5 pts: 914 (47.3% hit), taker ROI -0.104 [-0.167, -0.043]

Joint-model drop-one-group ablations (holdout primary improvement, descriptive):

- a:moneyline:J1@spread-fit: -N1 0.0010 [-0.0001, 0.0021]; -N10 0.0016 [0.0004, 0.0027]; -N11 0.0015 [0.0004, 0.0027]; -N12 0.0018 [0.0006, 0.0029]; -N13 0.0015 [0.0003, 0.0027]; -N15 0.0015 [0.0003, 0.0026]; -N2 0.0011 [0.0001, 0.0021]; -N3 0.0014 [0.0003, 0.0025]; -N4 0.0014 [0.0002, 0.0025]; -N5 0.0016 [0.0005, 0.0027]; -N6 0.0015 [0.0003, 0.0026]; -N7 0.0011 [0.0000, 0.0022]; -N8 0.0013 [0.0002, 0.0023]; -N9 0.0013 [0.0002, 0.0025]
- a:moneyline:J2@spread-fit: -N1 0.0009 [0.0001, 0.0017]; -N10 0.0012 [0.0003, 0.0020]; -N11 0.0010 [0.0001, 0.0018]; -N12 0.0013 [0.0004, 0.0021]; -N13 0.0010 [0.0002, 0.0018]; -N15 0.0011 [0.0002, 0.0019]; -N2 0.0006 [-0.0002, 0.0014]; -N3 0.0010 [0.0002, 0.0018]; -N4 0.0009 [0.0000, 0.0017]; -N5 0.0010 [0.0002, 0.0018]; -N6 0.0010 [0.0002, 0.0017]; -N7 0.0008 [-0.0001, 0.0016]; -N8 0.0006 [-0.0002, 0.0013]; -N9 0.0009 [0.0000, 0.0017]
- a:spread:J1: -N1 0.0478 [0.0143, 0.0795]; -N10 0.0660 [0.0297, 0.1005]; -N11 0.0654 [0.0305, 0.0993]; -N12 0.0716 [0.0377, 0.1043]; -N13 0.0670 [0.0304, 0.1019]; -N15 0.0654 [0.0286, 0.1009]; -N2 0.0467 [0.0162, 0.0774]; -N3 0.0635 [0.0279, 0.0965]; -N4 0.0685 [0.0341, 0.1026]; -N5 0.0664 [0.0306, 0.1008]; -N6 0.0656 [0.0293, 0.0999]; -N7 0.0506 [0.0171, 0.0826]; -N8 0.0444 [0.0105, 0.0772]; -N9 0.0636 [0.0288, 0.0978]
- a:spread:J2: -N1 0.0392 [0.0119, 0.0658]; -N10 0.0440 [0.0170, 0.0697]; -N11 0.0413 [0.0124, 0.0690]; -N12 0.0493 [0.0221, 0.0750]; -N13 0.0414 [0.0151, 0.0668]; -N15 0.0431 [0.0167, 0.0671]; -N2 0.0171 [-0.0097, 0.0430]; -N3 0.0416 [0.0155, 0.0667]; -N4 0.0427 [0.0157, 0.0678]; -N5 0.0457 [0.0186, 0.0704]; -N6 0.0386 [0.0110, 0.0637]; -N7 0.0361 [0.0091, 0.0611]; -N8 0.0229 [-0.0056, 0.0489]; -N9 0.0355 [0.0094, 0.0604]
- b:spread:J1: -N1 -0.0344 [-0.4417, 0.3567]; -N10 0.0720 [-0.3548, 0.4654]; -N11 0.1047 [-0.3191, 0.4967]; -N12 0.1299 [-0.2774, 0.5199]; -N13 0.1005 [-0.3214, 0.5083]; -N15 0.1264 [-0.3019, 0.5297]; -N2 0.0021 [-0.3834, 0.3974]; -N3 0.1618 [-0.2508, 0.5578]; -N4 0.1471 [-0.2668, 0.5470]; -N5 0.0839 [-0.3336, 0.4812]; -N6 0.0844 [-0.3423, 0.4856]; -N7 0.0329 [-0.3521, 0.3936]; -N8 -0.0940 [-0.4768, 0.2618]; -N9 0.0923 [-0.3236, 0.4898]

## Validation screen (primary metric, all tests)

| id | status | grid | primary | point [95% CI] | p | Holm p |
|---|---|---|---|---|---|---|
| a:spread:V1 | IMPROVED (existing-feature ladder) | lam1 | mae | 0.0042 [0.0000, 0.0093] | 0.0250 | 1.0000 |
| a:total:V1 | IMPROVED (existing-feature ladder) | lam3 | mae | 0.0426 [-0.0010, 0.0851] | 0.0277 | 1.0000 |
| a:spread:V2 | IMPROVED (existing-feature ladder) | flat | mae | 0.0028 [-0.0000, 0.0069] | 0.0270 | 1.0000 |
| a:total:V2 | IMPROVED (existing-feature ladder) | hl4 | mae | 0.0529 [0.0110, 0.0951] | 0.0077 | 0.6586 |
| a:spread:V3 | IMPROVED (existing-feature ladder) | raw | mae | 0.0042 [0.0009, 0.0086] | 0.0020 | 0.1780 |
| a:spread:V4 | IMPROVED (existing-feature ladder) | k3 | mae | -0.0000 [-0.0001, 0.0000] | 0.8220 | 1.0000 |
| a:total:V4 | IMPROVED (existing-feature ladder) | k6 | mae | 0.0010 [-0.0125, 0.0146] | 0.4566 | 1.0000 |
| a:spread:V5 | IMPROVED (existing-feature ladder) | k50 | mae | 0.0128 [0.0032, 0.0221] | 0.0052 | 0.4619 |
| a:total:V6 | IMPROVED (existing-feature ladder) | mean | mae | 0.0101 [-0.0271, 0.0479] | 0.3134 | 1.0000 |
| a:spread:V7 | IMPROVED (existing-feature ladder) | m3_500_mft_300 | mae | 0.0207 [0.0046, 0.0369] | 0.0077 | 0.6586 |
| a:total:V7 | IMPROVED (existing-feature ladder) | m3_100_mft_300 | mae | 0.0165 [-0.0021, 0.0399] | 0.0460 | 1.0000 |
| a:spread:V8 | IMPROVED (existing-feature ladder) | single | mae | 0.0153 [0.0036, 0.0275] | 0.0077 | 0.6586 |
| a:total:V8 | IMPROVED (existing-feature ladder) | single | mae | -0.0015 [-0.0164, 0.0137] | 0.5849 | 1.0000 |
| a:spread:V9 | IMPROVED (existing-feature ladder) | single | mae | -0.0010 [-0.0054, 0.0036] | 0.6628 | 1.0000 |
| a:total:V9 | IMPROVED (existing-feature ladder) | single | mae | 0.0407 [-0.0057, 0.0860] | 0.0410 | 1.0000 |
| a:spread:V10 | IMPROVED (existing-feature ladder) | beta | cover_brier | 0.0079 [0.0061, 0.0097] | 0.0002 | 0.0242 |
| a:total:V10 | IMPROVED (existing-feature ladder) | beta | over_brier | 0.0068 [0.0049, 0.0086] | 0.0002 | 0.0242 |
| a:moneyline:V10 | IMPROVED (existing-feature ladder) | beta | ml_brier | 0.0000 [-0.0003, 0.0004] | 0.4219 | 1.0000 |
| a:spread:N1 | NEW | single | mae | 0.0207 [0.0102, 0.0308] | 0.0002 | 0.0242 |
| a:total:N1 | NEW | single | mae | 0.0408 [0.0093, 0.0726] | 0.0055 | 0.4729 |
| a:spread:N2 | NEW | single | mae | 0.0089 [-0.0054, 0.0234] | 0.1090 | 1.0000 |
| a:total:N2 | NEW | single | mae | 0.0267 [-0.0029, 0.0580] | 0.0435 | 1.0000 |
| a:spread:N3 | NEW | single | mae | 0.0010 [-0.0057, 0.0077] | 0.4011 | 1.0000 |
| a:total:N3 | NEW | single | mae | 0.0326 [0.0087, 0.0585] | 0.0017 | 0.1575 |
| a:spread:N4 | NEW | single | mae | 0.0053 [-0.0017, 0.0128] | 0.0685 | 1.0000 |
| a:total:N4 | NEW | single | mae | 0.0527 [0.0235, 0.0831] | 0.0002 | 0.0242 |
| a:spread:N5 | IMPROVED (1m8 tempo_adj charged) | single | mae | 0.0033 [-0.0028, 0.0098] | 0.1437 | 1.0000 |
| a:total:N5 | IMPROVED (1m8 tempo_adj charged) | single | mae | 0.0168 [0.0019, 0.0391] | 0.0117 | 0.9515 |
| a:spread:N6 | NEW | single | mae | 0.0026 [-0.0024, 0.0076] | 0.1492 | 1.0000 |
| a:total:N6 | NEW | single | mae | -0.0138 [-0.0328, 0.0034] | 0.9400 | 1.0000 |
| a:spread:N7 | ALREADY-TESTED | single | mae | 0.0062 [-0.0045, 0.0170] | 0.1255 | 1.0000 |
| a:total:N7 | ALREADY-TESTED | single | mae | -0.0043 [-0.0157, 0.0068] | 0.7806 | 1.0000 |
| a:spread:N8 | ALREADY-TESTED | single | mae | 0.0155 [-0.0071, 0.0379] | 0.0887 | 1.0000 |
| a:total:N8 | ALREADY-TESTED | single | mae | -0.0048 [-0.0303, 0.0208] | 0.6493 | 1.0000 |
| a:spread:N9 | NEW | single | mae | 0.0034 [-0.0077, 0.0138] | 0.2727 | 1.0000 |
| a:total:N9 | NEW | single | mae | -0.0112 [-0.0298, 0.0064] | 0.8883 | 1.0000 |
| a:spread:N10 | NEW | single | mae | 0.0048 [-0.0002, 0.0098] | 0.0290 | 1.0000 |
| a:total:N10 | NEW | single | mae | -0.0226 [-0.0459, -0.0001] | 0.9753 | 1.0000 |
| a:spread:N11 | NEW | single | mae | 0.0102 [0.0020, 0.0185] | 0.0052 | 0.4619 |
| a:total:N11 | NEW | single | mae | 0.0071 [-0.0083, 0.0232] | 0.1800 | 1.0000 |
| a:spread:N12 | NEW form; reuses P2's returning-minutes input on P2's early window, so P2's prior K is charged | single | mae | -0.0015 [-0.0098, 0.0067] | 0.6411 | 1.0000 |
| a:total:N12 | NEW form; reuses P2's returning-minutes input on P2's early window, so P2's prior K is charged | single | mae | -0.0110 [-0.1297, 0.1203] | 0.5951 | 1.0000 |
| a:spread:N13 | NEW (conditional) | single | mae | -0.0021 [-0.0122, 0.0077] | 0.6751 | 1.0000 |
| a:total:N13 | NEW (conditional) | single | mae | -0.0048 [-0.0251, 0.0157] | 0.6666 | 1.0000 |
| a:spread:N15 | NEW (conditional) | single | mae | -0.0009 [-0.0046, 0.0030] | 0.6776 | 1.0000 |
| a:total:N15 | NEW (conditional) | single | mae | -0.0004 [-0.0076, 0.0069] | 0.5391 | 1.0000 |
| a:spread:J1 | joint (charges union prior K) | single | mae | 0.0862 [0.0455, 0.1262] | 0.0002 | 0.0242 |
| a:total:J1 | joint (charges union prior K) | single | mae | 0.0378 [-0.0236, 0.0986] | 0.1167 | 1.0000 |
| a:spread:J2 | joint (charges union prior K) | single | mae | 0.0677 [0.0341, 0.1005] | 0.0005 | 0.0460 |
| a:total:J2 | joint (charges union prior K) | single | mae | 0.0144 [-0.0566, 0.0811] | 0.3484 | 1.0000 |
| b:spread:V1 | IMPROVED (existing-feature ladder) | lam1 | mse_delta | -0.0486 [-0.1543, 0.0597] | 0.8155 | 1.0000 |
| b:total:V1 | IMPROVED (existing-feature ladder) | lam1 | mse_delta | 0.1412 [-0.0280, 0.3099] | 0.0490 | 1.0000 |
| b:spread:V2 | IMPROVED (existing-feature ladder) | hl4 | mse_delta | -0.0657 [-0.1697, 0.0404] | 0.8938 | 1.0000 |
| b:total:V2 | IMPROVED (existing-feature ladder) | flat | mse_delta | 0.1251 [-0.0137, 0.2633] | 0.0392 | 1.0000 |
| b:spread:V3 | IMPROVED (existing-feature ladder) | w15 | mse_delta | -0.0111 [-0.0715, 0.0618] | 0.6488 | 1.0000 |
| b:spread:V4 | IMPROVED (existing-feature ladder) | k12 | mse_delta | -0.0808 [-0.1446, -0.0139] | 0.9910 | 1.0000 |
| b:total:V4 | IMPROVED (existing-feature ladder) | k12 | mse_delta | 0.0019 [-0.1011, 0.1072] | 0.4854 | 1.0000 |
| b:spread:V5 | IMPROVED (existing-feature ladder) | k50 | mse_delta | 0.1608 [0.0065, 0.3145] | 0.0190 | 1.0000 |
| b:total:V6 | IMPROVED (existing-feature ladder) | mean | mse_delta | 0.0785 [-0.0480, 0.2066] | 0.1167 | 1.0000 |
| b:spread:V7 | IMPROVED (existing-feature ladder) | m3_500_mft_100 | mse_delta | 0.1391 [-0.0066, 0.2943] | 0.0285 | 1.0000 |
| b:total:V7 | IMPROVED (existing-feature ladder) | m3_500_mft_100 | mse_delta | 0.0947 [-0.0824, 0.2891] | 0.1532 | 1.0000 |
| b:spread:V8 | IMPROVED (existing-feature ladder) | single | mse_delta | 0.1000 [-0.0781, 0.2860] | 0.1270 | 1.0000 |
| b:total:V8 | IMPROVED (existing-feature ladder) | single | mse_delta | 0.0445 [-0.2207, 0.2942] | 0.3484 | 1.0000 |
| b:spread:V9 | IMPROVED (existing-feature ladder) | single | mse_delta | -0.0547 [-0.1375, 0.0238] | 0.9108 | 1.0000 |
| b:total:V9 | IMPROVED (existing-feature ladder) | single | mse_delta | -0.1428 [-0.2533, -0.0336] | 0.9945 | 1.0000 |
| b:spread:N1 | NEW | single | mse_delta | 0.2975 [0.1528, 0.4401] | 0.0007 | 0.0682 |
| b:total:N1 | NEW | single | mse_delta | -0.0716 [-0.4595, 0.3288] | 0.6258 | 1.0000 |
| b:spread:N2 | NEW | single | mse_delta | 0.1175 [-0.0479, 0.2837] | 0.0835 | 1.0000 |
| b:total:N2 | NEW | single | mse_delta | -0.0078 [-0.4121, 0.4121] | 0.5124 | 1.0000 |
| b:spread:N3 | NEW | single | mse_delta | 0.0672 [-0.0820, 0.2171] | 0.1937 | 1.0000 |
| b:total:N3 | NEW | single | mse_delta | 0.1584 [-0.0438, 0.3703] | 0.0637 | 1.0000 |
| b:spread:N4 | NEW | single | mse_delta | 0.1135 [-0.0239, 0.2607] | 0.0512 | 1.0000 |
| b:total:N4 | NEW | single | mse_delta | 0.2315 [-0.0528, 0.5152] | 0.0580 | 1.0000 |
| b:spread:N5 | IMPROVED (1m8 tempo_adj charged) | single | mse_delta | 0.0877 [-0.0178, 0.2020] | 0.0557 | 1.0000 |
| b:total:N5 | IMPROVED (1m8 tempo_adj charged) | single | mse_delta | -0.0317 [-0.1821, 0.1191] | 0.6643 | 1.0000 |
| b:spread:N6 | NEW | single | mse_delta | 0.0460 [-0.0417, 0.1360] | 0.1475 | 1.0000 |
| b:total:N6 | NEW | single | mse_delta | -0.2988 [-0.6965, 0.1033] | 0.9345 | 1.0000 |
| b:spread:N7 | ALREADY-TESTED | single | mse_delta | 0.0720 [-0.0655, 0.2015] | 0.1367 | 1.0000 |
| b:total:N7 | ALREADY-TESTED | single | mse_delta | -0.0610 [-0.2965, 0.1658] | 0.6921 | 1.0000 |
| b:spread:N8 | ALREADY-TESTED | single | mse_delta | -0.0598 [-0.2375, 0.1077] | 0.7586 | 1.0000 |
| b:total:N8 | ALREADY-TESTED | single | mse_delta | -0.2490 [-0.5779, 0.0803] | 0.9348 | 1.0000 |
| b:spread:N9 | NEW | single | mse_delta | -0.0260 [-0.1330, 0.0820] | 0.6831 | 1.0000 |
| b:total:N9 | NEW | single | mse_delta | -0.0905 [-0.3317, 0.1325] | 0.7658 | 1.0000 |
| b:spread:N10 | NEW | single | mse_delta | 0.1233 [0.0229, 0.2216] | 0.0082 | 0.6763 |
| b:total:N10 | NEW | single | mse_delta | 0.0788 [-0.1449, 0.2975] | 0.2322 | 1.0000 |
| b:spread:N11 | NEW | single | mse_delta | 0.0543 [-0.0530, 0.1683] | 0.1602 | 1.0000 |
| b:total:N11 | NEW | single | mse_delta | 0.2570 [-0.0025, 0.5209] | 0.0262 | 1.0000 |
| b:spread:N12 | NEW form; reuses P2's returning-minutes input on P2's early window, so P2's prior K is charged | single | mse_delta | -0.0994 [-0.2127, 0.0132] | 0.9578 | 1.0000 |
| b:total:N12 | NEW form; reuses P2's returning-minutes input on P2's early window, so P2's prior K is charged | single | mse_delta | 0.0113 [-0.0260, 0.0509] | 0.2819 | 1.0000 |
| b:spread:N13 | NEW (conditional) | single | mse_delta | -0.0660 [-0.1433, 0.0057] | 0.9648 | 1.0000 |
| b:total:N13 | NEW (conditional) | single | mse_delta | -0.0730 [-0.2001, 0.0427] | 0.8895 | 1.0000 |
| b:spread:N15 | NEW (conditional) | single | mse_delta | -0.0042 [-0.0532, 0.0444] | 0.5649 | 1.0000 |
| b:total:N15 | NEW (conditional) | single | mse_delta | 0.0022 [-0.1185, 0.1202] | 0.4754 | 1.0000 |
| b:spread:J1 | joint (charges union prior K) | single | mse_delta | 0.4597 [0.0139, 0.8904] | 0.0207 | 1.0000 |
| b:total:J1 | joint (charges union prior K) | single | mse_delta | -0.2358 [-1.1284, 0.6840] | 0.6886 | 1.0000 |
| b:spread:J2 | joint (charges union prior K) | single | mse_delta | 0.2108 [-0.2360, 0.6178] | 0.1665 | 1.0000 |
| b:total:J2 | joint (charges union prior K) | single | mse_delta | -0.6858 [-1.7178, 0.3582] | 0.9013 | 1.0000 |

## MDE at the realised bet counts (one-sided, 80% power, p near 0.5)

| candidate | threshold | bets | MDE unadjusted (pts) | MDE at K_h 15 (pts) |
|---|---|---|---|---|
| b:spread:V1 (validation) | 0.5 | 398 | 6.2 | 8.9 |
| b:total:V1 (validation) | 0.5 | 6898 | 1.5 | 2.1 |
| b:spread:V2 (validation) | 0.5 | 400 | 6.2 | 8.9 |
| b:total:V2 (validation) | 1.0 | 362 | 6.5 | 9.3 |
| b:spread:V3 (validation) | 0.5 | 215 | 8.5 | 12.1 |
| b:spread:V4 (validation) | 2.0 | 0 | n/a | n/a |
| b:total:V4 (validation) | 0.5 | 7301 | 1.5 | 2.1 |
| b:spread:V5 (validation) | 0.5 | 969 | 4.0 | 5.7 |
| b:total:V6 (validation) | 0.5 | 7296 | 1.5 | 2.1 |
| b:spread:V7 (validation) | 0.5 | 668 | 4.8 | 6.9 |
| b:total:V7 (validation) | 0.5 | 6621 | 1.5 | 2.2 |
| b:spread:V8 (validation) | 1.0 | 386 | 6.3 | 9.0 |
| b:total:V8 (validation) | 1.0 | 1307 | 3.4 | 4.9 |
| b:spread:V9 (validation) | 2.0 | 0 | n/a | n/a |
| b:total:V9 (validation) | 0.5 | 7834 | 1.4 | 2.0 |
| b:spread:N1 (validation) | 0.5 | 1362 | 3.4 | 4.8 |
| b:total:N1 (validation) | 1.5 | 487 | 5.6 | 8.1 |
| b:spread:N2 (validation) | 0.5 | 1408 | 3.3 | 4.7 |
| b:total:N2 (validation) | 1.5 | 570 | 5.2 | 7.4 |
| b:spread:N3 (validation) | 0.5 | 1251 | 3.5 | 5.0 |
| b:total:N3 (validation) | 0.5 | 6177 | 1.6 | 2.3 |
| b:spread:N4 (validation) | 0.5 | 981 | 4.0 | 5.7 |
| b:total:N4 (validation) | 0.5 | 5623 | 1.7 | 2.4 |
| b:spread:N5 (validation) | 0.5 | 371 | 6.5 | 9.2 |
| b:total:N5 (validation) | 0.5 | 6844 | 1.5 | 2.1 |
| b:spread:N6 (validation) | 0.5 | 244 | 8.0 | 11.4 |
| b:total:N6 (validation) | 1.5 | 279 | 7.4 | 10.6 |
| b:spread:N7 (validation) | 0.5 | 333 | 6.8 | 9.7 |
| b:total:N7 (validation) | 0.5 | 7040 | 1.5 | 2.1 |
| b:spread:N8 (validation) | 0.5 | 1634 | 3.1 | 4.4 |
| b:total:N8 (validation) | 1.5 | 994 | 3.9 | 5.6 |
| b:spread:N9 (validation) | 0.5 | 452 | 5.8 | 8.4 |
| b:total:N9 (validation) | 1.0 | 743 | 4.6 | 6.5 |
| b:spread:N10 (validation) | 2.0 | 0 | n/a | n/a |
| b:total:N10 (validation) | 0.5 | 6779 | 1.5 | 2.2 |
| b:spread:N11 (validation) | 0.5 | 572 | 5.2 | 7.4 |
| b:total:N11 (validation) | 1.0 | 1279 | 3.5 | 5.0 |
| b:spread:N12 (validation) | 2.0 | 0 | n/a | n/a |
| b:total:N12 (validation) | 2.0 | 0 | n/a | n/a |
| b:spread:N13 (validation) | 2.0 | 0 | n/a | n/a |
| b:total:N13 (validation) | 0.5 | 7680 | 1.4 | 2.0 |
| b:spread:N15 (validation) | 2.0 | 0 | n/a | n/a |
| b:total:N15 (validation) | 0.5 | 7284 | 1.5 | 2.1 |
| b:spread:J1 (validation) | 2.0 | 244 | 8.0 | 11.4 |
| b:total:J1 (validation) | 2.0 | 2027 | 2.8 | 3.9 |
| b:spread:J2 (validation) | 2.0 | 259 | 7.7 | 11.0 |
| b:total:J2 (validation) | 1.5 | 3091 | 2.2 | 3.2 |

Break-even hit rate at the taker price is about 52.7%; an edge GO needs a hit rate several points higher.

## Coverage restrictions applied

All groups passed the 90% source-coverage rule in every cohort season (rule coverage_restrictions); N12 is scored on early28 rows only; target (a) totals use 2023-2026 only (served totals exist there only). N14 was dropped before the pin (CBBD coaches 404).

## Caveats

- served v7 fit seasons 2023-2024 are in-sample for v7
- served v6 total uses the market line as an input
- 2019-2022 lines (backfill_261120) include projection providers (numberfire, teamrankings)
- arena coordinates and elevation are today's arenas applied to the past
- 2019/2020/2022 served baseline reads another session's untracked confirmation_v5_preds.jsonl
- 2019, 2020 and 2022 are TRAINING rows here; that spends the protocol 261120 addendum-v2 confirmation window for related candidates (seal conflict for the operator)
- ORB/TOV for seasons without a team box follow orb_tov (era caveat)
- player-box per-player lists miss a player on 7-9% of 2019-2023 sides; N6/N13 use complete sides only; the P1/P2 feature files (N7, N8, V9, N12) were built from the same lists
- served scale_margin: 2019-2022 and 2025-2026 rows carry the frozen v7 bucket scales; 2023-2024 export rows carry fold-specific bucket scales
- 2019, 2020 and 2022 were protocol 261120's once-only confirmation seasons; they are training rows here, which spends that window for related candidates.
- Box-score player lists are incomplete in 2019-2023 (N6/N13 use complete sides only).
- ESPN play-by-play and predictor were EXCLUDED (pending an operator decision) and not fetched.
- Target (a) candidates carry a ridge intercept (train mean residual) and, under the amended rule, so does their baseline; a target (a) pass therefore comes from the features, not from correcting a served-number bias. The intercept's own gain over the raw served number is reported descriptively.

## 2026-27 first-sighting step

Not run: 2026-27 sealed under protocol 261120, and operator rule: no tests on settled 2026-27 games. The outcome-free flip/drop count is also not computable: the library has no 2026-27 feature rows (season 2027 excluded).
