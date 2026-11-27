# NCAAB feature lab card (quick 261127-2zu, Task 2): STOPPED AT LEAK_SUSPECT

Rule `ncaab-feature-lab-rule-1` sha256 `f03973e4968c3c291bb83f7e593ceb0303f1919d3d90602c53d559aa0d1d0faf`. Research only; no serving change, no promotion. Prices in cents or percent only.

## Verdicts

| target | market | verdict |
|---|---|---|
| a | spread | NOT-SCORED (stopped at LEAK_SUSPECT) |
| a | total | NOT-SCORED (stopped at LEAK_SUSPECT) |
| a | moneyline | NOT-SCORED (stopped at LEAK_SUSPECT) |
| b | spread | NOT-SCORED (stopped at LEAK_SUSPECT) |
| b | total | NOT-SCORED (stopped at LEAK_SUSPECT) |

Nothing was tested: these are not NO-GO or NO-IMPROVEMENT verdicts. The validation screen was not run, no shortlist exists, the locked holdout (from 2025-02-09) was NOT read, and no read_log.jsonl line was written, so the holdout is still unread under this rule sha.

## Shuffled plumbing

Residual targets (actual minus served, actual minus line) permuted within game date, seeds ['1', '2', '3', '4', '5']; full screen pipeline (train-only fits, validation choice of grid and alpha). Stop rule (plan, logged before the run): more than 10% of the 97 candidates with a plain 95% lower bound above 0 for any seed.

Share per seed: seed 1: 24.7%, seed 2: 21.6%, seed 3: 24.7%, seed 4: 26.8%, seed 5: 24.7%. Verdict: **LEAK_SUSPECT**.

| cell | tests | LB > 0 per seed |
|---|---|---|
| a:moneyline | 1 | 0, 0, 0, 0, 0 |
| a:spread | 25 | 1, 0, 1, 0, 2 |
| a:total | 24 | 22, 21, 22, 21, 21 |
| b:spread | 24 | 0, 0, 1, 5, 1 |
| b:total | 23 | 1, 0, 0, 0, 0 |

Outside a:total: 12 of 365 candidate-seeds (3.3%), near the 2.5% expected for a one-sided null. a:total: nearly every candidate in every seed. The b:spread spike in one seed (seed 4: V1, V2, V3, N10, N12) is the correlated rating-minus-line families (N10 carries a V1 interaction) moving together on one permutation.

## Diagnosis (POST-HOC, after the stop; no rule change, no re-run of the check)

The pinned rule fits each target (a) candidate as a ridge with an intercept (the train mean residual) while the target (a) baseline is the served number with none. Permuting residuals within date keeps their mean, so a served-number bias survives the shuffle and every a:total candidate (and V10 calibration) can 'improve' by correcting it. This points to served-total bias, not feature leakage.

Seed-1 diagnostic over all 24 a:total candidates (shuffled data): train mean residual (actual minus served total) -1.79 points; the intercept-only reference improves validation MAE by 0.101 [0.060, 0.144] points; candidates whose excess over intercept-only has a plain 95% lower bound above 0: 0 of 23.

| candidate | MAE gain [95% CI] | excess over intercept-only [95% CI] |
|---|---|---|
| a:total:V1 | 0.112 [0.073, 0.152] | 0.011 [-0.002, 0.030] |
| a:total:V2 | 0.113 [0.073, 0.152] | 0.011 [-0.003, 0.031] |
| a:total:V4 | 0.099 [0.062, 0.138] | -0.002 [-0.011, 0.008] |
| a:total:V6 | 0.110 [0.070, 0.150] | 0.009 [-0.004, 0.027] |
| a:total:V7 | 0.104 [0.064, 0.145] | 0.003 [-0.009, 0.020] |
| a:total:V8 | 0.100 [0.059, 0.142] | -0.001 [-0.010, 0.007] |
| a:total:V9 | 0.104 [0.064, 0.144] | 0.002 [-0.004, 0.009] |
| a:total:N1 | 0.103 [0.062, 0.144] | 0.002 [-0.012, 0.020] |
| a:total:N2 | 0.103 [0.062, 0.144] | 0.001 [-0.012, 0.020] |
| a:total:N3 | 0.106 [0.065, 0.147] | 0.004 [-0.009, 0.023] |
| a:total:N4 | 0.104 [0.062, 0.146] | 0.003 [-0.011, 0.020] |
| a:total:N5 | 0.109 [0.068, 0.150] | 0.008 [-0.004, 0.026] |
| a:total:N6 | 0.082 [0.038, 0.124] | -0.020 [-0.036, -0.004] |
| a:total:N7 | 0.082 [0.038, 0.127] | -0.019 [-0.036, -0.002] |
| a:total:N8 | 0.101 [0.059, 0.143] | -0.000 [-0.006, 0.006] |
| a:total:N9 | 0.107 [0.065, 0.149] | 0.006 [-0.004, 0.016] |
| a:total:N10 | 0.083 [0.037, 0.129] | -0.018 [-0.039, 0.002] |
| a:total:N11 | 0.099 [0.058, 0.140] | -0.002 [-0.010, 0.006] |
| a:total:N12 | 0.129 [-0.094, 0.350] | 0.038 [-0.019, 0.106] |
| a:total:N13 | 0.092 [0.053, 0.134] | -0.009 [-0.016, -0.001] |
| a:total:N15 | 0.101 [0.059, 0.144] | 0.000 [-0.002, 0.002] |
| a:total:J1 | 0.057 [0.014, 0.102] | -0.044 [-0.081, -0.005] |
| a:total:J2 | -0.001 [-0.059, 0.054] | -0.102 [-0.149, -0.057] |

Real aggregates now seen (disclosed): the train-window mean residual of served totals (about -1.8 points: the served total ran high) and of served spreads (about +0.07), and, because the shuffle keeps each date's residual values, the intercept-only validation MAE gain for totals (so the sign and rough size of the validation-window served-total bias). No holdout outcome was loaded: plumbing joined 31934 train + validation games only; 2026-27 games reaching an outcome join: 0.

## Operator decision needed (resume point)

1. Amend the rule: target (a) baseline = served number plus the train mean residual (or fit target (a) candidates without an intercept), re-pin (new sha), rerun plumbing, then screen and the one holdout read. Such an amendment is a POST-OUTCOME edit for the train and validation windows (their outcomes were joined under this sha and the amendment is motivated by the bias seen above; the rule's no_go lists 'a pass on a re-read after any rule edit'). It is clean only for the still-unread holdout; the operator decides whether a holdout result under the amended rule can count.
Outcome-free context: on the a:total train rows the served total sits on average +3.03 points above the ESPN closing total (7,449 rows), so the bias is largely a model-versus-line offset of the v7_served_export total reproduction on its train rows (2022-23 plus early 2023-24), not a serving finding.
2. Or an explicit go-ahead under the current sha, with a:total marked non-attributable (intercept-driven) and its verdicts reported only through the excess-over-intercept-only rows.

Either way the holdout stays PROVISIONAL (it lies inside 2024-25 / 2025-26, which earlier grids read; confirmation needs the sealed 2026-27 forward check).

## Multiplicity and charges (unchanged, for the record)

- Screen: 97 validation tests; holdout K_h = 15 (one-sided 0.05/15); joint models K 30 spread / 29 total / 14 moneyline; prior reads charged: 1m8 (K 9 per market), protocol 261120 (K 21 / 20 / 14).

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
- ESPN play-by-play and predictor were EXCLUDED (pending an operator decision) and not fetched.

## 2026-27 first-sighting step

Not run: 2026-27 sealed under protocol 261120, and operator rule: no tests on settled 2026-27 games.
