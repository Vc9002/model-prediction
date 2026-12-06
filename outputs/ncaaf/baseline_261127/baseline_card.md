# NCAAF historical baseline: served v5.2 and best-existing v7.1 vs the ESPN close

Rule `ncaaf-baseline-rule-1` sha256 `b7b84bb9a994bb742b354273f0ee657e55e19ad12c3a635fa372cc709652e101`. Status **OK**. Prior seasons only (season <= 2025 and kickoff before 2026-08-01); train and validation windows only; no verdict tests (K = 0, descriptive). Prices in cents; the verdict price is 51 cents plus a 1.75-cent taker fee, 52.75 cents all-in (break-even 52.75%).

## Baseline in one paragraph

On the validation window, v7.1 trails the ESPN close by 0.4411 margin-MAE points [0.2164, 0.6686] (close 12.13, v7.1 12.5711) and by 0.3722 total-MAE points [0.1806, 0.5746]. Its slope on the close residual is 0.056 [-0.088, 0.225] for spreads and -0.046 [-0.251, 0.145] for totals. Betting its side at 3+ points off the close (774 bets, hit 51.29%) returns -2.76% [-8.27, 3.48] fee-netted at 52.75 cents all-in. v5.2 minus v7.1 margin MAE is 0.4535 [0.2222, 0.6718] (descriptive).

## Train window (5166 games scored by both arms)

| Metric | v7.1 | v5.2 |
|---|---|---|
| margin_mae | 13.1539 | 13.6722 |
| margin_rmse | 16.5346 | 17.1954 |
| margin_bias | 0.0269 | 0.4722 |
| total_mae | 13.398 | 13.6671 |
| total_bias | 0.1317 | 0.2481 |
| ML Brier | 0.1648 | 0.17038 |
| ML log loss | 0.49356 | 0.50965 |

v5.2 minus v7.1 (positive = v7.1 better): margin MAE 0.5183 [0.3476, 0.6844], total MAE 0.269 [0.1619, 0.3775].

**Spread vs the ESPN close** (n lined 5065; close MAE 12.4321)

| Arm | MAE | MAE minus close [95% CI] | slope on close residual [95% CI] | corr | prob Brier at close |
|---|---|---|---|---|---|
| v71 | 13.1663 | 0.7342 [0.5484, 0.9415] | 0.110 [0.026, 0.191] | 0.035 | 0.26491 |
| v52 | 13.6739 | 1.2419 [1.0428, 1.4483] | 0.021 [-0.056, 0.098] | 0.008 | 0.27456 |

| Arm | edge >= | n | hit % | ROI net 50c | ROI net 51c (verdict) [95% CI] | ROI net 52c | ROI gross 51c | maker 49c |
|---|---|---|---|---|---|---|---|---|
| v71 | 3 pts | 2510 | 49.48 | -4.38% | -6.19% [-10.07, -2.29] | -7.94% | -2.98% | 0.98% |
| v71 | 7 pts | 807 | 50.19 | -3.02% | -4.86% [-11.52, 1.66] | -6.63% | -1.6% | 2.42% |
| v52 | 3 pts | 3142 | 49.46 | -4.43% | -6.24% [-9.7, -2.79] | -7.98% | -3.02% | 0.94% |
| v52 | 7 pts | 1342 | 50.22 | -2.95% | -4.79% [-10.26, 0.41] | -6.56% | -1.52% | 2.5% |

CFBD opener, 2021 on (n 1013): opener MAE 12.5879, close MAE 12.4731, v7.1 MAE 13.3024, v5.2 MAE 13.6592.

**Total vs the ESPN close** (n lined 4956; close MAE 13.033)

| Arm | MAE | MAE minus close [95% CI] | slope on close residual [95% CI] | corr | prob Brier at close |
|---|---|---|---|---|---|
| v71 | 13.3869 | 0.3539 [0.2394, 0.4694] | -0.009 [-0.159, 0.140] | 0.021 | 0.26007 |
| v52 | 13.6667 | 0.6338 [0.4856, 0.7837] | 0.005 [-0.125, 0.135] | 0.027 | 0.25 |

| Arm | edge >= | n | hit % | ROI net 50c | ROI net 51c (verdict) [95% CI] | ROI net 52c | ROI gross 51c | maker 49c |
|---|---|---|---|---|---|---|---|---|
| v71 | 3 pts | 2124 | 49.44 | -4.47% | -6.28% [-10.97, -1.91] | -8.02% | -3.07% | 0.89% |
| v71 | 7 pts | 444 | 49.32 | -4.69% | -6.49% [-15.63, 1.68] | -8.23% | -3.29% | 0.66% |
| v52 | 3 pts | 2790 | 49.68 | -4.0% | -5.82% [-9.34, -2.52] | -7.57% | -2.59% | 1.38% |
| v52 | 7 pts | 982 | 49.8 | -3.78% | -5.6% [-12.71, 1.5] | -7.35% | -2.36% | 1.63% |

CFBD opener, 2021 on (n 1014): opener MAE 12.4265, close MAE 12.1753, v7.1 MAE 12.6099, v5.2 MAE 12.8143.

## Validation window (1763 games scored by both arms)

| Metric | v7.1 | v5.2 |
|---|---|---|
| margin_mae | 12.5591 | 13.0126 |
| margin_rmse | 15.8866 | 16.4903 |
| margin_bias | -0.0385 | 0.1319 |
| total_mae | 12.7908 | 13.0428 |
| total_bias | -0.3234 | -1.0503 |
| ML Brier | 0.16531 | 0.1732 |
| ML log loss | 0.48948 | 0.51452 |

v5.2 minus v7.1 (positive = v7.1 better): margin MAE 0.4535 [0.2222, 0.6718], total MAE 0.2521 [0.1011, 0.4232].

**Spread vs the ESPN close** (n lined 1715; close MAE 12.13)

| Arm | MAE | MAE minus close [95% CI] | slope on close residual [95% CI] | corr | prob Brier at close |
|---|---|---|---|---|---|
| v71 | 12.5711 | 0.4411 [0.2164, 0.6686] | 0.056 [-0.088, 0.225] | 0.018 | 0.25962 |
| v52 | 13.0789 | 0.9488 [0.6779, 1.2142] | -0.051 [-0.167, 0.064] | -0.008 | 0.27198 |

| Arm | edge >= | n | hit % | ROI net 50c | ROI net 51c (verdict) [95% CI] | ROI net 52c | ROI gross 51c | maker 49c |
|---|---|---|---|---|---|---|---|---|
| v71 | 3 pts | 774 | 51.29 | -0.89% | -2.76% [-8.27, 3.48] | -4.57% | 0.57% | 4.68% |
| v71 | 7 pts | 194 | 52.58 | 1.6% | -0.33% [-12.27, 14.68] | -2.18% | 3.09% | 7.3% |
| v52 | 3 pts | 973 | 48.82 | -5.67% | -7.45% [-12.61, -1.86] | -9.17% | -4.28% | -0.37% |
| v52 | 7 pts | 371 | 47.44 | -8.33% | -10.07% [-19.5, -0.54] | -11.74% | -6.98% | -3.18% |

CFBD opener, 2021 on (n 1529): opener MAE 12.3237, close MAE 12.1635, v7.1 MAE 12.5821, v5.2 MAE 13.0341.

**Total vs the ESPN close** (n lined 1715; close MAE 12.5025)

| Arm | MAE | MAE minus close [95% CI] | slope on close residual [95% CI] | corr | prob Brier at close |
|---|---|---|---|---|---|
| v71 | 12.8747 | 0.3722 [0.1806, 0.5746] | -0.046 [-0.251, 0.145] | 0.014 | 0.25791 |
| v52 | 13.116 | 0.6135 [0.4129, 0.8321] | -0.038 [-0.264, 0.167] | 0.026 | 0.24998 |

| Arm | edge >= | n | hit % | ROI net 50c | ROI net 51c (verdict) [95% CI] | ROI net 52c | ROI gross 51c | maker 49c |
|---|---|---|---|---|---|---|---|---|
| v71 | 3 pts | 753 | 50.2 | -3.0% | -4.83% [-11.63, 1.43] | -6.6% | -1.57% | 2.45% |
| v71 | 7 pts | 165 | 52.73 | 1.89% | -0.04% [-15.48, 14.69] | -1.9% | 3.39% | 7.61% |
| v52 | 3 pts | 949 | 51.84 | 0.18% | -1.72% [-9.29, 4.9] | -3.54% | 1.65% | 5.8% |
| v52 | 7 pts | 291 | 49.14 | -5.04% | -6.84% [-18.59, 3.55] | -8.57% | -3.65% | 0.29% |

CFBD opener, 2021 on (n 1533): opener MAE 12.7029, close MAE 12.5404, v7.1 MAE 12.8885, v5.2 MAE 13.0828.

## Per season (train and validation rows only)

| Season | Window | n | v7.1 margin MAE | v5.2 margin MAE | close margin MAE (lined) | v7.1 margin MAE (lined) | v7.1 total MAE | v5.2 total MAE | close total MAE |
|---|---|---|---|---|---|---|---|---|---|
| 2016 | train | 798 | 14.061 | 14.354 | 12.63 | 14.074 | 13.55 | 13.695 | 13.271 |
| 2017 | train | 887 | 12.826 | 13.599 | 12.352 | 12.806 | 13.968 | 14.29 | 13.709 |
| 2018 | train | 898 | 12.882 | 13.712 | 12.497 | 12.985 | 13.528 | 13.944 | 12.805 |
| 2019 | train | 899 | 12.652 | 13.28 | 11.968 | 12.651 | 13.162 | 13.429 | 12.941 |
| 2020 | train | 568 | 13.135 | 13.34 | 12.702 | 13.131 | 13.891 | 14.228 | 13.728 |
| 2021 | train | 868 | 13.338 | 13.433 | 12.541 | 13.322 | 12.81 | 12.847 | 12.472 |
| 2022 | train | 248 | 13.609 | 14.614 | 12.532 | 13.617 | 12.186 | 12.796 | 11.583 |
| 2022 | validation | 658 | 12.319 | 12.644 | 12.045 | 12.238 | 12.735 | 13.108 | 12.382 |
| 2023 | validation | 927 | 12.548 | 13.002 | 12.062 | 12.598 | 12.92 | 13.077 | 12.617 |
| 2024 | validation | 178 | 13.503 | 14.428 | 12.877 | 13.792 | 12.324 | 12.626 | 12.338 |

## Reproduction checks

- v7.1 train_scores (n 5578): passed True; abs diffs {'margin_mae': 0.0, 'total_mae': 0.0, 'ml_brier': 0.0, 'ml_log_loss': 0.0, 'margin_log_score': 0.0}.
- v5 per-event (outcome-free, 1184 prior-season events): passed True; mu/tot mismatches 0, p mismatches 0, missing 0.

## Caveats

- CFBD values are current-revised (as_published_verified false)
- ESPN lines are closes with no timestamp; 2024 on is a single book
- every lined window 2016-2025 has been read before (v5 recheck, v6, v6.1, v6.2, v7, v7.1)
- v7.1 stage-2 was fit on <= 2022-11-11 and selected on 2022-11-12..2024-11-14: in-sample on part of the new validation window

Outcome join audit: n_joined 12507, max season 2024, max kickoff 2024-09-08T03:00:00Z, current-season rows 0.
