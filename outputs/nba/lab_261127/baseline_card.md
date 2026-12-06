# NBA lab 261127 - baseline card (quick-261127-3kr T1)

Rule `nba-baseline-rule-1` sha256 `6ff34210f65a6d1a`; descriptive baseline, no verdict tests.
Outcome join audit: n 14519, ET dates 2017-10-17 to 2026-04-12, seasons [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026] (2026-27 refused by the guard).

## Outcome-free ledger inventory (flat tier, 2026-27, no result / pnl / score field read)

| model | market | rows | keys | qualifying first sightings | rows per key | side flips | bucket changes | first-sighting buckets (<0 / 0-5 / 5-8 / 8-12 / 12+) | stored-vs-ask gap median / p95 |
|---|---|---|---|---|---|---|---|---|---|
| nba-anchor-v10 | spread | 321 | 75 | 75 | 4.28 | 16 of 45 | 17 | 70 / 4 / 1 / 0 / 0 | 0.05 / 0.08 cents |
| nba-anchor-v10 | total | 321 | 75 | 75 | 4.28 | 17 of 45 | 16 | 68 / 6 / 1 / 0 / 0 | 0.02 / 0.08 cents |
| nba-elo-trend-lr-v5 | moneyline | 751 | 107 | 107 | 7.02 | 0 of 107 | 29 | 51 / 31 / 13 / 8 / 4 | 0.02 / 0.08 cents |
| nba-spread-margin-v9 | spread | 931 | 167 | 167 | 5.57 | 21 of 140 | 57 | 21 / 58 / 20 / 27 / 41 | 0.02 / 0.08 cents |
| nba-total-margin-v9 | total | 728 | 142 | 142 | 5.13 | 20 of 117 | 57 | 42 / 62 / 15 / 19 / 4 | 0.02 / 0.08 cents |
| nba-total-margin-v9.2 | total | 193 | 36 | 36 | 5.36 | 3 of 33 | 9 | 16 / 20 / 0 / 0 / 0 | 0.02 / 0.08 cents |

## Baseline of the current implementation on prior seasons (close = benchmark, no capture time)

| window | n | v9 spread MAE (close) | MAE delta vs close [95%] | v9 RMSE (close) | cover Brier [95%] | corr vs close [95%] | lambda [95%] | v9.2 total MAE (close) | MAE delta [95%] | over Brier [95%] | lr-v5 Brier (close devig) | Brier delta [95%] | flags |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| season 2017-18 | 1230 | 9.90 (9.45) | 0.45 [0.26, 0.65] | 12.66 (12.23) | 0.2595 [0.2534, 0.2658] | 0.002 [-0.055, 0.056] | 0.040 [-0.161, 0.234] | 14.94 (14.42) | 0.52 [0.29, 0.75] | 0.2503 [0.2497, 0.2509] | 0.2172 (0.2037) n 1230 | 0.0135 [0.0081, 0.0191] | - |
| season 2018-19 | 1230 | 10.38 (9.92) | 0.45 [0.28, 0.63] | 13.32 (12.81) | 0.2602 [0.2549, 0.2656] | -0.022 [-0.077, 0.033] | -0.092 [-0.313, 0.128] | 14.93 (14.50) | 0.42 [0.17, 0.68] | 0.2501 [0.2495, 0.2508] | 0.2192 (0.2036) n 1230 | 0.0156 [0.0106, 0.0207] | - |
| season 2019-20 | 1058 | 10.16 (9.90) | 0.25 [0.02, 0.47] | 13.00 (12.76) | 0.2562 [0.2496, 0.2628] | 0.082 [0.025, 0.139] | 0.278 [0.092, 0.476] | 15.22 (14.86) | 0.37 [0.11, 0.63] | 0.2501 [0.2494, 0.2507] | 0.2179 (0.2107) n 1058 | 0.0072 [0.0002, 0.0139] | - |
| season 2020-21 | 1080 | 11.21 (10.70) | 0.51 [0.30, 0.71] | 14.27 (13.57) | 0.2637 [0.2574, 0.2701] | -0.039 [-0.096, 0.019] | -0.138 [-0.340, 0.063] | 14.81 (14.37) | 0.44 [0.21, 0.67] | 0.2502 [0.2496, 0.2508] | 0.2277 (0.2146) n 1080 | 0.0131 [0.0069, 0.0195] | - |
| season 2021-22 | 1228 | 11.14 (10.62) | 0.51 [0.29, 0.75] | 14.21 (13.61) | 0.2598 [0.2532, 0.2667] | -0.040 [-0.098, 0.022] | -0.120 [-0.335, 0.111] | 14.63 (14.13) | 0.50 [0.25, 0.74] | 0.2505 [0.2498, 0.2511] | 0.2223 (0.2090) n 1228 | 0.0133 [0.0072, 0.0194] | - |
| season 2022-23 | 1230 | 10.32 (9.76) | 0.56 [0.35, 0.75] | 13.03 (12.48) | 0.2638 [0.2583, 0.2695] | 0.020 [-0.038, 0.078] | 0.048 [-0.137, 0.232] | 14.58 (14.18) | 0.40 [0.20, 0.62] | 0.2500 [0.2495, 0.2506] | 0.2313 (0.2166) n 1230 | 0.0147 [0.0087, 0.0205] | - |
| season 2023-24 | 1231 | 11.07 (10.54) | 0.52 [0.32, 0.73] | 14.14 (13.57) | 0.2613 [0.2555, 0.2673] | -0.020 [-0.076, 0.034] | -0.077 [-0.286, 0.124] | 14.71 (14.23) | 0.49 [0.24, 0.74] | 0.2498 [0.2492, 0.2504] | 0.2144 (0.1984) n 1231 | 0.0160 [0.0109, 0.0212] | lr-v5 fit in-sample 56% |
| season 2024-25 | 1231 | 11.09 (10.53) | 0.56 [0.35, 0.78] | 14.15 (13.57) | 0.2631 [0.2566, 0.2700] | 0.001 [-0.053, 0.056] | 0.009 [-0.166, 0.194] | 14.80 (14.13) | 0.67 [0.40, 0.94] | 0.2506 [0.2499, 0.2513] | 0.2130 (0.1992) n 1231 | 0.0138 [0.0088, 0.0190] | lr-v5 fit in-sample 100% |
| season 2025-26 | 1231 | 11.46 (10.83) | 0.63 [0.42, 0.84] | 14.63 (13.88) | 0.2643 [0.2580, 0.2701] | -0.025 [-0.076, 0.028] | -0.078 [-0.246, 0.098] | 15.10 (14.54) | 0.56 [0.30, 0.81] | 0.2504 [0.2498, 0.2511] | 0.2077 (0.1947) n 1231 | 0.0130 [0.0080, 0.0180] | v9.2 shrink fit in-sample 62% |
| train | 6401 | 10.52 (10.09) | 0.42 [0.34, 0.52] | 13.45 (12.96) | 0.2597 [0.2570, 0.2623] | -0.000 [-0.025, 0.025] | 0.007 [-0.083, 0.097] | 14.84 (14.39) | 0.45 [0.35, 0.55] | 0.2503 [0.2500, 0.2505] | 0.2222 (0.2098) n 6401 | 0.0124 [0.0098, 0.0149] | - |
| validation | 2193 | 10.74 (10.18) | 0.55 [0.40, 0.71] | 13.66 (13.07) | 0.2621 [0.2577, 0.2665] | -0.009 [-0.049, 0.033] | -0.027 [-0.165, 0.112] | 14.84 (14.42) | 0.42 [0.25, 0.59] | 0.2498 [0.2493, 0.2502] | 0.2183 (0.2025) n 2193 | 0.0158 [0.0118, 0.0198] | lr-v5 fit in-sample 46% |
| holdout | 2155 | 11.45 (10.79) | 0.66 [0.50, 0.83] | 14.60 (13.89) | 0.2656 [0.2608, 0.2705] | -0.021 [-0.060, 0.019] | -0.063 [-0.192, 0.065] | 14.89 (14.23) | 0.66 [0.45, 0.86] | 0.2506 [0.2501, 0.2511] | 0.2097 (0.1953) n 2155 | 0.0144 [0.0107, 0.0182] | lr-v5 fit in-sample 43%, v9.2 shrink fit in-sample 35% |
| all | 10749 | 10.75 (10.25) | 0.50 [0.43, 0.57] | 13.73 (13.18) | 0.2614 [0.2593, 0.2634] | -0.007 [-0.026, 0.012] | -0.018 [-0.084, 0.048] | 14.85 (14.36) | 0.49 [0.41, 0.57] | 0.2502 [0.2500, 0.2504] | 0.2189 (0.2054) n 10749 | 0.0135 [0.0115, 0.0154] | lr-v5 fit in-sample 18%, v9.2 shrink fit in-sample 7% |
| prod-root all (2024-01-29 on) | 3008 | 11.34 (10.67) | 0.67 [0.53, 0.82] | 14.43 (13.69) | 0.2655 [0.2614, 0.2698] | -0.023 [-0.058, 0.012] | -0.068 [-0.180, 0.043] | 14.91 (14.27) | 0.64 [0.46, 0.82] | 0.2502 [0.2498, 0.2507] | 0.2119 (0.1966) n 3008 | 0.0153 [0.0120, 0.0188] | lr-v5 fit in-sample 59%, v9.2 shrink fit in-sample 25% |
| prod-root validation part | 853 | 11.08 (10.39) | 0.69 [0.42, 0.96] | 13.97 (13.18) | 0.2652 [0.2575, 0.2732] | -0.027 [-0.091, 0.038] | -0.083 [-0.277, 0.119] | 14.84 (14.35) | 0.49 [0.19, 0.81] | 0.2493 [0.2486, 0.2501] | 0.2177 (0.1998) n 853 | 0.0179 [0.0113, 0.0245] | lr-v5 fit in-sample 100% |
| prod-root holdout part | 2155 | 11.45 (10.79) | 0.66 [0.50, 0.83] | 14.61 (13.89) | 0.2657 [0.2609, 0.2707] | -0.021 [-0.060, 0.019] | -0.062 [-0.191, 0.067] | 14.93 (14.23) | 0.70 [0.49, 0.92] | 0.2506 [0.2501, 0.2512] | 0.2096 (0.1953) n 2155 | 0.0143 [0.0106, 0.0182] | lr-v5 fit in-sample 43%, v9.2 shrink fit in-sample 35% |

## Flat-stake proxy ROI of the model's side at the close (pushes excluded)

Taker cost pinned at 52.25 cents per $1 (ask 50.5 cents + fee); maker reference 49.5 cents (UNVERIFIED-MAKER-PREMISE); 0.06 fee sensitivity 52.0 cents. Moneyline is priced at the close devig probability + 0.5 cents + fee. A PROXY: the close has no capture time.

| window | market | edge filter | bets | hit rate | taker ROI [95%] | maker ref ROI | 0.06 ROI |
|---|---|---|---|---|---|---|---|
| train | v9_spread | edge>=0% | 5231 | 50.1% | -4.1% [-6.9%, -1.5%] | 1.2% | -3.7% |
| train | v9_spread | edge>=2% | 4325 | 50.3% | -3.7% [-6.8%, -0.7%] | 1.6% | -3.2% |
| train | v9_spread | edge>=5% | 3076 | 50.2% | -3.9% [-7.5%, -0.3%] | 1.5% | -3.4% |
| train | v92_total | edge>=0% | 178 | 46.1% | -11.8% [-25.6%, 2.1%] | -6.9% | -11.4% |
| train | v92_total | edge>=2% | 1 | 0.0% | -100.0% [-100.0%, -100.0%] | -100.0% | -100.0% |
| train | lr5_moneyline | edge>=0% | 5513 | 37.4% | -4.7% [-8.7%, -0.7%] | 3.1% | -4.1% |
| train | lr5_moneyline | edge>=2% | 4624 | 35.8% | -3.8% [-8.4%, 0.8%] | 4.5% | -3.2% |
| train | lr5_moneyline | edge>=5% | 3381 | 33.6% | -4.5% [-10.2%, 1.0%] | 4.2% | -3.9% |
| validation | v9_spread | edge>=0% | 1833 | 50.0% | -4.4% [-8.8%, -0.1%] | 1.0% | -3.9% |
| validation | v9_spread | edge>=2% | 1505 | 50.2% | -3.9% [-8.6%, 1.0%] | 1.5% | -3.4% |
| validation | v9_spread | edge>=5% | 1116 | 48.7% | -6.7% [-12.1%, -1.4%] | -1.5% | -6.3% |
| validation | v92_total | edge>=0% | 75 | 57.3% | 9.7% [-12.3%, 31.1%] | 15.8% | 10.3% |
| validation | v92_total | edge>=2% | 2 | 100.0% | 91.4% [91.4%, 91.4%] | 102.0% | 92.3% |
| validation | lr5_moneyline | edge>=0% | 1843 | 34.7% | -11.9% [-17.9%, -5.7%] | -4.7% | -11.4% |
| validation | lr5_moneyline | edge>=2% | 1525 | 32.9% | -12.8% [-19.9%, -5.8%] | -5.4% | -12.3% |
| validation | lr5_moneyline | edge>=5% | 1097 | 31.0% | -12.8% [-21.9%, -3.3%] | -5.0% | -12.2% |
| holdout | v9_spread | edge>=0% | 1819 | 48.3% | -7.5% [-11.8%, -3.2%] | -2.4% | -7.1% |
| holdout | v9_spread | edge>=2% | 1554 | 49.0% | -6.2% [-10.7%, -1.4%] | -0.9% | -5.7% |
| holdout | v9_spread | edge>=5% | 1180 | 49.6% | -5.1% [-10.6%, 0.2%] | 0.2% | -4.7% |
| holdout | v92_total | edge>=0% | 92 | 45.7% | -12.6% [-32.2%, 6.3%] | -7.8% | -12.2% |
| holdout | v92_total | edge>=2% | 3 | 33.3% | -36.2% [-100.0%, 91.4%] | -32.7% | -35.9% |
| holdout | lr5_moneyline | edge>=0% | 1846 | 34.8% | -12.2% [-18.7%, -5.4%] | -5.1% | -11.6% |
| holdout | lr5_moneyline | edge>=2% | 1552 | 32.7% | -14.2% [-21.3%, -6.9%] | -7.0% | -13.6% |
| holdout | lr5_moneyline | edge>=5% | 1156 | 31.1% | -16.0% [-24.4%, -7.5%] | -8.9% | -15.5% |
| all | v9_spread | edge>=0% | 8883 | 49.7% | -4.9% [-6.9%, -2.9%] | 0.4% | -4.4% |
| all | v9_spread | edge>=2% | 7384 | 50.0% | -4.3% [-6.6%, -1.9%] | 1.1% | -3.8% |
| all | v9_spread | edge>=5% | 5372 | 49.8% | -4.7% [-7.3%, -2.1%] | 0.6% | -4.3% |
| all | v92_total | edge>=0% | 345 | 48.4% | -7.4% [-17.6%, 3.1%] | -2.2% | -6.9% |
| all | v92_total | edge>=2% | 6 | 50.0% | -4.3% [-68.1%, 59.5%] | 1.0% | -3.8% |
| all | lr5_moneyline | edge>=0% | 9202 | 36.4% | -7.6% [-10.6%, -4.7%] | -0.1% | -7.1% |
| all | lr5_moneyline | edge>=2% | 7701 | 34.6% | -7.7% [-11.2%, -4.2%] | 0.2% | -7.1% |
| all | lr5_moneyline | edge>=5% | 5634 | 32.6% | -8.5% [-12.6%, -4.1%] | -0.3% | -7.9% |

## G1 reproduction gate

n 762 (expected 762); close RMSE spread 13.967 (target 13.967), total 18.183 (target 18.183), v9 spread 14.591 (target 14.591); pass = True.

## Notes

- Branch for target (a): `fallback` (history-depth parity, base_manifest.json). The season, train, validation, holdout and all windows come from the deep-history replay, labelled parity-FAIL: it does not reproduce production-root numbers within tolerance. The prod-root windows are the production-history view (2024-01-29 on).
- anchor-v10 proxy: NOT-COMPUTABLE for every season: the held ESPN archive stores per-book spread and total LINES but no spread or total prices, so no close devig lean exists for those markets. With lambda 0 the anchored probability at the anchor line is exactly 50% and the artifact takes its side from the raw model direction, so at the close its record is identical to the v9 / v9.2 side record at edge >= 0 (reported there, not as a separate model).
- In-sample flags: lr-v5 coefficients were fit on 2024-01-08 to 2025-06-22; the v9.2 shrink on 2025-11-03 to 2026-02-22; v9 hand-set constants (HCA, b2b) come from undocumented history.
- The served v9 availability term (live ESPN injuries) is not replayable and is absent here.

## What this replaces

The brief asked for a first-sighting fee-netted ROI baseline on settled 2026-27 ledger rows. The operator hard rule of 2026-11-27 forbids any test on settled current-season games, so it is replaced by the outcome-free ledger inventory above and this prior-season replay. No 2026-27 result, margin, total or settled status reached any number on this card.
