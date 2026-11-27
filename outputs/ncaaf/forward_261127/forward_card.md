# NCAAF forward read on settled 2026 games: result card (quick-261127-fwd-ncaaf-forward-read)

Synthetic: False. Status: OK. Rule sha256 3df67b188bb8. Prices in percent or cents only.

Shuffled plumbing: 0 of 10 (arm, seed) trials pass, share 0.00, status OK.

## Family (K = 2, Holm)

| Member | n | Estimate | 95% CI | Bound at alpha/K | p | Holm p | MDE | Verdict |
|---|---|---|---|---|---|---|---|---|
| F1 V6-A cover Brier improvement | 737 | 0.0161 | [0.0083, 0.0229] | lower 0.0083 | 0.0002 | 0.0005 | 0.0166 | CONFIRMED-FORWARD (PROVISIONAL) |
| F2 ARM B vs A, Brier(V6_A) - Brier(V6_B) | 737 (12 weeks) | 0.00018 | [-0.00036, 0.00066] | [-0.00045, 0.00070] | 0.4774 | 0.4774 | 0.00010 | NO-DIFFERENCE |

F2 date-clustered 95% CI [-0.00045, 0.00074]. Holm m = 4 sensitivity: F1 0.0010, F2 0.9548, margin_mae_AB 0.9548, total_mae_AB 0.5879.
Frozen V6 mean absolute shift of the cover probability: 10.82 points.

## D1 MAE on identical 2026 rows (points)

- margin (n 747): A 12.889, B 12.884, B0 12.891, v52 13.682, close 11.867
  - v52_minus_A: 0.794 [0.213, 1.361]
  - A_minus_close: 1.021 [0.603, 1.384]
  - v52_minus_close: 1.815 [1.066, 2.509]
  - A_minus_B: 0.005 [-0.024, 0.030]
  - A_minus_B0: -0.003 [-0.030, 0.021]
  - B_minus_close: 1.017 [0.611, 1.370]
- total (n 747): A 12.895, B 12.944, B0 12.940, v52 12.876, close 12.251
  - v52_minus_A: -0.019 [-0.292, 0.266]
  - A_minus_close: 0.644 [0.319, 1.001]
  - v52_minus_close: 0.625 [0.374, 0.949]
  - A_minus_B: -0.050 [-0.119, 0.019]
  - A_minus_B0: -0.045 [-0.111, 0.019]
  - B_minus_close: 0.693 [0.357, 1.082]
- A-vs-B margin MAE (|err A| - |err B|, all called, week-clustered): 0.002 [-0.028, 0.032], n 764, MDE 0.031, NO-DIFFERENCE (descriptive)
- A-vs-B total MAE (|err A| - |err B|, all called, week-clustered): -0.048 [-0.122, 0.025], n 764, MDE 0.064, NO-DIFFERENCE (descriptive)

Label: PROVISIONAL: the v7.1 holdout read of 2026-11-22 already scored these 2026 v7.1 margins.

## D2 structural rules on 2026 rows (descriptive)

| Rule | n bets | Hit % | All-in cents | ROI % | 95% CI | Lower at 0.05/16 | iid ROI MDE | Label |
|---|---|---|---|---|---|---|---|---|
| R1_spread_fbs_vs_fcs | 125 | 37.60 | 52.75 | -28.72 | [-42.69, -10.31] | -52.61 | 30.27 | NO-GO-DESCRIPTIVE |
| R1_total_fbs_vs_fcs | 125 | 56.00 | 52.75 | 6.16 | [-5.21, 19.04] | -11.90 | 30.27 | NO-GO-DESCRIPTIVE |
| R1_spread_g5_vs_g5 | | | | | | | | DATA-GAP |
| R1_total_g5_vs_g5 | | | | | | | | DATA-GAP |
| R1_spread_weeks_0_4 | 327 | 56.88 | 52.75 | 7.83 | [-1.28, 20.79] | -4.08 | 18.72 | NO-GO-DESCRIPTIVE |
| R1_total_weeks_0_4 | 331 | 46.83 | 52.75 | -11.23 | [-19.79, -3.37] | -25.03 | 18.60 | NO-GO-DESCRIPTIVE |
| R1_spread_postseason | 0 | n/a | n/a | n/a | n/a | n/a | n/a | INSUFFICIENT-N |
| R1_total_postseason | 0 | n/a | n/a | n/a | n/a | n/a | n/a | INSUFFICIENT-N |
| R1_spread_low_liquidity | 123 | 43.90 | 52.75 | -16.77 | [-26.67, -4.40] | -29.58 | 30.52 | NO-GO-DESCRIPTIVE |
| R1_total_low_liquidity | 123 | 54.47 | 52.75 | 3.26 | [-19.29, 21.99] | -30.16 | 30.52 | NO-GO-DESCRIPTIVE |
| R2_spread_fbs_vs_fcs | 100 | 55.00 | 52.75 | 4.27 | [-15.74, 21.24] | -24.53 | 33.84 | NO-GO-DESCRIPTIVE |
| R2_spread_g5_vs_g5 | | | | | | | | DATA-GAP |
| R2_spread_weeks_0_4 | 231 | 49.35 | 52.75 | -6.44 | [-15.35, 7.43] | -17.68 | 22.27 | NO-GO-DESCRIPTIVE |
| R2_spread_postseason | 0 | n/a | n/a | n/a | n/a | n/a | n/a | INSUFFICIENT-N |
| R2_spread_low_liquidity | 79 | 56.96 | 52.75 | 7.99 | [-11.98, 24.53] | -21.01 | 38.08 | INSUFFICIENT-N |
| C1_ml_vs_spread | 94 | 56.38 | 54.15 | 0.78 | [-18.62, 18.66] | -27.50 | 33.94 | INSUFFICIENT-N |

## D4 served first-sighting baseline (fee-netted, per tier and model)

| Tier | Model | Market | n | Dates | Hit % | Mean ask cents | All-in cents | ROI % | 95% CI |
|---|---|---|---|---|---|---|---|---|---|
| flat | cfb-structural-v2 | moneyline | 10 | 3 | 50.00 | 69.75 | 71.13 | -25.98 | n/a (< 5 dates) |
| flat | cfb-structural-v2 | spread | 10 | 3 | 70.00 | 51.35 | 53.10 | 33.13 | n/a (< 5 dates) |
| flat | cfb-structural-v2 | total | 8 | 3 | 12.50 | 50.38 | 52.12 | -76.30 | n/a (< 5 dates) |
| flat | cfb-structural-v3 | moneyline | 44 | 2 | 56.82 | 65.09 | 66.46 | -15.54 | n/a (< 5 dates) |
| flat | cfb-structural-v3 | spread | 36 | 2 | 50.00 | 50.53 | 52.27 | -3.87 | n/a (< 5 dates) |
| flat | cfb-structural-v3 | total | 35 | 2 | 48.57 | 50.71 | 52.46 | -7.89 | n/a (< 5 dates) |
| flat | cfb-structural-v4 | moneyline | 8 | 4 | 62.50 | 67.81 | 69.19 | -18.07 | n/a (< 5 dates) |
| flat | cfb-structural-v4 | spread | 8 | 4 | 37.50 | 50.75 | 52.50 | -29.28 | n/a (< 5 dates) |
| flat | cfb-structural-v4 | total | 7 | 4 | 28.57 | 50.00 | 51.75 | -43.70 | n/a (< 5 dates) |
| flat | cfb-structural-v5 | moneyline | 96 | 8 | 71.88 | 70.13 | 71.40 | 2.95 | [-31.00, 8.50] |
| flat | cfb-structural-v5 | spread | 102 | 8 | 55.88 | 50.12 | 51.87 | 7.52 | [-63.74, 20.72] |
| flat | cfb-structural-v5 | total | 104 | 8 | 46.15 | 50.37 | 52.11 | -11.43 | [-49.87, -1.33] |
| flat | cfb-structural-v5.1 | moneyline | 4 | 2 | 75.00 | 49.00 | 50.21 | 42.83 | n/a (< 5 dates) |
| flat | cfb-structural-v5.1 | spread | 3 | 2 | 33.33 | 50.67 | 52.42 | -35.59 | n/a (< 5 dates) |
| flat | cfb-structural-v5.1 | total | 3 | 2 | 100.00 | 50.00 | 51.75 | 93.29 | n/a (< 5 dates) |
| flat | cfb-structural-v5.2 | moneyline | 3 | 2 | 66.67 | 74.33 | 75.62 | -13.20 | n/a (< 5 dates) |
| flat | cfb-structural-v5.2 | spread | 5 | 2 | 60.00 | 49.80 | 51.55 | 17.86 | n/a (< 5 dates) |
| flat | cfb-structural-v5.2 | total | 4 | 2 | 75.00 | 50.00 | 51.75 | 44.96 | n/a (< 5 dates) |
| flat | cfb-structural-v6.2 | moneyline | 62 | 3 | 30.65 | 32.45 | 33.70 | 8.51 | n/a (< 5 dates) |
| flat | cfb-structural-v6.2 | spread | 68 | 3 | 48.53 | 49.48 | 51.23 | -5.46 | n/a (< 5 dates) |
| flat | cfb-structural-v6.2 | total | 63 | 3 | 57.14 | 50.21 | 51.96 | 9.87 | n/a (< 5 dates) |
| flat | cfb-structural-v7 | moneyline | 16 | 1 | 43.75 | 43.19 | 44.36 | 12.10 | n/a (< 5 dates) |
| flat | cfb-structural-v7 | spread | 16 | 1 | 50.00 | 49.72 | 51.47 | -4.60 | n/a (< 5 dates) |
| flat | cfb-structural-v7 | total | 16 | 1 | 18.75 | 50.25 | 52.00 | -63.99 | n/a (< 5 dates) |
| flat | cfb-structural-v7.1 | moneyline | 3 | 2 | 66.67 | 37.33 | 38.63 | 51.20 | n/a (< 5 dates) |
| flat | cfb-structural-v7.1 | spread | 4 | 2 | 25.00 | 50.50 | 52.25 | -51.69 | n/a (< 5 dates) |
| flat | cfb-structural-v7.1 | total | 3 | 2 | 33.33 | 51.00 | 52.75 | -35.59 | n/a (< 5 dates) |
| main | cfb-structural-v2 | spread | 3 | 2 | 66.67 | 51.67 | 53.41 | 22.55 | n/a (< 5 dates) |
| main | cfb-structural-v2 | total | 4 | 2 | 25.00 | 49.50 | 51.25 | -52.61 | n/a (< 5 dates) |
| main | cfb-structural-v3 | moneyline | 10 | 1 | 50.00 | 58.50 | 60.15 | -22.93 | n/a (< 5 dates) |
| main | cfb-structural-v3 | spread | 22 | 2 | 50.00 | 50.68 | 52.43 | -3.62 | n/a (< 5 dates) |
| main | cfb-structural-v3 | total | 14 | 1 | 42.86 | 50.43 | 52.18 | -17.66 | n/a (< 5 dates) |
| main | cfb-structural-v4 | moneyline | 1 | 1 | 0.00 | 53.00 | 54.74 | -100.00 | n/a (< 5 dates) |
| main | cfb-structural-v4 | spread | 4 | 3 | 25.00 | 50.25 | 52.00 | -51.22 | n/a (< 5 dates) |
| main | cfb-structural-v4 | total | 1 | 1 | 0.00 | 51.00 | 52.75 | -100.00 | n/a (< 5 dates) |
| main | cfb-structural-v5 | moneyline | 17 | 6 | 58.82 | 65.26 | 66.72 | -14.65 | [-35.66, 13.77] |
| main | cfb-structural-v5 | spread | 31 | 5 | 54.84 | 49.98 | 51.73 | 6.54 | [-19.75, 28.56] |
| main | cfb-structural-v5 | total | 31 | 7 | 38.71 | 50.52 | 52.27 | -25.54 | [-100.00, 1.90] |
| main | cfb-structural-v5.2 | moneyline | 2 | 1 | 50.00 | 67.50 | 69.04 | -27.06 | n/a (< 5 dates) |
| main | cfb-structural-v5.2 | spread | 2 | 1 | 50.00 | 49.00 | 50.75 | 1.53 | n/a (< 5 dates) |

Skipped: {'graded_on_snapshot_contract_orientation_disagree': 4, 'identity_mismatch': 25, 'ask_unrecovered': 28, 'no_final_score': 177}.

## D5 arm ROI on ledger opportunities

- bet_spread: opportunities 95; A 47 bets ROI -26.65%; B 45 bets ROI -23.39%; paired B - A per opportunity 0.0211 [0.0000, 0.0234]
- bet_total: opportunities 90; A 41 bets ROI -29.91%; B 47 bets ROI -26.59%; paired B - A per opportunity -0.0026 [-0.0500, 0.1078]
- betv6_spread: opportunities 95; A 17 bets ROI -4.03%; B 13 bets ROI -4.97%; paired B - A per opportunity 0.0004 [0.0000, 0.0007]
## B0 (pre-season refit on <= 2025, held fixed): V6 cover Brier, week-clustered (descriptive)

- A_minus_B0: 0.00016 [-0.00014, 0.00043] (n 737, 12 weeks)
- B0_minus_B: 0.00002 [-0.00024, 0.00026] (n 737, 12 weeks)

Quote identity (first sightings): ask_recovered 1085, match:agree 1056, match:disagree 4, mismatch:n/a 25, no_record_id 0, no_snapshot:n/a 28, record_found 1085, rows 1113.

Outcome cross-check (v5 replay vs games.jsonl): overlap 499, margin mismatches 0, total mismatches 0.

