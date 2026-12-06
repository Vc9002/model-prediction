# linecorr 2026 result card

| Model | n | Margin MAE | Margin RMSE | Margin bias | Total MAE | Total RMSE | Total bias | Winner acc % | ML Brier | Cover Brier | Over Brier |
|---|---|---|---|---|---|---|---|---|---|---|---|
| served v5.2 (v5 engine) | 764 | 13.74 | 17.17 | 2.51 | 12.91 | 16.04 | -0.88 | 73.7 | 0.1727 | 0.2830 | 0.2500 |
| v7.1 | 764 | 12.93 | 16.16 | -1.53 | 12.90 | 15.91 | -0.28 | 74.5 | 0.1618 | 0.2664 | 0.2614 |
| close (line, correction zero) | 747 | 11.87 | 14.96 | 0.70 | 12.25 | 15.28 | 0.56 | 78.2 | 0.1496 | 0.2500 | 0.2500 |
| candidate (close + correction) | 747 | 11.87 | 14.96 | 0.85 | 12.29 | 15.32 | 0.11 | 78.3 | 0.1491 | 0.2499 | 0.2509 |
| train base rate | 737 |  |  |  |  |  |  |  |  | 0.2505 | 0.2501 |
| served v5.2, lined games | 747 | 13.68 | 17.05 | 2.49 | 12.88 | 16.03 | -1.00 | 73.8 | 0.1714 | 0.2830 | 0.2500 |
| v7.1, lined games | 747 | 12.89 | 16.06 | -1.68 | 12.89 | 15.92 | -0.33 | 74.7 | 0.1610 | 0.2664 | 0.2614 |

| Family member | n | Estimate | 95% CI week | Holm p | MDE | Verdict |
|---|---|---|---|---|---|---|
| M1_margin_mae_vs_close | 747 | -0.0074 | [-0.0376, 0.0178] | 1.000 | 0.0538 | NO-DIFFERENCE |
| M2_total_mae_vs_close | 747 | -0.0348 | [-0.1168, 0.0383] | 1.000 | 0.1154 | NO-DIFFERENCE |
| M3_cover_brier_vs_50 | 737 | 0.0001 | [-0.0007, 0.0009] | 1.000 | 0.0017 | NO-DIFFERENCE |
| M4_over_brier_vs_50 | 747 | -0.0009 | [-0.0027, 0.0007] | 1.000 | 0.0027 | NO-DIFFERENCE |
| M5_cover_brier_vs_base_rate | 737 | 0.0006 | [-0.0002, 0.0015] | 0.864 | 0.0016 | NO-DIFFERENCE |
| M6_over_brier_vs_base_rate | 747 | -0.0008 | [-0.0036, 0.0017] | 1.000 | 0.0038 | NO-DIFFERENCE |

| PnL rule | n | W-L-P | Units net | ROI net % | 95% CI game | ROI MDE |
|---|---|---|---|---|---|---|
| LOOK-AHEAD close CONTROL correction zero moneyline | 37 | 12-25-0 | -16.56 | -44.8 | [-71.0, -14.6] | 42 |
| LOOK-AHEAD close CONTROL correction zero spread | 23 | 10-13-0 | -3.80 | -16.5 | [-51.1, 24.5] | 57 |
| LOOK-AHEAD close CONTROL correction zero total | 11 | 5-6-0 | -1.37 | -12.4 | [-65.5, 41.3] | 85 |
| LOOK-AHEAD close candidate moneyline | 41 | 13-28-0 | -18.05 | -44.0 | [-70.3, -13.8] | 40 |
| LOOK-AHEAD close candidate spread | 33 | 17-16-0 | -0.14 | -0.4 | [-35.0, 30.1] | 48 |
| LOOK-AHEAD close candidate total | 30 | 17-13-0 | 2.71 | 9.0 | [-23.4, 41.4] | 50 |
| Main-tier as served (same rule) moneyline | 29 | 15-14-0 | -6.67 | -23.0 | [-51.3, 4.9] | 40 |
| Main-tier as served (same rule) spread | 56 | 28-28-0 | -1.98 | -3.5 | [-28.2, 21.0] | 37 |
| Main-tier as served (same rule) total | 52 | 19-33-0 | -15.57 | -29.9 | [-54.7, -5.7] | 36 |
| PIT CONTROL correction zero moneyline | 38 | 16-22-0 | 0.46 | 1.2 | [-45.8, 56.7] | 74 |
| PIT CONTROL correction zero spread | 31 | 18-13-0 | 3.49 | 11.3 | [-21.0, 43.8] | 48 |
| PIT CONTROL correction zero total | 27 | 8-19-0 | -11.50 | -42.6 | [-71.6, -6.8] | 49 |
| PIT candidate moneyline | 41 | 14-27-0 | -7.29 | -17.8 | [-57.3, 36.6] | 68 |
| PIT candidate spread | 34 | 20-14-0 | 4.54 | 13.3 | [-20.1, 45.4] | 46 |
| PIT candidate total | 41 | 15-26-0 | -12.04 | -29.4 | [-57.6, -0.7] | 41 |
| flat 50% control spread | 25 | 13-12-0 | 1.65 | 6.6 | [-32.1, 46.2] | 59 |
| flat 50% control total | 6 | 1-5-0 | -3.99 | -66.5 | [-100.0, 0.5] | 94 |
| raw v7.1 moneyline | 83 | 33-50-0 | 2.71 | 3.3 | [-41.4, 66.7] | 79 |
| raw v7.1 spread | 92 | 43-49-0 | -9.21 | -10.0 | [-30.2, 9.6] | 28 |
| raw v7.1 total | 86 | 36-50-0 | -16.97 | -19.7 | [-39.8, 0.5] | 29 |
