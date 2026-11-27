# NCAAF 2026 PnL (descriptive, addendum-2)

Synthetic: False. 1 unit flat per first-sighting key at the recovered Polymarket ask, net of the 0.07 p (1 - p) taker fee. Prices in percent or cents.

## Model and feature rules on cohort keys (ARM A frozen through 2025 vs ARM B weekly refit; margin pmf held at ARM A in B)

| Rule | Arm | n bets | W-L-P | Units net | ROI net % | ROI gross % | 95% CI week | 95% CI game | ROI MDE pts |
|---|---|---|---|---|---|---|---|---|---|
| v7.1 raw, spread | A | 47 | 18-29-0 | -12.52 | -26.6 | -24.1 | [-69.8, -18.0] (4 wk) | [-51.9, 1.6] | 38.5 |
| v7.1 raw, spread | B | 45 | 18-27-0 | -10.52 | -23.4 | -20.7 | [-69.8, -14.7] (4 wk) | [-49.8, 3.8] | 39.7 |
| v7.1 raw, total | A | 41 | 15-26-0 | -12.26 | -29.9 | -27.5 | [-43.7, -15.7] (4 wk) | [-57.8, -1.8] | 40.9 |
| v7.1 raw, total | B | 47 | 18-29-0 | -12.50 | -26.6 | -24.0 | [-44.8, -18.2] (4 wk) | [-51.4, 1.7] | 38.5 |
| v7.1 raw, ML | A | 38 | 18-20-0 | -6.51 | -17.1 | -14.6 | [-35.1, 22.6] (3 wk) | [-45.2, 13.4] | 42.4 |
| v7.1 raw, ML | B | 37 | 17-20-0 | -6.76 | -18.3 | -15.7 | [-35.1, 22.6] (3 wk) | [-47.5, 12.8] | 43.4 |
| V6 beta, spread (PROVISIONAL passer; F1 CONFIRMED-FORWARD) | A | 17 | 8-9-0 | -0.69 | -4.0 | -0.5 | [-9.0, 1.5] (2 wk) | [-52.1, 43.9] | 71.3 |
| V6 beta, spread (PROVISIONAL passer; F1 CONFIRMED-FORWARD) | B | 13 | 6-7-0 | -0.65 | -5.0 | -1.4 | [-11.1, 2.2] (2 wk) | [-53.0, 44.0] | 83.0 |
| V6 isotonic, total | A | 8 | 1-7-0 | -6.03 | -75.4 | -74.5 | [-100.0, -60.6] (2 wk) | [-100.0, -26.1] | 69.0 |
| V6 isotonic, total | B | 10 | 2-8-0 | -6.06 | -60.6 | -59.2 | [-100.0, 97.0] (3 wk) | [-100.0, -1.5] | 73.6 |
| V6 beta, ML | A | 49 | 28-21-0 | -4.78 | -9.8 | -7.3 | [-19.1, 25.2] (4 wk) | [-33.0, 15.0] | 34.1 |
| V6 beta, ML | B | 48 | 27-21-0 | -5.62 | -11.7 | -9.4 | [-22.9, 25.2] (4 wk) | [-34.7, 12.3] | 34.5 |
| V5 week-calibrated margin, spread (improved) | A | 44 | 20-24-0 | -5.71 | -13.0 | -10.0 | [-38.8, -6.3] (4 wk) | [-39.7, 16.4] | 40.8 |
| V5 week-calibrated margin, spread (improved) | B | 44 | 18-26-0 | -9.34 | -21.2 | -18.5 | [-69.8, -5.6] (4 wk) | [-47.8, 7.3] | 40.5 |
| V5 week-calibrated margin, ML (improved) | A | 43 | 22-21-0 | -6.61 | -15.4 | -12.9 | [-32.7, 25.2] (4 wk) | [-40.9, 12.4] | 38.2 |
| V5 week-calibrated margin, ML (improved) | B | 40 | 20-20-0 | -6.24 | -15.6 | -13.1 | [-35.1, 19.2] (3 wk) | [-42.1, 13.6] | 40.4 |
| V7 pace x ppd, total (improved) | A | 44 | 17-27-0 | -11.32 | -25.7 | -23.1 | [-44.8, -15.7] (4 wk) | [-52.1, 1.5] | 40.0 |
| V7 pace x ppd, total (improved) | B | 48 | 18-30-0 | -13.50 | -28.1 | -25.6 | [-47.3, -18.2] (4 wk) | [-52.4, -2.9] | 37.9 |
| V5 vs close, spread, 1 point (improved) | A | 14 | 5-9-0 | -4.54 | -32.4 | -30.1 | [-36.8, -29.1] (2 wk) | [-73.2, 21.4] | 70.5 |
| V5 vs close, spread, 1 point (improved) | B | 13 | 5-8-0 | -3.54 | -27.2 | -24.7 | [-100.0, -5.2] (3 wk) | [-71.1, 17.5] | 74.5 |
| V7 vs close, total, 1 point (improved) | A | 16 | 10-6-0 | 2.93 | 18.3 | 22.4 | [-35.6, 89.6] (3 wk) | [-29.1, 65.0] | 66.3 |
| V7 vs close, total, 1 point (improved) | B | 28 | 14-14-0 | -1.38 | -4.9 | -1.6 | [-35.6, 13.4] (4 wk) | [-39.2, 29.5] | 51.3 |

## Paired A vs B (units)

| Rule | Both bet: n, A, B, B - A | Only A: n, units | Only B: n, units | Per key B - A total [95% CI week, per key] |
|---|---|---|---|---|
| v7.1 raw, spread | 45, -10.52, -10.52, +0.00 | 2, -2.00 | 0, 0.00 | 2.00 [0.000, 0.027] |
| v7.1 raw, total | 40, -11.26, -11.26, +0.00 | 1, -1.00 | 7, -1.23 | -0.23 [-0.080, 0.018] |
| v7.1 raw, ML | 37, -6.76, -6.76, +0.00 | 1, 0.25 | 0, 0.00 | -0.25 [-0.007, 0.000] |
| V6 beta, spread (PROVISIONAL passer; F1 CONFIRMED-FORWARD) | 13, -0.65, -0.65, +0.00 | 4, -0.04 | 0, 0.00 | 0.04 [0.000, 0.001] |
| V6 isotonic, total | 4, -4.00, -4.00, +0.00 | 4, -2.03 | 6, -2.06 | -0.03 [-0.027, 0.155] |
| V6 beta, ML | 47, -5.85, -5.85, +0.00 | 2, 1.07 | 1, 0.23 | -0.84 [-0.015, 0.000] |
| V5 week-calibrated margin, spread (improved) | 41, -6.34, -6.34, +0.00 | 3, 0.62 | 3, -3.00 | -3.62 [-0.138, 0.005] |
| V5 week-calibrated margin, ML (improved) | 40, -6.24, -6.24, +0.00 | 3, -0.37 | 0, 0.00 | 0.37 [-0.061, 0.024] |
| V7 pace x ppd, total (improved) | 42, -11.18, -11.18, +0.00 | 2, -0.14 | 6, -2.31 | -2.17 [-0.028, 0.000] |
| V5 vs close, spread, 1 point (improved) | 12, -2.54, -2.54, +0.00 | 2, -2.00 | 1, -1.00 | 1.00 [-0.105, 0.048] |
| V7 vs close, total, 1 point (improved) | 16, 2.93, 2.93, +0.00 | 0, 0.00 | 12, -4.31 | -4.31 [-0.111, -0.004] |

## Served baseline (each model's own first sightings, as actually bet)

| Rule | Arm | n bets | W-L-P | Units net | ROI net % | ROI gross % | 95% CI week | 95% CI game | ROI MDE pts |
|---|---|---|---|---|---|---|---|---|---|
| flat cfb-structural-v2 moneyline | served | 10 | 5-5-0 | -2.60 | -26.0 | -24.2 | n/a (1 wk) | [-70.8, 23.8] | 72.5 |
| flat cfb-structural-v2 spread | served | 10 | 7-3-0 | 3.31 | 33.1 | 37.7 | n/a (1 wk) | [-16.3, 84.3] | 81.6 |
| flat cfb-structural-v2 total | served | 8 | 1-7-0 | -6.10 | -76.3 | -75.5 | n/a (1 wk) | [-100.0, -28.9] | 66.4 |
| flat cfb-structural-v3 moneyline | served | 44 | 25-19-0 | -6.84 | -15.5 | -13.5 | [-18.0, 91.4] (2 wk) | [-39.6, 8.8] | 35.0 |
| flat cfb-structural-v3 spread | served | 36 | 18-18-0 | -1.39 | -3.9 | -0.5 | [-6.8, 97.0] (2 wk) | [-32.6, 26.9] | 45.6 |
| flat cfb-structural-v3 total | served | 35 | 17-18-0 | -2.76 | -7.9 | -4.7 | [-10.8, 89.6] (2 wk) | [-40.1, 24.5] | 45.6 |
| flat cfb-structural-v4 moneyline | served | 8 | 5-3-0 | -1.45 | -18.1 | -16.6 | [-21.9, -11.6] (2 wk) | [-66.9, 23.0] | 68.3 |
| flat cfb-structural-v4 spread | served | 8 | 3-5-0 | -2.34 | -29.3 | -26.9 | [-39.7, -23.1] (2 wk) | [-100.0, 40.1] | 96.7 |
| flat cfb-structural-v4 total | served | 7 | 2-5-0 | -3.06 | -43.7 | -41.7 | [-100.0, -1.5] (2 wk) | [-100.0, 12.6] | 101.8 |
| flat cfb-structural-v5.1 moneyline | served | 4 | 3-1-0 | 1.71 | 42.8 | 47.7 | n/a (1 wk) | [-41.1, 207.7] | 177.6 |
| flat cfb-structural-v5.1 spread | served | 3 | 1-2-0 | -1.07 | -35.6 | -33.3 | n/a (1 wk) | [-100.0, 93.2] | 180.5 |
| flat cfb-structural-v5.1 total | served | 3 | 3-0-0 | 2.80 | 93.3 | 100.1 | n/a (1 wk) | [89.6, 97.0] | 6.0 |
| flat cfb-structural-v5.2 moneyline | served | 3 | 2-1-0 | -0.40 | -13.2 | -11.7 | n/a (1 wk) | [-100.0, 45.9] | 124.2 |
| flat cfb-structural-v5.2 spread | served | 5 | 3-2-0 | 0.89 | 17.9 | 22.1 | n/a (1 wk) | [-3.4, 97.0] | 134.8 |
| flat cfb-structural-v5.2 total | served | 4 | 3-1-0 | 1.80 | 45.0 | 50.0 | n/a (1 wk) | [-5.2, 97.0] | 135.4 |
| flat cfb-structural-v5 moneyline | served | 96 | 69-27-0 | 2.83 | 3.0 | 5.2 | [0.5, 4.0] (2 wk) | [-12.1, 17.8] | 20.8 |
| flat cfb-structural-v5 spread | served | 102 | 57-45-0 | 7.67 | 7.5 | 11.3 | [-16.2, 17.4] (2 wk) | [-10.9, 25.0] | 26.7 |
| flat cfb-structural-v5 total | served | 104 | 48-56-0 | -11.89 | -11.4 | -8.4 | [-23.4, -6.6] (2 wk) | [-28.6, 5.4] | 26.4 |
| flat cfb-structural-v6.2 moneyline | served | 62 | 19-43-0 | 5.28 | 8.5 | 14.0 | [2.6, 8.8] (2 wk) | [-49.3, 92.7] | 104.7 |
| flat cfb-structural-v6.2 spread | served | 68 | 33-35-0 | -3.71 | -5.5 | -2.1 | [-7.4, 19.4] (2 wk) | [-23.9, 12.7] | 33.4 |
| flat cfb-structural-v6.2 total | served | 63 | 36-27-0 | 6.22 | 9.9 | 13.7 | [-35.6, 12.1] (2 wk) | [-9.8, 28.5] | 33.9 |
| flat cfb-structural-v7.1 moneyline | served | 3 | 2-1-0 | 1.54 | 51.2 | 57.3 | n/a (1 wk) | [-100.0, 207.7] | 249.0 |
| flat cfb-structural-v7.1 spread | served | 4 | 1-3-0 | -2.07 | -51.7 | -50.0 | n/a (1 wk) | [-100.0, -3.4] | 135.3 |
| flat cfb-structural-v7.1 total | served | 3 | 1-2-0 | -1.07 | -35.6 | -33.3 | n/a (1 wk) | [-100.0, 93.2] | 180.5 |
| flat cfb-structural-v7 moneyline | served | 16 | 7-9-0 | 1.94 | 12.1 | 17.0 | n/a (1 wk) | [-69.7, 143.1] | 170.6 |
| flat cfb-structural-v7 spread | served | 16 | 8-8-0 | -0.74 | -4.6 | -1.3 | n/a (1 wk) | [-52.4, 43.2] | 69.0 |
| flat cfb-structural-v7 total | served | 16 | 3-13-0 | -10.24 | -64.0 | -62.7 | n/a (1 wk) | [-100.0, -27.5] | 54.2 |
| main cfb-structural-v2 spread | served | 3 | 2-1-0 | 0.68 | 22.6 | 26.6 | n/a (1 wk) | [-100.0, 91.4] | 172.1 |
| main cfb-structural-v2 total | served | 4 | 1-3-0 | -2.10 | -52.6 | -51.0 | n/a (1 wk) | [-100.0, 42.2] | 132.8 |
| main cfb-structural-v3 moneyline | served | 10 | 5-5-0 | -2.29 | -22.9 | -21.0 | n/a (1 wk) | [-69.6, 25.1] | 72.9 |
| main cfb-structural-v3 spread | served | 22 | 11-11-0 | -0.80 | -3.6 | -0.3 | [-8.4, 97.0] (2 wk) | [-46.7, 33.4] | 59.0 |
| main cfb-structural-v3 total | served | 14 | 6-8-0 | -2.47 | -17.7 | -14.8 | n/a (1 wk) | [-60.4, 36.0] | 73.9 |
| main cfb-structural-v4 moneyline | served | 1 | 0-1-0 | -1.00 | -100.0 | -100.0 | n/a (1 wk) | n/a | n/a |
| main cfb-structural-v4 spread | served | 4 | 1-3-0 | -2.05 | -51.2 | -49.5 | [-100.0, -35.0] (2 wk) | [-100.0, 46.3] | 136.7 |
| main cfb-structural-v4 total | served | 1 | 0-1-0 | -1.00 | -100.0 | -100.0 | n/a (1 wk) | n/a | n/a |
| main cfb-structural-v5.2 moneyline | served | 2 | 1-1-0 | -0.54 | -27.1 | -25.4 | n/a (1 wk) | [-100.0, 45.9] | 204.4 |
| main cfb-structural-v5.2 spread | served | 2 | 1-1-0 | 0.03 | 1.5 | 5.3 | n/a (1 wk) | n/a | 284.5 |
| main cfb-structural-v5 moneyline | served | 17 | 10-7-0 | -2.49 | -14.6 | -12.7 | [-36.8, -2.6] (2 wk) | [-50.4, 20.1] | 52.1 |
| main cfb-structural-v5 spread | served | 31 | 17-14-0 | 2.03 | 6.5 | 10.3 | [-17.2, 13.5] (2 wk) | [-26.1, 39.1] | 49.5 |
| main cfb-structural-v5 total | served | 31 | 12-19-0 | -7.92 | -25.5 | -22.9 | [-36.0, -21.3] (2 wk) | [-56.6, 5.5] | 47.9 |

## Structural rules (n > 0)

| Rule | Arm | n bets | W-L-P | Units net | ROI net % | ROI gross % | 95% CI week | 95% CI game | ROI MDE pts |
|---|---|---|---|---|---|---|---|---|---|
| C1_ml_vs_spread | model_free | 1 | 1-0-0 | 0.29 | 28.6 | 30.7 | n/a (1 wk) | n/a | n/a |
| R1_spread_low_liquidity | model_free | 2 | 1-1-0 | -0.10 | -5.2 | -2.0 | n/a (1 wk) | [-100.0, 89.6] | 265.6 |
| R1_total_low_liquidity | model_free | 3 | 1-2-0 | -1.10 | -36.8 | -34.6 | n/a (1 wk) | [-100.0, 89.6] | 177.0 |
| R2_spread_low_liquidity | A | 1 | 0-1-0 | -1.00 | -100.0 | -100.0 | n/a (1 wk) | n/a | n/a |
| R2_spread_low_liquidity | B | 1 | 0-1-0 | -1.00 | -100.0 | -100.0 | n/a (1 wk) | n/a | n/a |

## Cumulative units by ISO week (net)

- v7.1 raw, spread A: 2026-W43 -3.94, 2026-W45 -4.13, 2026-W46 -8.52, 2026-W47 -12.52
- v7.1 raw, spread B: 2026-W43 -2.94, 2026-W45 -3.13, 2026-W46 -6.52, 2026-W47 -10.52
- v7.1 raw, total A: 2026-W43 -4.83, 2026-W45 -5.83, 2026-W46 -12.20, 2026-W47 -12.26
- v7.1 raw, total B: 2026-W43 -4.03, 2026-W45 -5.03, 2026-W46 -11.44, 2026-W47 -12.50
- v7.1 raw, ML A: 2026-W43 -7.36, 2026-W46 -6.74, 2026-W47 -6.51
- v7.1 raw, ML B: 2026-W43 -7.36, 2026-W46 -6.99, 2026-W47 -6.76
- V6 beta, spread (PROVISIONAL passer; F1 CONFIRMED-FORWARD) A: 2026-W43 +0.12, 2026-W46 -0.69
- V6 beta, spread (PROVISIONAL passer; F1 CONFIRMED-FORWARD) B: 2026-W43 +0.13, 2026-W46 -0.65
- V6 isotonic, total A: 2026-W43 -3.00, 2026-W46 -6.03
- V6 isotonic, total B: 2026-W43 -4.00, 2026-W46 -8.00, 2026-W47 -6.06
- V6 beta, ML A: 2026-W43 -5.53, 2026-W45 -5.05, 2026-W46 -5.31, 2026-W47 -4.78
- V6 beta, ML B: 2026-W43 -6.37, 2026-W45 -5.89, 2026-W46 -6.14, 2026-W47 -5.62
- V5 week-calibrated margin, spread (improved) A: 2026-W43 -0.94, 2026-W45 -1.13, 2026-W46 -3.57, 2026-W47 -5.71
- V5 week-calibrated margin, spread (improved) B: 2026-W43 -0.70, 2026-W45 -0.89, 2026-W46 -5.34, 2026-W47 -9.34
- V5 week-calibrated margin, ML (improved) A: 2026-W43 -7.36, 2026-W45 -6.88, 2026-W46 -7.14, 2026-W47 -6.61
- V5 week-calibrated margin, ML (improved) B: 2026-W43 -7.36, 2026-W46 -6.62, 2026-W47 -6.24
- V7 pace x ppd, total (improved) A: 2026-W43 -2.86, 2026-W45 -3.86, 2026-W46 -10.26, 2026-W47 -11.32
- V7 pace x ppd, total (improved) B: 2026-W43 -4.03, 2026-W45 -5.03, 2026-W46 -12.44, 2026-W47 -13.50
- V5 vs close, spread, 1 point (improved) A: 2026-W43 -2.33, 2026-W46 -4.54
- V5 vs close, spread, 1 point (improved) B: 2026-W43 -2.33, 2026-W45 -3.33, 2026-W46 -3.54
- V7 vs close, total, 1 point (improved) A: 2026-W43 +3.10, 2026-W44 +4.00, 2026-W46 +2.93
- V7 vs close, total, 1 point (improved) B: 2026-W43 -0.00, 2026-W44 +0.89, 2026-W45 -0.11, 2026-W46 -1.38
- served flat cfb-structural-v3 moneyline: 2026-W43 -7.75, 2026-W44 -6.84
- served flat cfb-structural-v3 spread: 2026-W43 -2.37, 2026-W44 -1.39
- served flat cfb-structural-v3 total: 2026-W43 -3.66, 2026-W44 -2.76
- served flat cfb-structural-v5 moneyline: 2026-W46 +0.13, 2026-W47 +2.83
- served flat cfb-structural-v5 spread: 2026-W46 -4.86, 2026-W47 +7.67
- served flat cfb-structural-v5 total: 2026-W46 -7.02, 2026-W47 -11.89
- served flat cfb-structural-v6.2 moneyline: 2026-W47 +5.20, 2026-W48 +5.28
- served flat cfb-structural-v6.2 spread: 2026-W47 -4.68, 2026-W48 -3.71
- served flat cfb-structural-v6.2 total: 2026-W47 +7.29, 2026-W48 +6.22
- served main cfb-structural-v3 spread: 2026-W43 -1.77, 2026-W44 -0.80
- served main cfb-structural-v5 spread: 2026-W46 -1.20, 2026-W47 +2.03
- served main cfb-structural-v5 total: 2026-W46 -3.24, 2026-W47 -7.92

## Not built for 2026 (no PnL)

- V1: needs a re-walk of v7.1 at half-lives 15/30/90 through 2026 (the phase-1 alternate walks hold prior seasons only)
- V2: needs transformed play-by-play inputs (capped / garbage-filtered points) and a re-walk through 2026
- V3: needs the phase-1 library state machine (per-team home residuals accumulated over every cohort game 2016-2026) re-run with 2026 admitted
- V4: needs 2026 CFBD FCS conference / prior-rating context (no 2026 CFBD games file held)
- N1-N6: need 2026 play-by-play extras (pbp_extra was never run on 2026 summaries) and the library state
- N7: needs 2026 venues and schedule context from the CFBD games file (not held for 2026)
- N8: DROPPED in phase 1 (coverage rule)
- N9: needs 2026 SP+ / preseason poll context built by the library builder (not run for 2026)
- N10: needs 2026 CFBD coaches (not held)
- N11: needs 2026 CFBD games / series context (not held)
- N12: needs the library state machine (form, SOS) re-run with 2026 admitted
- J1/J2: joint models need every group above
