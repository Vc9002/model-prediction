# NCAAF forward read: outcome-free coverage and MDE (quick-261127-fwd-ncaaf-forward-read)

Written 2026-11-27T19:46:56Z BEFORE any 2026 outcome was joined. No margin, total, score, result or pnl field of a 2026 game was read for this file.

## Cohort

- 2026 games in the window: 765 (v7.1 walk rows 764, called 764, no-call 0); kickoffs 2026-08-29T16:00:00+00:00 to 2026-11-21T01:00:00+00:00.
- ESPN closes kept (fetched at or after kickoff + 5 h): 747. Per file: espn_lines.jsonl: 731 kept of 731, 0 not final at fetch; espn_lines_20261114.jsonl: 16 kept of 55, 4 not final at fetch.

## Family (K = 2, Holm)

| Member | n candidate rows | MDE at alpha / K, 80% power | Reference | Label if not significant |
|---|---|---|---|---|
| F1 V6-A confirmation (cover Brier improvement) | 747 | 0.0165 | phase-1 holdout 0.0086 | INSUFFICIENT-N |
| F2 ARM B vs ARM A (V6 cover Brier, paired) | 747 (12 weeks) | 0.0001 | smallest effect 0.0043 | NO-DIFFERENCE |

F1: the frozen V6 moves v7.1's cover probability by 10.86 points on average. Rows per week: 2026-01 99, 2026-02 86, 2026-03 75, 2026-04 71, 2026-05 59, 2026-06 58, 2026-07 7, 2026-08 59, 2026-09 56, 2026-10 57, 2026-11 64, 2026-12 56.

F2's MDE uses the 2025 proxy (one ARM-B-style refit on <= 2024 scored on 2025, prior-season): per-row SD 0.0009, week-cluster design effect 0.92.

## Descriptive coverage

- D1 MAE: called rows with an ESPN close spread 747, total 747; v5 engine rows 765. A-vs-B MDE: margin MAE 0.032 points, total MAE 0.064 points (smallest effect 0.25).
- D2 structural (lined 2026 rows; iid MDE at alpha 0.05/16, 80% power, at 52.75 cents all-in):
  - fbs_vs_fcs: n 125, hit-rate MDE 15.97 points, ROI MDE 30.27 points
  - weeks_0_4: n 331, hit-rate MDE 9.81 points, ROI MDE 18.6 points
  - postseason: n 0, hit-rate MDE None points, ROI MDE None points
  - low_liquidity: n 123, hit-rate MDE 16.1 points, ROI MDE 30.52 points
  - g5_vs_g5: DATA-GAP (no 2026 CFBD games file; no conference proxy)
  - R2 (|v7.1 - close| >= 3 points) triggers: 429; C1 eligible 657, triggered 94.
- D4/D5 ledger first sightings: {'rows': 1113, 'record_found': 1085, 'ask_recovered': 1085, 'no_record_id': 0}; keys on cohort events 439.

| Tier | Model | Market | Family | Ask recovered | Keys |
|---|---|---|---|---|---|
| flat | cfb-structural-v2 | moneyline | moneyline:full | True | 10 |
| flat | cfb-structural-v2 | spread | spread:full | True | 10 |
| flat | cfb-structural-v2 | total | total:full | True | 8 |
| flat | cfb-structural-v3 | moneyline | moneyline:full | True | 44 |
| flat | cfb-structural-v3 | moneyline | no_record | False | 2 |
| flat | cfb-structural-v3 | spread | no_record | False | 8 |
| flat | cfb-structural-v3 | spread | spread:full | True | 47 |
| flat | cfb-structural-v3 | total | no_record | False | 7 |
| flat | cfb-structural-v3 | total | total:full | True | 45 |
| flat | cfb-structural-v4 | moneyline | moneyline:full | True | 8 |
| flat | cfb-structural-v4 | spread | no_record | False | 6 |
| flat | cfb-structural-v4 | spread | spread:full | True | 8 |
| flat | cfb-structural-v4 | total | no_record | False | 5 |
| flat | cfb-structural-v4 | total | total:full | True | 7 |
| flat | cfb-structural-v5 | moneyline | moneyline:full | True | 96 |
| flat | cfb-structural-v5 | spread | spread:full | True | 102 |
| flat | cfb-structural-v5 | total | total:full | True | 104 |
| flat | cfb-structural-v5.1 | moneyline | moneyline:full | True | 17 |
| flat | cfb-structural-v5.1 | spread | spread:full | True | 16 |
| flat | cfb-structural-v5.1 | total | total:full | True | 17 |
| flat | cfb-structural-v5.2 | moneyline | moneyline:full | True | 16 |
| flat | cfb-structural-v5.2 | spread | spread:full | True | 19 |
| flat | cfb-structural-v5.2 | total | total:full | True | 22 |
| flat | cfb-structural-v6.2 | moneyline | moneyline:full | True | 76 |
| flat | cfb-structural-v6.2 | spread | spread:full | True | 83 |
| flat | cfb-structural-v6.2 | total | total:full | True | 79 |
| flat | cfb-structural-v7 | moneyline | moneyline:full | True | 16 |
| flat | cfb-structural-v7 | spread | spread:full | True | 16 |
| flat | cfb-structural-v7 | total | total:full | True | 16 |
| flat | cfb-structural-v7.1 | moneyline | moneyline:full | True | 16 |
| flat | cfb-structural-v7.1 | spread | spread:full | True | 17 |
| flat | cfb-structural-v7.1 | total | total:full | True | 16 |
| main | cfb-structural-v2 | spread | spread:full | True | 3 |
| main | cfb-structural-v2 | total | total:full | True | 4 |
| main | cfb-structural-v3 | moneyline | moneyline:full | True | 10 |
| main | cfb-structural-v3 | spread | spread:full | True | 25 |
| main | cfb-structural-v3 | total | total:full | True | 15 |
| main | cfb-structural-v4 | moneyline | moneyline:full | True | 1 |
| main | cfb-structural-v4 | spread | spread:full | True | 4 |
| main | cfb-structural-v4 | total | total:full | True | 1 |
| main | cfb-structural-v5 | moneyline | moneyline:full | True | 17 |
| main | cfb-structural-v5 | spread | spread:full | True | 31 |
| main | cfb-structural-v5 | total | total:full | True | 31 |
| main | cfb-structural-v5.2 | moneyline | moneyline:full | True | 5 |
| main | cfb-structural-v5.2 | spread | spread:full | True | 6 |
| main | cfb-structural-v5.2 | total | total:full | True | 1 |
