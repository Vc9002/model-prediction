# Fable ideas 1 and 2, NCAAF research model: READ

season_set: fable_ideas_2025_261129; seasons read: [2025]; games scored: 934 (with a v5 raw value: 934). Judged on prediction accuracy (paired absolute-error gain on margin and total), not on beating any line.

## 1. Verdicts

| test | games | paired gain (MAE points) | 90% interval, bootstrap by game | verdict |
|---|---|---|---|---|
| I1M margin, idea 1 | 934 | +0.1061 | [-0.0017, +0.2149] | KILLED |
| I1T total, idea 1 | 934 | +0.0245 | [-0.0790, +0.1374] | KILLED |
| I2M margin, idea 2 (v5 stack) | 934 | +0.0118 | [-0.0999, +0.1239] | KILLED |
| I12M margin, idea 1 + 2 | 934 | +0.1587 | [+0.0136, +0.2964] | SURVIVES |

- Idea 1 (lagged market-gap correction), needs I1M and I1T both: **KILLED** (failing: I1M, I1T)
- Idea 2 alone (v5 stack, margin), decided by I2M: **KILLED**
- Idea 1 + 2 combined (margin), decided by I12M: **SURVIVES**

Pinned rule: a test SURVIVES only when the lower bound of its 90% bootstrap-by-game interval is above 0; an interval holding 0, or wholly below it, is KILLED. Positive gain means the idea is more accurate. Four intervals are examined with no multiplicity correction.

## 2. What was pinned

| pin | value |
|---|---|
| spec sha256 | 3bf8dad8d3e88c4fa33175df1e3d64da59685b2983906f5e820de6295221d70e |
| base model spec sha256 | 7c8904f5962203279da3a906aa7320e0db33aaea4b68acaa8dabb83ad5050e8b |
| predictions content sha256 | 14a038fa87c5b6c60e0ebf0289e9829493702d9305e2257ab17502320e552860 |
| training table content sha256 | b5f0ad1e54a74cc2f18bf327b745f38c7a9bfe91f91a123c98c3ca41174155d5 |
| lab lines file sha256 | 3ce51c61c272d2f392cdd4d96d11690924b512354e8b4003d650a0eab4a2e6f7 |
| lab v5 replay file sha256 | 5cab58027f83e1a61c101c01aadf48bc4a4a28ef3173c66cef225f7db596c05e |
| harness shas (enforced) | nf_fable 6f3b363b66be, nf_fable_pin 67df3dd75347 |
| informational module sha | nf_fable_report 1a65fdd479ab |
| head at pin time | 5088b73be87bffb6b2e4b22c41fee442ad31b22a |
| season-half split date (lower median of 2025 prediction ET dates) | 2025-10-11 |

Addendum nf_report decision: nf_report.py left untouched; the new report carries an errata table.

Read-time pin check: {'addendum_sha256': '7a5416e4f514e707a20ca89974558d61773868f56710c10c362133de5a847fc4', 'head': 'cabcee4e88d72dca43085b0d42c94b9cf68cd82a', 'spec_sha256': '3bf8dad8d3e88c4fa33175df1e3d64da59685b2983906f5e820de6295221d70e'}

## 3. Paired gains on 2025

Season shown: 2025 (READ). Gain per game = |actual - base| - |actual - idea|.

| test | games | excluded (no v5) | x = 0 (no admitted lagged game) | base MAE | idea MAE | gain | 90% by game (pinned) | 90% by ET date (descriptive) | verdict |
|---|---|---|---|---|---|---|---|---|---|
| I1M | 934 | 0 | 90 | 12.4377 | 12.3316 | +0.1061 | [-0.0017, +0.2149] | [+0.0022, +0.2098] (79 dates) | KILLED |
| I1T | 934 | 0 | 90 | 12.8382 | 12.8137 | +0.0245 | [-0.0790, +0.1374] | [-0.0711, +0.1167] (79 dates) | KILLED |
| I2M | 934 | 0 | 90 | 12.4377 | 12.4258 | +0.0118 | [-0.0999, +0.1239] | [-0.0960, +0.1163] (79 dates) | KILLED |
| I12M | 934 | 0 | 90 | 12.4377 | 12.2790 | +0.1587 | [+0.0136, +0.2964] | [+0.0133, +0.3024] (79 dates) | SURVIVES |

## 4. Buckets (descriptive)

Descriptive only, never a verdict. Season-half split date: 2025-10-11 (H1 on or before, H2 after).

**I1M**

| bucket | games | gain | 90% by game (descriptive) |
|---|---|---|---|
| FBS-FBS | 808 | +0.1251 | [+0.0093, +0.2458] |
| FBS-FCS | 126 | -0.0157 | [-0.2690, +0.2074] |
| Fable: FBS gp0 | 47 | -0.0165 | [-0.0475, +0.0000] |
| Fable: FBS gp1-2 | 114 | +0.2208 | [-0.1512, +0.5785] |
| Fable: FBS gp3-5 | 196 | +0.3105 | [+0.0422, +0.5862] |
| Fable: FBS gp6+ | 451 | +0.0351 | [-0.1224, +0.1975] |
| Fable: FBS-FCS | 126 | -0.0157 | [-0.2690, +0.2074] |
| H1 (et_date <= split) | 471 | +0.1868 | [+0.0386, +0.3399] |
| H2 (et_date > split) | 463 | +0.0240 | [-0.1248, +0.1796] |
| early (min_gp 0-2) | 264 | +0.1381 | [-0.0427, +0.3076] |
| late (min_gp >= 3) | 670 | +0.0935 | [-0.0377, +0.2281] |

**I1T**

| bucket | games | gain | 90% by game (descriptive) |
|---|---|---|---|
| FBS-FBS | 808 | +0.0194 | [-0.0961, +0.1437] |
| FBS-FCS | 126 | +0.0567 | [-0.1646, +0.2769] |
| Fable: FBS gp0 | 47 | -0.0275 | [-0.0712, +0.0000] |
| Fable: FBS gp1-2 | 114 | +0.0426 | [-0.3665, +0.4783] |
| Fable: FBS gp3-5 | 196 | -0.1532 | [-0.4113, +0.0969] |
| Fable: FBS gp6+ | 451 | +0.0935 | [-0.0582, +0.2469] |
| Fable: FBS-FCS | 126 | +0.0567 | [-0.1646, +0.2769] |
| H1 (et_date <= split) | 471 | -0.0149 | [-0.1720, +0.1389] |
| H2 (et_date > split) | 463 | +0.0645 | [-0.0839, +0.2107] |
| early (min_gp 0-2) | 264 | +0.0264 | [-0.1693, +0.2296] |
| late (min_gp >= 3) | 670 | +0.0237 | [-0.0976, +0.1520] |

**I2M**

| bucket | games | gain | 90% by game (descriptive) |
|---|---|---|---|
| FBS-FBS | 808 | +0.0032 | [-0.1164, +0.1126] |
| FBS-FCS | 126 | +0.0673 | [-0.3410, +0.5010] |
| Fable: FBS gp0 | 47 | +0.1171 | [-0.5026, +0.8039] |
| Fable: FBS gp1-2 | 114 | +0.1614 | [-0.1919, +0.5207] |
| Fable: FBS gp3-5 | 196 | +0.0540 | [-0.1802, +0.2768] |
| Fable: FBS gp6+ | 451 | -0.0708 | [-0.2038, +0.0601] |
| Fable: FBS-FCS | 126 | +0.0673 | [-0.3410, +0.5010] |
| H1 (et_date <= split) | 471 | +0.0802 | [-0.0977, +0.2718] |
| H2 (et_date > split) | 463 | -0.0577 | [-0.1960, +0.0790] |
| early (min_gp 0-2) | 264 | +0.1860 | [-0.0732, +0.4416] |
| late (min_gp >= 3) | 670 | -0.0568 | [-0.1748, +0.0677] |

**I12M**

| bucket | games | gain | 90% by game (descriptive) |
|---|---|---|---|
| FBS-FBS | 808 | +0.1784 | [+0.0222, +0.3268] |
| FBS-FCS | 126 | +0.0324 | [-0.3832, +0.4497] |
| Fable: FBS gp0 | 47 | +0.0906 | [-0.4665, +0.7130] |
| Fable: FBS gp1-2 | 114 | +0.3962 | [-0.1043, +0.9053] |
| Fable: FBS gp3-5 | 196 | +0.3848 | [+0.0805, +0.6900] |
| Fable: FBS gp6+ | 451 | +0.0428 | [-0.1467, +0.2361] |
| Fable: FBS-FCS | 126 | +0.0324 | [-0.3832, +0.4497] |
| H1 (et_date <= split) | 471 | +0.2785 | [+0.0763, +0.4982] |
| H2 (et_date > split) | 463 | +0.0368 | [-0.1549, +0.2292] |
| early (min_gp 0-2) | 264 | +0.3219 | [+0.0235, +0.6104] |
| late (min_gp >= 3) | 670 | +0.0944 | [-0.0655, +0.2562] |

## 5. Accuracy per arm

Subset `all`:

| arm | games | margin MAE | margin bias | total MAE | total bias | winner % | Brier | log loss | calibration slope | ECE |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 934 | 12.4377 | +1.3357 | 12.8382 | +0.1570 | 75.6% | 0.1581 | 0.4710 | 1.194 | 0.0594 |
| I1 | 934 | 12.3316 | +1.2828 | 12.8137 | -0.5953 | 75.4% | 0.1585 | 0.4727 | 1.194 | 0.0359 |
| base_v5 | 934 | 12.4377 | +1.3357 | 12.8382 | +0.1570 | 75.6% | 0.1581 | 0.4710 | 1.194 | 0.0594 |
| I2 | 934 | 12.4258 | +1.5912 | 12.8382 | +0.1570 | 75.6% | 0.1575 | 0.4704 | 1.242 | 0.0437 |
| I12 | 934 | 12.2790 | +1.5851 | 12.8137 | -0.5953 | 75.8% | 0.1579 | 0.4722 | 1.238 | 0.0380 |

Subset `lined`:

| arm | games | margin MAE | margin bias | total MAE | total bias | winner % | Brier | log loss | calibration slope | ECE |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 924 | 12.4392 | +1.2171 | 12.8243 | +0.0875 | 75.3% | 0.1595 | 0.4748 | 1.190 | 0.0603 |
| I1 | 924 | 12.3329 | +1.1646 | 12.8048 | -0.6670 | 75.1% | 0.1599 | 0.4766 | 1.191 | 0.0344 |
| base_v5 | 924 | 12.4392 | +1.2171 | 12.8243 | +0.0875 | 75.3% | 0.1595 | 0.4748 | 1.190 | 0.0603 |
| I2 | 924 | 12.4151 | +1.4632 | 12.8243 | +0.0875 | 75.3% | 0.1588 | 0.4742 | 1.238 | 0.0405 |
| I12 | 924 | 12.2677 | +1.4581 | 12.8048 | -0.6670 | 75.5% | 0.1593 | 0.4760 | 1.235 | 0.0396 |

Subset `FBS-FBS`:

| arm | games | margin MAE | margin bias | total MAE | total bias | winner % | Brier | log loss | calibration slope | ECE |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 808 | 12.2257 | +0.7841 | 12.8235 | -0.6758 | 72.5% | 0.1768 | 0.5220 | 1.156 | 0.0518 |
| I1 | 808 | 12.1006 | +0.7375 | 12.8041 | -1.4208 | 72.5% | 0.1770 | 0.5234 | 1.159 | 0.0474 |
| base_v5 | 808 | 12.2257 | +0.7841 | 12.8235 | -0.6758 | 72.5% | 0.1768 | 0.5220 | 1.156 | 0.0518 |
| I2 | 808 | 12.2225 | +1.0611 | 12.8235 | -0.6758 | 72.4% | 0.1760 | 0.5214 | 1.213 | 0.0394 |
| I12 | 808 | 12.0473 | +1.0544 | 12.8041 | -1.4208 | 72.9% | 0.1764 | 0.5229 | 1.210 | 0.0393 |

Subset `FBS-FCS`:

| arm | games | margin MAE | margin bias | total MAE | total bias | winner % | Brier | log loss | calibration slope | ECE |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 126 | 13.7969 | +4.8724 | 12.9320 | +5.4977 | 95.2% | 0.0381 | 0.1440 | 1.003 | 0.0571 |
| I1 | 126 | 13.8126 | +4.7799 | 12.8753 | +4.6987 | 93.7% | 0.0395 | 0.1480 | 0.918 | 0.0593 |
| base_v5 | 126 | 13.7969 | +4.8724 | 12.9320 | +5.4977 | 95.2% | 0.0381 | 0.1440 | 1.003 | 0.0571 |
| I2 | 126 | 13.7295 | +4.9904 | 12.9320 | +5.4977 | 96.0% | 0.0384 | 0.1432 | 0.970 | 0.0536 |
| I12 | 126 | 13.7645 | +4.9882 | 12.8753 | +4.6987 | 94.4% | 0.0396 | 0.1467 | 0.914 | 0.0563 |

Subset `early`:

| arm | games | margin MAE | margin bias | total MAE | total bias | winner % | Brier | log loss | calibration slope | ECE |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 264 | 13.2694 | +3.4093 | 13.5023 | +3.0256 | 83.7% | 0.1108 | 0.3439 | 1.283 | 0.0589 |
| I1 | 264 | 13.1314 | +3.3217 | 13.4759 | +1.7429 | 83.0% | 0.1099 | 0.3409 | 1.281 | 0.0487 |
| base_v5 | 264 | 13.2694 | +3.4093 | 13.5023 | +3.0256 | 83.7% | 0.1108 | 0.3439 | 1.283 | 0.0589 |
| I2 | 264 | 13.0835 | +3.4078 | 13.5023 | +3.0256 | 83.0% | 0.1103 | 0.3426 | 1.310 | 0.0419 |
| I12 | 264 | 12.9475 | +3.4080 | 13.4759 | +1.7429 | 82.6% | 0.1100 | 0.3411 | 1.290 | 0.0453 |

Arms: base = research model; I1 = base + idea 1 (margin I1M, total I1T); I2 = base + v5 stack margin (base total); I12 = base + stack + idea 1 margin (I1T total); base_v5 = base on the games with a v5 raw value (the subset I2 and I12 are scored on). p(home win) = normal CDF of projected margin over the base scale.

Close reference (a reference only, never a target): margin MAE of the ESPN close 11.8977 vs base 12.4392 on 924 lined games; total MAE of the close 12.4409 vs base 12.8388 on 931 games.

Tripwire (an arm whose margin MAE falls below the close's on lined games is LEAK-SUSPECT): I12M 12.2677 vs close 11.8977 (n 924, hit False); I1M 12.3329 vs close 11.8977 (n 924, hit False); I2M 12.4151 vs close 11.8977 (n 924, hit False)

Consistency of the base arm with result_261128.json (2025, new, all): equal = True; ours {'margin_mae': 12.437655764743516, 'n': 934, 'total_mae': 12.838174620577712}; committed {'margin_mae': 12.437655764743516, 'n': 934, 'total_mae': 12.838174620577712}.

## 6. Frozen coefficients, reproduction and rehearsal

Frozen coefficients (fitted on 2018-2024 table rows only; I1M [b_m], I1T [b_t], I2M [a, w_mu, w_v5], I12M [a, w_mu, w_v5, b]):

| arm | coefficients | fit games | excluded (no v5) |
|---|---|---|---|
| I12M | -0.447812, -0.306328, 0.441931, 0.523487 | 5952 | 0 |
| I1M | 0.605394 | 5952 | 0 |
| I1T | 0.749360 | 5952 | 0 |
| I2M | -0.436224, -0.342313, 0.495643 | 5952 | 0 |

Reproduction of Fable's walk-forward point values (2021-2024): all points match = True; mismatches = []; explained by the admission rule = n/a.

Rehearsal on 2024 through the same evaluate function: reproduces Fable's 2024 row = True; every gated loader refused 2025 and 2026 without a token = True.

## 7. Leak tests and line-source parity

Leak tests (tests/research/test_ncaaf_model_261128_fable.py, each with a mutation proof where it guards a leak): `test_lagged_term_hand_computed`, `test_own_line_invariance`, `test_truncation_and_later_closes_invariance_on_2024`, `test_mutation_leaky_admit_is_detected`, `test_mutation_no_date_check_is_detected`, `test_close_parse_parity_with_nf_lines`, `test_training_path_equals_read_path_2024`.

- The lagged market-gap term of game G never changes when G's own close, or any close on or after G's ET date, is deleted or perturbed; a deliberately leaky admission rule is detected by the same checks.
- Training-path vs read-path parity: HOLDS. Training (2018-2024) and this read use the same file, the same fields and the same parser, and the close parse equals nf_lines.load_closes on 2024.
- **Serving line-source parity: RISK_OPEN_UNTESTED.** the coefficients are fitted on ESPN consensus closes; a served version would use another line source (pre-kickoff capture from 2026-11-15, ledger decision-time lines, or CFBD /lines); no overlap window outside the sealed 2026 season exists to test it here; it must be tested on overlap weeks before any serving decision.

## 8. Disclosures

1. 2025 outcomes of the base model were already read once (read_log sealed_2025_2026, 2026-11-28T15:17:15Z, report_261128.md), Fable cites 2025 holdout aggregates, and every lined window 2016-2025 was read by earlier studies. This read is pre-registered for ideas 1 and 2 only. It is not a fresh holdout.
2. The v5 engine's hand-set constants were chosen with sight of 2016-2025, so I2M and I12M are optimistic on 2025.
3. The base heads are fit on 2017-2023, so 2025 base predictions are two seasons ahead of their head fit, while the training rows are one season ahead.
4. The design is exploratory: Fable ran 14 walk-forward tests and 3 slope tables, and chose k = 2 among 1, 2 and 4 with sight of 2021-2024.
5. The serving line-source parity risk: the coefficients are fitted on ESPN consensus closes; a served version would use another line source (pre-kickoff capture from 2026-11-15, ledger decision-time lines, or CFBD /lines); no overlap window outside the sealed 2026 season exists to test it here; it must be tested on overlap weeks before any serving decision.
6. Planning-time outcome-free facts: the lab lines hold 934 rows for 2025 and none for 2026; the lab v5 replay holds 941 rows for 2025 and none for 2026; the predictions file holds 934 rows for 2025 and 837 for 2026; the ledger holds no NCAAF row before 2026-08-29 (checked with count only).

## 9. Secondary plain record (not a criterion)

**Not a success criterion; assumed 50 cent price; no ledger rows before 2026-08-29.** No executable 2025 prices exist, so this is line-priced only: flat 1 unit per bet, win +1.00, loss -1.00, push 0; ROI = PnL / bets; win rate = W / (W + L).

| arm | market | bets | W-L-P | PnL (units) | ROI | win rate |
|---|---|---|---|---|---|---|
| base | spread | 924 | 470-454-0 | +16.00 | 1.7% | 50.9% |
| base | total | 931 | 463-468-0 | -5.00 | -0.5% | 49.7% |
| I1 | spread | 924 | 488-436-0 | +52.00 | 5.6% | 52.8% |
| I1 | total | 931 | 454-477-0 | -23.00 | -2.5% | 48.8% |
| base_v5 | spread | 924 | 470-454-0 | +16.00 | 1.7% | 50.9% |
| base_v5 | total | 931 | 463-468-0 | -5.00 | -0.5% | 49.7% |
| I2 | spread | 924 | 465-459-0 | +6.00 | 0.6% | 50.3% |
| I2 | total | 931 | 463-468-0 | -5.00 | -0.5% | 49.7% |
| I12 | spread | 924 | 478-446-0 | +32.00 | 3.5% | 51.7% |
| I12 | total | 931 | 454-477-0 | -23.00 | -2.5% | 48.8% |

## 10. Errata for report_261128.md section 4

nf_report.py line 247 printed the first candidate's value instead of the best candidate's, and the threshold with three decimals (0.0005 shown as 0.001). Corrected table of report_261128.md section 4:

| step | metric | best candidate | incumbent | value printed in the old report | best candidate's real value | threshold | decision | flag |
|---|---|---|---|---|---|---|---|---|
| M1 | margin_mae | M1_class_intercepts | 12.9104 | 12.7701 | 12.7701 | 0.0200 | kept | ok |
| M2 | margin_mae | M2_kappa0.8_lambda2 | 12.7701 | 12.8154 | 12.6627 | 0.0200 | kept | old report printed another arm's value |
| M3 | margin_mae | M3_halflife90 | 12.6627 | 12.6623 | 12.6460 | 0.0200 | dropped | old report printed another arm's value |
| M4 | margin_mae | M4_cap_soft35 | 12.6627 | 12.8752 | 12.7704 | 0.0200 | dropped | old report printed another arm's value |
| M5 | margin_mae | M5_efficiency | 12.6627 | 12.6036 | 12.6036 | 0.0200 | kept | ok |
| M6 | margin_mae | M6_garbage_filtered | 12.6036 | 12.7254 | 12.7254 | 0.0200 | dropped | ok |
| M7 | margin_mae | M7_turnover | 12.6036 | 12.5882 | 12.5882 | 0.0200 | dropped | ok |
| M8 | margin_mae | M8_fcs_block_k2 | 12.6036 | 12.6481 | 12.6275 | 0.0200 | dropped | old report printed another arm's value |
| M9 | margin_mae | M9_thin_sample | 12.6036 | 12.5758 | 12.5758 | 0.0200 | kept | ok |
| M10 | margin_mae | M10_home_adaptive | 12.5758 | 12.5907 | 12.5907 | 0.0200 | dropped | ok |
| M11 | margin_mae | M11_exclude_fcs_fcs | 12.5758 | 12.8151 | 12.8151 | 0.0200 | dropped | ok |
| T1 | total_mae | T1_pace_efficiency | 12.7336 | 12.6969 | 12.6969 | 0.0200 | kept | ok |
| T2 | total_mae | T2_level_2season | 12.6969 | 12.6872 | 12.6845 | 0.0200 | dropped | old report printed another arm's value |
| T3 | total_mae | T3_median_l1 | 12.6969 | 12.6660 | 12.6660 | 0.0200 | kept | ok |
| D1 | moneyline_log_loss | D1_student_t_cond_scale | 0.4954 | 0.4962 | 0.4962 | 0.0005 | dropped | old report showed the threshold as 0.001 |
| D2 | moneyline_log_loss | D2_key_numbers | 0.4954 | 0.4965 | 0.4965 | 0.0005 | dropped | old report showed the threshold as 0.001 |

Keep/drop decisions are unaffected. nf_report.py left untouched because its sha is recorded in addendum_compare_261128.json and an edit would stop the committed report from re-rendering.

## 11. What stays sealed

2026 stays sealed for a later confirmation read; no 2026 outcome, close or replay row was read in this task.
