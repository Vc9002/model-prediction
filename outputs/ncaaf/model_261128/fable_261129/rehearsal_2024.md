# Fable ideas 1 and 2, NCAAF research model: REHEARSAL 2024

season_set: REHEARSAL; seasons read: [2024]; games scored: 919 (with a v5 raw value: 919). Judged on prediction accuracy (paired absolute-error gain on margin and total), not on beating any line.

## 1. Verdicts

| test | games | paired gain (MAE points) | 90% interval, bootstrap by game | verdict |
|---|---|---|---|---|
| I1M margin, idea 1 | 919 | +0.0992 | [-0.0059, +0.2029] | KILLED |
| I1T total, idea 1 | 919 | +0.0333 | [-0.0849, +0.1513] | KILLED |
| I2M margin, idea 2 (v5 stack) | 919 | +0.0615 | [-0.0476, +0.1818] | KILLED |
| I12M margin, idea 1 + 2 | 919 | +0.1687 | [+0.0324, +0.3122] | SURVIVES |

- Idea 1 (lagged market-gap correction), needs I1M and I1T both: **KILLED** (failing: I1M, I1T)
- Idea 2 alone (v5 stack, margin), decided by I2M: **KILLED**
- Idea 1 + 2 combined (margin), decided by I12M: **SURVIVES**

Pinned rule: a test SURVIVES only when the lower bound of its 90% bootstrap-by-game interval is above 0; an interval holding 0, or wholly below it, is KILLED. Positive gain means the idea is more accurate. Four intervals are examined with no multiplicity correction.

## 2. What was pinned

Addendum not found: NOT EVALUATED

## 3. Paired gains on 2025

Season shown: 2024 (REHEARSAL 2024). Gain per game = |actual - base| - |actual - idea|.

| test | games | excluded (no v5) | x = 0 (no admitted lagged game) | base MAE | idea MAE | gain | 90% by game (pinned) | 90% by ET date (descriptive) | verdict |
|---|---|---|---|---|---|---|---|---|---|
| I1M | 919 | 0 | 101 | 12.5758 | 12.4766 | +0.0992 | [-0.0059, +0.2029] | [+0.0027, +0.1872] (81 dates) | KILLED |
| I1T | 919 | 0 | 101 | 12.6660 | 12.6327 | +0.0333 | [-0.0849, +0.1513] | [-0.0706, +0.1544] (81 dates) | KILLED |
| I2M | 919 | 0 | 101 | 12.5758 | 12.5144 | +0.0615 | [-0.0476, +0.1818] | [-0.0661, +0.1751] (81 dates) | KILLED |
| I12M | 919 | 0 | 101 | 12.5758 | 12.4071 | +0.1687 | [+0.0324, +0.3122] | [+0.0213, +0.3059] (81 dates) | SURVIVES |

## 4. Buckets (descriptive)

Descriptive only, never a verdict. Season-half split date: 2024-10-12 (H1 on or before, H2 after).

**I1M**

| bucket | games | gain | 90% by game (descriptive) |
|---|---|---|---|
| FBS-FBS | 798 | +0.1065 | [-0.0034, +0.2235] |
| FBS-FCS | 121 | +0.0508 | [-0.1079, +0.2124] |
| Fable: FBS gp0 | 39 | -0.0984 | [-0.2743, +0.0244] |
| Fable: FBS gp1-2 | 121 | +0.0349 | [-0.2766, +0.3357] |
| Fable: FBS gp3-5 | 191 | +0.4447 | [+0.2022, +0.6795] |
| Fable: FBS gp6+ | 447 | -0.0007 | [-0.1521, +0.1459] |
| Fable: FBS-FCS | 121 | +0.0508 | [-0.1079, +0.2124] |
| H1 (et_date <= split) | 461 | +0.2293 | [+0.0913, +0.3639] |
| H2 (et_date > split) | 458 | -0.0317 | [-0.1814, +0.1188] |
| early (min_gp 0-2) | 262 | -0.0035 | [-0.1606, +0.1625] |
| late (min_gp >= 3) | 657 | +0.1402 | [+0.0171, +0.2632] |

**I1T**

| bucket | games | gain | 90% by game (descriptive) |
|---|---|---|---|
| FBS-FBS | 798 | +0.0662 | [-0.0641, +0.1946] |
| FBS-FCS | 121 | -0.1838 | [-0.3421, -0.0202] |
| Fable: FBS gp0 | 39 | +0.0432 | [-0.0411, +0.1275] |
| Fable: FBS gp1-2 | 121 | -0.0374 | [-0.2842, +0.2198] |
| Fable: FBS gp3-5 | 191 | -0.1114 | [-0.3632, +0.1229] |
| Fable: FBS gp6+ | 447 | +0.1722 | [-0.0229, +0.3735] |
| Fable: FBS-FCS | 121 | -0.1838 | [-0.3421, -0.0202] |
| H1 (et_date <= split) | 461 | -0.0632 | [-0.1850, +0.0605] |
| H2 (et_date > split) | 458 | +0.1304 | [-0.0639, +0.3341] |
| early (min_gp 0-2) | 262 | -0.0356 | [-0.1607, +0.0964] |
| late (min_gp >= 3) | 657 | +0.0608 | [-0.0883, +0.2149] |

**I2M**

| bucket | games | gain | 90% by game (descriptive) |
|---|---|---|---|
| FBS-FBS | 798 | +0.1082 | [-0.0094, +0.2194] |
| FBS-FCS | 121 | -0.2465 | [-0.6509, +0.1725] |
| Fable: FBS gp0 | 39 | +0.2210 | [-0.3951, +0.9596] |
| Fable: FBS gp1-2 | 121 | +0.1692 | [-0.2017, +0.5128] |
| Fable: FBS gp3-5 | 191 | +0.3181 | [+0.0978, +0.5344] |
| Fable: FBS gp6+ | 447 | -0.0079 | [-0.1392, +0.1222] |
| Fable: FBS-FCS | 121 | -0.2465 | [-0.6509, +0.1725] |
| H1 (et_date <= split) | 461 | +0.1595 | [-0.0197, +0.3279] |
| H2 (et_date > split) | 458 | -0.0372 | [-0.1789, +0.1040] |
| early (min_gp 0-2) | 262 | +0.0072 | [-0.2552, +0.2605] |
| late (min_gp >= 3) | 657 | +0.0831 | [-0.0362, +0.2057] |

**I12M**

| bucket | games | gain | 90% by game (descriptive) |
|---|---|---|---|
| FBS-FBS | 798 | +0.2214 | [+0.0643, +0.3721] |
| FBS-FCS | 121 | -0.1790 | [-0.5624, +0.2236] |
| Fable: FBS gp0 | 39 | +0.1240 | [-0.4499, +0.8155] |
| Fable: FBS gp1-2 | 121 | +0.2379 | [-0.1958, +0.6555] |
| Fable: FBS gp3-5 | 191 | +0.7220 | [+0.4087, +1.0222] |
| Fable: FBS gp6+ | 447 | +0.0116 | [-0.1759, +0.1944] |
| Fable: FBS-FCS | 121 | -0.1790 | [-0.5624, +0.2236] |
| H1 (et_date <= split) | 461 | +0.3714 | [+0.1636, +0.5635] |
| H2 (et_date > split) | 458 | -0.0354 | [-0.2310, +0.1593] |
| early (min_gp 0-2) | 262 | +0.0406 | [-0.2317, +0.3104] |
| late (min_gp >= 3) | 657 | +0.2198 | [+0.0627, +0.3814] |

## 5. Accuracy per arm

Subset `all`:

| arm | games | margin MAE | margin bias | total MAE | total bias | winner % | Brier | log loss | calibration slope | ECE |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 919 | 12.5758 | +0.2907 | 12.6660 | +0.4200 | 72.9% | 0.1682 | 0.4955 | 1.044 | 0.0339 |
| I1 | 919 | 12.4766 | +0.2044 | 12.6327 | +1.2951 | 73.0% | 0.1673 | 0.4937 | 1.047 | 0.0317 |
| base_v5 | 919 | 12.5758 | +0.2907 | 12.6660 | +0.4200 | 72.9% | 0.1682 | 0.4955 | 1.044 | 0.0339 |
| I2 | 919 | 12.5144 | +0.5895 | 12.6660 | +0.4200 | 73.7% | 0.1664 | 0.4917 | 1.086 | 0.0399 |
| I12 | 919 | 12.4071 | +0.5563 | 12.6327 | +1.2951 | 73.4% | 0.1658 | 0.4907 | 1.085 | 0.0309 |

Subset `lined`:

| arm | games | margin MAE | margin bias | total MAE | total bias | winner % | Brier | log loss | calibration slope | ECE |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 875 | 12.5038 | +0.4387 | 12.7373 | +0.4077 | 72.1% | 0.1725 | 0.5065 | 1.014 | 0.0342 |
| I1 | 875 | 12.4120 | +0.3427 | 12.7192 | +1.3200 | 72.2% | 0.1717 | 0.5049 | 1.016 | 0.0357 |
| base_v5 | 875 | 12.5038 | +0.4387 | 12.7373 | +0.4077 | 72.1% | 0.1725 | 0.5065 | 1.014 | 0.0342 |
| I2 | 875 | 12.4791 | +0.7368 | 12.7373 | +0.4077 | 72.9% | 0.1708 | 0.5028 | 1.051 | 0.0382 |
| I12 | 875 | 12.3714 | +0.6947 | 12.7192 | +1.3200 | 72.6% | 0.1702 | 0.5020 | 1.050 | 0.0325 |

Subset `FBS-FBS`:

| arm | games | margin MAE | margin bias | total MAE | total bias | winner % | Brier | log loss | calibration slope | ECE |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 798 | 12.6472 | +0.2038 | 12.7509 | -0.0012 | 69.4% | 0.1886 | 0.5516 | 0.992 | 0.0314 |
| I1 | 798 | 12.5406 | +0.0864 | 12.6847 | +0.9920 | 69.5% | 0.1877 | 0.5499 | 0.991 | 0.0321 |
| base_v5 | 798 | 12.6472 | +0.2038 | 12.7509 | -0.0012 | 69.4% | 0.1886 | 0.5516 | 0.992 | 0.0314 |
| I2 | 798 | 12.5390 | +0.3812 | 12.7509 | -0.0012 | 70.4% | 0.1867 | 0.5474 | 1.029 | 0.0412 |
| I12 | 798 | 12.4257 | +0.3306 | 12.6847 | +0.9920 | 70.2% | 0.1861 | 0.5466 | 1.024 | 0.0363 |

Subset `FBS-FCS`:

| arm | games | margin MAE | margin bias | total MAE | total bias | winner % | Brier | log loss | calibration slope | ECE |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 121 | 12.1054 | +0.8633 | 12.1059 | +3.1982 | 95.9% | 0.0340 | 0.1257 | 2.253 | 0.0402 |
| I1 | 121 | 12.0546 | +0.9823 | 12.2897 | +3.2945 | 95.9% | 0.0327 | 0.1228 | 2.471 | 0.0266 |
| base_v5 | 121 | 12.1054 | +0.8633 | 12.1059 | +3.1982 | 95.9% | 0.0340 | 0.1257 | 2.253 | 0.0402 |
| I2 | 121 | 12.3520 | +1.9633 | 12.1059 | +3.1982 | 95.0% | 0.0332 | 0.1244 | 3.977 | 0.0446 |
| I12 | 121 | 12.2844 | +2.0445 | 12.2897 | +3.2945 | 95.0% | 0.0319 | 0.1222 | 3.954 | 0.0453 |

Subset `early`:

| arm | games | margin MAE | margin bias | total MAE | total bias | winner % | Brier | log loss | calibration slope | ECE |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 262 | 13.2953 | +0.2604 | 12.1491 | +0.5664 | 82.1% | 0.1158 | 0.3513 | 1.252 | 0.0511 |
| I1 | 262 | 13.2988 | +0.1898 | 12.1847 | +0.4317 | 80.5% | 0.1176 | 0.3553 | 1.190 | 0.0668 |
| base_v5 | 262 | 13.2953 | +0.2604 | 12.1491 | +0.5664 | 82.1% | 0.1158 | 0.3513 | 1.252 | 0.0511 |
| I2 | 262 | 13.2882 | +0.5474 | 12.1491 | +0.5664 | 81.7% | 0.1134 | 0.3454 | 1.377 | 0.0585 |
| I12 | 262 | 13.2547 | +0.5397 | 12.1847 | +0.4317 | 81.7% | 0.1150 | 0.3490 | 1.306 | 0.0714 |

Arms: base = research model; I1 = base + idea 1 (margin I1M, total I1T); I2 = base + v5 stack margin (base total); I12 = base + stack + idea 1 margin (I1T total); base_v5 = base on the games with a v5 raw value (the subset I2 and I12 are scored on). p(home win) = normal CDF of projected margin over the base scale.

Close reference (a reference only, never a target): margin MAE of the ESPN close 11.9117 vs base 12.5038 on 875 lined games; total MAE of the close 12.6936 vs base 12.7245 on 877 games.

Tripwire (an arm whose margin MAE falls below the close's on lined games is LEAK-SUSPECT): I12M 12.3714 vs close 11.9117 (n 875, hit False); I1M 12.4120 vs close 11.9117 (n 875, hit False); I2M 12.4791 vs close 11.9117 (n 875, hit False)

Consistency with result_261128.json: not applicable to a rehearsal

## 6. Frozen coefficients, reproduction and rehearsal

Frozen coefficients (fitted on 2018-2024 table rows only; I1M [b_m], I1T [b_t], I2M [a, w_mu, w_v5], I12M [a, w_mu, w_v5, b]):

| arm | coefficients | fit games | excluded (no v5) |
|---|---|---|---|
| I12M | -0.515536, -0.312392, 0.446526, 0.538855 | 5033 | 0 |
| I1M | 0.623771 | 5033 | 0 |
| I1T | 0.812656 | 5033 | 0 |
| I2M | -0.506720, -0.350234, 0.502518 | 5033 | 0 |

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
| base | spread | 875 | 445-430-0 | +15.00 | 1.7% | 50.9% |
| base | total | 877 | 466-411-0 | +55.00 | 6.3% | 53.1% |
| I1 | spread | 875 | 450-425-0 | +25.00 | 2.9% | 51.4% |
| I1 | total | 877 | 480-397-0 | +83.00 | 9.5% | 54.7% |
| base_v5 | spread | 875 | 445-430-0 | +15.00 | 1.7% | 50.9% |
| base_v5 | total | 877 | 466-411-0 | +55.00 | 6.3% | 53.1% |
| I2 | spread | 875 | 456-419-0 | +37.00 | 4.2% | 52.1% |
| I2 | total | 877 | 466-411-0 | +55.00 | 6.3% | 53.1% |
| I12 | spread | 875 | 455-420-0 | +35.00 | 4.0% | 52.0% |
| I12 | total | 877 | 480-397-0 | +83.00 | 9.5% | 54.7% |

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
