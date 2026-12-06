# NCAAF research model: ablations on 2024 validation (quick 261128-64i, T2 part b-1)

Fit 2017-2023 (2016 burn-in), selection on 2024 only; 2025 and 2026 were never read. Margins are home minus away,
errors are actual minus projected. The ESPN close is a reference row only.

Tripwire (selected model, SELECTION-BIASED): lined margin MAE 12.504 vs close 11.912 (leak suspect: False).

**SELECTION-BIASED.** Every 2024 number of the selected configuration (and of every arm) is optimistic: the configuration was chosen from 34 counted evaluations on these same 919 games, the kept steps M9, T1 and T3 cleared the 0.02 keep threshold narrowly, and the calibrators were fitted and chosen on the same rows. The 2025 holdout is the only unbiased read.

**Probability policy.** Primary: RAW model probabilities (moneyline, cover, over): the unsuffixed p_* fields. Secondary: calibrated values carry the suffix '_cal_close_anchored': the cover and over maps were fitted at the ESPN consensus close only and extrapolate one-sided maps at any other line; only meaningful inside the raw-probability range recorded as each calibrator's fit_range (Calibrator.in_fitted_range). Moneyline calibrator: none (unchanged).

**D3 strict sanity check.** Cross-fitted log loss against two no-model baselines: the cross-fitted base rate and a flat 0.5 (ln 2). A calibration map must beat both; one that does not is REJECTED and the head keeps the raw probability (`none`), never the next-best kind. Raw probabilities that lose to a baseline are flagged too:

- cover: base rate (cross-fit) 0.6946, ln 2 0.6931; raw 0.7138 (vs cross-fit base rate LOSES, vs ln 2 LOSES); REJECTED `beta` 0.6940 (vs cross-fit base rate beats, vs ln 2 LOSES; bound hits: b=0 at lower bound 0) -> chosen `none`.

Multiplicity: 34 arms examined (25 structural, 9 calibrator-kind candidates). Not counted (the 2024 items below were looked at before the arms ran):

- B0 (anchor)
- V2 sensitivity
- Q4 refits
- Elo / v5.2 / close references
- T2a smoke runs on 2024 (nf_run.py smoke, no keep rule applied): B0, garbage, cap_hard28, cap_soft35, excl_fcsfcs, hl45 (margin MAE 14.078), hl90_k06_l8 (14.704), fcs_k2, t_level2, normal_cond, t_nocond, turnover_only; the two half-life smoke runs motivated the declared prior-by-mean-weight rule
- T2a smoke ALL_ON configuration on 2024 (margin MAE 12.769, total MAE 12.656): not an arm
- T2a total-head alpha checks on 2024 (l2 / l1 at alpha 1e-3 and 1e-9, total MAE 12.676 / 12.676 / 12.656 / 12.658)

## Arm table (2024, n = 919 evaluation-universe games)

| arm | margin MAE | margin bias | total MAE | total bias | winner | Brier | log loss | cal slope | ECE | FBS-FCS bias | early MAE | late FBS-FBS MAE | decision |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B0 | 12.910 | +0.09 | 12.733 | -0.01 | 72.5% | 0.1715 | 0.5067 | 1.04 | 0.041 | +8.91 | 13.78 | 12.28 | anchor |
| M1_class_intercepts | 12.770 | +0.17 | 12.741 | -0.16 | 71.8% | 0.1715 | 0.5035 | 1.00 | 0.036 | +1.88 | 13.40 | 12.29 | M1 kept (+0.1403) |
| M2_kappa0.6_lambda2 | 12.815 | +0.16 | 12.723 | -0.17 | 72.7% | 0.1700 | 0.5005 | 1.00 | 0.041 | +0.83 | 13.78 | 12.32 | M2 dropped (-0.0454) |
| M2_kappa0.6_lambda4 | 12.918 | +0.01 | 12.696 | +0.14 | 72.9% | 0.1705 | 0.5014 | 1.00 | 0.034 | -1.44 | 14.06 | 12.24 | M2 dropped (-0.1477) |
| M2_kappa0.6_lambda8 | 13.176 | -0.16 | 12.689 | +0.56 | 72.1% | 0.1726 | 0.5071 | 1.01 | 0.033 | -4.62 | 14.67 | 12.25 | M2 dropped (-0.4062) |
| M2_kappa0.8_lambda2 | 12.663 | +0.23 | 12.734 | -0.23 | 73.3% | 0.1690 | 0.4978 | 1.01 | 0.039 | +1.62 | 13.34 | 12.26 | M2 kept (+0.1073) |
| M2_kappa0.8_lambda4 | 12.787 | +0.08 | 12.715 | +0.00 | 71.7% | 0.1701 | 0.5000 | 1.00 | 0.029 | -0.00 | 13.58 | 12.22 | M2 dropped (-0.0167) |
| M2_kappa0.8_lambda8 | 13.085 | -0.09 | 12.716 | +0.29 | 72.3% | 0.1733 | 0.5075 | 0.99 | 0.035 | -2.21 | 14.06 | 12.36 | M2 dropped (-0.3149) |
| M3_halflife45 | 12.662 | +0.20 | 12.774 | -0.36 | 74.0% | 0.1681 | 0.4962 | 1.03 | 0.027 | +2.17 | 13.54 | 12.13 | M3 dropped (+0.0004) |
| M3_halflife90 | 12.646 | +0.22 | 12.750 | -0.29 | 73.8% | 0.1683 | 0.4964 | 1.02 | 0.040 | +1.84 | 13.42 | 12.18 | M3 dropped (+0.0168) |
| M4_cap_hard28 | 12.875 | +0.38 | 12.734 | -0.23 | 72.6% | 0.1698 | 0.5011 | 1.04 | 0.040 | +3.97 | 13.51 | 12.55 | M4 dropped (-0.2125) |
| M4_cap_soft35 | 12.770 | +0.32 | 12.734 | -0.23 | 73.2% | 0.1693 | 0.4990 | 1.03 | 0.043 | +3.06 | 13.37 | 12.46 | M4 dropped (-0.1077) |
| M5_efficiency | 12.604 | +0.30 | 12.734 | -0.23 | 73.3% | 0.1685 | 0.4962 | 1.01 | 0.031 | +1.51 | 13.34 | 12.10 | M5 kept (+0.0591) |
| M6_garbage_filtered | 12.725 | +0.63 | 12.746 | -0.51 | 73.3% | 0.1678 | 0.4968 | 1.07 | 0.028 | +4.47 | 13.88 | 12.08 | M6 dropped (-0.1218) |
| M7_turnover | 12.588 | +0.23 | 12.734 | -0.23 | 73.6% | 0.1684 | 0.4959 | 1.01 | 0.036 | +0.84 | 13.37 | 12.06 | M7 dropped (+0.0154) |
| M8_fcs_block_k1 | 12.648 | +0.34 | 12.734 | -0.23 | 73.0% | 0.1688 | 0.4967 | 1.00 | 0.030 | -0.90 | 13.61 | 12.08 | M8 dropped (-0.0445) |
| M8_fcs_block_k2 | 12.627 | +0.45 | 12.734 | -0.23 | 73.0% | 0.1688 | 0.4968 | 1.00 | 0.030 | -0.06 | 13.53 | 12.08 | M8 dropped (-0.0239) |
| M9_thin_sample | 12.576 | +0.29 | 12.734 | -0.23 | 72.9% | 0.1683 | 0.4954 | 1.02 | 0.034 | +0.86 | 13.30 | 12.10 | M9 kept (+0.0278) |
| M10_home_adaptive | 12.591 | +0.21 | 12.734 | -0.23 | 73.2% | 0.1685 | 0.4961 | 1.02 | 0.034 | +0.86 | 13.30 | 12.11 | M10 dropped (-0.0149) |
| M11_exclude_fcs_fcs | 12.815 | +0.13 | 12.742 | -0.18 | 73.3% | 0.1679 | 0.4949 | 1.01 | 0.036 | -1.37 | 14.05 | 12.07 | M11 dropped (-0.2393) |
| T1_pace_efficiency | 12.576 | +0.29 | 12.697 | -0.25 | 72.9% | 0.1683 | 0.4954 | 1.02 | 0.034 | +0.86 | 13.30 | 12.10 | T1 kept (+0.0367) |
| T2_level_1season | 12.576 | +0.29 | 12.687 | -0.02 | 72.9% | 0.1683 | 0.4954 | 1.02 | 0.034 | +0.86 | 13.30 | 12.10 | T2 dropped (+0.0097) |
| T2_level_2season | 12.576 | +0.29 | 12.685 | +0.06 | 72.9% | 0.1683 | 0.4954 | 1.02 | 0.034 | +0.86 | 13.30 | 12.10 | T2 dropped (+0.0124) |
| T3_median_l1 | 12.576 | +0.29 | 12.666 | +0.42 | 72.9% | 0.1683 | 0.4954 | 1.02 | 0.034 | +0.86 | 13.30 | 12.10 | T3 kept (+0.0309) [SELECTION-BIASED: the selected model] |
| D1_student_t_cond_scale | 12.576 | +0.29 | 12.666 | +0.42 | 72.9% | 0.1684 | 0.4962 | 1.01 | 0.037 | +0.86 | 13.30 | 12.10 | D1 dropped (-0.0008) |
| D2_key_numbers | 12.576 | +0.29 | 12.666 | +0.42 | 72.9% | 0.1682 | 0.4965 | 1.13 | 0.034 | +0.86 | 13.30 | 12.10 | D2 dropped (-0.0011) |

## Paired standard errors of the step gains (2024, same 919 rows)

Gain = mean over games of (|error| before - |error| after); SE of the paired differences; seeded game-level bootstrap 95% interval (4000 resamples, seed 261128). Games within a week are correlated and 34 arms were examined, so these are optimistic about precision. They do not change any keep decision (the rule was pinned).

| step | metric | before | after | kept | gain | SE | z | bootstrap 95% | games better / worse |
|---|---|---|---|---|---|---|---|---|---|
| M1 | margin_mae | B0 | M1_class_intercepts | KEEP | +0.1403 | 0.1038 | +1.35 | [-0.063, +0.350] | 54% / 46% |
| M2 | margin_mae | M1_class_intercepts | M2_kappa0.8_lambda2 | KEEP | +0.1073 | 0.0879 | +1.22 | [-0.065, +0.282] | 51% / 49% |
| M3 | margin_mae | M2_kappa0.8_lambda2 | M3_halflife90 | drop | +0.0168 | 0.0261 | +0.64 | [-0.033, +0.066] | 50% / 50% |
| M4 | margin_mae | M2_kappa0.8_lambda2 | M4_cap_soft35 | drop | -0.1077 | 0.0692 | -1.56 | [-0.248, +0.031] | 48% / 52% |
| M5 | margin_mae | M2_kappa0.8_lambda2 | M5_efficiency | KEEP | +0.0591 | 0.0636 | +0.93 | [-0.064, +0.184] | 50% / 50% |
| M6 | margin_mae | M5_efficiency | M6_garbage_filtered | drop | -0.1218 | 0.0787 | -1.55 | [-0.281, +0.033] | 48% / 52% |
| M7 | margin_mae | M5_efficiency | M7_turnover | drop | +0.0154 | 0.0157 | +0.98 | [-0.015, +0.047] | 51% / 49% |
| M8 | margin_mae | M5_efficiency | M8_fcs_block_k2 | drop | -0.0239 | 0.0372 | -0.64 | [-0.098, +0.048] | 52% / 48% |
| M9 | margin_mae | M5_efficiency | M9_thin_sample | KEEP | +0.0278 | 0.0222 | +1.25 | [-0.017, +0.073] | 53% / 47% |
| M10 | margin_mae | M9_thin_sample | M10_home_adaptive | drop | -0.0149 | 0.0067 | -2.23 | [-0.028, -0.002] | 37% / 43% |
| M11 | margin_mae | M9_thin_sample | M11_exclude_fcs_fcs | drop | -0.2393 | 0.0842 | -2.84 | [-0.407, -0.083] | 50% / 50% |
| T1 | total_mae | M9_thin_sample | T1_pace_efficiency | KEEP | +0.0367 | 0.0249 | +1.47 | [-0.012, +0.086] | 52% / 48% |
| T2 | total_mae | T1_pace_efficiency | T2_level_2season | drop | +0.0124 | 0.0103 | +1.21 | [-0.008, +0.033] | 52% / 48% |
| T3 | total_mae | T1_pace_efficiency | T3_median_l1 | KEEP | +0.0309 | 0.0232 | +1.33 | [-0.015, +0.077] | 51% / 49% |
| cumulative | margin_mae_B0_to_selected | B0 | selected (SELECTION-BIASED) | | +0.3346 | 0.1362 | +2.46 | [+0.066, +0.610] | 52% / 48% |
| cumulative | total_mae_B0_to_selected | B0 | selected (SELECTION-BIASED) | | +0.0669 | 0.0489 | +1.37 | [-0.027, +0.162] | 51% / 49% |

## Steps (fixed order, each against the running best)

| step | metric | threshold | incumbent | incumbent value | best candidate | improvement | decision |
|---|---|---|---|---|---|---|---|
| M1 | margin_mae | 0.02 | B0 | 12.9104 | M1_class_intercepts | +0.1403 | KEEP |
| M2 | margin_mae | 0.02 | M1_class_intercepts | 12.7701 | M2_kappa0.8_lambda2 | +0.1073 | KEEP |
| M3 | margin_mae | 0.02 | M2_kappa0.8_lambda2 | 12.6627 | M3_halflife90 | +0.0168 | drop |
| M4 | margin_mae | 0.02 | M2_kappa0.8_lambda2 | 12.6627 | M4_cap_soft35 | -0.1077 | drop |
| M5 | margin_mae | 0.02 | M2_kappa0.8_lambda2 | 12.6627 | M5_efficiency | +0.0591 | KEEP |
| M6 | margin_mae | 0.02 | M5_efficiency | 12.6036 | M6_garbage_filtered | -0.1218 | drop |
| M7 | margin_mae | 0.02 | M5_efficiency | 12.6036 | M7_turnover | +0.0154 | drop |
| M8 | margin_mae | 0.02 | M5_efficiency | 12.6036 | M8_fcs_block_k2 | -0.0239 | drop |
| M9 | margin_mae | 0.02 | M5_efficiency | 12.6036 | M9_thin_sample | +0.0278 | KEEP |
| M10 | margin_mae | 0.02 | M9_thin_sample | 12.5758 | M10_home_adaptive | -0.0149 | drop |
| M11 | margin_mae | 0.02 | M9_thin_sample | 12.5758 | M11_exclude_fcs_fcs | -0.2393 | drop |
| T1 | total_mae | 0.02 | M9_thin_sample | 12.7336 | T1_pace_efficiency | +0.0367 | KEEP |
| T2 | total_mae | 0.02 | T1_pace_efficiency | 12.6969 | T2_level_2season | +0.0124 | drop |
| T3 | total_mae | 0.02 | T1_pace_efficiency | 12.6969 | T3_median_l1 | +0.0309 | KEEP |
| D1 | moneyline_log_loss | 0.0005 | T3_median_l1 | 0.4954 | D1_student_t_cond_scale | -0.0008 | drop |
| D2 | moneyline_log_loss | 0.0005 | T3_median_l1 | 0.4954 | D2_key_numbers | -0.0011 | drop |

## Selected configuration

Running best after all steps: `T3_median_l1`. Kept steps: M1, M2, M5, M9, T1, T3; dropped: M3, M4, M6, M7, M8, M10, M11, T2, D1, D2.

Changes from B0: `{'class_intercepts': True, 'kappa': 0.8, 'lambda_p': 2.0, 'm_eff': True, 't_pace': True, 'thin': True, 'total_loss': 'l1'}`

Rating config: `{'cap': None, 'class_intercepts': True, 'exclude_fcs_fcs': False, 'garbage': False, 'half_life': None, 'kappa': 0.8, 'lambda_g': 2.0, 'lambda_p': 2.0, 'lambda_to': 16.0, 'prior_by_mean_weight': True}`

Model config: `{'cond_scale': False, 'dist_family': 'normal', 'fcs_block': False, 'fcs_k': 1, 'fcs_tau': 20.0, 'home_adaptive': False, 'home_tau': 60.0, 'key_numbers': False, 'm_eff': True, 'm_to': False, 'ridge_alpha': 0.001, 't_level': None, 't_pace': True, 'thin': True, 'total_loss': 'l1'}`

Calibrators (secondary, labelled `calibrated_close_anchored`): ml: none, cover: none, over: beta

## D3 calibration (2024, week-fold cross-fitted; SELECTION-BIASED: chosen and fitted on the same rows)

| head | n | chosen | cross-fit LL none / platt / beta / isotonic | cross-fit constant LL | chosen beats both baselines | fit range of raw p | bound hits | before slope (se) / ECE | after (out-of-fold) slope (se) / ECE |
|---|---|---|---|---|---|---|---|---|---|
| ml | 919 | none | 0.4954 / 0.4976 / 0.4957 / 0.5056 | 0.6627 | True | [0.033, 1.000] | none | 1.02 (0.08) / 0.034 | 1.02 (0.08) / 0.034 |
| cover | 875 | none | 0.7138 / 0.6946 / 0.6940 / 0.6991 | 0.6946 | False | [0.144, 0.930] | none | 0.12 (0.14) / 0.079 | 0.12 (0.14) / 0.079 |
| over | 877 | beta | 0.6930 / 0.6908 / 0.6905 / 0.6932 | 0.6933 | True | [0.130, 0.824] | a=0 at lower bound 0 | 0.48 (0.18) / 0.055 | 0.71 (0.37) / 0.041 |

## References on identical rows (2024)

margin MAE, n = 875 (games with a v5 replay row and an ESPN margin line):

| source | MAE | bias |
|---|---|---|
| selected (SELECTION-BIASED) | 12.504 | +0.44 |
| B0 | 12.857 | +0.15 |
| elo | 13.636 | +1.44 |
| v5.2_walk_forward | 13.019 | +0.52 |
| espn_close | 11.912 | +1.05 |

total MAE, n = 877 (games with a v5 replay row and an ESPN total line):

| source | MAE | bias |
|---|---|---|
| selected (SELECTION-BIASED) | 12.725 | +0.39 |
| B0 | 12.780 | -0.04 |
| elo | 13.120 | +1.06 |
| v5.2_walk_forward | 12.985 | -0.13 |
| espn_close | 12.694 | +1.66 |

## Questions answerable on 2024

### Q1 FBS-vs-FCS and early-game bias with and without the FCS block

| config | FBS-FCS n | bias | MAE | early bias | early MAE | late FBS-FBS MAE |
|---|---|---|---|---|---|---|
| B0 | 121 | +8.91 | 13.63 | +2.06 | 13.78 | 12.28 |
| incumbent_before_M8 | 121 | +1.51 | 12.24 | +0.56 | 13.34 | 12.10 |
| M8_fcs_block_k1 | 121 | -0.90 | 12.65 | -0.10 | 13.61 | 12.08 |
| M8_fcs_block_k2 | 121 | -0.06 | 12.50 | +0.26 | 13.53 | 12.08 |
| selected (SELECTION-BIASED) | 121 | +0.86 | 12.11 | +0.26 | 13.30 | 12.10 |

### Q3 total lean (model over-lean vs the close total, 2024)

| config | n | model over-lean share | realised over share (non-push) | model total MAE | close total MAE | model minus close mean |
|---|---|---|---|---|---|---|
| B0 | 877 | 68.1% | 52.1% | 12.780 | 12.694 | +1.70 |
| L2_total_head_running_best_before_T3 | 877 | 71.0% | 52.1% | 12.751 | 12.694 | +1.95 |
| L1_median_total_head_T3 (SELECTION-BIASED) | 877 | 62.9% | 52.1% | 12.725 | 12.694 | +1.27 |

Total bias (actual minus projected) by projected-total tier:

| config | tier | n | bias | MAE |
|---|---|---|---|---|
| B0 | <45 | 49 | +0.90 | 10.14 |
| B0 | 45-52 | 273 | +2.00 | 11.94 |
| B0 | 52-59 | 438 | -0.60 | 12.95 |
| B0 | 59-66 | 143 | -2.50 | 14.28 |
| B0 | 66+ | 16 | +1.21 | 14.29 |
| L2_total_head_running_best_before_T3 | <45 | 41 | +0.72 | 8.56 |
| L2_total_head_running_best_before_T3 | 45-52 | 274 | +1.18 | 11.52 |
| L2_total_head_running_best_before_T3 | 52-59 | 430 | -0.59 | 13.19 |
| L2_total_head_running_best_before_T3 | 59-66 | 153 | -2.00 | 14.52 |
| L2_total_head_running_best_before_T3 | 66+ | 21 | -1.35 | 12.80 |
| L1_median_total_head_T3 (SELECTION-BIASED) | <45 | 43 | +0.75 | 8.38 |
| L1_median_total_head_T3 (SELECTION-BIASED) | 45-52 | 313 | +1.92 | 11.54 |
| L1_median_total_head_T3 (SELECTION-BIASED) | 52-59 | 429 | -0.47 | 13.38 |
| L1_median_total_head_T3 (SELECTION-BIASED) | 59-66 | 119 | +0.29 | 14.56 |
| L1_median_total_head_T3 (SELECTION-BIASED) | 66+ | 15 | -5.37 | 12.99 |

### Q4 one-season-ahead FBS-FCS gap (fit <= s-1, score s): FBS-FCS bias / MAE (n)

| config | 2021 | 2022 | 2023 | 2024 |
|---|---|---|---|---|
| B0 | +8.18 / 16.91 (117) | +10.10 / 16.00 (120) | +7.22 / 13.66 (118) | +8.91 / 13.63 (121) |
| selected (SELECTION-BIASED) | -0.71 / 15.63 (117) | +5.73 / 14.81 (120) | +0.43 / 12.58 (118) | +0.86 / 12.11 (121) |
| selected_fcs_block_k1 (SELECTION-BIASED) | +1.04 / 15.56 (117) | +1.50 / 14.33 (120) | +0.68 / 12.50 (118) | -0.73 / 12.58 (121) |
| selected_fcs_block_k2 (SELECTION-BIASED) | +2.07 / 15.52 (117) | +2.76 / 14.27 (120) | -2.41 / 12.85 (118) | +0.22 / 12.37 (121) |

### Q5 home edge by season (non-neutral FBS-FBS)

| season | n | empirical home margin | selected (SELECTION-BIASED): mean residual | selected: adaptive home term | M10 variant: mean residual | M10 mean adaptive term |
|---|---|---|---|---|---|---|
| 2017 (in fit) | 719 | 4.51 | +0.42 | +0.00 | +0.54 | -0.12 |
| 2018 (in fit) | 711 | 4.34 | -0.44 | +0.00 | -0.63 | +0.19 |
| 2019 (in fit) | 716 | 4.62 | +0.44 | +0.00 | -0.41 | +0.85 |
| 2020 (in fit) | 496 | 2.19 | -1.86 | +0.00 | -0.19 | -1.67 |
| 2021 (in fit) | 710 | 3.67 | -0.61 | +0.00 | -0.77 | +0.16 |
| 2022 (in fit) | 716 | 4.15 | -0.59 | +0.00 | -0.85 | +0.26 |
| 2023 (in fit) | 730 | 4.16 | -0.18 | +0.00 | -0.31 | +0.13 |
| 2024 | 738 | 5.25 | +0.41 | +0.00 | +0.31 | +0.10 |

### Q7 FCS-FCS games as rating inputs (M11 excludes them)

M11 FBS-FCS bias -1.37 MAE 14.24; early MAE 14.05 vs incumbent (M9_thin_sample) FBS-FCS bias +0.86 MAE 12.11; early MAE 13.30.

## Prior verdicts (wave-1 inventory) next to the arms that re-test them

| arm / step | inventory item | prior verdict |
|---|---|---|
| M1_class_intercepts | class offsets and home term (opponent-adjusted ridge) | ALREADY BUILT in v7/v7.1 |
| M2 | EB prior shrink / season-to-season prior | ALREADY BUILT in v7/v7.1 |
| M3 | V1 recency {15,30,90} and recency half-life {none,45d} | {none,45d} already in v7/v7.1; V1 {15,30,90} did not pass the validation screen (NO-IMPROVEMENT); v6.1 days-90 level tracker DEAD (cuts over lean, no error gain) |
| M4 | V2 margin cap {21,28,35} | DEAD on the locked holdout (margin MAE 12.2947 vs 12.2919); forward +0.037 MAE PROVISIONAL, half a mean shift |
| M5 | efficiency metrics (success rate, YPP, explosive rate, pts/drive, plays) | ALREADY BUILT in v7/v7.1 |
| M6 | garbage-time filter / V2 garbage-filtered points | ALREADY BUILT in v7/v7.1; V2 variant DEAD on the locked holdout |
| M7 | N4 luck (fumble recovery, turnover margin, one-score vs Pythagorean) | DEAD: holdout 12.2906 vs 12.2919, +0.0013 [-0.017, 0.020] |
| M8 | V4 FCS tier; structural rules FBS-vs-FCS | V4 did not pass the validation screen (NO-IMPROVEMENT); structural FBS-vs-FCS rule NO-GO (0 of 16 GO) |
| M9 | thin-sample interactions | no prior verdict in the inventory |
| M10 | V3 per-team home edge | did not pass the validation screen (NO-IMPROVEMENT); a season-varying league home edge was not listed |
| M11 | backfill of FCS-vs-FCS history (groups 80/81) | accepted by waiver (fcs-append rule ACCEPT, Brier delta -0.00062 n.s.); the earlier v5 test (cfb_v5_history_impact) REJECTED it on Brier +0.0011 |
| T1 | V7 multiplicative total (plays x pts/drive) | failed the validation screen; forward total MAE +0.115 vs v7.1 (first read), WEAK POSITIVE (about 1% of MAE) |
| T2 | recent scoring level tracker (cfb_total_level_tracker; v6.1 days-90) | v6.1 DEAD: cuts over lean, no error gain |
| T3 | median target for a skewed total (loss-report question Q3) | no prior verdict in the inventory |
| D1 | SD model on |mu|, total, early, FCS | listed as buildable, untested |
| D2 | keyed margin pmf (3, 7) | listed as buildable, untested |
| D3 | V6 beta calibration of cover/over probabilities | IMPROVES-MODEL-PROVISIONAL (cover Brier +0.0086 holdout, +0.0161 forward; Holm 0.031 over 31): calibration only, v7.1 probabilities carry no information beyond the close |

## Variants (labelled, never primary)

V2 (fit without 2020): margin MAE 12.577, total MAE 12.672, log loss 0.4953.
V1 (CFBD priors): {'built': False, 'label': 'LEAK-RISK (current-revised priors, as_published_verified false); never primary', 'reason': 'SKIPPED by orchestrator decision (2026-11-28): CFBD priors are revised, not as-published, data (leak risk) and can never be primary; nf_ratings also has no prior-mean hook'}

