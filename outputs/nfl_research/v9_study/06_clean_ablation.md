# NFL clean ablation, 2017-2024 walk-forward (script 06)

All variants are scored on the identical 2209 games (seasons 2017-2024; each season is predicted by a model fit only on earlier seasons). 2025-2026 games were never loaded. Every number below is the model's own prediction error; no market line is used as an input or as a comparison.

- Games per season: {2017: 267, 2018: 267, 2019: 267, 2020: 269, 2021: 285, 2022: 284, 2023: 285, 2024: 285}
- Paired bootstrap: 5000 resamples of games, seed 20261206. A negative MAE difference means the variant has lower error than the reference. The 95% interval is the 2.5th to 97.5th percentile of the resampled difference; if it excludes 0 the gap is unlikely to be sampling noise alone. Games in the same week are not independent, so the interval is a little too narrow.
- One setting for all variants: Joint Ridge half-life 140 days, RidgeCV alphas [10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0] (chosen inside each training window only).
- Excluded everywhere (chosen after looking at evaluation residuals): is_den_home, is_home_modern. Two reference rows add is_home_modern back, labelled UNCLEAN.

## Plain-language summary

MAE is the average miss in points; lower is better. A difference is only worth believing if its paired bootstrap interval excludes zero and most seasons agree.

- Margin, Joint Ridge Full vs Elo-only: MAE 10.2457 vs 10.2865 (diff -0.0408, the 95% interval includes zero, so it cannot be told apart from noise; better in 5/8 seasons). Rich set: diff -0.0444, the 95% interval includes zero, so it cannot be told apart from noise. Winner probability: Brier diff +0.00008 (Joint Ridge Full) and +0.00082 (Rich); positive means worse than Elo-only; Joint Ridge Full: the 95% interval includes zero, so it cannot be told apart from noise on Brier and the 95% interval includes zero, so it cannot be told apart from noise on log loss.
- Total, leak-free Joint Ridge Full vs 02's pts-only model as written: diff -0.1184 (the 95% interval excludes zero; better in 7/8 seasons). The comparison with both sides free of any roof flag is -0.1685 (the 95% interval excludes zero; 8/8 seasons); the as-written baseline carries the observed is_dome flag, which is why the two figures differ.
- How much was the observed-weather leak: adding observed wind/temp/roof to the leak-free model changes MAE by -0.0598 (the 95% interval excludes zero). Roof state alone is -0.0398. A stadium-based flag that live pricing can actually know (retractable roofs count as indoor) gives -0.0403 (the 95% interval excludes zero). Whatever observed wind and cold add beyond the roof flag is the part that would need a real pre-kickoff forecast to use.
- Headline restated: pts-only as written 10.9380 -> clean structural 10.8196 (-0.1184) -> with a knowable dome flag 10.7793 (-0.1587) -> with observed weather [UNCLEAN] 10.7598 (-0.1782).
- The forecast-weather variant could not be built (no historical pre-kickoff forecasts exist for 2016-2024); see the section near the end.
- Caveat: script 05's builder constants (half-life 140 and the other ridge settings) were picked by the earlier tool while looking at these same seasons, so even these clean numbers are mildly optimistic. The locked 2025-2026 holdout is the only unbiased check.

## Margin (home minus away points)

Baseline: Elo-only. N = 2209 for every row.

| Variant | N | MAE | RMSE | Bias | MAE diff vs baseline | 95% CI | CI excludes 0 | Seasons better |
|---|---|---|---|---|---|---|---|---|
| Elo-only (BASELINE) | 2209 | 10.2865 | 13.3155 | +0.4125 | - | - | - | - |
| Joint Ridge Full | 2209 | 10.2457 | 13.2438 | +0.3797 | -0.0408 | [-0.1202, +0.0436] | no | 5/8 |
| Rich set (05) | 2209 | 10.2421 | 13.2406 | +0.3688 | -0.0444 | [-0.1243, +0.0409] | no | 5/8 |
| Elo-only + is_home_modern [UNCLEAN, post-hoc feature] | 2209 | 10.2932 | 13.3385 | +0.0665 | +0.0067 | [-0.0182, +0.0328] | no | 1/8 |
| Joint Ridge Full + is_home_modern [UNCLEAN, post-hoc feature] | 2209 | 10.2422 | 13.2604 | +0.1110 | -0.0443 | [-0.1272, +0.0426] | no | 5/8 |

Other paired comparisons (margin):

| Variant | vs | MAE diff (variant - reference) | 95% CI | CI excludes 0 | Seasons better |
|---|---|---|---|---|---|
| Rich set (05) | Joint Ridge Full | -0.0036 | [-0.0374, +0.0304] | no | 4/8 |
| Joint Ridge Full + is_home_modern [UNCLEAN, post-hoc feature] | Joint Ridge Full | -0.0035 | [-0.0227, +0.0167] | no | 5/8 |

Per-season MAE difference vs Elo-only (negative = variant better):

| Variant vs reference | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 |
|---|---|---|---|---|---|---|---|---|
| Joint Ridge Full vs Elo-only | -0.127 | -0.152 | +0.135 | +0.010 | -0.079 | -0.095 | +0.005 | -0.022 |
| Rich set (05) vs Elo-only | -0.096 | -0.183 | +0.059 | +0.046 | -0.011 | -0.145 | +0.013 | -0.040 |
| Elo-only + is_home_modern [UNCLEAN, post-hoc feature] vs Elo-only | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.038 | +0.018 | -0.004 |
| Joint Ridge Full + is_home_modern [UNCLEAN, post-hoc feature] vs Elo-only | -0.127 | -0.152 | +0.135 | +0.010 | -0.102 | -0.100 | +0.007 | -0.023 |

### Winner probability (home win, 2018-2024, non-ties, N = 1935)

Predicted margin is mapped to a win probability by a logistic fit (C=10) on earlier seasons' out-of-fold predictions, as in script 04. Lower Brier and log loss are better.

| Variant | N | Brier | Log loss | Winner-correct | Brier diff vs Elo-only [95% CI] | Log loss diff vs Elo-only [95% CI] | Brier CI excl. 0 | Log loss CI excl. 0 |
|---|---|---|---|---|---|---|---|---|
| Elo-only (BASELINE) | 1935 | 0.22251 | 0.63676 | 0.6413 | - | - | - | - |
| Joint Ridge Full | 1935 | 0.22259 | 0.63723 | 0.6491 | +0.00008 [-0.00262, +0.00281] | +0.00048 [-0.00571, +0.00674] | no | no |
| Rich set (05) | 1935 | 0.22332 | 0.63872 | 0.6475 | +0.00082 [-0.00206, +0.00374] | +0.00197 [-0.00466, +0.00866] | no | no |
| Elo-only + is_home_modern [UNCLEAN, post-hoc feature] | 1935 | 0.22285 | 0.63796 | 0.6398 | +0.00035 [-0.00049, +0.00117] | +0.00120 [-0.00070, +0.00307] | no | no |
| Joint Ridge Full + is_home_modern [UNCLEAN, post-hoc feature] | 1935 | 0.22277 | 0.63809 | 0.6522 | +0.00027 [-0.00254, +0.00314] | +0.00133 [-0.00505, +0.00790] | no | no |

## Total (home plus away points)

Baseline: pts-only (02 as written, observed is_dome). N = 2209 for every row.

| Variant | N | MAE | RMSE | Bias | MAE diff vs baseline | 95% CI | CI excludes 0 | Seasons better |
|---|---|---|---|---|---|---|---|---|
| pts-only (02 as written, observed is_dome) (BASELINE) | 2209 | 10.9380 | 13.8370 | -0.0807 | - | - | - | - |
| pts-only, no dome flag | 2209 | 10.9881 | 13.9063 | -0.1572 | +0.0501 | [+0.0089, +0.0917] | YES | 2/8 |
| Joint Ridge Full, NO weather/dome/Denver (leak-free) | 2209 | 10.8196 | 13.7484 | -0.2687 | -0.1184 | [-0.2240, -0.0118] | YES | 7/8 |
| Joint Ridge Full + live-style dome flag (retractable = indoor) | 2209 | 10.7793 | 13.6766 | -0.1314 | -0.1587 | [-0.2554, -0.0611] | YES | 8/8 |
| Joint Ridge Full + observed is_dome only [UNCLEAN] | 2209 | 10.7798 | 13.6912 | -0.1461 | -0.1582 | [-0.2554, -0.0612] | YES | 8/8 |
| Joint Ridge Full + observed wind/temp/dome [UNCLEAN] | 2209 | 10.7598 | 13.6587 | -0.1749 | -0.1782 | [-0.2811, -0.0750] | YES | 8/8 |
| Rich total (05 cols), leak-free | 2209 | 10.8264 | 13.7401 | -0.2101 | -0.1116 | [-0.2128, -0.0072] | YES | 7/8 |
| 05 pts-only: recent_tot_base + pts_proj_sum_c (diagnostic) | 2209 | 10.8934 | 13.7972 | -0.2299 | -0.0446 | [-0.1327, +0.0436] | no | 4/8 |

Other paired comparisons (total). These isolate one change at a time:

| Variant | vs | MAE diff (variant - reference) | 95% CI | CI excludes 0 | Seasons better |
|---|---|---|---|---|---|
| Joint Ridge Full, NO weather/dome/Denver (leak-free) | pts-only, no dome flag | -0.1685 | [-0.2705, -0.0667] | YES | 8/8 |
| Joint Ridge Full + observed wind/temp/dome [UNCLEAN] | Joint Ridge Full, NO weather/dome/Denver (leak-free) | -0.0598 | [-0.1064, -0.0124] | YES | 7/8 |
| Joint Ridge Full + observed is_dome only [UNCLEAN] | Joint Ridge Full, NO weather/dome/Denver (leak-free) | -0.0398 | [-0.0734, -0.0068] | YES | 7/8 |
| Joint Ridge Full + live-style dome flag (retractable = indoor) | Joint Ridge Full, NO weather/dome/Denver (leak-free) | -0.0403 | [-0.0782, -0.0033] | YES | 6/8 |
| Rich total (05 cols), leak-free | Joint Ridge Full, NO weather/dome/Denver (leak-free) | +0.0068 | [-0.0238, +0.0381] | no | 4/8 |
| 05 pts-only: recent_tot_base + pts_proj_sum_c (diagnostic) | pts-only, no dome flag | -0.0947 | [-0.1742, -0.0148] | YES | 4/8 |
| 05 pts-only: recent_tot_base + pts_proj_sum_c (diagnostic) | Joint Ridge Full, NO weather/dome/Denver (leak-free) | +0.0738 | [-0.0182, +0.1607] | no | 1/8 |

Per-season MAE difference vs the stated baseline (negative = variant better):

| Variant vs reference | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 |
|---|---|---|---|---|---|---|---|---|
| pts-only, no dome flag vs baseline | +0.067 | -0.031 | +0.022 | +0.145 | +0.021 | +0.175 | +0.031 | -0.029 |
| Joint Ridge Full, NO weather/dome/Denver (leak-free) vs baseline | -0.239 | -0.059 | -0.123 | -0.371 | -0.027 | +0.090 | -0.094 | -0.141 |
| Joint Ridge Full + live-style dome flag (retractable = indoor) vs baseline | -0.243 | -0.035 | -0.152 | -0.462 | -0.076 | -0.029 | -0.145 | -0.141 |
| Joint Ridge Full + observed is_dome only [UNCLEAN] vs baseline | -0.249 | -0.046 | -0.150 | -0.457 | -0.067 | -0.035 | -0.127 | -0.150 |
| Joint Ridge Full + observed wind/temp/dome [UNCLEAN] vs baseline | -0.260 | -0.049 | -0.167 | -0.422 | -0.137 | -0.055 | -0.157 | -0.189 |
| Rich total (05 cols), leak-free vs baseline | -0.152 | -0.077 | -0.084 | -0.351 | -0.060 | +0.092 | -0.116 | -0.156 |
| 05 pts-only: recent_tot_base + pts_proj_sum_c (diagnostic) vs baseline | -0.232 | +0.098 | +0.063 | -0.462 | +0.065 | +0.117 | -0.017 | -0.008 |

Per-season MAE difference for the one-change comparisons:

| Variant vs reference | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 |
|---|---|---|---|---|---|---|---|---|
| Joint Ridge Full, NO weather/dome/Denver (leak-free) vs pts-only, no dome flag | -0.306 | -0.028 | -0.145 | -0.516 | -0.048 | -0.085 | -0.125 | -0.112 |
| Joint Ridge Full + observed wind/temp/dome [UNCLEAN] vs Joint Ridge Full, NO weather/dome/Denver (leak-free) | -0.020 | +0.011 | -0.043 | -0.051 | -0.109 | -0.145 | -0.064 | -0.048 |
| Joint Ridge Full + observed is_dome only [UNCLEAN] vs Joint Ridge Full, NO weather/dome/Denver (leak-free) | -0.010 | +0.013 | -0.026 | -0.085 | -0.039 | -0.125 | -0.033 | -0.009 |
| Joint Ridge Full + live-style dome flag (retractable = indoor) vs Joint Ridge Full, NO weather/dome/Denver (leak-free) | -0.004 | +0.025 | -0.029 | -0.090 | -0.049 | -0.119 | -0.052 | +0.000 |
| Rich total (05 cols), leak-free vs Joint Ridge Full, NO weather/dome/Denver (leak-free) | +0.088 | -0.017 | +0.039 | +0.020 | -0.032 | +0.001 | -0.022 | -0.015 |
| 05 pts-only: recent_tot_base + pts_proj_sum_c (diagnostic) vs pts-only, no dome flag | -0.298 | +0.129 | +0.041 | -0.607 | +0.044 | -0.058 | -0.048 | +0.021 |
| 05 pts-only: recent_tot_base + pts_proj_sum_c (diagnostic) vs Joint Ridge Full, NO weather/dome/Denver (leak-free) | +0.008 | +0.157 | +0.187 | -0.091 | +0.093 | +0.026 | +0.076 | +0.133 |

### Forecast-weather variant: NOT BUILT

The live Open-Meteo forecast capture file only holds 2026-dated records, so no 2016-2024 game has a pre-kickoff forecast. The 2026 games are in the locked holdout and were not loaded. A forecast-vs-no-weather comparison on this window cannot be built without archiving historical forecasts first. The live file (data\weather\nfl_historical.jsonl) has 258 records by year {'2026': 258}; forecast records dated 2024 or earlier: 0 of 2209 evaluation games.

### Dome flag check

The live-style flag treats every home stadium in the live venue catalog with a fixed or retractable roof as indoor (stadium name based, so relocated home games are handled). Counts of 2017-2024 games by (flag|observed roof label), where the observed label is what the old scripts used: {'1|dome': 339, '0|outdoors': 1529, '1|open': 46, '1|closed': 295}. Games with observed roof label 'open' (retractable roof open at kickoff): 46.

### Opener join check

Of 2209 evaluation rows, 476 have a complete opener (spread and total) by ESPN id (the correct key, as in script 05; by season {2023: 192, 2024: 284}) and 0 by nflverse game_id (the key script 04 used). No opener or closing line is used in this script.

Runtime: 41.0 s. Raw numbers: 06_clean_ablation.json.
