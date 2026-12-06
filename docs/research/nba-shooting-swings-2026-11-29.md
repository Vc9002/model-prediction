# NBA shooting and scoring swings: how much is predictable pre-game? (2026-11-29)

Research only. Nothing here changes serving, the registry, `config/`, any auto-buyer state or any ledger, and nothing is proposed for promotion. The question is accuracy of final margin and total, judged on MAE, bias, winner-correct rate, Brier, log loss and calibration over all settled games in each window.

**Hypothesis (operator):** part of game-to-game variation in NBA margin and total is predictable pre-game from persistent components: (a) team shooting skill (3P%, FT%, eFG%) with proper shrinkage, (b) shot profile, (c) pace and its matchup interaction, (d) rest and travel, (e) lineup availability from the official injury report at decision time.

## Verdict

- **Single-game shooting swings are not predictable, and the data say so tightly.** Observed SD of single-game team 3P% is 8.5 pp against a pure-binomial floor of 8.4 pp (excess 1.3 pp in the train+validation window, 0.25 pp in the later window). Prior shrunk shooting skill (team-level or player-roster based) explains **1.1% to 1.35%** of next-game 3P% variance. Shooting-skill and shot-profile features add nothing to margin or total accuracy in either tier, on validation or on the locked holdout.
- **Pace and the pace matchup add nothing** to margin or total over the champion v9 / v9.2 means (ridge shrinks them to zero; the paired delta CI is [-0.005, +0.005]).
- **The one repeatable gain is lineup availability (injury report at tip minus 60 minutes), and only on margin; its size against what actually serves (raw v9) is small and, on the locked holdout, not distinguishable from zero.** Measured against the train-recalibrated v9 (so recalibration is not credited), adding the availability group lowers margin MAE by 0.21 on validation and 0.15 on the holdout (95% CIs exclude zero, n = 609 and 584). Measured against raw v9, the serving baseline, the same group is -0.36 [-0.58, -0.16] on validation but only **-0.09 [-0.24, +0.07] on the holdout**, because the train-fitted recalibration of v9 is itself 0.06 worse than raw v9 on the holdout. On the larger self-built baseline (Tier A, not v9) the group lowers margin MAE by 0.20 and 0.17 (n = 1,879 and 2,112, CIs exclude zero). That is roughly 1.5% of margin MAE at best, and it does not help the total. The Tier A holdout window contains both Tier B windows, so these are not four independent confirmations.
- **Rest and travel:** nominal margin help on validation in Tier A (-0.08) that does not hold on the holdout in either tier. Not supported.
- **Late status flips** (Questionable resolving to Out or Available in the last hour) are a small hindsight-only residual signal: R2 0.1% to 0.5% of the margin residual in Tier A, and a single window (Tier B holdout) at 2.2%. Not a usable pre-game feature as built, and not consistent across windows.
- **The remainder is luck by construction:** realised shooting surprise versus prior skill explains 59% to 64% of margin variance and 47% to 49% of total variance. The part of margin variance that the spread of prior shooting skill can carry is **8.2% to 8.6%** (4.3 to 4.5 points SD) and of total **2.2% to 2.3%**, and that figure includes the share of general team quality that shows up as shooting efficiency.

Overall: the hypothesis as stated about **shooting** is not supported. The small predictable component in margin is availability, which the project already tracks (the v10 player layer). Totals show no improvable component from any group tested.

## 1. Data inventory

| Source | Coverage | Used |
|---|---|---|
| ESPN summary box and play-by-play, `data/research/nba_v10/games/espn_boxscores` + `espn_plays` | 10,212 games 2016-17 to 2023-24, player rows with 3PA/FTA/FGM, plus-minus, DNP | yes |
| ESPN live captures `data/availability/nba/espn_boxscores` | 3,506 games 2024-01 to 2026-11 (750 overlap with the above) | yes, dates before 2026-02-23 only |
| Derived tables (this study) | 12,622 completed games with a box (11,961 before 2026-02-23; 661 on or after), 25,244 team rows, 326,683 player rows, all under `E:\model-prediction-runtime\research\nba_shooting_swings\` | yes |
| Official injury index `data/research/nba_v10/player/injury_index.jsonl` | 2021-10 to 2026-02 (parsed PDFs with `observed_at_utc`) | availability features (97.6% of games from 2021-10-19 have a decision-time report; 61% of all Tier A games) |
| Runtime injury rows `E:\model-prediction-runtime\injury_reports\nba\<date>\rows.jsonl` | 2026-11-21 to 11-29: 50,166 rows, 68 games, 50 with a complete capture | outcome-free status-transition table only (section 5) |
| v9 research replay `data/research/nba_v10/harness/v9.jsonl`, `v91_total_final.jsonl` | 2,811 games 2024-01-29 to 2026-02-22 with `model_margin`, `model_total`, archived closing lines | Tier B baselines |
| Closing lines (same harness rows) | the 2,811 games | accuracy reference only |

No backfill was needed and none was fetched. Gaps: the 2016-17 and 2017-18 regular seasons carry about 1,067 of 1,230 boxes each (13% missing), so those seasons only warm up the state; model rows start 2018-10-01. 90 of 2,811 harness games (3.2%, playoff and late-April games) have no stored ESPN box and are dropped from Tier B; Tier B n = 2,721. No NBA-wide shot-location data is used; rim versus mid shot share is derived from play-by-play text (layup, dunk, tip, or a stated distance of 4 ft or less counts as rim; every other two-point attempt counts as mid), so it is approximate.

**Registry holdout.** `features/nba_player_ratings.HOLDOUT_START` and `nba_replay_harness.NBA_HOLDOUT_START` are 2026-02-23, and the replay review notes that it was touched twice before. The captures run to 2026-11-28, but this study reads nothing on or after 2026-02-23: all fitting, tuning, selection and my own 60/20/20 are strictly earlier. This is a deliberate conflict with "all settled games": the 661 post-registry-holdout games with boxes were not used. My locked holdout is the last 20% of dates inside the pre-registry window (Tier A: 2024-05-13 to 2026-02-22; Tier B: 2025-11-28 to 2026-02-22).

**Not available / not verified.** There is no v10-anchor replay for these games, and the harness has no v9.2 total replay of its own: the v9.2 total mean equals the v9.1 total mean (`outputs/nba/v10_harness/v92_total_shrink.md`: the shrink acts on the over probability, not the mean), and that is the "v9.2" baseline used here. For the anchor reference I report the archived closing line's own error on the same games, labelled "line reference". The harness's walk-forward claim (`replay_dates` plus `games_before`) is taken from its source and docstring; I did not rerun v9.

## 2. Method

- **Point-in-time.** Features for a game on ET date D use boxes of games on dates strictly before D, schedule facts, and injury-report rows observed at or before tip minus 60 minutes (`DECISION_LEAD`). The game's own box is never an input. Fitted constants (decay half-life in games and shrinkage strength in attempts) are tuned on the Tier A train window only, by out-of-sample binomial deviance of the next game, and frozen (`tune.json`: 3P half-life 80 games, k = 2,500 attempts; FT 40 games, k = 400; 2P 20 games, k = 400; the deviance surface is nearly flat: 0.65256 best against 0.65292 worst for 3P).
- **Features** (`features.py`): shoot (team-level shrunk off/def 3P, 2P, FT; player-roster shrunk 3P and FT using rotation weights), profile (3PA rate, FTA rate, rim and mid share, turnover rate, offensive rebound rate, taken and allowed), pace (prior possessions, sum, product, gap), rest (rest days, back-to-back, 3-in-4, 4-in-6, travel miles, time-zone shift, altitude), avail (minutes-weighted expected missing rotation minutes, expected quality-weighted points lost, and questionable minutes, from report status at decision time; nominal play probabilities 0, 0.25, 0.5, 0.9 as in `nba_player_availability.py`; rotation = last 10 team games, minutes from prior games only). The fitted v10 coefficient files are not used. Margin models use home-minus-away matchup differences; total models use sums.
- **Splits.** `validation.chronological_split` (complete-date 60/20/20), reused as is. `production_feature_ablation.py` and `roadmap_challenger.py` are binary-classification harnesses over `ValidationRow` and `FeatureStore`, so they cannot take a regression frame; the drop-one and add-one ablation, date-block bootstrap and placebo are re-implemented in `study.py`.
- **Tier B (primary, v9 baseline).** The 2,721 harness games. Baselines: raw v9 (margin and total), raw v9.2 total mean, v9 recalibrated on train only (`a + b*v9`, so recalibration is not credited as a feature gain), and recalibrated plus features (ridge on the residual, or small gradient boosting: depth 2, learning rate 0.03, 40 to 250 iterations). Train 1,528 / validation 609 / holdout 584 games.
- **Tier A (secondary, NOT v9).** 9,650 games 2018-10 to 2026-02 with a self-built points-level baseline (decayed shrunk points for and against, playoff flag). Train 5,659 / validation 1,879 / holdout 2,112.
- **Winner and Brier.** Win probability is `Phi(pred / sigma)` with sigma the validation residual SD of each model. Calibration slope is the logistic slope of outcome on logit(p); ECE is over deciles.
- **Holdout once.** `study.py validate` selected alphas and iteration counts on validation and wrote `frozen.json`; `study.py holdout` then refit on train only with the frozen settings and evaluated the holdout in a single run, and refuses to run again. The frozen files are bit-identical after the later ruff reformat (re-run check: features, tune, frozen and validation results all identical).
- **Uncertainty.** 95% intervals are paired date-block bootstrap (2,000 draws, resampling game dates). Placebo: whole feature rows shuffled across games, refit with validation-chosen alpha, 200 times.

## 3. Variance decomposition

Exact identity per team-game: `pts = E + L3 + L2 + LFT`, where `E = 3*3PA*p3 + 2*2PA*p2 + FTA*pft` uses prior-only skill `p` and realised attempts, and the L terms are realised makes minus prior-skill expectation, in points. These are "unpredicted by prior skill", an upper bound on pure luck (they also hold shot quality, defence on the night and in-season skill change); the binomial floor is the lower bound. Share of variance is `Cov(component, target)/Var(target)`: the shares sum to 100% and do not depend on entry order, but the attempts-based term E and the make surprises are negatively correlated through misses leading to extra attempts, so the individual shares are descriptive, not additive causes.

| Window | Games | SD margin | SD total |
|---|---|---|---|
| train + validation (2018-10-16 to 2024-05-12) | 7,538 | 14.74 | 20.39 |
| holdout window (2024-05-13 to 2026-02-22), computed once after freezing | 2,112 | 15.84 | 19.92 |

| Target | Component | SD (pts), train+val | share of variance, train+val | SD, holdout | share, holdout |
|---|---|---|---|---|---|
| margin | attempts x prior skill (E) | 9.74 | 14.8% | 10.69 | 24.3% |
| margin | 3P surprise | 12.01 | 50.1% | 12.11 | 44.6% |
| margin | 2P surprise | 10.42 | 31.9% | 10.19 | 28.6% |
| margin | FT surprise | 2.97 | 3.2% | 2.96 | 2.6% |
| total | attempts x prior skill (E) | 14.78 | 43.5% | 14.77 | 42.6% |
| total | 3P surprise | 11.98 | 31.2% | 12.63 | 33.3% |
| total | 2P surprise | 10.69 | 22.9% | 10.58 | 21.7% |
| total | FT surprise | 3.01 | 2.4% | 2.97 | 2.4% |

| Quantity | train+val | holdout window |
|---|---|---|
| R2 of margin on realised shooting surprise (team prior) | 63.7% | 59.1% |
| R2 of margin on the same terms with a league-constant prior | 71.0% | 68.9% |
| R2 of total on realised shooting surprise (team prior) | 48.7% | 47.3% |
| R2 of total on actual possessions | 24.3% | 26.1% |
| R2 of total on the prior-expected possessions | 5.0% | 8.0% |
| R2 of total on surprise plus actual possessions (either order) | 76.0% | 77.0% |
| SD of team 3P%: observed / binomial floor / excess | 8.49 / 8.38 / 1.31 pp | 8.02 / 8.01 / 0.25 pp |
| Mean 3PA per team-game | 34.2 | 37.3 |
| R2 of next-game 3P% on prior: team-level / player-roster | 1.10% / 1.35% | 0.99% / 1.19% |
| Slope of realised 3P% on prior expectation (team / player) | 1.14 / 1.07 | 1.06 / 1.02 |
| SD of points implied by the spread of prior shooting skill: margin / total | 4.32 / 3.02 | 4.54 / 3.03 |
| Share of variance that spread represents: margin / total | 8.6% / 2.2% | 8.2% / 2.3% |

Single-game 3P luck is worth about 8.4 points of SD per team-game (3 x sqrt(34.2 x 0.359 x 0.641)); the margin sees 12 points of 3P-surprise SD against a total margin SD of 14.7. Prior skill is calibrated (slopes near 1) but its spread is tiny (0.8 pp SD), which is why it explains about 1% of next-game 3P%.

## 4. Predictability test

Margin MAE and total MAE are in points. "ref" is the recalibrated v9 (margin) or recalibrated v9.2 mean (total) in Tier B, and the self-built points-level ridge in Tier A.

### Tier B (primary): champion v9 margin and v9.2 total mean plus features

| Margin, n | recal v9 MAE | raw v9 MAE | closing-line reference MAE | ridge all-groups MAE [delta vs ref, 95% CI] | boosted all-groups MAE [delta] |
|---|---|---|---|---|---|
| validation, 609 | 10.883 | 11.035 | 10.343 | 10.606 [-0.277, -0.456 to -0.100] | 10.747 [-0.136, -0.309 to +0.026] |
| holdout, 584 | 11.833 | 11.769 | 11.189 | 11.750 [-0.083, -0.258 to +0.096] | 11.672 [-0.162, -0.310 to -0.000] |

| Margin quality | validation: recal v9 | validation: ridge all | holdout: recal v9 | holdout: ridge all |
|---|---|---|---|---|
| Bias (actual minus model) | -0.29 | -0.33 | -0.77 | -0.81 |
| Winner-correct | 0.693 | 0.731 (delta +0.038, +0.016 to +0.060) | 0.613 | 0.622 (delta +0.009, -0.012 to +0.031) |
| Brier | 0.1963 | 0.1929 (delta -0.0034, -0.0074 to +0.0004) | 0.2322 | 0.2309 (delta -0.0014, -0.0058 to +0.0034) |
| Log loss | 0.5773 | 0.5683 | 0.6568 | 0.6546 |
| Calibration slope / ECE | 1.25 / 0.056 | 1.14 / 0.047 | 0.76 / 0.049 | 0.70 / 0.057 |

Boosted holdout winner-correct is 0.640 (delta +0.027, +0.008 to +0.048) on holdout and 0.700 (delta +0.007) on validation.

| Total, n | recal v9.2 MAE | raw v9.2 mean MAE | raw v9 MAE | line reference MAE | ridge all-groups MAE [delta] |
|---|---|---|---|---|---|
| validation, 609 | 14.604 | 14.405 | 14.879 | 14.153 | 14.606 [+0.002, -0.004 to +0.009] |
| holdout, 584 | 15.604 | 15.495 | 15.534 | 14.682 | 15.602 [-0.002, -0.007 to +0.003] |

Total bias (actual minus model): recal v9.2 -0.87 on validation and -2.70 on the holdout; raw v9.2 mean +1.16 and -0.59; raw v9 +5.27 and +2.52. The recalibration slope fitted on train (1.32) does not carry to the later window, which is a baseline-stability finding in its own right: the train-fitted linear correction is worse than the raw v9.2 mean on the holdout (MAE 15.604 against 15.495). Total RMSE, calibration slope: recal v9.2 18.38 / 0.78 on validation, 19.46 / 0.92 on the holdout. The all-group total ridge chose its largest alpha (features shrunk to zero), so ridge_all equals the baseline.

**Against the raw serving baselines (what actually serves; `vs_raw.py`, same frozen fits, paired date-block bootstrap, no refit).** Delta MAE, candidate minus raw; winner-correct and Brier deltas for margin:

| Window | recal v9 | ridge all | boosted all | add avail | add shoot |
|---|---|---|---|---|---|
| margin validation (raw MAE 11.035) | -0.151 [-0.275, -0.029] | -0.428 [-0.681, -0.189] | -0.287 [-0.545, -0.055] | -0.359 [-0.584, -0.158] | -0.161 [-0.328, +0.002] |
| margin holdout (raw MAE 11.769) | +0.064 [-0.032, +0.171] | -0.019 [-0.237, +0.207] | -0.097 [-0.289, +0.105] | -0.087 [-0.240, +0.071] | +0.073 [-0.064, +0.222] |
| total validation (raw v9.2 mean MAE 14.405) | +0.199 [+0.003, +0.411] | +0.202 [+0.005, +0.417] | +0.226 [-0.025, +0.489] | +0.200 [+0.004, +0.412] | +0.197 [-0.002, +0.408] |
| total holdout (raw v9.2 mean MAE 15.495) | +0.109 [-0.112, +0.327] | +0.107 [-0.116, +0.328] | +0.100 [-0.161, +0.353] | +0.109 [-0.111, +0.326] | +0.105 [-0.125, +0.335] |

Winner-correct versus raw v9 (holdout): ridge all +0.010 [-0.010, +0.033], boosted all +0.029 [+0.009, +0.050], add avail +0.014 [-0.005, +0.034]; Brier deltas all within +/-0.0006 with intervals spanning zero (raw winner-correct 0.611). On validation ridge all is +0.038 [+0.016, +0.059]. So the margin story against the serving baseline is: clearly better on validation, small and not statistically separable from zero on the holdout. For totals, the train-fitted linear recalibration of v9.2 is itself worse than the raw v9.2 mean on both windows, and no feature model recovers that (the +/-0.005 intervals against the recalibrated reference in the tables above come from the all-groups ridge choosing its largest alpha and zeroing the features, not from precision; the fixed-alpha twin with a real fit is +0.39 [+0.21, +0.57] on validation and +0.35 [+0.12, +0.59] on the holdout against the recalibrated reference, i.e. worse). `vs_raw.py` first checks that its re-derived ridge predictions equal the stored ones.

The closing-line reference is the archived line's own error on the same games, reported as the proxy for the v10 anchor (no anchor replay exists). It is an accuracy reference, not a target.

### Tier A (secondary, self-built baseline, NOT v9)

| Target, window | ref MAE | ridge all MAE [delta, 95% CI] | boosted all MAE [delta] | winner-correct ref -> ridge all | Brier ref -> ridge all |
|---|---|---|---|---|---|
| margin, validation 1,879 | 10.933 | 10.740 [-0.193, -0.298 to -0.091] | 10.816 [-0.117] | 0.650 -> 0.665 | 0.2175 -> 0.2131 (delta -0.0043, -0.0070 to -0.0017) |
| margin, holdout 2,112 | 11.212 | 10.972 [-0.240, -0.339 to -0.140] | 11.125 [-0.087] | 0.655 -> 0.667 (delta +0.012, -0.001 to +0.026) | 0.2165 -> 0.2114 (delta -0.0051, -0.0077 to -0.0026) |
| total, validation 1,879 | 14.844 | 14.848 [+0.004, -0.095 to +0.102] | 14.907 [+0.064] | n/a | n/a |
| total, holdout 2,112 | 14.973 | 14.869 [-0.104, -0.179 to -0.027] | 15.236 [+0.263] | n/a | n/a |

Margin bias is +0.05 / +0.01 (validation) and -0.56 / -0.59 (holdout); margin calibration slope 1.34 -> 1.41 and 1.06 -> 1.19. The total holdout gain is discussed in section 8; it is not trusted.

### Ablation (delta MAE vs ref; negative is better; 95% CI). "add" = ref plus one group; "all" is ridge on all five groups

| Group | Tier B margin val | Tier B margin holdout | Tier A margin val | Tier A margin holdout |
|---|---|---|---|---|
| shoot | -0.010 (-0.062, +0.039) | +0.009 (-0.041, +0.059) | +0.065 (+0.023, +0.109) | -0.034 (-0.078, +0.012) |
| profile | -0.020 (-0.089, +0.051) | -0.017 (-0.085, +0.056) | +0.022 (-0.009, +0.052) | -0.001 (-0.030, +0.028) |
| pace | 0.000 | 0.000 | -0.001 (-0.007, +0.005) | +0.007 (+0.000, +0.013) |
| rest | -0.063 (-0.140, +0.018) | +0.048 (-0.038, +0.133) | -0.081 (-0.134, -0.028) | -0.025 (-0.077, +0.024) |
| avail | **-0.208 (-0.364, -0.061)** | **-0.151 (-0.272, -0.029)** | **-0.197 (-0.293, -0.097)** | **-0.167 (-0.261, -0.067)** |
| all five (ridge) | -0.277 (-0.456, -0.100) | -0.083 (-0.258, +0.096) | -0.193 (-0.298, -0.091) | -0.240 (-0.339, -0.140) |
| all but avail | -0.098 (-0.220, +0.019) | +0.084 (-0.049, +0.222) | -0.012 (-0.076, +0.053) | -0.073 (-0.141, -0.005) |

The last row is the all-groups model with the availability group removed ("drop avail"): its gain over the reference is small or absent, which says the availability group carries the margin gain.

| Group | Tier B total val | Tier B total holdout | Tier A total val | Tier A total holdout |
|---|---|---|---|---|
| shoot | -0.002 (-0.018, +0.014) | -0.004 (-0.022, +0.014) | -0.053 (-0.133, +0.023) | -0.004 (-0.061, +0.054) |
| profile | +0.001 (-0.002, +0.004) | +0.000 (-0.003, +0.004) | -0.008 (-0.040, +0.023) | -0.005 (-0.028, +0.018) |
| pace | +0.001 (-0.004, +0.005) | -0.002 (-0.005, +0.002) | +0.015 (-0.003, +0.033) | -0.010 (-0.029, +0.009) |
| rest | -0.013 (-0.084, +0.057) | -0.003 (-0.067, +0.058) | +0.011 (-0.022, +0.044) | -0.024 (-0.063, +0.012) |
| avail | +0.001 (-0.003, +0.004) | +0.000 (-0.002, +0.003) | +0.042 (+0.010, +0.075) | +0.013 (-0.029, +0.053) |

### Placebo (validation only; 200 shuffles of whole feature rows)

| Test | real gain in validation MAE | null mean | null SD | null 95th pct | p (null >= real) |
|---|---|---|---|---|---|
| Tier B margin | 0.277 | 0.009 | 0.020 | 0.053 | 0.005 |
| Tier B total | -0.002 | 0.009 | 0.021 | 0.047 | 0.77 |
| Tier A margin | 0.193 | -0.021 | 0.020 | 0.012 | 0.005 |
| Tier A total | -0.004 | -0.034 | 0.025 | 0.004 | 0.11 |

The margin gains are not an artefact of fitting noise; they are carried by availability (section 4 ablation). Totals show no gain above the shuffled null.

### Power

Paired-difference noise from a fixed-alpha (300) all-features model gives a bootstrap SD of the MAE delta of 0.076 / 0.071 (Tier B margin validation / holdout), 0.094 / 0.121 (Tier B total), 0.061 / 0.057 (Tier A margin) and 0.049 / 0.038 (Tier A total). Using 2.8 x SD (two-sided 5%, 80% power), the minimum detectable MAE difference is about 0.20 (Tier B margin), 0.26 to 0.34 (Tier B total), 0.16 (Tier A margin) and 0.11 to 0.14 (Tier A total). Tier B alone cannot reliably resolve a 0.1 point MAE effect in either market. These sizes come from a 40-feature model, so they are conservative for a single-group model (the Tier B add-avail interval is narrower), but treat the Tier B point estimates as imprecise.

## 5. Does the late-injury-status flip explain residuals?

Hindsight diagnostic, not a feature. For each rotation player: status at tip minus 60 minutes versus status at the last pre-tip report, versus who played. Per side, in rotation minutes: D (decision-time expected missing), F-D (the late change), A-F (what no report showed). Regression of the `ridge_all` residual on each, with date-block bootstrap (coefficient in points per minute, home minus away for margin, sum for total).

| Window | Decision-time D | Late flip F-D | Hindsight A-F |
|---|---|---|---|
| Tier A margin validation (1,796 games) | -0.025 (-0.038, -0.012), R2 0.78% | -0.062 (-0.100, -0.025), R2 0.52% | +0.026 (+0.005, +0.049), R2 0.31% |
| Tier A margin holdout (2,087) | -0.016 (-0.029, -0.004), R2 0.32% | -0.035 (-0.082, +0.008), R2 0.12% | -0.003 (-0.018, +0.013), R2 0.00% |
| Tier B margin validation (599) | -0.021 (-0.041, +0.000), R2 0.70% | +0.021 (-0.053, +0.093), R2 0.06% | +0.001 (-0.026, +0.025) |
| Tier B margin holdout (583) | -0.014 (-0.042, +0.012), R2 0.19% | -0.207 (-0.323, -0.085), R2 2.17% | -0.002 (-0.040, +0.041) |
| Tier A total validation / holdout | -0.015 / -0.018 | -0.013 / -0.018 (all CIs include 0) | +0.007 / +0.027 (+0.012, +0.040) |
| Tier B total validation / holdout | -0.008 / +0.007 | +0.021 / -0.070 (all CIs include 0) | +0.012 / +0.050 (+0.002, +0.096) |

Sign is as expected (more home minutes missing than reported lowers home margin), but the late-flip effect is inconsistent across windows (large in one, near zero in the others) and tiny in R2. Roughly 58% to 60% of games have at least one change in a rotation player's status between decision time and tip.

Status transitions among rotation players with at least 10 minutes per game (Tier A validation window; probability of playing from the box): Questionable at decision then Available 906 (96.4% played), Questionable then Out 597 (0%), Questionable unchanged 41 (59% played), Probable then Available 520 (98.3%), Doubtful then Out 161 (0%), Out unchanged 5,104 (0.06%), unlisted throughout 34,927 (87.5% played, so about one rotation player in eight who is not on the report still sits). In the historical index a Questionable player at tip minus 60 ends Available 906 times, Out 597 times and still Questionable 41 times (2.7%) at the last pre-tip report, so most of that status resolves inside the last hour and the nominal 0.5 play probability discards it. The index records the latest report at or before tip; I did not check how many minutes before tip that final report is, so 'resolved by tip' means resolved by the last report available, which can be earlier than tip.

Outcome-free transitions from the runtime injury rows (2026-11-21 to 11-29; tip parsed from the 12-hour report clock as PM ET, an unverified assumption): 50 games whose last report is within 75 minutes of tip, 522 player rows; 28 changed between decision time and the last pre-tip report: Questionable to Available 12, Probable to Available 11, Questionable to Out 4, Probable to Out 1, and no Questionable or Probable row stayed unchanged. 11 games on 2026-11-29 are excluded because the capture had not reached tip yet (19 Questionable rows there would otherwise look unresolved: their last report is 14 to 19 hours before tip). These games are after the registry holdout cut and no outcomes were used.

## 6. Do the data support the hypothesis?

| Component | Verdict | Evidence |
|---|---|---|
| (a) persistent shooting skill | Not supported | 1.0% to 1.35% of next-game 3P% variance; add-shoot delta MAE within noise or worse in both tiers and both windows |
| (b) shot profile | Not supported | delta within noise everywhere; the largest is Tier B margin -0.020 (-0.089, +0.051) |
| (c) pace and matchup | Not supported | ridge zeroes it for margin; total delta CI inside [-0.01, +0.03] |
| (d) rest and travel | Not supported | helps Tier A validation margin (-0.081), reverses sign on Tier B holdout (+0.048) |
| (e) availability | Small margin effect, no total effect: -0.15 to -0.21 MAE against recalibrated v9 (CIs exclude zero in both Tier B windows) but -0.09 [-0.24, +0.07] against raw v9 on the holdout; Tier A -0.17 to -0.20 on a weak self-built baseline | the four windows are not independent (the Tier A holdout contains both Tier B windows) |
| single-game shooting luck | Unpredictable, quantified | observed SD equals the binomial floor to within 0.3 to 1.3 pp |

Order of inspection: Tier B validation was read before the Tier A holdout was run, and all four holdouts were run before this write-up. Sample sizes are small for the headline Tier B claims (validation 609, holdout 584 games, 2024-01-29 to 2026-02-22); the gains are within the minimum detectable size for the whole five-group model on the holdout (-0.083 CI includes zero), and only the availability group clears zero in both windows against the recalibrated reference (not against raw v9 on the holdout). Eight headline tests were run (two tiers x two targets x two windows) and no multiplicity correction is applied.

## 7. Caveats

- Validation numbers are selection-biased (alpha, iteration counts and the headline model were picked on validation); only the holdout block is clean, and it was run once. Tier B's validation window (2025-03-02 to 2025-11-26) spans an off-season; it covers only 609 games.
- Tier A uses a self-built baseline, not v9; it is a robustness check, not a v9 result. The Tier A margin baseline is crude, so part of its availability gain could be absorbing information v9 already carries.
- The v9 harness replay is trusted from its source; I did not rerun it. The recalibration slope for totals (1.32 with intercept -72.6) fitted on train is unstable across windows (total bias -0.87 on validation, -2.70 on holdout).
- The availability group uses nominal play probabilities and a minutes-based rotation; it is cruder than the v10 player layer. A different features module (fitted per-player ratings) was deliberately not used to avoid leakage from its fits.
- Playoff and play-in games are included (522 of 9,650 Tier A games, 5.4%; 88 of 2,721 Tier B games, 3.2%); 90 harness games lack a stored box and are dropped.
- Shot zones come from play text, not coordinates, and are approximate.
- All numbers use rows with at least 10 prior team games each; the first two seasons only warm up the state. Missing 2016 to 2018 boxes make rest flags in those seasons imprecise, but they are not model rows.

## 8. Not trusted: Tier A total holdout

Tier A ridge on totals shows -0.104 (-0.179, -0.027) on the holdout and +0.004 on validation. No single group carries it (add-shoot -0.004, add-profile -0.005, add-pace -0.010, add-rest -0.024, add-avail +0.013), the "all but avail" model is as good (-0.124), the gain comes with a change in bias (+0.57 to +0.37 or +0.17), the same placebo test on validation was null (p = 0.11), and Tier B's v9.2-based total shows nothing (-0.002). Read it as a level-drift correction on a weak baseline, not as predictability.

## 9. Next governed step (nothing promoted here)

1. Do not pursue shooting-skill or shot-profile features: the persistent component is about 1% of single-game 3P% variance and the data show no accuracy gain.
2. Availability is the only component with a repeatable but small margin effect (not distinguishable from zero against raw v9 on the holdout). It is already covered by the v10 player layer (`features/nba_player_ratings.py`, `docs/NBA_REVIEW_AND_V10_PLAN_2026-11-20.md`). A governed next step would be a forward shadow comparison of availability at tip minus 60 against a later decision time, if report cadence and the order-submission path allow one (report cadence was hourly until 2025-12 and quarter-hourly after; feasibility of a later cut is not established here), since much of the Questionable status resolves inside the last hour, and a longer walk-forward on seasons before 2024-01 where v9 has a replay. This needs a pre-registered cell and the shadow-feature pattern (fail-closed reason codes), not a threshold chosen from the numbers above.
3. Totals: none of the five groups improves the v9.2 total mean; the observed total error (MAE about 14.6 to 15.6) is near what shooting variance alone implies.

## 10. Reproduction

```
set MODEL_PREDICTION_RUNTIME_ROOT=E:/model-prediction-runtime
set MODEL_PREDICTION_LEDGER_AUTHORITY=sqlite
set PYTHONIOENCODING=utf-8
python scripts/research/nba_shooting_swings/build_tables.py     # tables from on-disk ESPN payloads (about 3 min)
python scripts/research/nba_shooting_swings/make_features.py    # tune on train, walk point-in-time features
python scripts/research/nba_shooting_swings/decomp.py --through trainval
python scripts/research/nba_shooting_swings/study.py validate   # writes frozen.json (about 5 min)
python scripts/research/nba_shooting_swings/study.py holdout    # once; refuses a second run
python scripts/research/nba_shooting_swings/decomp.py --through hold
python scripts/research/nba_shooting_swings/vs_raw.py            # Tier B deltas against raw v9 / v9.2 means
python scripts/research/nba_shooting_swings/flips.py val ; flips.py hold ; flips.py runtime
python scripts/research/nba_shooting_swings/make_report.py > report_tables.md
```

Derived tables, features, result JSON and logs are in `E:\model-prediction-runtime\research\nba_shooting_swings\`. Scripts are in `scripts/research/nba_shooting_swings/`. No tests were added (research scripts, no serving code); `ruff check` and `ruff format` are clean on the new files.
