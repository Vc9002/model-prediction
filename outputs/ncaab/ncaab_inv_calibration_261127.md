# NCAAB investigation: probability calibration, uncertainty and bet selection (quick 261127-inv-ncaab-calibration-selection)

Written 2026-11-27 from `outputs/ncaab/inv_calibration_261127/discovery.json` (prior seasons only) and
`result_2027.json`. `result_2027.json` is the one logged read of settled 2026-27 games, at 2026-11-27T22:56:37Z,
under addendum sha `b399a99999ed`. The addendum, frozen fits, outcome-free cohort, coverage/MDE report and tests
were committed (commits a88c4179 and 9abf93b1) before the read.

This is research only. Nothing is served, promoted or wired, and no file under src/, config, the calibrators, the
ledger or buyer state was changed. Prices are in percent or cents.

## Headline: served vs calibrated on settled 2026-27 games (primary test set)

The family is fixed at K = 3 (one Brier test per market). Holm is applied over the 3. CIs are 95%, clustered by
date (4000 resamples). A change greater than 0 means the calibrated probability is more accurate.

| Market (served model) | Calibrated spec (frozen on <= 2025-26) | Games / dates | Served Brier | Calibrated Brier | Change [95% CI] | Holm p | Brier MDE | Verdict |
|---|---|---|---|---|---|---|---|---|
| Spread cover (v7, rows from 11-21) | C4: shrink served p toward 50%, factor 0.025 (frozen fit; 0.051 on train) | 254 / 6 | 0.2508 | 0.2498 | +0.0010 [-0.0103, +0.0067] | 1.00 | 0.022 | **INSUFFICIENT-N** (6 dates < 10) |
| Total over (v6) | C4: shrink served p toward 50%, factor 0.072 (frozen fit; 0.141 on train) | 495 / 16 | 0.2486 | 0.2496 | -0.0010 [-0.0088, +0.0063] | 1.00 | 0.010 | **NO-DIFFERENCE** (MDE above the phase-1 effect of 0.007) |
| Moneyline home win (v7m) | M6: served margin blended with the PIT spread line, heteroscedastic SD (frozen w 0.051, i.e. 5% of mu - line) | 117 / 6 | 0.2382 | 0.2348 | +0.0034 [-0.0119, +0.0178] | 1.00 | 0.019 | **INSUFFICIENT-N** (6 dates) |

Other accuracy measures on the same games (descriptive):

| Market | Log-loss served / calibrated | Hit rate served / calibrated | Constant-50% Brier | Served calibration (bin: n, predicted vs observed) | Calibrated calibration |
|---|---|---|---|---|---|
| Spread | 0.6944 / 0.6928 | 50.0% / 50.0% | 0.2500 | 40-50%: 89, 45.2 vs 43.8; 50-60%: 90, 54.7 vs 40.0; 60-70%: 29, 63.5 vs 48.3 | 40-50%: 133, 49.8 vs 43.6; 50-60%: 121, 50.2 vs 43.0 |
| Total | 0.6905 / 0.6924 | 53.9% / 53.9% | 0.2500 | 40-50%: 180, 47.0 vs 39.4; 50-60%: 255, 55.1 vs 50.6; 60-70%: 53, 62.2 vs 49.1 | 40-50%: 187, 49.8 vs 40.1; 50-60%: 308, 50.5 vs 50.3 |
| Moneyline | 0.6665 / 0.6538 | 56.4% / 57.3% | 0.2500 | 50-60%: 15, 55.3 vs 26.7; 70-80%: 16, 74.6 vs 43.8 | 50-60%: 27, 57.1 vs 44.4; 70-80%: 13, 76.2 vs 53.8 |

Point accuracy of the line-anchored blends (descriptive, train-window fits). The pinned C4 shrink changes only the
probability, so its point forecast is the served mean. M6's margin MAE was not scored.

| Market | Served MAE | Polymarket decision-line MAE | Blend C5a MAE (served - blend [95% CI]) | Blend C5b MAE (served - blend [95% CI]) | Served bias (actual - served) | Line bias |
|---|---|---|---|---|---|---|
| Spread | 9.890 | 9.858 | 9.836 (+0.054 [-0.165, +0.189]) | 9.850 (+0.040 [-0.188, +0.180]) | -0.85 | -1.10 |
| Total | 12.829 | 12.912 | 12.866 (-0.038 [-0.327, +0.243]) | 12.993 (-0.164 [-0.455, +0.136]) | -2.01 | -0.71 |

**Plumbing confirmation.** The served rows reproduce the earlier reads exactly: spread 228 bets / -14.23U, total
203 / -6.87U, moneyline 115 / -14.36U. The controls match the addendum-4 read too (spread +6.26U, total -10.19U).

**Plumbing.** Outcomes were shuffled within date, 3 markets x 5 seeds. The within-date resolution of the frozen
calibrated probability passed 0 of 15 tests, so there is no leak and the read was not stopped.

On the same shuffled outcomes, served-minus-calibrated Brier had a lower bound above 0 in 5 of 15 tests. Shrinking
an overconfident probability wins even when there is no signal. That gain is mechanical: it measures overconfidence,
not skill.

## PnL on settled 2026-27 games (descriptive only)

Basis: first-sighting keys at the real two-sided Polymarket ask, on each key's own side, 1U flat, net of the
0.07 x p x (1 - p) taker fee. Pushes are excluded. Spread uses ncaab-spread-v7 rows from 2026-11-21 only. Rules are
the pinned set.

- ES = edge-scaled sizing, 1.0-2.0U. **This is an approximation** of the live `ledger._edge_sized_units`. I used
  only its fallback bump, `1 + min(1, edge/0.08)` when edge > 1%. The live rule first applies
  `units.edge_scaled_units`: `1 + max(0, p - 0.02 - market p) / 0.15`, rounded to 0.25U and capped at 2U, with the
  bump only when that rounds to 1.0U. The live rule therefore stakes less than ES above about a 4% edge: 1.5U rather
  than 2.0U at an 8% edge. Bet selection is unaffected.
- QK = quarter-Kelly at 1U = 1% of bankroll, capped at 2U, staking 0 when Kelly <= 0. Served-as-served under QK is
  the same bet set as the control, because negative-Kelly keys stake 0.

| Market | Rule | Bets | W-L | Units net | ROI net [95% CI] | ROI MDE | ES units (ROI) | QK units (ROI) |
|---|---|---|---|---|---|---|---|---|
| Spread | Served as served | 228 | 115-113 | -14.23 | -6.2% [-16.1, +3.1] | 17 | -9.83 (-2.8%) | +10.78 (+4.4%) |
| Spread | Served, ledger edge 5-12% band | 73 | 42-31 | +6.00 | +8.2% [-5.4, +26.4] | 31 | +10.93 (+7.9%) | +12.38 (+8.5%) |
| Spread | **CONTROL**: served p - ask - fee >= 0 | 151 | 84-67 | +6.26 | +4.1% [-7.8, +22.2] | 21 | +11.38 (+4.3%) | +10.78 (+4.4%) |
| Spread | PRICE-ONLY: 50% - ask - fee >= 0 | 2 | 0-2 | -2.00 | -100% | 201 | - | - |
| Spread | **CALIBRATED**: C4 p - ask - fee >= 0 | 2 | 0-2 | -2.00 | -100% | 201 | - | - |
| Spread | Calibrated, band 5-12% | 0 | - | - | - | - | - | - |
| Total | Served as served | 203 | 104-99 | -6.87 | -3.4% [-17.3, +15.3] | 18 | -18.09 (-5.7%) | -23.17 (-9.4%) |
| Total | Served, ledger edge 5-12% band | 92 | 40-52 | -15.79 | -17.2% [-41.7, +18.9] | 28 | -31.54 (-18.0%) | -31.43 (-17.2%) |
| Total | **CONTROL** | 155 | 76-79 | -10.19 | -6.6% [-22.7, +16.5] | 21 | -22.02 (-8.2%) | -23.17 (-9.4%) |
| Total | PRICE-ONLY | 5 | 1-4 | -2.99 | -59.8% [-100, +20.6] | 126 | -5.19 | -4.76 |
| Total | **CALIBRATED** | 7 | 1-6 | -4.99 | -71.3% [-100, +0.5] | 106 | -6.44 | -1.41 |
| Total | Calibrated, band 5-12% | 0 | - | - | - | - | - | - |
| Moneyline | Served as served | 115 | 64-51 | -14.36 | -12.5% [-15.7, -8.4] | 20 | -16.11 (-9.2%) | -1.97 (-1.4%) |
| Moneyline | Served, ledger edge 5-12% band | 48 | 28-20 | -1.45 | -3.0% [-12.8, +16.7] | 33 | -3.39 (-3.8%) | -2.91 (-3.0%) |
| Moneyline | **CONTROL** | 85 | 50-35 | -4.76 | -5.6% [-13.1, +6.1] | 23 | -6.13 (-4.2%) | -1.97 (-1.4%) |
| Moneyline | **CALIBRATED**: M6 p - ask - fee >= 0 | 36 | 17-19 | -10.35 | -28.8% [-46.1, -3.4] | 34 | -13.67 (-29.1%) | -5.91 (-21.4%) |
| Moneyline | Calibrated + favourite cap 75c (pinned on validation) | 32 | 13-19 | -10.47 | -32.7% [-53.2, -3.6] | 40 | -13.81 | -6.15 |

Paired calibrated rule minus control, per key (no bet counts as 0):

| Market | Units | Per key [95% CI] |
|---|---|---|
| Spread | -8.26 | -0.036 [-0.159, +0.048] |
| Total | +5.20 | +0.026 [-0.131, +0.143] |
| Moneyline | -5.59 | -0.049 [-0.199, +0.041] |

Calibrated minus price-only is 0.00U on spread (the same 2 bets) and -2.00U on total.

**Reading the PnL.**

- On spread and total, the calibrated probability sits within about 1 point of 50% (2026-27 range: spread
  49.1-50.6%, total 48.7-51.3%). The calibrated rule therefore fires only when an ask is below about 48c, which makes
  it almost the price-only rule. It bet 2 and 7 keys.
- So the gap to the control is the control's own bets. The control's +6.3U on spread and -10.2U on total are noise:
  every CI spans 0, ROI MDE is 21 points, and spread has 5 date clusters.
- On moneyline, the calibrated rule bet 36 keys at a mean ask of 63c and lost 28.8%, against the control's -5.6%.
  The paired CI spans 0. Only 5 date clusters exist, so the lower bound of -3.4 does not carry weight.
- **Sizing.** Edge-scaled and quarter-Kelly change the sign of nothing material. Quarter-Kelly on calibrated p
  stakes almost nothing, as expected: Kelly is about 0 when p is about 50%.

## Prior-season discovery (<= 2025-26; this is where every choice was made)

**Windows.** These are the phase-1 windows:

- train: game date < 2023-12-18;
- validation: 2023-12-18 .. 2025-02-09;
- holdout: >= 2025-02-09. Phase 1 already read it, so holdout numbers are PROVISIONAL.

Each spec was fit on train and chosen on validation. The chosen spec was then refit on all <= 2025-26 rows, and that
fit is frozen in `frozen_calibrators.json`.

**Selection rule (stated in code before the grid ran).** Take the lowest validation log-loss among the specs
buildable for 2026-27 rows. Keep it over the 1-parameter shrink only if its paired validation log-loss gain over the
shrink has a date-clustered 95% lower bound above 0.

### Why the served probabilities are overconfident (the core finding)

Regressing (actual - close) on (served mean - close), per season, gives the weight the market leaves for the served
mean. Spread rows cover 2019-2026 and total rows 2023-2026. The fit trims |y - median| > 6 x 1.4826 MAD.

| Season | Spread weight w | Total weight w | Served cover Brier | Served over Brier |
|---|---|---|---|---|
| 2019 | +0.32 | - | 0.2546 | - |
| 2020 | -0.02 | - | 0.2563 | - |
| 2022 | +0.12 | - | 0.2577 | - |
| 2023 | +0.03 | +0.04 | 0.2578 | 0.2596 |
| 2024 | +0.08 | +0.17 | 0.2571 | 0.2579 |
| 2025 | -0.09 | -0.01 | 0.2585 | 0.2588 |
| 2026 | -0.09 | +0.04 | 0.2578 | 0.2572 |

- **The served margin and total carry almost no information beyond the closing line.** The weight is 0.13 on the
  train window and near 0 or negative in the two most recent seasons.
- The served probability treats the full (mu - line) gap as signal at a scale of about 10 (t8 margin) or 18.4
  (total). So a 5-point gap becomes about a 60% cover probability, when the evidence supports roughly 50-51%.
  Every served cover/over Brier is worse than a constant 50% (0.2500).
- Seasons 2023-24 are in-sample for v7. Their weights are not inflated relative to the out-of-sample seasons, so the
  in-sample caveat does not drive the result.

### Calibration specs, validation and holdout

Fits below are the train-window fits used for the choice. The frozen <= 2025-26 refits are smaller still: shrink
factor 0.025 (spread) and 0.072 (total), and M6 weight 0.051 with intercept 0.03.

The change is Brier vs served; > 0 means more accurate.

| Spec | Spread: val log-loss, val change [CI] (holdout change) | Total: val log-loss, val change [CI] (holdout change) |
|---|---|---|
| Served | 0.7100 (Brier 0.2580) | 0.7114 (Brier 0.2587) |
| C1 beta (V10 form) | 0.69333, +0.0079 [+0.0061, +0.0097] (+0.0071) | 0.69347, +0.0085 [+0.0063, +0.0106] (+0.0070) |
| C2 Platt | 0.69333, +0.0079 (+0.0071) | 0.69347, +0.0085 (+0.0070) |
| C3 isotonic | 0.69351, +0.0078 (+0.0069) | 0.69395, +0.0083 (+0.0065) |
| **C4 shrink to 50%** | **0.69326**, +0.0079 [+0.0061, +0.0098] (+0.0071); factor 0.051 | **0.69341**, +0.0085 [+0.0064, +0.0105] (+0.0071); factor 0.141 |
| C5a line-anchored, no intercept | 0.69353, +0.0078 (+0.0070) | 0.69377, +0.0084 (+0.0070) |
| C5b line-anchored | 0.69364, +0.0077 (+0.0070); w 0.125, SD 11.1 | 0.69456, +0.0080 (+0.0062) |
| C6 C5b + heteroscedastic SD | 0.69359, +0.0078 (+0.0070) | 0.69454, +0.0080 (+0.0063) |
| C6t C6 + conference tier (not buildable 2026-27) | 0.69360, +0.0078 (+0.0070) | 0.69452, +0.0080 (+0.0063) |
| C7 served mean, heteroscedastic SD | 0.70786, +0.0010 (+0.0009) | 0.71490, -0.0015 (-0.0012) |
| C8 C5b with t8 errors | 0.69359, +0.0078 (+0.0070) | 0.69413, +0.0082 (+0.0066) |
| C9 C6 + w x early-season | 0.69329, +0.0079 (+0.0068) | 0.69487, +0.0078 (+0.0062) |

- **Heteroscedastic SD adds nothing.** C6 and C7 coefficients on |line|, total level, early season, neutral site
  and log days since the opener are all within about ±0.05 of 0 in log-SD.
- **The pinned grid stood in for two of the brief's covariates:** days since the opener for games played, and total
  line level for pace.
  - The post-read supplement adds log1p(n_min), the games played, and the tempo total, `v6t_mean_total`, to C6.
  - The extra coefficients are -0.01 to +0.02, and the Brier change vs C6 is 0.0000 in both windows.
- **Re-deriving probabilities with a better SD around the served mean (C7) barely helps**, because the error is in
  the mean, not the spread. Every spec that pulls the probability to about 50% gains the same +0.008, whichever form
  it takes.
- **Point accuracy (validation).** Spread blend MAE 8.864, close 8.858, served 9.051. Total blend 12.768-12.780,
  close 12.760, served 13.210. The close is the best point forecast, and the blend only matches it.

**Moneyline.** Discovery uses the v7 margin through t8 as the served stand-in. The library also has a
`served_p_home_ml_export` column. Whether that column is v7m is UNVERIFIED. It is about 0.033 from the stand-in on
average and slightly worse on Brier (validation -0.0012 [-0.0020, -0.0004], holdout -0.0008; post-read supplement).
The no-line conclusions below are therefore about the stand-in.

| Spec | Val log-loss | Val Brier change vs served [CI] | Holdout change |
|---|---|---|---|
| Served (t8 of v7 margin) | 0.5362 (Brier 0.1821) | - | - |
| M1 logistic on mu | 0.5359 | +0.0001 [-0.0004, +0.0005] | +0.0003 |
| M2 N(c + w mu, s) | 0.5356 | +0.0001 | +0.0004 |
| M3 beta | 0.5358 | +0.0001 | +0.0003 |
| M4 isotonic | 0.5379 | -0.0003 | +0.0004 |
| M4s shrink (factor 1.02: no shrink needed) | 0.5357 | +0.0000 | +0.0000 |
| M5 spread-line blend: margin ~ N(L + 0.11 + 0.125(mu - L), 11.1) | 0.5247 | +0.0044 [+0.0032, +0.0056] | +0.0050 |
| **M6 M5 + heteroscedastic SD** | **0.5247** | +0.0045 [+0.0033, +0.0056] | +0.0049 |
| M7 logistic on (mu, line) | 0.5253 | +0.0043 | +0.0049 |

- **The win probability is not overconfident.** Without a line, nothing beats served.
- **Adding the spread line is the one real gain:** about +0.0045 Brier in both windows.
- **Post-read supplement, prior seasons only:** the gain is the line itself, not the blend.
  - The line-only probability, margin ~ N(line + 0.12, 11.1) with zero weight on the served margin, is as accurate
    as M6. M6 minus line-only is -0.0000 [-0.0002, +0.0002] on validation and -0.0002 [-0.0004, -0.0001] on holdout.
  - M5 and M7 also fail to beat line-only.
  - So the served v7 margin adds nothing to the closing spread for win probability. M6 needs a spread line
  observed at or before the moneyline decision. That was 97.5% of 2026-27 games, from ncaab-spread-v7 flat rows,
  counted outcome-free, which cleared the pinned 80% gate.

### Selection and staking on prior seasons (consensus-close proxy price)

**There is no Polymarket ask before 2026-27.** Prior-season rules are therefore priced at a proxy:

- spread/total: each side of the ESPN close at 51c (the phase-1 median Polymarket ask), plus the fee, with 50c and
  52.4c as sensitivity;
- moneyline: the spread-implied fair home probability (margin ~ N(line + 0.12, 11.1), fit on train) plus 1c per
  side.

This proxy is a harsher price than the 2026-27 decision ask. The close is the most efficient line, and phase 1
found the close moves toward Polymarket.

Validation (holdout in parentheses, PROVISIONAL), 1U flat, ROI net:

| Rule | Spread at 51c | Total at 51c | Spread at 50c | Total at 50c |
|---|---|---|---|---|
| Served edge after fee >= 0 | 5,868 bets, 49.2%, -6.8% [-9.2, -4.3] (-4.2%) | 6,442, 49.5%, -6.1% [-8.5, -3.5] (-4.9%) | -4.3% (-2.3%) | -3.8% (-3.2%) |
| Served edge >= 2% | -7.0% (-3.9%) | -5.0% (-4.6%) | -5.0% | -4.2% |
| Served edge >= 5% | -6.5% (-3.4%) | -4.8% (-4.6%) | -5.6% | -3.0% |
| Served band 5-12% (live cohort band) | 2,675 bets, -6.2% [-9.9, -2.7] (-3.9%) | 2,996, -5.0% [-8.6, -1.2] (-4.0%) | -4.5% | -3.6% |
| Calibrated edge after fee >= 0 | 0 bets (0) | 277 bets, 53.1%, +0.6% [-10.0, +11.7] (191 bets, -2.7%) | 4 bets | 1,606, -1.1% [-6.4, +4.5] |
| Calibrated band 5-12% | 0 | 0 | 0 | 0 |

- **No served edge band, no minimum edge and no sizing turns positive at the close**, in either window. At 50-51c,
  served rules lose -3.8% to -7.0% on validation and -2.3% to -4.9% on holdout. The served side hits 49-51%
  in every band, the price of an uninformed pick, so ROI is about minus the fee and spread.
- At 52.4c, every served rule is -7% to -10%.
- The calibrated probabilities almost never clear the price.

**Moneyline price buckets.** Validation, served side with served edge >= 0, ROI by proxy ask:

| Ask | <20c | 20-35c | 35-50c | 50-65c | 65-80c | >=80c |
|---|---|---|---|---|---|---|
| Served, validation | -32.3% (1,310) | -0.6% (1,270) | -6.1% (1,395) | -11.7% (572) | -1.1% (671) | +0.4% (302) |
| Served, holdout | -33.6% | -11.5% | -1.4% | -15.5% | -4.4% | -4.0% |

- **Longshots below 20c are the clear loser in both windows (about -33%).**
  - This is a model-vs-proxy longshot effect: the served probabilities on big underdogs are too high.
  - It is not a measured market longshot bias, because the price is model-derived.
  - Part of the -33% is the proxy itself: the flat +1c plus the fee is about 15% of a 10c price.
- Favourite caps (65c / 75c / 85c) do not rescue served moneyline: -11% to -13% on validation.
- The calibrated rule's +12.8% on validation (249 bets, mostly asks below 35c, CI [-13, +47]) flips to -18.2% on
  the holdout. The pinned 75c cap and t = 0 are therefore noise picks, as the 2026-27 read then showed.
- **Sizing.** Edge-scaled tracks flat within about 1 point everywhere. Quarter-Kelly cuts the stake on served rules
  only slightly, because served edges are large and fictitious. On calibrated rules it stakes almost nothing.

### Ideas tried (K for the discovery stage)

- **Calibration: 30 specs.**
  - spread 11: C1-C9, including C5a, C5b and C6t;
  - total 11: the same set;
  - moneyline 8: M1-M7 and M4s.
- **Selection: 54 rules per proxy price.**
  - edge after fee >= {0, 1, 2, 3, 5}% and the 5-12% band, for served and calibrated p, in 3 markets;
  - 6 moneyline price buckets and 3 favourite caps, for served and calibrated p.
  - Each rule was evaluated under 3 sizings, and spread/total under 3 proxy asks.
- **Discovery K = 84** (`ideas_tried` in `discovery.json`).
- **Confirmatory K = 3.**
- **Plumbing on prior seasons.** Every spec was refit on within-date-shuffled train outcomes and scored on shuffled
  validation, 2 seeds: spread 0/10, total 0/10, moneyline 0/8.
  - Moneyline needed the whole margin shuffled and a within-date covariance. A residual-only shuffle leaves the line
    predictive, and a plain covariance picks up each date's preserved home-win base rate. Both were plumbing
    artefacts, fixed before any 2026-27 read.

## Recommendation (no action taken)

1. **Change nothing served on this evidence.**
   - Spread and moneyline are INSUFFICIENT-N (6 dates). Total is NO-DIFFERENCE.
   - On 2026-27 totals the shrink was slightly *worse* than served (-0.0010), and served total Brier 0.2486 beat a
     constant 50%.
   - Hypothesis, untested: live v6 already shrinks toward the Polymarket mid (its mu - line SD is 2.89, against 4.40
     in history), so the prior-season shrink factor over-corrects it.
2. **Prior-season finding, against the ESPN close.** Over 7 seasons, the served spread and total means are worth
   about 0-13% of their gap to the close. So a cover/over probability built as a CDF of (mu - close) at the residual
   SD is overconfident against the close.
   - At the close, every served edge band loses: -3.8% to -7.0% on validation and -2.3% to -4.9% on holdout, at
     50-51c.
   - **2026-27 did not confirm this against the Polymarket decision line.**
     - Totals: the shrink did not help, and served MAE (12.83) beat the decision line (12.91).
     - Spread: INSUFFICIENT-N.
   - So this read does not show that the live 5-12% buyer band is fictitious edge at Polymarket asks. It shows only
     that no prior-season evidence supports it.
3. **Moneyline: the gain is the market spread line, not the model.**
   - Blending the served margin with the PIT spread line (M6) gains about +0.0045 Brier over served in validation and
     holdout, and +0.0034 on 2026-27 (INSUFFICIENT-N).
   - The post-read supplement shows a line-only win probability (served weight 0) does as well on both prior windows.
     The v7 margin adds nothing beyond the spread line.
   - The useful shadow candidate is therefore a line-implied win probability, with or without M6. A fresh read would
     need to test it against both served v7m and line-only.
4. **Selection rules.**
   - No prior-season edge band, minimum edge, favourite cap or price range is positive at the consensus proxy.
   - The only consistent pattern is to avoid served moneyline longshots below 20c, which lose about 33% in both
     windows.
   - None of this is evidence of edge, and nothing here supports the live 5-12% band on spread or total.
5. **Sizing.** Kelly or edge-scaled sizing cannot create edge. On calibrated probabilities Kelly correctly stakes
   about 0. Edge-scaled sizing on served probabilities scales up stakes on fictitious edges.

### Post-read supplement (prior seasons only; labelled)

`scripts/ncaab_research/inv_calibration_261127/supplement_post_read.py` writes
`outputs/ncaab/inv_calibration_261127/supplement_post_read.json`. It was written after the 2026-27 read to answer
review questions. It reads no 2026-27 outcome and changes no pinned artifact. It covers:

- moneyline M5/M6/M7 vs line-only;
- the `served_p_home_ml_export` column vs the t8 stand-in;
- heteroscedastic SD with games played and pace.

It also includes one outcome-free check on the cohort: whether the PIT spread line pick for moneyline rows ever had
two different lines at the latest timestamp. None of the 229 rows with a line did, so `max()` tie-breaking never
fired.

| Comparison (Brier change, > 0 = second better) | Validation [95% CI] | Holdout [95% CI] |
|---|---|---|
| M6 vs line-only | -0.0000 [-0.0002, +0.0002] | -0.0002 [-0.0004, -0.0001] |
| M5 vs line-only | -0.0001 [-0.0002, +0.0001] | -0.0001 [-0.0003, +0.0000] |
| M7 vs line-only | -0.0002 [-0.0004, -0.0000] | -0.0002 [-0.0005, -0.0000] |
| Served t8 stand-in vs line-only | -0.0045 [-0.0058, -0.0031] | -0.0051 [-0.0067, -0.0035] |
| `served_p_home_ml_export` vs t8 stand-in | -0.0012 [-0.0020, -0.0004] | -0.0008 [-0.0016, +0.0001] |
| M6 vs `served_p_home_ml_export` | +0.0057 [+0.0042, +0.0071] | +0.0057 [+0.0042, +0.0071] |
| C6 + games played + pace vs C6 (spread / total) | +0.0000 / -0.0000 | +0.0000 / -0.0000 |

### Shadow-wiring plan (a plan only; no code was changed)

- **Logger.** A standalone research script, for example `scripts/ncaab_research/inv_calibration_261127/shadow_log.py`.
  - It reads the runtime ledger read-only: new ncaab-moneyline-v7m, ncaab-spread-v7 and ncaab-total-v6 flat rows,
    pre-tip.
  - It appends one line per row to `<runtime_root>/research/ncaab_calib_shadow/<date>.jsonl`, with:
    - the line-only and M6 home-win probabilities, using the latest pre-tip v7 spread line at or before the row;
    - the C4-shrunk cover/over probabilities;
    - the served probabilities;
    - `artifact_sha256`, `pick_id` and `observed_at_utc`.
  - It reads no outcome.
  - It writes NO_CALL when no PIT spread line exists.
- **Scheduling.** A separate supervisor task or a manual run. It is never part of `cli/daily.py`, and the
  production.yaml, model.yaml, calibrator and auto_buyer_state files stay untouched.
- **Fresh read.** Re-pin the moneyline test (line-only and M6, each against served v7m) on fresh game days, from 2026-11-27, at 10 or more dates and about
  700 games. At the holdout per-game SD that gives a Brier MDE near the +0.0045 effect. Any promotion afterwards goes
  through `production_feature_ablation` / `roadmap_challenger` and `model_promotion`, run by the operator.

## Caveats

- **Seal.** The <= 11-26 window has been read four times before (addenda 1-4), and the -2.0 total bias was known.
  No spec, intercept or threshold here used a 2026-27 outcome. Every choice was the validation rule written in code
  before the grid ran, and all labels are PROVISIONAL.
- **History vs live.** History is the served research export against the ESPN close. 2026-27 is live v6/v7/v7m
  against the Polymarket decision line. Live scales are 10.71 (spread) and about 19.5 (total), against about 9.97
  and 18.4 in history.
- **Moneyline served p in 2026-27** is the stored v7m probability. It sits about 1.5 points below a plain t8 of
  mu/scale; the exact map was not reproduced. M6 uses only mu and the spread line, so this does not affect it.
- **Proxy prices** for prior seasons are an assumption (51c, sensitivity 50c and 52.4c; moneyline spread-implied
  +1c), not executable asks.
- **The 2026-27 moneyline constant-50% hit rate** is meaningless: it scores an always-away pick. It was left out of
  the tables.

## Provenance

- Code: `scripts/ncaab_research/inv_calibration_261127/calib.py`. It imports `forward.py`, `forward_accuracy.py`,
  `forward_pnl.py` and the phase-1 modules unchanged.
- Commits:
  - discovery: a88c4179;
  - addendum + cohort + coverage + tests: 9abf93b1;
  - read and doc: this commit.
- Pin: `addendum_inv_calibration_261127.json`, sha `b399a999...`. It cites phase-1 rule `58833750...`, addenda 1-3
  and challenger addendum-4 `f0d010e6...`.
- Read log: `outputs/ncaab/inv_calibration_261127/read_log.jsonl` (one line). `research_261120/read_log.jsonl`
  was not touched.
- Tests: `tests/research/test_ncaab_inv_calibration_261127.py`, 7 passed. Both guards were mutation-checked:
  - with the `require_opt_in` line removed, the opt-in test fails with "2026-27 outcomes reached without the opt-in";
  - with the one-read refusal disabled, `test_one_read_only` fails with "DID NOT RAISE";
  - after each check the file was restored (`git diff` clean, sha `b2b6403f...`, matching the read log).
- Supplement: `supplement_post_read.py` (POST-READ, prior seasons only).
