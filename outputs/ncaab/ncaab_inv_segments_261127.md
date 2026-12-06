# NCAAB error diagnostics and segment corrections (quick 261127-inv-ncaab-error-segments)

Written 2026-11-27 from `outputs/ncaab/inv_segments_261127/result_2027.json`. That file comes from one logged read
under addendum sha `61cd7ad76de8`, which was committed in df98ec80 together with the outcome-free coverage report
before any 2026-27 outcome was joined.

This is research only. Nothing served, promoted, configured, calibrated, ledgered or wired was changed. Prices are in
percent or cents.

## Bottom line

- **The segment corrections do not carry into this season.** On totals the candidate shows no detectable effect against served v6. It also gives up the mean fix that the shift-only arm makes.
  - Prior seasons show strong, season-stable residual biases by segment, but almost all of them say one thing: the
    served projection is too compressed relative to the line. Big favourites beat the served margin, and high-total
    games go over the served total.
  - A shrunken correction built on those segments improved prior-season walk-forward MAE.
  - On the 2026-27 settled games, the total candidate is **NO-DIFFERENCE** against served (MAE -0.06
    [-0.20, +0.08]).
  - Against shift-only it is **WORSE** (-0.18, Holm p 0.046, borderline).
  - That pinned contrast does **not** isolate the segments on this cohort. The candidate's mean correction here is
    +0.01 against -1.02 for shift-only, a gap fixed before any outcome was read. Arithmetically, -0.18 is the +0.125
    shift gain the candidate forgoes plus its -0.06 against served. "WORSE" is mostly a mean-level effect, not
    evidence that the line-bucket pattern itself hurts.
  - The spread correction moved MAE by +0.01, inside noise, on 6 dates (**INSUFFICIENT-N**).
- **What helps totals is the plain shift, not segments.** The pinned shift-only arm (-1.02 points, the mean over all
  prior seasons) improved total MAE by 0.125 [0.039, 0.204] and over-Brier by 0.0021 vs served (descriptive, not a
  family test). This repeats the challenger's A1 finding.
- **The segment-wise answers the operator asked for, on prior seasons:**
  - Conference vs non-conference, home/away, day of week, tip time, rest and games played show **no** bias that is
    stable across seasons on spread or moneyline.
  - Totals carry season-stable biases by month, games played, pace and neutral site, besides the line buckets.
  - Spread and moneyline biases are all strength / line-size effects.
- **PnL: no rule's ROI is distinguishable from zero, and the correction loses a little against its control on both
  markets.** Descriptive only; ROI MDE is 21-24 points.
- **Recommendation: shadow-wire nothing from this angle.** Details are in the Recommendation section.

## Served vs candidate on settled 2026-27 games (primary test set)

**Cohorts:**

- **Accuracy:** the addendum-3 served cohort, one row per game, game days 2026-11-11..11-26. Spread is
  `ncaab-spread-v7` rows from 2026-11-21 only.
- **PnL:** the addendum-1 first-sighting keys at the real two-sided ask (`archived_two_sided_bbo`), 1U flat, net of
  the 0.07 x p x (1 - p) fee.
- **Joins:** 749 served rows joined a local final, 2 had conflicting sources and 1 had no final. Every pinned input
  was present on every scored row: 254/255 spread and 495/497 total rows were callable and scored.

**This window has been read five times now (addenda 1-4 and this one), so every label is PROVISIONAL.**

### Accuracy

In the change columns, > 0 means more accurate than served. CIs are date-clustered (4000 resamples).

| Market | Model | Games / dates | MAE | Change in MAE vs served [95% CI] | RMSE | Bias (actual - pred) | Brier (change) | Log-loss | Hit rate |
|---|---|---|---|---|---|---|---|---|---|
| Spread (margin) | **Served v7** | 254 / 6 | 9.890 | - | 12.422 | -0.85 | 0.2508 | 0.6944 | 50.0% |
| | **Segment candidate** (segments only, alpha 1000) | 254 / 6 | 9.879 | +0.010 [-0.041, +0.066] | 12.417 | -0.94 | 0.2503 (+0.0005 [-0.0021, +0.0032]) | 0.6935 | 49.6% |
| | Shift-only (+0.05, descriptive) | 254 / 6 | 9.898 | -0.008 [-0.012, -0.005] | 12.426 | -0.90 | 0.2510 (-0.0002) | 0.6949 | 50.0% |
| Total | **Served v6** | 495 / 16 | 12.829 | - | 16.202 | **-2.01** | 0.2486 | 0.6905 | 53.9% |
| | **Segment candidate** (shift + segments, alpha 1000) | 495 / 16 | 12.886 | **-0.058 [-0.196, +0.082]** | 16.229 | -2.02 | 0.2500 (-0.0013 [-0.0047, +0.0019]) | 0.6931 | 51.5% |
| | Shift-only counterpart (-1.02) | 495 / 16 | 12.704 | +0.125 [+0.039, +0.204] | 16.107 | -0.99 | 0.2466 (+0.0021 [+0.0001, +0.0038]) | 0.6863 | 56.8% |

### Pinned family (K = 4, Holm, two-sided)

| Market | Test | Point (> 0 = candidate better) [95% CI] | p | Holm p | Dates | Verdict |
|---|---|---|---|---|---|---|
| Spread | candidate vs served, margin MAE | +0.010 [-0.041, +0.066] | 0.69 | 1.00 | 6 | **INSUFFICIENT-N** (pre-declared, under 10 dates) |
| Spread | candidate vs counterpart (raw), margin MAE | +0.010 [-0.041, +0.066] | 0.69 | 1.00 | 6 | **INSUFFICIENT-N** |
| Total | candidate vs served, total MAE | -0.058 [-0.196, +0.082] | 0.40 | 1.00 | 16 | **NO-DIFFERENCE** (MDE 0.28) |
| Total | candidate vs counterpart (shift-only), total MAE | **-0.182 [-0.324, -0.033]** | 0.011 | **0.046** | 16 | **WORSE** (MDE 0.24) |

The spread candidate has no shift, so its counterpart is raw served and its two tests are identical by construction.

**Why the total candidate fails** (outcome-free arithmetic on the pinned fit):

- **Its mean correction on these games is +0.01 points (SD 1.5).** On prior seasons it averaged -1.02, and in prior
  Novembers -0.62.
- **The absolute line buckets act as a shift.** 49% of 2026-27 total lines are 150 or higher (245/497), against
  30% in prior Novembers (1,463/4,811), so the buckets act as roughly a +0.66 shift here.
- **The intercept is less negative.** The December and 8-15-game terms are absent in this window, which accounts for
  most of the remaining ~+0.37.
- **The net effect cancels the mean fix.** The -2.0 bias stays in place. Whether the per-game variation helps or
  hurts cannot be separated from that on this cohort: against served, -0.06 is inside noise.
- **No post-read look was taken.** After the read, a per-bucket breakdown of the 2026-27 residuals was attempted.
  The permission system denied it before it ran, because it would have been a second, unlogged look at the same
  outcomes. No second look happened, and it is left to a future pinned read.
- Outcome-free evidence points the same way: live served v6 sits closer to the Polymarket line (mean |served - line|
  2.55 points) than the reconstructed prior-season early-season v6 did (4.74). The compression the segments correct
  is therefore smaller live.

### Calibration (bin: n, mean predicted % vs observed %)

| Market | Bin | Served | Candidate | Shift-only |
|---|---|---|---|---|
| Total over | 40-50% | 180: 47.0 vs 39.4 | 123: 47.7 vs 39.8 | 217: 46.1 vs 39.2 |
| | 50-60% | 255: 55.1 vs 50.6 | 354: 54.2 vs 48.0 | 239: 54.6 vs 53.6 |
| | 60-70% | 53: 62.2 vs 49.1 | 14: 61.8 vs 64.3 | 21: 62.2 vs 47.6 |
| Spread cover | 40-50% | 89: 45.2 vs 43.8 | 94: 45.1 vs 44.7 | 87: 45.2 vs 43.7 |
| | 50-60% | 90: 54.7 vs 40.0 | 90: 54.3 vs 37.8 | 92: 54.8 vs 40.2 |
| | 60-70% | 29: 63.5 vs 48.3 | 33: 63.3 vs 54.5 | 29: 63.7 vs 48.3 |

### PnL (descriptive only)

| Market | Rule | Graded bets | W-L | Units net / gross | ROI net [95% CI] | ROI MDE | Mean ask |
|---|---|---|---|---|---|---|---|
| Spread (229 keys, 5 dates) | Served as served | 228 | 115-113 | -14.23 / -7.05 | -6.2% [-16.1, +3.1] | 17 | 52.2c |
| | **CONTROL**: served probability - ask - fee >= 0 | 151 | 84-67 | +6.26 / +11.58 | +4.1% [-7.8, +22.2] | 21 | 51.6c |
| | **CANDIDATE**: corrected probability - ask - fee >= 0 | 150 | 82-68 | +3.36 / +8.54 | +2.2% [-7.9, +19.6] | 21 | 51.6c |
| | Shift-only rule | 152 | 83-69 | +3.40 / +8.66 | +2.2% [-13.1, +21.1] | 21 | 51.6c |
| Total (205 keys, 12 dates) | Served as served | 203 | 104-99 | -6.87 / -0.18 | -3.4% [-17.3, +15.3] | 19 | 51.4c |
| | **CONTROL** | 155 | 76-79 | -10.19 / -5.19 | -6.6% [-22.7, +16.5] | 21 | 50.8c |
| | **CANDIDATE** (128 bets, 11 dates) | 127 | 61-66 | -10.93 / -6.93 | -8.6% [-24.7, +16.6] | 24 | 50.9c |
| | Shift-only rule | 160 | 83-77 | -2.22 / +3.21 | -1.4% [-18.2, +24.9] | 21 | 50.9c |

Paired against the control, per key (no bet counts as 0):

| Market | Rule | Units vs control | Per key [95% CI] |
|---|---|---|---|
| Spread | candidate | -2.90U | -0.013 [-0.037, +0.024] |
| Spread | shift-only | -2.86U | -0.013 [-0.035, +0.000] |
| Total | candidate | -0.74U | -0.004 [-0.061, +0.063] |
| Total | shift-only | +7.97U | +0.039 [-0.058, +0.139] |

The control isolates the correction. The spread gap between "served as served" and the control (-6.2% vs +4.1%)
comes from the betting rule, not from any correction; the challenger doc reached the same conclusion.

### Plumbing (outcomes shuffled within date, seeds 1-5)

- **Join alignment.** Served MAE rises from 12.83 to 15.0-16.2 on totals and from 9.89 to 14.2-15.1 on spread, so
  the join is aligned.
- **Segment part on shuffled outcomes.** It never passes, on 0 of 5 seeds in either market (stop line 10%). It goes
  strongly negative (total -0.41 to -0.62), as a correction that varies with the line should when outcomes stop
  tracking the line.
- No stop.

## Discovery on prior seasons (<= 2025-26 only)

**Data.**

- The phase-1 library joined to <= 2025-26 outcomes through the guarded phase-1 path.
- **Spread v7 margin:** seasons 2019, 2020, 2022-2026. 2019-2022 are `confirmation_v5_preds(mu_v7)` and 2023 on are
  `v7_served_export`.
- **Total v6:** 2023-2026, from `v7_served_export`.
- **Moneyline v7m:** `served_p_home_ml_export`.
- **Lines.** Prior lines are the ESPN close. Prior "served" numbers are reconstructions: the reconstructed v6 total
  shrinks toward the ESPN line, while live v6 shrinks toward the Polymarket mid. Line-bucket effects are therefore
  weaker evidence than the rest.

**Effect measure.** Relative bias = the mean of (actual - served - that season's mean residual) within the segment,
with date-clustered SEs.

**STABLE rule** (pinned in code before the tables were read):

- the sign agrees with the pooled sign in **every** season where the segment has at least 150 games, with at least 3
  such seasons;
- Holm p < 0.05 within the market table;
- |effect| at least 0.40 points (spread), 0.50 points (total) or 1.0 pp (moneyline).

**Stable segments (all prior seasons):**

| Market | Segment | n | Relative bias [95% CI] | Per season (seasons with >= 150 games) |
|---|---|---|---|---|
| Spread margin | home favoured by 18+ | 3,154 | +1.49 [+1.03, +1.95] | +0.99 +0.98 +1.10 +0.20 +2.02 +2.08 +2.40 |
| | home underdog by 7+ | 2,969 | -1.21 [-1.62, -0.79] | -1.45 -0.67 -0.94 -0.74 -1.32 -2.13 -1.22 |
| | home underdog by 3-7 | 4,341 | -0.64 [-0.98, -0.30] | -0.40 -0.68 -0.13 -0.53 -0.57 -0.76 -1.48 |
| | high-tier vs low-tier conference pair (HL) | 5,195 | +0.77 [+0.43, +1.11] | +0.47 +0.34 +0.31 +0.15 +1.29 +1.51 +1.15 |
| | home only AP-ranked | 4,527 | +0.77 [+0.41, +1.12] | +1.00 +0.01 +0.09 +0.41 +1.05 +1.52 +1.22 (not buildable on 2026-27) |
| Total | line 130-140 | 6,143 | -2.02 [-2.48, -1.56] | -2.11 -2.13 -1.84 -1.89 |
| | line 150-160 | 5,088 | +2.08 [+1.51, +2.65] | +5.04 +1.80 +1.87 +1.13 |
| | line 160+ | 1,360 | +3.78 [+2.72, +4.84] | 2024-26: +5.01 +5.30 +2.55 |
| | line under 130 | 1,253 | -3.08 [-4.01, -2.15] | 2023-25: -3.45 -4.00 -1.30 |
| | games played 8-15 | 5,011 | -1.02 [-1.46, -0.58] | -1.36 -1.14 -0.93 -0.63 |
| | December | 3,995 | -0.98 [-1.39, -0.56] | -1.84 -1.02 -0.34 -0.55 |
| | slowest pace tercile | 7,961 | -0.92 [-1.33, -0.52] | -1.38 -0.97 -0.53 -0.79 |
| | February | 5,529 | +0.98 [+0.48, +1.49] | +2.71 +0.28 +0.84 +0.09 |
| | fastest pace tercile | 6,690 | +0.87 [+0.41, +1.34] | +1.95 +0.39 +0.59 +0.69 |
| | March/April | 2,772 | +1.21 [+0.48, +1.95] | +1.47 +0.90 +1.85 +0.58 |
| | neutral site | 2,943 | -1.12 [-1.79, -0.45] | -1.92 -1.06 -0.43 -1.04 |
| Moneyline (pp) | home underdog by 7+ | 2,969 | -8.4 [-9.7, -7.1] | -9 -9 -9 -6 -6 -11 -9 |
| | home underdog by 3-7 | 4,341 | -3.8 [-5.2, -2.3] | all seven negative |
| | home favoured by 7-12 / 12-18 | 7,246 / 4,391 | +3.2 / +3.3 | all seven positive |
| | both high-tier (HH) | 8,229 | +1.6 [+0.7, +2.5] | all seven positive |

**Not stable on any market:**

- conference vs non-conference game;
- home rest, away rest and rest difference;
- day of week;
- tip time;
- games played on spread and moneyline (under 8 is sign-consistent on spread, +0.36, but Holm 0.12);
- pace mismatch.

Spread has sign-consistent but sub-threshold leans for November (+0.43, Holm 0.09), conference games (-0.22) and
late tips (+0.29).

**Conference identity** (home conference, descriptive only: 2026-27 rows carry no conference ids):

- Spread: conferences 30 (+1.41) and 8 (+1.23) pass the rule.
- Totals: 27 (-1.97), 44 (+1.94) and 45 (+2.29) pass.

**Early season and November** (the slice that matches the test window):

- Served v6 total November bias by season is -4.37, -1.06, -1.83, **+1.26**. The 2026-27 over-prediction (-2.0)
  does **not** recur every November; 2025-26 ran the other way.
- Spread v7 November bias is positive in 6 of 7 seasons (+0.34, +0.11, -0.12, +0.69, +0.63, +0.92, +0.75). It ran
  -0.85 this month.
- Descriptive extra: the line-bucket effects are about twice as large in games where a team has under 8 games
  (total line 130-140: -3.78 vs -1.41).

## Spec choice (walk-forward, validation folds only)

**Folds.**

- Spread: eval seasons 2023-2026, each fit on all earlier seasons.
- Total: eval seasons 2024-2026.
- The stable set was re-selected inside each fold from its fit seasons only, with minimum seasons = min(3, fit
  seasons).

**Grid.**

- raw;
- shift;
- ridge on 0/1 indicators of the in-fold stable levels (unpenalised intercept, alpha in {100, 300, 1000, 3000,
  10000}), each with the intercept (shift + segments) and without it (segments only, zero mean on the fit rows).

**Pinned rule.** The candidate is the lowest pooled walk-forward MAE among the segment specs. The gate is whether its
95% lower bound against the better of raw and shift is above 0.

| Market | Raw MAE | Shift (gain vs raw) | Best segment spec | Gain vs raw [95% CI] | Gain vs shift [95% CI] | Per fold vs raw | Gate |
|---|---|---|---|---|---|---|---|
| Spread | 9.0208 | -0.0001 | segments only, alpha 1000 | +0.0036 [-0.0010, +0.0084] | +0.0037 [-0.0008, +0.0084] | -0.001, +0.003, +0.006, +0.006 | **failed** (pinned anyway as the candidate) |
| Total | 13.4197 | +0.053 [+0.026, +0.078] | shift + segments, alpha 1000 | +0.098 [+0.066, +0.128] | **+0.045 [+0.021, +0.069]** | +0.135, +0.125, +0.034 | passed |

The total gain shrinks fold by fold, to +0.034 on the 2025-26 fold, and the shift alone was -0.002 on that fold. The
2025-26 season, partly the phase-1 holdout and so already read, was where the pattern weakened.

**Frozen fits** (every <= 2025-26 season; `segcorr_spread.json`, `segcorr_total.json`):

- **Spread:** segments only, no shift. Home favoured 18+ +0.93, home underdog 7+ -0.93, home underdog 3-7 -0.54,
  HL +0.36.
- **Total:** intercept -0.65, line under 130 -2.00, 130-140 -1.99, 150-160 +1.81, 160+ +2.44, December -0.57,
  games played 8-15 -0.81.
- **Shift-only:** spread +0.05, total -1.02.

**Testable on 2026-27** (outcome-free coverage):

- Spread (6 dates): every pinned level can be estimated except home underdog 7+ (14 games).
- Total: lines 130-140, 150-160 and 160+ are testable.
- Line under 130 has 11 games. December and 8-15 games have 0 (every 2026-27 game is under 8 games, in November),
  so those two coefficients act only through the intercept.

**Moneyline** (`ml_check.json`, descriptive):

- Served v7m is not P_t8(margin); its mean absolute difference from it is 3.3 pp. So the margin correction is applied
  as a delta to the served probability.
- Margin-derived delta: Brier +0.0001. Direct probability segments (served-margin buckets, neutral, month, tip, day):
  best spec +0.00109 [+0.00072, +0.00145], of which the shift alone is +0.00093. The segment part is only +0.00017.
- The moneyline adjustment is therefore **not justified as a segment correction**, and no 2026-27 moneyline arm was
  pinned. 2026-27 moneyline rows carry no spread line and no PIT features, and have 6 dates.

## Log of ideas tried (K = 246)

| # | Idea | Result |
|---|---|---|
| 1 | Discovery tables, 196 level tests: 34 spread, 32 total and 34 moneyline segment levels, plus 32 home-conference levels x 3 markets | the tables above |
| 2 | R1: first discovery run had the spread-line labels and cuts mirrored. The library line is the home-margin line (corr with the served margin +0.96 prior, +0.97 on 2026-27 rows). Re-run with mirrored cuts: 6 levels x 2 markets, +12 | fixed before any fit |
| 3 | R2: AP-rank family dropped from modelling. Inputs are absent on every 2026-27 row (outcome-free check, found at coverage). Discovery and selection re-run | stays descriptive |
| 4 | Walk-forward grid: 12 spread specs, 12 total specs | table above |
| 5 | Moneyline margin-derived delta (inside the spread folds) | +0.0001 Brier |
| 6 | Moneyline direct segments, 12 specs | not justified |
| 7 | Descriptive: line buckets in early vs later season; served-line gap | early effects about twice as large |

Not tried, and left as the follow-up: the early-season x line-bucket interaction, a continuous line slope, and an
explicit per-conference model (2026-27 rows would need a conference map).

## Recommendation (no action taken)

1. **Do not wire or promote any segment correction.**
   - The only market where it could be tested made served v6 worse once the shift was separated out.
   - The prior-season segments mostly encode the compression of the reconstructed served projection against the
     ESPN line, and that does not transfer to the live Polymarket-anchored v6.
2. **Total accuracy is a mean-level problem this season.**
   - The shift-only arm here and the challenger's total-v6-bc candidate are the things to watch.
   - The challenger's W3 read (pinned, not before 2026-12-20, at least 700 games) is the right next test. This angle
     adds nothing to wire beside it.
3. **Spread and moneyline:** INSUFFICIENT-N. The spread segment part is +0.01 on 6 dates, so nothing is learned yet.
4. **If this angle is revisited:**
   - use season-relative line buckets (each line's position within its own season's line distribution) and a
     mean-matched contrast, so segments are tested separately from the shift;
   - pin the early-season x line-bucket spec on prior seasons;
   - test it with the 2026-27 per-bucket residuals as its primary readout, in a fresh window from 2026-11-27 on, read
     once;
   - do not re-read this window.

**Shadow-wiring plan: none.** No candidate here earned a shadow slot.

## Provenance

| Item | Location |
|---|---|
| Code | `scripts/ncaab_research/inv_segments_261127/segments.py` (imports forward, forward_accuracy, forward_pnl, challenger; none edited) |
| Tests | `tests/research/test_ncaab_inv_segments_261127.py`, 10 pass |
| Prior cache | `data/research/ncaab_market/inv_segments_261127/prior_joined.parquet` (untracked, <= 2025-26 only) |

- **Tests.** They cover frame parity, fail-closed inputs, ridge, the stability rule, the pin, the one-read guard and
  the opt-in guard. Two mutation checks were run:
  - removing `require_opt_in` from `cmd_read` makes the opt-in test fail;
  - removing the refusal in `append_read_line` makes the one-read test fail.

  Both pass after the restore, and `segments.py` matches HEAD (sha `852a5101...`, as recorded in the read log).
- **Pin.** Addendum `addendum_inv_segments_261127.json`, sha `61cd7ad7...`. It pins the artifacts and the shas of
  `served_event_rows.jsonl`, `acc_features_served.parquet`, `forward_rows.jsonl` and `challenger_key_features.parquet`,
  plus the coverage report. Committed in df98ec80 before the read.
- **Read.** `outputs/ncaab/inv_segments_261127/read_log.jsonl`, one line. `research_261120/read_log.jsonl` was not
  touched.
- **Stale-close filter.** It does not apply: PnL here settles on finals at the decision ask, and no stored close is
  used.
