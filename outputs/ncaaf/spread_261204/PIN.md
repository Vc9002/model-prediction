# Pin: NCAAF-5 (cover probability) and NCAAF-6 (margin compression, v7.1 weeks 1-4)

Written 2026-12-04, committed before any number of this study was computed. Research only. Accuracy only:
margin error, winner rate, cover Brier / log loss / calibration. A closing spread is used only as the point at
which P(home cover) is evaluated (and in the stored engine probability at that point). No total or over metric.

## Seen before (so everything here is exploratory)

- Every ESPN-lined window 2016-2025 and the 2026 cohort to 11-21 were read by earlier studies.
- v5's margin mean calibration and SD table were fit on games to 2022-11-11, so only 2023 on is out of sample
  for v5. v7.1 stage 2 was also fit to 2022-11-11.
- Orientation read earlier reports, including: v5.2 cover Brier 0.27456 (2016 to 2022-09-17) and 0.283 (2026);
  actual-on-raw-projection slope about 1.4 (`cfb_v5_margin_slope_recheck.md`); the weeks 1-4 gap study
  (`ncaaf_inv_weekly_261127.md`). v7.1 week-calibrated margins (V5) and a v7.1 cover calibrator (V6) were
  already tested and are not repeated.

## Data (read only, from E: by absolute path; sha256 checked by the script)

| Use | File under `E:/MP/data/research/` | sha256 prefix |
|---|---|---|
| 2016-2025 predictions | `ncaaf_lab_261127/baseline/baseline_predictions.parquet` | 3f7aec7d43e579f3 |
| 2016-2025 outcomes | `ncaaf_lab_261127/inputs/v5_replay_rows.jsonl` | 5cab58027f83e1a6 |
| 2026 game facts and outcomes | `ncaaf_v7_work/v5_replay_rows.jsonl` | 68caa21f0fc0f4e3 |
| 2026 v5 engine at the close | `ncaaf_lab_261127/forward/v5_2026_close.jsonl` | 59e773afd5573a3f |
| 2026 v7.1 (arm A) mean, spread line | `ncaaf_lab_261127/forward/scored_rows.npz` (`event_id`, `ym`, `hsl`, `mu_a`) | 5e504c767e1201ed |

- 2026 cohort: events in `scored_rows.npz` (the 11-27 read's 764) **with kickoff before 2026-11-15T06:28:59Z**.
  Later games are dropped at load, so no game of the pinned lopsided-totals test (sealed_tests A7) is touched.
  Actual totals are never loaded.
- Weeks 1-4: ESPN week <= 4 and Eastern month August to October (bowls labelled week 1 are excluded).
- Games of history `g`: the replay's `sample_games` (current-season games, the smaller of the two teams).
- Cluster for intervals: (season, ESPN week), with all December-January games of a season one extra cluster.
  Date clusters are reported beside it, and are primary for the 2026 weeks 1-4 subset. 20,000 resamples,
  seed 261204.

## Reproduction gates (a failure stops the run)

1. v5.2 cover Brier at the close on games dated <= 2022-09-17 with both v5 and v7.1 predictions: 0.27456
   (tolerance 0.00001).
2. v5.2 served mean equals -0.4143 + 1.3189 x raw margin on every 2016-2025 and 2026 row (tolerance 1e-4).
3. 2026 v5 mean correlates positively with -spread line (sign check, outcome free).

## NCAAF-5: v5.2 P(home cover | no push)

Arms (the margin forecast is unchanged in all):
- `raw`: the stored v5 engine probability.
- `half`: constant 50% (no-information reference, not a candidate).
- `logit`: sigmoid(s x logit(q)), s fit by maximum likelihood on earlier seasons.
- `width_cover`: Phi(Phi^-1(q) / k), a margin SD multiplier k in [0.5, 1000] fit by cover log loss on earlier
  seasons.
- `width_resid`: the same transform with k = root mean square of (actual - mean) / served SD on earlier seasons
  (a width fit from results alone, no line in the fit).

Folds: test season S = 2019..2025, fit on seasons 2016..S-1. Primary pool 2023-2025; 2019-2025 secondary.
2026: fit on 2016-2025, frozen, scored only.

Metrics: Brier, log loss, calibration slope and intercept (logistic of cover on logit probability), stated
against hit rate of the favoured side by stated bin (50-55, 55-60, 60-70, 70+), mean and max distance from 50%.
Pushes excluded.

Supported (per candidate): Brier and log-loss differences against `raw` on 2023-2025 both have a
Bonferroni interval (alpha 0.05/3, week clusters) entirely below 0, and both 2026 point differences are below 0.
A supported candidate is called **informative** only if it also beats `half` on 2023-2025 on both losses with
the same interval; otherwise it is **calibration only**.

Side checks, no verdict: the moneyline Brier if each fitted k were applied to P(home win) as a real wider SD;
the same raw Brier with blowout widening recomputed from the actual line (the stored replay widens from the
rounded raw projection); fitted s with its interval per fit window.

## NCAAF-6a: where the compression is (descriptive)

Slope and intercept of actual margin on: raw v5 projection, served v5.2 mean, v7.1 mean; for 2016-2025,
2023-2025 and 2026; split by weeks 1-4 against the rest, FBS-FBS against FBS-FCS, g < 3 against g >= 3, and
|prediction| bands (0-7, 7-14, 14-21, 21+).

## NCAAF-6b: walk-forward stretch of the margin mean (served v5.2, and v7.1)

OLS on earlier seasons only. Arms against `served` (identity):
- `linear`: a + b mu (reference; a single refit is already studied for v5).
- `games`: a + (b + c max(0, 4 - g)/4) mu.
- `class`: separate a, b for FBS-FCS and FBS-FBS.
- `hinge`: a + b mu + c sign(mu) max(|mu| - 14, 0).

Folds as above (v7.1 fits start in 2017; 2016 is its cold start). Primary 2023-2025; 2026 scored with a fit on
<= 2025. Metrics: margin MAE, RMSE, bias (actual - predicted), winner rate, actual-on-predicted slope; for all
games, FBS-FBS, weeks 1-4 and g < 3.

Supported (`games`, `class`, `hinge`; 6 tests over two models): on 2023-2025, MAE difference against `served`
AND against `linear` both have a Bonferroni interval (alpha 0.05/6) below 0, the RMSE difference against both
is below 0, and the 2026 weeks 1-4 MAE difference against `served` is not above 0. 95% intervals are shown too.

## NCAAF-6c: why v7.1 weeks 1-4 error ran high in 2026

All games with a v7.1 mean (lines not needed). Reference: weeks 1-4 of each season 2017-2025 (9 values).
"Unusual" means outside mean +/- t(0.975, 8) x sd x sqrt(1 + 1/9). E = 2026 MAE minus the reference mean MAE.

- E itself: is the 2026 weeks 1-4 MAE unusual?
- MAE is split additively into G_bias = MAE(mu) - MAE(mu + mean error), G_slope = MAE(mu + mean error) -
  MAE(in-window OLS a + b mu) and R = MAE(OLS). These in-window fits are oracle diagnostics, not forecasts.
- Composition: reference MAE reweighted to the 2026 mix of class (FBS-FCS, FBS-FBS non-conference, FBS-FBS
  conference) x |mu| band, minus the reference mean.

Rule for bias, slope (compression), scatter (R) and composition: a **cause** if its change is at least 25% of E
and the 2026 value is unusual (composition: the 25% share alone); **ruled out** if its change is under 25% of E;
otherwise **inconclusive**. If E <= 0 nothing is called.

Context, no verdict: SD of actual margins, SD of predictions, bias on home-site against neutral games, v5.2 on
the same games, and the same table against 2023-2025 only.

Not testable from disk: whether the 2026 CFBD preseason inputs were as published (they are current-revised for
every season).
