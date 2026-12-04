# NCAAB-7 pin: early season and mismatches for the engine behind ncaab-spread-v7

Written 2026-12-04, before any number of this study was computed. Research only: nothing is registered, served
or changed. Prior seasons only (season years up to 2026 = 2025-26). Season year 2027 and any Eastern date from
2026-07-01 are refused.

## Already seen (every result here is exploratory)

- No window is blind. Seasons 2016 to 2026 have been read by earlier studies; 2025-26 many times.
- Published and known to the writer: served v7 margin RMSE by games played and by line size on 2022-23 to
  2025-26 (openers 13.34, 8+ games 11.18, lines of 20 or more 12.87 with bias +1.98 actual minus predicted);
  D1_prior_regression (regressed prior-season rating as the ridge prior at prior strength 2, leave one season
  out: margin RMSE -0.012 [-0.020, -0.005], openers 13.26, 20+ bias +1.21); the 261127 ratings study (a stronger
  prior and more own-rating carry looked better at the edge of its grid, on 2018-19 to 2025-26); the v7
  multi-season selection (low game carry); P2 returning production and its re-judge; B2 target cap (worse);
  the home-edge correction by games played.
- Seen about 2026-27, by accident or through documents opened for orientation, and not used to set any grid or
  form: the roadmap 4A table (2026-27 accuracy of logged picks); statements in the 261127 ratings report about
  the early 2026-27 margin bias and a failed forward read; a text search over `outputs/ncaab/*.md` that printed
  lines of older reports with 2026-27 opening-weeks figures (margin slope and RMSE under several carry-over
  settings, from the 1m7 v7 research report) and one-line summaries of the 261127 segment study. No 2026-27
  game, row or ledger is loaded by this study. Treat a pull of that knowledge on the design as possible. The
  stretch knot (12) and the early-season span (8 games) are v7's own served constants.

## Not repeated

Fixed or global rescale of the margin (v7's ridge coefficient is already a least-squares fit), blowout target
cap, line-bucket segment corrections, home-edge correction, rating-method variants, returning production as an
additive term (P2), the joint ridge, D1 at prior strength 2 under leave one season out.

## Data (read only from E:/MP; untracked data by absolute path)

| input | use |
|---|---|
| `A_ml_w0.jsonl` (2022-23 to 2025-26) and `A_ml_w0_confirmation_preds.jsonl` (earlier) under `outputs/ncaab/research_261120/` | comparator: served v7 mean and t(8) scale (2022-23 and 2023-24 are the leave-one-season-out v7, as in the shared grader) |
| `data/research/ncaab_market/v7ms_components.jsonl` and the confirmation `components_2016..2020, 2022` | v7 ridge, v6 mean, games played, D1 flags |
| main and `backfill_261120` scoreboards, CBBD cache (2014, 2015 rating history only) | scores, rating history |
| both `espn_lines.jsonl` files | the closing spread, used only to define mismatch groups |
| `player_features` (2022-23 to 2025-26) and `player_features_v5` (2018-19, 2019-20) | `continuity_same_team` |

Games scored: every D1-vs-D1 game (as-of conference map) with a final, lined or not. Non-D1 games: not covered.

## Roster input and point in time

No preseason roster snapshot is held (the ESPN roster endpoint serves the current season only, no roster is
cached from any other source). `continuity_same_team` is rebuilt from box scores of games strictly before the
game day: the share of a team's minutes so far played by athletes who played for it last season. It is point in
time from a team's second game on and **does not exist at its first game**, so no roster prior can act on
openers here. 2021-22 has no values (the 2020-21 boxes are not held).

## Splits

Expanding walk-forward by season. Fit only: 2015-16, 2016-17. Development, each scored with coefficients and
choices from earlier seasons only: 2017-18, 2018-19, 2019-20, 2021-22, 2022-23, 2023-24, 2024-25. 2020-21 is
rating history only. Held: 2025-26, scored once, after the development stage has written and committed the
frozen held-season specification. Candidate R: fit from 2018-19; development 2019-20, 2022-23, 2023-24,
2024-25; held 2025-26.

## Reference and candidates

R = v7 ridge, T = sign(v6) max(|v6| - 12, 0), g = games played (v7's sample), e = max(0, 1 - g/8),
H = sign(R) max(|R| - 12, 0). All fits: least squares, no intercept, D1 training games.

| id | margin mean | isolation reference |
|---|---|---|
| F (reference, not a candidate) | a R + c T (v7's combiner refit walk-forward) | |
| S1 stretch by games played | F + d eR | F |
| S2 stretch by games played and predicted margin | S1 + b H + f eH | F |
| C stronger carry-over | a R' + c T; R' is v7's ridge with a chosen season-to-season prior | F |
| R roster continuity sets the carry-over | R0 + k1 e (q_h D_h - q_a D_a), where R0 = F + k0 e (D_h - D_a) | R0 |

C's grid: prior regression r in {off (v7's tier prior), 0.0, 0.2, 0.4, 0.6, 0.8} (D1's form: conference mean +
(1 - r) x (previous rating - conference mean) + rank bonus), prior strength in games {2, 4, 6, 10, 16}, weight
of the previous season's games {0, 0.1}. For each scored season the combination with the lowest training margin
RMSE after refitting a and c is taken (ties: first in grid order). A choice at a grid edge is reported.
Descriptive arm `C_tier`: the same selection with r = off only.

R's terms: D = previous-season final v7 ridge rating minus the mean of the team's current conference (0 without
a usable previous rating); q = continuity minus the mean continuity of the training rows (0 when missing).

All arms use served v7's t(8) scale by games bucket, so only the mean moves. Winner probability is
P(margin >= 1), clipped to [1e-6, 1 - 1e-6], before any live calibrator.

## Metrics

Margin MAE, RMSE, bias (actual minus predicted), home-winner log loss and Brier. Groups: all; games played 0,
1-2, 3-7, 8+, under 8; |closing line| under 10, 10-20, 20+ (bias signed toward the line's favourite);
|served v7 mean| under 15, 15+, 20+ (bias signed toward v7's favourite). Diagnostic (descriptive): slope of the
result on the served v7 mean by games bucket, and favourite-signed bias by bins of the model's own mean and of
the line. Per season margin RMSE differences.

## Uncertainty

Bootstrap resampling whole game dates, 4,000 draws, seed 17, same draws for both arms: 95% intervals, and
98.75% intervals (Bonferroni over S1, S2, C, R). Earlier reads of these seasons are not corrected for.

## Rule: "supported (exploratory)"

All of:
1. development pooled margin RMSE difference against served v7: 98.75% interval entirely below 0;
2. the same against the isolation reference: 98.75% interval entirely below 0;
3. held season: margin RMSE difference below 0 against served v7 and against the isolation reference; margin
   MAE and winner log loss differences against served v7 not above 0;
4. games played under 8: margin RMSE difference against served v7 below 0 in development and held. S2 also needs
   it on |line| 20+.

"Supported, held interval too" if additionally the held 95% interval against the isolation reference is below 0.
Otherwise "points only" if the RMSE difference against the isolation reference is below 0 in both development
and held; otherwise "not supported". No verdict changes serving: promotion or registration are operator
decisions.

## Reproduction gates (a failure stops the run; nothing is tuned to pass)

- G1 (held stage, served v7 only, before any candidate is scored there): on the 22,947 lined D1 games of
  2022-23 to 2025-26: RMSE 13.34 at 0 games (n 589), 11.18 at 8+ (n 17,462), 12.87 and bias +1.98 at lines of
  20+ (n 1,513); counts exact, figures within 0.005.
- G1d (development stage): 2024-25, all D1 games: n 5,764, RMSE 11.50, bias +0.31; openers 13.95 (n 147).
- G2: v7's combiner on the stored components equals the served mean files within 1e-6 (all seasons except the
  two leave-one-season-out ones).
- G3: the new ridge engine with v7's prior, strength 2 and carry 0.1 equals the stored v7 ridge within 1e-3 on
  every D1 game of 2015-16 to 2025-26.
- G4: the engine's regressed-prior arms at strength 2, carry 0.1 and its previous-rating deviations equal the
  stored D1 components (2022-23 to 2025-26) within 1e-3.
