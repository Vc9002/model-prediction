# NCAAF feature inventory (quick-261127-3kq Task 1)

Written before any outcome join of this plan. Prior seasons only (season <= 2025 and kickoff before 2026-08-01).
Labels: **NEW**, **IMPROVED**, **ALREADY-IN-v7**, **ALREADY-TESTED-FAILED**, **DATA-GAP**. NEW and IMPROVED items are
the Task 2 candidate families (V1-V7, N1-N12); their grids are fixed in Task 2's rule, not here.

## 1. Existing features, by model

### v5 / v5.1 / v5.2 (served champion: `cfb-structural-v5.2`)

Files: `src/model_prediction/features/cfb_features.py` (`CFBFeatureExtractor`, `CFBTeamState`,
`CFBMatchupFeatures`, `_class_conference`), `features/cfb_features_v51.py` (`CFBFeatureExtractorV51`, EPA modes
off), `models/cfb_structural_v5.py` (`CFBStructuralV5Model`, `CFBStructuralV52Model`), `models/cfb_structural_v51.py`
(`V51Pricing`, `margin_slice`, `margin_sd`, `total_sd`, `calibrated_means`, `margin_pmf`), `models/college_football.py`.

| Feature | Where | Label |
|---|---|---|
| Elo rating and Elo home win probability | `CFBTeamState.elo_rating`, `CFBMatchupFeatures.elo_*` | ALREADY-IN-v7 (superseded by v7's opponent-adjusted ridge ratings) |
| Conference-baseline efficiency (adjusted offence / defence PPP proxy) | `adj_offense_ppp`, `adj_defense_ppp`, `_class_conference` | ALREADY-IN-v7 (v7 ppd / pts ridge) |
| Conference-offset possessions (pace vs a 12.4 baseline) | `projected_possessions`, conference pace offsets | ALREADY-IN-v7 (v7 plays metric); multiplicative pace x efficiency is IMPROVED V7 |
| Hand-set home field, travel distance (haversine), time-zone shift, altitude fatigue | `CFBMatchupFeatures.travel_distance_miles`, `altitude_fatigue_penalty` | IMPROVED (fitted travel / altitude terms replace the hand-set ones: N7) |
| Conditional weather adjustments (wind x passing, precipitation x efficiency) | `weather_total_adjustment` | ALREADY-TESTED-FAILED (observed weather NOT_WORTH_BUILDING, `cfb_totals_sources_rule`) |
| QB channel (career starts, starter flag) | `CFBTeamState.qb_career_starts`, `qb_is_starter` | ALREADY-TESTED-FAILED for post-hoc QB flags; lagged QB continuity is NEW N8 (conditional) |
| Slice margin SD table (established / thin_sample / fbs_vs_fcs, conference scale, blowout scale) | v5 artifact `margin_sd_table`, `cfb_v7_fit.v5_arm` | ALREADY-IN-v7 (v7 SD model on abs_mu, total, early, fbs_vs_fcs) |
| Margin calibration slope 1.3189, intercept -0.4143 | `config/models/cfb-structural-v5.json` `margin_calibration` | IMPROVED V5 (week-dependent calibration; the recheck found weeks 0-4 slope 1.53) |
| Total calibration (intercept -5.6336, slope 1.1017), total SD 17.288 with deviation widening | v5 artifact, `CFBStructuralV5Model.compute_total_sd` | ALREADY-IN-v7 (v7 linear total calibration, bucket SDs) |
| v5.2 total probability logit shrink, slope 0.0095 (fit on train, CI [-0.10, 0.12]) | `config/models/cfb-structural-v5.2.json` `total_probability_logit_slope` | ALREADY-IN-v7-family (v7.2 total shrink); IMPROVED V6 tests general final-probability calibration |
| v5.1 conference map and EPA modes | `cfb_features_v51.py`, `cfb_structural_v51.py` | ALREADY-TESTED (v5.1 prereg, challenger); no re-entry |

### v6 / v6.1 / v6.2 (challenger v6.2)

Files: `features/cfb_features_v6.py` (`RatingBook`, `RatingSolution`, `additive_points`, `project`, `project_at`,
`CFBV6FeatureExtractor`), `models/cfb_structural_v6.py`, `cfb_structural_v61.py` (`ResidualFeed`, `level_offset`),
`cfb_structural_v62.py` (`V62Pricing`, `load_anchor_index`, `select_max_edge`).

| Feature | Where | Label |
|---|---|---|
| Joint ridge score ratings (offence / defence points) | `RatingBook`, `RatingSolution`, `additive_points` | ALREADY-IN-v7 (v7 per-metric ridge, raw points metric) |
| Rolling league baselines | `_SeasonAcc`, `project_at` | ALREADY-IN-v7 |
| Days-90 level tracker (residual level offset) | `cfb_structural_v61.level_offset`, `ResidualFeed` | ALREADY-TESTED-FAILED (v6.1 comparison, no edge); form EWMA is NEW N12 |
| Key-number margin pmf (key multipliers, ridge 10) | `cfb_structural_v62.py`, `cfb_v7_fit.key_multipliers` | ALREADY-IN-v7 |
| Market anchor blend w = 1 (DraftKings anchor) | `V62Pricing`, `load_anchor_index` | ALREADY-TESTED-FAILED (v6 market residual NO PICK; v6.2 no edge) |

### v7 / v7.1 / v7.2 (challenger v7.1; v7.2 = v7.1 plus a total shrink, promotion checkpoint open)

Files: `features/cfb_features_v7.py` (`METRICS`, `metric_values`, `team_game_from_row`, `season_classes`,
`decision_time_for`, `admitted`, `standardise_covariates`, `PriorParams`, `_solve_metric`, `fit_finals`,
`prior_centres`, `fit_state`, `matchup_features`, `side_vector`, `project_points`), `models/cfb_structural_v7.py`
(`V7Pricing`, `price_game`, `load_v7_serving_data`), `scripts/cfb_v7_fit.py`, `scripts/cfb_v71_fit.py`,
`outputs/ncaaf/cfb_v71_spec.json`.

| Feature | Where | Label |
|---|---|---|
| Opponent-adjusted ridge per metric: success rate, YPP, explosive rate (20+ yards), points per drive, plays (all garbage-filtered pbp) | `METRICS`, `_solve_metric`, `fit_state` | ALREADY-IN-v7 |
| Raw points metric | `METRICS` (`pts`) | ALREADY-IN-v7; points handling (margin cap, garbage-filtered points) is IMPROVED V2 |
| Turnover rate over all plays | `METRICS` (`to`) | ALREADY-IN-v7 |
| Class offsets FBS / FCS (`c_off`, `c_def`), home term | `MetricState`, `fit_state` | ALREADY-IN-v7; FCS tier / rating handling is IMPROVED V4 |
| v7.1 neutral-site margin intercept | `cfb_v71_fit.fit_stage2` (margin intercept -2.019 at home sites, `neutral_intercept` 1.416) | ALREADY-IN-v7 |
| Prior: rho x last season's final, prior weight n/(n + lambda), lambda multiplier grid {0.25, 0.5, 1, 2} | `PriorParams`, `prior_centres`, `cfb_v7_fit.LAMBDA_MULTIPLIERS` | ALREADY-IN-v7 (EB shrink by games played; grid tested) |
| Recency half-life {none, 45 d} | `cfb_v7_fit.HALF_LIVES` | ALREADY-IN-v7; half-lives beyond the grid edge {15, 30, 90} are IMPROVED V1 |
| CFBD prior: returning_off_ppa_pct, talent_prev_season, recruiting_points_4yr_weighted, portal_out_stars_sum (FBS-only z-scores) | `cfb_v71_fit.load_cfbd_covariates_v71`, `ARMS["cfbd_portal"]` | ALREADY-IN-v7 |
| Stage-2 linear points model over [e_sr, e_ypp, e_exp, e_ppd, e_pts, e_plays, e_to] | `cfb_v7_fit.fit_stage2`, spec `stage2` | ALREADY-IN-v7 |
| Margin and total linear calibration | spec `margin_calibration`, `total_calibration` | ALREADY-IN-v7; week-dependent margin calibration is IMPROVED V5 |
| Keyed margin pmf, SD model on (abs_mu, total, early, fbs_vs_fcs) | `fit_margin_pmf`, `sd_design` | ALREADY-IN-v7 |
| Total bucket SDs (4 buckets) | `fit_total_sds` | ALREADY-IN-v7 |
| v7.2 total shrink | `config/models/cfb-structural-v7.2.json` | ALREADY-IN-v7 (open promotion checkpoint, untouched) |
| Feature-set grid {full, eff, pts} | `cfb_v7_fit.FEATURE_SETS` | ALREADY-TESTED (v7 selection) |

## 2. Prior tests charged (every lined window 2016-2025 has been read)

| Read | Rule | Window | Verdict |
|---|---|---|---|
| v6 residual | `cfb-v6-residual-rule-1` | fit <= 2022-11-11, validation 2022-11-12..2024-11-14 | NO PICK |
| v6 market check, v6.1 comparison, v6.2 | v6 / v6.1 / v6.2 rules | holdout 2024-11-15+ | no edge |
| v7 | `cfb-v7-holdout-rule-1` | holdout 2024-11-15+, first read 2026-11-21 | PASS vs v5 on outcomes, NO_MARKET_SKILL |
| v7.1 | `cfb-v71-holdout-rule-1` | same window, second read | NOT_CONFIRMED vs v7 |
| totals sources | `cfb_totals_sources_rule` | 2023-2025 openers | weather NOT_WORTH_BUILDING, post-hoc QB NOT_WORTH_BUILDING, line movement INSUFFICIENT_DATA |
| v5 margin-slope recheck | `cfb_v5_margin_slope_recheck` | pooled 2016-2026 | leave the slope; weeks 0-4 slope 1.53 |
| stale-price test | `cfb_stale_price_test` | 2026 | INCONCLUSIVE (current season: never reused) |
| lopsided prereg | `cfb_lopsided_prereg.json` | forward | 704 forward games needed; untouched |

Consequence: any historical GO in this plan is PROVISIONAL. The 2014-2015 CFBD lines are never-read (Task 1
inventory, `never_read_2014_2015`), so they are the proposed backcast confirmation window.

## 3. Operator-named features

### ALREADY-IN-v7 (not re-entered)
Opponent-adjusted ridge efficiency; success rate; explosiveness; pace / plays; turnover rate; the garbage-time
filter on play-by-play metrics; returning production; portal-out; recruiting / talent prior; EB-style prior shrink
by games played (the lambda grid was already tested); implicit SOS (the ridge adjusts for opponents).

### ALREADY-TESTED-FAILED (not re-entered)
Observed weather; post-hoc QB flags; line movement; the v6 market residual.

### IMPROVED (Task 2 families V1-V7)
| Id | Feature | Versus |
|---|---|---|
| V1 | Recency half-life {15, 30, 90} days | v7's grid {none, 45} (45 chosen at the edge) |
| V2 | Points handling: per-game margin cap {21, 28, 35}; garbage-filtered points | v7's raw points metric |
| V3 | Per-team home edge, EB-shrunk (k {10, 25} home games) | v7's single home term |
| V4 | FCS handling: FCS opponent conference tier and prior-season FCS rating rank, x is_fcs | v7's single FBS/FCS class offset |
| V5 | Week-dependent margin calibration, buckets {0-4, 5-9, 10+, postseason} | v7.1's single calibration (recheck: weeks 0-4 slope 1.53) |
| V6 | Final-probability calibration (isotonic, beta) of cover, over, ML | v7.1 pmf probabilities, v5.2 / v7.2 shrink |
| V7 | Multiplicative total: projected plays x points per drive, opponent-adjusted | v7.1's additive total; v5's conference pace offsets |
| (N7) | Fitted travel / altitude terms | v5's hand-set travel, altitude and time-zone adjustments |

### NEW (Task 2 groups N1-N12)
| Id | Group |
|---|---|
| N1 | Pass / rush splits (plays, success, yards, explosives; sacks count as pass), offence and defence |
| N2 | Havoc and line proxies: sacks, TFL, stuffs, interceptions, fumbles, line-yards proxy |
| N3 | Red-zone, third- and fourth-down conversion, points per scoring opportunity (drives to the 40 and the 20), regressed to the mean |
| N4 | Luck: fumble-recovery rate minus 0.5, turnover margin minus expected, one-score record minus Pythagorean expectation |
| N5 | Special teams and field position: FG by distance bucket, punt gross yards, return yards, drive start |
| N6 | EPA-style rate per play from an EP model fit on train-window plays only |
| N7 | Rest days, bye before, short week, travel km, time-zone change, kickoff local hour (CFBD venue coordinates, else weather-archive coordinates) |
| N8 | Lagged QB continuity (conditional: qb_starters exists only 2022 on; expected to fail coverage and drop) |
| N9 | Prior-season SP+ final and preseason AP / Coaches rank (CFBD held; v7 never used SP+; restatement caveat) |
| N10 | Coach tenure (conditional on the CFBD coaches fetch: fetched in Task 1, 1,816 coaches) |
| N11 | Rivalry and motivation: annual-series flag, bowl eligibility at stake, lookahead / letdown vs ranked opponents |
| N12 | Form (EWMA of actual - v7.1 over prior games), explicit SOS to date, rating connectivity |

### DATA-GAP (not testable on prior seasons)
Point-in-time injuries and starters (no historical feed); as-published returning production and portal-in (CFBD is
current-revised or as-of-fetch); point-in-time weather forecasts (no retest owed: observed weather already failed);
public betting splits (no historical point-in-time archive held); timestamped decision-time lines before 2026
(ESPN and CFBD lines are closes with no quote timestamp).
