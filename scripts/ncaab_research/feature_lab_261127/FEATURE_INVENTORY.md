# NCAAB feature inventory (quick 261127-2zu, Task 1)

This file lists every feature the served NCAAB models compute, maps each one to a ladder family V1-V10, and labels every operator-named feature. The exact grids and library columns are in `rule_feature_lab_261127.json` (`families`, `groups`).

Labels:

- **NEW:** never tested.
- **IMPROVED:** a better version of something served.
- **ALREADY-TESTED:** a prior read exists and its K is charged at the holdout.
- **DATA-GAP:** the source is missing; the missing source is named.

## 1. Served-model features

Prior-grid verdicts come from `outputs/ncaab/research_261120/*/*.json`, `outputs/ncaab/research_261121/*/*.json` and `outputs/ncaab/ncaab_residual.json` (1m8).

### v6 spread: `src/model_prediction/models/ncaab_spread_v6.py` (`NCAABSpreadModelV6`)

| Served feature | Where | Family | Prior grid (verdict) | Label |
|---|---|---|---|---|
| Conference-tiered Elo priors (tier 1 at 1,680 down to tier 5 at 1,270; non-D1 at 1,180) | `_load_team_priors`, `DEFAULT_CONFERENCE_TIER_PRIORS` | V4 (EB shrink toward the conference prior) | 261120 D1_prior_regression (NOT_ELIGIBLE) is about the carry, not the shrink | IMPROVED |
| Trend engine, offense/defense shrunk toward the tier (`tiered_trend_priors`, `additive_matchup`) | class body | V1 (opponent adjustment), V4 | 261120 C1_ppp_adjusted, C2_ppp_into_v7 (NOT_ELIGIBLE) | ALREADY-TESTED (V1 charged) |
| Altitude HCA, +1.0 to +1.8 points above 4,500 ft | class body | V5 keeps it in served; N11 elevation difference is new | none | IMPROVED (V5), NEW (N11) |
| Neutral-court zeroing | class body | N10 neutral interaction | none | NEW |
| Student-t(8) margin; scale = sd x sqrt((df-2)/df) | `_student_t_cdf`, `student_t_scale_matches_sd` | V10 (calibration) | 261120 B1_scale_linear_mu, B3_early_scale_floor (NOT_ELIGIBLE) | ALREADY-TESTED (V10 charged) |
| Elo-weight ramp on thin samples | `elo_weight_ramp_games`, `_effective_current_season_games` | V9 (carry), N12 (early prior) | 261120 D1_prior_regression, P2 (NOT_ELIGIBLE) | ALREADY-TESTED (V9 charged) |
| Coherent moneyline off the margin distribution | `coherent_moneyline` | V10 moneyline | 261120 A_ml_w0 (CONFIRMED; it is v7m) | ALREADY-TESTED |

### v6 total: `src/model_prediction/models/ncaab_total_v6.py` (`NCAABTotalModelV6`)

| Served feature | Family | Prior grid (verdict) | Label |
|---|---|---|---|
| Conference scoring baselines (SEC 83.4 down to NEC 69.0 points per team) | V4 total (conference points prior) | none | IMPROVED |
| Credibility shrink toward the **market line**, Z = n/(n+K) | V4 (shrink toward an internal prior instead) | 261121 T2_total_combiner (NOT_ELIGIBLE) | IMPROVED. Caveat: served v6 uses the line as an input |
| Venue-aware tempo, home 60% (50/50 neutral) | V6 grid {mean, h60} | 261121 T1_tempo_eff_total (NOT_ELIGIBLE) | ALREADY-TESTED (V6 charged) |
| Heteroskedastic pace and credibility-scaled SD | V10 total | 261121 T3_total_scale (NOT_ELIGIBLE) | ALREADY-TESTED |
| `conference_trend_priors`, `pace_baseline` | V4, V6 | none | IMPROVED |

### v7 margin engine: `src/model_prediction/models/ncaab_v7_multiseason.py`, `ncaab_v7_serving.py`

| Served feature | Family | Prior grid (verdict) | Label |
|---|---|---|---|
| Elo margin component | V1 comparator (served) | none | baseline |
| Trend margin component | V2 (recency) | none | IMPROVED |
| rg ridge rating: carry {0, 0.1, 0.25, 0.5}, lambda {1, 2, 3, 8}, kappa (tier-prior scale); served `rg_c010_l02_k14` | V1 (ridge on per-100 efficiency with a home term; lambda {1, 3, 10}), V9 (carry) | C1/C2 (NOT_ELIGIBLE); D1_prior_regression (NOT_ELIGIBLE) | ALREADY-TESTED (charged) |
| As-of-season conference map (`build_asof_conferences`) | V4 prior uses each team's CURRENT conference | none | IMPROVED |
| Geometric carry `carry ** age`, MAX_CARRY_AGE 3 | V9 (returning-minutes-weighted carry, decay g0/(n+g0)) | D1, P2 (NOT_ELIGIBLE) | ALREADY-TESTED (charged) |
| F1 combiner a x ridge + c x tail(v6), TAIL_KNOT 12 | V3 (margin handling) | 261120 B2_target_cap (NOT_ELIGIBLE: margin clipped to +-25) | ALREADY-TESTED (charged) |
| Sample buckets 0 / 1-2 / 3-7 / 8+ (`BUCKET_CUTS`) with per-bucket t scales | V10 | B1, B3 (NOT_ELIGIBLE) | ALREADY-TESTED |

### v7m and the 1m8 features

**v7m moneyline** (`ncaab_moneyline_v7m_model`): P_t8(margin >= 1) off the v7 margin. Family V10 (moneyline). Prior grid A_ml_w0 (CONFIRMED). ALREADY-TESTED.

**1m8 features** (`ncaab-residual-rule-1`, K = 9 per market, NO PICK):

| Feature | Family or group | Label |
|---|---|---|
| v6 gap | target (b) itself | ALREADY-TESTED |
| tempo_adj | N5 pace mismatch | IMPROVED (1m8 K charged) |
| rest_diff (linear) | V8 nonlinear rest and travel | IMPROVED (1m8 K charged) |
| neutral | N10 | NEW interaction |
| sample, n_min | library columns n_min, n_home, n_away; early28 subgroup | descriptive |
| nond1 | the cohort is D1-vs-D1 only | n/a |
| movement (open to close) | `open_spread_home`, `open_total` columns (lines, not outcomes) | not a candidate here: Stream A |

### Feature modules (src)

| Module | Role in this lab |
|---|---|
| `features/ncaab_possessions.py` | Possession formula (FGA - ORB + TOV + 0.44 FTA), reused by V1 and N1-N5 |
| `features/ncaab_scoreboard_stats.py` | Box aggregates, and AP rank as served at fetch time (not point-in-time), replaced by N15's dated CBBD poll |
| `features/ncaab_player_availability.py` | P1, which is N7 |

## 2. Ladder families V1-V10 (improved existing features)

Grids are chosen on validation only. Each family counts once per market in K.

| Family | What | Grid | Markets | Label |
|---|---|---|---|---|
| V1 | Ridge AdjO/AdjD per 100 possessions with a home term, season to date; tempo ridge for possessions | lambda {1, 3, 10}; comparators: simple averages (`raw_avg_*`) and served v7 | spread, total | ALREADY-TESTED (C1/C2 charged) |
| V2 | Recency: game weight 0.5^(age/half-life), age in team games | {flat, 15, 8, 4} at lambda 3 | spread, total | IMPROVED |
| V3 | Margin ridge on raw vs winsorised margins and a Huber rating | {raw, w15, w20, w25, huber delta 10} | spread | ALREADY-TESTED (B2 charged) |
| V4 | EB shrink n/(n+k) toward the current-conference prior from prior-season ratings | k {3, 6, 12} | spread, total | IMPROVED |
| V5 | Team home-court edge from two prior seasons' home residuals, EB-shrunk; served altitude kept | k {20, 50} home games | spread | IMPROVED |
| V6 | Projected possessions x adjusted efficiencies | possession blend {mean, home 60/40} | total | ALREADY-TESTED (T1/T2 charged) |
| V7 | Regression to the mean of 3P% (offense and defense) and FT% as an expected-points correction | 3P m {100, 250, 500} x FT m {100, 300} | spread, total | NEW |
| V8 | Rest buckets {0-1, 2, 3, 4-6, 7+}, travel-km buckets {<300, 300-1000, 1000-2000, >2000}, time-zone change | single | spread, total | IMPROVED (1m8 charged) |
| V9 | Prior final rating x (returning + transfer-in minutes share), blended (n x current + g0 x prior)/(n + g0), g0 = 10 | single | spread, total | ALREADY-TESTED (D1, P2 charged) |
| V10 | Isotonic and beta calibration of the served probability | {isotonic, beta} | cover, over, moneyline; target (a) only | ALREADY-TESTED (B1, B3, T3, A_ml_w0 charged) |

## 3. Operator-named features

| Operator-named feature | Group | Label | Notes and missing source |
|---|---|---|---|
| Four factors, offense (eFG%, TO%, ORB%, FT rate) | N1 | NEW | opponent-adjusted ridge, lambda 3 |
| Four factors, defense | N2 | NEW | same ridge, D terms |
| 3PA rate, FT points share (shot profile) | N3 | NEW | offense and defense |
| Rim / mid-range / three shot shares | none | DATA-GAP | needs play-by-play shot coordinates. ESPN summary has them, but a bulk backfill is held by the ESPN terms note. CBBD plays: `shotInfo` null in 2018, and quota-bound |
| Steal, block and foul rates (defensive style) | N4 | NEW | player-box team totals block (per-player sums miss a player on older sides) |
| Pace mismatch | N5 | IMPROVED | 1m8 tempo_adj charged |
| Bench minutes, minutes concentration (HHI), top usage, star dependence, starters' minutes | N6 | NEW | star_dep = top usage x (1 - P1 top1_out_prev1) |
| Injuries / availability | N7 | ALREADY-TESTED | P1 CONFIRMED vs v7, edge False; 261120 K charged |
| Continuity, returning minutes, transfers in | N8 | ALREADY-TESTED | P2 NOT_ELIGIBLE; charged |
| Form (EWMA minus mean), consistency (margin SD), close-game luck, SOS of the last 5 | N9 | NEW | |
| Home/away split, neutral interaction, in-conference flag | N10 | NEW | |
| Games in the last 7 days, travel km, elevation difference, time-zone change | N11 | NEW | today's arenas applied to the past |
| Early-season prior from internal data | N12 | NEW form, P2 charged | scored on rows within 28 days of the opener. It reuses P2's returning-minutes input on P2's early window, so the 261120 K is charged at the holdout |
| Experience / class | N13 (partial) | DATA-GAP for class | CBBD `startSeason` is first season with the PROGRAM, so N13 uses seasons-with-program (tenure) |
| Height | N13 | NEW (conditional) | CBBD roster, minutes-weighted |
| Coach tenure | N14 | DATA-GAP, dropped before the pin | CBBD `coaches` returned 404; ESPN coach is current-season only |
| External ratings (Torvik, KenPom, EvanMiya, Haslametrics) | N15 | DATA-GAP | cbbdata key absent; KenPom 403; EvanMiya behind subscription; Haslametrics current-only |
| External poll (AP Top 25 points) | N15 | NEW (conditional) | CBBD rankings, latest poll dated strictly before game day |
| Garbage-time-adjusted margins | none | DATA-GAP | needs play-by-play; same blocker as shot zones |
| Referees / officials | none | DATA-GAP | ESPN officials have no assignment timestamp, so they are not PIT-verifiable |
| Late news, starting lineups | none | DATA-GAP | no timestamped pre-tip source held; capture design belongs to Task 3 |
| Opponent adjustment, recency, shrinkage, home court, tempo totals, regression to the mean, rest/travel nonlinearity, carryover, calibration | V1-V10 | see section 2 | |
| Joint models | J1 (ridge), J2 (GBM) | NEW | per market and target |

## 4. Coverage and era notes

- **Box stats:** shooting and points come from the scoreboard archives. ORB and TOV are team-credited:
  - from team boxes (the C1 cache and espn_boxscores) for 2022-2026;
  - for 2017-2021, under the pinned `orb_tov` rule, from the player-box `totals` block if it matched the team box on at least 98% of overlap sides, otherwise from player sums plus the mean team-credited gap.
  - The measured choice is in the manifest (`orb_tov_rule`).
  - Measured: the player-box `totals` block equals the team box on 100% of 56,848 overlap sides, so 2017-2021 use `totals`.
- **Player-box hard gate:** the plan's 600-game planning check covered 2024-25 only.
  - On every cohort season, per-player SUMS disagree with the scoreboard on FGA, FTA or points on 7-9% of sides in 2019-2023 (2024: 3.4%; 2025-2026: at most 0.2%). A player is missing from the list.
  - The team `totals` block of the same files agrees with the scoreboard.
  - So the gate is applied to the totals block. Steals, blocks and fouls (N4) come from the totals block.
  - Per-player lists feed N6/N13 only on sides whose sums equal the totals block (`complete`).
  - Measured shares are in the manifest (`shooting_gate`). This was decided outcome-free, before the pin.
- **Group coverage:** each group's source coverage per season, and any restriction, is in `library_manifest.json` (`coverage`) and `rule_feature_lab_261127.json` (`coverage_restrictions`, `dropped_before_pin`).
