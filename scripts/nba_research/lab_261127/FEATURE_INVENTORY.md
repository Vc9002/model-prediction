# NBA lab 261127 - feature inventory (quick-261127-3kr T2)

Outcome-free inventory, written before the Task 2 pin. Labels: **NEW** (not in any served or research NBA model),
**IMPROVED** (an existing feature re-specified as a ladder family), **ALREADY-TESTED** (a prior read exists and is
charged), **DATA-GAP** (the source is missing; named). **PROXY** marks an in-lab approximation of the stated idea.

## 1. Features the served and research models compute

| model | feature | file / function | prior read (verdict) | ladder family |
|---|---|---|---|---|
| v9 spread (champion) | Elo, home advantage 38, offseason retention 0.4, early-season Elo weight 0.70 | `src/model_prediction/models/nba_v9.py::NBAStructuralV9Engine` | G1 v9 baseline (v9 RMSE 14.59 vs close 13.97 on 762 val games; worse than the close) | V1 opponent adjustment, V9 carryover |
| v9 spread | trend margin weight 0.30 (rolling team margin trend) | same engine | G1 (as above) | V2 recency, V3 margin handling |
| v9 spread | rest_diff 0.15, b2b penalties home 2.0 / away 1.5, schedule-density drag | same engine | V91 ablation B6 (fitted fatigue kept for totals only) | V8 rest and schedule nonlinearity |
| v9 spread | dynamic matchup pace with half-pace additive | same engine | V91 ablation | V6 tempo |
| v9 spread | sample-scaled OT adjustment | same engine | V91 ablation B1 (OT sample, dropped) | V3 |
| v9 spread | HCA 1.75, margin_sd 14 | same engine / `config/models/nba-spread-margin-v9.json` | hand-set (undocumented history) | V5 home court, V10 calibration |
| v9 spread | availability_points_gap (live ESPN injuries, flat tiers) | `src/model_prediction/features/nba_player_availability.py` | x3p ablation v2 (no arm beat zero); serving-only, NOT replayable | N11 (ALREADY-TESTED) |
| v9.1 / v9.2 total (champion) | B5 rolling 300-game league baseline | `src/model_prediction/models/nba_v91.py::RollingBaselineTrendEngine`, `_season_rolling_baseline` | V91 ablation B5 (kept) | V2 recency, V6 |
| v9.1 / v9.2 total | B6 fitted b2b / 3-in-4 offense and defense penalties | `nba_v91.py::NBAStructuralV91Engine` | V91 ablation B6 (kept for totals) | V8 (B6 charged for totals) |
| v9.1 / v9.2 total | B7 playoff offset | same | V91 ablation B7 | out of cohort (regular season only) |
| v9.1 / v9.2 total | 0.55 pts per possession pace term | same | V91 ablation | V6 tempo |
| v9.2 total | logit shrink 0.105 on P(over) | `nba_v91.py::_logit_shrink`, `NBATotalModelV92`; `config/models/nba-total-margin-v9.2.json` | v92_total_shrink (fit 2025-11-03 .. 2026-02-22, in the holdout) | V10 calibration |
| lr-v5 moneyline (champion) | elo_probability, trend_gap, defensive_trend_gap | `config/models/nba-elo-trend-lr-v5.json` via `validation.build_walk_forward_rows` | ML margin-weight / logistic-scale refit (worse, not shipped); coefficients fit 2024-01-08 .. 2025-06-22 | V10 calibration, J1 / J2 coherent ML |
| anchor-v10 (research, Flat) | market anchor, lambda 0 | `src/model_prediction/models/nba_anchor_v10.py::anchored_mean`, `price_market` | v10 harness lambda read (0) | none (no model information at lambda 0) |
| player-v10 (research) | box prior, game-level RAPM ridge, minutes projection with blowout adjustment, P(play given status), b2b and 3-in-4 | `src/model_prediction/models/nba_player_v10.py` (`margin_design`, `total_design`, `fit`) | G1_PLAYER: FAIL on spread and total, with and without availability | V1 (ratings), N9, N11 |

## 2. Ladder of improved existing features (IMPROVED)

| family | definition in the lab (exact grid pinned in rule_feature_lab_261127.json) | markets | label |
|---|---|---|---|
| V1 | ridge-solved offensive / defensive rating per 100 possessions with a home term, lambda {1, 3, 10, 30} | spread, total | IMPROVED |
| V2 | recency half-life {flat, 40, 20, 10} team games (exponential decay by ET date; PROXY: games converted to days at 2.1 days per team game) | spread, total | IMPROVED |
| V3 | margin handling on a net-margin ridge: winsorise {15, 20, 25}, Huber delta 10 (PROXY: online clip of the residual vs the pre-game prediction), garbage-time-filtered margin | spread | IMPROVED |
| V4 | empirical-Bayes shrink by games played, k {5, 10, 20}, toward the regressed prior-season rating | spread, total | IMPROVED |
| V5 | per-team home edge, EB k {41, 82, 164} home games | spread | IMPROVED |
| V6 | projected possessions blend {mean, harmonic, served est_possessions} times adjusted efficiencies | total | IMPROVED |
| V7 | 3P% offense / defense EB m {250, 750, 1500} attempts, FT% m {100, 300} | spread, total | IMPROVED |
| V8 | rest buckets {0, 1, 2, 3+}, 3-in-4, 4-in-6, road-trip game index | spread, total | IMPROVED (B6 charged for totals) |
| V9 | carryover retention {0.2, 0.4, 0.6} times returning-minutes share (vs fixed 0.4) | spread, total | IMPROVED |
| V10 | final-probability calibration: isotonic, beta, logit-slope on train predictions | cover (v9), over (v9.2, shrink window in holdout: flagged), moneyline (lr-v5) | IMPROVED (v9.2 shrink and ML refit charged) |

## 3. Operator-named features mapped to groups

| operator-named feature | group | label | note |
|---|---|---|---|
| four factors on offense (eFG%, TOV%, ORB%, FT rate) | N1 | NEW | |
| four factors on defense | N2 | NEW | |
| shot profile (rim / mid / three shares), rim protection (opp rim FG% allowed, block rate) | N3 | NEW | rim / mid / three from play-by-play text and coordinates (T1 parse) |
| rim deterrence, hustle stats (tracking) | - | DATA-GAP | stats.nba.com timed out; Second Spectrum / Synergy licensed (register) |
| steal rate, opponent TOV%, foul rate, FTA allowed | N4 | NEW | |
| pace and pace mismatch | N5 | NEW | |
| garbage-time-adjusted net rating, clutch / Pythagorean luck regression | N6 | NEW | in-lab garbage-time filter replaces Cleaning the Glass (paid, DATA-GAP) |
| travel distance | N7 | DATA-GAP (km) | arena coordinates refused (register); time-zone shift, consecutive road games and altitude visit kept (schedule-only) |
| time-zone shift, altitude visit, consecutive road games | N7 | NEW | team time zone from team identity (static) |
| rest advantage bins, revenge, road-trip end / first home game | N8 | NEW | |
| clinch / elimination, tank flag, post-All-Star load management | N8 | NEW (PROXY) | standings from past team_games only; league-wide ranks, no conference split (PROXY) |
| trade-deadline effects | N8 | PROXY | proxied by the All-Star break (the longest no-game gap between Feb 1 and Mar 15) |
| roster continuity (returning minutes, minutes HHI change, new-player minutes) | N9 | NEW | |
| early-season prior (prior-season rating regressed times returning share) | N10 | NEW | scored on games within 20 days of each opener |
| injuries / availability | N11 | ALREADY-TESTED | charge x3p ablation v2 and player-v10 G1 |
| referee crew tendencies | N12 | NEW, PIT_UNVERIFIED-HISTORICAL | historical officials are post-game; never carries a GO alone |
| lineup / stint RAPM, on-off | N13 | DATA-GAP (gate) | stints NOT-BUILT in T1: dropped before the pin |
| external preseason win totals | N14 | DATA-GAP | Basketball-Reference terms unreadable: dropped before the pin |
| player tracking (rim deterrence) | - | DATA-GAP | as above |

Build verdicts (built / dropped and why) are recorded in `rule_feature_lab_261127.json` and
`outputs/nba/lab_261127/library_manifest.json`.
