# NCAAF structural angles, prior seasons (quick-261127-3kq Task 3)

Status **OK**. Rule `ncaaf-structural-rule-1` sha256 `cded4f8ec9c950cd01a5479dc6db90155844d77b3ef1f16db34837bba60c5e27`. K_3 = 16 one-sided Bonferroni tests (alpha 0.05/16). Holdout read once (read_log.jsonl).

Prior seasons only (operator hard rule): every outcome comes from `join_outcomes`; the 2026 season was never graded. Current-season Polymarket quotes appear below as outcome-free counts only (no CLV, no results). **No v7.1 number in the train or validation windows is out-of-sample**, and the holdout through 2024-11-14 sits inside v7.1's selection window (affects R2).

## Verdicts (holdout, fee-netted ROI at the verdict price)

Spreads and totals: 51 cents + 1.75-cent fee = 52.75 cents all-in. C1: per-bet no-vig + 1 cent + fee. MDE = the ROI excess detectable at 80% power and alpha 0.05/16 at the realised n (bootstrap SE); the hit-rate MDE is the iid version (optimistic).

| Rule | Side | Bets | Hit % | All-in (cents) | Net ROI % | K_3 lower bound % | p one-sided | MDE ROI % | MDE hit pts | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| R1_spread_fbs_vs_fcs | underdog | 147 | 42.18 | 52.75 | -20.04 | -40.32 | 0.9992 | 18.76 | 14.72 | NO-GO |
| R1_total_fbs_vs_fcs | over | 156 | 53.85 | 52.75 | 2.08 | -18.12 | 0.3970 | 26.00 | 14.29 | NO-GO |
| R1_spread_g5_vs_g5 | underdog | 599 | 47.75 | 52.75 | -9.48 | -19.20 | 0.9962 | 12.50 | 7.29 | NO-GO |
| R1_total_g5_vs_g5 | over | 599 | 52.09 | 52.75 | -1.26 | -10.78 | 0.6580 | 12.17 | 7.29 | NO-GO |
| R1_spread_weeks_0_4 | favourite | 407 | 52.33 | 52.75 | -0.79 | -17.09 | 0.6000 | 15.77 | 8.85 | NO-GO |
| R1_total_weeks_0_4 | under | 415 | 45.78 | 52.75 | -13.21 | -21.61 | 0.9848 | 16.18 | 8.76 | NO-GO |
| R1_spread_postseason | favourite | 92 | 51.09 | 52.75 | -3.15 | -33.26 | 0.6080 | 40.68 | 18.61 | INSUFFICIENT-N |
| R1_total_postseason | under | 92 | 51.09 | 52.75 | -3.15 | -32.95 | 0.6208 | 36.27 | 18.61 | INSUFFICIENT-N |
| R1_spread_low_liquidity | underdog | 517 | 49.13 | 52.75 | -6.86 | -16.93 | 0.9510 | 14.37 | 7.85 | NO-GO |
| R1_total_low_liquidity | over | 517 | 51.84 | 52.75 | -1.73 | -14.00 | 0.6835 | 13.87 | 7.85 | NO-GO |
| R2_spread_fbs_vs_fcs | v7.1 | 89 | 55.06 | 52.75 | 4.37 | -14.81 | 0.2635 | 26.78 | 18.92 | INSUFFICIENT-N |
| R2_spread_g5_vs_g5 | v7.1 | 256 | 50.00 | 52.75 | -5.21 | -21.42 | 0.8237 | 21.11 | 11.16 | NO-GO |
| R2_spread_weeks_0_4 | v7.1 | 250 | 54.00 | 52.75 | 2.37 | -17.00 | 0.3643 | 26.46 | 11.29 | NO-GO |
| R2_spread_postseason | v7.1 | 48 | 45.83 | 52.75 | -13.11 | -54.36 | 0.7883 | 58.07 | 25.77 | INSUFFICIENT-N |
| R2_spread_low_liquidity | v7.1 | 257 | 52.14 | 52.75 | -1.15 | -19.28 | 0.5675 | 23.78 | 11.14 | NO-GO |
| C1_ml_vs_spread | ML | 65 | 63.08 | 59.41 | 6.66 | -28.70 | 0.2777 | 41.90 | 21.78 | INSUFFICIENT-N |

GO-PROVISIONAL: none. Every GO would be PROVISIONAL (every lined window was read before); segments are badly underpowered (see the MDE column), so a NO-GO here means 'no effect large enough to detect', not 'no effect'.

C1 detail: eligible 1591, triggered 65, not bettable at the price cap 0, bets 65.

## R1 sides (chosen on train + validation, before the holdout read)

| Segment | Spread side | n | Mean fav. residual (pts) | Total side | n | Mean total residual (pts) |
|---|---|---|---|---|---|---|
| fbs_vs_fcs | underdog | 895 | -0.195 | over | 785 | 0.551 |
| g5_vs_g5 | underdog | 2263 | -0.314 | over | 2272 | 0.529 |
| weeks_0_4 | favourite | 2307 | 0.051 | under | 2213 | -0.029 |
| postseason | favourite | 308 | 0.571 | under | 308 | -0.200 |
| low_liquidity | underdog | 1598 | -0.100 | over | 1611 | 0.659 |

## Maker vs taker (descriptive, no test)

Gross = buy at fair + 1 cent with no fee; net = the verdict price; maker reference = fair - 1 cent, zero fee, **fill not assured**.

| Rule | Bets | Gross ROI % (51c) | Net ROI % (52.75c) | Fee effect (ROI pts) | Maker ref ROI % (49c) |
|---|---|---|---|---|---|
| R1_spread_fbs_vs_fcs | 147 | -17.30 | -20.04 | 2.74 | -13.92 |
| R1_total_fbs_vs_fcs | 156 | 5.58 | 2.08 | 3.50 | 9.89 |
| R2_spread_fbs_vs_fcs | 89 | 7.95 | 4.37 | 3.58 | 12.36 |
| R1_spread_g5_vs_g5 | 599 | -6.38 | -9.48 | 3.10 | -2.56 |
| R1_total_g5_vs_g5 | 599 | 2.13 | -1.26 | 3.39 | 6.30 |
| R2_spread_g5_vs_g5 | 256 | -1.96 | -5.21 | 3.25 | 2.04 |
| R1_spread_weeks_0_4 | 407 | 2.62 | -0.79 | 3.40 | 6.80 |
| R1_total_weeks_0_4 | 415 | -10.23 | -13.21 | 2.98 | -6.57 |
| R2_spread_weeks_0_4 | 250 | 5.88 | 2.37 | 3.51 | 10.20 |
| R1_spread_postseason | 92 | 0.17 | -3.15 | 3.32 | 4.26 |
| R1_total_postseason | 92 | 0.17 | -3.15 | 3.32 | 4.26 |
| R2_spread_postseason | 48 | -10.13 | -13.11 | 2.98 | -6.46 |
| R1_spread_low_liquidity | 517 | -3.67 | -6.86 | 3.19 | 0.26 |
| R1_total_low_liquidity | 517 | 1.64 | -1.73 | 3.37 | 5.79 |
| R2_spread_low_liquidity | 257 | 2.24 | -1.15 | 3.39 | 6.41 |
| C1_ml_vs_spread | 65 | 9.81 | 6.66 | 3.15 | 14.88 |
| v7.1 spread |model - close| >= 3 | 742 | 1.47 | -1.89 | 3.37 | 5.62 |
| v7.1 spread |model - close| >= 7 | 161 | 2.30 | -1.09 | 3.39 | 6.48 |
| v5.2 spread |model - close| >= 3 | 978 | 1.85 | -1.53 | 3.38 | 6.01 |
| v5.2 spread |model - close| >= 7 | 377 | 0.90 | -2.45 | 3.35 | 5.02 |
| v7.1 total |model - close| >= 3 | 699 | -2.10 | -5.35 | 3.25 | 1.89 |
| v7.1 total |model - close| >= 7 | 112 | 5.04 | 1.56 | 3.48 | 9.33 |
| v5.2 total |model - close| >= 3 | 762 | 2.67 | -0.73 | 3.40 | 6.86 |
| v5.2 total |model - close| >= 7 | 171 | 5.49 | 1.99 | 3.50 | 9.80 |

Finding: of 24 rule rows with bets, 6 are positive at the taker verdict price, 17 gross at fair (no premium, no fee), and 20 at the maker reference. The median maker-minus-taker ROI gap is 7.53 points: break-even falls from 52.75% (taker) to 49% (maker). The maker number assumes a fill that is not assured and ignores adverse selection (a resting bid fills most often when the price moves against it). Polymarket's fee page (T1 register): API taker fee 0.0695 x p x (1 - p) with a 70% API taker rebate through 2026-12-31 would make the fee at 51 cents about 0.52 cents (all-in about 51.52 cents); not assumed in any verdict.

Fee curve (0.07 x p x (1 - p)):

| Price (cents) | Fee (cents) | All-in (cents) |
|---|---|---|
| 20 | 1.120 | 21.120 |
| 35 | 1.593 | 36.593 |
| 50 | 1.750 | 51.750 |
| 65 | 1.593 | 66.593 |
| 80 | 1.120 | 81.120 |

## Current season (2026) Polymarket quotes: outcome-free counts only

No verdict, no result, no CLV, no settled-status filtering. pre-start applied before any market_state filter; this is quote-time tradability, not settlement

Filter stages: {"pre_start": 149990, "pre_start_valid": 149990, "pre_start_valid_open": 149520, "rows": 173195}.

| Market | Contracts | Events | Rows | Two-sided % | Width p50 / p90 (cents) | Width <= 2c / wider | Gap median / p90 (min) | Bid trade-through filled / sides (%) |
|---|---|---|---|---|---|---|---|---|
| moneyline:full | 979 | 979 | 3551 | 99.97 | 0.5 / 1.0 | 3475 / 75 | 180.6 / 368.8 | 453 / 1958 (23.14) |
| spread:full | 22128 | 1052 | 54394 | 99.96 | 2.0 / 20.0 | 28101 / 26271 | 329.6 / 1269.0 | 3292 / 44251 (7.44) |
| spread:half | 3894 | 369 | 9986 | 99.95 | 26.0 / 93.0 | 1226 / 8755 | 360.0 / 1269.0 | 143 / 7786 (1.84) |
| spread:quarter | 6383 | 382 | 17157 | 99.95 | 43.0 / 91.0 | 1228 / 15921 | 360.0 / 1269.1 | 122 / 12766 (0.96) |
| total:full | 11195 | 1024 | 29164 | 100.00 | 1.0 / 13.0 | 17131 / 12032 | 329.6 / 1268.8 | 2607 / 22390 (11.64) |
| total:half | 2515 | 327 | 6620 | 99.97 | 32.0 / 92.0 | 913 / 5705 | 360.0 / 1269.1 | 88 / 5029 (1.75) |
| total:quarter | 4477 | 350 | 12617 | 99.87 | 50.0 / 92.0 | 654 / 11947 | 360.0 / 1269.1 | 35 / 8946 (0.39) |
| total:team | 2754 | 346 | 7329 | 99.99 | 9.0 / 85.0 | 1245 / 6083 | 360.0 / 1269.1 | 177 / 5507 (3.21) |
| total:team_half | 3256 | 351 | 8702 | 99.99 | 23.0 / 51.0 | 2261 / 6440 | 360.0 / 1269.1 | 243 / 6511 (3.73) |

Ladder coherence over 7164 event-minutes (covering pair within one market family (full game, a half, a quarter, one team's total): buy 'over' at t1 and 'under' at t2 (t1 < t2, or equal on a half point; distinct markets); counted only when both asks plus both taker fees are below 100 cents):

| Ladder | Violating pairs | Event-minutes with one | Median pair cost (cents) | Distinct pairs | Episodes | Episodes lasting 2+ observations |
|---|---|---|---|---|---|---|
| ml_vs_spread | 29 | 29 | 97.36 | 20 | 21 | 8 |
| spread | 91 | 60 | 99.60 | 69 | 70 | 14 |
| spread:half | 3 | 2 | 98.47 | 3 | 3 | 0 |
| spread:quarter | 3 | 3 | 99.85 | 3 | 3 | 0 |
| total | 12 | 12 | 99.68 | 7 | 8 | 4 |
| total:team_half | 3 | 3 | 99.59 | 3 | 3 | 0 |

## 2027 proposals (designs only; nothing is running)

**CLV forward test (the 2027 gate's primary).** Data held: Polymarket US snapshots under <root>/odds/ncaaf since 2026-09-04 (prospective executable BBO, timestamp_valid), decision-time asks in ledger payloads; DraftKings pregame capture from 2026-11-15. Point-in-time: forward only; every quote carries observed_at_utc. Design: for each 2027 first-sighting key, record the decision ask and the last pre-kickoff two-sided quote of the same market_slug (a capture at T-10 min, 5 h retention); CLV in cents with fees; pre-register a new gate id before week 0; never graded on 2026 data.

**Maker resting-order paper cohort.** Data held: the current-season trade-through counts in this card (outcome-free); no fills of our own. Point-in-time: forward only; queue position is unobservable, so fills are optimistic. Design: paper-post a bid at fair - 1 cent on each model-selected side at first sighting; mark filled only when a later snapshot's ask trades through the bid; track adverse selection (filled vs unfilled later price path) and only then any result; a 2027 paper cohort with its own rule id.

**Line-move lag against timestamped books.** Data held: none timestamped for NCAAF (ESPN/CFBD lines are untimestamped closes). Point-in-time: The Odds API historical is PIT (10-minute snapshots from 2020, 5-minute from 2022-09); paid; terms page UNVERIFIED (T1 register: pricing and docs read, terms not). Design: operator cost decision first; then capture multi-book timestamped lines alongside Polymarket snapshots in 2027 and measure the lag of Polymarket's near-line ask behind the book consensus moves.

**Polymarket resolution rules (overtime, postponement, void).** Data held: fee page read in T1; market rules text not captured. Point-in-time: rules are per market and can change; capture with a timestamp. Design: snapshot each NCAAF market's rules text once per market at first sighting (hash + text) and compare to the grading assumptions (overtime included in totals and spreads; postponed or cancelled games void) before any 2027 cohort.

## Caveats

- no v7.1 number in the train or validation windows is out-of-sample (stage 2 fit <= 2022-11-11, grid selected 2022-11-12..2024-11-14); the holdout through 2024-11-14 is inside v7.1's selection window (R2)
- CFBD values are current-revised; ESPN closes carry no timestamp; 2024 on the ESPN close is a single book
- the dispersion provider mix shifts (2016-19 aggregators, 2021-22 Bovada/William Hill, 2024-25 Bovada/DK/ESPN Bet), so the train-fixed cut selects different shares by season
- every lined window 2016-2025 has been read before
- the forward lopsided / FBS-vs-FCS pre-registration (cfb_lopsided_prereg.json) is untouched and not substituted by R1

## Prior-season audit

Outcome join: n_joined 8746, max season 2025, max kickoff 2026-01-20T00:30:00Z, current-season joins 0.

- baseline_parquet: max season kept 2025, max kickoff kept 2026-01-20T00:30:00Z
- cfbd_games_meta: max season kept 2025, max kickoff kept 2026-01-20T00:30:00Z
- cfbd_lines: max season kept 2025, max kickoff kept 2026-01-20T00:30:00Z
