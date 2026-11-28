# NCAAB focus, 2026-11-28 (quick 261127-ncaab-focus)

Written for Vincent. Research only: nothing served, promoted, configured, calibrated, ledgered or bought was changed,
and no real-money action was taken. Prices are percentages or cents; every PnL is net of the taker fee 0.07 x p x (1 - p).

## FULL COHORT: every settled game (operator 2026-11-28: "you're cherry picking, run on all settled games")

This section **supersedes** the selective comparison further down (the part below the line). That comparison used only
first-sighting rows with an archived two-sided quote, a 30 min / 6c quote filter, and days <= 11-26.

- **Model.** The research model spec is frozen at `a6335dc1bc74`; nothing was refit, retuned, added or dropped.
- **Pin.** The cohort and every rule were pinned in `addendum_fullcohort_261128.json` (sha `61511b0caacb`, commit
  a35acfeb) before the one logged read (c405208e).
- **Days.** 11-27 is now complete locally, so it is the first CLEAN day. It is one day only; every day <= 11-26 is
  PROVISIONAL.
- **Full tables:** `outputs/ncaab/focus_261127/full/full_tables.md`.
- **Per-game CSV:** `side_by_side.csv`, 4,762 rows. That is one row per settled D1 game for each market cohort, plus
  every served row that matched no settled D1 game.

### Cohort: what was scored

- **Settled games.** 1,500 completed 2026-27 games are in the local boxes through 11-27; **1,188 of them are D1 vs D1**
  (by the 2025-26 D1 set).
- **The served row.** The earliest pre-tip flat-tier served row per game and market, from any provenance (archived
  quote, indicative slate, or model opinion), with no quote filter.

| Market cohort | Served rows | On a settled D1 game | Unmatched / not D1 | Research scored (NO_CALL) | Real two-sided ask | Proxy priced |
|---|---|---|---|---|---|---|
| Spread v7 (from 11-21) | 303 | 301 | 2 / 0 | 301 (0) | 286 | 15 ESPN close |
| Spread v5/v6/v7, all rows (SENSITIVITY) | 744 | 740 | 3 / 1 | 740 (0) | 499 | 241 ESPN close |
| Total v6 | 613 | 609 | 3 / 1 | 609 (0) | 367 | 242 ESPN close |
| Moneyline v7m | 123 | 123 | 0 / 0 | 120 (3 NO_CALL_NO_PIT_SPREAD_LINE) | 121 | 2 ESPN close |

- **Coverage.** The served models had a row on only 609 of the 1,188 settled D1 games for totals, 301 for spread v7
  (from 11-21) and 123 for moneyline. Games with no served row cannot be compared.
- **Outcomes.** 10 served rows had no local final and 3 had conflicting box sources. They stay in the CSV, ungraded.
- **Sensitivity.** The spread sensitivity applies the v7 bc ridge to v5/v6 means. That is not the frozen spec; it is
  labelled as such.

### Accuracy, all days first

Served is scored on all its games. "Same games" means served and research on the games research scored. "> 0" means
the research model is better; CIs are by game day; MDE is at 80% power.

| Cohort | Window (games / days) | Served MAE, bias (all games) | Served vs research MAE (same games) | dMAE [95% CI] (MDE) | Served vs research Brier | dBrier [95% CI] | Verdict (Holm, K = 12) |
|---|---|---|---|---|---|---|---|
| Spread v7 | all (300 / 7) | 10.069, -0.76 | 10.069 vs 9.984 | +0.085 [+0.021, +0.129] (0.090) | 0.2513 vs 0.2492 | +0.0022 [-0.0061, +0.0067] | INSUFFICIENT-N (7 days; Holm p 0.09) |
| | provisional (254 / 6) | 9.890 | 9.890 vs 9.799 | +0.090 [+0.015, +0.138] | 0.2508 vs 0.2490 | +0.0018 | |
| | clean 11-27 (46 / 1) | 11.057 | 11.057 vs 11.004 | +0.053 (1 day, no CI) | 0.2542 vs 0.2501 | +0.0042 | |
| Spread all models (SENS.) | all (739 / 21) | 10.385, +0.46 | 10.385 vs 10.397 | -0.012 [-0.139, +0.079] (0.181) | 0.2588 vs 0.2494 | **+0.0094 [+0.0020, +0.0168]** | NOT-DISTINGUISHABLE (Holm p 0.09) |
| Total v6 | all (608 / 20) | 13.191, **-1.86** | 13.191 vs 13.041 | +0.150 [-0.024, +0.303] (0.269) | 0.2538 vs 0.2512 | +0.0027 [-0.0051, +0.0112] | NOT-DISTINGUISHABLE (Holm p 0.68) |
| | provisional (576 / 19) | 13.097, -1.56 | 13.097 vs 12.947 | +0.151 [-0.026, +0.318] | 0.2537 vs 0.2512 | +0.0026 | |
| | clean 11-27 (32 / 1) | 14.884, **-7.27** | 14.884 vs 14.738 | +0.146 (1 day) | 0.2561 vs 0.2517 | +0.0044 | |
| Moneyline v7m | all (123 served / 120 same / 7) | 9.734, -2.03 | 9.605 vs 9.185 (M6 point) | +0.419 [+0.044, +1.030] (1.756) | 0.2379 vs 0.2343 | +0.0036 [-0.0114, +0.0176] | INSUFFICIENT-N |
| | clean 11-27 (3 / 1) | 20.760 | 20.760 vs 16.095 | (3 games) | 0.2250 vs 0.2145 | | |

Hit rates at the line, served vs research:

| Market | Served | Research |
|---|---|---|
| Spread v7 | 50.0% | 50.7% |
| Total | 52.0% | 47.4% |
| Moneyline (winners) | 56.7% | 57.5% |

**More accurate:** the research model, by point estimate, on spread v7, total and moneyline (MAE and Brier). **None of
it is distinguishable from noise after Holm.**

- **Spread v7** is the closest call. Its MAE gain has a raw CI above 0, but it rests on 7 days, and the Holm p is 0.09.
- **Total.** The gain is about half the selective subset's: +0.15 MAE against +0.34. It is still mostly the -1.9 point
  served bias.
- **The all-models spread sensitivity** shows no MAE gain at all (-0.012).

**W3 note.** You asked for clean days in every market, so the 11-27 total accuracy is shown here. That spends 11-27 of
the addendum-4 W3 window (its research-total vs served MAE test). W3 itself was not read, and its gate (>= 700 games,
>= 12-20) is unchanged. I suggest W3 count from 11-28.

### Profitability, view B: every game-market with a real two-sided ask, all days

There is no quote filter. Asks are the latest snapshot at or before the served row's decision time; only 5 cohort rows
with a real ask had one older than 30 minutes. Flat bets are 1U.

| Market | Rule | Bets (per day) | W-L | Net U | ROI | PnL/bet | Mean/day [95% CI] | Positive days | Worst day | Max DD | Edge-scaled net |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Spread v7 | **Served, bet every game** | 285 (13.6) | 138-147 | -26.85 | -9.4% | -0.094 | -3.84 [-7.60, -0.02] | 2/7 | -12.16 | 26.85 | -10.82 |
| Spread v7 | **Research, bet every game** | 285 (13.6) | 137-148 | -23.53 | -8.3% | -0.083 | -3.36 [-5.23, -1.35] | 2/7 | -6.07 | 23.53 | -11.40 |
| Spread v7 | Control: served p - ask - fee >= 0 | 200 (9.5) | 108-92 | +1.89 | +0.9% | +0.009 | +0.27 [-2.59, +3.52] | 3/7 | -4.11 | 5.42 | +3.99 |
| Spread v7 | Research, pinned t0 | 18 (0.9) | 10-8 | +1.91 | +10.6% | +0.106 | +0.32 [-0.65, +1.58] | 3/6 | -1.00 | 1.91 | +1.22 |
| Total v6 | **Served, bet every game** | 366 (17.4) | 200-166 | **+8.78** | +2.4% | +0.024 | +0.63 [-2.18, +3.72] | 6/14 | -7.28 | 17.23 | -7.62 |
| Total v6 | **Research, bet every game** | 366 (17.4) | 178-188 | **-31.26** | -8.5% | -0.085 | -2.23 [-4.41, +0.09] | 4/14 | -7.94 | 33.26 | -17.01 |
| Total v6 | Control: served p - ask - fee >= 0 | 254 (12.1) | 137-117 | +4.62 | +1.8% | +0.018 | +0.33 [-2.11, +2.87] | 7/14 | -6.65 | 20.08 | -9.82 |
| Total v6 | Research, pinned t0 | 81 (3.9) | 44-37 | +4.57 | +5.6% | +0.056 | +0.35 [-0.47, +1.11] | 8/13 | -3.07 | 4.20 | +2.04 |
| Moneyline | **Served, bet every game** | 121 (5.8) | 66-55 | -17.96 | -14.8% | -0.148 | -2.57 [-4.00, -1.28] | 1/7 | -6.12 | 17.96 | -8.25 |
| Moneyline | **Research, bet every game** | 118 (5.6) | 59-59 | -20.90 | -17.7% | -0.177 | -2.99 [-6.21, -0.04] | 2/7 | -10.15 | 23.08 | -10.99 |
| Moneyline | Control | 86 (4.1) | 51-35 | -4.50 | -5.2% | -0.052 | -0.75 [-2.38, +0.73] | 3/6 | -3.71 | 6.91 | -1.16 |
| Moneyline | Research, pinned t0 cap 10 | 46 (2.2) | 23-23 | -5.93 | -12.9% | -0.129 | -0.99 [-2.49, +0.42] | 3/6 | -3.84 | 7.11 | -2.59 |

**Paired every-game daily PnL, research minus served** (Holm, K = 12):

| Market | Difference | Holm p | Verdict |
|---|---|---|---|
| Spread v7 | +0.48 U/day [-1.93, +3.37] | 1.0 | INSUFFICIENT-N |
| All spread (sensitivity) | +0.67 [-1.17, +2.67] | 1.0 | not distinguishable |
| **Total** | **-2.00 [-3.36, -0.68]** | **0.03** | **DISTINGUISHABLE: research worse** |
| Moneyline | -0.61 [-3.47, +1.90] | 1.0 | INSUFFICIENT-N |

**Why research loses on totals.** Asked to take a side on every total, the research model's probability is 50.3-53.8%
on every game, so it picks the over nearly every time. Those every-game total bets went 178-188 (48.6%).

**Clean day 11-27 alone** (real ask):

| Market | Served every game | Research every game | Control t0 | Research t0 |
|---|---|---|---|---|
| Spread v7 | -6.53U / 46 | -5.79U / 46 | -2.88U / 33 | -0.91U / 3 |
| Total | -4.25U / 32 | -7.94U / 32 | -2.21U / 19 | -3.07U / 5 |
| Moneyline | -3.00U / 3 | +0.27U / 3 | - | - |

Every rule lost on the first clean day except research moneyline on 3 games.

**All markets together, bet every game:**

| | Net | Positive days | Worst day |
|---|---|---|---|
| Served | -36.0U | 6 of 20 | -19.1U |
| Research | -75.7U | 3 of 20 | -15.5U |

**Rebated fee** (0.0695 x 30%), bet every game:

| Market | Served | Research |
|---|---|---|
| Spread | -20.8U | -17.2U |
| Total | +16.1U | -23.4U |
| Moneyline | -16.1U | -19.0U |

### Profitability, view C: every settled game priced (real ask, else the pinned proxy)

The proxy is the ESPN close fair + 1c at the ESPN close line. It is tip-time, so it is a hard benchmark.

| Market | Rule | Games priced (real / proxy) | Bets | Net U | ROI | Mean/day [95% CI] | Positive days | Real-ask subset |
|---|---|---|---|---|---|---|---|---|
| Spread v7 | Served, every game | 301 (286 / 15) | 300 | -26.63 | -8.9% | -3.80 [-7.23, -0.02] | 2/7 | -26.85 |
| Spread v7 | Research, every game | 301 | 300 | -21.31 | -7.1% | -3.04 [-4.78, -1.14] | 2/7 | -23.53 |
| All spread (SENS.) | Served, every game | 740 (499 / 241) | 615 | -43.45 | -7.1% | -2.90 [-5.35, -0.24] | 4/15 | -41.14 |
| All spread (SENS.) | Research, every game | 740 | 739 | -29.87 | -4.0% | -1.42 [-3.18, +0.59] | 8/21 | -27.16 |
| Total v6 | Served, every game | 609 (367 / 242) | 608 | **+5.82** | +1.0% | +0.29 [-2.11, +2.74] | 9/20 | +8.78 |
| Total v6 | Research, every game | 609 | 608 | **-62.22** | -10.2% | -3.11 [-5.55, -0.80] | 6/20 | -31.26 |
| Total v6 | Control t0 / research t0 | 609 | 431 / 134 | -1.43 / -4.14 | -0.3% / -3.1% | -0.07 / -0.21 | 10/20 / 10/20 | +4.62 / +4.57 |
| Moneyline | Served / research, every game | 123 (121 / 2) | 123 / 120 | -18.38 / -21.32 | -14.9% / -17.8% | -2.63 / -3.05 | 0/7 / 2/7 | -17.96 / -20.90 |

The research t0 rule's total edge disappears once proxy-priced games are included: +4.57U on the real-ask subset,
-4.14U on all games.

### Profitability, view A: every settled NCAAB SQLite ledger row as stored

| Tier | Price basis | Rows | W-L-P | Flat 1U net (ROI) | Ledger units staked / net | Positive days |
|---|---|---|---|---|---|---|
| Flat | **REAL executable ask** | 540 | 274-266-0 | -16.35 (-3.0%) | 807.8 / -17.96 | 40% of 10 |
| Flat | Indicative Polymarket price (not executable) | 938 | 508-428-2 | -1.16 (-0.1%) | 1,073.8 / +25.80 | 67% of 12 |
| Flat | **MODEL OPINION, no market price (not a real price)** | 1,030 | 444-586-0 | -88.35 (-8.6%) | 1,628.5 / -91.16 | 33% of 9 |
| Main | REAL executable ask | 7 | 5-2-0 | +2.79 | 12.7 / +4.58 | 1 of 2 |
| Main | **MODEL OPINION, no market price (not a real price)** | 916 | 372-544-0 | -100.74 (-11.0%) | 1,519.3 / -125.63 | 22% of 9 |

- **What the price basis means.** Model-opinion rows are "priced" at the model's own number: the price is not a market
  price, and their PnL is not real. Indicative rows use a non-executable Polymarket price. Only the 547 real-ask rows
  are executable.
- **All settled rows** (flat + main, 3,431 rows): -203.8U at the stored decimal prices; -204.4 ledger units. 30
  archived collision rows are not counted.
- **By model.** The losses concentrate in the tempo-v2/v3 moneyline rows: -61.7 flat and -66.9 main. The full
  by-model table is in `full_tables.md`.

### Every pinned rule from every stage on the full cohort

All 66 rules are listed, winners and losers alike. Scope: view B, real ask, all days, primary cohorts. K_rules = 66.

- **Sign.** 25 rules are positive, 39 negative and 2 zero. That is close to a coin flip.
- **Day-clustered 95% CI.** No rule's CI is above 0. Seven are below 0: every-game served and research on spread and
  moneyline, C4 total, M6 with the 75c cap, and price-only total.
- **Multiple comparisons.** At K = 66, Bonferroni would need p < 0.0008.
- **Not recomputed** (reasons in the addendum): the players addendum (N7/N8/V9/SC), J1 (a phase-1 data gap) and the
  ensemble RS_a1.
- **Fees.** These rows apply the 0.07 taker fee and no quote filter.

| Market | Stage | Rule | Bets | Net U flat | ROI | Mean/day [95% CI] | Edge-scaled net U |
|---|---|---|---|---|---|---|---|
| moneyline | all_stages | CONTROL_served_p_t0 | 86 | -4.50 | -5.2% | -0.75 [-2.38, +0.73] | -1.16 |
| moneyline | all_stages | served_band_ge_12 | 11 | +1.81 | +16.4% | +0.30 [-0.38, +0.98] | +4.61 |
| moneyline | daily_261127 | prior_pick_moneyline_M6_t0 | 60 | -13.39 | -22.3% | -2.23 [-5.04, +0.01] | -7.18 |
| moneyline | focus_261127 | research_every_game | 118 | -20.90 | -17.7% | -2.99 [-6.21, -0.04] | -10.99 |
| moneyline | focus_261127 | research_fixed_t0 | 60 | -13.39 | -22.3% | -2.23 [-5.04, +0.01] | -7.18 |
| moneyline | focus_261127 | research_pinned_moneyline_t0_cap10 | 46 | -5.93 | -12.9% | -0.99 [-2.49, +0.42] | -2.59 |
| moneyline | focus_261127 | served_every_game | 121 | -17.96 | -14.8% | -2.57 [-4.00, -1.28] | -8.25 |
| moneyline | inv_calibration | M6_t0_favourite_cap_75c | 56 | -13.51 | -24.1% | -2.25 [-5.07, -0.00] | -7.24 |
| spread | all_stages | CONTROL_served_p_t0 | 200 | +1.89 | +0.9% | +0.27 [-2.59, +3.52] | +3.99 |
| spread | all_stages | served_band_5_12 | 102 | +8.95 | +8.8% | +1.28 [-0.17, +2.65] | +8.66 |
| spread | challenger_261127 | S0_shift_only_t0 | 201 | -0.90 | -0.4% | -0.13 [-3.11, +3.28] | +1.70 |
| spread | challenger_261127 | bc_candidate_band_5_12 | 87 | +6.11 | +7.0% | +0.87 [-0.80, +2.90] | +7.48 |
| spread | challenger_261127 | bc_candidate_t0 | 187 | +6.29 | +3.4% | +0.90 [-1.06, +3.08] | +13.09 |
| spread | daily_261127_features | a:spread:N1 | 197 | +5.14 | +2.6% | +0.73 [-1.96, +3.94] | +8.54 |
| spread | daily_261127_features | a:spread:N10 | 210 | -9.44 | -4.5% | -1.35 [-4.34, +2.27] | -7.22 |
| spread | daily_261127_features | a:spread:N11 | 203 | -2.68 | -1.3% | -0.38 [-3.02, +2.85] | -1.19 |
| spread | daily_261127_features | a:spread:N2 | 196 | +4.57 | +2.3% | +0.65 [-2.41, +4.77] | +6.47 |
| spread | daily_261127_features | a:spread:N3 | 205 | -1.03 | -0.5% | -0.15 [-3.31, +3.82] | -1.87 |
| spread | daily_261127_features | a:spread:N4 | 207 | -1.06 | -0.5% | -0.15 [-3.29, +3.49] | -0.16 |
| spread | daily_261127_features | a:spread:N5 | 203 | -1.00 | -0.5% | -0.14 [-3.18, +3.28] | +1.02 |
| spread | daily_261127_features | a:spread:N9 | 200 | -3.59 | -1.8% | -0.51 [-3.00, +2.23] | -0.64 |
| spread | daily_261127_features | a:spread:V1 | 202 | -1.86 | -0.9% | -0.27 [-3.33, +3.27] | +0.48 |
| spread | daily_261127_features | a:spread:V2 | 201 | -1.00 | -0.5% | -0.14 [-3.20, +3.31] | +1.47 |
| spread | daily_261127_features | a:spread:V3 | 201 | -1.00 | -0.5% | -0.14 [-2.95, +3.10] | +0.95 |
| spread | daily_261127_features | a:spread:V4 | 201 | -0.90 | -0.4% | -0.13 [-3.11, +3.28] | +1.70 |
| spread | daily_261127_features | a:spread:V5 | 201 | -4.44 | -2.2% | -0.63 [-3.81, +3.02] | +0.14 |
| spread | daily_261127_features | a:spread:V7 | 188 | +5.49 | +2.9% | +0.78 [-1.62, +3.23] | +11.58 |
| spread | daily_261127_features | a:spread:V8 | 207 | -8.54 | -4.1% | -1.22 [-4.00, +2.02] | -1.55 |
| spread | focus_261127 | research_every_game | 285 | -23.53 | -8.3% | -3.36 [-5.23, -1.35] | -11.40 |
| spread | focus_261127 | research_fixed_t0 | 18 | +1.91 | +10.6% | +0.32 [-0.65, +1.58] | +1.22 |
| spread | focus_261127 | research_pinned_spread_t0 | 18 | +1.91 | +10.6% | +0.32 [-0.65, +1.58] | +1.22 |
| spread | focus_261127 | research_unshrunk_t0_SENSITIVITY | 178 | +6.13 | +3.4% | +0.88 [-1.17, +3.07] | +11.20 |
| spread | focus_261127 | served_every_game | 285 | -26.85 | -9.4% | -3.84 [-7.60, -0.02] | -10.82 |
| spread | forward_261127 | V10_t0 | 15 | -2.85 | -19.0% | -0.41 [-1.25, +0.60] | -1.80 |
| spread | inv_calibration | C4_shrink_t0 | 18 | +0.22 | +1.2% | +0.03 [-1.11, +1.34] | +0.05 |
| spread | inv_calibration | PRICE_ONLY_50pct_t0 | 22 | +0.24 | +1.1% | +0.03 [-1.28, +1.61] | +0.05 |
| spread | inv_ensemble_261127 | ANCHOR_pm_centre_k_t0 | 0 | +0.00 | -% | - | +0.00 |
| total | all_stages | CONTROL_served_p_t0 | 254 | +4.62 | +1.8% | +0.33 [-2.11, +2.87] | -9.82 |
| total | all_stages | served_band_5_12 | 154 | -16.00 | -10.4% | -1.14 [-3.59, +1.42] | -27.70 |
| total | all_stages | served_band_5_8 | 84 | +0.41 | +0.5% | +0.03 [-1.40, +1.58] | +0.53 |
| total | challenger_261127 | bc_candidate_band_5_12 | 120 | -0.43 | -0.4% | -0.03 [-1.23, +1.13] | +3.94 |
| total | challenger_261127 | bc_candidate_t0 | 241 | -4.90 | -2.0% | -0.35 [-2.19, +1.58] | -2.92 |
| total | daily_261127 | dev_pick_total_A1_t0 | 278 | +1.38 | +0.5% | +0.10 [-2.73, +3.20] | -1.30 |
| total | daily_261127 | prior_pick_total_V10_t0 | 47 | -3.80 | -8.1% | -0.35 [-1.33, +0.55] | -3.72 |
| total | daily_261127_features | a:total:N1 | 253 | +1.69 | +0.7% | +0.12 [-2.07, +2.44] | +4.08 |
| total | daily_261127_features | a:total:N10 | 256 | -3.01 | -1.2% | -0.21 [-2.42, +1.84] | -0.92 |
| total | daily_261127_features | a:total:N11 | 257 | +7.49 | +2.9% | +0.53 [-1.96, +3.06] | +1.24 |
| total | daily_261127_features | a:total:N2 | 250 | -2.45 | -1.0% | -0.17 [-2.31, +2.18] | -5.59 |
| total | daily_261127_features | a:total:N3 | 253 | -3.72 | -1.5% | -0.27 [-2.21, +1.79] | -0.60 |
| total | daily_261127_features | a:total:N4 | 253 | -1.97 | -0.8% | -0.14 [-2.20, +1.98] | -4.52 |
| total | daily_261127_features | a:total:N5 | 276 | -0.31 | -0.1% | -0.02 [-2.68, +2.82] | -1.80 |
| total | daily_261127_features | a:total:N9 | 278 | +3.07 | +1.1% | +0.22 [-2.41, +3.05] | -7.54 |
| total | daily_261127_features | a:total:V1 | 271 | -1.31 | -0.5% | -0.09 [-2.10, +2.02] | -4.09 |
| total | daily_261127_features | a:total:V2 | 277 | +0.28 | +0.1% | +0.02 [-1.83, +2.01] | +1.92 |
| total | daily_261127_features | a:total:V4 | 294 | -3.49 | -1.2% | -0.25 [-2.72, +2.36] | -1.77 |
| total | daily_261127_features | a:total:V6 | 271 | +2.45 | +0.9% | +0.18 [-1.92, +2.39] | -1.56 |
| total | daily_261127_features | a:total:V7 | 258 | -6.51 | -2.5% | -0.47 [-2.63, +1.99] | -4.81 |
| total | daily_261127_features | a:total:V8 | 269 | +6.59 | +2.4% | +0.47 [-2.11, +3.39] | +3.65 |
| total | focus_261127 | research_every_game | 366 | -31.26 | -8.5% | -2.23 [-4.41, +0.09] | -17.01 |
| total | focus_261127 | research_fixed_t0 | 81 | +4.57 | +5.6% | +0.35 [-0.47, +1.11] | +2.04 |
| total | focus_261127 | research_pinned_total_t0 | 81 | +4.57 | +5.6% | +0.35 [-0.47, +1.11] | +2.04 |
| total | focus_261127 | research_unshrunk_t0_SENSITIVITY | 241 | -4.90 | -2.0% | -0.35 [-2.19, +1.58] | -2.92 |
| total | focus_261127 | served_every_game | 366 | +8.78 | +2.4% | +0.63 [-2.18, +3.72] | -7.62 |
| total | inv_calibration | C4_shrink_t0 | 11 | -4.97 | -45.2% | -0.71 [-1.01, -0.12] | -4.18 |
| total | inv_calibration | PRICE_ONLY_50pct_t0 | 13 | -8.94 | -68.8% | -1.49 [-2.33, -0.65] | -6.41 |
| total | inv_ensemble_261127 | ANCHOR_pm_centre_k_t0 | 0 | +0.00 | -% | - | +0.00 |

### Actual buyer results, all settled fills (live and paper), by game day

**11-27 has now settled locally.** 58 of 58 non-manual settled fills grade the same against the local ESPN finals. 48
match their SQLite ledger result. 10 have ledger rows still unsettled. The one manual exit, a sold winner, is listed
apart.

| Day | Book | Cohort | Fills | Cost | W-L | Fee | PnL |
|---|---|---|---|---|---|---|---|
| 11-25 | **LIVE (real money)** | spread v7 | 16 | $111.01 | 5-10 (+1 manual exit, -$0.70) | $3.63 | **-$44.53** |
| 11-25 | **LIVE (real money)** | total v6 | 8 | $66.00 | 2-5 (+1 manual exit, -$1.10) | $1.97 | **-$28.57** |
| 11-25 | paper | moneyline v7m (legacy) | 3 | $30.00 | 2-1 | - | +$5.10 |
| 11-26 | paper | moneyline >= 12% | 2 | $20.00 | 1-1 | $0.69 | +$7.09 |
| 11-26 | paper | spread 5-12% | 6 | $44.25 | 3-3 | $1.52 | -$0.92 |
| 11-26 | paper | total 5-12% | 5 | $39.45 | 3-2 | $1.38 | -$0.84 |
| 11-27 | paper | spread 5-12% | 17 | $125.10 | **10-7** | $4.30 | **+$12.27** |
| 11-27 | paper | total 5-8% | 3 | $16.55 | 0-3 | $0.57 | -$17.12 |

- **Real money:** -$74.90 across 24 fills, all on 11-25.
- **Paper by day:**

  | Day | Paper PnL |
  |---|---|
  | 11-25 | +$5.10 |
  | 11-26 | +$5.33 |
  | 11-27 | -$4.85 |
  | **Total** | **+$5.58** |

### What changed vs the earlier selective comparison

| Metric | Selective subset (superseded) | Full cohort |
|---|---|---|
| Games scored: spread / total / moneyline | 203 / 201 / 112 | 300 / 608 / 120 (+46 / 32 / 3 clean 11-27 games) |
| Spread dMAE (research better) | +0.079 [-0.022, +0.138] | +0.085 [+0.021, +0.129] |
| Total dMAE | +0.335 [-0.040, +0.664] | +0.150 [-0.024, +0.303] |
| Moneyline dMAE (M6 point) | +0.292 | +0.419 [+0.044, +1.030] |
| dBrier: spread / total / moneyline | +0.0021 / +0.0049 / +0.0018 | +0.0022 / +0.0027 / +0.0036 |
| Research rule t0: spread | 15 bets, +2.74U | 18 bets, +1.91U |
| Research rule t0: total | 52 bets, +6.21U | 81 bets, +4.57U (real ask); -4.14U on 134 bets with the proxy-priced games |
| Research rule t0: moneyline | 36 bets, -10.35U | 60 bets, -13.39U |
| Control: spread / total / moneyline | +9.87 / -10.40 / -4.76U | +1.89 / +4.62 / -4.50U |
| Served as served, one per game: spread / total / moneyline | -11.17 / -4.87 / -14.36U | every game at the real ask: -26.85 / **+8.78** / -17.96U |
| Research, every game: spread / total / moneyline | not run | -23.53 / **-31.26** / -20.90U |
| Total: research minus served, every game | not run | **-2.00 U/day [-3.36, -0.68], Holm p 0.03** |
| Clean days | none | 11-27 (1 day) |

### Plain verdict, full cohort

| Market | More accurate (n, CI, verdict) | More profitable (n, CI, verdict) |
|---|---|---|
| Spread v7 | Research: +0.085 MAE [+0.021, +0.129] on 300 games; INSUFFICIENT-N (7 days), Holm p 0.09 | Neither. Every-game: research -23.5U vs served -26.9U, paired +0.48 U/day [-1.93, +3.37], MDE 4.2; INSUFFICIENT-N. The threshold rules (control +1.9U, research +1.9U on 18 bets) are flat |
| Total v6 | Research: +0.150 MAE [-0.024, +0.303] on 608 games; NOT-DISTINGUISHABLE | **Served.** Every-game served +8.8U vs research -31.3U, paired -2.00 U/day [-3.36, -0.68], Holm p 0.03: distinguishable, research worse. The research t0 rule (+4.6U, 81 bets) does not survive the proxy view (-4.1U) |
| Moneyline v7m | Research (M6): +0.42 MAE, +0.0036 Brier on 120 games; INSUFFICIENT-N | **Neither.** Everything loses; served every-game -18.0U, research -20.9U; control is the least bad (-4.5U) |

**Is NCAAB profitable day by day? No, on any cohort.**
- The served models lose on spread and moneyline. Totals are near zero: +8.8U on 366 real-ask bets, with 6 of 14
  days positive.
- Real money lost $74.90.
- The research model is a little more accurate on the mean, mostly by removing the totals bias. It does not turn
  that into profit; on totals it is distinguishably worse when forced to bet every game.

---

## SUPERSEDED: the earlier selective comparison (first-sighting archived-quote rows, quote filters, days <= 11-26)

## 0. (SUPERSEDED) Is NCAAB profitable day by day so far?

**No.** None of the three views below is profitable day by day.

1. **Real money.**
   - All 24 live fills were on the 2026-11-25 game day. Cost was $177.01, and the result was **-$74.90, or -42%**,
     fees included.
   - None of the rows below was a real-money fill after the cohorts went LIVE OFF on 11-26.
2. **Served as served.** All markets together, 1U flat, one bet per game and market:
   - Total: **-30.4U on 519 bets** over 12 game days.
   - 4 of 12 days positive (33%, CI 8-58%).
   - Worst day -23.7U (11-25).
3. **The research model.** Same rule as served, all markets:
   - Total: -1.4U on 103 bets.
   - 5 of 11 bet days positive (45%, CI 18-73%).
   - Worst day -3.6U.
   - It loses less because it bets about a fifth as often. It does not win.

**No clean day exists yet.** The Eastern clock was 23:55 on 11-27 when this ran, and there is no local 11-27 box
directory. So `daily_report.py` correctly refuses 11-27, and **everything below is PROVISIONAL**: every game day up to
11-26 was read by earlier phases.

**Actual buyer results by Eastern game day.** Fees come from the ledgers' own net PnL. Manual exits are listed apart.

| Game day | Book | Cohort | Fills | Cost | Avg price | W-L (open) | Fee | Model PnL | Manual exits (PnL) |
|---|---|---|---|---|---|---|---|---|---|
| 11-25 | **LIVE (real money)** | spread v7 (saved edge 5-12%) | 16 | $111.01 | 50.1c | 5-10 | $3.63 | **-$44.53** | 1 (-$0.70) |
| 11-25 | **LIVE (real money)** | total v6 (5-12% at the time) | 8 | $66.00 | 49.5c | 2-5 | $1.97 | **-$28.57** | 1 (-$1.10) |
| 11-25 | paper | moneyline v7m (legacy whitelist) | 3 | $30.00 | 53.2c | 2-1 | n/a | +$5.10 | 0 |
| 11-26 | paper | moneyline v7m >= 12% | 2 | $20.00 | 46.6c | 1-1 | $0.69 | +$7.09 | 0 |
| 11-26 | paper | spread v7 5-12% (paper twin) | 6 | $44.25 | 51.1c | 3-3 | $1.52 | -$0.92 | 0 |
| 11-26 | paper | total v6 5-12% (paper twin) | 5 | $39.45 | 50.1c | 3-2 | $1.38 | -$0.84 | 0 |
| 11-27 | paper | spread v7 5-12% | 17 | $125.10 | 50.8c | 10-6 (1 open) | $4.07 | +$19.51 | 0 |
| 11-27 | paper | total v6 5-8% | 3 | $16.55 | 51.2c | 0-3 | $0.57 | -$17.12 | 0 |

- **Paper by day:** +$5.10 (11-25), +$5.33 (11-26), +$2.39 (11-27, one fill open).
- **Real money:** -$74.90, all on 11-25.
- **Reconciliation:**
  - 45 settled buyer fills match their SQLite ledger result.
  - 12 buyer fills have ledger rows that are still unsettled; they are mostly 11-27 games.
  - Every settled, non-manual fill with a local final (38 of 38) grades the same against the local ESPN box score.
  - The 19 fills on 11-27 cannot be checked locally yet.
- **One manual exit was a winner.** Pick 630c191a was sold manually for -$0.70; its ledger row settled as a win.
- **The 11-27 paper results are the buyer's own settlement**, not yet verifiable locally.
- **The "flat v7/v6 tier"** is the served-as-served row in every table below.

## 1. (SUPERSEDED by the full cohort above) Side by side on the selective subset

**What the research model is.** One `predict(game_row, decision_time)` (`scripts/ncaab_research/focus_261127/model.py`),
with spec sha `a6335dc1bc74`, committed in e5a48aa2 before any 2026-27 outcome was read:

- **Total:** served v6 + the bc ridge (N1, N3, N5). The ridge intercept is the frozen -1.79 shift.
- **Spread:** served v7 + the bc ridge (V7, N1).
- **Probabilities at the line:** the heteroscedastic line-anchored SD form. On prior-season validation it beat every SD
  centred on the model mean (section 3, defect 2).
- **Moneyline:** M6, the served margin blended with the point-in-time spread line, with a heteroscedastic SD.

**Accuracy** on identical called games with a final. "> 0" means the research model is better; CIs are by game date.

| Market | Games / dates | Served MAE, bias | Research MAE, bias | dMAE [95% CI] | Served Brier / hit | Research Brier / hit | dBrier [95% CI] | Verdict (Holm, K = 9) |
|---|---|---|---|---|---|---|---|---|
| Spread (v7 from 11-21) | 203 / 5 | 9.645, -0.86 | 9.566, -0.74 | +0.079 [-0.022, +0.138] | 0.2511 / 50.7% | 0.2490 / 50.2% | +0.0021 [-0.0119, +0.0092] | INSUFFICIENT-N (< 10 dates) |
| Total (v6) | 201 / 12 | 12.674, **-1.97** | 12.339, -0.06 | **+0.335** [-0.040, +0.664] | 0.2570 / 51.7% | 0.2521 / 44.8% | +0.0049 [-0.0080, +0.0138] | NOT-DISTINGUISHABLE (Holm p 0.70) |
| Total, test days only | 141 / 5 | 13.550, -1.73 | 13.088, +0.12 | +0.462 [+0.092, +0.781] | 0.2581 | 0.2522 | +0.0059 | (inside the family above) |
| Moneyline (v7m) | 112 / 5 | margin 9.251 | M6 point 8.958 | +0.292 [-0.091, +0.614] | 0.2368 / 56.2% | 0.2350 / 57.1% | +0.0018 [-0.0141, +0.0160] | INSUFFICIENT-N |

**More accurate.**

- **Total:** the research model, by about 0.3 points of MAE. Almost all of that is removing served v6's -2.0 point bias.
  The CI touches zero and it does not survive Holm.
- **Spread and moneyline:** the research model by point estimate, but only 5 dates, so this is noise.

**Profitability:** same games, 1U flat, the rule p - ask - fee >= 0, one bet per game and market. Edge-scaled is the
ledger chain plus buyer caps.

| Market | Rule | Bets | W-L | Net U flat | ROI | Mean/day [95% CI] | Positive days | Worst day | Max DD | Edge-scaled staked / net U |
|---|---|---|---|---|---|---|---|---|---|---|
| Spread | Served as served (one per game-market) | 203 | 103-100 | -11.17 | -5.5% | -2.23 [-9.06, +3.23] | 3/5 | -15.34 | 19.07 | 223.4 / +1.26 |
| Spread | Control (served p, same rule) | 131 | 75-56 | **+9.87** | +7.5% | +1.97 [-1.77, +5.72] | 3/5 | -3.04 | 3.19 | 177.1 / +16.66 |
| Spread | **Research** | 15 | 9-6 | +2.74 | +18.3% | +0.69 [-1.00, +2.37] | 2/4 | -1.00 | 1.00 | 9.4 / +1.74 |
| Total | Served as served | 201 | 104-97 | -4.87 | -2.4% | -0.41 [-3.08, +2.52] | 4/12 | -6.77 | 14.91 | 204.4 / -16.60 |
| Total | Control | 144 | 70-74 | -10.40 | -7.2% | -0.87 [-3.15, +1.54] | 5/12 | -6.07 | 16.35 | 168.9 / -17.73 |
| Total | **Research** | 52 | 30-22 | **+6.21** | +11.9% | +0.56 [-0.48, +1.48] | 7/11 | -3.00 | 3.00 | 33.8 / +3.92 |
| Total, test days | **Research** | 29 | 17-12 | +3.93 | +13.6% | +0.79 [-0.38, +2.01] | 3/5 | -1.14 | 1.14 | 19.2 / +2.83 |
| Moneyline | Served as served | 115 | 64-51 | -14.36 | -12.5% | -2.87 [-4.61, -1.45] | 0/5 | -6.12 | 14.36 | 79.7 / -6.70 |
| Moneyline | Control | 85 | 50-35 | -4.76 | -5.6% | -0.95 [-2.60, +0.70] | 2/5 | -3.20 | 6.62 | 96.6 / +0.24 |
| Moneyline | **Research (M6)** | 36 | 17-19 | **-10.35** | -28.8% | -2.07 [-3.89, -0.17] | 1/5 | -5.35 | 10.35 | 22.1 / -6.39 |

**Paired daily difference, research minus control (flat):**

| Market | Difference | p | MDE |
|---|---|---|---|
| Spread | -1.43 U/day [-6.09, +3.10] | 0.60 | 7.4 |
| Total | +1.38 [-0.47, +3.33] | 0.14 | 2.8 |
| Moneyline | -1.12 [-4.28, +0.80] | 0.55 | 4.3 |

Every point estimate is below its MDE (80% power, two-sided 5%). None is distinguishable from noise.

**Most profitable, per market.**

- **Spread:** the control, the served probability under the fee hurdle. One bet per game and market, rather than the
  served cohort logic, is what turns -11U into +10U. Paired against served, that is +4.21 U/day [+1.67, +8.52] on
  5 days, but it is PROVISIONAL: the same days were read when this rule was first found.
- **Total:** the research model (+6.2U, 7 of 11 bet days positive), but read this with care:
  - **All 52 bets are overs**, at an average over ask of 49.6c. They went 30-22 while overs as a whole hit 44.8%.
  - **The bets come from price, not game-level signal.** The research P(over) sits between 50.3% and 53.8% on every
    game (SD 0.008), so the rule is effectively "bet the over when its ask is about 50c or less".
  - **The same `t0` rule lost on the prior-season holdout:** -99.4U on 2,452 bets at the 51c proxy, because the
    line-anchored intercept drifts.
  - **It was chosen on the development days inside this window.** On test days alone it is +3.9U on 29 bets, with a
    CI crossing 0.
- **Moneyline:** nothing makes money. The research M6 loses most.

**Rebated-fee sensitivity** (API taker 0.0695 x 30%):

- Research spread rises to +10.2U on 62 bets.
- Research total falls to -3.8U on 112 bets.
- Moneyline stays near -30%.
- The fee choice moves the verdict, so none of this is robust.

**Daily series, all markets together** (1U flat):

| Day | Served as served | Control | Research (bets) |
|---|---|---|---|
| 11-10 (dev) | +2.7 | +2.7 | +1.8 (2) |
| 11-11 (dev) | -6.1 | -6.1 | -3.0 (3) |
| 11-14 (dev) | +1.8 | +1.8 | +0.9 (1) |
| 11-15 (dev) | -2.0 | -2.0 | 0.0 (0) |
| 11-17 (dev) | -0.7 | +0.4 | +1.7 (8) |
| 11-18 (dev) | +5.2 | +3.6 | +1.9 (4) |
| 11-20 (dev) | -2.1 | -2.1 | -1.1 (5) |
| 11-22 | +14.5 | +17.5 | -3.6 (14) |
| 11-23 | -7.1 | -8.9 | +2.9 (10) |
| 11-24 | -12.5 | -5.7 | 0.0 (25) |
| 11-25 | -23.7 | -11.1 | -0.3 (23) |
| 11-26 | -0.3 | +4.5 | -2.7 (8) |
| **Total** | **-30.4** | **-5.3** | **-1.4** |

Mean per day, with positive days:

- Served: -2.53 [-7.87, +2.43]; 33% of days positive.
- Control: -0.44 [-4.30, +3.79]; 50%.
- Research: -0.13 [-1.40, +1.15]; 45% of bet days.

The edge-scaled versions are -22.0U, -0.8U and -0.7U. Their buyer caps are applied per market here, not shared across
markets.

Per-market series, the per-window tables, every probability source and the calibration bins are in
`outputs/ncaab/focus_261127/doc_tables.md`. (The selective-subset per-game CSV has been replaced by the full-cohort `side_by_side.csv`.) It had one row per game and market (522 rows), with both
predictions, both asks, the outcome and both rules' flat PnL.

## 2. Honest verdict

- **Profitable every day: no.** No served rule, cohort or research rule has a positive-day rate whose CI excludes 50%.
- **Low volume means low variance, not edge.** The research model's best property is that it rarely bets: about 4-5
  spread and total bets a day against served's 17-41.
  - On spread and total that cuts daily variance about two- to fourfold: daily SD 1.7-2.0U against 4.3-8.1U.
  - Not on moneyline: research 2.46U against served 1.99U.
  - All markets together, the worst day is -3.6U against -23.7U.
  - That is what "smoother days" looks like here. It is not evidence of edge.
- **Days needed to detect +1U/day** (two-sided 5%, 80% power, at the observed daily SD):

  | Rule | Days for +1U/day | Days for +0.25U/day |
  |---|---|---|
  | Research total | 24 | 378 |
  | Research spread | 31 | 492 |
  | Control spread | 184 | - |
  | Served spread | 515 | - |

  Only the low-volume research rules can resolve a +1U/day edge this season, and their observed means are +0.6 and
  +0.7U/day.
- **The real-money day was the worst day.** -$74.90 on 11-25 matches served's own -23.7U, its worst day. Both bands that
  traded live (spread 5-12%, total 5-12%) were set in view of part of these days.

## 3. Defects: fixed, checked or found

1. **No-ask bets graded as W/L with 0 PnL.**
   - **Fixed structurally:** `model.apply_rule` needs a finite ask on the chosen side, and served-as-served (fixed)
     needs a finite stored ask. A test pins it.
   - **Checked:** 0 such rows exist among NCAAB served keys (`legacy_no_ask_graded_rows = 0`), so the fix changes no
     NCAAB number.
2. **"V10 over-shrink": the evidence says this is calibration, not a defect.** I fitted three SDs centred on the
   research mean (the served scale, one sigma, and a heteroscedastic sigma on |line|, early28, neutral and log days).
   On prior-season validation (8,091 games, ESPN close as the line) they reach:

   | Market | Centred SDs: log-loss | Calibration slope | Coin flip (ln 2) |
   |---|---|---|---|
   | Spread | 0.7050-0.7068 | 0.04-0.05 | 0.6931 |
   | Total | 0.7054-0.7079 | 0.001-0.009 | 0.6931 |

   - **Coin flip beats them.** The research mean's distance from the line carries almost no information about the
     cover or the over.
   - **What won.** Among the research-mean forms (K_sd = 4 per market), the line-anchored heteroscedastic one won:
     N(L + c + w(mu - L), s(covariates)), with validation log-loss 0.6934 (spread) and 0.6945 (total). It is what the
     model now uses.
   - **V10 itself was marginally better** on the same validation (0.6933 and 0.6935). V10 was a reference, not a K
     member, because it uses no research mean. So the V10 shrink is, if anything, the best-calibrated thing on the
     shelf.
   - **Its probabilities are close to 50%,** with an SD of 0.014 and 0.009. That is why it bets 15 spread and 52 total
     games, not 115-125.
   - **The unshrunk version is kept as a labelled sensitivity** (`research_unshrunk`): spread +7.5U on 115 bets, total
     -4.9U on 125 bets.
   - **Bottom line.** A model that bets more needs real skill against the line, and nothing here has shown it. That
     conflicts with the request to "fix" V10, and the evidence decides it.
3. **CRLF/LF sha mismatches.**
   - Every pin (`model_spec_261127.json`, `rule_pin_261127.json`) is hashed on canonical JSON content and written LF.
   - A test proves that a CRLF copy hashes the same.
   - Git's autocrlf still rewrites the working copy, but the content hash is immune.
4. **Plumbing that differed across stages.**
   - **One path.** One frame builder (`frame.build`) and one predict path serve the gate, the read, the logger and the
     daily report.
   - **Gate** (`gate.json`):
     - It reproduces the frozen daily inputs with max |diff| 0.0 on asks, served p, bc mean, V10, A1 and M6, across
       407 + 115 decision points.
     - It reproduces the legacy served-as-served totals exactly: 228 / -14.23U spread, 203 / -6.87U total,
       115 / -14.36U moneyline.
   - **Dry runs.** The daily report's dry run on 11-20 and 11-24 reproduces the read and the earlier scoreboard: dev
     pick -2.10U / -1.57U on 6 bets.
5. **Early season.**
   - Every 2026-27 game so far is early: under 28 days since the 11-02 opener.
   - The research SD and M6 carry the early28 and log-days terms.
   - The extended carry-over grid is **not** stacked. Its validated gain was against served alone, not against served
     plus bc. It is a ratings rebuild, and its predecessor read 0.21 MAE worse on 2026-27.
6. **One bet per game and market.**
   - Served as served now has a deduped version: spread 228 → 203 rows, -14.23U → -11.17U.
   - Every rule bets the earliest first-sighting decision point.
7. **Stale and wide quotes.**
   - The filters were fixed a priori, not tuned: quote age <= 30 minutes (the NCAAB freshness window) and overround
     <= 6c.
   - Of 407 spread/total decision points, 0 were stale, 43 were wide and 5 were one-sided.
   - That is why the control spread here is 131 / +9.87U against the earlier docs' 141 / +8.81U.
8. **Found: a PIT leak in phase-1 V4 columns.**
   - Built with box history through 11-26, the V4 early-season carry-over columns of the 11-10 decision points moved
     by up to 0.215 against a build cut at 11-10.
   - The research model does not use V4: its ridge columns did not move on any day.
   - The frame now cuts history at each decision day.
   - Earlier reads that used V4 on 11-10 points carry the leak, but that is 5 of 407 points.
9. **Found: a reporting bug.** The rebated-fee table reuses the 0.07 fee for the two served-as-served rows
   (`compare.served_bets` takes no fee argument). Those two rows are not a rebated-fee result.
10. **Found: null caveat.**
    - Under the line-centred null, the research moneyline rule shows +0.08U/day, because M6 is line-based and the null
      is too.
    - Overall, 3.8% of rule-seeds passed (stop line 10%).

## 4. The forward engine (what to run each day)

All of it is standalone and read-only: not in `cli/daily.py`, not scheduled.

```
# 1. Before tips, once or more per game day (after the daily forecast run has written the day's NCAAB rows):
.venv\Scripts\python scripts\ncaab_research\focus_261127\shadow_logger.py

# 2. After the next morning's ingest, score every complete day after 11-26 and rebuild the cumulative table:
.venv\Scripts\python scripts\ncaab_research\focus_261127\daily_report.py
.venv\Scripts\python scripts\ncaab_research\focus_261127\daily_report.py --through 2026-12-20

# 3. Real buyer results (live + paper ledgers, by game day):
.venv\Scripts\python scripts\ncaab_research\focus_261127\buyer_results.py
```

**`shadow_logger.py`**

- **Decision time first.** It captures the decision time T, then reads only rows created at or before T, snapshots
  observed at or before T, and boxes from Eastern days before T's day.
- **What it logs.** For every pre-tip spread v7, total v6 and moneyline v7m game it appends one row per (event, market)
  to `outputs/ncaab/focus_261127/shadow_log.jsonl`:
  - research mean, SD and P at the line;
  - the served row;
  - the candidates: A1 shift, V10, M6, Polymarket centre + k and unshrunk;
  - the real two-sided ask, with its snapshot time and age;
  - every source's bet under the fixed and pinned rules, with ledger units.
- **Rules.**
  - Append-only.
  - The first row per (event, market) wins.
  - No row is written once its game has started.
  - Missing identity, features, quote or line becomes a NO_CALL, still logged.
- **Replay.** `--replay-at <UTC>` is a dry-run PIT replay. At 11-26 22:00Z it logged 23 rows, all called.
- **When to run it.** Run it after each daily forecast run on a game day, the last time 1-2 hours before the late
  tips. First-row-wins makes re-runs safe: keys already logged are skipped, and keys served later get picked up. A
  single early run would miss later-served keys, and it locks in early quotes for the keys it does log.

**`daily_report.py`**

- **What it writes.** It appends per (day, section, rule, sizing) to `daily_report.jsonl` and rewrites `daily_report.md`
  with mean and median per day, positive days with CI, worst day, max DD, a running Holm-free forward z, and
  cumulative accuracy. Its sections are:
  - research vs served;
  - shadow-log bets;
  - the daily_261127 pinned rules and cohort bands;
  - actual buyer fills.
- **Refusals.** It refuses:
  - days up to 11-26;
  - days not yet over;
  - days with no local box directory;
  - incomplete days.
- **W3 collision.** The research total accuracy on clean days is **withheld** until the addendum-4 W3 gate (>= 700
  games, not before 2026-12-20). The research total is that pinned W3 candidate, and reporting it daily would spend the
  one read. Your brief asked for daily accuracy; this is the one place I did not follow it.

## 5. NCAAB next ideas, ranked (expected information on accuracy and on daily profit, and cost)

| # | Idea | Information gain | Cost | Decidable when |
|---|---|---|---|---|
| 1 | **Run the shadow logger every game day** (more settled games, logged before tip) | High: it is the only clean forward evidence, and it feeds every read below | ~1 min per run, manual | Continuous |
| 2 | **W3: total accuracy, research vs served** (pinned, one read) | High for accuracy. The total bias fix is the one real accuracy gain (+0.3 MAE provisional) | None | >= 700 clean total games and not before **2026-12-20**. At ~31 total games a day from 11-27 that is about 12-20; check `w3_coverage` |
| 3 | **Maker experiment step 0 (paper poller)**, applied to NCAAB. NCAAB quotes refresh about 7 times per contract in 117 min (~17 min), and decision quotes were 10-14 min old | High for profit. The taker cost (2-3c overround + 1.75c fee) is about the edge being chased; the control spread's +7.5% ROI is within it | Moderate: read-only poller, no orders. Step 1 (tiny live) only with your approval | ~2 weeks of keys (>= 30% fill rate and mark-out drift < 1c, per the NCAAF proposal) |
| 4 | **Control spread rule forward** (served p, one bet per game-market, fee hurdle) | Medium for profit: the only rule positive on spread, but found on these days | None (already scored daily) | +1U/day needs ~184 days; only a large effect resolves this season |
| 5 | **Per-market sizing and exposure rules** (max bets/day, per-day exposure cap, one bet per game across markets) | Low-medium: smooths days, never flips a sign (daily-profit doc section 6) | Low | Descriptive any time |
| 6 | **5-12% edge band refit forward** | Low: the bands were set in view of these days; paper spread 5-12% was +$19.51 on 11-27 by its own settlement | None | ~70 days for +1U/day at SD 3.0 |
| 7 | **Early-season handling** | Low-medium: the early28 flag flips off on 11-30. Watch whether the SD and calibration change | Low | ~10 days after 11-30 |
| 8 | **Line-implied moneyline as a shadow** | Low: M6 is already line-blended and lost -28.8%. The one-sided moneyline ask also blocks a two-sided implied centre. ESPN moneyline close-fair is the benchmark to beat, but it is tip-time only | Low | 10 dates (~12-07) |
| 9 | **Data not held** (CBBD key: roster and experience N13, AP poll N15; dated injuries; referees; coaches) | Low: no feature so far moved spread MAE by more than +0.06. Player availability was small and behind the market | High: new PIT sources, fetches, validation | Weeks of build first |

**Spread confirmatory reads** need >= 10 dates. Spread v7 has 5 provisional dates, so the first clean 10-date read is
about 12-06 to 12-07 if games run daily.

## Provenance

- **Code** in `scripts/ncaab_research/focus_261127/`:
  - `model.py`: fit, spec, `predict` / `pit_check` / `predict_frame`;
  - `frame.py`;
  - `gate.py`;
  - `compare.py`: dev, pin-rule, plumbing, read;
  - `report.py`;
  - `shadow_logger.py`;
  - `daily_report.py`;
  - `buyer_results.py`;
  - `focus_common.py`.
  Earlier phase modules are imported unchanged.
- **Pins:**
  - model spec `a6335dc1bc74`, in e5a48aa2;
  - rule pin `dddca08e403e`, in 49a9fc96;
  - plumbing, in 760b1d6f;
  - **one logged read** at 2026-11-28 (`outputs/ncaab/focus_261127/read_log.jsonl`), in d3db0142;
    the commit message says 516 decision points, but the correct count is 522 (204 spread, 203 total,
    115 moneyline);
  - logger, report and tests, in 1498794e.
- **Rule K.** K_rule = 24 (spread 6, total 6, moneyline 12). Totals were chosen on the 7 development days and pinned
  `t0|all|capnone`; the same rule at the prior proxy lost on holdout (-0.54U/day, -99.4U on 2,452 bets). Spread was
  pinned `t0|all|capnone` on the prior proxy: +0.11U/day on validation, -0.01 on holdout.
  Moneyline was pinned `t0|all|cap10`: +1.01U/day on validation, -0.27 on holdout.
- **Family.** K = 9 (3 markets x MAE, Brier, PnL vs control), Holm. No member is distinguishable from noise.
- **Full-cohort pin and read:** `fullcohort.py` + `fullreport.py`, addendum `61511b0caacb` (a35acfeb), one logged read in
  c405208e (`outputs/ncaab/focus_261127/full/read_log.jsonl`).
- **Tests:** `tests/research/test_ncaab_focus_261127.py`, 26 passing (including cohort completeness) (`pytest <file> -o addopts='' -q`).
  - They include a mutation proof for the one-read guard and a revert proof for the post-tip refusal. Ruff is clean.
  - Run research test files one at a time. The NBA, NCAAF and NCAAB daily test files already collide on the bare module
    names `forward` and `daily` when collected together, and this file imports the NCAAB `daily`. It passes together
    with the NCAAB daily file (91 passed).
- **Rehearsal.** I rehearsed tomorrow's run end to end on 11-26, writing to the scratchpad only:
  - The logger at 22:00Z logged 23 rows; a re-run added 0.
  - `daily_report.score_day`, `append` (idempotent), `cumulative` and `render` all ran.
  - The box-file identity path that clean days use reproduced the gate frame for all 52 points of 11-26
    (`mu_r` / `p_r` max diff below 1e-13).
  - 11-26 itself is refused without `--allow-partial`: 2 rows have no local final.
- **Untouched:** `outputs/ncaab/research_261120/read_log.jsonl`, the phase-1 scripts and every earlier addendum.
- **Commit trailer.** Commits carry the `Claude Sonnet 5.5` trailer, as the brief asked. The model that ran this was
  Claude Opus 5.5.
