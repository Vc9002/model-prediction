# NBA daily profit and accuracy rerun, 2026-27 settled games (quick-261127-daily-nba)

**Research only.** Nothing served, promoted, configured, calibrated or written to a ledger or the buyer state.
Rule `nba-daily-profit-rule-1` sha256 `63aff747b433` (commit 2ca7b29e), amendment-1 `4fcad63b2648` (74be6744),
development selection committed in 74be6744 before the one logged test-day read (`outputs/nba/daily_261127/read_log.jsonl`,
2026-11-28T03:38Z, commit c4ac1399). **Everything here is PROVISIONAL**: earlier phases already read every one of
these games, and the docs I read before pinning report full-window results for several of these rules.

- **Games:** 129 v9 spread, 129 served-total (v9 to 11-23, v9.2 from 11-24), 96 lr-v5 moneyline and 34 anchor-v10
  games, 2026-11-08 to 11-25 (18 ET game days).
- **Split:** development days 11-08 to 11-18 (11 days) and test days 11-19 to 11-25 (7 days).
- **Unit:** one decision per game and market, the first sighting, at the real ask recovered from the snapshot.
  anchor-v10 is counted once per game and market.
- **Fee:** 0.07 × p × (1 − p) per share. A win pays (1 − cost) / cost on a 1 U all-in stake.

## 1. Accuracy: served vs best candidate

Lower error is better. Values are all 18 days, with the 7 test days in brackets. "Gain vs served" is the per-game
error reduction against the served model, with a 95% interval bootstrapped by day.

| Market | Model | Error (MAE, points) | Brier (cover / over / win) | Gain vs served, all days | Gain vs served, test days |
|---|---|---|---|---|---|
| Spread (129) | **Served v9** | 11.25 (8.85) | 0.2614 (0.2497) | | |
| | The line itself | 10.59 (8.59) | n/a | +0.66 [+0.15, +1.21] | +0.26 [−0.32, +0.90] |
| | Line baseline A (margin = −0.06 + 0.963 × line) | 10.57 (8.58) | 0.2494 (0.2499) | +0.68 [+0.18, +1.22] | +0.27 [−0.24, +0.83] |
| | Best line + feature: b\|spread\|N3 (shot profile) | 10.54 (8.62) | 0.2482 (0.2506) | +0.71 [+0.15, +1.32] | +0.23 [−0.37, +0.93] |
| | Best own-rating model: a\|spread\|N6 (garbage-time net, clutch / close-game luck) | 10.66 (7.89) | 0.2473 (0.2284) | +0.59 [+0.07, +1.12] | +0.96 [+0.29, +1.49] |
| Total (129) | **Served v9 / v9.2** | 15.32 (17.93) | 0.2489 (0.2597) | | |
| | The line itself | 14.85 (16.98) | n/a | +0.47 [−0.03, +0.97] | +0.96 [+0.18, +1.75] |
| | Bias shift (+2.48 v9, +0.77 v9.2) | 15.15 (18.13) | 0.2508 (0.2664) | +0.17 [−0.14, +0.46] | −0.20 [−0.79, +0.37] |
| | Best line + feature: b\|total\|V7 (3P% / FT% luck regression) | 14.71 (16.91) | 0.2470 (0.2491) | +0.61 [+0.14, +1.09] | +1.03 [+0.16, +1.92] |
| Moneyline (96) | **Served lr-v5** | n/a | 0.2222 (0.2053); winners 62.5% (64.6%) | | |
| | Line-implied (from the spread line, PIT) | n/a | 0.2231 (0.2090); 67.4% (70.2%) | Brier +0.0010 [−0.011, +0.013] | |
| | Average of lr-v5 and line-implied | n/a | 0.2225 (0.2078); 66.3% (68.1%) | Brier +0.0015 [−0.005, +0.007] | |

- **No accuracy gain survives Holm.** There are 173 accuracy tests: every candidate vs served, on MAE and on Brier.
  The smallest Holm-adjusted p is 0.65 over all days and 0.22 over test days.
- **The pattern is the one phase 1 found:** v9 and the served totals are less accurate than the betting line.
  - Anything that starts from the line beats v9 by about 0.66 points per game.
  - No line + feature correction beats the line by more than 0.05 points (MAE minus line: −0.05 to +0.19).
- **Totals drifted within the season.** Served-total bias (actual minus predicted) was +3.75 on development days and
  −2.80 on test days. The prior-season bias shift therefore helped on development days and hurt on test days.
- **Moneyline.** lr-v5's probabilities rank outcomes about as well as the line-implied probability, and neither is
  better on Brier.

## 2. Daily PnL: served as served vs pinned rules, development vs test days

**What was pinned on development days** (criterion: flat units per development slate day; eligibility: at least
5 active days and 15 bets; K = 165):

| Pin | Rule |
|---|---|
| **P-best = P-moneyline** | Moneyline, probability = average of lr-v5 and the line-implied probability; bet the side with net edge ≥ 0 |
| P-spread | Spread, phase-1 feature model a\|spread\|N7 (schedule: time-zone shift, road-trip length, altitude) fit on ≤ 2022-23; net edge ≥ 0 |
| P-total | Total, served total with the frozen bias shift; net edge ≥ 0 |
| P-portfolio | P-spread + P-total + P-moneyline |
| P-risk | P-best capped at 4 bets a day (largest net edge first) |
| A1 / A2 | anchor-v10, a priori: it has no development day, because it starts 11-21 |
| Walk-forward | Each day uses the best grid rule from all earlier days |

**1 U flat** (net of fee; mean-day intervals bootstrapped by day; positive-day share counted over active days):

| Rule | Dev: bets, units, ROI | Dev: mean day [95%] | **Test: bets, units, ROI** | **Test: mean day [95%]** | Test: positive days [95%] | Test: worst day / max drawdown |
|---|---|---|---|---|---|---|
| Served, all markets, one per game | 211, −19.73, −9.3% | −1.79 [−3.54, −0.09] | 143, −12.37, −8.6% | −1.77 [−3.80, +0.04] | 29% [0, 57] | −5.65 / 13.98 |
| Served v9 spread, all keys | 103, −8.03, −7.8% | −0.73 [−1.58, +0.03] | 53, −1.62, −3.1% | −0.23 [−1.21, +0.82] | 43% [14, 86] | −2.26 / 3.33 |
| Served v9 spread, one per game | 82, −9.89, −12.1% | −0.90 [−2.20, +0.44] | 47, +0.69, +1.5% | +0.10 [−0.98, +1.25] | 57% [14, 86] | −2.13 / 2.33 |
| Served total, one per game | 81, −2.94, −3.6% | −0.27 [−1.79, +1.19] | 48, −8.45, −17.6% | −1.21 [−3.41, +0.86] | 43% [14, 86] | −5.07 / 11.56 |
| Served lr-v5 moneyline | 48, −6.89, −14.4% | −1.15 [−3.04, +0.91] | 48, −4.61, −9.6% | −0.66 [−1.57, +0.15] | 29% [0, 57] | −2.67 / 5.28 |
| **P-best (moneyline average)** | 33, +10.74, +32.5% | +1.79 [−1.71, +4.72] | **28, +8.17, +29.2%** | **+1.17 [−0.66, +2.64]** | **71% [43, 100]** | −3.45 / 4.45 |
| P-spread (a\|spread\|N7) | 72, +6.47, +9.0% | +0.59 [−0.15, +1.23] | 38, +6.15, +16.2% | +0.88 [−0.46, +2.37] | 57% [14, 86] | −2.00 / 2.53 |
| P-total (bias shift) | 52, +8.69, +16.7% | +0.97 [−0.79, +2.51] | 20, −6.50, −32.5% | −1.30 [−2.65, +0.06] | 20% [0, 60] | −3.07 / 7.51 |
| P-portfolio | 157, +25.90, +16.5% | +2.35 [+0.24, +4.73] | 86, +7.81, +9.1% | +1.12 [−1.48, +3.71] | 57% [14, 86] | −4.09 / 7.53 |
| P-risk (P-best, ≤ 4 a day) | 23, +11.29, +49.1% | +1.88 [−0.82, +4.24] | 23, +5.94, +25.8% | +0.85 [−0.57, +2.01] | 71% [43, 100] | −2.45 / 3.45 |
| A1 anchor-v10, served side | none | | 68, −9.69, −14.2% | −1.94 [−2.79, −1.09] | 0% (0 of 5) | −3.11 / 9.69 |
| A2 anchor-v10, net edge ≥ 0 | none | | 0 bets | | | |
| Walk-forward (expanding) | 32, −1.72, −5.4% | −0.25 [−2.23, +1.51] | 30, +2.20, +7.3% | +0.31 [−1.59, +2.10] | 57% [14, 86] | −3.45 / 7.52 |

**Edge-scaled**, as the live ledger and buyer size:
- The stake is the ledger's 1.0-2.0 U edge rule, multiplied by the buyer's 0.5-1.0 fraction between 3.5% and 12%
  edge.
- Caps: 5 U a game shared across markets, 100 U a day, and the 10 U daily-loss stop.
- Served rows use their stored ledger units.

| Rule | Dev: units, ROI | Dev: mean day [95%] | **Test: units, ROI** | **Test: mean day [95%]** | Test: positive days | Test: max drawdown |
|---|---|---|---|---|---|---|
| Served, all markets, one per game | −11.48, −6.3% | −1.04 [−2.21, +0.02] | −6.93, −5.8% | −0.99 [−2.41, +0.24] | 29% | 7.66 |
| Served v9 spread, all keys | −7.13, −6.8% | −0.65 [−1.91, +0.68] | +1.73, +2.8% | +0.25 [−1.00, +1.41] | 43% | 3.31 |
| Served total, one per game | +0.34, +0.5% | +0.03 [−1.37, +1.27] | −8.16, −24.6% | −1.17 [−2.77, +0.23] | 29% | 8.33 |
| Served lr-v5 moneyline | −4.31, −15.6% | −0.72 [−1.90, +0.53] | −2.19, −8.0% | −0.31 [−0.86, +0.23] | 43% | 3.18 |
| **P-best** | +7.34, +30.2% | +1.22 [−1.32, +3.27] | **+4.42, +21.6%** | **+0.63 [−0.64, +1.66]** | 71% | 3.68 |
| P-spread | +1.53, +1.7% | +0.14 [−1.04, +1.17] | +8.73, +19.0% | +1.25 [−0.61, +3.22] | 71% | 3.07 |
| P-total | +9.62, +17.7% | +1.07 [−0.47, +2.65] | −7.79, −41.3% | −1.56 [−3.05, −0.16] | 20% | 8.47 |
| P-portfolio | +18.49, +10.9% | +1.68 [−0.67, +4.11] | +5.36, +6.3% | +0.77 [−1.73, +3.29] | 57% | 8.17 |
| P-risk | +7.69, +42.8% | +1.28 [−0.74, +3.13] | +3.03, +17.6% | +0.43 [−0.57, +1.31] | 71% | 3.01 |
| A1 anchor-v10 | none | | −4.84, −14.2% | −0.97 [−1.39, −0.54] | 0% | 4.84 |
| Walk-forward | +1.60, +5.1% | +0.23 [−1.50, +1.85] | +0.72, +3.3% | +0.10 [−1.21, +1.32] | 57% | 5.86 |

Every row, all days and the rebated-fee figure (0.0695 × 30%) are in `outputs/nba/daily_261127/tables.md` and
`results.json`. With the rebated fee, P-best's test result is +9.31 U instead of +8.17 U.

## 3. Daily series for the best pinned rule (P-best: moneyline average of lr-v5 and line-implied, net edge ≥ 0)

lr-v5 serves from 11-13, so 11-08 to 11-12 had no bets. Rows from 11-19 on are test days.

| ET date | Bets | Wins | Flat: staked / PnL | Flat cumulative | Edge-scaled: staked / PnL |
|---|---|---|---|---|---|
| 2026-11-13 | 6 | 0 | 6.00 / −6.00 | −6.00 | 4.43 / −4.43 |
| 2026-11-14 | 4 | 2 | 4.00 / +5.61 | −0.39 | 3.07 / +4.27 |
| 2026-11-15 | 6 | 3 | 6.00 / −0.95 | −1.34 | 4.23 / −0.72 |
| 2026-11-16 | 7 | 4 | 7.00 / +4.61 | +3.27 | 4.81 / +3.54 |
| 2026-11-17 | 3 | 2 | 3.00 / +2.48 | +5.75 | 2.25 / +1.83 |
| 2026-11-18 | 7 | 5 | 7.00 / +4.99 | +10.74 | 5.52 / +2.85 |
| **2026-11-19** | 1 | 0 | 1.00 / −1.00 | +9.74 | 1.25 / −1.25 |
| **2026-11-20** | 5 | 1 | 5.00 / −3.45 | +6.29 | 3.45 / −2.44 |
| **2026-11-21** | 3 | 1 | 3.00 / +2.90 | +9.19 | 2.02 / +1.52 |
| **2026-11-22** | 4 | 2 | 4.00 / +1.75 | +10.94 | 3.16 / +1.62 |
| **2026-11-23** | 7 | 3 | 7.00 / +2.99 | +13.93 | 4.86 / +1.94 |
| **2026-11-24** | 3 | 2 | 3.00 / +2.26 | +16.19 | 2.05 / +1.35 |
| **2026-11-25** | 5 | 4 | 5.00 / +2.72 | +18.91 | 3.68 / +1.67 |

What P-best actually bets:
- 46 of its 61 bets are away sides.
- The average ask is 37.6 c, and 29 bets are at 10-20 c. It is mostly an **underdog / longshot moneyline rule**, so
  a few long-priced wins carry it.
- Its hit rate is 47.5% against an average all-in cost of 38.9 c.

## 4. Honest verdict

**Served models as served: LOSING over all 18 days; not distinguishable from zero on the pinned test-day bar.**
- **All 18 days** (not the pinned bar): all markets, one bet per game and market, −32.1 U flat (−9.1%), mean day
  −1.78 U, 95% interval [−3.13, −0.46]. Edge-scaled −18.4 U, mean day [−1.91, −0.19]. Positive days 28% [11, 50].
  These rules were not selected, so the full window is a fair (PROVISIONAL) read of them.
- **Pinned test-day bar** (7 days, UNRELIABLE): flat mean day −1.77 [−3.80, +0.04]; edge-scaled −0.99 [−2.41, +0.24].
  Both include 0, so by the pinned rule the served portfolio is "not distinguishable from zero" on test days alone.
- The one-per-game served unit takes each game's earliest key; no game had two keys at the same instant, so the
  tie-break never applied.
- anchor-v10 (A1) lost on all 5 of its days (−9.7 U flat). At first sighting its probability never clears the ask
  plus fee, so A2 placed no bet.

**Every pinned rule: NOT DISTINGUISHABLE FROM ZERO.**
- On the 7 test days, every test-day mean-day interval includes 0. Seven days is below the project's 10-date bar, so
  each interval is **UNRELIABLE**.
- P-best made +8.17 U on 28 test bets (+29.2%), mean day +1.17 [−0.66, +2.64], positive on 71% [43, 100] of days.
- Edge-scaled it made +4.42 U, mean day [−0.64, +1.66].

**Three findings say the selection carries no demonstrated skill:**
- **Selection bias.** In fabricated no-edge worlds (20 seeds), the best grid rule on the 11 development days earns
  +1.18 U a slate day on average. P-best's real development value was +0.98, below the null maximum's mean, and 75%
  of the null maxima were at or above it.
  - Post-read correction: the amendment-1 null drew moneyline winners from the line-centred margin, which gave the
    line-implied moneyline rules a small built-in edge (about +0.17 U a day).
  - `postread.py` redraws moneyline winners from the de-vigged moneyline asks. With that, the P-best rule's null mean
    is −0.10 U a day, the best-of-grid null mean is +1.18 (the 90th percentile +1.75), and 75% of null maxima still
    reach P-best's development value.
  - The pinned amendment-1 figures (+1.13 mean, 3.0% / 6.0% pass rates) are kept as pinned.
- **No persistence.** Across the 162 grid rules, development-day units and test-day units correlate at 0.03.
- **Pass rate is chance-level.** 6 of 162 rules (3.7%) have a test mean-day interval above 0. On fabricated test
  days with no edge, the same check passes 6.0% of rules.

P-best's test result is the one number worth tracking forward. It is not evidence yet: K = 165, so the Bonferroni
per-test alpha is 0.0003.

**Positive days are the wrong yardstick for this rule.**
- At about 5 bets a day and a 38.9 c average cost, a zero-edge P-best would still have a positive day 64% of the
  time, because underdog payouts are lopsided.
- At its observed 47.5% hit rate the implied figure is 78%; observed was 69% over 13 days.
- For the served portfolio (about 20 bets a day at 57.9 c), the zero-edge figure is 52% and the observed figure 28%.

**Days needed** to show a daily edge. These use 80% power at the two-sided 5% level, with the observed daily SD.
At the current 4-14 bets a day, any daily edge under about 1 U needs months of fresh days.

| Rule (daily SD) | +0.25 U a day | +0.5 U a day | +1 U a day | +2 U a day |
|---|---|---|---|---|
| P-best (3.40 U) | 1,455 | 364 | 91 | 23 |
| P-portfolio (3.89 U) | 1,902 | 475 | 119 | 30 |
| P-spread (1.56 U) | 304 | 76 | 19 | 5 |
| Served, all markets (2.98 U) | 1,116 | 279 | 70 | 17 |

The scoreboard below exists for this reason.

## 5. FEATURES workstream (operator addition 2026-11-27)

**Data.**
- All 270 completed 2026-27 regular-season games are already in the repo's live ESPN summary capture
  (`data/availability/nba/espn_boxscores/`). **No ESPN request was made.** The earlier "0 of 270 box scores" counted
  the research-format archive, not this capture.
- The games were parsed with the phase-1 `build_base.parse_game` (allowlist: boxscore / plays / header / gameInfo).
- The phase-1 library builder was run unchanged over 2017-18 to 2026-27:
  - **parity is exact** (10,749 prior-season rows × 162 columns, maximum deviation 0.0);
  - all 270 captures are **finals**: header score and box points equal the history score for 270 of 270, and every
    one is marked completed (`postread_checks.json`);
  - the phase-1 validation points of all 82 kept candidates were **reproduced exactly**;
  - **point-in-time check passed:** development-day feature values did not move when test-day scores entered the
    state (maximum change 0.0).
- 2026-27 past-game scores reach the feature state only through the phase-2 opt-in join.
- Pre-pin, only games before 11-19 were used.

**What was evaluated.**
- 82 phase-1 spread and total candidates, each fit on the phase-1 train split (≤ 2023-01-04) with the option and
  ridge alpha phase 1 chose on validation (no re-tuning):
  - V1-V9 improved families: opponent-adjusted ratings, recency decay, margin handling, shrinkage, home splits,
    tempo, 3P / FT luck, rest / back-to-back / 3-in-4 / road trips, roster carryover;
  - N1-N10 and N12 new groups: four factors offense and defense, shot profile and rim protection, steals / fouls /
    FT rate, pace mismatch, garbage-time / clutch / Pythagorean luck, time zone / altitude / road runs, rest
    advantage / revenge / standings, roster continuity, early-season priors, referee crews;
  - J1 / J2 joint models.
- Each candidate appears in both target forms: own margin or total (a), and line + correction (b).
- The 2026-27 line is the decision-time Polymarket line.
- Each candidate counts once in the accuracy K (173 tests) and once in the PnL K (one net-edge ≥ 0 rule each, 82 of
  the 165).
- Accounting for all 91 phase-1 candidates:
  - 82 built and scored here;
  - 4 N11 not rebuilt (below);
  - `a|cover|V10` is the core V10 model in the grid;
  - `a|over|V10` (the v9.2 shrink family) and `a|moneyline|V10` / `a|moneyline|J1` / `a|moneyline|J2` were not
    built here. The moneyline is covered by the core lr-v5 / line-implied / average models instead.
- `a|total|V6` was scored but is effectively NOT-BUILT for 2026-27. Its phase-1 option is `served` possessions,
  which exist only for prior seasons, so every 2026-27 row is the train-mean fill. Its row in the ablation is
  uninformative.

**Ablation, all 18 days; full table in `outputs/nba/daily_261127/summary.json`, `feature_table`:**

| Group | Margin / total MAE vs the line (points) | vs served | PnL rule, dev U / test U (bets) |
|---|---|---|---|
| Spread, line + feature (b), 21 | −0.05 (N3, N6) to +0.19 (J1); 9 of 21 within ±0.01 of the line | +0.47 to +0.71 better than v9 | mostly small; best b\|spread\|N6 +3.1 / +3.5 (26 / 20) |
| Spread, own rating (a), 21 | +0.07 (N6) to +1.18 (N10) worse than the line | +0.16 to +0.59 better than v9, except N10 (−0.52) | dev −7.5 to +6.5; test +2 to +14 U on about 40 bets each (N10 −1.9) |
| Total, line + feature (b), 20 | −0.13 (V7) to +0.14 (J1) | +0.33 to +0.61 better than served | dev −10.8 to +7.9; test −5.2 to +2.0 |
| Total, own model (a), 20 | +0.48 to +1.29 worse than the line | −0.01 to −0.82 (worse than served) | dev −11.7 to +7.1; test −10.3 to −1.7 |

- **Helps accuracy, not profit.**
  - Every line + feature spread model is about as accurate as the line, so about 0.66 points better than v9. Their
    edge ≥ 0 rules bet rarely and do not make money on development days.
  - b\|total\|V7 (3P% / FT% luck regression) is the most accurate total, 0.13 points better than the line and 0.61
    better than served. Its PnL is small: +2.8 U dev, +2.0 U test.
- **Helps profit (on some days), not accuracy.**
  - The frozen total bias shift made +8.7 U on development days, then lost −6.5 U on test days, where its accuracy
    was also worse.
  - The own-rating spread models lag the line by up to 1.2 points of accuracy. Yet many gained +6 to +14 U on the
    test days. They share one directional lean, so this is one correlated outcome, not 20 independent ones.
  - P-best's moneyline average does not beat lr-v5 on Brier, yet it is the most profitable rule.
- **Net:** no feature makes the model more accurate than the line, and no feature's profit clears multiplicity.
  This matches phase 1 on prior seasons, where only V10 passed, and the challenger's W2 read.

**Not buildable or not built for 2026-27, and why:**
- **N11 official-report availability** (4 candidates). Rebuilt and read for 2026-27 in `challenger_261127` (W2: no
  gain over the line), so not charged again here. `build_injury_assignments` reads prior-season reports only.
- **N13 lineup / stint RAPM, on-off, star on/off (BPM-style).** Stints were never built and there is no lineup
  source. The player-v10 RAPM ridge already failed G1.
- **Travel distance in km.** The arena-coordinate source refused the client. Time zone, altitude and road-run
  length are in N7.
- **Pregame referee assignments.** Posted at about 9:00 ET each game day, but never captured. N12 uses the same
  game's post-game officials list, so it is PIT_UNVERIFIED and was carried descriptively.
- **N14 preseason win totals.** Basketball-Reference terms are unreadable, so it was dropped in phase 1.
- **Tracking, hustle and rim deterrence.** stats.nba.com timed out, and Second Spectrum and Synergy are licensed.
- **Injury-return minutes limits, trade / roster-change effects beyond N9 returning-minutes, and starter
  questionable probabilities.** No point-in-time source beyond the official report, which is N11.
- **V6 "served possessions" option.** It needs the replayed v9 estimate, which exists for prior seasons only. The
  2026-27 rows carry it as missing (train-mean fill plus a missing indicator).

## 6. Protocol, K and deviations

- **K = 165 PnL rules**, pinned before any outcome join:
  - 80 core rules: models v9 / V10 / line baseline A, served / bias-shift, lr-v5 / line-implied / average, crossed
    with net-edge thresholds 0, 2, 4 and 6%, an agreement filter, and a 30-70 c moneyline price band;
  - 82 feature rules;
  - 2 risk-cap variants;
  - 1 portfolio.
- **173 accuracy tests**, Holm-adjusted.
- **Deviation (amendment-1, pinned before the test read).**
  - The pinned shuffled-outcome plumbing check failed (28.5% of rules "passed").
  - Reason: permuting scores across games breaks the line-to-result link, so a random margin against a big line
    makes underdogs cover mechanically.
  - It was replaced by an outcome-free null centred on each game's line, which passes: development 3.0%, test 6.0%.
  - The selection had already been written and did not change.
- **Sizing parity.** The ledger rule reproduces the stored units on 277 of 354 served first sightings (78%). The
  mismatches are mostly lr-v5 rows stored at 1.0 U before the 2026-11-25 moneyline cap removal. So served rows use
  stored units, and candidates use the rule on the real ask.
- **Approximations.**
  - The 10 U daily-loss stop is implemented (a game counts as settled 3 hours after tip) but **never bound**: 0 blocks
    in every named rule. First sightings sit about 19 hours before tip, so no same-day game has settled at decision
    time.
  - The served total switches from v9 to v9.2 on the 11-24 ET game date. The forward accuracy addendum-3 used v9.2
    for all 22 v9.2 games, which is why its served-total MAE is 15.24 and this one is 15.32.
  - The buyer's own gates are NOT applied as filters; this is sizing only. Those gates are the 3.5-12% edge window,
    the 65 c moneyline ceiling, cohort windows and the 35-minute lookahead.
- **Prior exposure.** Before pinning I read docs with full-window results for v9 / v9.2 / lr-v5, V10, line baseline
  A, the availability candidate and anchor-v10 (first vs last sighting). That includes a "+9.4%" for the lr-v5
  edge ≥ 0 moneyline rule. The averaged moneyline rule itself had not been reported before.
- **No other later-timing variant was run.** The anchor-v10 first-vs-last-sighting gap was already seen on these
  exact test days.
- **Blind spot.** v9.2 and anchor-v10 have no development day, so no tuned rule could include them.

## 7. Forward scoreboard (read-only; not scheduled)

`scripts/nba_research/daily_261127/scoreboard.py` scores the pinned rules on ET dates after 11-25 with frozen rules,
fits and features:
- rules: P-best, P-spread, P-total, P-moneyline, P-portfolio, P-risk, served-all and anchor A1;
- it appends one line per date and rule to `outputs/nba/daily_scoreboard_261127.jsonl`;
- it never rewrites a date and opens the ledger read-only;
- it scores only complete dates before today's ET date;
- it refuses any date on which a tracked-model ledger event is not yet a completed game in the score history,
  because a partial day would otherwise be locked in.

No game after 11-25 is settled yet: the history ends 11-25 and there were no NBA games on 11-26.

```
MODEL_PREDICTION_RUNTIME_ROOT=E:/model-prediction-runtime .venv/Scripts/python scripts/nba_research/daily_261127/scoreboard.py --allow-2026-27-outcomes
```

Run it after each slate's scores are ingested. Judge P-best only on scoreboard days, never on 11-08 to 11-25.

Files:
- code: `scripts/nba_research/daily_261127/`;
- outputs: `outputs/nba/daily_261127/`;
- tests: `tests/research/test_nba_daily_261127.py` (12 pass; the one-read guard test fails when the guard is
  removed).
