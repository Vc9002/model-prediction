# NCAAF: accuracy and game-day profit on settled 2026 games (daily rerun, 2026-11-27)

Research only (quick-261127-daily-ncaaf). Nothing served, promoted, configured, calibrated, ledgered or written to
the buyer state changed. Runtime databases were opened read-only. Prices are in cents or percent.

**Two limits shape every number below:**
- **"Daily" means game day.** NCAAF is mostly a Saturday sport. Verified two-sided Polymarket quotes start on
  2026-10-20, so the settled sample is **20 Eastern game days (2026-10-20 to 2026-11-26)**. Three Saturdays
  (10-24, 11-14 and 11-21) hold 80% of the 602 priced keys. The other days carry 1 to 17 keys each.
- **Two Saturdays have no usable quotes.** On 10-31 the ledger holds 28 verified first sightings, but none has an
  archived snapshot to recover the ask from. On 11-07 there are none at all.
- **The test days are not fresh.** Earlier phases (the forward, challenger, cmp and inv reads) already scored these
  games for other rules, so everything here is **PROVISIONAL**. Only the forward scoreboard (below) is confirmatory.

## 1. Accuracy: served model vs the best candidate (same games)

These are the committed reads. They were not re-read here, except the feature rows.
- **W2:** 764 settled games, 2026-08-29 to 2026-11-21, read under addendum-3 and challenger W2.
- **W3:** 62 fresh games, 2026-11-21 to 2026-11-26.

| Model | Margin MAE | Total MAE | Winner % | ML Brier | Cover Brier | Over Brier |
|---|---|---|---|---|---|---|
| **Served v5.2** (v5 engine replay), W2 | 13.74 | 12.91 | 73.7 | 0.173 | 0.283 | 0.250 |
| v7.1 (frozen through 2025), W2 | 12.93 | 12.90 | 74.5 | 0.162 | 0.266 | 0.261 |
| **Best candidate: v7.1 + V6 cover calibration + V7 total**, W2 | **12.93** | **12.78** | 74.5 | **0.162** | **0.250** | 0.259 |
| ESPN close (reference), W2 | 11.87 | 12.25 | 78.2 | 0.150 | 0.250 | 0.250 |
| Served, W3 | 10.47 | 11.15 | 76.7 | 0.175 | n/a | n/a |
| Candidate, W3 | 10.76 | 11.43 | 74.2 | 0.183 | 0.251 | 0.261 |

**New this run (features workstream; improvement against each candidate's own control):**

| Candidate | Total MAE improvement | Over Brier improvement | Verdict |
|---|---|---|---|
| **v7.1 total + N9** (SP+ offense / defense priors, FCS-game flag) | **+0.119** [+0.049, +0.189] (809 games; Holm p 0.003, K_c 4) | +0.0027 [+0.0015, +0.0038] | **IMPROVES-ACCURACY (PROVISIONAL; see below)** |

- **On W2, the candidate beats the served model by 0.8 margin points** and by 0.011 of ML Brier. These are
  confirmed intervals in the earlier reads.
- **On the 62 fresh W3 games it is slightly worse.** At n = 62 that cannot be told apart from zero.
- **The close beats every model.**

## 2. Game-day PnL: what was served vs the pinned rule, dev vs test, both sizings

- **Split:** dev = the first 12 game days (2026-10-20 to 11-14); test = the last 8 (11-15 to 11-26).
- **Bets:** each bet is at the real first-sighting ask, net of the fee 0.07 p (1 - p).
- **Flat:** 1U per bet.
- **Edge-scaled:** the live ledger rule (1.0 to 2.0U), with the buyer's 5U per game and 100U per day caps. It
  matches 303 of 305 stored champion stakes since 2026-11-25.
- **Mean U/day:** averaged over every calendar game day in the part, so a no-bet day counts as 0.
- **CIs:** the % positive CI resamples days. At 8 to 18 active days it is shown for completeness and is not
  usable as evidence.

| Rule | Sizing | Part | Days (active) | Bets | PnL U | ROI % [game CI] | Mean U/day | % positive active days [day CI] | Worst day | Max DD |
|---|---|---|---|---|---|---|---|---|---|---|
| **Served as served, Main tier** (champion of the day: v2, v3, v4, v5, v5.2) | flat | dev | 12 (9) | 77 | -14.93 | -19.4 [-42.4, +2.7] | -1.24 | 22% [0, 56] | -6.53 | 15.82 |
| | flat | test | 8 (8) | 62 | -7.17 | -11.6 [-36.8, +16.1] | -0.90 | 25% [0, 62] | -3.00 | 7.37 |
| | edge | dev | 12 (9) | 77 | -19.62 | -16.8 [-41.2, +7.0] | -1.64 | 33% [11, 67] | -9.93 | 20.52 |
| | edge | test | 8 (8) | 62 | -11.12 | -13.1 [-38.2, +14.3] | -1.39 | 25% [0, 62] | -3.94 | 11.12 |
| **Served as served, Flat tier** (same champions) | flat | dev | 12 (10) | 171 | -22.92 | -13.4 [-30.1, +2.7] | -1.91 | 10% [0, 30] | -14.42 | 22.92 |
| | flat | test | 8 (8) | 144 | -1.20 | -0.8 [-15.9, +14.0] | -0.15 | 50% [12, 88] | -3.56 | 6.92 |
| | edge | dev | 12 (10) | 171 | -25.54 | -11.2 [-29.7, +6.7] | -2.13 | 20% [0, 50] | -20.86 | 29.78 |
| | edge | test | 8 (8) | 144 | -2.30 | -1.3 [-17.2, +14.5] | -0.29 | 38% [12, 75] | -4.72 | 10.68 |
| **Pinned dev-best** `C\|moneyline\|e0.00\|35-65\|game` | flat | dev | 12 (5) | 22 | +1.00 | +4.5 [-37.5, +44.8] | +0.08 | 20% [0, 60] | -1.00 | 3.69 |
| | flat | test | 8 (1) | 4 | **-4.00** | -100% | -0.50 | 0% (1 day) | -4.00 | 4.00 |
| | edge | dev | 12 (5) | 22 | +1.77 | +5.7 [-36.2, +45.2] | +0.15 | 20% [0, 60] | -1.44 | 4.67 |
| | edge | test | 8 (1) | 4 | **-5.75** | -100% | -0.72 | 0% (1 day) | -5.75 | 5.75 |
| Buyer's NCAAF gate on the served probability (comparator, not tuned) | flat | dev | 12 (2) | 38 | -1.79 | -4.7 | -0.15 | 0% | -1.17 | 1.79 |
| | flat | test | 8 (8) | 87 | +3.60 | +4.1 [-18.6, +26.2] | +0.45 | 25% [0, 62] | -3.16 | 8.34 |
| | edge | test | 8 (8) | 87 | +3.35 | +3.7 [-20.1, +27.2] | +0.42 | 25% [0, 62] | -3.33 | 9.17 |
| Expanding walk-forward (rule for day d chosen on days before d) | flat | days 5-20 | 16 (8) | 55 | -1.52 | -2.8 | -0.09 | 25% | -5.34 | 11.53 |
| | flat | test | 8 (4) | 37 | +8.83 | +23.9 [-68.5, +165.5] | +1.10 | 50% | -1.00 | 1.19 |
| | edge | days 5-20 | 16 (8) | 52 | -11.82 | -14.9 [-42.3, +11.3] | -0.74 | 25% | -8.04 | 18.30 |
| | edge | test | 8 (4) | 34 | +3.24 | +6.1 [-27.1, +39.6] | +0.41 | 50% | -1.75 | 3.24 |

All 20 days, served as served:

| Tier | Flat PnL | Edge-scaled PnL | Positive days | Mean per active day [day CI] |
|---|---|---|---|---|
| **Main** | **-22.10U on 139 bets (-15.9%)** | -30.74U | 24% of 17 active days | -1.30U [-2.30, -0.42] |
| **Flat** | -24.11U on 315 bets (-7.7%) | -27.84U | 28% of 18 active days | -1.34U [-3.18, +0.13] |

Main by champion (flat): v2 -1.43U, v3 -5.56U, v4 -4.05U, v5 -9.52U, v5.2 -1.54U.

**Descriptive rows (one rule per model, every key with p at or above ask plus fee, all markets):**

| Model | Sizing | Test days | All 20 days |
|---|---|---|---|
| Served champion (S) | flat | +14.93U on 166 bets (+9.0%) | +10.93U on 234 (+4.7%) |
| Served champion (S) | edge | -12.65U on 97 bets | -16.90U on 165 |
| v7.1 raw | flat | +3.52U | -20.52U (-9.4%) |
| Candidate | flat | +0.96U | -13.76U (-7.9%) |

- **S has almost no dev days.** Before 2026-11-13 the grid's S had no rows (see disclosure 1), so its dev rows
  cover only 11-13 and 11-14.
- **Flat and edge-scaled S differ in sign** mainly because of the 100U daily cap. On 2026-11-21, 136 keys
  qualify, wanting 207U at ledger sizes. The edge-scaled book reaches 100U after 67 bets and skips the rest, in
  quote-time order, so the two sizings bet different sets.

## 3. Daily series

**The pinned rule** (v7.1 moneyline, ask 35-65c, one bet per game):

| Date | Bets | W-L | Staked U flat / edge | PnL U flat / edge |
|---|---|---|---|---|
| 2026-10-20 | 1 | 0-1 | 1.00 / 1.44 | -1.00 / -1.44 |
| 2026-10-24 | 11 | 6-5 | 11.00 / 15.44 | -0.69 / -0.65 |
| 2026-11-10 | 1 | 0-1 | 1.00 / 1.25 | -1.00 / -1.25 |
| 2026-11-12 | 1 | 0-1 | 1.00 / 1.33 | -1.00 / -1.33 |
| 2026-11-14 | 8 | 6-2 | 8.00 / 11.39 | +4.68 / +6.43 |
| **2026-11-21 (test)** | 4 | 0-4 | 4.00 / 5.75 | **-4.00 / -5.75** |
| the other 14 days | 0 | | | 0 |

**Served Main tier, per game day** (flat / edge U), because the pinned rule bets on only 6 days:

| Day | 10-20 | 10-21 | 10-22 | 10-23 | 10-24 | 10-27 | 11-06 | 11-10 | 11-12 | 11-14 |
|---|---|---|---|---|---|---|---|---|---|---|
| Bets | 0 | 1 | 1 | 5 | 45 | 1 | 1 | 3 | 2 | 18 |
| PnL U | 0 | +0.90 | -1.00 | -1.32 / same | **-6.53 / -9.93** | +0.97 / +1.77 | -1.00 / -1.42 | -3.00 / -4.70 | -0.05 / +0.12 | -3.89 / -4.03 |

| Day | 11-15 | 11-17 | 11-18 | 11-19 | 11-20 | 11-21 | 11-24 | 11-26 |
|---|---|---|---|---|---|---|---|---|
| Bets | 3 | 2 | 3 | 1 | 9 | 41 | 2 | 1 |
| PnL U | -3.00 / -3.94 | -2.00 / -2.83 | +0.69 / +0.45 | -1.00 / -1.97 | -2.07 / -2.67 | +1.75 / +1.91 | -0.54 | -1.00 / -1.52 |

11-05 and 11-13 had no served Main bets.

**Per ISO week** (flat / edge U):

| Rule | W43 (10-19..25) | W44 | W45 | W46 (11-09..15) | W47 (11-16..22) | W48 |
|---|---|---|---|---|---|---|
| Pinned | -1.69 / -2.09 | - | - | +2.68 / +3.85 | -4.00 / -5.75 | - |
| Served Main | -7.96 / -11.36 | +0.97 / +1.77 | -1.00 / -1.42 | -9.94 / -12.55 | -2.63 / -5.12 | -1.54 / -2.06 |
| Served Flat | -19.02 / -25.21 | +2.78 / +4.47 | -1.52 / -2.19 | -6.26 / -3.97 | -3.40 / -3.86 | +3.31 / +2.91 |
| Buyer gate | - | - | - | -4.79 / -5.60 | +9.60 / +9.32 | -3.00 / -2.68 |

## 4. Verdict

**Served as served: losing on the point estimate, on every tier and sizing (descriptive).**
- **How firm the loss is:** the game-clustered ROI CI includes zero, marginally (Main flat [-32.9%, +1.3%]). The
  day-bootstrap interval ([-2.30, -0.42]U per active day) excludes zero, but section 2 calls day CIs unusable at
  this n, so it is not evidence.
- **Why descriptive:** the champion-history comparator was defined after the dev read.
- **Positive days:** about 1 day in 4 (24% of 17 active days).
- At its 8 bets per active day, 54.5c mean cost and 46.0% hit rate, the implied chance of a positive day is 28%.
  Even at break-even hit rate it would be only 47%: a day of 8 coin-flip bets is positive less than half the
  time.

**The pinned rule: NOT DISTINGUISHABLE FROM ZERO, and negative on test.**
- **What it was chosen from:** the grid has 600 rules per sizing, but only 156 met the dev bar (20 bets on 4
  active days), all v7.1-based (R 94, C 62).
  - S, ENS and AGREE could not qualify, because S had no rows before 11-13 (disclosure 1).
  - So the ensemble and agreement levers the brief asks for were never tested on dev.
- **Its dev result:** +0.08U/day flat. That is far below what the same selection produces on simulated no-edge
  seasons (median +0.68U/day, q90 +1.25).
- On test it bet one day and lost 4 of 4. Test-family Holm p is 1.0 for both sizings.

**No rule is profitable every day, and none is profitable on average with any confidence.**
- Expanding walk-forward is -1.52U flat and -11.82U edge-scaled over 16 days.
- The best-looking cells are descriptive picks after the fact, inside noise:
  - S on test days, flat: +14.93U, mostly 11-21;
  - the walk-forward's test days: +8.83U;
  - the buyer gate on test days: +3.60U.

**What n would be needed?**
- The served Main daily SD is 2.0U.
- A +1U per day edge needs about 26 active game days.
- A realistic +0.25U per day (3% ROI at 8 bets a day) needs about 410 active days (80% power, one-sided 5%). That is
  several seasons of NCAAF game days, against about 20 here.

**Multiplicity.**
- The grid has K = 600 rules per sizing (1,200 in all), counted in full although only 156 were eligible.
- The expected maximum null daily Sharpe over 12 dev days is about 1.0. The dev-best's Sharpe was 0.08.
- The test family is K_test = 2, Holm 1.0 / 1.0.

**Rebated fee (0.0695 x 30%):** does not change the pinned rule's test result (-4.00U flat; every bet lost).

## 5. Features workstream (operator addition)

**Protocol.**
- **Discovery** was on prior seasons only: phase-1 split, train to 2022-09-17, validation to 2024-09-07, prior
  holdout not joined (`features_screen.json`).
- **K_total = 74:** the 38 cited spread candidates of the earlier feature task plus 36 new ones (margin E on two
  arms, 17 total-target groups on two arms).
- **Screen:** nothing passes Holm over 74.
- **Pinned:** one best-of-screen per target and arm, frozen fits with coefficient hashes, then one 2026 read
  (K_c = 4, Holm).

| Feature (what it is) | Prior validation, MAE improvement [CI] | 2026 accuracy vs control [date CI] | 2026 PnL, fixed rule, flat / edge | Accuracy | Profit |
|---|---|---|---|---|---|
| **Total V:N9**: v7.1 total + SP+ offense / defense priors + FCS flag | +0.050 [+0.007, +0.099] (Holm 0.85) | **+0.119 [+0.049, +0.189]**; over Brier +0.0027 | **-16.35U on 74 totals (-22%)** / -23.28U | **helps** | **loses** |
| Margin V:E: early-season carry-over of prior SP+, recruiting, talent, returning production, AP, on v7.1 | +0.018 [-0.017, +0.059] | +0.023 [-0.084, +0.124] | -4.06U on 144 (ML +6.32, spread -10.38) / +1.38U | no difference | no |
| Margin L:E: same on the line | +0.006 [-0.013, +0.026] | +0.002 [-0.048, +0.050] | +1.33U on 27 spreads / +2.24U | no difference | noise |
| Total L:N6: EPA on the line total | +0.010 [-0.004, +0.024] | **-0.033 [-0.057, -0.013]** (worse) | -2.08U on 10 / -3.66U | hurts | no |
| Cited, earlier reads: V7 pace x points per drive (total) | | +0.115 [0.040, 0.186] | -11.3U on 44 (-26%) | helps | loses |
| Cited: V6 cover calibration | | cover Brier +0.016 | about break-even (-0.7U on 17) | helps calibration | neither |
| Cited: V2 cap-35 margin | | +0.037 [0.008, 0.066] | -8.6U on 45 spreads | tiny | loses |

**Helps accuracy, not profit:**
- **N9 totals.** Its largest standardized coefficient is the FCS-game flag (+1.05 points), then SP+ defense.
- **V7 totals.**
- **V6 calibration.**

**Why N9 is only PROVISIONAL:**
- **No shuffled-outcome check was run on this feature read**, although BRIEF.md step 4 requires one. The read is
  spent, so it is disclosed, not redone.
- **N9 failed the prior-season screen** (Holm 0.85 over K_total 74).
- **Its largest coefficient is a subset flag.** That is the level-shift pattern that let V2 pass shuffles earlier.

**Likely reading** (inferred from coefficients and an outcome-free count): much of N9's gain corrects totals in
FCS-involved games. Those games carry few quotes: 130 of the 885 2026 library games are FCS-flagged, but only 6 of
the 168 total keys N9 priced fall in them. The totals it does bet lose, as every v7.1 total rule has.

**Helps profit, not accuracy:** nothing that survives noise.

**Ablation / importance (prior validation, total target; MAE improvement over the control):**

| Rank | Cell | Improvement |
|---|---|---|
| 1 | V:N9 | +0.050 |
| 2 | V:V4 FCS strength | +0.035 |
| 3 | V:V7 | +0.030 |
| 4 | V:E | +0.025 |
| 5 | L:N6 | +0.010 |
| 6 | V:N6 | +0.009 |

- **Harmful:** L:J1 joint (-0.097), V:N7 rest / travel (-0.058), V:J1 (-0.059), L:Q QB (-0.030).
- **Within the E fit:** the prior-season SP+ difference dominates (standardized +0.93); then talent, returning
  offense and AP. k = 2 was chosen, so the carry-over only acts in the first two games.

**Not built for 2026, and why:**

| Feature | Why not |
|---|---|
| A true v7.1 re-walk with stronger prior shrinkage | About 90 s per walk per variant at 2 workers. E is the ridge proxy for it. |
| Opponent-adjusted SR / EPA / havoc | Needs an opponent-adjusted walk; the library holds raw season-to-date rates. |
| Weather | The only dated source is `weather/ncaaf_historical.jsonl`, 128 forecasts all for 2026-10-31, and no prior season, so there is nothing to fit on. |
| QB change from a dated injury or depth chart | No dated source exists: ESPN and CFBD rosters are current-only. Q, the last-game-starter proxy, was screened: margin cited, totals L:Q -0.030. |
| Line movement | CFBD gives open and close only, with no timestamps, so a PIT "current minus open" cannot be built for prior seasons. The close itself is post-decision for a morning bet. |
| Conference-strength priors | `conference_current` is current membership, which realignment makes non-PIT. |
| Recruiting / talent | Already inside v7.1's prior. Recruiting 4-year weighted and previous-year talent are tested only through E. |
| Red-zone and turnover luck regression, finishing drives, special teams, field position, explosiveness, garbage-time filter, rest / bye / travel, rivalry, coach, portal | Already library groups N1-N12, Q, P and V2. Screened for margin (cited) and here for totals; none passes. |

## 6. Forward scoreboard (the confirmatory part)

`scripts/ncaaf_research/daily_261127/scoreboard.py` is read-only and not scheduled. It scores, on each complete
game day after 2026-11-26:
- the pinned rule (both sizings);
- the buyer gate;
- served as served on the Main and Flat tiers.

It appends one line per day, rule and sizing to `outputs/ncaaf/daily_scoreboard_261127.jsonl`.

The pinned rule needs only v7.1's moneyline probability, which is taken from the served `cfb-structural-v7.1`
Flat rows (74 of 75 keys on 11-27 priced). Run it after games settle:

```
.venv\Scripts\python scripts\ncaaf_research\daily_261127\scoreboard.py          (append)
.venv\Scripts\python scripts\ncaaf_research\daily_261127\scoreboard.py --dry    (print only)
```

As of this run there is no complete fresh day yet, because 11-27 is not final locally.

## 7. Protocol, K and disclosures

**Commits.**

| Commit | What |
|---|---|
| e36e4ed7 | Prior-season feature screen |
| f6ebe481 | Outcome-free keys, coverage and rule pin, sha `49d360a81fe5`; tests |
| a0860afe | Dry-run mode and the no-edge selection simulation |
| 2b02f439 | The one logged DEV read and the pinned rules, sha `1b8c066ce0c0` |
| 38d61615 | Champion-history comparator, before the test read |
| 51679318 | The one logged TEST read and the scoreboard |
| 338f6535 + next | This doc, the generated card, the scoreboard test and the post-read wording fixes (no re-read) |

Reads: `outputs/ncaaf/daily_261127/read_log.jsonl`, dev at 2026-11-28T03:33:18Z and test at 03:35:50Z.

**Disclosures.**
1. **The grid's model S used v5 / v5.2 rows only.** The Main-tier champion was v2 (to 10-24), v3 (to 10-31) and v4
   (to 11-14), so S had no dev bets before 11-13. Found after the dev read.
   - **Effect on selection:** every S, ENS and AGREE rule (360 of 600) failed the dev bar, so selection was among
     156 v7.1-based rules, and the ensemble and agreement levers went untested.
   - **Fix:** the served-as-served comparator was rebuilt from the true Main-tier history before the test read
     (38d61615). It is descriptive.
   - The pinned rule does not use S.
2. **The feature screen was run twice on prior-season data.** A column-selection bug dropped the three team-level
   groups. The pinned family did not change.
3. **The guard mutation test read outcomes before the dev read.** Proving the opt-in test fails with the guard
   removed loaded the pinned v5 replay row for one 2026 game (a test-day game, 11-21) and the local finals file
   in memory, inside pytest. Nothing was printed or used.
4. **The buyer's own timing is not reproduced.** It buys only within 35 minutes of kickoff, but every price here is
   the first-sighting ask.
5. **The pinned rule tie was broken by sort order.** C's and R's moneyline probabilities are identical (C's ML is
   raw v7.1), so their rules tied, and the pre-declared ordering picked C.
6. **Buyer limits and levers not modelled.**
   - The buyer's 10U ($50) daily-loss stop is not applied.
   - Max bets per day and a wide-quote filter, both levers the brief names, were not in the grid.
7. **Served-as-served edge-scaled stakes are the stored ledger units.** Before 2026-11-25 those followed older
   sizing rules (the 1.0U moneyline cap and others), not today's rule.
8. **The commit trailer** is the brief's (Sonnet 5.5). The executing model was Claude Opus 5.5.

**Tests.** `tests/research/test_ncaaf_daily_261127.py` has 17 tests: sizing parity cases, dedupe, caps, day stats,
selection, the opt-in, one-read and dev-scope guards, the pin, and the scoreboard's scoring and append path on
synthetic finals (idempotent on rerun). Each guard test was shown to fail with its guard
removed, then restored. `ruff check` is clean.

**Reproduce.**

```
python scripts/ncaaf_research/daily_261127/features.py screen
python scripts/ncaaf_research/daily_261127/daily.py build | coverage | rule | verify-pin | null-sim | dev-read --opt-in <token> | test-read --opt-in <token>
python scripts/ncaaf_research/daily_261127/render.py
```

`render.py` writes `outputs/ncaaf/daily_261127/card.md`, the full tables. A second dev or test read is refused.
