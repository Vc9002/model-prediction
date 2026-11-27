# NCAAF task (C): margin and total rebuilt as THE LINE PLUS A CORRECTION

quick-261127-inv-ncaaf-line-correction, written 2026-11-27 from `outputs/ncaaf/inv_linecorr_261127/result_2026.json`.
That file holds the one logged 2026 read under addendum sha `29f23451871171b8`, taken at 2026-11-27T23:11:24Z on
commit 5c073f81. **Research only.** Nothing served, promoted, configured, calibrated or written to a ledger or state
file. Runtime databases were opened read-only, and nothing was scraped. Prices are percentages or cents.

**Verdict: no correction beats the line.**

**What was tested where (read this first):**
- **Corrections that use v7.1** were tested on prior seasons only, and every one failed on the phase-1 holdout (K = 12,
  Holm, nothing survives). These are S_ENS (the precision-weighted ensemble), S_RIDGE and S_GBM (v7.1-minus-line plus
  V5 form, rest, FCS, conference), and T_ENS, T_RIDGE and T_GBM (adding V7 pace x points per drive).
- **Validation selected the line-only corrections** (S_LINE, T_LINE): line, |line|, rest, bye / short week,
  conference, FCS, neutral, early season, postseason. So **the single 2026 read tested a line-only correction with no
  model input**. No v7.1, V5 or V7 term reached 2026.
- **Existing 2026 evidence on model-based corrections:** the forward-accuracy b cells (close plus the V5 / V7 residual
  head) scored 11.84 vs the close's 11.87 on margin and 12.30 vs 12.25 on total. That is `ncaaf_forward_accuracy_261127.md`;
  it is not re-read here.
- **Not done:** a 2026 read of S_ENS (the only v7.1-based idea with a positive prior point estimate, +0.006
  [-0.010, 0.022]) would need a new addendum. That is the orchestrator's call.

**Results:**
- **2026 (line-only spec):** adding the correction to the ESPN close does not move accuracy. Every confirmatory member
  reads NO-DIFFERENCE (K = 6, Holm) on margin, total, cover and over. The MDE is below the smallest effect that
  matters, so this is an informative null.
- **Prior seasons:** the best correction found is worth about 0.01 to 0.03 points of MAE, inside noise.
- **Money:** being "the line plus a little" makes no money that can be told from noise.

## Served vs candidate, settled 2026 cohort (W2)

Same games, 747 with an ESPN close (all 764 for the first two rows). Kickoffs run 2026-08-29 to 2026-11-21T01:00Z.

| Model | Games | Margin MAE | Margin RMSE | Margin bias | Total MAE | Total RMSE | Total bias | Winner acc % | ML Brier | Cover Brier | Over Brier |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **served v5.2 (v5 engine replay)** | 764 | 13.74 | 17.17 | +2.51 | 12.91 | 16.04 | -0.88 | 73.7 | 0.1727 | 0.2830 | 0.2500 |
| served v5.2, lined games only | 747 | 13.68 | 17.05 | +2.49 | 12.88 | 16.03 | -1.00 | 73.8 | 0.1714 | 0.2830 | 0.2500 |
| v7.1 (frozen through 2025) | 764 | 12.93 | 16.16 | -1.53 | 12.90 | 15.91 | -0.28 | 74.5 | 0.1618 | 0.2664 | 0.2614 |
| v7.1, lined games only | 747 | 12.89 | 16.06 | -1.68 | 12.89 | 15.92 | -0.33 | 74.7 | 0.1610 | 0.2664 | 0.2614 |
| **ESPN close (correction zero = CONTROL)** | 747 | **11.87** | 14.96 | +0.70 | **12.25** | 15.28 | +0.56 | 78.2 | 0.1496 | 0.2500 | 0.2500 |
| **candidate: close + line-only correction (S_LINE / T_LINE)** | 747 | **11.87** | 14.96 | +0.85 | 12.29 | 15.32 | +0.11 | 78.3 | 0.1491 | 0.2499 | 0.2509 |
| train base-rate constant | 737 | | | | | | | | | 0.2505 | 0.2501 |

How to read the table:
- **Bias** is actual minus predicted, in home-margin points.
- **Cover and over Brier** are scored at the ESPN close, with pushes excluded.
- **Control ML** is the line-implied P(home win): the same keyed pmf, balanced at the close, with the same SD.
- **The close beats v7.1** by 1.02 margin points [0.60, 1.41] (paired, week CI, this read). The total gap, 0.64
  [0.31, 0.94], is from `ncaaf_forward_accuracy_261127.md`.

The candidate "beats" v5.2 and v7.1 by about the same amounts, which only says that it contains the line:

| Candidate minus comparator | Margin MAE | Total MAE | ML Brier | Cover Brier | Over Brier |
|---|---|---|---|---|---|
| vs served v5.2 | +1.81 [1.03, 2.55] | +0.59 [0.41, 0.79] | +0.0223 [0.0163, 0.0293] | +0.0331 [0.0140, 0.0518] | -0.0009 [-0.0026, 0.0007] |
| vs v7.1 | +1.01 [0.59, 1.40] | +0.61 [0.30, 0.88] | +0.0119 [0.0052, 0.0170] | +0.0165 [0.0096, 0.0228] | +0.0105 [0.0020, 0.0182] |

Positive means the candidate is more accurate. Bracketed ranges are week-clustered 95% CIs. **These rows are
descriptive, not evidence of edge.**

## Confirmatory family: candidate vs the line (K = 6, Holm, pinned before the read)

Each estimate is paired per game: comparator loss minus candidate loss, so a positive value means the correction
helps. CIs use a week-clustered bootstrap (4000 resamples, seed 17). The MDE was committed outcome-free in 5c073f81.

| Member | n | Estimate | 95% CI week | Holm p | MDE | Verdict |
|---|---|---|---|---|---|---|
| M1 margin MAE vs close | 747 | -0.0074 | [-0.0376, 0.0178] | 1.000 | 0.054 | **NO-DIFFERENCE** |
| M2 total MAE vs close | 747 | -0.0348 | [-0.1168, 0.0383] | 1.000 | 0.115 | **NO-DIFFERENCE** |
| M3 cover Brier vs line-implied 50% | 737 | +0.0001 | [-0.0007, 0.0009] | 1.000 | 0.0017 | **NO-DIFFERENCE** |
| M4 over Brier vs line-implied 50% | 747 | -0.0009 | [-0.0027, 0.0007] | 1.000 | 0.0027 | **NO-DIFFERENCE** |
| M5 cover Brier vs train base rate | 737 | +0.0006 | [-0.0002, 0.0015] | 0.864 | 0.0016 | **NO-DIFFERENCE** |
| M6 over Brier vs train base rate | 747 | -0.0008 | [-0.0036, 0.0017] | 1.000 | 0.0038 | **NO-DIFFERENCE** |

What the table says:
- **The MDEs are below the smallest effect that matters** (0.25 MAE points, 0.0043 Brier), so these are informative
  nulls.
- **The correction is small.** On average it moves the margin by 0.30 points and the total by 0.69 points, and it
  moves cover and over probabilities 0.8 and 1.5 points from 50%.
- **Shuffled-outcome plumbing:** a within-week derangement of the corrections passed 0 of 10 trials (status OK).

## Ideas log (prior seasons only; K = 12, pinned in 4e27130f before any fit)

**Windows:** train runs to 2022-09-17, validation from 2022-09-18 to 2024-09-07, and the locked holdout from
2024-09-12 to 2026-01-19 (n 1,642 margin and 1,651 total with a close).

**Fitting:** each correction is fit on train. Its ridge alpha and a shrink multiplier c in {0, 0.25, 0.5, 0.75, 1}
were chosen on validation (commit 7a2cb90b). The shrink exists because v7.1 is in-sample on train: its stage 2 was fit
through 2022-11-11.

**Holdout read:** logged once in c1d1a203. It is PROVISIONAL, because every lined prior window was read before.

| Idea | What | Validation MAE (line) | Chosen | Holdout: line loss minus candidate [95% CI date] | Holm p (K = 12) | 2024 / 2025 |
|---|---|---|---|---|---|---|
| S_ENS | close + w_b (v7.1 - close), w by min games played (0-1: 0.16, 2-3: 0.08, 4-6: 0.05, 7+: 0.02) | 12.1267 (12.1300) | c 0.75 | +0.0061 [-0.0097, 0.0224] | 1.0 | -0.002 / +0.012 |
| S_RIDGE | ridge on v7.1-minus-close, week and games interactions (V5 form), line, rest, FCS, conference, neutral, postseason | 12.1275 | alpha 1, c 0.5 | -0.0078 [-0.0277, 0.0120] | 1.0 | -0.002 / -0.012 |
| S_GBM | gradient boosting on the same columns | 12.1300 | c 0 (= the line) | 0 by construction | 1.0 | |
| **S_LINE** (selected) | ridge on line-only columns, no model input | **12.1267** | alpha 1, c 0.5 | -0.0117 [-0.0314, 0.0087] | 1.0 | -0.004 / -0.018 |
| S_COVER | S_LINE + heteroscedastic SD, temperature 0.90 | Brier | | vs 50%: -0.0006 [-0.0012, 0.0000]; vs base rate -0.0003 | 1.0 | |
| T_ENS | close total + w_b (v7.1 - close) | 12.4961 (12.5025) | c 1.0 | -0.0037 [-0.0240, 0.0160] | 1.0 | +0.009 / -0.013 |
| T_RIDGE | ridge, adds V7 (pace x points per drive) and v7.1-minus-close interactions | 12.4880 | alpha 1, c 0.75 | +0.0191 [-0.0207, 0.0615] | 1.0 | +0.028 / +0.012 |
| T_GBM | gradient boosting on the same columns | 12.4950 | c 0.25 | +0.0075 [-0.0152, 0.0300] | 1.0 | +0.013 / +0.003 |
| **T_LINE** (selected) | ridge on line-only columns | **12.4872** | alpha 1, c 0.75 | +0.0342 [-0.0102, 0.0808] | 0.69 | +0.053 / +0.020 |
| T_OVER | T_LINE + heteroscedastic SD, temperature 0.85 | Brier | | vs 50%: +0.0009 [-0.0001, 0.0020]; vs base rate +0.0014 | 0.53 | |
| O_S | S_LINE recipe on the CFBD opener (2021 on; 1,017 train rows) | 12.3102 (12.3141) | alpha 10,000, c 0.75 | -0.0168 [-0.0354, 0.0022] | 1.0 | -0.009 / -0.023 |
| O_T | T_LINE recipe on the opener | 12.6749 (12.7055) | alpha 1,000, c 1.0 | +0.0378 [-0.0246, 0.0973] | 1.0 | -0.050 / +0.108 |

What the log shows:
- **Tiny margins everywhere.** Validation improvements over the close are 0.003 margin points and 0.015 total points.
  S_LINE was selected over S_ENS by 0.00004 points, effectively a tie, and both fail on the holdout.
- **Where v7.1 helps, it helps early.** The ensemble weight on v7.1 is largest before teams have played (0.16 margin,
  0.20 total) and near zero from 7 games on. That matches the weekly gap below.
- **No idea beats the line.** At Holm over 12, no idea beats the close or the opener. 2025 is the only prior season
  outside v7.1's fit and selection samples, and it does not show anything either.

## PnL on 2026 first-sighting keys (descriptive; one row per key)

**What was priced:** 602 graded first-sighting keys (211 moneyline, 198 spread, 193 total). That is 286 W2 cohort keys
(the same count as `ncaaf_forward_pnl_261127.md`) plus 316 keys on the 62 W3 games, most of which kicked off on
2026-11-21. More than half of every PnL row therefore comes from about one Saturday of fresh games. Each key is
the earliest sighting per event, market and contract, over every model and tier, with a verified Polymarket quote at
the recovered snapshot ask.

**Bet rule:** 1U flat, with the taker fee 0.07 p (1 - p). Every row uses the same rule: bet when probability - ask -
fee >= 0.

**Decision-time line (PIT):** the last ESPN pre-kickoff capture observed at or before the key's quote time, with the
close-fit spec (347 keys). Otherwise the CFBD opener with the opener-fit spec (189 keys; its timing is an assumption,
see Deviations). Otherwise NO_CALL (66 keys).

| Rule | Market | n | W-L-P | Units net | ROI net % | 95% CI game | ROI MDE (points) |
|---|---|---|---|---|---|---|---|
| **candidate (PIT line + line-only correction)** | spread | 34 | 20-14-0 | +4.54 | +13.3 | [-20.1, 45.4] | 46 |
| **CONTROL (PIT line, correction zero, same pmf and SD)** | spread | 31 | 18-13-0 | +3.49 | +11.3 | [-21.0, 43.8] | 48 |
| literal flat 50% control | spread | 25 | 13-12-0 | +1.65 | +6.6 | [-32.1, 46.2] | 59 |
| raw v7.1 | spread | 92 | 43-49-0 | -9.21 | -10.0 | [-30.2, 9.6] | 28 |
| Main-tier as served (any model on Main at the time) | spread | 56 | 28-28-0 | -1.98 | -3.5 | [-28.2, 21.0] | 37 |
| **candidate** | total | 41 | 15-26-0 | -12.04 | -29.4 | [-57.6, -0.7] | 41 |
| **CONTROL** | total | 27 | 8-19-0 | -11.50 | -42.6 | [-71.6, -6.8] | 49 |
| literal flat 50% control | total | 6 | 1-5-0 | -3.99 | -66.5 | [-100.0, 0.5] | 94 |
| raw v7.1 | total | 86 | 36-50-0 | -16.97 | -19.7 | [-39.8, 0.5] | 29 |
| Main-tier as served | total | 52 | 19-33-0 | -15.57 | -29.9 | [-54.7, -5.7] | 36 |
| **candidate** | moneyline | 41 | 14-27-0 | -7.29 | -17.8 | [-57.3, 36.6] | 68 |
| **CONTROL** | moneyline | 38 | 16-22-0 | +0.46 | +1.2 | [-45.8, 56.7] | 74 |
| raw v7.1 | moneyline | 83 | 33-50-0 | +2.71 | +3.3 | [-41.4, 66.7] | 79 |
| Main-tier as served | moneyline | 29 | 15-14-0 | -6.67 | -23.0 | [-51.3, 4.9] | 40 |
| LOOK-AHEAD candidate (close as base; not tradable) | spread / total / ML | 33 / 30 / 41 | 17-16 / 17-13 / 13-28 | -0.14 / +2.71 / -18.05 | -0.4 / +9.0 / -44.0 | | 48 / 50 / 40 |
| LOOK-AHEAD CONTROL (close, correction zero) | spread / total / ML | 23 / 11 / 37 | 10-13 / 5-6 / 12-25 | -3.80 / -1.37 / -16.56 | -16.5 / -12.4 / -44.8 | | 57 / 85 / 42 |

Bets by line source, close-fit / opener-fit: candidate spread 12 / 22, total 17 / 24, ML 23 / 18; control spread
3 / 28, total 3 / 24, ML 22 / 16.

Reading it:
- **Every ROI MDE is 28 to 94 points, so no row can confirm or reject anything.**
- **On spreads, the candidate (+4.5U) and its zero-correction control (+3.5U) are about level**, and so is the
  literal 50% rule (+1.7U). Whatever spread PnL exists comes from buying contracts priced off the line, not from the
  correction.
- **On totals, the line-based rules lose** (-12U each).
- **Opener-fit bets are stale-line bets.** 28 of the control's 31 spread bets and 24 of its 27 total bets used the
  CFBD opener, so they bet an older line against a newer Polymarket quote. They measure line movement after the
  opener, not a correction.
- **The candidate and control moneyline rows are not calibrated.** Their probabilities are a spread-to-moneyline
  conversion (keyed margin pmf at the line) that was never fit or calibrated on moneyline outcomes. Do not read the
  look-ahead control's -44.8% as a finding.
- **Raw v7.1 reproduces the challenger's numbers on these keys:** moneyline +2.71U on 83 bets matches
  `ncaaf_challenger_261127.md`. That checks the plumbing.
- **Served v5.2 itself** has only 2 to 5 settled first sightings per market. The challenger doc gives its as-served
  rows: Flat v5 spread +7.67U on 102 bets, total -11.89U on 104.

## Weekly gap (W2, descriptive)

| Week (2026 ESPN) | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| games | 99 | 86 | 75 | 71 | 60 | 58 | 7 | 59 | 56 | 57 | 65 | 71 |
| v7.1 minus close, margin MAE | +1.98 | +1.03 | +1.85 | +1.70 | +0.64 | +0.22 | +0.74 | +1.02 | +0.59 | +0.82 | +0.66 | -0.34 |
| close minus candidate, margin MAE | +0.03 | -0.11 | -0.01 | -0.03 | +0.05 | -0.04 | -0.02 | -0.00 | +0.01 | -0.02 | +0.05 | +0.03 |
| close minus candidate, total MAE | -0.00 | +0.12 | +0.16 | -0.06 | +0.03 | -0.14 | -0.13 | +0.08 | -0.09 | -0.12 | -0.25 | -0.24 |

- **v7.1's gap to the close is largest in weeks 1-4** (1.0 to 2.0 points) and smaller after. This bears on task (A).
- **The correction is flat in every week.**

## W3 fresh games (descriptive; challenger W3, read once before)

These are 62 games from 2026-11-21 to 11-27 that have an ESPN pre-kickoff capture line, a served projection and a
known conference flag. 59 of the 121 priced W3 games were dropped as NO_CALL because the conference flag was unknown.

| Model | Margin MAE | Total MAE | ML Brier |
|---|---|---|---|
| capture line (correction zero) | 10.06 | 10.79 | 0.163 |
| candidate (line + correction) | 10.07 | 10.76 | 0.165 |
| served champion as served | 10.47 | 11.15 | 0.175 |
| v7.1 | 10.76 | 11.42 | 0.183 |

Candidate vs line, margin: -0.009 [-0.183, 0.159] (date CI). Total: +0.027.

## What was not buildable point-in-time (not used)

- **Travel distance and time zones (N7 travel, tz):** the prior-season values come from CFBD venue context. No 2026
  CFBD venue context is held, and the 2026 ledger field has a different definition and coverage.
- **Weather:** the library holds no point-in-time prior-season weather, and observed weather was already
  NOT_WORTH_BUILDING.
- **Features that need new data:** N1-N6 play-by-play (task B), and V4 / N9 / N10 / N11 (2026 CFBD).
- **Features with no PIT source:** N8 QB, injuries and portal-in.
- **A timestamped decision-time line before 2026-11-15.** Only the untimestamped CFBD opener exists.

**Built and offered to the ideas:** v7.1 margin, total and SD; games played; the week bucket (V5 form); V7 pace x
points per drive and the frozen V7 head; FCS; neutral site; conference game; postseason; and rest, bye and short week
derived from walk kickoffs.

**Reached the 2026 read:** only the line-only subset (the line, |line|, rest, bye / short week, conference, FCS,
neutral, early season, postseason). Validation chose S_LINE and T_LINE over every v7.1-based idea.

**Parity:** on prior seasons, the research v7.1 path matches the phase-1 baseline export and library exactly (mu,
total and V7 deviation 0.0, 0 week mismatches).

## Recommendation (recommendation only)

**Do not build a "line plus correction" model for NCAAF from these inputs.**
- **Prior seasons:** with v7.1 and every PIT-buildable phase-1 feature, the best correction is worth 0.00 to 0.03
  points.
- **2026:** the selected line-only correction is worth nothing, below an MDE of 0.05 to 0.12 points.
- **Model-based corrections on 2026:** the existing evidence is the forward b cells (close plus the V5 / V7 head,
  about equal to the close). It is not this read.

The one structural signal is that v7.1 carries a little information early in the season, before ratings converge (the
ensemble weights and the weekly gap). Even there, it does not survive out-of-sample against the close. Any edge
would have to come from information the close does not price, such as task (B)'s new data, or from execution, task
(D). It will not come from re-weighting what v7.1 already knows.

## Deviations and disclosures

1. **The PnL base line is point-in-time, not the close.** The close is not known at the first-sighting quote time, so
   using it would be look-ahead. Close-based rows are shown only as LOOK-AHEAD.
2. **The CFBD opener has no timestamp.** That it was posted before each decision is an assumption. It fed 189 of the
   602 keys.
3. **Totals control.** v7's discretised total pmf is truncated at 0 points, so the zero-correction over probability
   sits within 0.12 points of 50% at the line, not exactly at 50%. The margin control is exactly 50%, which a test
   checks. The fits were frozen before this was noticed and were not refit.
4. **The "served (same rule)" PnL row** uses Main-tier ledger probabilities of whatever model was on Main at the time
   (`challenger.served_probs_w2` has no model filter). It is not v5.2-only. Accuracy uses the v5 engine replay for
   v5.2, as in phase 1.
5. **W3:** the week is set to 13 for all W3 rows (every kickoff is in season week >= 12, so only the 10+ bucket
   applies). 59 of 121 rows were dropped because the conference flag was unknown.
6. **GBM pickles** are kept in the gitignored `data/research/ncaaf_inv_linecorr_261127/gbm/`, with sha256 values
   pinned in the addendum. GBM was not selected for either market.
7. **Commit trailer:** the commits carry the harness trailer (Claude Opus 5.5), not the brief's Sonnet 5.5, as in
   phase 1.
8. **A dry run** of the full 2026 pipeline ran on synthetic outcomes (the line plus noise) before the claim. The real
   read happened once. The first addendum commit attempt was blocked by ruff, and nothing was read before it landed.

## Reproduction and commits

Code: `scripts/ncaaf_research/inv_linecorr_261127/linecorr.py`. Run its subcommands in this order: `discovery-rule`,
`build`, `discover`, `prior-check`, `coverage`, `rule`, `verify-pin`, `dryrun`, then
`run --opt-in <forward token>`.

| Commit | What |
|---|---|
| 4e27130f | Discovery rule (sha `77a5988b9a0d`), code, outcome-free build manifest |
| 7a2cb90b | Train fits and validation selection |
| c1d1a203 | One logged prior-holdout check |
| 5c073f81 | Addendum (sha `29f23451871171b8`), outcome-free coverage and MDE, tests (before any 2026 read) |
| df11d7fd | One logged 2026 read |

**Tests:** `tests/research/test_ncaaf_inv_linecorr_261127.py` (7 passed) covers:
- the pins;
- that the zero-correction control is 50% at the line;
- the feature arithmetic;
- the opt-in guard, which was shown to fail when the guard is removed;
- the one-read guard;
- the forward join with the opt-in token.
