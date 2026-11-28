# ncaab-atlas vs the production NCAAB models: PnL and win rate on the same games, 2026-11-28

> **Correction (2026-11-28, later):** three 11-27 rows (Northeastern @ Northwestern spread and total, Penn State @ Mississippi State spread) were scored here against 0-0 player-box "finals" with empty points. Win/loss and PnL are unaffected (0-0 gives the same result as the real 65-61 / 63-68 scores on those bets), but the Northwestern total inflated every model's total MAE by about 0.2. The corrected numbers are in `ncaab_atlas_fixed_261128.md`.

Written for Vincent. You asked for this explicitly, for this one study, over the accuracy-only default. It is research
only: no ledger write, and nothing served changed. Prices are in cents; flat 1U means one unit of cost at the ask plus
the taker fee, 0.07 x p x (1 - p).

## The answer

**Nothing here makes money in a way the data can tell apart from luck.**

| Market | Best result | Comparison | Verdict |
|---|---|---|---|
| Total | Every model is near break-even or slightly losing | Production v6 on every game: -0.8% ROI. Atlas engine-only: -3.1% | NO-DIFFERENCE |
| Spread | Atlas engine-only broke even: 54.0% wins, 53.9% needed, +0.1% ROI | Production v7 lost -7.5% | Atlas better by +0.076U per game [-0.040, +0.194], but only 7 dates: INSUFFICIENT-N |
| Moneyline | Everything lost 12-21% | Atlas as pinned (-13.0%) about equal to production (-12.3%); atlas engine-only worst (-20.5%) | INSUFFICIENT-N |

**The honest problem with "atlas" on totals and spreads.**

- **As pinned, atlas has no side to bet.** Its centre is the posted line and its P(over) and P(cover) are exactly 50%, so
  arm C is NO BET on all 608 totals and all 300 spreads.
- **So the only atlas you can bet is the engine-only variant (arm D).** It is atlas's own team-strength numbers with the
  line ignored.
- **Arm D is not the line-anchored atlas.** On prior seasons arm D was less accurate than the line: margin error 9.07
  vs 8.86, total error 13.07 vs 12.76.
- **Its spread break-even here is 7 dates, not a skill.** On prior seasons the engine was worse than the line.

**How often the models disagree.** Atlas engine-only and production take opposite sides on:

| Market | Opposite sides |
|---|---|
| Total | 25% of games (150 of 609) |
| Spread | 18% (53 of 301) |
| Moneyline | 12% (15 of 123) |

The ledger's served pick (arm A) is the served model's own side on 93% of totals, 99% of spreads and 98% of
moneylines.

**No dropped games.**

- Every cohort game has a price: a real two-sided ask, else the ESPN-consensus proxy.
- Every arm bets every game in its market, except atlas-as-pinned on total and spread (by construction) and 2 games
  with no local final (1 total, 1 spread).
- Every day was read before by earlier phases, so all of it is PROVISIONAL.

## Arms

| Arm | What it bets |
|---|---|
| **A** production as served | the served ledger row's own selection (the earliest pre-tip flat row, same game keys as the accuracy comparison) |
| **B** production every game | the served model's side: over iff v6 mean > line; home iff v7 margin > line; home iff v7m P(home) > 50% |
| **C** atlas as pinned | moneyline home iff atlas P(home) > 50%; total and spread NO BET (P = 50% exactly) |
| **D** atlas engine-only | the pinned spec's engine-only mean and SD (no new fit): side with Phi((mean - line) / SD) > 50%; moneyline Phi((a + mean) / SD) > 50% |

## Total (608 games, 20 dates; 366 real ask, 242 proxy)

| Arm | Bets | W-L-P | Win rate [95% CI] | Break-even | Net U | ROI [95% CI] | Positive days |
|---|---|---|---|---|---|---|---|
| A served, all | 608 | 320-288-0 | 52.6% [48.3, 57.8] | 53.2% | -6.48 | -1.1% [-9.0, +8.4] | 9/20 |
| A, real ask | 366 | 196-170-0 | 53.6% | 53.5% | +0.32 | +0.1% [-11.3, +13.0] | 6/14 |
| A, proxy | 242 | 124-118-0 | 51.2% | 52.7% | -6.80 | -2.8% [-16.5, +11.5] | 4/9 |
| B v6 every game, all | 608 | 321-287-0 | 52.8% [48.3, 57.6] | 53.2% | -4.67 | -0.8% [-8.9, +7.9] | 9/20 |
| B, real ask | 366 | 196-170-0 | 53.6% | 53.5% | +0.32 | +0.1% | 6/14 |
| B, proxy | 242 | 125-117-0 | 51.7% | 52.8% | -4.99 | -2.1% | 3/9 |
| C atlas as pinned | 0 | - | NO BET on all 608 | - | - | - | - |
| D atlas engine-only, all | 608 | 314-294-0 | 51.6% [48.1, 55.2] | 53.2% | -18.73 | -3.1% [-9.5, +3.2] | 11/20 |
| D, real ask | 366 | 188-178-0 | 51.4% | 53.5% | -15.73 | -4.3% [-14.5, +5.7] | 8/14 |
| D, proxy | 242 | 126-116-0 | 52.1% | 52.7% | -3.00 | -1.2% [-6.4, +4.3] | 5/9 |

- **Same games for every betting arm:** A, B and D all bet all 608, so the intersection is all 608.
- **D minus B:** -0.023U per game [-0.085, +0.044], NO-DIFFERENCE.

## Spread (300 games, 7 dates; 285 real ask, 15 proxy)

| Arm | Bets | W-L-P | Win rate [95% CI] | Break-even | Net U | ROI [95% CI] | Positive days |
|---|---|---|---|---|---|---|---|
| A served, all | 300 | 149-151-0 | 49.7% [43.8, 55.1] | 53.8% | -22.46 | -7.5% [-18.3, +2.7] | 2/7 |
| A, real ask | 285 | 141-144-0 | 49.5% | 53.9% | -22.70 | -8.0% | 2/7 |
| A, proxy | 15 | 8-7-0 | 53.3% | 52.6% | +0.24 | +1.6% | 2/4 |
| B v7 every game, all | 300 | 149-151-0 | 49.7% [44.1, 55.1] | 53.8% | -22.47 | -7.5% [-18.1, +2.7] | 2/7 |
| C atlas as pinned | 0 | - | NO BET on all 300 | - | - | - | - |
| D atlas engine-only, all | 300 | 162-138-0 | **54.0% [49.6, 58.7]** | 53.9% | **+0.20** | **+0.1% [-7.8, +8.8]** | 2/7 |
| D, real ask | 285 | 154-131-0 | 54.0% | 54.0% | +0.03 | +0.0% [-6.5, +7.4] | 3/7 |
| D, proxy | 15 | 8-7-0 | 53.3% | 52.8% | +0.17 | +1.1% | 2/4 |

- **Intersection:** A, B and D all bet all 300.
- **D minus B:** +0.076U per game [-0.040, +0.194], Holm p 0.59. That is INSUFFICIENT-N: 7 dates, and 10 are needed.

## Moneyline (123 games, 7 dates; 121 real ask, 2 proxy)

| Arm | Bets | W-L-P | Win rate [95% CI] | Break-even | Net U | ROI [95% CI] | Positive days |
|---|---|---|---|---|---|---|---|
| A served, all | 123 | 67-56-0 | 54.5% [47.6, 58.4] | 63.7% | -18.38 | -14.9% [-24.1, -10.3] | 0/7 |
| B v7m every game, all | 123 | 69-54-0 | 56.1% [52.1, 59.8] | 64.0% | -15.11 | -12.3% [-15.8, -8.1] | 1/7 |
| C atlas as pinned, all | 123 | 71-52-0 | **57.7%** [47.4, 63.6] | 65.9% | -15.94 | -13.0% [-27.1, -2.7] | 2/7 |
| D atlas engine-only, all | 123 | 64-59-0 | 52.0% [44.2, 57.3] | 64.0% | -25.17 | -20.5% [-29.6, -13.3] | 0/7 |

- **Real ask vs proxy.** Real-ask rows are 121 of the 123 in every arm; the other 2 are proxy-priced (1-1 in every arm,
  -0.42U).
- **Intersection:** all four arms bet all 123.
- **Win rate vs break-even.** Atlas-as-pinned picks the winner most often (57.7%), but it backs favourites more, so its
  break-even is the highest (65.9%).
- **Paired differences:**

  | Comparison | Per game [95% CI] | Label |
  |---|---|---|
  | C minus B | -0.007U [-0.166, +0.102] | INSUFFICIENT-N |
  | D minus B | -0.082U [-0.182, +0.003] | INSUFFICIENT-N |

## Pre-registered family (K = 4, Holm; CIs clustered by game date)

| Member (per-game PnL, no bet = 0) | Difference [95% CI] | Holm p | Dates | Label |
|---|---|---|---|---|
| Total: D - B | -0.023 [-0.085, +0.044] | 1.00 | 20 | NO-DIFFERENCE |
| Spread: D - B | +0.076 [-0.040, +0.194] | 0.59 | 7 | INSUFFICIENT-N |
| Moneyline: D - B | -0.082 [-0.182, +0.003] | 0.25 | 7 | INSUFFICIENT-N |
| Moneyline: C - B | -0.007 [-0.166, +0.102] | 1.00 | 7 | INSUFFICIENT-N |

## How it was run

- **Pre-registered** in addendum `d1c62d41f4c1`, commit 7e9ebf2f, before any outcome was read. The addendum fixes the
  arms, the definition of D (pinned spec `f8e672e28ce1`, no new fitting), pricing, grading, metrics, the family and the
  null checks.
- **One logged read** in its own log, `outputs/ncaab/total_261128/pnl_read_log.jsonl`. The accuracy comparison's read is
  separate and already spent.
- **Pricing.** The real two-sided Polymarket ask is the latest snapshot at or before the served row's decision time.
  Only 3 total rows had one older than 30 minutes, and they were kept. Otherwise the price is the ESPN close consensus
  fair + 1c at the ESPN close line (the row line at 51c as a fallback). The side is chosen at the priced line.
- **Grading.** `model_prediction.pricing.grade_pick` on the local ESPN final scores, which are the finals the ledger
  settles on. 2 games had conflicting box sources and are ungraded.
- **Null and plumbing checks, all passed:**
  - **Plumbing.** grade_pick matched the sign of (actual - line) x side on every bet: 0 mismatches.
  - **Join orientation.** Correlation of actual with line was 0.48 for totals and 0.65 for spreads. It dropped to about
    0 under a within-date shuffle.
  - **False positives.** With the two arms' PnL swapped at random per game (20 seeds), 8.75% of tests came out
    Holm-significant. The stop line was 10%.
- **Two corrections made before the read,** both from a dry run on made-up scores written to a scratch log:
  - My first alignment check assumed a 50% win rate under a score shuffle. That is wrong for line-relative bets: a
    compressed model "wins" 56-64% under it. It was replaced by the join-orientation check.
  - A missing helper was fixed.
- **Files:**
  - `scripts/ncaab_research/total_261128/fm_pnl.py`;
  - `outputs/ncaab/total_261128/pnl_coverage.json` and `pnl_result.json`;
  - tests in `tests/research/test_ncaab_atlas_261128.py`: 33 passed, including a one-read guard with a mutation proof,
    an opt-in refusal, and grading orientation.
- **Commands:**

  ```
  .venv\Scripts\python scripts\ncaab_research\total_261128\fm_pnl.py build --allow-2027-history
  .venv\Scripts\python scripts\ncaab_research\total_261128\fm_pnl.py pin
  .venv\Scripts\python scripts\ncaab_research\total_261128\fm_pnl.py read --allow-2027-outcomes
  ```

  The read now refuses, because it is already logged.
