# ncaab-atlas: can its own engine beat the line? (fix attempt), 2026-11-28

Written for Vincent. This is research only. Nothing served changed, nothing was written to the ledger, and no
real-money action was taken. Prices are in cents.

## The answer

**No. With the data stored locally, no version of atlas's own engine predicts results better than the posted line.**
It did not manage it on prior seasons, and it did not on the 2026-27 games.

1. **I built a better engine, but it is still worse than the line.**
   - **What was tried.** 31 engine candidates, on prior seasons only:
     - ridge blends of all 39 stored rating engines (opponent-adjusted, carry-over priors, conference shrinkage,
       recency half-lives);
     - ridge and gradient-boosted models on about 190 pre-game box-score features (four factors, tempo, trend
       windows, rest, travel, schedule density, form, previous-game availability, roster continuity);
     - per-team home court;
     - a blend of the line with the engine.
   - **The best one that can actually run on 2026-27 data** improved atlas's own engine:

     | Measure | Old engine | New engine | Line |
     |---|---|---|---|
     | Spread error, validation / holdout | 9.07 / 9.05 | 8.97 / 8.98 | 8.86 / 8.85 |
     | Total error, validation / holdout | 13.07 / 13.56 | 12.99 / 13.45 | 12.76 / 13.20 |
     | Moneyline log-loss | - | about 0.005 better than the old engine | - |

     The new engine is still worse than the line every time.
   - **The line + engine blend came closest:** +0.008 points on spread, with a CI spanning 0. It is not adopted.
2. **The new engine is pinned as atlas's engine-only part.** The spec is `dc287c08befd`. It is used only when a game has
   no line, and it is the bettable "atlas engine-only" arm. Atlas's line-anchored prediction is unchanged (still the
   line).
3. **On the 2026-27 games** (one pre-registered read), the fixed engine is no more accurate than production and
   no more profitable. Nothing is distinguishable from noise. Spread and moneyline have only 7 game dates.
4. **The missing-factors study's new candidates** (altitude, roster turnover, conference tier mismatch, very early
   rating, top-7 player out, team home-court residual) were tested the same way, 24 tests in all. Nothing was
   adopted. Altitude helped the spread engine on validation (+0.005 points), but it is missing on 37% of 2026-27 games
   (inputs had to cover at least 90% of them), so it cannot run.
5. **The data gaps are what would be needed to beat the line:**
   - dated injury reports and starting lineups;
   - referee crews;
   - coaching changes;
   - 2026-27 roster, height and experience data;
   - outside power ratings or the AP poll for 2026-27.

   None is stored locally, and getting them would mean new scraping.

## Fixed engine vs production on the same 2026-27 games

Accuracy is measured on every game where every model predicted.

| Market (games, dates) | Measure | Production | Atlas line-anchored | Old engine (D) | **Fixed engine (D2)** |
|---|---|---|---|---|---|
| Total (609, 20) | Mean absolute error | 12.96 | **12.81** | 13.18 | 12.96 |
| | Bias (actual - prediction) | -1.65 | -0.53 | -0.02 | +0.68 |
| | Inside own 68% / 95% range | 75.9 / 97.0% | 70.6 / 95.7% | 70.6 / 95.6% | 70.3 / 95.6% |
| Spread (301, 7) | Mean absolute error | 10.11 | **10.08** | 10.12 | 10.15 |
| | Winner-correct | **69.4%** | 68.1% | 69.1% | 68.8% |
| | Inside own 68% / 95% | 62.5 / 95.0% | 64.8 / 92.7% | 62.8 / 93.4% | 63.1 / 93.4% |
| Moneyline (123, 7) | Win log-loss | 0.667 | **0.654** | 0.690 | 0.678 |
| | Brier | 0.239 | **0.235** | 0.249 | 0.244 |
| | Winner-correct | 56.1% | 57.7% | 52.0% | **60.2%** |

**PnL and win rate.** All bets are flat 1U of cost at the ask plus the fee 0.07 x p x (1 - p), on every game in the
cohort. The real-ask / proxy split is in `read3_result.json`.

| Market | Arm | Bets | W-L | Win rate [95% CI] | Break-even | Net U | ROI [95% CI] | Positive days |
|---|---|---|---|---|---|---|---|---|
| Total | A production as served | 609 | 321-288 | 52.7% [48.4, 57.9] | 53.2% | -5.59 | -0.9% [-8.9, +8.6] | 10/20 |
| | B production every game | 609 | 322-287 | 52.9% | 53.2% | -3.77 | -0.6% [-8.8, +8.1] | 10/20 |
| | C atlas as pinned | 0 | NO BET (P = 50%) | - | - | - | - | - |
| | D old engine | 609 | 314-295 | 51.6% | 53.2% | -19.73 | -3.2% [-9.6, +3.0] | 11/20 |
| | **D2 fixed engine** | 609 | 323-286 | 53.0% [49.8, 56.7] | 53.4% | -4.97 | -0.8% [-6.6, +5.7] | 10/20 |
| | D2, real ask only | 367 | 204-163 | 55.6% | 53.8% | +11.44 | +3.1% [-5.4, +11.4] | 8/14 |
| | D2, proxy only | 242 | 119-123 | 49.2% | 52.8% | -16.41 | -6.8% [-15.0, +2.5] | 3/9 |
| Spread | A served | 301 | 150-151 | 49.8% | 53.8% | -21.56 | -7.2% [-18.2, +3.3] | 2/7 |
| | B every game | 301 | 150-151 | 49.8% | 53.8% | -21.58 | -7.2% [-17.8, +3.3] | 2/7 |
| | C atlas as pinned | 0 | NO BET | - | - | - | - | - |
| | D old engine | 301 | 163-138 | 54.2% | 53.9% | +1.10 | +0.4% [-7.5, +9.2] | 2/7 |
| | **D2 fixed engine** | 301 | 152-149 | 50.5% [48.3, 53.2] | 53.8% | -18.10 | -6.0% [-10.1, -0.8] | 1/7 |
| Moneyline | A served | 123 | 67-56 | 54.5% | 63.7% | -18.38 | -14.9% | 0/7 |
| | B every game | 123 | 69-54 | 56.1% | 64.0% | -15.11 | -12.3% | 1/7 |
| | C atlas as pinned | 123 | 71-52 | 57.7% | 65.9% | -15.94 | -13.0% | 2/7 |
| | D old engine | 123 | 64-59 | 52.0% | 64.0% | -25.17 | -20.5% | 0/7 |
| | **D2 fixed engine** | 123 | 74-49 | 60.2% [45.2, 71.3] | 65.0% | -8.39 | -6.8% [-29.4, +11.9] | 2/7 |

**Pre-registered family** (K = 6, Holm; CIs clustered by game date). A positive number means the fixed engine (D2)
is better.

| Member | D2 vs production [95% CI] | Holm p | Dates | Label |
|---|---|---|---|---|
| Total error | +0.000 [-0.314, +0.322] | 1.00 | 20 | NO-DIFFERENCE |
| Margin error | -0.036 [-0.381, +0.157] | 1.00 | 7 | INSUFFICIENT-N |
| Win log-loss | -0.011 [-0.049, +0.022] | 1.00 | 7 | INSUFFICIENT-N |
| Total PnL per game (D2 - B) | -0.002U [-0.087, +0.078] | 1.00 | 20 | NO-DIFFERENCE |
| Spread PnL per game | +0.012U [-0.096, +0.158] | 1.00 | 7 | INSUFFICIENT-N |
| Moneyline PnL per game | +0.055U [-0.187, +0.264] | 1.00 | 7 | INSUFFICIENT-N |

**How often the fixed engine and production take opposite sides:**

| Market | Opposite sides | Production right | Fixed engine right | Net U, production vs fixed engine |
|---|---|---|---|---|
| Total | 153 games | 76 | 77 | -8.35 vs -9.55 |
| Spread | 100 games | 49 | 51 | -8.28 vs -4.79 |
| Moneyline | 23 games | 9 | 14 | -3.82 vs +2.89 |

All of these games, the date-by-date cumulative net units and every game are in
`ncaab_atlas_fixed_games_261128.md`.

## Problems found and how they were handled

1. **Fake 0-0 finals.** The missing-factors study found that three 11-27 rows had player-box files marked Final with
   empty points: Northeastern @ Northwestern (spread and total) and Penn State @ Mississippi State (spread).
   - **What my reads did.** My two earlier reads (accuracy and PnL) scored these as 0-0.
   - **The PnL effect is zero.** On those three bets 0-0 gives the same win or loss as the real scores, 65-61 and 63-68.
   - **The accuracy effect is real.** The Northwestern total counted as an error of about 147 points for every model.
     That inflated the earlier total MAE by about 0.2 for every model (13.19 / 13.03 there, against 12.96 / 12.81
     here). It barely moved the differences between models.
   - **The ledger graded all three correctly,** from its own stored scores: Penn State 68-63 spread away = win;
     Northwestern 65-61 spread home = loss, total under = win. Nothing in the ledger was changed.
   - **What this read did instead.** It accepts a final only if both teams scored more than 0, from the ledger's
     settled score and/or the ESPN box. The three rows took the ledger score. 1,019 rows agreed in both sources.
     Saint Mary's @ UCLA, which had no local final before, now has the ledger's. No conflicts, and no exclusions.
   - **The earlier docs carry a correction note at the top.**
2. **A first fixed spec (`10c1cfd8fb70`) was withdrawn before any read.** An outcome-free check of the 2026-27 inputs
   found four placeholder columns (roster-match share and previous-season presence flags), equal to 0 on every
   2026-27 row. They pushed the engine total about 15 points high. They were dropped, the engine was refit and
   re-pinned (`dc287c08befd`), and the gates kept their result.
3. **The first read of addendum `7c5c2ea4fa49` crashed** (a missing join column). It crashed after its log line was
   written and before any score was printed, scored or saved.
   - **The fix** was disclosed and re-pinned as `54da960d140e`. The old log line is kept.
   - **One more disclosure.** A dry run of the fixed join touched the ledger's stored scores only to count where each
     final came from. No score or result was printed.
4. **The pre-declared null check flagged STOP, because of a bug in the check itself.** The plumbing comparison
   compared full-precision PnL with the earlier CSV's 4-decimal values.
   - **Recomputed from the two saved files at their common precision** (no re-join):
     - 1,028 unchanged games;
     - 0 result mismatches and 0 net-unit mismatches for arms A-D (`read3_plumbing_recheck.json`).
   - **The other checks passed.** The actual result tracks the line (correlation 0.50 total, 0.65 spread), and the
     random-swap null gave 5% significant against a 10% stop line.
   - **The numbers above stand, but they are reported with this caveat.**
5. **The holdout has been used as a gate several times** this session, so it is now a selection set, not a clean
   test. Every 2026-27 day is PROVISIONAL.

## What was tried on prior seasons (K disclosed)

| Step | K | Result |
|---|---|---|
| Engine candidates E0-E4: ridge blends, ridge / GBM on library features, per-team home court | 28 | none beats the line; ridge on engines + library beats the old engine |
| Line + improved engine blend | 2 | +0.008 spread, -0.003 / +0.008 total: CI spans 0, not adopted |
| Moneyline from the improved engine | 1 | beats the old engine-only moneyline, worse than the line-implied (-0.004 / -0.006) |
| Servable refit (inputs covering at least 90% of 2026-27 rows, placeholders dropped) | 4 alphas x 2 | beats the old engine on validation and holdout; adopted as engine-only |
| Missing-factors candidates, location + improved engine | 24 | only altitude passed (spread engine, validation); not servable; nothing adopted |
| Earlier pre-game factor search (`fm_factors.py`) | 81 | nothing adopted |

**Ideas not built:**

- a possession-based efficiency engine (the library's per-100 four factors stand in for it);
- a recency grid beyond 0 / 30-day half-lives;
- an SD by in-game state, which is not pre-game information.

## Files and commits

- **Code** in `scripts/ncaab_research/total_261128/`: `fm_engine2.py`, `fm_engine_freeze.py`, `fm_missing.py` and
  `fm_read3.py`.
- **Specs:**
  - old: `spec_full_261128.json`, `f8e672e28ce1`, unchanged;
  - new: `spec_atlas_engine_261128.json`, `dc287c08befd`, which records what it supersedes and the withdrawn
    `10c1cfd8fb70`.
- **Results** in `outputs/ncaab/total_261128/`:
  - `engine2_*.json`;
  - `engine_freeze.json`;
  - `missing_factors_test.json`;
  - `read3_coverage.json`;
  - `read3_result.json`;
  - `read3_per_game.csv`;
  - `read3_plumbing_recheck.json`;
  - `read3_log.jsonl`.
- **Commits:**

  | Commit | What |
  |---|---|
  | 50f90744 | engine work |
  | 78e61f2d | re-pin and pre-registration |
  | 48d7afe9 | amendment after the crash |
  | edfdadd6 | the read, the docs and the per-game export |
