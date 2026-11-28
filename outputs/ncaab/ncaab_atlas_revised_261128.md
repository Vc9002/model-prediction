# ncaab-atlas revisited, using why the bets lose, 2026-11-28

Written for Vincent. This is research only. Nothing served changed, nothing was written to the ledger, and no
real-money action was taken. Prices are in cents.

## The answer

**I tried every lead that was new and testable. None of them gives atlas an honest opinion against the line on prior
seasons, so the model's predictions are unchanged.**

- **No new spec and no fifth read.** The specs stay `f8e672e28ce1` (line-anchored) and `dc287c08befd` (engine). A read
  of the same models on the same games would only reprint read 4, so I did not run it. Its table is below as the
  standing comparison.
- **What did change is the shadow logger.** From 11-29 onward it records the fixed engine's own mean, SD and
  probability for every upcoming game, next to the line-anchored prediction. Games that settle later can then be
  scored fresh, on days nobody has looked at.
- **One logger bug is fixed.** A total logged before its line existed was locked with no probability for good. In the
  replay, 42 of 58 totals were in that state.

What was done with each finding:

| Finding | What I did | Result |
|---|---|---|
| 1. Served total v6 over-predicts by about 1.9 points and leans over | Checked atlas on the 2026-27 inputs, outcome-free | Line-anchored atlas has no lean by construction: its point is the line and P(over) is exactly 50%. **The fixed engine does lean:** on the 2026-27 cohort its total sits 1.0 point under the line (median P(over) 48.6%). On prior early-season games, out of sample, it sat 0.2 points over. That points to a serve-time shift, not a real signal. It affects only the engine-only arm and the no-line fallback. Flagged, not fixed: there is no prior-season evidence to fit a correction on |
| 2. Served cover/over probabilities are overconfident; atlas sits at exactly 50% | Designed the opinion as a calibrated deviation from the line, allowed only where prior seasons show it is real. Gated on over/cover log-loss (at your request this time; the accuracy build used MAE), on validation and then holdout | Nothing passed in 16 tests, so atlas's opinion stays zero. That is the honest answer: no stored signal moves the line's probability reliably |
| 3a. Repeat-team misses (Siena, Tennessee Tech) | New: an online team residual against the line. For each team, the shrunk mean of its past games' result minus line, updated after each game day, with shrink 10 or 30 games | Spread +0.004 MAE [-0.004, +0.012], total +0.003 [-0.003, +0.009]: noise. Prior-season record at the 51c proxy: -1.9% and -3.9% ROI |
| 3b. Neutral-site tournament misses (Michigan) | New: the improved engine's deviation from the line, on neutral games only | Spread +0.002 [-0.004, +0.009]. **Total -0.004 [-0.008, -0.000]: worse** |
| 3c. Altitude | New: a static venue-elevation table (home floor at 4,000+ ft, and continuous elevation). It now covers 99.6% of games, against 63% before | Spread 0.000. Total +0.003 / +0.009 MAE, CI spans 0. Proxy record: total alt-home +3.2% ROI on 373 bets, which is noise |
| 3d. Faster early-season updates | Already covered by the 39-engine blend (lam0 2 vs 5, Kalman speed, recency half-lives) in the fix-the-model study | Not re-run |
| 3e. SD from rating uncertainty | New SD terms: 1/sqrt(games + 1), and the absolute engine-minus-line disagreement | Neither passed on validation NLL |
| 3f. Roster turnover / returning minutes | Tested on prior seasons in the missing-factors pass and failed. The 2026-27 columns are unbuilt, so it cannot run on this season either | Not re-run |
| 4. Engine-minus-line signal in a regime | New: the improved engine's deviation overall, early season, neutral and conference games | All inside noise. Spread overall +0.005 MAE [-0.003, +0.014]; conference +0.005 [-0.001, +0.011]; early -0.003. Prior-season proxy record: every regime loses after price (-1.6% to -9.4% ROI) |

- **K for this pass:** 23 (location, SD and moneyline, gated on MAE / NLL / win log-loss) + 16 (probability-only,
  over/cover log-loss) = 39.
- **Holdout confirmation never ran,** because nothing passed validation.

**Why bets lose, in one line.** The line already contains everything this stored data knows. The served models
disagree with the line mainly because they are miscalibrated (v6 over-predicts), not because they know more. Every
attempt to give atlas its own opinion either washes out or loses after the 51c price on prior seasons.

## The standing comparison (read 4, same games, flat 1U; PROVISIONAL)

These games have now been read with outcomes seen at least **7 times** in logged reads that include 11-27:

- the focus full cohort;
- the atlas accuracy read;
- the atlas PnL read, plus its descriptive per-game re-join;
- read 3;
- read 4;
- the missing-factors read.

That excludes one read-3 attempt that crashed before seeing anything. The days up to 11-26 were also read by at least
13 more logged reads in earlier phases.

| Market | Arm | Bets | W-L | Win rate [95% CI] | Break-even | Net U | ROI [95% CI] |
|---|---|---|---|---|---|---|---|
| Total (609) | A production as served | 609 | 321-288 | 52.7% [48.4, 57.9] | 53.2% | -5.59 | -0.9% [-8.9, +8.6] |
| | B production every game | 609 | 322-287 | 52.9% | 53.2% | -3.77 | -0.6% [-8.8, +8.1] |
| | C atlas as pinned (= this revision) | 0 | NO BET (P = 50%) | | | | |
| | D2 atlas fixed engine | 609 | 323-286 | 53.0% | 53.4% | -4.97 | -0.8% [-6.6, +5.7] |
| | D3 engine + new data | 609 | 327-282 | 53.7% | 53.4% | +2.56 | +0.4% [-5.4, +6.8] |
| Spread (301) | A production as served | 301 | 150-151 | 49.8% | 53.8% | -21.56 | -7.2% [-18.2, +3.3] |
| | B production every game | 301 | 150-151 | 49.8% | 53.8% | -21.58 | -7.2% |
| | C atlas as pinned | 0 | NO BET | | | | |
| | D2 fixed engine | 301 | 152-149 | 50.5% | 53.8% | -18.10 | -6.0% [-10.1, -0.8] |
| | D3 engine + new data | 301 | 151-150 | 50.2% | 53.8% | -20.20 | -6.7% |
| Moneyline (123) | A production as served | 123 | 67-56 | 54.5% | 63.7% | -18.38 | -14.9% |
| | B production every game | 123 | 69-54 | 56.1% | 64.0% | -15.11 | -12.3% |
| | C atlas as pinned (= this revision) | 123 | 71-52 | 57.7% | 65.9% | -15.94 | -13.0% [-27.1, -2.7] |
| | D2 fixed engine | 123 | 74-49 | 60.2% | 65.0% | -8.39 | -6.8% |
| | D3 engine + new data | 123 | 71-52 | 57.7% | 64.9% | -13.82 | -11.2% |

**Real ask vs proxy, and the per-game export.**

- The real-ask / proxy split, accuracy, and every game side by side are unchanged from read 4.
- Per-game files: `ncaab_atlas_newdata_261128.md` and `ncaab_atlas_newdata_games_261128.md`, plus `read4_per_game.csv`.
- That export already holds every arm of this revision, so it was not regenerated.

## Shadow logger (fresh games from 11-29)

- **What each row now carries.** On top of the line-anchored prediction: `engine_mean`, `engine_sd`, `engine_prob` and
  the engine spec sha (`dc287c08befd`).
- **Inputs.** It uses the same library feature builder and median imputation as the read-3 build.
- **Replay check** (dry run at 11-27 15:00Z, to a scratch log):
  - 144 rows logged;
  - engine values present on every row;
  - on the 24 rows whose history cut matched read 3, the engine mean matched to under 1e-13 at the median.
  - **A few differ by up to 1.2 points**, because the live path takes "conference game" from the two teams' 2025-26
    conferences. Upcoming games have no ESPN event flag. Disclosed.
- **NO_CALL_NO_LINE keys now stay open** until a run sees the line. The new test shows the probability row is then
  logged once and the key closes.
- **No scoring happens in the logger.** Run it after each daily forecast run on a game day:

  ```
  .venv\Scripts\python scripts\ncaab_research\total_261128\fm_shadow_logger.py --allow-2027-history
  ```

## How it was run

- **Code:**
  - `scripts/ncaab_research/total_261128/fm_revise.py` (`discover` and `prob-gate`);
  - `fm_engine_live.py`;
  - the logger and slate changes.
- **Results:** `outputs/ncaab/total_261128/revise_discovery.json` and `revise_prob_gate.json`. They hold every test,
  its validation CI, and the prior-season 51c proxy record.
- **Prior seasons only.**
  - The improved engine's deviation is out of sample everywhere: train rows are leave-one-season-out within the fit
    window, and evaluation rows come from a fit on the fit window only.
  - No threshold or rule was chosen on any 2026-27 outcome.
  - No 2026-27 outcome was read in this pass.
- **Tests:** 36 pass, including the NO_LINE re-log test. ruff is clean.
