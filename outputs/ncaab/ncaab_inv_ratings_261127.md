# NCAAB investigation: team ratings, early-season priors and recency (quick 261127-inv-ncaab-ratings-recency)

Written 2026-11-27 from `outputs/ncaab/inv_ratings_261127/result_2027.json`. There was one logged read, at
2026-11-27T22:56:08Z, under addendum sha `cff92acba379`. The addendum, artifact, discovery and outcome-free coverage
were committed in `30f93ea9` before the read.

**This is research only.** Nothing is served or promoted, and no src/, config, calibrator, ledger or buyer-state file
was changed. Prices are in percent or cents.

## Bottom line

1. **On settled 2026-27 games, neither pinned candidate is more accurate than what is served.**
   - **Total.** The candidate is a blend of served v6 with a points O/D ratings engine that carries last season's
     ratings forward. It made MAE worse by **0.21 points [-0.40, -0.02]** on 495 games over 16 dates. The raw p
     is 0.026 and the Holm p (K = 2) is 0.052, so the label is NO-DIFFERENCE, leaning worse. RMSE is also worse
     (-0.30 [-0.57, -0.05]).
   - **Spread.** The candidate is served v7 plus a home-edge correction by games played. It is INSUFFICIENT-N: 254
     games over 6 dates, MAE -0.016 [-0.038, +0.007].
2. **On prior seasons, early season is the weak spot, but ratings can't close it.**
   - At fewer than 8 games played, served v7 trails the ESPN close by 0.31 points of margin MAE, against 0.12 at
     16 or more games. Totals trail by 0.71 against 0.30.
   - No carry-over, recency, Kalman, margin-cap or home-court variant beats served v7 margins on its own.
   - The best blend gains at most 0.01 points.
3. **Prior seasons do not support "train on this season weighted heavily", for margins at least.** On the clean
   comparisons (no recency decay), more carry-over was better:
   - a stronger prior (lambda 5 vs 2 games-equivalent): validation < 8 MAE 9.68 vs 9.91;
   - more of a team's own rating rather than its conference mean (rho 0.8 vs 0.5): 9.68 vs 9.73;
   - a slower Kalman (p0 16, q 0.02/day): 9.66, against 9.87 for the fastest.

   Caveats:
   - **The optimum is not bracketed.** Every best setting sits at the grid edge toward more carry-over, so the
     trend was still improving there.
   - **In-season recency decay is roughly neutral.** The pinned 30-day arm looked 0.23 worse, but it was
     confounded: it also decayed the season-end state that seeds next season's prior. With flat season-end
     finals, the 30-day arm is 9.682 vs 9.679 early (post-read check on prior seasons below).
   - **Margin capping at 20 is clearly worse** (+0.5).
4. **The one prior-season winner did not hold up on 2026-27.**
   - The total blend gained +0.13 [+0.01, +0.26] on the validation early subset and +0.10 [+0.05, +0.16] on the
     whole holdout (PROVISIONAL). It also gained on each prior season's early subset, but 2022-23 and early
     2023-24 are inside its beta fit window.
   - **Much of the prior-season gain was a level shift.** The engine's carried-forward scoring level sits below
     served v6, which runs high in most seasons. The post-read check shows the team-level part alone gains:
     - +0.09 on all validation games, -0.04 on validation < 8;
     - +0.11 on all holdout games, +0.14 on holdout < 8.
   - On 2026-27 the blend lowered the served bias (-2.01 to -1.25), yet MAE and RMSE got worse. So the
     team-level deviations from served were net harmful this season.
   - Reading: in 2026-27, last season's team ratings were worse information than the market line that served v6
     is anchored to early in the season.
5. **PnL: no rule's ROI is distinguishable from 0 or from the control.** This is descriptive.

## Served vs candidate on settled 2026-27 games (primary test set)

The cohort is the addendum-3 served cohort, one row per game, Eastern game days through 2026-11-26:

- spread: ncaab-spread-v7 rows from 2026-11-21 only;
- total: ncaab-total-v6.

Each candidate's probability uses the served scale and distribution around the candidate mean, at the row's own
line. In the change columns, > 0 means the candidate is more accurate.

| Market | Games / dates | Model | MAE | Change in MAE [95% CI] | Holm p | Verdict | RMSE | Bias (actual - predicted) | Brier (change [95% CI]) | Log-loss | Hit rate |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Spread (margin) | 254 / 6 | **Served v7** | 9.890 | - | - | - | 12.422 | -0.85 | 0.2508 | 0.6944 | 50.0% |
| | | Candidate `hca:venue` | 9.906 | -0.016 [-0.038, +0.007] | 0.187 | **INSUFFICIENT-N** (6 dates) | 12.430 | -1.00 | 0.2513 (-0.0005 [-0.0013, +0.0002]) | 0.6954 | 50.8% |
| Total | 495 / 16 | **Served v6** | 12.829 | - | - | - | 16.202 | -2.01 | 0.2486 | 0.6905 | 53.9% |
| | | Candidate `blend:t_pt_l5_r0.8_h30_mufix` | 13.034 | **-0.205 [-0.403, -0.023]** | 0.052 | **NO-DIFFERENCE** (raw p 0.026; leans WORSE) | 16.500 | -1.25 | 0.2515 (-0.0028 [-0.0073, +0.0014]) | 0.6966 | 54.7% |

- **Shuffled-outcome plumbing check.** I shuffled outcomes within each date (seeds 1-5, 10 tests). 0 of 10 passed,
  under the 10% stop.
- **Power (outcome-free, committed before the join).**
  - Total MAE MDE is about 0.31 points at 497 games (iid). The prior-season holdout effect was 0.10, so the total
    read could not have confirmed an effect that size.
  - Spread fails the 10-date minimum.

### By games played (min over the two teams, this engine's D1-vs-D1 counts)

**2026-27.** Every served game is in the < 8 bucket: the season is 3-4 weeks old, and games played run 0-7.

| Market | <8: games, served MAE -> candidate MAE, change [95% CI] | 8-15 | 16+ |
|---|---|---|---|
| Spread | 254, 9.890 -> 9.906, -0.016 [-0.038, +0.007] | 0 games | 0 games |
| Total | 495, 12.829 -> 13.034, -0.205 [-0.403, -0.023] | 0 games | 0 games |

**Prior seasons** (descriptive; the candidate's gain in MAE points by bucket, served - candidate):

| Market | Window | <8 | 8-15 | 16+ |
|---|---|---|---|---|
| Total candidate | validation 2023-12..2025-02 | +0.131 | +0.234 | +0.158 |
| Total candidate | holdout 2025-02..2026-04 (PROVISIONAL) | +0.130 | -0.028 | +0.137 |
| Spread candidate | validation | +0.008 | -0.001 | -0.000 |
| Spread candidate | holdout (PROVISIONAL) | +0.006 | +0.002 | +0.000 |

### Calibration (2026-27; bin: n, mean predicted % vs observed %)

| Bin | Total served v6 | Total candidate | Spread served v7 | Spread candidate |
|---|---|---|---|---|
| 20-30% | - | 6: 27.8 vs 50.0 | 3: 27.3 vs 0.0 | 2: 26.3 vs 0.0 |
| 30-40% | 7: 36.0 vs 57.1 | 20: 36.1 vs 45.0 | 40: 36.5 vs 47.5 | 39: 36.6 vs 48.7 |
| 40-50% | 180: 47.0 vs 39.4 | 203: 45.8 vs 40.4 | 89: 45.2 vs 43.8 | 85: 45.2 vs 41.2 |
| 50-60% | 255: 55.1 vs 50.6 | 196: 54.7 vs 51.5 | 90: 54.7 vs 40.0 | 91: 54.6 vs 40.7 |
| 60-70% | 53: 62.2 vs 49.1 | 68: 62.6 vs 51.5 | 29: 63.5 vs 48.3 | 34: 63.6 vs 50.0 |

### PnL, settled 2026-27 (descriptive only)

The keys are the addendum-1 first-sighting keys. Each is bought at the real archived two-sided ask, 1U flat, net of
the 0.07 x p x (1 - p) fee.

- The CONTROL uses the same bet rule as the candidate (probability - ask - fee >= 0) with the served probability,
  so any gap is attributable to the correction.
- The CI is clustered by date.

| Market (keys / dates) | Rule | Bets | W-L | Units net / gross | ROI net [95% CI] | ROI MDE |
|---|---|---|---|---|---|---|
| Spread (229 / 5) | Served as served | 229 | 115-113 | -14.23 / -7.05 | -6.2% [-16.1, +3.1] | 17 pts |
| | CONTROL (served prob rule) | 151 | 84-67 | +6.26 / +11.58 | +4.1% [-7.8, +22.2] | 21 pts |
| | CANDIDATE rule | 151 | 80-71 | -1.08 / +3.99 | -0.7% [-12.6, +19.1] | 21 pts |
| Total (205 / 12) | Served as served | 205 | 104-99 | -6.87 / -0.18 | -3.4% [-17.3, +15.3] | 18 pts |
| | CONTROL (served prob rule) | 156 | 76-79 | -10.19 / -5.19 | -6.6% [-22.7, +16.5] | 21 pts |
| | CANDIDATE rule | 144 | 70-73 | -9.70 / -5.11 | -6.8% [-22.6, +15.4] | 22 pts |

Paired candidate - control, per key (no bet counts as 0):

| Market | Units | Per key [95% CI] | Both bet | Candidate only | Control only |
|---|---|---|---|---|---|
| Spread | -7.34U | -0.032 [-0.045, -0.011] | 147 | 4 | 4 |
| Total | +0.48U | +0.002 [-0.073, +0.097] | 128 | 16 | 28 |

- **Spread.** The rules differ on only 8 bets. The -7.3U is the four candidate-only bets losing and the four
  control-only bets winning, over 5 date clusters. It is noise, not a finding.
- **Total.** No difference.

## Prior seasons: is early season the weak spot? (served vs the ESPN close, all cohort seasons)

The rows are the phase-1 library games with an ESPN closing line, seasons 2018-19..2025-26 (no 2020-21).

| Market | Games played (min) | n | Served MAE | ESPN close MAE | Served - close | Served bias (actual - served) |
|---|---|---|---|---|---|---|
| Margin | <8 | 10,835 | 9.48 | 9.17 | +0.31 | +0.41 |
| Margin | 8-15 | 9,971 | 8.90 | 8.73 | +0.17 | -0.20 |
| Margin | 16+ | 18,535 | 8.72 | 8.60 | +0.12 | -0.02 |
| Total (2022-23..2025-26) | <8 | 6,238 | 13.87 | 13.16 | +0.71 | -1.66 |
| Total | 8-15 | 5,741 | 13.47 | 12.93 | +0.54 | -1.87 |
| Total | 16+ | 10,972 | 13.20 | 12.90 | +0.30 | -0.21 |

**Early season is the weak spot.**

- Served loses 2.5 times more to the close on margin before 8 games than after 16.
- The early margin bias swings by season: +0.74 in 2024-25, +0.65 in 2025-26, but -0.85 in 2026-27 so far.
- The early total bias swings too: -4.0 in 2022-23, +0.7 in 2025-26, -2.0 in 2026-27.

**Ratings do not close the gap.** The close is better than served at every games-played level, and no rating
variant gets served to the close.

## Spec and protocol

**Engines.** These are new code, `scripts/ncaab_research/inv_ratings_261127/engine.py`. They are chained season by
season from 2016-17, and season s is seeded by season s-1's end state. Only D1-vs-D1 games are used, in discovery and
forward alike. A query on day D sees only games on Eastern days strictly before D, and the 2026-27 cut is the pinned
`history_cut_day` / `forward.pit_cut`.

- **Ridge (Massey) margin.**
  - Each team is shrunk toward m = rho x last-season rating + (1 - rho) x the mean last-season rating of its
    *current* conference, with strength lambda0 in games-equivalent. That is empirical-Bayes shrinkage: this
    season's weight is about n / (n + lambda0).
  - The home edge is one league term, shrunk toward last season's value (lambda 20). Neutral floors carry none.
  - Options: recency half-life in days, and a margin cap.
- **Kalman margin.** A per-team rating with season-start variance p0 around the same prior, process noise q per
  day, and observation sd 10.5. This is the faster/slower update alternative to Elo.
- **Points O/D ridge.** Points of each side = mu + O[offense] - D[defense] +- h/2, with the same carry-over prior on O
  and D, and the league level mu shrunk toward last season's. It gives a total and a margin. The `_mufix` arm freezes
  mu at last season's realised level.
- **Candidate forms.**
  - `solo` uses the engine mean as is.
  - `blend` is served + beta[bucket] x (engine - served), with beta per games-played bucket (0-3 | 4-7 | 8-15 | 16+).
    It is fit on TRAIN by no-intercept least squares and clipped to [0, 1]. Having no intercept means a season bias
    fix cannot be credited to the ratings.
  - `hca:venue` is served + gamma[bucket] x venue sign.
  - A missing engine input falls back to served.

**Selection.**

- Fit window: phase-1 TRAIN (< 2023-12-18).
- Choice: phase-1 VALIDATION (2023-12-18..2025-02-08), by MAE on games with min games played < 8, because 2026-27
  sits there.
- Gate: the date-clustered 95% lower bound of the gain vs served must be > 0. The gate result is recorded, and the
  candidate is read either way.
- Spread pick: `hca:venue`, gamma = [+0.52, +0.23, -0.26, +0.01] points by bucket. Gate failed: +0.008 [-0.012,
  +0.026].
- Total pick: `blend:t_pt_l5_r0.8_h30_mufix`, beta = [0.68, 0.58, 0.81, 0.56]. Gate passed: +0.131 [+0.007, +0.259].

**Confirmatory family.** K = 2 (spread margin MAE, total MAE), Holm, two-sided 5%, labelled INSUFFICIENT-N below 10
date clusters. Everything else is descriptive.

**Anchors and checks.**

- Served holdout MAE reproduces phase 1 (9.032 margin and 13.606 total, vs 9.031 and 13.606).
- The event margins match the phase-1 outcome join exactly.
- 2026-27 games-played counts match the phase-1 build of the same rows: 96.5% (home) and 95.9% (away) exact, mean
  absolute difference 0.04 games, on the 752 of 953 rows where phase 1 has a count (201 are NaN on the phase-1
  side).
- There are 0 reversed non-neutral rows, and 0 unrated served rows.

### Prior-season results for the two pinned candidates

| Candidate | Validation <8 MAE (served) | Validation all (served) | Holdout <8, PROVISIONAL (served) | Holdout all, PROVISIONAL (served) | Early-season gain by season |
|---|---|---|---|---|---|
| Total `blend:t_pt_l5_r0.8_h30_mufix` | 13.130 (13.261) | 13.032 (13.210) | 14.147 (14.277) | 13.502 (13.606), +0.104 [+0.047, +0.155] | 2022-23 +0.65, 2023-24 +0.16, 2024-25 +0.12, 2025-26 +0.13 |
| Spread `hca:venue` | 9.622 (9.630) | 9.050 (9.051) | 9.825 (9.831) | 9.030 (9.032) | -0.004 to +0.008 every season |

Caveats:

- Served v7's combiner was fit on 2022-23 and 2023-24, so served may be flattered there. The 2024-25 and 2025-26
  early reads carry the most weight.
- The total betas were fit on train rows from 2022-23 and early 2023-24 only. Served totals exist only from
  2022-23. That makes the 2022-23 (+0.65) and 2023-24 early gains partly in-sample.
- The moneyline was not scored. No moneyline arm was pinned, and the v7m cohort was not joined.
- **Stale-close filter.** It is inherited from the addendum-1 keys. It applies only to stored closes, and this
  read uses no close (no CLV).

## Post-read robustness checks (prior seasons only; descriptive, not pinned)

`scripts/ncaab_research/inv_ratings_261127/post_checks.py` writes
`outputs/ncaab/inv_ratings_261127/post_checks_prior_seasons.json`. It reads no 2026-27 data, and `engine.py` and the
pin are unchanged.

**(a) The recency confound.** The ridge engine has lambda 5 and rho 0.8 in every row. The `flat-finals` arm decays
in-season games with a 30-day half-life but seeds next season's prior from undecayed season-end weights.

| Arm | Validation <8 | Validation all | Holdout <8 | Holdout all |
|---|---|---|---|---|
| Served v7 | 9.630 | 9.051 | 9.831 | 9.032 |
| No decay | 9.679 | 9.069 | 9.886 | 9.063 |
| 30-day decay (pinned grid: season-end prior also decayed) | 9.912 | 9.179 | 10.152 | 9.163 |
| 30-day decay, flat season-end prior | 9.682 | 9.089 | 9.922 | 9.104 |

In-season recency decay is neutral to slightly worse. Almost all of the grid's +0.23 came from building next season's
prior out of the last month.

**(b) The total level decomposition** (pinned total blend; "team part" = the blend with its per-date mean shift
removed).

| Window | Mean actual - served | Mean frozen engine - served | Mean candidate - served | MAE served / candidate / team part | <8 MAE served / candidate / team part |
|---|---|---|---|---|---|
| Train | -1.79 | -2.71 | -1.81 | 13.549 / 13.198 / 13.392 | 13.966 / 13.565 / 13.866 |
| Validation | -1.49 | -1.82 | -1.25 | 13.210 / 13.032 / 13.123 | 13.261 / 13.130 / 13.298 |
| Holdout (PROVISIONAL) | +0.26 | -0.50 | -0.38 | 13.606 / 13.502 / 13.498 | 14.277 / 14.147 / 14.142 |

- **Train and validation.** About half the gain overall, and all of the < 8 gain, is the level shift: the frozen
  engine runs below served v6, which ran high.
- **Holdout.** The gain is all team-level, and the level shift worked against it.
- **2026-27.** The level shift helped the bias (-2.01 to -1.25), but MAE still got worse, so the team-level part
  hurt.

## Log of ideas tried

K = 88 candidates: 65 spread and 23 total. All are listed in `discovery.json`. "Validation <8" is MAE on validation
games with fewer than 8 games played; served is 9.630 (margin) and 13.261 (total).

| Family | n | Best variant | Validation <8 | Holdout all (PROVISIONAL) | Note |
|---|---|---|---|---|---|
| Ridge margin solo (lambda0 {2, 5} x rho {0.5, 0.8} x half-life {none, 30 d} x cap {none, 20}) | 16 | lambda 5, rho 0.8, no decay, no cap | 9.679 | 9.063 | stronger prior and more own-rating carry are better (best at the grid edge); the 30-day decay +0.23 is CONFOUNDED with a decayed season-end prior (flat finals: +0.003); cap 20 +0.5 worse |
| Kalman margin solo (p0 {16, 49} x q {0.02, 0.15}/day) | 4 | p0 16, q 0.02 (slow) | 9.662 | 9.051 | slow updates are best (at the grid edge); the fast ones are worst |
| Points O/D margin solo | 10 | lambda 5, rho 0.8, no decay | 9.675 | 9.061 | none beats served |
| Ridge / Kalman / points margin blends by games played | 30 | Kalman p16 q0.02 | 9.623 | 9.026 | gain at most 0.01 |
| Phase-1 library margin blends (V1 lambda 3, V2 half-life 8, V3 winsorised 20, V4 k 6) | 4 | V4 k6 | 9.631 | 9.034 | nothing |
| Home-edge correction by games played (`hca:venue`) | 1 | - | 9.622 | 9.030 | PINNED (spread); early home edge +0.5 points in prior seasons |
| Points O/D total solo (lambda0 x rho x half-life, + frozen-level arm) | 10 | lambda 5, rho 0.8, 30 d, frozen mu | 13.229 | 13.557 | a 30-day half-life helps totals slightly |
| Points O/D total blends | 10 | lambda 5, rho 0.8, 30 d, frozen mu | 13.130 | 13.502 | PINNED (total); a frozen last-season level beats the in-season level (13.210); much of its gain is a level shift (see the post-read checks) |
| Phase-1 library total blends (V1, V2, V4) | 3 | V4 k6 | 13.226 | 13.614 | small |

**Disclosure.** I added the `_mufix` (frozen league level) arm and the `hca:venue` arm after the first discovery
pass, on prior-season data only.

- `_mufix` was a decomposition, to see whether the total gain came from the in-season scoring level. It showed
  that the in-season level estimate did not beat last season's level. It does NOT show the gain came from team
  ratings: the frozen level itself runs below served. It then won the pre-declared selection.
- Both arms are counted in K, and the addendum was pinned after them.

**Not buildable forward.** Returning-production priors (phase-1 N12/N8) need 2026-27 player features, which do not
exist locally, so they were not tested. Opponent-adjusted box-score efficiency is phase-1 V1, already in the library
and tested here as a blend: nothing.

## Recommendation (no action taken)

- **Do not promote or shadow-wire either candidate.**
  - The total blend failed its forward read, leaning worse.
  - The spread home-edge correction is within noise everywhere.
- **For early-season accuracy, the remaining gap is to the market, not to a better rating engine.**
  - No grid setting beats served v7 margins on its own. The carry-over trend was still improving at the grid
    edge, though, so a stronger-prior engine was not ruled out (prior seasons only).
  - The early-season gap is the line knowing more about roster turnover.
  - The early totals gap is mostly a season-level scoring bias that changes sign between seasons.
- **If anything is revisited**, the promising direction from prior seasons is:
  - stronger, not weaker, prior-season carry-over;
  - roster-continuity information to set the prior strength per team. This needs 2026-27 player features first.

## Files

- Code: `scripts/ncaab_research/inv_ratings_261127/engine.py`, `inv.py` and `post_checks.py` (prior seasons only). Tests:
  `tests/research/test_ncaab_inv_ratings_261127.py`.
- Pin: `scripts/ncaab_research/inv_ratings_261127/addendum_inv_ratings_261127.json` and its `.sha256` (verify with
  `python scripts/ncaab_research/inv_ratings_261127/inv.py verify-pin`).
- Outputs, all in `outputs/ncaab/inv_ratings_261127/`:
  - `discovery.json`, `inv_ratings_candidate.json`, `features_2027_manifest.json`, `coverage_mde.json`;
  - `read_log.jsonl`, `result_2027.json`.
- The 2026-27 feature parquets live in `data/research/ncaab_market/inv_ratings_261127/`, which is untracked. Their
  sha256 values are pinned in the addendum.
