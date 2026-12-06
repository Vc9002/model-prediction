# NCAAF (A): is v7.1's 2026 gap to the close an early-season problem?

**Mostly yes. The gap is concentrated in weeks 1-4, and from week 5 on it cannot be told apart from prior seasons.**
Weeks 1-4 hold 79% of the excess. A smaller, undetectable excess of +0.18 points (week 5 on) may persist, and the
served v5 engine was also above prior early. On the same 2026 games
(weeks 1-12) the gap is 1.02 points. The pinned prior-season model expects 0.56 for that schedule, a 0.47-point
excess. That is higher than in all 9 reference seasons (their weeks 1-12 gaps run 0.39-0.80) and 3.1 between-season
SDs above the prior mean. Read once under addendum inv-weekly-1 r2 (sha `3c69dcb6`) at 2026-11-27T23:12:59Z.
Research only: nothing served, promoted, configured, calibrated, ledgered or buyer-related was changed.

## Served vs v7.1 vs candidate, early vs late (same games; N = 3 games of history, pinned on prior seasons)

"Early" means fewer than 3 games of history for at least one team (gpmin < 3); "late" means gpmin >= 3. The models:
- **Served:** v5.2, as the v5 engine replay.
- **Candidate:** `ncaaf-research-v71-v6-v7-candidate-261127`. Its margin and P(home win) are v7.1's, and its cover
  probability is V6-calibrated v7.1.

| Subset | Games (lined) | Margin MAE served / v7.1 = cand / close | RMSE served / v7.1 / close | Bias served / v7.1 / close | Served minus v7.1 MAE [95% CI date] | Cover Brier served / v7.1 / cand | ML Brier served / v7.1 |
|---|---|---|---|---|---|---|---|
| Early, gpmin < 3 (W2) | 262 (262) | 14.61 / 13.17 / 11.58 | 18.27 / 16.39 / 14.67 | +6.59 / -2.43 / +2.26 | +1.44 [-0.10, 2.58] | 0.309 / 0.273 / 0.250 | 0.109 / 0.104 |
| Late, gpmin >= 3 (W2) | 502 (485) | 13.29 / 12.80 / 12.02 | 16.35 / 15.87 / 15.11 | +0.27 / -1.27 / -0.15 | +0.49 [0.09, 0.82] | 0.269 / 0.263 / 0.250 | 0.206 / 0.192 |
| All W2 | 764 (747) | 13.74 / 12.93 / 11.87 | 17.05 / 16.06 / 14.96 | +2.49 / -1.68 / +0.70 | +0.82 [0.27, 1.37] | 0.283 / 0.266 / 0.250 | 0.173 / 0.162 |
| W3 fresh 11-21..11-26 (all gpmin >= 3) | 62 (62) | 10.47 / 10.76 / 10.06 | 13.47 / 13.39 / 12.89 | +1.29 / +0.70 / -0.41 | -0.29 [-0.95, -0.04] | n/a / 0.270 / 0.251 | 0.175 / 0.183 |

Notes on the table:
- **Close MAE and RMSE** are on lined games only; the margin MAEs on the left are over all games. Bias is actual minus
  predicted, in home-margin points.
- **W3** is PROVISIONAL: its outcomes were read under addendum-4, its line is the last ESPN pre-kickoff capture, and
  the served model has no cover probability at that line.
- **Late cover Brier:** v7.1 minus candidate +0.0126 [0.0054, 0.0201]; served minus candidate +0.0187
  [0.0058, 0.0310].
- **"Late" includes week 4.** With N = 3, 94% of week 4's games fall in the late bucket, and week 4 is the worst
  week 4 of the 10 seasons. See the week split below.
- **RMSE and bias** are on lined games only for all three models, which is why they differ slightly from the
  accuracy doc's all-games figures.
- **W3's date CI** rests on 4 dates, with 58 of the 62 games on 11-21, so it is as weak as the per-week CIs omitted
  below.

**Spread PnL** is 1 unit per first-sighting verified-quote key, at the recovered real ask, net of the 0.07 p (1 - p)
fee. A rule bets when prob - ask - fee >= 0. The table is descriptive: the ROI MDE is 38-65 points.

| Rule | Early, gpmin < 3 | Late W2 (weeks 9-12) | W3 fresh (weeks 13-14) | All |
|---|---|---|---|---|
| Served v5 / v5.2, same rule | no keys | 36 bets, 17-19, -3.44U, -9.6% [-41.3, 21.1] | 49, 31-18, +11.15U, +22.8% [-3.5, 50.2] | 85, +7.71U, +9.1% |
| v7.1 raw (CONTROL, correction neutral) | no keys | 47, 18-29, -12.52U, -26.6% [-51.9, 1.6] | 45, 25-20, +3.32U, +7.4% | 92, -9.21U, -10.0% |
| Candidate (V6 cover) | no keys | 17, 8-9, -0.69U, -4.0% | 17, 8-9, -0.79U, -4.6% | 34, -1.48U, -4.3% |

Notes on the PnL table:
- **No early comparison is possible.** All 198 graded verified-quote spread keys are on late games (gpmin >= 3).
  Every bet any rule placed falls in weeks 9-14, apart from one v7.1 bet in weeks 5-8 (lost, -1.0U).
- **Mean ask** is 47.7-50.6 cents.
- **Cross-check:** the totals match the challenger doc (candidate 34 bets -1.48U, served 85 +7.71U).

## The pinned test (K = 3, Bonferroni; 2026 excess vs the prior seasons' leave-one-season-out residual spread)

The excess is the gap minus the expected gap from the pinned E5 model: 0.296 + 0.110 * max(0, 4 - gpmin) + 0.028 *
FCS + 0.265 * non-conference, fit on 2017-2025. The prediction intervals are Student-t over 9 seasons.

| Member | Lined games | 2026 gap [95% CI date] | Expected | Excess [95% CI date] | z vs prior | 95% PI | Bonferroni PI | Verdict |
|---|---|---|---|---|---|---|---|---|
| Q1 weeks 1-12, all | 747 | 1.02 [0.60, 1.38] | 0.56 | **+0.47** [0.14, 0.75] | 3.1 | [-0.35, 0.36]: ABOVE | [-0.46, 0.47]: inside by 0.009 | **WITHIN-PRIOR** (borderline) |
| Q2 late, gpmin >= 3 | 485 | 0.72 [0.35, 1.10] | 0.38 | +0.33 [0.00, 0.68] | 1.4 | [-0.43, 0.53] | [-0.58, 0.68] | WITHIN-PRIOR (MDE 0.63) |
| Q3 early, gpmin < 3 | 262 | 1.59 [1.04, 1.99] | 0.88 | +0.71 [0.16, 1.09] | 1.4 | [-1.21, 1.21] | [-1.58, 1.58] | WITHIN-PRIOR (MDE 1.58) |
| FBS-FBS weeks 1-12 (descriptive) | 624 | 1.05 [0.61, 1.49] | 0.49 | +0.56 [0.19, 0.92] | 5.1 | [-0.24, 0.27]: ABOVE | [-0.32, 0.35]: ABOVE | ABOVE-PRIOR |
| FBS-FBS late (descriptive) | 464 | 0.69 | 0.37 | +0.32 | 1.5 | [-0.38, 0.48] | | WITHIN-PRIOR |

What the verdicts mean:
- **Q1 is decided in the third decimal.** It is ABOVE-PRIOR at 95% and inside the Bonferroni interval by 0.009
  points.
- **Q2 and Q3 cannot detect much.** WITHIN-PRIOR there means the test cannot distinguish 2026 from prior seasons,
  not that 2026 is normal. The intervals are 0.63 and 1.58 points wide.
- **It is not an FCS-opponent effect.** On FBS-vs-FBS games alone the excess is larger (z 5.1).

**Decomposition of the weeks 1-12 excess** (sum of per-game excess):
- **By week:** weeks 1-4 (331 games, 44%) carry **79%** of it: 274 of 348 excess points, 0.83 per game. Weeks 5-12
  (416 games) carry 21%, 0.18 per game.
- **By games of history:** early games (gpmin < 3; 262 games, 35%) carry 53% (185 excess points, 0.71 per game).
  Late games (485) carry 47% (162 excess points, 0.33 per game). The late bucket includes week 4: the 2026 gap is
  still 1.63 at gpmin 3 and 1.16 at gpmin 4, and settles only from gpmin 5.

**Served v5 engine, same pinned test (descriptive):** it also ran above prior early.

| Subset | v5 engine 2026 gap | Expected (v5 beta) | Excess | 95% PI verdict |
|---|---|---|---|---|
| Weeks 1-12 | 1.82 | 1.12 | +0.69 | ABOVE-PRIOR |
| Early, gpmin < 3 | 3.03 | 1.51 | +1.52 | ABOVE-PRIOR |
| Late, gpmin >= 3 | 1.16 | 0.91 | +0.25 | WITHIN-PRIOR |
| FBS-FBS weeks 1-12 | 1.26 | 0.90 | +0.36 | WITHIN-PRIOR |

Both engines are above prior early in 2026, so part of the early excess is common to them. It may come from the
season, such as a sharper early market or unusual early results. On FBS-vs-FBS games they part: v7.1's excess grows
(+0.56) while the v5 engine's shrinks (+0.36).

## When does the gap become indistinguishable? Week 5

The pinned rule takes the smallest week w such that the tail [w', 12] stays inside its 95% prior PI for every
w' >= w. Tails from weeks 1-4 are ABOVE-PRIOR; every tail from week 5 on is WITHIN.

| Tail from week | Lined games | 2026 gap | Excess | 95% prior PI | Verdict |
|---|---|---|---|---|---|
| 1 | 747 | 1.02 | +0.47 | [-0.35, 0.36] | ABOVE |
| 2 | 648 | 0.88 | +0.39 | [-0.38, 0.37] | ABOVE |
| 3 | 562 | 0.85 | +0.42 | [-0.25, 0.30] | ABOVE |
| 4 | 487 | 0.70 | +0.32 | [-0.25, 0.31] | ABOVE (by 0.01) |
| **5** | 416 | 0.53 | +0.18 | [-0.37, 0.42] | **WITHIN** |
| 6 | 357 | 0.51 | +0.16 | [-0.43, 0.45] | WITHIN |
| 8 | 292 | 0.56 | +0.22 | [-0.60, 0.51] | WITHIN |
| 10 | 177 | 0.40 | +0.06 | [-0.69, 0.46] | WITHIN |
| 12 | 56 | -0.34 | -0.67 | [-1.09, 0.69] | WITHIN |

From week 5 the half-widths are 0.4 points or more, so a remaining excess of about 0.2-0.3 points cannot be ruled out.
The excess point estimate is positive in 6 of the 8 weeks from 5 to 12.

## Weekly gap, 2026 vs prior seasons' same week (v7.1 MAE minus close MAE, lined games)

| Week | Lined | median gpmin | v7.1 MAE | close MAE | v5.2 MAE | 2026 gap | v5.2 gap | prior same-week gap mean (min / max, 9 seasons) | 2026 rank of 10 (1 = worst) | Expected | Excess (cell PI verdict) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 99 | 0 | 15.48 | 13.51 | 16.90 | 1.98 | 3.40 | 0.90 (-1.27 / 1.88) | **1** | 0.99 | +0.98 (within) |
| 2 | 86 | 1 | 12.29 | 11.26 | 15.32 | 1.03 | 4.07 | 0.61 (-0.58 / 1.47) | 2 | 0.88 | +0.15 (within) |
| 3 | 75 | 2 | 11.42 | 9.57 | 11.02 | 1.85 | 1.45 | 0.53 (-1.98 / 2.76) | 2 | 0.73 | +1.11 (within) |
| 4 | 71 | 3 | 13.23 | 11.54 | 13.95 | 1.70 | 2.42 | 0.65 (-0.24 / 1.24) | **1** | 0.57 | +1.13 (within) |
| 5 | 59 | 4 | 13.56 | 12.92 | 14.63 | 0.64 | 1.71 | 0.62 (-0.17 / 1.44) | 4 | 0.38 | +0.26 (within) |
| 6 | 58 | 5 | 11.66 | 11.44 | 12.55 | 0.22 | 1.11 | 0.49 (-0.39 / 1.08) | 8 | 0.36 | -0.14 (within) |
| 7 * | 7 | 5 | 10.52 | 9.79 | 10.50 | 0.74 | 0.71 | 0.57 (-0.38 / 1.47) | 5 | 0.41 | +0.33 (not comparable) |
| 8 | 59 | 5 | 11.58 | 10.56 | 11.91 | 1.02 | 1.35 | 0.57 (0.08 / 1.78) | 2 | 0.35 | +0.67 (within) |
| 9 | 56 | 6 | 11.82 | 11.23 | 12.12 | 0.59 | 0.89 | 0.31 (-0.36 / 1.55) | 3 | 0.33 | +0.26 (within) |
| 10 | 57 | 7 | 13.09 | 12.27 | 12.63 | 0.82 | 0.36 | 0.31 (-0.20 / 1.33) | 2 | 0.35 | +0.47 (within) |
| 11 | 64 | 8 | 13.29 | 12.62 | 13.66 | 0.66 | 1.04 | 0.35 (-0.21 / 1.12) | 3 | 0.34 | +0.33 (within) |
| 12 | 56 | 9 | 13.40 | 13.73 | 13.79 | -0.34 | 0.06 | 0.19 (-0.49 / 0.71) | 9 | 0.33 | -0.67 (within) |
| 13 (W3) | 61 | 10 | 10.78 | 10.11 | 10.48 | 0.67 | 0.38 | 0.35 (-0.21 / 1.21) | 3 | 0.35 | +0.32 (within) |

Notes on the weekly table:
- \* **Week 7 holds 7 games.** The 2026-10-17 Saturday slate is not in the v7.1 walk or the v5 replay cohort; this is
  outcome-free cohort metadata.
- **Other gaps in the data:** week 12 has 15 games without an ESPN close. One W3 game on 11-26 (week 14) is listed
  only in `result.json`; the single 11-20 W3 game is filed under week 13.
- **Per-week CIs are not shown.** Date-clustered bootstraps within one week rest on 2-5 date clusters and are
  degenerate; the pinned per-week yardstick is the cell PI, which is about +/-1 to 3 points wide.
- **Trend with week:** the 2026 gap falls by 0.14 points per week [-0.20, -0.05]. The prior per-season slope is -0.05
  (SD 0.09), so 2026 falls faster, consistent with an early-season problem, but it is within prior variation
  (z -1.0).

## By games of history and game class (2026 W2, weeks 1-12; prior reference 2017-2025)

| gpmin | 0 | 1 | 2 | 3 | 4 | 5 | 6-7 | 8-9 |
|---|---|---|---|---|---|---|---|---|
| Lined games 2026 | 93 | 91 | 78 | 77 | 75 | 76 | 129 | 128 |
| 2026 gap | 1.96 | 0.90 | 1.94 | 1.63 | 1.16 | 0.11 | 0.59 | 0.40 |
| Prior gap | 1.03 | 0.68 | 0.86 | 0.66 | 0.58 | 0.35 | 0.33 | 0.30 |

| Class | 2026 gap all (n) | Expected | Weeks 1-4 (n) | Weeks 5-12 (n) | Prior weeks 1-4 / 5-12 |
|---|---|---|---|---|---|
| FBS-FBS | 1.05 (624) | 0.49 | 2.00 (215) | 0.55 (409) | 0.80 / 0.41 |
| FBS-FCS | 0.89 (123) | 0.90 | 0.98 (116) | -0.55 (7) | 0.88 / 0.52 |
| Conference | 0.73 (392) | 0.33 | 1.81 (56) | 0.55 (336) | 0.45 / 0.36 |
| Non-conference | 1.34 (355) | 0.81 | 1.61 (275) | 0.43 (80) | 0.90 / 0.53 |
| FBS-FBS non-conference | 1.58 (232) | 0.77 | 2.06 (159) | 0.52 (73) | 0.92 / 0.53 |

**The 2026 early excess sits in FBS-vs-FBS games.** Their weeks 1-4 gap is 2.00 against a prior 0.80, while
FBS-vs-FCS is at its prior level (0.98 vs 0.88).

## Outcome-free mechanism check (committed in the coverage report before the read)

Mean |v7.1 margin - close| by week, 2026 vs the 2017-2025 mean:

| Week | 1 | 2 | 3 | 4 | 5 | 6 | 8 | 9 | 10 | 11 | 12 | 13 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026 | 8.27 | 7.20 | 5.77 | 4.84 | 3.98 | 3.66 | 3.20 | 2.76 | 3.31 | 3.13 | 2.83 | 2.96 |
| Prior | 5.89 | 4.78 | 4.80 | 4.00 | 3.86 | 3.18 | 2.76 | 2.76 | 2.67 | 2.79 | 2.91 | 2.72 |

- **v7.1 departed from the close far more than usual in weeks 1-3** (by 1.0-2.4 points). It was near the usual level
  in weeks 5, 9 and 12, but still 0.3-0.6 above prior in weeks 6, 8, 10 and 11.
- **The v5 engine** shows a smaller early elevation: weeks 1-3 are 6.89, 7.62 and 7.66 in 2026, against a prior 6.69,
  6.72 and 6.19.
- **The CFBD team-season prior file holds 2026 rows**, 221 teams with the same 40 fields as 2021-2025. So the early
  divergence is not simply a missing CFBD prior. Whether those rows are as-published (preseason) or current-revised
  was not checked: they are flagged current-revised for every season. This mechanism is a lead, not a finding.

## Prior-season discovery (`outputs/ncaaf/inv_weekly_261127/discovery.md`)

- **Week profile:** the prior seasons show the same shape every year. On 2017-2025 pooled, the gap is 1.14 in week
  1, 0.67-0.75 in weeks 2-4, 0.49-0.61 in weeks 5-8, 0.18-0.38 in weeks 9-13 and 0.88 in bowls. By gpmin it runs from
  1.03 at 0 to 0.20 at 10+.
- **Non-conference games** carry most of the early gap (weeks 1-4: 0.90 vs 0.45 conference).
- **Week 1 of 2016** is the v7.1 walk's cold start: its weeks 1-4 gap is 4.42, so 2016 is excluded from the
  reference.
- **Reproduction gate passed:** train gap 0.7342 (5,065 games) and validation gap 0.4411 (1,715), matching the
  baseline card.
- **Expected-gap model:** E5 was chosen from 8 pinned forms by validation MSE. Every form is within 0.11 MSE on a
  per-game variance of about 17, so the choice is weak; E3 (games played only) and E7 are near-equal.
- **N = 3** came from the validation rule: the smallest g whose tail mean gap is within 0.10 of the gpmin >= 8
  plateau.
- **Between-season yardstick:** the leave-one-season-out residual SD is 0.146 points (weeks 1-12), 0.198 (late) and
  0.497 (early).
- **In-sample caveat:** v7.1 stage 2 was fit on data through 2022-11-11, so 2017-2022 are in-sample for stage 2; the
  ratings walk forward. In the out-of-sample seasons 2023-2025 the weeks 1-12 gaps are 0.56, 0.62 and 0.39, inside
  the reference range.
- **K ideas = 11:** the 8 forms, the N rule, the 2016 exclusion, and the trend slope.

## Recommendation (recommendation only, no decision)

1. **Treat the 2026 gap as mainly a weeks 1-4 problem**, which holds 79% of the excess. The served v5 engine was
   also above prior early, so part of it is likely season-wide, not specific to v7.1. The lead to check is v7.1's
   preseason prior and its first 1-4 games of data. Options: an early-season shrink toward the market, and a recheck
   of the 2026 CFBD preseason inputs as published. Do not reshape the late-season model on this evidence.
2. **Expect a possible residual later in the season:** +0.18 points from week 5 on, +0.33 on gpmin >= 3 games
   (which include week 4). Neither is detectable (tail PI about 0.4; Q2 MDE 0.63). A full 2027 season would be
   needed to separate it from noise.
3. **Expect no early-season PnL evidence from 2026.** There are no verified Polymarket spread quotes on early games.
   Late-season spread results by rule are noise (ROI MDE 39-65 points).

## Protocol and disclosures

| Commit | What |
|---|---|
| df07bea7 | Prior-season discovery, addendum r1 (sha `3e519d55`), code and tests, before any 2026 read |
| cddcb3b5 | Outcome-free coverage, MDE and mechanism check under r1 |
| d0a8914c | Addendum r2 (sha `3c69dcb6`): strictly additive items (ML Brier, excess decomposition, week-cell flag), with the family, form, beta, N and PI levels unchanged; r1 was never read. Coverage regenerated, identical apart from the sha and timestamp |
| cf0bd997 | The one logged read (`read_log.jsonl`) and `result.json` |

- **Gates:**
  - Reproduction passed: v7.1 12.928, v5 engine 13.744, close 11.867, gap 1.021, n 764 / 747.
  - Shuffled-outcome check passed: a within-week derangement of the v7.1 margins passed 0 of 10 trials.
- **Earlier reads:** W2 and W3 games were read before, under addenda 3 and 4. This read is PROVISIONAL for every
  model comparison; the week, gpmin and tail questions are new.
- **Exposure during orientation:** a raw v7.1 walk file was printed, which showed one 2026 row's outcome (event
  401856804). That was before any pin, and it does not affect anything pinned.
- **Reuse:** the code imports the phase-1, forward and challenger modules unchanged (`scripts/ncaaf_research/
  inv_weekly_261127/`). Tests are in `tests/research/test_ncaaf_inv_weekly_261127.py`. Both guard tests were shown
  to fail with their check removed (the opt-in check, and the one-read log check), and `read.py` was then restored
  byte-exact (`verify-pin` OK).
- **Coverage commit message (cddcb3b5):** it says "no verified-quote spread key before week 9". The precise
  statement is that no key is on an early game, and one v7.1 bet falls in weeks 5-8.
