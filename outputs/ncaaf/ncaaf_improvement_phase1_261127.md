# NCAAF model improvement, phase 1: synthesis and verdict (quick-261127-3kq Task 4)

Written 2026-11-27 from the committed result files only. No statistic is recomputed here and no outcome was read for
this document. The only arithmetic is the Holm adjustment over p-values the cards already pin. Prior seasons only
(season <= 2025 and kickoff before 2026-08-01). Prices are in percent or cents only.

Inputs (all status **OK**):

| Stream | Result file | Rule | sha256 (first 12) | Status | Commits (pin, result) |
|---|---|---|---|---|---|
| A: inventory and baseline (Task 1) | `outputs/ncaaf/baseline_261127/baseline_card.json` | `ncaaf-baseline-rule-1` | `b7b84bb9a994` | OK | d937edd8, 70f98534 |
| B: feature lab (Task 2) | `outputs/ncaaf/feature_lab_261127/holdout.json` | `ncaaf-feature-lab-rule-1` | `ab1c496a81b9` | OK | 244171d3, b9c3ec03 |
| C: structural (Task 3) | `outputs/ncaaf/structural_261127/structural_card.json` | `ncaaf-structural-rule-1` | `cded4f8ec9c9` | OK | 7c94421d, 23bf8e7f |

Each rule_sha256 in the JSON matches its committed `.sha256` stamp. Each locked holdout was read exactly once
(`read_log.jsonl`: feature lab 2026-11-27T09:36:21Z, structural 2026-11-27T09:21:32Z). No stream is NOT-RUN.

**Nothing served or promoted was changed by this phase, and this phase recommends no such change.** Promoting v7.1 or
v7.2 is the operator's separate governed decision, and the open v7.2 promotion checkpoint is untouched.

## Verdict table

| Stream / cell | Rule sha (12) | Tests (K) | Holdout result | Verdict |
|---|---|---|---|---|
| A baseline: v5.2 and v7.1 vs the ESPN close | `b7b84bb9a994` | 0 (descriptive) | train and validation only | descriptive: v7.1 beats v5.2 and trails the close (see The baseline) |
| B improve-model, spread (a_spread) | `ab1c496a81b9` | part of K_h = 15 | V6 cover Brier +0.0086 [0.0035, 0.0144], bound at 0.05/15 = 0.0015; V2 and N4 MAE fail | **IMPROVES-MODEL-PROVISIONAL** (V6 only: calibration, not a better forecast; see Honest verdict) |
| B improve-model, total (a_total) | `ab1c496a81b9` | part of K_h = 15 | V6 over Brier +0.0051 [0.0001, 0.0102], bound at 0.05/15 = -0.0012 | **NO-IMPROVEMENT** |
| B improve-model, moneyline (a_moneyline) | `ab1c496a81b9` | part of K_h = 15 | nothing passed the validation screen | **NO-IMPROVEMENT** |
| B edge vs close, spread (b_spread) | `ab1c496a81b9` | part of K_h = 15 | nothing passed the validation screen | **NO-GO** |
| B edge vs close, total (b_total) | `ab1c496a81b9` | part of K_h = 15 | nothing passed the validation screen | **NO-GO** |
| C R1_spread_fbs_vs_fcs | `cded4f8ec9c9` | 1 of K_3 = 16 | 147 bets, hit 42.18%, net ROI -20.04% | **NO-GO** |
| C R1_total_fbs_vs_fcs | `cded4f8ec9c9` | 1 of 16 | 156 bets, hit 53.85%, net ROI 2.08% | **NO-GO** |
| C R1_spread_g5_vs_g5 | `cded4f8ec9c9` | 1 of 16 | 599 bets, hit 47.75%, net ROI -9.48% | **NO-GO** |
| C R1_total_g5_vs_g5 | `cded4f8ec9c9` | 1 of 16 | 599 bets, hit 52.09%, net ROI -1.26% | **NO-GO** |
| C R1_spread_weeks_0_4 | `cded4f8ec9c9` | 1 of 16 | 407 bets, hit 52.33%, net ROI -0.79% | **NO-GO** |
| C R1_total_weeks_0_4 | `cded4f8ec9c9` | 1 of 16 | 415 bets, hit 45.78%, net ROI -13.21% | **NO-GO** |
| C R1_spread_postseason | `cded4f8ec9c9` | 1 of 16 | 92 bets, hit 51.09%, net ROI -3.15% | **INSUFFICIENT-N** |
| C R1_total_postseason | `cded4f8ec9c9` | 1 of 16 | 92 bets, hit 51.09%, net ROI -3.15% | **INSUFFICIENT-N** |
| C R1_spread_low_liquidity | `cded4f8ec9c9` | 1 of 16 | 517 bets, hit 49.13%, net ROI -6.86% | **NO-GO** |
| C R1_total_low_liquidity | `cded4f8ec9c9` | 1 of 16 | 517 bets, hit 51.84%, net ROI -1.73% | **NO-GO** |
| C R2_spread_fbs_vs_fcs | `cded4f8ec9c9` | 1 of 16 | 89 bets, hit 55.06%, net ROI 4.37% | **INSUFFICIENT-N** |
| C R2_spread_g5_vs_g5 | `cded4f8ec9c9` | 1 of 16 | 256 bets, hit 50.00%, net ROI -5.21% | **NO-GO** |
| C R2_spread_weeks_0_4 | `cded4f8ec9c9` | 1 of 16 | 250 bets, hit 54.00%, net ROI 2.37% | **NO-GO** |
| C R2_spread_postseason | `cded4f8ec9c9` | 1 of 16 | 48 bets, hit 45.83%, net ROI -13.11% | **INSUFFICIENT-N** |
| C R2_spread_low_liquidity | `cded4f8ec9c9` | 1 of 16 | 257 bets, hit 52.14%, net ROI -1.15% | **NO-GO** |
| C C1_ml_vs_spread | `cded4f8ec9c9` | 1 of 16 | 65 bets, hit 63.08% at 59.41 cents all-in, net ROI 6.66% | **INSUFFICIENT-N** |

Totals: GO-PROVISIONAL **0** (every betting cell and rule). Stream B: 1 IMPROVES-MODEL-PROVISIONAL (a_spread, via V6),
2 NO-IMPROVEMENT, 2 NO-GO. Stream C: 0 GO-PROVISIONAL, **11 NO-GO, 5 INSUFFICIENT-N**. The commit message of 23bf8e7f
says 10 NO-GO and 6 INSUFFICIENT-N; that is a count erratum (T3 notes D14). The card and JSON are correct (11 and 5).

Stream C verdict price: 51 cents plus a 1.75-cent taker fee, 52.75 cents all-in (break-even 52.75%) for spreads and
totals; C1 is no-vig plus 1 cent plus fee per bet. Stream C MDEs at the realised n run from 12.17 to 58.07 ROI points
(alpha 0.05/16, 80% power), so a NO-GO there means "no effect large enough to detect", not "no effect".

## Global multiplicity

Holm over the 31 verdict tests the plan fixed up front: 15 holdout slots of Stream B (K_h = 15) plus the 16 Stream C
rules. p is each card's pinned one-sided p (`primary.p_one_sided` in holdout.json, `p_one_sided` in
structural_card.json). Stream B shortlisted only 4 candidates into its 15 slots; the 11 empty slots enter at p = 1.
That is the card's own convention: it reproduces the card's `holm_p_kh15` (V6 spread 15 x 0.0009998 = 0.0150; V6
total 14 x 0.0217 = 0.3044).

| Holm rank | Stream | Test | p one-sided | Holm-adjusted p (m = 31) | Card verdict |
|---|---|---|---|---|---|
| 1 | B | a_spread V6 (cover Brier) | 0.00100 | **0.031** (below 0.05) | IMPROVES-MODEL-PROVISIONAL |
| 2 | B | a_total V6 (over Brier) | 0.02174 | 0.652 | NO-IMPROVEMENT |
| 3 | C | R2_spread_fbs_vs_fcs | 0.26350 | 1.000 | INSUFFICIENT-N |
| 4 | C | C1_ml_vs_spread | 0.27775 | 1.000 | INSUFFICIENT-N |
| 5 | C | R2_spread_weeks_0_4 | 0.36425 | 1.000 | NO-GO |
| 6 | C | R1_total_fbs_vs_fcs | 0.39700 | 1.000 | NO-GO |
| 7 | B | a_spread N4 (margin MAE) | 0.45789 | 1.000 | NO-IMPROVEMENT |
| 8 | C | R2_spread_low_liquidity | 0.56750 | 1.000 | NO-GO |
| 9 | C | R1_spread_weeks_0_4 | 0.60000 | 1.000 | NO-GO |
| 10 | C | R1_spread_postseason | 0.60800 | 1.000 | INSUFFICIENT-N |
| 11 | C | R1_total_postseason | 0.62075 | 1.000 | INSUFFICIENT-N |
| 12 | C | R1_total_g5_vs_g5 | 0.65800 | 1.000 | NO-GO |
| 13 | B | a_spread V2 (margin MAE) | 0.65909 | 1.000 | NO-IMPROVEMENT |
| 14 | C | R1_total_low_liquidity | 0.68350 | 1.000 | NO-GO |
| 15 | C | R2_spread_postseason | 0.78825 | 1.000 | INSUFFICIENT-N |
| 16 | C | R2_spread_g5_vs_g5 | 0.82375 | 1.000 | NO-GO |
| 17 | C | R1_spread_low_liquidity | 0.95100 | 1.000 | NO-GO |
| 18 | C | R1_total_weeks_0_4 | 0.98475 | 1.000 | NO-GO |
| 19 | C | R1_spread_g5_vs_g5 | 0.99625 | 1.000 | NO-GO |
| 20 | C | R1_spread_fbs_vs_fcs | 0.99925 | 1.000 | NO-GO |
| 21-31 | B | 11 holdout slots with no shortlisted candidate (a_moneyline, b_spread, b_total and the unused a_spread / a_total slots) | 1 (by convention) | 1.000 | not scored |

Result: one test survives Holm at m = 31, a_spread V6, adjusted p 0.031. Nothing else is close.

Context charged but not folded into a second adjusted number:
- **The validation screen**: K = 71 (the plan budgeted 75; N8 QB continuity dropped at the pre-pin coverage rule,
  so 75 became 71). It ran on the validation window, a different sample, and only set the shortlist. A validation
  pass is never a verdict. For scale only: a Bonferroni count that also charged the 71 screen tests (m = 102) would
  put V6 at 0.102, above 0.05.
- **Prior reads of the same lined windows**: v6 residual (NO PICK), v6 market check / v6.1 / v6.2 (no edge), v7
  holdout (PASS vs v5 on outcomes, NO_MARKET_SKILL), v7.1 holdout (NOT_CONFIRMED), totals sources (weather and post-hoc
  QB NOT_WORTH_BUILDING, line movement INSUFFICIENT_DATA), v5.1 prereg. The feature-lab rule names them but does not
  restate their K ("see its rule file"), so no pinned number exists to add.
- The pinned bootstrap p-values are resolved in steps of 1/4001 (4000 resamples). V6's p is 4/4001.

That unquantified charge (screen plus prior reads of every lined window 2016-2025) is why the one survivor stays
PROVISIONAL.

## Honest verdict

**Nothing beat the close.** No new or improved feature made v7.1 a better forecaster of margin or total, and nothing
produced a betting edge against the ESPN close net of the taker fee, on any market, in any segment.

- **Model improvement (target a).** Every MAE candidate failed on the locked holdout. V2 (35-point margin cap) and N4
  (luck) passed the validation screen and then failed: V2 margin MAE 12.2947 vs v7.1 12.2919, N4 12.2906 vs 12.2919
  (n 1,691 candidate rows), improvements -0.0028 [-0.0173, 0.0124] and 0.0013 [-0.0168, 0.0198] points. The a_total
  calibration V6 failed its bound. The moneyline cell had no candidate pass the screen.
- **The one pass, a_spread V6, is not a better model.** V6 is a beta calibration of v7.1's P(home cover) at the ESPN
  close, fit on train. It improves holdout cover Brier by 0.0086 [0.0035, 0.0144] (bound at 0.05/15 = 0.0015; Holm
  0.015 over 15, 0.031 over 31). What it does: it moves v7.1's cover probability from a mean distance of 8.1 points
  from 50% to 0.7 points (totals V6: 7.3 to 1.2), close to a constant 50% at the close. So the pass says **v7.1's
  cover probabilities carry no usable information beyond the close**, and pricing them near 50% scores better. It
  changes no margin forecast (margin MAE unchanged), so the gap to the close is unchanged, and it creates no edge
  (both target-b cells NO-GO). It is labelled IMPROVES-MODEL-PROVISIONAL because the card's rule labels it so and
  every lined window was read before.
- **The remaining gap** (holdout, identical lined rows): margin MAE v7.1 12.2441, served v5.2 12.7676, ESPN close
  11.8115 (n 1,642); total MAE v7.1 12.8061, v5.2 12.9226, close 12.5849 (n 1,651). v7.1 trails the close by about
  0.43 margin points and 0.22 total points; no candidate closed any of that.
- **Edge vs close (target b).** No candidate in b_spread or b_total passed the validation screen (the best plain
  validation lower bounds were all below 0), so nothing reached the holdout. NO-GO.
- **Structural (Stream C).** 0 of 16 GO. 11 NO-GO, 5 INSUFFICIENT-N. Some point estimates are positive (R2 FBS-vs-FCS
  4.37%, C1 6.66%, R2 weeks 0-4 2.37%, R1 total FBS-vs-FCS 2.08%), with lower bounds of -14.81% to -28.70% at alpha
  0.05/16. They are noise at these sample sizes.
- **Caveat that applies to every v7.1 number:** no v7.1 number in the train or validation windows is out-of-sample.
  The train window lies inside v7.1's stage-2 fit window (to 2022-11-11). The validation window is fit sample up to
  that date and v7.1's grid-selection sample after it. September to November 2024 of the holdout is also inside
  v7.1's selection sample. All of this favours the v7.1 comparator, which makes the target-a test conservative for
  the candidates and flatters v7.1 against the close.

Information for the operator's separate v7.1 / v7.2 decision, not a recommendation: V6 shows that v7.1's spread
cover probabilities are overconfident relative to the close, by about 8 points of distance from 50%. Inference, not
tested here: served against Polymarket asks near the close, that would show as spread edges that are mostly noise. The inventory describes v7.2 as v7.1 plus a total shrink. Whether
its spread path is shrunk was not checked here.

## The baseline

From Task 1 (`baseline_card.md`, rule `b7b84bb9a994`, status OK). Train and validation windows only, K = 0,
descriptive. Split by complete Eastern dates over 8,746 prior-season games: train to 2022-09-17 (5,292), validation
2022-09-18 to 2024-09-07 (1,763), holdout about 2024-09-08 to 2026-01-20 (1,691; read by Tasks 2 and 3 only).

- **v7.1 beats the served v5.2 on forecasts.** Validation margin MAE v7.1 12.5591 vs v5.2 13.0126: v5.2 minus v7.1 =
  0.4535 [0.2222, 0.6718]. Total MAE 0.2521 [0.1011, 0.4232]. ML Brier 0.16531 vs 0.1732.
- **Both trail the ESPN close.** Validation spread MAE minus close: v7.1 +0.4411 [0.2164, 0.6686], v5.2 +0.9488.
  Total: v7.1 +0.3722 [0.1806, 0.5746], v5.2 +0.6135. Slope of each model on the close residual is not
  distinguishable from 0 (v7.1 spread 0.056 [-0.088, 0.225], total -0.046 [-0.251, 0.145]).
- **v7.1 trails even the CFBD opener** (2021 on). Validation spread: opener 12.3237, close 12.1635, v7.1 12.5821,
  v5.2 13.0341 (n 1,529). Total: opener 12.7029, close 12.5404, v7.1 12.8885 (n 1,533). Train (n 1,013 / 1,014):
  spread opener 12.5879 vs v7.1 13.3024; total opener 12.4265 vs v7.1 12.6099.
- **Fee-netted ROI at 52.75 cents all-in (validation)**, betting the model side at 3+ points off the close:
  - v7.1 spread: 774 bets, hit 51.29%, -2.76% [-8.27, 3.48].
  - v7.1 total: 753 bets, -4.83% [-11.63, 1.43].
  - v5.2 spread: 973 bets, -7.45% [-12.61, -1.86].
  - v5.2 total: 949 bets, -1.72% [-9.29, 4.90].
  - On train (in-sample for both models): v7.1 spread -6.19% [-10.07, -2.29] (2,510 bets); v5.2 spread -6.24%.
- **Holdout side rules (Task 3, descriptive, no CI, first look):** v7.1 spread 3+ points 742 bets -1.89%, 7+ points
  161 bets -1.09%. v5.2 spread 3+ points 978 bets -1.53%, 7+ points 377 bets -2.45%. v7.1 total 3+ points 699 bets
  -5.35%, 7+ points 112 bets +1.56%. v5.2 total 3+ points 762 bets -0.73%, 7+ points 171 bets +1.99%. Their iid ROI
  MDE at the K_3 alpha is 10.8 to 32.0 points (T3 notes D16); do not over-read the two positive total rows.
- **Fee and execution.** The taker break-even is 52.75%. The maker reference (fill at fair minus 1 cent, zero fee,
  49% break-even) is worth about 7.5 ROI points: the median maker-minus-taker gap is 7.53 points over 24 rule rows.
  The maker premise is unverified: a fill is not assured, and adverse selection is ignored (a resting bid fills most
  often when the price moves against it). Polymarket's fee page (Task 1 register) shows an API taker fee of
  0.0695 x p x (1 - p) with a 70% API taker rebate through 2026-12-31. That would make the fee at 51 cents about
  0.52 cents (all-in about 51.52 cents). Whether it applies to this account is unverified. It also expires before any
  2027 cohort. No verdict assumes it.
- Reproduction: v7.1 train_scores reproduced exactly (n 5,578, all diffs 0.0). v5 per-event check passed on 1,184
  prior-season events (0 mismatches).

## What is new versus already tested

From `scripts/ncaaf_research/FEATURE_INVENTORY_261127.md` (written before any outcome join) and the Task 2 holdout.

| Label | Operator-named features | Outcome here |
|---|---|---|
| **NEW, tested** | N1 pass/rush splits; N2 havoc and line proxies; N3 red zone, third/fourth down, points per scoring opportunity; N4 luck (fumble recovery, turnover margin vs expected, one-score record vs Pythagorean); N5 special teams and field position (reduced: no return yards); N6 EPA-style rate from a train-only EP model; N7 rest, bye, short week, travel, time-zone change, kickoff hour; N9 prior-season SP+ and preseason AP / Coaches rank; N10 coach tenure (spread only); N11 rivalry and motivation (spread only); N12 form EWMA, explicit SOS, rating connectivity | None passed the holdout. Only N4 reached it (a_spread), then failed (0.0013 [-0.0168, 0.0198]). No joint model J1/J2 was shortlisted. |
| **NEW, dropped (effectively DATA-GAP for prior seasons)** | N8 lagged QB continuity | Dropped at the pre-pin coverage rule: qb_starters starts in 2022, so the train seasons 2016-2021 have 0% coverage. |
| **IMPROVED, tested** | V1 recency half-life {15, 30, 90}; V2 points handling (margin cap {21, 28, 35}, garbage-filtered points); V3 per-team EB home edge; V4 FCS handling (opponent conference tier, prior FCS rank); V5 week-dependent margin calibration; V6 final-probability calibration (isotonic, beta); V7 multiplicative total (plays x points per drive) | V2 reached the holdout and failed. V6 passed in a_spread only, as calibration toward the close (see Honest verdict). The rest did not pass the screen. |
| **ALREADY-IN-v7** (not re-entered) | opponent-adjusted ridge efficiency; success rate; explosiveness; pace / plays; turnover rate; garbage-time filter; returning production; portal-out; recruiting / talent prior; EB prior shrink by games played (lambda grid already tested); implicit SOS | not retested |
| **ALREADY-TESTED-FAILED** (not re-entered) | observed weather; post-hoc QB flags; line movement (INSUFFICIENT_DATA, not failed on merit); v6 market residual | not retested |
| **DATA-GAP** | point-in-time injuries and starters; as-published returning production and portal-in; point-in-time weather forecasts (no retest owed); public betting splits; timestamped decision-time lines before 2026 | not testable on prior seasons |

## Data gaps and sources

From `scripts/ncaaf_research/SOURCE_REGISTER_261127.md`, probed 2026-11-27 with one public GET per endpoint.

- **CFBD quota:** 2,731 remaining before Task 1, **2,713 after** (19 calls; floor 2,300).
  - Task 2 made no CFBD calls (T2 notes D26).
  - Task 3 reused Task 1's CFBD cache (T3 notes D3). Its notes do not state a call count.
  - The quota is shared with CBBD and the concurrent NCAAB plan, so the current figure is not verified here.
- **CFBD values are current-revised** (`as_published_verified: false`): SP+, polls, priors, coaches and venues are
  not as-published. Portal-in is EXCLUDED because it leaks post-kickoff commitments.
- **Current-season-only sources (leaky, unusable for walk-forward):** ESPN rosters / depth charts; CFBD `/roster`
  (no as-of date); Action Network / Covers betting splits (no historical point-in-time archive). The Polymarket fee
  schedule is also current-only, but it is a cost input, not a feature.
- **DATA-GAP (not PIT, or current-revised model output):** CFBD `/ratings/elo` and `/ratings/fpi` (season-final);
  CFBD `/plays`, `/ppa/games` and `/stats/game/advanced` (current-revised; N2 and N6 were built from held ESPN plays
  instead); cfbfastR-data (current-revised); the ESPN predictor / FPI block (not held pregame; in-game win
  probability leaks); Sports-Reference and Massey (403 to automated GETs); 247Sports / On3 (redundant, no dated
  archive).
- **CAPTURE-PROPOSAL:**
  - **The Odds API historical odds.** Timestamped multi-book, PIT-BACKFILL from 2020. Paid; tier prices read from its
    pricing page: free 500 credits/month without historical; 20K credits $30/month, 100K $59, 5M $119, 15M $249.
    Historical calls cost 10 credits per region per market. Terms page UNVERIFIED.
  - **The Prediction Tracker:** 404 at the probed path; the historical-file URL must be found by hand.
  - **stats.ncaa.org:** FCS box stats; would need scraping; terms not read.
- **EXCLUDED-PRIOR-VERDICT:** Open-Meteo historical forecasts (weather already NOT_WORTH_BUILDING).
- **Held and used:** ESPN summary play-by-play 2016-2025 (2026 never opened); ESPN core odds closes (untimestamped;
  single book from 2024); CFBD games / venues / coaches / rankings / SP+ / lines.
- **Structural data limits:** ESPN and CFBD lines are closes with no quote timestamp, so no decision-time line exists
  before 2026. The 2014-2015 CFBD closes are confirmed never-read (Task 1), but ESPN play-by-play for 2013-2015 is not
  held, so v7.1 and the play-by-play groups cannot be backcast there without a crawl.

### OPEN ITEM for the operator (flagged, not investigated)

Polymarket's `market_type` "spread" and "total" pool the full-game markets with first-half, quarter and team-total
families. Task 3 found this when a pooled pass produced about 300k fake ladder violations, and it fixed its own
counts by parsing the family from `market_slug`. Two things still pool the families:
- the planning-section counts (spread 94,999 and total 74,273 rows);
- Task 1's inventory near-line ask and width table.

**Unchecked:** whether the live serving-side quote matching separates these families. A first-half spread can share
a line value with the full-game spread, so a full-game pick could be matched to a half or quarter quote. This phase
did not look at serving code. It is the operator's call whether to check it.

## Current-season rule compliance

Operator hard rule (2026-11-27): no fit, screen, holdout or outcome-based statistic touches a game of the 2026
season. Each prior_season_audit, quoted from the committed JSON:

| Result file | Outcome join n | max season | max kickoff (UTC) | current-season joins | Per-file audits |
|---|---|---|---|---|---|
| baseline_card.json (`b7b84bb9a994`) | 12,507 | 2024 | 2024-09-08T03:00:00Z | 0 | 9 guarded copies, max season kept 2025, max kickoff kept 2026-01-20T00:30:00Z |
| holdout.json (`ab1c496a81b9`) | 8,620 | 2025 | 2026-01-20T00:30:00Z | 0 | 41 files, max season kept 2025, max kickoff kept 2026-01-31T00:00:00Z (a season-end stamp on CFBD season files, before the cutoff) |
| structural_card.json (`cded4f8ec9c9`) | 8,746 (7,055 train and validation + 1,691 holdout) | 2025 | 2026-01-20T00:30:00Z | 0 | baseline_parquet, cfbd_games_meta, cfbd_lines: max season kept 2025, max kickoff kept 2026-01-20T00:30:00Z |

- The baseline's outcome join stops in 2024 because Task 1 scored only the train and validation windows.
- Every target-game outcome came through `join_outcomes` from the v5 replay rows (sha256 prefix `68caa21f0fc0f4e3`),
  which raises on any current-season event. The guarded copies dropped the known current-season rows at parse time
  (for example, 765 of 9,511 v5 replay rows, 2,830 of 31,066 team-game pbp rows, 731 of 9,364 ESPN lines).
- The 2026 live-ledger keys (932 first-sighting keys over the whitelisted columns) were **counted, never graded**.
  No result, pnl, score, closing or CLV field was read.
- **No CLV was computed on 2026 quotes.** The 2026 Polymarket snapshots appear only as outcome-free counts
  (`current_season_use: outcome_free_counts_only` in structural_card.json): two-sided share, width, cadence,
  trade-through and ladder-coherence counts.
- Task 4 itself opened no database and read no outcome.

## Exact next step

**On the prediction side: none. The market is efficient to our data.** Across 71 screened candidates, 4 holdout
candidates, 2 betting cells and 16 structural rules, nothing beat the ESPN close. v7.1 trails the close, and it trails
even the CFBD opener in both windows.

The plan's mechanical order would pick its first rule here: a_spread reads IMPROVES-MODEL-PROVISIONAL, so rule 1 would
name a shadow challenger, "v7.1 + V6 cover calibration". This document does not recommend that, because V6 is a
near-constant 50% at the close, adds no forecast skill and creates no edge (a deviation from the plan, recorded
below). The plan's third rule applies instead, because everything that could make money is NO-GO: name the single
most promising untested information source.

**The one source: The Odds API historical odds, as a prior-season backfill (2020-2025).**
- **Why this one.** It is the only register source that is PIT, untested and able to answer the question this phase
  could not: whether our model is closer than the market at the time we actually decide, rather than at the close.
  The earlier line-movement read was INSUFFICIENT_DATA, not a failure.
- **PIT status.** PIT-BACKFILL: timestamped multi-book snapshots. The register reports featured markets from
  2020-06-06 at 10-minute snapshots and 5-minute snapshots from September 2022. NCAAF-specific coverage is
  unverified.
- **Cost (read from its pricing page).** 20K credits $30/month, 100K $59, 5M $119, 15M $249. Historical calls cost 10
  credits per region per market. The credit count is not estimated here: per-game offsets (T-48 h to T-1 h) over
  staggered kickoffs scale with the number of kickoff slots, not with game dates. It is sized in the pinned rule
  before any spend.
- **Design.**
  1. Pin a new rule (for example `ncaaf-timestamped-lines-rule-1`) before any call. It holds the prior-season guard,
     the same split, and the tests below.
  2. Fetch multi-book spread and total lines at fixed offsets before kickoff (T-48 h, T-24 h, T-6 h, T-1 h) for the
     2020-2025 cohort.
  3. Test two things: v7.1's MAE against the line at each offset, and whether the move from the T-48 h line to the
     close predicts the close residual. That is the INSUFFICIENT_DATA read, re-run at full coverage.
- **Honest expected value: low.** v7.1 already trails the opener. Every 2020-2025 outcome window has been read, so any
  result is PROVISIONAL, and confirmation would need a new 2027 forward gate. Nothing touches the 2026 season.

**First action for the operator:** read The Odds API terms page (UNVERIFIED in the register), then decide yes or no
on one month of a paid tier for this research use ($59 for 100K credits or $119 for 5M, per the register). The
credits are sized in the pinned rule before any spend. No spend, capture job or rule is started before that decision.

Not chosen, and why:
- **The 2014-2015 backcast:** it confirms a GO, and there is none.
- **The maker resting-order paper cohort:** it is the largest lever seen here (about 7.5 ROI points of fee), but it is
  forward-only and its fill premise is unverified. It stays a 2027 proposal, with its design in
  `structural_card.md`.

## Deviations

From the brief and the plan:
- **First-sighting ledger baseline replaced.** Under the operator's hard rule, the brief's first-sighting ledger
  baseline became an outcome-free count of the 2026 ledger plus a historical walk-forward baseline of v5.2 and v7.1
  on prior seasons against ESPN closes.
- **`archived_two_sided_bbo` does not exist for NCAAF** (0 rows). The analog is `decision_time_executable_quote` from
  polymarket_us with timestamp_valid 'True' and reconstructed not 'True' (2,444 flat rows). It was counted, not
  graded.
- **v7.1, not v5.2, is the target-a verdict comparator.** Deltas against the served v5.2 are descriptive.
- **Next step departs from the plan's mechanical order** (rule 1 would have named a "v7.1 + V6" challenger). The
  reason is in Exact next step.
- **Holm convention.** The 11 Stream B holdout slots with no shortlisted candidate enter at p = 1, matching the
  card's `holm_p_kh15`.
- **Screen K is 71, not 75** (N8 dropped at the pre-pin coverage rule).

Upstream disclosures carried from the task notes:
- **T2 D22 (pre-pin):** while sanity-checking the library build, Task 2 printed the mean and standard deviation of
  every feature column. That included outcome-derived columns (V3 from prior-game v7.1 residuals, N4 from prior-game
  results). The plan allowed only coverage and null rates before the pin. N4 later made the a_spread shortlist and
  failed the holdout, so no verdict depends on it.
- **T2 D25:** the card's interpretation section (the 8.1 to 0.7 distance-from-50% figures) was added by hand after
  the single read, computed from predictions only.
- **T2 D8:** target-a probability shifts use a normal shift of v7.1's own probability, not a re-run of the keyed pmf.
- **T2 D27:** reduced forms were pinned before outcomes:
  - N5 has no return yards;
  - V4 uses a partial CFBD-to-ESPN team map;
  - N11's series flag covers 3 prior held seasons;
  - V7 is built as interaction terms;
  - the EP fit is capped at 400k of 1.32M train states.
- **T1 D15:** train-window numbers are in-sample for v7.1 and v5. The baseline paragraph uses the validation window.
- **T3 D9:** market-family pooling (the OPEN ITEM above).
- **T3 D14:** count erratum in the 23bf8e7f commit message (correct: 11 NO-GO, 5 INSUFFICIENT-N).
- **T3 D15:** C1 triggered 233 times on validation but only 65 on the holdout. The cause was not checked.
- **T3 D16:** the holdout baseline side rules carry no CI. They are first looks.
- **T3 D18:** the side-selection test is weak. The train-and-validation-only guarantee is structural in `run`.
- **Process:**
  - T1-T4 commits carry the harness attribution trailer (Claude Opus 5.5), not the orchestrator's Sonnet 5.5.
  - The task-observer skill was not invoked in these subagent runs.
  - The pre-commit framework's own stash-and-restore of unstaged files ran during the T2 and T3 commits; it
    restored cleanly.


---
**CORRECTION 2026-11-27 (later the same day):** this document and the phase-1 work state "no tests on settled 2026-27 games" as an operator rule. That was a misreading. The operator's words were "NO IM TELLING U TO TEST ON 26-27 SETTLED GAMES": the settled 2026-27 games are the intended forward test. The phase-1 results here use prior seasons only and are NOT a read of 2026-27. The forward read is in the matching *_forward_261127.md. Do not reinstate the ban.
