# NCAAF forward read of the phase-1 pinned rules on settled 2026 games (quick-261127-fwd-ncaaf-forward-read)

Written 2026-11-27 from `outputs/ncaaf/forward_261127/forward_result.json` (one logged read,
2026-11-27T20:09:06Z, `read_log.jsonl`). Prices are in percent or cents only. **Nothing served, promoted, configured,
calibrated or written to a ledger or buyer state was changed, and this document recommends no such change.**

## Pins and order (all committed before the read)

| Step | Commit | What |
|---|---|---|
| Addendum + frozen fit | 370b8865 | `rule_forward_261127.json` sha `3df67b188bb8`, extends baseline `b7b84bb9a994`, feature lab `ab1c496a81b9`, structural `cded4f8ec9c9`; K = 2 (F1 V6-A confirmation, F2 ARM B vs ARM A), Holm |
| Coverage + MDE (outcome-free) | 037f1fa2 | `coverage.json` / `coverage.md` |
| Amendment A1 + tests | 34f9a7d9 | shuffle reference and derangement (sha `162eb8ca0d81`) |
| Amendment A2 + precheck | d70f044c | quote-contract identity for D4/D5, B0 Brier (sha `0645a27b4348`); `precheck.json` (outcome-free) |
| The read | ce9ebe76 | `forward_result.json`, `forward_card.md`, `read_log.jsonl` |

ARM B was added by the operator before any 2026 outcome join, so it is in the original addendum, not a later A2.
The phase-1 rule JSONs, stamps and guard code are unedited: all three phase-1 `verify-pin` commands pass, and the
phase-1 guard still refuses 2026 (`join_outcomes` raises `CurrentSeasonOutcomeError`; tested). 2026 outcomes were
read only through `forward_core.forward_outcomes` / `forward_scores`, which raise `ForwardOptInError` without the
explicit token.

Frozen fits: v7.1 is the committed `cfb_v71_spec.json` (stage 2 fit to 2022-11-11, not refit). The V6 beta
calibrator was refit on the phase-1 train window with the identical code and reproduced the phase-1 holdout exactly
(0.0086375 on n 1,642, difference 7e-18), then pinned (coefficients 0.00453 on log p, 0.05295 on -log(1-p),
intercept -0.06444).

Cohort: the 765 2026 v5-replay games with kickoff 2026-08-29 to 2026-11-21 (the v7.1 walk's 2026 rows: 764, no
no-calls). An ESPN core-odds line counts as the close only if it was fetched at least 5 hours after kickoff; 747 games
have one (the fetches stop at 2026-11-15, so the 2026-11-20/21 games have no close). Outcomes came from the pinned v5
replay rows (sha prefix `68caa21f`); `data/processed/ncaaf/games.jsonl` agrees on all 499 overlapping finals (0
margin and 0 total mismatches).

## Coverage and MDE first (outcome-free, committed before the join)

| Member | n | MDE (alpha / K, 80% power) | Reference | Label if not significant |
|---|---|---|---|---|
| F1 V6-A | 747 candidate rows | 0.0165 Brier | phase-1 holdout 0.0086 | INSUFFICIENT-N |
| F2 ARM B vs A | 747 rows, 12 weeks | 0.0001 Brier (2025 proxy SD) | smallest effect 0.0043 | NO-DIFFERENCE |

## Family verdicts (K = 2, Holm)

Shuffled plumbing (A1: within-week derangement, own-mean reference, 10 independent trials): 0 of 10 pass, OK.

| Member | n | Estimate | 95% CI | p | Holm p | MDE (realised) | Verdict |
|---|---|---|---|---|---|---|---|
| F1 frozen V6 cover Brier improvement over raw v7.1 | 737 (47 dates) | +0.0161 | [0.0083, 0.0229] | 0.00025 | 0.0005 | 0.0166 | **CONFIRMED-FORWARD (PROVISIONAL)** |
| F2 Brier(V6_A) - Brier(V6_B), ARM B vs ARM A | 737 (12 weeks) | +0.00018 | [-0.00036, 0.00066] | 0.48 | 0.48 | 0.0001 | **NO-DIFFERENCE** |

The pre-pinned Holm m = 4 sensitivity (adding the A-vs-B margin and total MAE p-values) gives F1 0.0010, F2 0.95;
the verdicts are unchanged.

**F1, what it means.** The frozen V6 is the phase-1 a_spread pass, and it holds forward: shrinking v7.1's push-excluded
P(home cover) at the ESPN close toward 50% (by 10.8 points on average) improves the cover Brier by 0.016. That is
larger than on the phase-1 holdout (0.0086), and the 2026 v7.1 sits farther from the close: mean |v7.1 - close|
4.78 points against 3.38, with corr 0.941 against 0.955 (precheck, outcome-free). As in phase 1, **this is
calibration, not edge**. It says v7.1's cover probabilities carry no usable information beyond the close and are
overconfident, so pricing them near 50% scores better. It changes no margin forecast and creates no bet: the
V6-calibrated v7.1 bets almost nothing at a Polymarket ask plus fee (D5). It is PROVISIONAL because the v7.1 holdout
read of 2026-11-22 already scored these 2026 games' v7.1 margins, and every lined window 2016-2025 was read before.
The two standard errors disagree, but the verdict holds under both:
- **Bootstrap:** the date-clustered CI implies an SE of about 0.0037.
- **Pinned MDE:** the outcome-free MDE (0.0166, using the phase-1 holdout design effect) implies about 0.0059. A
  dozen Saturdays carry most rows, so the cluster variance is noisy.
- **At the larger SE**, z is about 2.7, the one-sided p is about 0.003 and the Holm p about 0.006. That is still
  CONFIRMED.
- **Effect size:** an effect as small as the phase-1 holdout's (0.0086) would probably not have been detected at
  this n.

**F2 / ARM B, what it means.** This was a partial refit. The operator asked for the same model code refit weekly.
ARM B refits v7.1's stage 2 (the margin and total means), the total bucket SDs and the V6 calibrator once per 2026
week. It uses every called game of seasons <= 2025 plus every 2026 game settled at least 5 hours before the week's
first decision (0 in week 1, 692 by week 12). **The margin pmf (SD model and key multipliers) was not refit.** A
warm-started L-BFGS-B refit took 318 s and ended at its start point (nit 0) in the 2025 timing run, so ARM B holds the
pmf at ARM A's fit. That was pinned before the read.
- **Result: no difference** on the confirmatory metric. The CI half-width is about 0.0005, roughly a tenth of the
  0.0043 smallest effect of interest, so NO-DIFFERENCE is well supported (12 week clusters; the date-clustered CI is
  [-0.00045, 0.00074]).
- **The 2025 proxy underestimated the SE.** It sized the MDE at 0.0001 against a realised SE near 0.00026. The label
  is unaffected.
- **B0 also shows nothing.** B0 is ARM B's pre-season refit on <= 2025 only, held fixed all season, and splits the
  three extra prior seasons from the in-season refit. A - B0 is +0.00016 [-0.00014, 0.00043] and B0 - B is +0.00002
  [-0.00024, 0.00026].
- **MAE: no difference either** (descriptive). A minus B: margin +0.002 [-0.028, 0.032] points, total -0.048
  [-0.122, 0.025] points, n 764.

## Descriptive items

**D1. v7.1 vs v5.2 vs the close, 2026 (identical 747 lined rows, date-clustered 95% CI).** These rows are
out-of-sample for v7.1's fit (stage 2 to 2022-11-11, grid to 2024-11-14), but this is a second look at the outcomes:
the v7.1 holdout read of 2026-11-22 already scored these margins. PROVISIONAL.

| Points | v7.1 (A) | v7.1 (B) | v5.2 | ESPN close |
|---|---|---|---|---|
| Margin MAE | 12.889 | 12.884 | 13.682 | 11.867 |
| Total MAE | 12.895 | 12.944 | 12.876 | 12.251 |

- Margin: v5.2 minus v7.1 = +0.79 [0.21, 1.36], so v7.1 is better. v7.1 minus close = +1.02 [0.60, 1.38]. That gap
  is more than twice the phase-1 holdout gap (0.43).
- Total: v5.2 minus v7.1 = -0.02 [-0.29, 0.27], no difference. v7.1 minus close = +0.64 [0.32, 1.00].

**D2. The 16 structural rules on 2026 (descriptive; 52.75 cents all-in, C1 at no-vig + 1 cent + fee).** No rule
shows a lower bound above 0 at alpha 0.05/16.

| Rule | n | ROI % [95% CI] | Label |
|---|---|---|---|
| R1 spread FBS vs FCS | 125 | -28.7 [-42.7, -10.3] | NO-GO |
| R1 total FBS vs FCS | 125 | +6.2 [-5.2, 19.0] | NO-GO |
| R1 spread weeks 0-4 | 327 | +7.8 [-1.3, 20.8] | NO-GO |
| R1 total weeks 0-4 | 331 | -11.2 [-19.8, -3.4] | NO-GO |
| R1 spread low liquidity | 123 | -16.8 [-26.7, -4.4] | NO-GO |
| R1 total low liquidity | 123 | +3.3 [-19.3, 22.0] | NO-GO |
| R2 spread FBS vs FCS | 100 | +4.3 [-15.7, 21.2] | NO-GO |
| R2 spread weeks 0-4 | 231 | -6.4 [-15.4, 7.4] | NO-GO |
| R2 spread low liquidity | 79 | +8.0 [-12.0, 24.5] | INSUFFICIENT-N |
| C1 ML vs spread | 94 | +0.8 [-18.6, 18.7] | INSUFFICIENT-N |
| R1/R2 postseason (3 rules) | 0 | n/a | INSUFFICIENT-N |
| R1/R2 g5_vs_g5 (3 rules) | n/a | n/a | DATA-GAP (no 2026 CFBD games file; no conference proxy) |

The iid ROI MDE at these n is 18.6 to 38.1 points (`coverage.md`), so NO-GO means "no effect that large", not "no
effect".

**D3. Maker vs taker (phase-1 note, unchanged).**
- Taker break-even: 52.75% at 51 cents plus fee.
- Maker reference: 49% (fill at fair minus 1 cent, zero fee). The median maker-minus-taker gap is 7.53 ROI points
  over 24 rule rows.
- The maker fill is not assured, and adverse selection is ignored.
- Polymarket's API taker rebate (fee about 0.52 cents at 51 cents, through 2026-12-31) is unverified for this account
  and assumed in no verdict.

**D4. What was actually served: first-sighting rows with a verified executable quote, fee-netted.**
- Rows: earliest per tier, model, event, market and selection, with `decision_time_executable_quote`.
- Ask: recovered from the snapshot record by digest.
- Contract: graded on the contract the ask pays (A2).
- Scores: graded from local finals.

Most model-tier cells span fewer than 5 dates, so they carry no CI and should not be read as estimates. The cells
with 5 or more dates:

| Tier | Model | Market | n | Dates | All-in cents | ROI % [95% CI] |
|---|---|---|---|---|---|---|
| flat | cfb-structural-v5 | spread | 102 | 8 | 51.87 | +7.5 [-63.7, 20.7] |
| flat | cfb-structural-v5 | total | 104 | 8 | 52.11 | -11.4 [-49.9, -1.3] |
| flat | cfb-structural-v5 | moneyline | 96 | 8 | 71.40 | +3.0 [-31.0, 8.5] |
| main | cfb-structural-v5 | spread | 31 | 5 | 51.73 | +6.5 [-19.8, 28.6] |
| main | cfb-structural-v5 | total | 31 | 7 | 52.27 | -25.5 [-100.0, 1.9] |
| main | cfb-structural-v5 | moneyline | 17 | 6 | 66.72 | -14.7 [-35.7, 13.8] |

v5.2, the current champion, has served since 2026-11-24. It has almost no settled first sightings: Main 2 moneyline
and 2 spread rows, Flat 3 to 5 per market, all on 1 or 2 dates. The served chain (v2, v3, v4, v5, v5.2) is reported
per model_id in `forward_card.md` and never pooled. Skipped rows: 177 with no final yet, 28 without a snapshot record,
25 wrong-event quotes (below).

**D5. Each arm's v7.1 at the served Polymarket ask (descriptive).** 95 spread and 90 total first-sighting
opportunities on cohort events (2026-10-20 to 2026-11-21, 4 weeks).
- **Raw v7.1, betting when its probability beats ask plus fee:**
  - spreads: A 47 bets -26.6%, B 45 bets -23.4%;
  - totals: A 41 bets -29.9%, B 47 bets -26.6%.
- **V6-calibrated v7.1 (spreads):** A 17 bets -4.0%, B 13 bets -5.0%.
- **Paired B - A per opportunity:** about +0.02 on raw spreads, near 0 elsewhere. With 4 week clusters these CIs are
  not usable.

This is F1's point in money terms: raw v7.1 against a near-close price bets heavily and loses. The calibration cuts
the bets to a handful and the loss to about break-even.

## Quote identity check (confirms known, already-handled bugs)

Recovering each served row's ask from its snapshot record (outcome-free, `precheck.json`) shows this for the 1,113
first sightings:
- **1,056** priced on the right event and contract.
- **25 priced on a different game's quote.**
  - All are v3 rows on the 2026-10-24 slate. Examples: Oklahoma State v Colorado quoted from "Oklahoma vs. Mississippi
    State"; New Mexico v North Dakota State and two others from "New Haven vs. Central Connecticut State".
  - This is the bug `docs/DEBUG.md` (2026-11-22 entry) records as the "pre-32528f57 one-word team join". Its settled
    rows were archived that day.
- **4 priced on the other team's contract at the same line.**
  - One v2 row, 2026-10-21: NM State +3.5 stored at the Sam Houston +3.5 ask.
  - Three Flat rows, one each from v5, v6.2 and v7, on Arizona at Kansas State (kickoff 2026-11-22T00:00Z), created
    2026-11-21. They store Arizona +10.5 at the Kansas State +10.5 ask.
  - Both cases are the `_match_cfb_spread` team-label bug in the same `docs/DEBUG.md` 2026-11-22 entry. It was fixed
    on 2026-11-22; the three Arizona rows were voided by the operator, and v5 Main's edge gate kept the bug out of
    Main and the buyer.
  - D4 grades these rows on the snapshot contract, so their D4 numbers differ from the ledger's voided status.
- **28** with no snapshot record.

The independent check finds no case beyond those already documented.

**Erratum:** the commit message of 2771db1f says "3 after the 11-21 fix". That is wrong. The three Arizona rows were
created on 2026-11-21, before the 2026-11-22 quote-side fix, and are the known, voided case above.

## Deviations

1. **Amendments A1 and A2, both pinned and committed before the read.**
   - The dry runs on synthetic outcomes showed the phase-1 shuffle definition fails without any leak: against the
     frozen base rate it passed 6 of 10 trials. Two causes: within-date permutation leaves about 53 fixed points, and
     the shared A/B seeds double-count a chance pass.
   - The outcome-free precheck found the quote-contract problem above.
   - F1 also got a pre-read clarification: a significantly negative estimate is NOT-CONFIRMED, not INSUFFICIENT-N.
2. **ARM B is a partial refit:** the pmf was held at ARM A's fit (see F2).
3. **The cohort stops at 2026-11-21** (the v7.1 walk's last 2026 decision).
   - Closes exist only for games fetched after they finished, through 2026-11-15.
   - Later settled games (11-22 to 11-26) are in D4 only.
   - No new scraping was done, and the pre-kickoff capture was not substituted for a close.
4. **Outcomes come from the pinned v5 replay rows**, cross-checked against `games.jsonl`. Ledger grading uses
   `games.jsonl` finals (completed, both scores present).
5. **`clv_exclusions` is NCAAB-only**, so it is a no-op here, and no CLV was computed.
6. **Commit trailer:** the harness attribution trailer (Claude Opus 5.5) was used, not the brief's Sonnet 5.5, as in
   phase 1.
7. **The guard-removal demonstration touched real 2026 finals.** I removed the opt-in guard on purpose to show the
   tests fail without it. In that run, `forward_scores` read the real `games.jsonl` into the test process before the
   test redirected `SCORES`. Nothing was printed or scored, and the test now redirects `SCORES` too.
8. **The task-observer skill was not invoked** in this subagent run.

## Next step

**Nothing to change on the serving side from this read.**
- F1 confirms forward, PROVISIONALLY, that v7.1's spread cover probabilities are overconfident against the close.
  That is information for the operator's separate v7.1 / v7.2 decision, not a promotion case.
- ARM B (in-season refit) adds nothing measurable.
- The quote-identity check only confirms bugs already found, fixed and handled on 2026-11-22. Nothing new is owed.
