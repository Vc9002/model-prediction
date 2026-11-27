# NCAAB forward read of the phase-1 pinned rules on settled 2026-27 games (quick 261127-fwd-ncaab-forward-read)

Written 2026-11-27 from `outputs/ncaab/forward_261127/forward_result.json` (one logged read, 2026-11-27T19:50:43Z).
Prices are in percent or cents only.

**Bottom line.** Every phase-1 passer is **INSUFFICIENT-N** on the settled 2026-27 games. There are only 202-228
first-sighting rows per member, spread across 5-12 game dates, and confirming the phase-1 effect sizes would need
1,347-6,141 rows. None of the point estimates is negative enough to argue against the phase-1 result, and none is
large enough to confirm it. The walk-forward refit (ARM B) is **NO-DIFFERENCE** against the frozen fit. Nothing
served, promoted, calibrated or bought was changed.

## Protocol and seal spend

- **Operator go-ahead** (2026-11-27, verbatim): "NO IM TELLING U TO TEST ON 26-27 SETTLED GAMES". Phase 1 had
  read the earlier message as a ban.
- **Seal spend.** Protocol 261120 sealed season 2027 (2026-27) as its confirmation window. This read spends the
  2026-27 games with Eastern game day up to 2026-11-26, once. The phase-1 rule JSON, its stamp and guards, and
  `lab_common.is_locked` are all unedited. The phase-1 `verify-pin` passes, and the 71 phase-1 guard tests pass.
  2026-27 data entered only through `forward.py`'s own loaders, behind `--allow-2027-history` and
  `--allow-2027-outcomes`.
- **Pins** (everything above the Read row was committed before the join):

  | Pin | sha (12) | Commit |
  |---|---|---|
  | Addendum-1 (extends rule `58833750c854`, A1) | `e2a2258e6c7a` | b25719ae |
  | Coverage/MDE (outcome-free) | - | 010373ee |
  | Amendment A2 (pre-join) | `dad6fbe01974` | 47ec295a |
  | Tests | - | b5d22351 |
  | Read (`read_log.jsonl`, one line) | - | af9d3de7 |

  `outputs/ncaab/research_261120/read_log.jsonl` was not touched.
- **ARM B and naming.** ARM B (the operator's walk-forward addition) is pinned in addendum-1 itself, before any
  join, as the K+1 = 5th family member. Its primary contrast is total V10 because spread has only 5 forward
  dates. "A2" here is this executor's plumbing amendment, not an ARM B addendum.
- **A2.** A dry run on *synthetic* outcomes showed that ARM B's paired contrast "passes" the shuffled check 5 of 5
  or 0 of 5 seeds per dataset. It tracks the realized base rate, not leakage. A2 therefore counts only the three
  ARM A members in the leak share and reports ARM B's shuffled result without counting it. A2 was made before any
  real outcome was read. Leakage in ARM B is guarded by the walk-forward cutoff test instead.
- **Disclosure.** A pre-pin schema probe printed one settled 2026-11-27 spread v7 row's payload: `pnl_units`,
  status and settle time, with scores redacted. 11-27 is outside this read's window.

## Rows (what was served)

- **Row set.** Flat-tier first sighting per (model, event, market, selection) among `archived_two_sided_bbo` rows.
  Spread is `ncaab-spread-v7` from 2026-11-21 only, total is `ncaab-total-v6`, moneyline is
  `ncaab-moneyline-v7m`. Game days run to 2026-11-26. Events with an archived collision row are excluded.
- **Counts.** 549 rows: spread 229, total 205, v7m 115.
- **ESPN mapping.** All 549 matched to ESPN by team identity. 163 are home/away-reversed neutral-site games,
  oriented by team name.
- **Served probability.** Recomputed from the recorded mean and scale (spread t8, total normal) at the row's own
  line. The maximum difference is 0.00018.
- **Outcomes.** Taken from the locally ingested ESPN finals (`data/features/ncaab/boxscores` and
  `player_boxes`); no new fetch. 546 of 549 joined: 2 have conflicting sources and 1 has no local final.
- **Post-read join validation** (read-only, after the read, no re-scoring):
  - Scores: all 546 joined (away, home) pairs equal the ledger's settled score pair for the event, including the
    161 name-reversed rows among them.
  - Grading: all 546 `grade_rows` results agree with `pricing.grade_pick`.
- **Rows are not games.** Some events carry both sides as separate first-sighting keys:
  - spread: 229 rows on 204 events;
  - total: 205 rows on 203 events;
  - N3: 204 rows on 202 events.

  Both sides of an event are scored, so the effective n is slightly below the row count.

## Verdict table (family K = 5, Holm)

All members are scored against the A1 baseline (served mean + frozen phase-1 intercept k0) at the row's own
decision line. Positive values mean the candidate is better. CIs are 95%, clustered by game date (4,000
resamples). MDE uses one-sided alpha 0.05/5 and 80% power.

| Member | n | dates | Brier improvement [95% CI] | adj. LB | Holm p | MDE | phase-1 effect | Verdict |
|---|---|---|---|---|---|---|---|---|
| a:spread V10 (cover Brier) | 228 | 5 | +0.0017 [-0.0112, +0.0085] | -0.0150 | 1.00 | 0.0172 | +0.0071 | **INSUFFICIENT-N** (PROVISIONAL) |
| a:total V10 (over Brier) | 203 | 12 | +0.00002 [-0.0106, +0.0082] | -0.0129 | 1.00 | 0.0197 | +0.0072 | **INSUFFICIENT-N** (PROVISIONAL) |
| a:spread J1 (margin MAE) | 0 | 0 | not run: NO_CALL data gap | - | 1.00 | - | +0.066 pts | **INSUFFICIENT-N** (n = 0) |
| a:total N3 (over Brier) | 202 | 12 | +0.0003 [-0.0028, +0.0028] | -0.0033 | 1.00 | 0.0051 | +0.0009 | **INSUFFICIENT-N** (PROVISIONAL) |
| ARM B vs A, total V10 (two-sided) | 203 | 12 | +0.0012 [-0.0004, +0.0026] (B better if > 0) | - | 0.64 | 0.0022 | bar 0.0072 | **NO-DIFFERENCE** |

- **Optimistic MDE.** MDE and "rows needed" count rows, assume independent rows and ignore date clustering.
  They are optimistic, which only strengthens the INSUFFICIENT-N calls.
- **INSUFFICIENT-N.** The rule was pinned before the join: n = 0, or fewer than 10 dates, or MDE above the
  phase-1 effect. It takes precedence over the CI. Spread V10 fails all three conditions except n = 0: 5 dates,
  and an MDE 2.4 times its effect. To reach MDE = effect: spread V10 needs about 1,347 rows, total V10 about 1,539,
  N3 about 6,141.
- **J1 is NO_CALL on every row.** Its design includes N7/N8 (2026-27 PIT player features: none built) and N13/N15
  (CBBD 2027 roster and AP poll: not cached, and fetching them would be new scraping). Imputing whole groups would
  not be the fitted model.
- **Plumbing** (residual shuffle within date, 5 seeds): 0 of 15 candidate-seeds passed. NO_LEAK. ARM B,
  descriptive per A2, passed 1 of 5.

### Descriptive companions (no verdict)

- **Against the raw served probability** (what was actually served):
  - spread V10: +0.0013 [-0.0118, +0.0082]
  - total V10: +0.0056 [-0.0086, +0.0153]
  - N3: +0.0061 [-0.0007, +0.0123]
- **Totals: A1 baseline vs raw.** The A1 intercept alone (served total minus 1.79 points) beat the raw served
  over probability by +0.0056 [+0.0001, +0.0113]. Over the forward total rows:
  - the over hit 44.3% of the time;
  - the served mean over probability was 53.6%.

  Served v6 leaned over on these 12 dates. That is the same direction as the phase-1 train residual. Because of
  this, the total V10 and N3 gains against raw served come almost entirely from the shift, not from the candidate.
- **What V10 does.** The frozen phase-1 beta map has coefficients of about 0.06 on both terms. It maps every
  served cover or over probability to roughly 50% (mean V10 probability 50.1% on spread rows, 51.3% on total
  rows). V10 is effectively "trust the line". It cannot gate bets.
- **N3 margin.** N3's total MAE improvement is +0.015 points [-0.153, +0.149].

## ARM B (walk-forward refit)

ARM B uses the same code and hyperparameters as ARM A. It refits daily at 09:00 UTC on two pools:

- every phase-1 library row through 2025-26 (all windows);
- forward rows of the same member whose tip + 3 h + 3 h buffer falls at or before the anchor.

A scored row is never in its own pool; this is asserted in code and unit-tested. The forward rows in the pool are
ledger first sightings only, not every 2026-27 game.

| Contrast | n | dates | refits | forward rows in pool (first to last refit) | mean abs(pA - pB) | A - B Brier [95% CI] | Role |
|---|---|---|---|---|---|---|---|
| total V10 | 203 | 12 | 15 | 0 to 184 | 0.009 | +0.0012 [-0.0004, +0.0026], p two-sided 0.13 | PRIMARY: **NO-DIFFERENCE** |
| spread V10 | 228 | 5 | 6 | 0 to 204 | 0.003 | +0.0003 [+0.0001, +0.0004] | descriptive (5 dates) |
| total N3 | 202 | 12 | 15 | 0 to 183 | 0.016 | -0.0022 [-0.0048, +0.0001] | descriptive |

- **ARM B is mostly "more history".** The 2025-26 pool holds 22,873 total rows and 38,932 spread rows, against at
  most 184-204 forward rows. B's maps sit within 0.3-1.6 points of probability of A's.
- **ARM B ROI not run.** The operator addition listed first-sighting fee-netted ROI as a descriptive A-vs-B item,
  but this read did not compute it. Doing so would need a second outcome join, which the one-shot read does not
  allow without authorisation. It would also be near-empty: the V10 gate fires on only 4 spread and 30 total rows,
  and B's maps sit within about a point of probability of A's. A labelled supplement is the orchestrator's call.
- **Spread contrast.** The spread V10 contrast's CI excludes 0. With only 5 date clusters that interval is too
  narrow to trust, and the size (+0.0003) is negligible.

## Descriptive extras

**(1) Does V10 add anything beyond the live calibrator?**

- **What served.** Every forward row was served with `calibration_method = identity` (spread 229, total 205,
  v7m 115). So the served probability is the uncalibrated one, and "V10 vs served" equals "V10 vs uncalibrated".
- **Current calibrator files.** They were read read-only for metadata only: `ncaab-spread-v7.spread_calibrator.json`
  and `ncaab-total-v6.total_calibrator.json`. Both have `champion_method: identity`, were calibrated at
  2026-11-27T18:34Z, and were fit on settled live rows (sample sizes 443 and 501).
- **Answer.** The live calibrator applies no shrink, so V10 is not duplicating it. Whether V10's shrink helps is
  exactly the INSUFFICIENT-N question above. Applying today's calibrator file to past rows would be a
  point-in-time error, so that was not done.

**(2) First-sighting ROI** (flat $1 at the ask, net of the 0.07 x p x (1 - p) taker fee; CIs clustered by date)

| Model / subset | n | W-L | hit | mean ask | net ROI [95% CI] |
|---|---|---|---|---|---|
| spread v7, all | 228 | 115-113 | 50.4% | 52.2c | -6.2% [-16.1%, +3.1%] |
| spread v7, served edge 5-12% | 73 | 42-31 | 57.5% | 51.4c | +8.2% [-5.4%, +26.4%] |
| spread v7, V10-gated | 4 | 1-3 | 25.0% | 48.3c | -50.7% (n = 4) |
| total v6, all | 203 | 104-99 | 51.2% | 51.4c | -3.4% [-17.3%, +15.3%] |
| total v6, served edge 5-12% | 92 | 40-52 | 43.5% | 50.9c | -17.2% [-41.7%, +18.9%] |
| total v6, V10-gated | 30 | 16-14 | 53.3% | 49.1c | +4.5% [-24.1%, +36.9%] |
| total v6, N3-gated | 134 | 68-66 | 50.7% | 51.0c | -3.6% [-18.0%, +18.0%] |
| moneyline v7m, all | 115 | 64-51 | 55.7% | 62.1c | -12.5% [-15.7%, -8.4%] (5 date clusters: CI too narrow to trust) |

- **V10 gate.** The V10 gate ("V10 side probability above ask + fee") almost never fires, because V10 maps to
  about 50%.
- **J1 gate.** Not run (NO_CALL).
- **Weight.** Every subset is far too small for a verdict.

**(3) CLV against the archived Polymarket BBO** (read-only)

- **Close definition.** The last two-sided quote of the same slug and side, after the decision and before tip.
  Closes more than 120 min before tip are stale and were excluded. This never uses a stored ledger close, so the
  `clv_exclusions` pre-fix filter does not apply.
- **Coverage.** 477 rows scored: 43 had an ambiguous side, 28 had no close, 1 close was stale.

| Model | n | CLV gross, close mid - ask [95% CI] | CLV net of fee [95% CI] |
|---|---|---|---|
| spread v7 | 208 | -1.65c [-2.03, -0.99] | -3.39c [-3.77, -2.73] |
| total v6 | 158 | -2.12c [-2.83, -1.66] | -3.86c [-4.57, -3.40] |
| moneyline v7m | 111 | -1.25c [-1.80, -0.85] | -2.79c [-3.36, -2.38] |

All three models' first sightings lose 1.2-2.1c to the closing mid before fees. That matches the sign of phase 1's
negative CLV against the ESPN close-fair price. The CIs come from 5-12 date clusters.

## Caveats

- **PROVISIONAL.** Every member is PROVISIONAL: phase-1 holdouts overlapped windows that earlier grids had read.
- **Spread clusters.** Spread v7 from 2026-11-21 covers only 5 game dates, so no spread result here carries weight.
- **Metric line.** The metric is taken at the Polymarket decision line, not the ESPN close that phase 1 used. The
  V10 map was fit on probabilities at the close.
- **Served totals.** Live v6 `expected_total` shrinks toward the Polymarket mid. Phase 1's served export used the
  ESPN line, so the -1.79-point A1 intercept was fit on a related but not identical series.
- **N3 build.**
  - The 2026-27 N3 rows were built with the phase-1 `Season` and `build_season_rows` code.
  - The D1 set is the 2025-26 D1 set; 2026 finals were computed from 2025-26 data.
  - History is cut so that every game had ended (tip + 3 h) before the decision. The 00:30 ET runs step back one
    day.
  - Box files were backfilled: their `observed_at` is fetch time, and finals are immutable.
  - 204 of 205 total rows built, 1 NO_CALL for a null input.

## What this means

- **V10.** The phase-1 V10 result can neither be confirmed nor refuted at this sample size. A confirmation at the
  phase-1 effect needs roughly 1,350-1,550 first-sighting rows per market. That is a lower bound: it counts rows,
  not independent games, and ignores date clustering. At the observed pace (about 46 spread
  first sightings a day over 11-22..11-26, about 12 total first sightings a day over 11-10..11-26) that is a
  re-read around late December for spread and around April for totals.
- **Next read.** It needs a new addendum that pins the window. This read's sha is spent.
- **J1.** J1 cannot be forward-tested until 2026-27 PIT player features (N7/N8) and CBBD 2027 roster and poll data
  (N13/N15) exist. Fetching CBBD is an operator decision.
- **Recommendation.** No change to serving, calibration or the buyer.
