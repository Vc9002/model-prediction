# NBA forward read of the phase-1 rules on settled 2026-27 games (quick-261127-fwd)

Written 2026-11-27 from the committed result files: `outputs/nba/forward_261127/coverage.json` (outcome-free),
`forward_results.json` (the one logged read, `read_log.jsonl` 2026-11-27T19:37:53Z) and `frozen_fits.json`.
Rule: addendum `nba-forward-addendum-1`, sha256 `ec6d2107e156`, committed in d6650a04 before any 2026-27 outcome was
joined. Prices are in cents or percent only.

**Bottom line: all three family tests are INSUFFICIENT-N. That was fixed before the read: 129 games and 31 stale-total
bets, against a minimum of 200. The numbers below are descriptive.** They point the same way as phase 1. v9's cover
probability is worse than a coin flip, and the V10 shrink to about 49% fixes that. Training on 2026-27 games changed
nothing. The S2 stale-total rule lost money on real Polymarket asks. Nothing served, promoted, configured or bought was
changed.

## Family (K = 3, Holm), PROVISIONAL

| Test | n | MDE (pre-read) | Result [plain 95%] | K-adjusted bound | p raw / Holm | Verdict |
|---|---|---|---|---|---|---|
| a\|cover\|V10 (ARM A) vs served, cover Brier improvement | 156 keys, 129 games, 18 dates | 0.0253 (phase-1 effect 0.0155) | +0.0102 [+0.0003, +0.0215] | lower -0.0005 | 0.022 / 0.066 | **INSUFFICIENT-N** |
| S2 stale total, fee-netted ROI at the real ask | 31 bets, 5 dates | 45 ROI points | -35.0% [-58.4%, -4.8%] | lower -58.4% | 0.991 / 0.991 | **INSUFFICIENT-N** |
| ARM B vs ARM A, paired cover Brier (B better > 0) | 156 keys, 129 games | 0.0009 | -0.0001 [-0.0006, +0.0004] | [-0.0007, +0.0004] | 0.295 / 0.590 | **INSUFFICIENT-N** |

Plain reading:
- **V10:** served v9 cover Brier 0.2603 (log loss 0.716); ARM A 0.2501 (0.693); a constant 50% scores 0.2500. On new games,
  v9's served cover probability again does worse than a coin flip, and V10 reaches the coin flip, the same as phase 1
  (holdout 0.2657 to 0.2501). With n this small, the improvement does not clear the K-adjusted bound or Holm. ARM A is a
  near-constant 49.4% (slope 0.0013), so this says the served probability carries no information. It does not show a
  better model.
- **S2:** the price evidence comes first. After a DraftKings move, the Polymarket ask on the pre-move contract had
  already risen a median 1.0 c, only 10 of 29 were still at or below the pre-move ask, and the median cost was 54.7 c.
  Outcomes: 11 of 31 hit (35.5%), mean cost 54.6 c. With only 5 game dates the bootstrap is degenerate (the plain and
  K-adjusted lower bounds are both -58.4%), so the interval is unreliable, not just wide, and the hit rate is noise. It
  neither confirms nor rejects phase 1's 54.4% history.
- **ARM B vs ARM A:** no difference. Both arms predict about 49-50% on every game, so the test only asks which constant
  sits nearer this sample's cover rate.

## ARM B (operator addition) and what was and was not refit

- **ARM B:** same estimator and feature as ARM A (logit slope on the served cover probability). It trains on every
  prior-season row (2017-18 to 2025-26, n 10,616) plus 2026-27 forward rows settled before the cutoff. A row counts as
  settled before the cutoff when its tip + 4 h falls before it (one predicate, `forward.settled_before`). Cutoffs are
  00:00 ET on 2026-11-08, 11-15 and 11-22, so the model is refit at most every 7 days. Each scored row uses the latest
  cutoff at or before its decision time, and a refit that would train on a game it scores raises. In-season rows at
  each refit: 0, 58 and 118, which is 0%, 0.5% and 1.1% of the training rows. Coefficients barely moved (slope -0.029,
  -0.027, -0.029).
- **Decomposition (descriptive):** the all-prior fit without in-season rows (B0) vs A is -0.0001 [-0.0005, +0.0004].
  The extra prior seasons and the in-season rows each add nothing.
- **Transparent baseline (descriptive):** home margin = a + b x line, with a Normal residual. Cover Brier: A (train
  split) 0.2493, B0 0.2501, walk-forward B 0.2502. B-A is -0.0008 [-0.0027, +0.0008]. Served v9 vs this baseline:
  +0.0109 [+0.0014, +0.0222] worse.
- **S2 ARM B: not applicable.** S2 has no fitted parameter: the 1.0-point move and 30-minute lead were fixed by rule,
  with no grid. A refit would need a threshold search on 2026-27 data, which the operator banned in both arms, so B is
  identical to A. This departs from the coordinator's wording ("S2 stale-total threshold refits").
- **Not refit in either arm:** v9 spread, the v9 / v9.2 totals and lr-v5 moneyline. Their replay failed phase-1 parity
  (served values hit a fallback branch), so a refit would not be the served model.

## Baseline and method

- **Served rows:** flat ledger (read-only), one row per (event, market, selection) key. Each key uses its earliest row
  with an executable quote: provenance `decision_time_executable_quote`, source `polymarket_us`, string flags
  timestamp-valid 'True' and reconstructed 'False'. The real ask comes from the archived snapshot row. The
  `clv_exclusions` stale-close filter covers NCAAB only, so it removes nothing here, and no close or CLV field is used.
- **V10 input:** p_home_cover = Phi((mean - L) / 14), from each served payload's `inference_inputs`. All 986 v9 spread
  rows pass the checks:
  - the ledger line is -L on home rows and +L on away rows (away-favoured games included: 75 of 170 keys);
  - sd is 14;
  - the selected side reproduces `model_probability` within 0.0015.
- **Frozen fit:** the phase-1 coefficients were not persisted. The fit was rerun with the identical code on the
  identical train rows (n 6,279). It reproduces the phase-1 validation point exactly (0.015259785 on n 853) and matches
  phase 1's calibrator object (max deviation 0.0). Fit hash `22b23cd58c41`.
- **Input shifts vs phase 1** (pinned in the addendum):
  - phase 1 fit and scored at the close; the forward test scores at the Polymarket decision line;
  - the forward served margin includes the live availability term that phase 1's training rows lack.
- **Outcomes:** `data/historical/nba_games_all.jsonl`, completed regular-season 2026-27 games, deduplicated (conflicting
  duplicates fail closed), last game 2026-11-25. All 935 join rows matched (0 unjoinable). Grading cross-check: on the
  31 picks where the ledger already holds a result, our ESPN grade agreed 31 times and disagreed 0 times. The other 717
  first-sighting rows have no ledger result, so this cross-check is weak.
- **Plumbing:** outcome-free, on 100 fabricated null scoreboards: 6, 1 and 7 seeds of 100 passed, against a stop
  threshold of 10%, so the verdict is OK. These pass rates are above the nominal 1.7% (3.3% two-sided for A vs B). With
  only 18 date clusters the percentile bootstrap is anti-conservative, which is one more reason to read nothing into
  these n. After the read, a within-date permutation of the real residual passed 4 of 200 seeds (2%).

## Descriptive items (no verdicts)

**(1) S2 premise on real Polymarket asks.** Data: the DraftKings pre-tip capture (consensus total), 46 events on
2026-11-20 to 25 and 11-27.
- Funnel: 41 events had a first qualifying move; 38 were priced, 3 had no rung at the pre-move line, and 31 were
  settled.
- Moves: median 1.0 point, made a median 380 minutes before tip.
- Polymarket's first quote after the move came a median 34 minutes later (p25 13, p75 59).
- Does Polymarket still offer the pre-move price? Partly. On the 29 moves with a pre-move Polymarket quote, the
  moved-toward ask rose a median 1.0 c (p25 0.0, p75 2.0). Only 10 of 29 were still at or below the pre-move ask.
- Cost was a median 54.7 c, against about 52.3 c on a coin-flip contract.
- This agrees with phase 1's price-only look (the median stale gap net of the fee was -0.7 c). On price alone, the
  premise is not supported on this sample.
- Outcomes (noise at this n): hit rate 35.5%; ROI -35.0% at the 0.07 fee and -34.7% at 0.06.

**(2) All-model edge buckets.** Settled first-sighting keys, real edge = model probability - recovered ask, fee-netted
ROI at 0.07 with a date-clustered 95% interval.

| Real edge | n (games) | Hit | Mean cost | ROI [95%] |
|---|---|---|---|---|
| below 0% | 285 (120) | 57.5% | 61.5 c | -7.2% [-14.3, +2.4] |
| 0-5% | 224 (142) | 48.7% | 55.0 c | -11.6% [-21.7, -1.0] |
| 5-8% | 70 (60) | 45.7% | 54.6 c | -16.9% [-32.4, +0.7] |
| 8-12% | 85 (74) | 43.5% | 53.2 c | -18.7% [-33.2, -2.3] |
| 12%+ | 84 (81) | 47.6% | 51.4 c | -8.8% [-25.9, +9.7] |
| edge >= 2% | 357 (201) | 46.8% | 53.9 c | -13.9% [-21.9, -5.9] |

- Edge is not predictive: hit rate does not rise with edge, and every bucket loses money. This matches memory
  (2026-11-18).
- 116 of the 285 "below 0%" rows are anchor-v10 rows, which log both sides (see (3)); the 0%+ buckets are mostly v9,
  lr-v5 and older models.
- Grading check (outcome-free): every priced spread first sighting was compared with its snapshot's (team, line)
  orientation. All passed: v9 156 of 156, anchor-v10 64 of 64, v7 26 of 26, v5 16 of 16. So v5's 2 of 16 is the
  model's result, not an inverted line.
- Served models, all keys:

| Model | n | Hit | ROI [95%] |
|---|---|---|---|
| v9 spread | 156 | 49.4% | -6.2% [-14.4, +1.1] |
| v9 total | 142 | 47.2% | -12.1% [-23.3, -0.0] |
| v9.2 total | 25 | 40.0% | -23.1% |
| lr-v5 ML | 96 | 62.5% (mean cost 70.6 c) | -12.0% [-24.4, +2.3] |

- lr-v5 ML at real edge 5-12%: n 20, +7.0% [-31.9, +44.0].

**(3) anchor-v10 (flat ledger, first sighting per key, both sides logged). CAVEAT: the all-keys numbers are largely
mechanical.**
- Of the 34 games, 30 have both selections logged. On the same line, exactly one side wins: 13 spread games and 7
  total games. The rest sit on different ladder rungs.
- The all-keys hit rate is therefore close to 50% by construction, and its ROI is close to minus the vig. The
  meaningful unit is one row per (event, market) at the earliest sighting. That re-cut needs the scores again, and it
  was not run, because only one logged read is allowed. It is offered to the coordinator as a second logged,
  descriptive-only read.
- Spread: 64 keys over 34 games, hit 53.1%, ROI -0.3% [-7.5, +8.6] at 0.07 (+0.1% at 0.06).
- Total: 64 keys, hit 51.6%, ROI -2.7% [-9.1, +6.0] (-2.3% at 0.06).
- Only 15 of 167 anchor first sightings carry a non-negative edge; the median real edge is -0.5%. Of those with real
  edge 0% or more: spread n 5 (2 wins), total n 7 (6 wins, +63.5%). Both are far too small to read.
- The fee constant matters little here: about 0.4 ROI points.
- These numbers cannot be reconciled with the earlier anchor-v10 tallies in memory (43-19 +31.5% on 31 games;
  first-sighting 27-35). Those probably counted one row per (event, market); this read did not. The flat-ledger rows
  here carry a stored edge near -0.5% on both sides.

## Deviations and disclosures

- **D1 (pre-pin score exposure).** While locating the scores file, a `tail` printed the final scores of three
  2026-11-25 games before the addendum pin. It is recorded in the addendum. No parameter depends on them.
- **D2.** One open v9 payload was printed to learn the field layout (no result or pnl in it).
- **ARM B was added before any join,** inside the single addendum (K = 3), not as a separate A2.
- **S2 ARM B is not run** (see above), a departure from the coordinator's wording.
- **Unit.** A side-flipped game gives two near-duplicate keys (156 keys, 129 games). Min-n uses games; clustering is
  by ET date.
- **Trailer.** The commits carry `Claude Opus 5.5` (the executing model), not the brief's `Sonnet 5.5`.
- **Checks.** Phase-1 files under `scripts/nba_research/lab_261127/` are unedited; `guard-selftest` and all three
  `verify_pin` checks pass. Mutation proofs: removing the opt-in fails 4 tests, and removing the cutoff fails 2. Both
  were restored from HEAD.

## What would change the verdict

- **Sample size.** At the current rate, 200 settled v9 games arrive around 2026-12-05 (about 7 a day). A second read needs a new
  addendum; this module refuses a second real read.
- **The expected V10 outcome is already clear:** a constant near 50%. There is nothing to promote, and phase 1
  declined the "v9 + V10" challenger for the same reason.
- **S2 needs a synchronized DraftKings + Polymarket capture.** The current 61-minute Polymarket cadence and partial
  DraftKings days give about 6 bets a day. A test at 200 bets would take about a month of full captures. On this sample's price
  data (not its hit rate), the premise is not supported.
