# NBA model improvement, phase 1: synthesis and verdict (quick-261127-3kr Task 4)

Written 2026-11-27 from the committed result files only. No statistic is recomputed here, no database was opened and
no outcome was read for this document. The only arithmetic is the Holm adjustment over p-values the cards already
pin. Prior seasons only (ESPN season_year 2026 or lower, ET date before 2026-07-01). Prices are in percent or cents
only.

Inputs (all present, all rule stamps matching):

| Stream | Result file | Rule | sha256 (first 12) | Commits (pin, result) |
|---|---|---|---|---|
| Baseline and inventory (Task 1) | `outputs/nba/lab_261127/baseline.json`, `baseline_card.md` | `nba-baseline-rule-1` | `6ff34210f65a` | 0fea3294, 70aeaaac |
| B: feature lab (Task 2) | `outputs/nba/lab_261127/holdout.json`, `feature_lab_card.md`, `validation_screen.md` | `nba-feature-lab-rule-1` | `9b248c3c8e9a` | faa59819 (first pin), 78dc3521 and d50353d5 (pre-outcome amendments), d6f3eaa5 (evaluator), 39d54ff8 (results) |
| S: structure (Task 3) | `outputs/nba/lab_261127/structure_card.json`, `structure_card.md` | `nba-structure-rule-1` | `a46f84a644ab` | 349939c1, 71164ece |

The feature-lab locked holdout was read exactly once (`read_log.jsonl`, 2026-11-27T09:52:37Z, shortlist
`a|cover|V10`). No stream is NOT-RUN.

**Nothing served or promoted was changed by this phase, and this phase recommends no such change.** No file under
`src/`, `config/`, calibrators, `auto_buyer_state.json` or the runtime root was written, and no `model_promotion`
call was made.

## Current-season rule

Operator hard rule (2026-11-27): no outcome of any 2026-27 game (season_year 2027, or ET date on or after
2026-07-01) reaches any fit, screen, holdout or outcome-based statistic.

How it was enforced:
- One guard, `lab_common.assert_prior_season`, checks both the season_year and the parsed ET date of every row and
  fails closed on an unresolvable date. `lab_common.join_outcomes` is the only function that attaches final scores;
  its score lookup holds only prior-season scoreboard records, so a mislabelled 2026-27 row finds no score.
- Every result file embeds the guard's audit, quoted here from the committed JSON:

| Result file | Rows joined | Join calls | ET dates | Seasons | Unjoinable |
|---|---|---|---|---|---|
| baseline.json (`6ff34210f65a`) | 14,519 | 3 | 2017-10-17 .. 2026-04-12 | 2018-2026 | 0 |
| holdout.json (`9b248c3c8e9a`) | 10,749 | 2 | 2017-10-17 .. 2026-04-12 | 2018-2026 | 0 |
| structure_card.json (`a46f84a644ab`) | 19,670 | 4 | 2016-10-25 .. 2026-04-12 | 2017-2026 | 0 |

- structure_card.json records `current_season_outcome_joins: 0`. Current-season data (ledger rows, Polymarket
  snapshots, market_quotes.db, the DraftKings pre-tip capture) fed only outcome-free counts and price-only
  descriptives. No result, pnl, score, settled-status, closing or CLV field was selected.

What it replaced: the brief's first-sighting, fee-netted ROI baseline on settled 2026-27 ledger rows. It was NOT run.
In its place: an outcome-free ledger inventory plus a walk-forward replay of the current implementation on completed
seasons 2017-18 to 2025-26 against historical closing lines. The "fee-netted first-sighting ROI" branch of the GO bar
is gone for the same reason.

## Baseline

From `baseline_card.md` (rule `6ff34210f65a`, descriptive, no verdict tests). The close is a benchmark with no
capture time. Two views exist, and each number says which:
- **deep-history** windows (seasons, train, validation, holdout, all; n 10,749): a full 9-season replay labelled
  parity-FAIL, because it does not reproduce production-root numbers within the pinned tolerance;
- **prod-root** windows (2024-01-29 on, n 3,008): the production-history view.

G1 reproduction gate PASS (n 762: close RMSE 13.967 / 18.183, v9 spread 14.591).

**The current implementation trails the close in every window and every market.**

| Model (deep-history, all, n 10,749) | Model | Close | Model minus close [95%] |
|---|---|---|---|
| v9 spread MAE | 10.75 | 10.25 | 0.50 [0.43, 0.57] points worse |
| v9 spread RMSE | 13.73 | 13.18 | - |
| v9.2 total MAE | 14.85 | 14.36 | 0.49 [0.41, 0.57] points worse |
| lr-v5 moneyline Brier (close devig) | 0.2189 | 0.2054 | 0.0135 [0.0115, 0.0154] worse |

- lr-v5's Brier is worse than the close devig in every season and window on the card (smallest gap 0.0072
  [0.0002, 0.0139] in 2019-20).
- **No market-relative information.** corr(model line minus close, actual minus close) is -0.007 [-0.026, 0.012] on
  all games, and lambda is -0.018 [-0.084, 0.048]. The model's disagreement with the close does not predict the close's
  error.
- **v9's cover probability scores worse than a constant 50% at the close** (a coin flip scores 0.2500): cover Brier
  0.2614 [0.2593, 0.2634] on all games, 0.2562 to 0.2643 by season. v9.2's over Brier is 0.2502, essentially 50%.
- Locked-holdout view (prod-root holdout part, n 2,155): v9 spread MAE 11.45 vs close 10.79, RMSE 14.61 vs 13.89;
  v9.2 total MAE 14.93 vs 14.23; lr-v5 Brier 0.2096 vs 0.1953.

Flat-stake proxy ROI of the model's side at the close (deep-history, all, edge 0% or more, pushes excluded), at the
pinned taker cost of 52.25 cents per $1 (ask 50.5 cents plus the 0.07-coefficient fee):

| Market | Bets | Hit rate | Taker ROI [95%] | Maker reference (UNVERIFIED premise) | 0.06-fee sensitivity |
|---|---|---|---|---|---|
| v9 spread | 8,883 | 49.7% | -4.9% [-6.9%, -2.9%] | 0.4% | -4.4% |
| lr-v5 moneyline | 9,202 | 36.4% | -7.6% [-10.6%, -4.7%] | -0.1% | -7.1% |
| v9.2 total | 345 | 48.4% | -7.4% [-17.6%, 3.1%] (interval spans 0, small n) | -2.2% | -6.9% |

On the holdout window alone (deep-history) the spread and moneyline results are worse: v9 spread -7.5%
[-11.8%, -3.2%] on 1,819 bets, lr-v5 -12.2% [-18.7%, -5.4%] on 1,846. v9.2 total had 92 holdout bets (-12.6%
[-32.2%, 6.3%]). Inference, not from the card: the 0.105 shrink keeps v9.2's probabilities near 50%, which would
explain why so few of its games clear the cost.

- **anchor-v10 proxy: NOT-COMPUTABLE** in every season. The held ESPN archive has per-book spread and total lines but
  no spread or total prices (a post-commit scan found only ML price keys), so no close devig lean exists. At lambda 0
  the artifact takes the raw v9 / v9.2 direction, so its record at the close equals theirs at edge 0% or more.
- **Parity branch: fallback.** The history-depth parity check failed (deep margin p95 1.31 above the 1.0 tolerance,
  total median 0.55 above 0.5; a shorter-window retry also failed at margin p95 1.34). Target (a) therefore used full
  lab models compared with served on identical prod-root rows (T1 D11).
- **In-sample flags.** lr-v5 coefficients were fit on 2024-01-08 to 2025-06-22 (43% of the holdout); the v9.2 shrink
  on 2025-11-03 to 2026-02-22 (35% of the holdout); v9's hand-set constants (HCA 1.75, b2b) come from undocumented
  history. The served v9 availability term (live ESPN injuries) is not replayable and is absent from every row.

**Outcome-free ledger inventory (flat tier, 2026-27; no result, pnl or score field read):**

| Model | Market | Rows | Keys | Rows per key | Side flips | Bucket changes | Stored-vs-ask gap median / p95 |
|---|---|---|---|---|---|---|---|
| nba-spread-margin-v9 | spread | 931 | 167 | 5.57 | 21 of 140 | 57 | 0.02 / 0.08 cents |
| nba-total-margin-v9 | total | 728 | 142 | 5.13 | 20 of 117 | 57 | 0.02 / 0.08 cents |
| nba-total-margin-v9.2 | total | 193 | 36 | 5.36 | 3 of 33 | 9 | 0.02 / 0.08 cents |
| nba-elo-trend-lr-v5 | moneyline | 751 | 107 | 7.02 | 0 of 107 | 29 | 0.02 / 0.08 cents |
| nba-anchor-v10 | spread / total | 321 / 321 | 75 / 75 | 4.28 | 16 of 45 / 17 of 45 | 17 / 16 | 0.05 / 0.08 and 0.02 / 0.08 cents |

- Re-price inflation: rows outnumber distinct (event, selection) keys 4.3 to 7.0 times.
- **Provenance:** ZERO NBA rows carry `archived_two_sided_bbo` (the NCAAB provenance). The NBA analog is
  `decision_time_executable_quote` with `market_quote_source = polymarket_us`, timestamp valid and not reconstructed;
  those flags are stored as the strings 'True' / 'False'. Blank provenance: lr-v4 84, lr-v5 12, ML v7 121, ML v9 4.
- **The stored `market_probability` is not the real ask.** It round-trips through a rounded legacy odds format; the
  real ask was recovered from the archived snapshot row. The gap is small (median 0.02 cents, p95 0.08 cents); 12
  lr-v5 rows (2%) have no snapshot path.
- **Fee constants disagree.** Live `taker_fee_per_share` uses 0.07 (primary here). The anchor-v10 artifact and
  `nba_v10_forward_report.FEE_COEFFICIENT` use 0.06, reported as a sensitivity (52.0 cents all-in).

## Verdict table

| Stream / cell | Rule sha (12) | Tests | Holdout / test result | Verdict |
|---|---|---|---|---|
| Baseline (Task 1) | `6ff34210f65a` | 0 (descriptive) | trails the close in every window (see Baseline) | descriptive |
| B improve-our-model, spread (a) | `9b248c3c8e9a` | 1 of K_h = 15 | a\|cover\|V10 (logit-slope calibration of v9's cover probability): cover Brier 0.2657 to 0.2501 on n 2,145, improvement 0.0155 [0.0107, 0.0205], K_h lower bound 0.0090. No margin candidate reached the holdout | **IMPROVES-MODEL-PROVISIONAL** (calibration to about 50%, not a better model; see Honest verdict) |
| B improve-our-model, total (a) | `9b248c3c8e9a` | 0 of 15 | nothing passed the validation screen | **NO-IMPROVEMENT** |
| B improve-our-model, moneyline (a) | `9b248c3c8e9a` | 0 of 15 | nothing passed the validation screen | **NO-IMPROVEMENT** |
| B edge vs line, spread (b) | `9b248c3c8e9a` | 0 of 15 | nothing passed the validation screen | **NO-GO** |
| B edge vs line, total (b) | `9b248c3c8e9a` | 0 of 15 | nothing passed the validation screen | **NO-GO** |
| S1 ML vs spread coherence at the close | `a46f84a644ab` | 1 of K_S = 3 | 1,155 bets, fee-netted ROI -4.8% [-9.2%, -0.3%], K_S lower -9.5% | **NO-GO** |
| S2 stale line, spread | `a46f84a644ab` | 1 of 3 | 4,590 moves, hit 53.3% [51.8%, 54.7%], K_S lower 51.7% vs the 52.25% bar | **NO-GO** |
| S2 stale line, total | `a46f84a644ab` | 1 of 3 | 7,371 moves, hit 54.4% [53.3%, 55.5%], K_S lower 53.2% vs 52.25% | **VALUE-CONFIRMED** (teamrankings history 2016-17 .. 2022-23 only; not actionable) |

Totals: GO-PROVISIONAL **0**. VALUE-CONFIRMED 1 (S2 total). IMPROVES-MODEL-PROVISIONAL 1 (a spread, via V10 only).
NO-IMPROVEMENT 2. NO-GO 4 (b spread, b total, S1, S2 spread). INSUFFICIENT-N **0** (every structure test has at least
1,155 qualifying bets).

Why each pass stays limited:
- **a|cover|V10 is PROVISIONAL:** the holdout (2024-12-03 to 2026-04-12) contains windows earlier NBA work already
  read (the 2026-02-23 on registry holdout and the 2025-11-03 to 2026-02-22 v10 harness validation window), the close
  has no capture time, and the current-season ban leaves no forward window in this phase.
- **S2 total is capped at VALUE-CONFIRMED** by its untested Polymarket premise. Its window (2016-17 to 2022-23) is
  not the feature-lab holdout, and the structure card's prior-read caveat names S1 only.

MDEs at the realised n: a|cover|V10 Brier MDE 0.0088 (alpha 0.05/15, 80% power). For the empty target-(b) cells, at
the holdout n 2,155 an edge GO would need a hit rate near 56.1% at the 52.25-cent taker cost (3.8 points of excess).
Structure MDEs: S1 6.8 ROI points; S2 spread 2.2 points; S2 total 1.6 points of hit rate. A NO-GO means "no effect
large enough to detect", not "no effect".

## Global multiplicity

Holm over the 18 verdict tests the plan fixed up front: the 15 Stream B holdout slots (K_h = 15) plus the 3 Stream S
tests. Stream B shortlisted only 1 candidate into its 15 slots; the 14 empty slots enter at p = 1 by convention (the
same convention the NCAAF phase used).

The p-values come from two instruments, both pinned in the committed JSON:
- a|cover|V10: the date-clustered bootstrap p (`holdout.json` `stat.p_one_sided` = 0.00025 = 1/4001, the floor of
  4000 resamples, so its true p may be smaller);
- S1, S2 spread and S2 total: `p_one_sided_normal_approx` in `structure_card.json`. Task 3 added it after the real
  run, as a reporting-only field (T3 E14); it is a normal approximation from the pinned point and the clustered SE,
  and it changed no verdict.

| Holm rank | Stream | Test | p one-sided | Holm-adjusted p (m = 18) | Card verdict |
|---|---|---|---|---|---|
| 1 | S | S2 stale line, total | 0.0000443 | **0.0008** (below 0.05) | VALUE-CONFIRMED |
| 2 | B | a\|cover\|V10 (cover Brier) | 0.00025 | **0.0042** (below 0.05) | IMPROVES-MODEL-PROVISIONAL |
| 3 | S | S2 stale line, spread | 0.0826 | 1.000 | NO-GO |
| 4 | S | S1 ML vs spread coherence | 0.9830 | 1.000 | NO-GO |
| 5-18 | B | 14 holdout slots with no shortlisted candidate (a total, a moneyline, b spread, b total and the unused a spread slots) | 1 (by convention) | 1.000 | not scored |

Result: the same two tests that passed their own K-adjusted bounds survive Holm at m = 18, and nothing else is
close. On only the 4 scored tests (m = 4) the order and the conclusion are the same (S2 spread 0.165). **The table
decides nothing new**: each card's verdict stands on its own K-adjusted bound.

Context charged but not folded into the adjusted number:
- **The validation screen**: K = 91 (target a 48, target b 43), on the validation window, a different sample; it only
  set the shortlist. Its Holm floor is 0.023 at 4000 draws, and a|cover|V10's screen Holm p sits at that floor.
- **Prior reads of the same holdout windows**: the 2026-02-23 on registry holdout was touched at least four times
  (two availability ablations, the v9.2 shrink fit, the 2026-11-24 ML v9 refit). The v10 harness validation window
  was read for v9, the v9.1 B1 / B5 / B6 / B7 ablation, the v9.2 shrink, player-v10 G1 (4 tests, all FAIL) and the
  anchor-v10 lambda. These reads carry no pinned K that could be added here.

That unquantified charge (screen plus prior reads of the holdout windows) is why a|cover|V10 stays PROVISIONAL. It
does not apply to S2 total, which is a Stream S test on 2016-17 to 2022-23; S2 total is limited instead by its
untested Polymarket premise (see Honest verdict).

## Honest verdict

**Nothing beat the line.** No new or improved feature made our NBA forecasts closer to the close on margin, total or
moneyline. Nothing produced a betting edge against the close net of the taker fee, on any market, in prior seasons.

- **The one model "pass" is not a better model.** a|cover|V10 is a logit-slope calibration of v9's P(home cover) at
  the close, fit on train. It takes holdout cover Brier from 0.2657 to 0.2501; a coin flip scores 0.2500, and its log
  loss is 0.6934 against ln 2 = 0.6931. What it found is that **v9's cover probability carries no information at the
  close**: the best calibrated use of it is a constant 50% on every game. It changes no margin forecast, so the gap to
  the close is untouched (prod-root holdout: v9 spread MAE 11.45 vs close 10.79, RMSE 14.61 vs 13.89). It creates no
  edge (both target-(b) cells are NO-GO). It carries the IMPROVES-MODEL-PROVISIONAL label only because the pinned rule
  labels it so.
- **No margin, total or moneyline candidate improved served.** Target (a): 0 of 45 non-calibration candidates had a
  plain 95% validation lower bound above 0. The best validation point was a|spread|N11 (availability) at 0.0871 MAE
  [-0.2325, 0.3882]. a|over|V10 (0.0003 [-0.0010, 0.0016]) and a|moneyline|V10 (-0.0014 [-0.0034, 0.0007]) did not
  pass.
- **"No improvement" does not show the groups add nothing to v9.** Target (a) used the fallback branch: every
  candidate is a full lab model (B0 = V1 ratings + rest + HCA, plus a group), and the lab B0 itself sits behind served
  on the validation rows (`validation_screen.json` `b0_vs_served`: spread -0.094 MAE, total -0.614 MAE, n 853). Some
  groups beat B0 on validation without reaching served (quoted from the JSON; validation only, never claimable):
  a|total|V6 0.411 (plain lower bound 0.221), a|total|V7 0.163 (0.088), a|total|V1 0.123 (0.048), a|spread|V1 0.111
  (0.033), a|spread|V4 0.051 (0.021), a|total|V4 0.037 (0.008). A residual-on-served design (the "extended" branch)
  would be needed to ask whether they add to v9, and parity failed for it.
- **Edge vs the line (target b).** 0 of 43 non-calibration candidates had a plain 95% validation lower bound above 0
  (best: b|total|V7 1.1502 MSE [-0.1377, 2.4749]). Nothing reached the holdout. NO-GO.
- **Structure.** S1 NO-GO: the plain 95% interval lies entirely below zero (-4.8% [-9.2%, -0.3%]). S2 spread NO-GO
  (53.3%, K_S bound 51.7% under the 52.25% bar). **S2 total is VALUE-CONFIRMED on teamrankings history only**: grading
  the moved-toward side at the pre-move line hit 54.4% (K_S bound 53.2%) over 7,371 first moves (median move 1.0
  point, median 702 minutes before tip). The placebo on fabricated scores gave 50.1%.
- **S2 total is not actionable.** Its premise, that Polymarket still offers the pre-move price after a book has
  moved, is untested; no prior-season data can test it. The current-season price-only descriptive (no verdict; 35
  events, 2026-11-21 to 25) points the other way: the stale gap net of the fee had a median of -0.7 cents on totals
  (96 DraftKings moves checked, 6 net-of-fee-positive cases), -1.0 cents on spreads (81 moves, 6) and 0.1 cents on
  moneylines (14 moves, 2). Polymarket reflected a DraftKings move with a median
  delay of 23 to 38 minutes, against a Polymarket snapshot cadence of about 61 minutes.
- **Current-season price-only descriptives carry no verdicts**: maker vs taker cost 2.7 cents (median per first-sighting
  key), resting-bid trade-through 47-58% of keys, ladder coherence with 2 after-fee arbitrages on totals and none on
  spreads. For those 2, the card records 0 persisted and 0 gone at the event's next instant, so persistence was not
  observed either way.

## What is new versus already tested

From `scripts/nba_research/lab_261127/FEATURE_INVENTORY.md` (written before the pin) and the Task 2 cards.

| Label | Operator-named or ladder features | Outcome here |
|---|---|---|
| **NEW, tested** | N1 four factors offense; N2 four factors defense; N3 shot profile and rim protection; N4 disruption and ball security; N5 pace mismatch; N6 garbage-time net rating and luck regression; N7 time-zone shift, consecutive road games, altitude (schedule-only); N8 schedule spots (rest bins, revenge, All-Star-break load management PROXY, clinch / elimination, tank, road-trip end); N9 roster continuity; N10 early-season prior; N12 referee crew (PIT_UNVERIFIED-HISTORICAL, never a GO alone); J1 ridge and J2 shallow GBM joint models | none passed the validation screen on either target |
| **IMPROVED, tested** | V1 ridge opponent adjustment; V2 recency half-life; V3 margin handling; V4 empirical-Bayes shrink; V5 per-team home edge; V6 tempo-adjusted totals; V7 3P% / FT% regression; V8 rest nonlinearity (B6 charged for totals); V9 carryover times returning minutes; V10 final-probability calibration | only V10 cover passed (calibration to about 50%); the rest did not pass the screen |
| **ALREADY-TESTED, charged** | N11 availability (x3p ablation v2: no arm beat zero; player-v10 G1 with availability: FAIL); V10 over (v9.2 shrink, fit inside the holdout) and moneyline (ML refit, worse); V-ladder prior reads (G1, V91 B1 / B5 / B6 / B7) | N11 built (2021-22 on) and did not pass; prior reads charged in the rule |
| **Dropped before the pin** | N13 stint-level lineup RAPM / on-off: stints NOT-BUILT in Task 1 (capacity), so the gate failed closed. N14 external preseason win totals: DATA-GAP (Basketball-Reference terms unreadable, nothing fetched) | not tested |
| **DATA-GAP** | player tracking (rim deterrence, hustle): stats.nba.com timed out, Second Spectrum / Synergy licensed; travel km: arena coordinates refused; Cleaning the Glass: paid (in-lab garbage-time filter used instead); trade-deadline dates: proxied by the All-Star break | not testable here |

Coverage restrictions (pinned before outcomes): N1-N4 and N9 restricted to 2018-19 on; N11 to 2021-22 on.

**Task 1 data defect, set to missing, not fixed.** The Task 1 base table's 173 `player_sum` box rows are all zero
(2016-17 / 2017-18 plus 12 in 2020-21), and the 2017-18 team box has misaligned TOV / STL / BLK / PF. Task 2 set them
to missing before the pin (2017-18 possessions use a TOV proxy of 14.0); this is why N1-N4 and N9 start in 2018-19.
The Task 1 files were not edited.

Ablations: J1 drop-one-group runs on the holdout are descriptive only (the largest drop costs: a spread N8 0.028; a
total V2 0.345; b total N12 0.981). They carry no verdict.

## Data gaps and sources

From `scripts/nba_research/lab_261127/SOURCE_REGISTER.md` (21 public GETs, generic User-Agent) and `DATA_INVENTORY.md`.

- **Operator terms flags.** ESPN (Disney) terms forbid automated extraction ("robot, spider, script, or other
  automated means ... data mining or web scraping"). The project's existing ingestion and the held research files
  depend on ESPN; this phase added no new ESPN capture. Polymarket's site terms forbid "data mining tools, robots,
  crawlers" on the Site; the held US data comes from the gateway API the system already uses.
- **Current-season only (unusable for walk-forward):** Polymarket US snapshots and `polymarket_intl/`; the ESPN
  injuries endpoint; the runtime `injury_reports/nba/` (7 dates); the DraftKings pre-tip capture (5 dates,
  2026-11-21 to 25).
- **Leaky, never read:** the live ESPN summary fetch-time keys (standings, seasonseries, injuries, pickcenter, odds,
  againstTheSpread, winprobability, leaders, news, article). Parsers used an allowlist (boxscore, plays, header,
  gameInfo).
- **Benchmark only (no capture time):** the Kaggle closing lines and the ESPN book-median close. Every close-based
  number in this phase is a PROXY. ML devig in the archive is missing for 2023-24 on, so S1 used the ESPN book median.
- **PIT history held:** teamrankings line movement (2016-17 to 2022-23 only, zero after); official injury reports
  (2021-22 on, `observed_at_utc`).
- **DATA-GAP:** stats.nba.com (timeout); pbpstats (terms UNVERIFIED); Basketball-Reference (terms and bot pages 403);
  Cleaning the Glass (paid); Second Spectrum / Synergy (licensed, 401); Wikipedia arena coordinates (403 to the
  generic client).
- **CAPTURE candidates:** NBA referee assignments (the page states posting at about 9:00 am ET each game day; no held
  pregame capture exists); The Odds API historical odds (paid key; its page lists 10-minute snapshots from 2020-06-06
  and 5-minute from September 2022; pricing page: 500 free credits per month, 20K $30 and 100K $59 per month; terms
  UNVERIFIED).
- **Polymarket fee schedule (carried from the orchestrator's task report, not in any NBA artifact):** a fee-page
  reading of 0.0695 x p x (1 - p) with a 70% API taker rebate through 2026-12-31. Applicability to this account is
  unverified, and so is the maker-fee premise (`auto_buyer_ledger.py` models a post-only remainder as fee-free; 0 of
  the 2 NBA paper rows is a maker fill). No verdict assumes either.

## Exact next step

**On the prediction side: none. The market is efficient to our data.** Across 91 screened candidates, 1 holdout
candidate, 2 edge cells and 3 structure tests, nothing made our forecasts closer to the close, and nothing beat the
close net of the taker fee. v9, v9.2 and lr-v5 trail the close in every prior-season window, and their disagreement
with it carries no signal.

The plan's rule order, applied literally:
1. Rule 1 fires mechanically: a spread reads IMPROVES-MODEL-PROVISIONAL, so it would name a shadow challenger "v9 +
   V10 cover calibration". **This document declines it** (a recorded deviation). V10 is a near-constant 50% at the
   close, adds no forecast skill, creates no edge, and no serving change is recommended.
2. Rule 2 does not apply: no target-(b) cell and no S1 is GO-PROVISIONAL.
3. **Rule 3 applies: S2 total is VALUE-CONFIRMED.** The next step is the Task 3 capture design, as a proposal only.

**The one step: a synchronized 5-minute pre-tip DraftKings + Polymarket ladder capture (PROPOSAL, nothing built or
scheduled).** From `structure_card.md`:
- **What it tests.** The untested premise behind S2: after a book moves a line by 1 point or more, does Polymarket
  still offer the pre-move price, net of the taker fee, long enough to take. That test is **price-only and
  outcome-free**, so it is allowed under the current-season ban. Grading any captured 2026-27 game stays banned; a
  graded confirmation needs a separate operator decision (a forward window).
- **Design.** Every 5 minutes from T-6 h to tip, one pass reads both sources inside the same 30 s window and stamps
  one capture_id. Both are live captures with observed_at_utc, so the joint capture is point-in-time by construction.
  Storage: runtime `odds/nba/<date>/sync_ladder.jsonl` (one row per contract per pass, prices as probabilities).
- **Cost and terms.** Polymarket US is the existing authenticated client (no new cost). The DraftKings side is the
  open question: the ESPN route carries the Disney automated-extraction flag; a licensed feed (The Odds API) has
  terms and NBA coverage UNVERIFIED and is paid ($30 per month for 20K credits or $59 for 100K, per its pricing page).
- **Honest expected value: low.** The historical margin is thin (54.4% against a 52.25% bar), the history is
  teamrankings items from 2016-17 to 2022-23 graded at a price that was available at the book that posted it, and the
  current-season price-only look (no verdict) found a negative median stale gap net of the fee.

**First action for the operator (one decision, nothing runs before it):** decide which DraftKings line source the
capture may use: the existing ESPN pre-tip capture, accepting the Disney automated-extraction terms flag, or a
licensed feed such as The Odds API after reading its terms page (UNVERIFIED in the register). No build, schedule or
spend starts before that decision.

Not chosen, and why:
- **The Odds API historical backfill to replicate S2 on 2023-24 to 2025-26** (seasons with no teamrankings movement,
  so unread for S2): it would re-test value on history only, not the Polymarket premise, and NBA coverage and terms
  are UNVERIFIED.
- **Paper resting-order cohort (maker fills)**: maker vs taker is worth about 2.7 cents per key, but the maker-fee
  premise is UNVERIFIED, every NBA paper row is an immediate fill, and the 61-minute snapshot cadence is too coarse.
- **Pregame referee capture**: N12 passed nothing and can never carry a GO alone.
- **Stint-level RAPM (N13)**: never built; a follow-up for the operator to schedule, not the most promising lead.

## Operator decisions needed

1. **The DraftKings line source for the synchronized capture** (the first action above), including the ESPN and
   Polymarket terms flags.
2. **The confirmation window.** None exists under the current-season ban. a|cover|V10 stays PROVISIONAL until the
   operator names one, though it needs none in practice: it is not a better model. S2 total needs the price-only
   premise test first, and a graded forward confirmation would need a window the operator names.
3. **The price-only descriptive reading of the rule.** Task 3 read the rule as allowing outcome-free, price-only
   current-season descriptives (maker vs taker, trade-through, ladder coherence, Polymarket lag). The operator can
   veto that reading; no verdict depends on them.
4. **Unbuilt operator-named groups as follow-ups:** N13 stint-level lineup RAPM / on-off (stints NOT-BUILT), N14
   preseason win totals (terms), N7 travel km (arena source), player tracking (licensed).
5. **The Task 1 base-table defect** (173 all-zero `player_sum` rows, misaligned 2017-18 TOV / STL / BLK / PF): fix
   it in a later phase if early-season-2018 box features matter; here it was set to missing.
6. **The fee constants** (0.07 live vs 0.06 in the anchor-v10 artifact and forward report) and the unverified
   fee-page rebate.

Information for the operator, not a recommendation (inference, not tested here): v9's served cover probability
scores worse than a constant 50% at the close in every prior season, so spread edges computed from it against prices
near the close are mostly noise.

### Deviations and upstream disclosures

- **First-sighting ledger baseline replaced** by the outcome-free inventory and prior-season replay (operator hard
  rule).
- **Next step departs from the plan's mechanical order** (rule 1 declined; see Exact next step).
- **Holm convention:** the 14 empty holdout slots enter at p = 1; the structure p's are post-run normal
  approximations (T3 E14) and the V10 p is the bootstrap floor.
- **Feature-lab rule amended twice before any real outcome join** (78dc3521, d50353d5; found by fabricated-score dry
  runs): plumbing permutes the residual for (b) and V10, and V10 cover / over are grouped with spread / total for the
  3-per-market cap. Grids, candidates, K, metrics and NO-GO conditions unchanged. First pin sha `f59af5b0c71a`, final
  `9b248c3c8e9a` (T2 D12).
- **T2 D6:** the defect check before the pin included one guarded diagnostic join of prior-season home scores against
  team_games points (prior seasons only).
- **T2 D17:** the J1 drop-one ablations read holdout outcomes for non-shortlisted J1 models, descriptive only, as the
  plan's step allows.
- **T2 D16:** the card's plain-reading section was added after the single read, re-rendered from the saved JSONs
  (rendering only).
- **T3 E7:** an orientation read of the 2 NBA paper rows printed a current-season `closing_price` (a price, not an
  outcome); it is used nowhere.
- **T3 E14:** `p_one_sided_normal_approx`, `median_abs_move_pts` and a plain-words line were added to the structure
  card after the real run; no statistic or verdict changed.
- **T1 D1:** the lab's lines come from the Kaggle archive; 13 of 2,811 overlap rows differ from the cached production
  lines (SOURCE-MISMATCH, never a sign flip).
- **Split:** validation starts 2023-01-05 (the plan's 2023-01-11 was a planning estimate; T1 D10, T3 E1).
- **Process:** T1-T4 commits carry the brief's `Claude Sonnet 5.5` trailer, not the harness's Opus 5.5. The
  task-observer skill was not invoked in these subagent runs.

### Could not verify

- The Polymarket fee-page rebate (0.0695, 70% API taker rebate through 2026-12-31): in no NBA artifact; carried from
  the orchestrator's report.
- The maker-fee premise (UNVERIFIED in Task 3).
- The Odds API terms, NBA coverage, whether it offers a live NBA DraftKings feed at a 5-minute cadence, and whether
  its free tier includes historical odds.
- NBA.com terms completeness (client-side loading), pbpstats terms, Basketball-Reference terms.
- Whether the n 2,145 (holdout.json) vs n 2,155 (baseline prod-root holdout) row difference matters; neither card
  explains it, and this document does not.


---
**CORRECTION 2026-11-27 (later the same day):** this document and the phase-1 work state "no tests on settled 2026-27 games" as an operator rule. That was a misreading. The operator's words were "NO IM TELLING U TO TEST ON 26-27 SETTLED GAMES": the settled 2026-27 games are the intended forward test. The phase-1 results here use prior seasons only and are NOT a read of 2026-27. The forward read is in the matching *_forward_261127.md. Do not reinstate the ban.
