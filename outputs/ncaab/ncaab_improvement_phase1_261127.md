# NCAAB model improvement, phase 1: synthesis and verdict (quick-261127-2zu Task 4)

Written 2026-11-27 from the committed result files only. No statistic is recomputed here and no outcome was read for
this document. The only arithmetic is the Holm adjustment over p-values the cards already pin, plus one square root
that is labelled where it appears. Season 2026-27 was never joined to an outcome for any test (operator hard rule:
no testing on settled 2026-27 games). Prices are in percent or cents only.

Inputs:

| Stream | Result file | Rule | sha256 (first 12) | Status | Commits (pin, result) |
|---|---|---|---|---|---|
| B: feature lab (Tasks 1-2) | `outputs/ncaab/feature_lab_261127/holdout.json`, `feature_lab_card.md` | `ncaab-feature-lab-rule-1` (amendment A1) | `58833750c854` | OK | a588382c, a1be8c98, 83ae2e69 (A1); 14c645d2, 5f7bd9b1 |
| A: Polymarket price gap + execution appendix (Task 3) | `outputs/ncaab/pm_gap_261127/pm_gap_card.json`, `pm_gap_card.md` | `ncaab-pm-gap-rule-1` | `b7946dc8243b` | OK | a5258d62; 5aa02aaa, 2a4ea58a |

Each rule_sha256 in the result JSON matches its committed `.sha256` stamp. The Stream B locked holdout was read exactly
once, under sha `58833750...` (`read_log.jsonl`: one line, 2026-11-27T09:55:49Z, 7,412 rows, 0 rows of 2026-27). No
stream is NOT-RUN.

**Nothing served or promoted was changed by this phase, and this phase recommends no such change.** Any use of V10 or
J1 below is a separate, governed, shadow-first decision for the operator.

## Verdict table

| Stream / cell | Rule sha (12) | Tests | Holdout result | Verdict |
|---|---|---|---|---|
| B improve-model, spread (a:spread) | `58833750c854` | 3 of K_h = 15 | V10 (beta calibration of the served cover probability) cover Brier +0.0071 [0.0047, 0.0096], adj LB +0.0035, PASS. J1 (joint ridge) margin MAE +0.066 [0.030, 0.101] points, adj LB +0.013, and cover Brier +0.0026 [0.0013, 0.0039], adj LB +0.0007, PASS. J2 fails (adj LB -0.0005 MAE). | **IMPROVES-MODEL-PROVISIONAL** (V10 is calibration, not a better margin; J1 is a small margin gain) |
| B improve-model, total (a:total) | `58833750c854` | 3 of 15 | V10 over Brier +0.0072 [0.0051, 0.0092], adj LB +0.0041, PASS. N3 (shot profile) passes only on over Brier (adj LB +0.00016), fails on MAE (adj LB -0.0017), and its raw-served over-Brier CI [-0.0003, 0.0018] includes 0. N4 fails. | **IMPROVES-MODEL-PROVISIONAL** (V10 only; N3 is not counted as a real improvement, see Honest verdict) |
| B improve-model, moneyline (a:moneyline) | `58833750c854` | 3 of 15 | J1, J2, N7 re-scored at their spread fits: moneyline Brier adj LB -0.0003 each | **NO-IMPROVEMENT** |
| B edge vs ESPN close, spread (b:spread) | `58833750c854` | 3 of 15 | J1 at 2.0 pts: 210 bets, 59.0% hit, taker ROI +11.9% [-0.8%, +24.0%], ROI adj LB -9.7%, MSE-delta adj LB -0.54. N1: 1,140 bets, 52.8%, ROI +0.1%. V5: 914 bets, 47.3%, ROI -10.4%. | **NO-GO** |
| B edge vs ESPN close, total (b:total) | `58833750c854` | 0 of 15 (3 slots empty) | nothing shortlisted on validation | **NO-GO** |
| A price gap, spread | `b7946dc8243b` | 2 of K_A = 6 | t=0c: 480 trades, CLV vs close-fair -2.21c, Bonferroni LB -2.62c; t=2c: 289 trades, -2.27c, LB -2.81c | **NO-GO** |
| A price gap, total | `b7946dc8243b` | 2 of 6 | t=0c: 472 trades, -2.14c, LB -2.56c; t=2c: 322 trades, -2.05c, LB -2.55c | **NO-GO** |
| A price gap, moneyline | `b7946dc8243b` | 2 of 6 | t=0c: 331 trades, -1.43c, LB -2.01c; t=2c: 132 trades, -2.29c, LB -3.38c | **NO-GO** |
| A execution (maker fee, resting-bid fill) | `b7946dc8243b` | 0 (descriptive) | maker-fee premise UNVERIFIED; fill feasibility UNRESOLVABLE AT THIS CADENCE (median quote gap 119 min, pre-registered cut 30 min) | **INSUFFICIENT-N** (mapping of the card's UNVERIFIED / UNRESOLVABLE; no verdict test) |
| A coherence (ladder arbitrage) | `b7946dc8243b` | 0 (descriptive) | 0 executable arbitrage instants after both taker fees, over 13,259 pre-start instants | **NO-GO** (mapping of the card's descriptive count; no verdict test) |

Totals: GO-PROVISIONAL **0** in every betting cell (Stream B target b and all of Stream A). IMPROVES-MODEL-PROVISIONAL
**2** (a:spread, a:total), NO-IMPROVEMENT 1 (a:moneyline). Every pass is PROVISIONAL (see Seal conflicts).

Stream B target (b) price: 51.0c median ask plus the taker fee 0.07 x p x (1 - p), 52.749c all-in (break-even about
52.7%). The b:spread J1 MDE at its validation bet count (244 bets) was 8.0 points unadjusted and 11.4 points at K_h 15,
so its 59.0% on 210 holdout bets is well inside noise at the charged alpha.

### Rule amendment (carried into every Stream B verdict)

- The first plumbing run under rule `f03973e4968c...` (commit fdcdbeb4) STOPPED at LEAK_SUSPECT. The share of
  candidates with a plain 95% LB above 0 on shuffled outcomes was 21.6-26.8% per seed (stop line 10%), almost all
  in the a:total cell.
- Cause: target (a)'s baseline was the raw served number, while every candidate ridge got a train intercept. Served
  totals ran -1.79 points on the train residual (the v7_served_export total reproduction on its train rows, per the
  T2 notes, not a live-serving finding). Any candidate therefore "improved" by correcting the offset: the
  intercept-only reference improved shuffled validation MAE by 0.101 [0.060, 0.144] points, and 24.7% of candidates
  passed on shuffled outcomes (seed 1).
- Amendment A1 (sha `58833750...`, commit 83ae2e69): the target (a) baseline is served + the train-window mean
  residual, the same intercept the candidates fit. It is **POST-HOC with respect to the train and validation
  windows**: their outcomes had been joined under the superseded sha, and the amendment was motivated by that run.
  It was made before any holdout read, and the holdout was read once, under the new sha. Plumbing under A1:
  NO_LEAK (2.1-7.2% per seed).
- On the holdout the train intercept alone did NOT help totals against raw served (MAE -0.021 [-0.063, 0.020]). So
  the amended baseline was a slightly easier bar there. This changes the picture only for N3: V10 and J1 also clear
  zero against the raw served number in the card's descriptive columns (V10 spread cover Brier +0.0071 [0.0047,
  0.0097], V10 total over Brier +0.0070 [0.0053, 0.0087], J1 MAE +0.066 [0.030, 0.101]). N3's raw-served intervals
  include 0.

## Global multiplicity

Holm over the 21 verdict tests the plan fixed up front: 15 Stream B holdout slots (K_h = 15) plus the 6 Stream A rules
(K_A = 6). p is each test's pinned one-sided p: the candidate's primary-metric `p_one_sided` in holdout.json, and
`p_one_sided` per rule in pm_gap_card.json. Stream B filled 12 of its 15 slots; the 3 empty b:total slots enter at
p = 1. That is the card's own convention: it reproduces the card's `holm_p_kh` (K 15) for all 12 scored tests.
Bootstrap p-values come in steps of 1/4001 (4000 resamples); three tests sit at the floor, 1/4001.

| Holm rank | Stream | Test (primary metric) | p one-sided | Holm-adjusted p (m = 21) | Pinned verdict |
|---|---|---|---|---|---|
| 1 | B | a:spread J1 (margin MAE) | 0.00025 (1/4001) | **0.0052** | PASS |
| 2 | B | a:spread V10 (cover Brier) | 0.00025 (1/4001) | **0.0052** | PASS |
| 3 | B | a:total V10 (over Brier) | 0.00025 (1/4001) | **0.0052** | PASS |
| 4 | B | a:spread J2 (margin MAE) | 0.00175 (7/4001) | **0.0315** (below 0.05) | no (see note 1) |
| 5 | B | a:total N3 (total MAE) | 0.00675 | 0.1147 | PASS via over Brier (see note 2) |
| 6 | B | a:moneyline J1 at spread fit (ml Brier) | 0.00700 | 0.1147 | no |
| 7 | B | a:moneyline J2 at spread fit (ml Brier) | 0.01000 | 0.1500 | no |
| 8 | B | a:moneyline N7 at spread fit (ml Brier) | 0.05324 | 0.7453 | no |
| 9 | B | b:spread N1 (MSE delta) | 0.09898 | 1.000 | no |
| 10 | B | a:total N4 (total MAE) | 0.10322 | 1.000 | no |
| 11 | B | b:spread J1 (MSE delta) | 0.33592 | 1.000 | no |
| 12 | B | b:spread V5 (MSE delta) | 0.98650 | 1.000 | no |
| 13-15 | B | b:total: 3 empty slots | 1 (by convention) | 1.000 | not scored |
| 16-21 | A | spread, total, moneyline at t=0c and t=2c | 1.000 each | 1.000 | NO-GO |

Result: four tests sit below 0.05 at m = 21. J1 spread, V10 spread and V10 total (adjusted p 0.0052) are pinned
passes. J2 spread (0.0315) is not upgraded, see note 1. N3 total is a pinned pass at an adjusted 0.1147, see note 2.
Every Stream A test and every target (b) test sits at an adjusted p of 1.000.

Two disagreements with the pinned verdicts are stated, not resolved. The pinned verdicts govern:

1. **a:spread J2** comes out at Holm 0.0315, below 0.05, yet its pinned verdict is "no". The rule tests the joint
   models at one-sided alpha 0.05/(15 + 30) = 0.00111, which charges the union prior K of the already-tested groups
   inside J1/J2. Holm at m = 21 carries no prior-K charge, and J2's p of 0.00175 is above 0.00111. It is not upgraded.
2. **a:total N3** is a pinned PASS through its over Brier (p 2/4001, adj LB +0.00016). On its primary MAE p it is at
   Holm 0.1147. Using the passing metric's p instead would rank it 4th at 18 x 2/4001 = 0.009. The table keeps the
   primary p, one per test, as the card does.

J1's own alpha of 0.05/45 already contains the prior K of the N7 (P1 availability) and N8 (P2 returning production)
groups; that charge is already applied, not an extra one.

Context charged but not folded into a second adjusted number:

- **The validation screen**: 97 tests (target a 50, target b 47; the plan budgeted 89 core and at most 99), used only
  to set the shortlist. A validation pass is never a verdict.
- **Prior reads of the same windows**: 1m8 `ncaab-residual-rule-1` (K 9 per market; fit 2023-2024, validation 2025,
  NO PICK) and protocol 261120 (sha `72a8a9ff...`; K 21 spread, 20 total, 14 moneyline; development window 2023-2026
  leave-one-season-out). ALREADY-TESTED families and the joint models are charged these at the holdout.
- **The superseded first run** (rule `f03973e4...`) joined train and validation outcomes and stopped at plumbing.
  It produced no verdict test, but it is why the amendment counts as post-hoc for train and validation.

## Honest verdict

**Nothing beat the line.** No feature, ladder variant or joint model produced a betting edge against the ESPN closing
line net of the taker fee, on spread or total. No Polymarket price-gap rule earned positive closing-line value on any
market. Our own forecasts did get modestly better in two narrow ways, both provisional.

- **V10 (spread and total) is a recalibration, not an edge.** It is a beta calibration of the served cover and over
  probabilities; the mean (the served margin or total) is unchanged. It improves cover Brier by 0.0071 and over
  Brier by 0.0072 on the holdout (the cards pin the deltas, not the baseline Brier level). That says the served cover and over probabilities are
  overconfident relative to the close. It is not a better margin and not a reason to bet more.
  - Caveat: v7 is in-sample for its 2023-24 fit seasons, and those include 2023 train rows, so part of the beta map
    was fit on in-sample served probabilities.
  - Served v6 total uses the market line as an input.
- **J1 (spread joint ridge) is a small margin gain.** On the holdout it lowers margin RMSE from 11.453 (bias-corrected
  served v7) to 11.353 points and MAE by 0.066 points. The ESPN close on the b:spread holdout rows has MSE 124.59
  (pinned `mse_baseline`), which is RMSE 11.162 by my own square root. The n matches (7,407), but the cards do not
  show the row sets are identical. On that reading the served-to-close RMSE gap is about 0.29 points and J1 closes
  about 0.10 of it, roughly a third. J1 still trails the close, and its target (b) edge is NO-GO.
  - J1's drop-one ablation: the gain shrinks most without N8 (to 0.044), N2 (0.047), N1 (0.048) and N7 (0.051).
    N7 and N8 are ALREADY-TESTED groups (P1 availability CONFIRMED with edge False; P2 returning production
    NOT_ELIGIBLE), so part of J1's gain re-uses information whose prior K is charged.
  - The plan's 11.13 close-line RMSE comes from a different window and is not used here. No holdout close-line MSE
    is pinned for totals, so the totals gap to the line is not stated.
- **N3 (totals shot profile) is not counted as an improvement.** It passes only on over Brier, by an adjusted bound
  of 0.00016. It fails on MAE, and its intervals against the raw served total include 0.
- **Moneyline:** nothing improved v7m.
- **Polymarket (Stream A):**
  - On the rule-selected sides the ask sits about 4c below the ESPN open-fair price (+3.87c to +8.43c mean gap).
    Across all near-line sides the mean gap is about -3c (spread -3.02c, total -3.11c, moneyline -1.91c).
  - The close then moves toward Polymarket. CLV after the fee is negative on every rule (Bonferroni LB -2.01c to
    -3.38c).
  - Our own models' first-sighting keys have negative CLV against close-fair too: spread v7 -2.90c (n 155), total v6
    -2.92c (n 150), moneyline v7m -1.54c (n 65). This is descriptive and carries no verdict.

### First-sighting ledger baseline (step 0, 261126-uwm)

Real ledger, taker-fee-netted, first sighting per key, BBO provenance only: spread v7 98-93 (51.3%, z -0.07, net ROI
-3.9%), total v6 95-88 (51.9%, z 0.28, -1.3%), moneyline v7m 63-51 (55.3%, z -1.57, -13.1%). None is significant.
This phase did not re-grade it: 2026-27 is sealed.

### Execution and coherence (Stream A appendix, descriptive)

- **Maker-fill appendix:** a later snapshot traded through a resting bid on at least 36.3% of 369 first-sighting
  keys (134 filled). Those fills average -1.36c CLV against the last pre-start mid as maker, against -5.43c for
  taking the same keys. Quotes are a median 119 min apart (p90 323 min), so fills are a lower bound and fill CLV is
  unresolvable.
- **Maker-fee premise:** UNVERIFIED. The auto-buyer ledger holds 24 NCAAB rows and 1 fallback row.
- **Fee:** the Polymarket fee page banner reads "70% API taker rebate through Dec 31". Applicability to our orders is
  UNVERIFIED, so the modelled 0.07 x p x (1 - p) fee may overstate the real API taker cost.
- **Coherence:** zero executable ladder arbitrages after fees. Most mid violations sit on far, one-sided rungs.
- **Orientation:** 157 ledger keys (spread 67, total 46, moneyline 44) have home and away reversed against ESPN. All
  157 are ESPN neutral-site games, where the home label is arbitrary. The pinned pass excludes them; a re-oriented
  pass is descriptive.

### Serving scope note

At ingest the NCAAB serving path drops first-half, quarter and team-total spread and total markets
(`polymarket_us.py`, `FULL_GAME_LINE_LEAGUES` / `FULL_GAME_LINE_TYPES`). There is a narrow gap: the filter applies
only when the legacy market-type string is present. Pooling of market families in the research counts therefore does
not affect what serving trades.

## What is new versus already tested

From `scripts/ncaab_research/feature_lab_261127/FEATURE_INVENTORY.md`:

- **NEW, now tested, no verdict pass:**
  - N1 offensive and N2 defensive four factors;
  - N4 steal, block and foul rates;
  - N6 bench, minutes concentration and star dependence;
  - N9 form, consistency, close-game luck and last-5 SOS;
  - N10 home/away split, neutral interaction and in-conference flag;
  - N11 schedule density, travel, elevation and time zone;
  - N12 early-season prior (a new form, P2's K charged);
  - V7 regression to the mean of 3P% and FT%;
  - N13 height and tenure with the program (conditional);
  - N15 dated AP poll points (conditional).
  - N1 and N4 reached the shortlist (b:spread N1, a:total N4) and failed at the holdout.
- **NEW, passed narrowly:** N3 3PA rate and FT points share (total over Brier only; not counted, see Honest verdict).
- **IMPROVED (existing-feature ladder), no pass:** V2 recency, V4 empirical-Bayes shrink to the conference prior, V5
  team home-court edge, V8 nonlinear rest and travel (1m8 charged), N5 pace mismatch (1m8 tempo_adj charged).
- **ALREADY-TESTED, charged:**
  - V1 opponent-adjusted efficiency (C1/C2), V3 margin capping (B2), V6 tempo-efficiency totals (T1/T2), V9 carry
    (D1, P2), N7 availability (P1), N8 continuity and returning production (P2).
  - V10 calibration (B1, B3, T3, A_ml_w0) is the one ALREADY-TESTED family that passed, on cover and over Brier.
- **Joint models J1 (ridge) and J2 (GBM):** NEW forms that charge the union prior K. J1 passed on a:spread. J2 failed.

## Data gaps and sources

From `scripts/ncaab_research/feature_lab_261127/SOURCE_REGISTER.md` (library: 39,346 games, season years 2019, 2020,
2022-2026):

| Gap | Missing source | Status | Point in time |
|---|---|---|---|
| Rim / mid / three shot zones | play-by-play coordinates (ESPN summary; CBBD plays `shotInfo` null in 2018) | EXCLUDED-TERMS (ESPN) pending operator; CBBD about 40k calls, more than 13 months of quota | history input |
| Garbage-time-adjusted margins | play-by-play | same blocker | history input |
| Experience / class | none held (CBBD `startSeason` is tenure with the program) | DATA-GAP | n/a |
| Coach tenure | CBBD `coaches` returned 404; ESPN coach is current-season only | DATA-GAP, N14 dropped before the pin | **current-season-only** (ESPN) |
| Torvik T-Rank archive | cbbdata account (credentials absent) | DATA-GAP; cost UNVERIFIED | PIT backfill per the existing fetcher (UNVERIFIED) |
| KenPom / EvanMiya / Haslametrics / ShotQuality / Synergy | subscription, 403, or no dated archive | DATA-GAP; costs UNVERIFIED | EvanMiya and Haslametrics **current-season-only** as observed |
| CBBD season ratings | dated archive | DATA-GAP | leaky (season-final) |
| Referees | pre-tip assignment source | DATA-GAP (ESPN officials have no assignment timestamp) | not PIT-verifiable |
| Late news, starting lineups | timestamped pre-tip capture | DATA-GAP; Stream A capture design only | going-forward only |
| ESPN BPI predictor pre-tip | ESPN core predictor | EXCLUDED-TERMS pending operator; one probe was pre-tip | PIT on one probe, UNVERIFIED in general |
| ESPN team roster, ESPN weekly rankings | n/a | DATA-GAP | **current-season-only** |
| Decision-time line, line movement | timestamped line feed | none held; capture design in pm_gap_card | going-forward only |

**ESPN terms.** The Disney Terms of Use, clause (x), prohibit automated extraction ("robot, spider, script ... data
mining or web scraping"). That ESPN's API falls under these terms is UNVERIFIED. Any new bulk ESPN backfill
(play-by-play, the BPI predictor) therefore needs an operator decision before it is built. That includes the ESPN BPI
predictor pre-tip, which the orchestrator's dispatch names as the most promising untested source: one probe showed it
last modified before tip, and it would be a ready-made independent forecast. The source register itself calls the
cbbdata Torvik T-Rank archive "the strongest external-rating candidate"; it needs an operator-registered cbbdata
account (cost UNVERIFIED).

Era caveats from the card: 2019-2022 lines include projection providers; arenas are today's applied to the past; 7-9%
of 2019-2023 player lists miss a player (N6/N13 use complete sides only, while N7, N8, V9 and N12 come from the same
lists); and the 2019/2020/2022 served baseline reads another session's untracked `confirmation_v5_preds.jsonl`.

## Exact next step

The plan's first branch fires: target (a) improved, provisionally. The named feature is **V10, the beta calibration
of the served v7 cover and v6 over probabilities**. The evidence file is `outputs/ncaab/feature_lab_261127/holdout.json`
(a:spread:V10 and a:total:V10, rule sha `58833750c854`).

**The single next step is a shadow-only forward log of V10.** Freeze the V10 beta parameters, fit on seasons before
2026-27 under a new pinned rule. Then log the V10 cover and over probability beside the served one for each 2026-27
NCAAB spread and total decision, in a research-only file, with no outcome read. Score it only at the sealed 2026-27
forward check, after 2027-04-15 or on an explicit operator go-ahead.

- This is the cheapest test that can confirm or kill the only robust result.
- It changes nothing served. If it holds, any calibrator change goes through the governed path:
  `production_feature_ablation` / `roadmap_challenger` walk-forward ablation, then the `model_promotion` command,
  run by the operator. That is a separate decision.
- It is a probability-honesty check, not a betting edge. Shrinking overconfident cover and over probabilities shrinks
  the edges the buyer sees. That is consistent with our first-sighting keys' negative CLV, but this phase does not
  test it.

**Precondition (UNVERIFIED, must be settled first).** Repo copies of calibrator files exist:
`data/calibration/models/ncaab-spread-v7.spread_calibrator.json` and `ncaab-total-v6.total_calibrator.json` (a
directory listing only; which copy serving reads, repo or runtime root, was not checked). The
lab's "served" probability is the t8 or normal CDF of the exported served mean and scale. No card establishes whether
live serving already shrinks those probabilities after that point. If it does, a V10 shadow log may add nothing, and
the comparison has to be against the post-calibrator probability instead.

**J1 is not the next step.** It needs the full live feature library, its gain leans partly on already-tested groups,
it closes about a third of the RMSE gap to the close, and its edge is NO-GO.

**If V10 dies at the forward check:** on this phase's evidence the market is efficient to our data, and the next
information source to buy or capture would be the ESPN BPI predictor pre-tip (terms decision) or a cbbdata Torvik
archive (account).

**Exact first action for the operator:** run `/gsd-quick "NCAAB V10 shadow log: read-only check whether the live
ncaab-spread-v7 / ncaab-total-v6 calibrators already shrink cover/over probabilities; if not, pin a rule, freeze
pre-2026-27 V10 beta params, and log p_v10 beside served p for 2026-27 decisions, outcome-free, scored only at the
sealed forward check"`.

## Seal conflicts for the operator

1. **Every pass is PROVISIONAL.** The holdout (2025-02-09 onward, inside 2024-25 and 2025-26) overlaps windows that
   earlier grids read: protocol 261120's development window 2023-2026 and 1m8's validation season 2025. It is
   "unscored for this rule, not unread". It also covers 1m8's 2026 holdout season, which 1m8 never scored; this
   phase's holdout read is what spends it (this follows from the plan's window dates, not from a card). Confirmation needs the sealed 2026-27 forward check, not before
   2027-04-15 without an explicit operator go-ahead.
2. **The 261120 confirmation window is spent.** 2019, 2020 and 2022 were protocol 261120 addendum v2's once-only
   confirmation seasons. They were used here as TRAINING rows, which spends that window for any future confirmation
   of a related candidate (P1, A_ml_w0 and anything built on the same groups).
3. **The rule amendment is post-hoc for train and validation** (see Rule amendment). The operator decides whether
   the holdout result under sha `58833750...` counts. It was read once, after the amendment, with no holdout outcome
   loaded under the superseded sha.
4. **No 2026-27 outcome was joined or scored** (`OUTCOME_JOIN_2027 = no`; `rows_2027_reaching_outcome_join: 0` in
   every Stream B JSON). Two Task 3 disclosures:
   - scratch probes touched 2026-27 outcome fields of one played game (the ESPN `moneylineWinner` / `spreadWinner`
     flags were printed). This rests only on the Task 3 executor's report to the orchestrator; no committed card
     records it.
   - the maker-fee check parsed whole auto-buyer rows before keeping only the fee and fill fields (recorded in
     `pm_gap_card.md`, Seal note).
   Nothing outcome-bearing was stored or scored. Separately, Task 3 fetched outcome-free 2026-27 ESPN lines
   (2026-11-02 to 11-26) into new files, and Task 1 read 2026-27 Polymarket prices for the price assumption.
5. **The 2026-27 first-sighting step was not run.** The step-0 baseline above stands as the last graded read.
6. **ESPN terms (clause (x))** gate any new ESPN play-by-play or predictor backfill. This is an operator decision,
   not a finding.


---
**CORRECTION 2026-11-27 (later the same day):** this document and the phase-1 work state "no tests on settled 2026-27 games" as an operator rule. That was a misreading. The operator's words were "NO IM TELLING U TO TEST ON 26-27 SETTLED GAMES": the settled 2026-27 games are the intended forward test. The phase-1 results here use prior seasons only and are NOT a read of 2026-27. The forward read is in the matching *_forward_261127.md. Do not reinstate the ban.
