# Roadmap brainstorm, 2026-12-03

Written 2026-12-03 about 20:00 ET from a read-only pass over the checkout at commit `9acb607b`, the
operator notes, and two small files in the live tree (`E:\MP\data\calibration\models\*.json` and
`E:\MP\outputs\calibration\latest.json`, both written 2026-12-04T00:32Z). Nothing was run, changed or
promoted. No sealed or pre-registered result was opened.

This does not replace `docs/ROADMAP.md`. It adds items that list does not have, re-ranks a few that it
has, and attaches sample-size arithmetic so each test has a date. Items already in `docs/ROADMAP.md` are
cited by their number there (for example "ROADMAP 2.3") and not restated.

**Marking.** `[V]` means checked in a file tonight, with the path. Where the path is a document or a
memory note (`[V docs/...]`, `[V memory ...]`), it means that note says so; the figure was not
re-derived. `[I]` means inferred or estimated and not checked. Season dates and games-remaining counts are `[I]` throughout: they come from general
knowledge of the leagues' calendars, not from a schedule file.

**The goal every item is judged against** (operator, 2026-11-28): predict results more accurately.
Success measures are margin and total error and bias, winner rate, Brier, log loss and calibration on
all settled games, compared with the serving champion on the same games. No item here uses a price,
a closing line or profit as its success test.

---

## 1. Ranked top ten

| # | Item | Why it ranks here | Section |
|---|---|---|---|
| 1 | Repair the calibration tournament, not only its fallback | Four separate defects, all verified in code or in tonight's stored scorecard. It is the only item with a measured accuracy gain waiting (NCAAB spread Brier 0.2612 to 0.2508 on 351 forward-scored picks). The buyer's own calibration lookup also points at a folder that does not exist (section 9, finding B), so any fix has to settle where calibrators live first. | 3.1 |
| 2 | Log a prediction for every game, not only for picks | Every accuracy figure for NCAAB, and moneyline figures elsewhere, describes selected rows. Until every priced game has a stored prediction, no champion can be compared with a challenger on "all settled games", which is the stated goal. | 3.2 |
| 3 | Nightly scorecard from the backup, with an alert scoped to the 19 serving champions | The scorecard exists and is run by hand. `calibration_health.json` reports severe drift across 163 model groups including switched-off sports, so its status carries no signal. | 3.3, 6.2 |
| 4 | Host: free E:, move drive optimisation, finish a RAM test, and add a disk and integrity preflight | E: is at 96% with 39 GB free tonight `[V]`. Most failed runs since 11-26 were whole-machine stalls. Every forward test below depends on unbroken daily capture. ROADMAP 2.1 and 2.2 with two additions. | 6.1 |
| 5 | MLB 2027: rewrite the gates for the accuracy goal and rehearse the champions that have no scored record | The MLB moneyline, run-line and total champions have no settled Flat row under their serving ids since 08-01 `[V scorecard]`, and NRFI is not scored. The offseason plan still gates on closing-line value and return, and its headline candidate gain needs about seven seasons to confirm forward. Fixed deadline, four months. | 2.4 |
| 6 | Re-ask the moneyline decisions made before 11-28 | NBA spread and total already serve the line as the prediction. NBA, NFL and NCAAB moneylines still serve small Elo regressions (NFL fit on 366 games `[V]`). A margin-implied moneyline was declined on 11-22 for a reason that no longer applies. | 2.1, 2.3 |
| 7 | A registry and weekly count-only heartbeat for the six sealed tests | Nothing schedules the NBA injury-side collector or checks its capture. A silent gap costs weeks of an 850-game test that cannot be rerun. | 3.4 |
| 8 | Nightly replay-parity sample and input-default sentinel | The two worst accuracy incidents of the autumn (NFL efficiency inputs defaulted for 16 days; an NCAAB total code change that shifted the mean by a point) were both invisible to tests and found by hand weeks later. | 4.1 |
| 9 | Real-money path: one bundle, in this order | Exit gate, manual-buy limits, unknown-submit matcher (ROADMAP 2.3 to 2.6 and section 4), plus three additions: the calibration lookup (finding B), the fee change on 12-31, and a nightly reconciliation of the live ledger against account positions. | 5 |
| 10 | Offseason refits for NFL, WNBA and NCAAF, decided on multi-season replay | The arithmetic in section 2 shows no forward test can resolve this season for NFL (about 91 games left) or NCAAF (about 45). WNBA spread and total run on hand-set weights `[V]`. The work is replay on history, with accuracy-only gates written before the first read. | 2.3, 2.5, 2.6 |

Not in the top ten on purpose: any new NCAAB, NBA or NCAAF team-level feature search. Section 8 lists
what has already been tried and found not to help, so those are not proposed again.

**How the sample sizes are worked out.** For a paired comparison of two models on the same games,
the games needed for 80% power at a two-sided 95% level are `n = (2.8 x sd / gain)^2`, where `sd` is the
per-game standard deviation of the paired difference and `gain` is the difference to be confirmed. Where
an earlier report gives a 95% interval on `n0` games, `sd = half-width x sqrt(n0) / 1.96`. Games on the
same day are not independent, so each figure is a floor, and a test should also span at least 15 game
days. A gain that was the best of several candidates tested is overstated, which makes the figure a
floor for a second reason. Where no earlier interval exists the `sd` is an assumption and is marked `[I]`.

---

## 2. Accuracy by sport and market

### 2.1 NBA

**What limits each champion.**

- Moneyline `nba-elo-trend-lr-v5`: a logistic regression on three team-level inputs, coefficients fitted
  on 2,104 games ending 2025-06-22 `[V config/models/nba-elo-trend-lr-v5.json]`. It takes the Elo
  probability as a raw number, which caps its output at roughly 18% to 84%; favourites it rated 80% or
  more won 91% over 166 games `[V docs/research/nba-moneyline-accuracy-2026-11-29.md]`. On 144 settled
  games this season it states 68.8% and hits 61.1%, Brier 0.2371 `[V outputs/accuracy_scorecard/261203.md]`.
- Spread and total `nba-anchor-v10`: the model weight is 0, so the prediction is the sportsbook
  consensus line (or the Polymarket mid) with a fixed normal spread of 13.792 points for margin and
  17.615 for total `[V config/models/nba-anchor-v10.json]`. Error is the line's error: 9.80 margin, 14.54
  total on 85 games. It can only improve through information the line does not have at decision time,
  or through a better-shaped distribution around the line.

**N1. Confirm or reject the log-odds Elo moneyline (`C0_ELO` or `C1_TUNED`).**
- Problem: the 11-29 study left this as "INCONCLUSIVE, operator should pick". Holdout gains against v5
  on 752 games `[V docs/research/nba-moneyline-accuracy-2026-11-29.md, lines 154-187]`:
  `C0_ELO` (log-odds Elo, serving settings) Brier -0.0014 (-0.0026 to -0.0001), log loss -0.0052
  (-0.0088 to -0.0012); `C1_TUNED` Brier -0.0024 (-0.0043 to -0.0006), log loss -0.0081 (-0.0131 to
  -0.0028). Validation intervals include zero for both, and validation chose C1's settings.
- Work: freeze one candidate in a pre-registration with log loss as the single verdict statistic,
  scored on games from 2026-12-04. Inputs are the game store only, so nothing needs capturing and the
  scorer can run any time after the games are played. `C0_ELO` is the safer choice: C1 needs Elo
  settings that every NBA model shares through `ELO_CONFIG["nba"]` `[V same study, line 204]`, so it
  would need its own copy of the settings.
- Measure: paired log loss against v5 on all games, day-block bootstrap; winner rate and Brier reported.
- Data, `C0_ELO`: log loss `sd` = 0.0038 x sqrt(752) / 1.96 = 0.053, so
  `n = (2.8 x 0.053 / 0.0052)^2` = about 820 games; Brier `sd` 0.0175, `n` = about 1,225 games. About
  900 regular-season games remain `[I]` at about 7 a day, so the log-loss read falls at the very end of
  the regular season (early April 2027) and the Brier read cannot be made this season.
- Data, `C1_TUNED`: log loss about 620 games (early March), Brier about 910. Both candidates were
  picked from ten, so treat these as floors.
- Effort: half a day. Risk: low (research script). Approval: the operator picks the candidate (the
  study asks him to); promotion needs him too.

**N2. A margin-implied NBA moneyline from the same anchor that serves spread and total.**
- Problem: the operator made the line the NBA spread and total prediction on 11-28, but the moneyline
  still serves the Elo regression. The trained NBA model lost to the line on all five headline measures
  on 3,989 holdout games `[V memory nba-ml-v10-2026-12-02]`, so the line is the more accurate
  predictor of the winner as well `[I: not measured for v5 specifically]`.
- Work: `P(home wins) = Phi(anchor margin / s)`, with `s` fitted walk-forward on seasons with stored
  closes (`data/research/nba_v10/espn_odds`, corrected stamps). Compare with v5 and with `C0_ELO` on
  every game, all three on identical rows. This is a replay, no forward wait.
- Measure: paired Brier and log loss against v5 on all games; reliability table by decile.
- Data: several thousand historical games exist; with an assumed paired Brier `sd` of 0.05 `[I]` a gain
  of 0.005 needs about 780 games.
- Effort: one day for the replay; one more for a serving path if promoted. Risk: this is NBA pricing
  code, and an anchor moneyline will show almost no difference from the price, so the NBA moneyline
  paper cohort would stop finding picks. That collides with the standing rule that paper needs picks.
- Approval: operator, twice (the study framing, then any promotion).

**N3. Check the shape of the anchor distribution, not only its centre.**
- Problem: live misses divided by the stated sigma have a standard deviation of 1.04 for total and 0.87
  for margin on 86 games `[V memory nba-v10-loss-review-2026-12-03]`. If 0.87 holds on a larger sample,
  the margin sigma is about 13% too wide, which understates confidence at every rung away from the line.
  One sigma for all games also ignores that high-total games have wider totals `[I]`.
- Work: on stored closes 2016 to 2026, fit sigma walk-forward (a) as one number per season to date,
  (b) as a function of the total line. Score the full predictive distribution.
- Measure: mean log score and CRPS of margin and total on all games against the fixed-sigma champion;
  coverage of the 50% and 80% central intervals.
- Data: replay on about 12,000 games; a 0.87 ratio is separable from 1.0 at 86 games only at about
  1.7 standard errors `[I]`, so the live figure is a prompt, not a result.
- Effort: one day. Risk: none for the study; a change to served sigma is NBA pricing code.
- Approval: study none; serving change operator.

**N4. Explain the +3.86 total bias before anyone acts on it.**
- Problem: the scorecard shows the served NBA total 3.86 points above the actual on 85 games
  `[V outputs/accuracy_scorecard/261203.md]`. The script reads `inference_inputs.mean`
  `[V scripts/accuracy_scorecard.py:61-82]`, which for v10 is the anchor mean
  `line - sigma x inverse-normal(p_low)` `[V src/model_prediction/cli/forecast_nba_anchor_v10.py:346-353]`,
  not the quoted line. So the figure mixes two things: the market line running high this season, and
  any shift the normal mapping adds when the devigged price is not 50/50 or the anchor is a Polymarket
  mid at an off-centre rung.
- Work: add two columns to the scorecard for anchor models: quoted line minus actual, and anchor mean
  minus quoted line, split by anchor source.
- Measure: the second term should average zero. If it does not, the mapping is biased (ties to N3).
- Data: the standard error of the 85-game bias is about 2.0 points `[I: total sd about 18.4]`, so +3.86
  is under two standard errors. Separating a true +2 bias needs about `(2.8 x 18.4 / 2)^2` = 660 games,
  early March.
- Effort: two hours. Risk: none (read-only script). Approval: none. On the tonight list.

**N5. Protect the one new information source being tested.** The injury-side test (850 games from
12-04) is the only open test of information the line may lack. Its capture is not monitored: see 3.4.

**N6. Before April.** ROADMAP section 4 says v10 treats upcoming games as regular season, but the
forecast module already reads season types from the scoreboard and passes them to the engine
`[V src/model_prediction/cli/forecast_nba_anchor_v10.py:128, 160-220]`. Check whether that roadmap line
is stale or covers a different path, and backfill the 2026 playoff games into `nba_games_all.jsonl`
before the play-in (about 2027-04-13 `[I]`).

### 2.2 NCAAB

**What limits each champion.**

- Spread `ncaab-spread-v7`: the stated cover probability carries no information on logged picks. Raw
  calibration slope 0.0065 on 711 rows `[V E:/MP/outputs/calibration/latest.json, 12-04T00:32Z]`; states
  57.3%, hits 48.9% on 523 games `[V scorecard]`. The margin itself is close to the line (error 9.75).
  The limit is the probability, and the fix is calibration (3.1), not a new feature.
- Total `ncaab-total-v6`: raw calibration slope is negative, -0.43 on 641 Flat rows and -1.20 on 92 Main
  rows `[V same file]`: the more confident it is, the less often it is right. Bias +1.06 on 639 games
  `[V scorecard]`, +1.70 on the 592 rows priced by the current code `[V memory
  ncaab-total-v6-serving-gap-2026-12-02]`. The artifact carries fixed league constants
  (`baseline_points_per_team` 76.06, `league_pace` 68.1, `trained_through_date` 2026-11-12)
  `[V config/models/ncaab-total-v6.json]`.
- Moneyline `ncaab-moneyline-v7m`: only rows where the model's probability exceeded the price are
  logged, so the 110-game figure (states 66.6%, hits 52.7%) is a selected sample and says little about
  the model. A beta calibrator fitted on those 110 rows is being applied now `[V E:/MP/data/calibration/
  models/ncaab-moneyline-v7m.moneyline_calibrator.json: n 110, Brier 0.2529 to 0.2426]`.

**C1. Spread and total probability: fix through 3.1.** Sample arithmetic for the check after a fix:
- Spread: scorecard gain -0.0104 (interval -0.0163 to -0.0034) on 351 picks gives `sd` 0.062; confirming
  a 0.0104 gain needs about 280 logged picks, about 7 game days at 44 a day, so the binding limit is the
  15-day minimum: about two and a half weeks after the fix.
- Total: the two estimates disagree (walk-forward rescale -0.0004, interval -0.0058 to +0.0058
  `[V scorecard]`; nightly tournament temperature -0.0023 `[V latest.json]`). With `sd` 0.066, a 0.0023
  gain needs about 6,500 picks against about 3,100 loggable before the season ends `[I]`. It cannot be
  confirmed this season at the current logging rate. Do not promise a total gain.

**C2. Total level.** Removing a 1.06-point bias improves mean absolute error by only about
`bias^2 / (sigma x 2.5)` = 0.03 points, which would need over 10,000 games to see. The bias itself is
the right statistic: about `(2.8 x 16.5 / 1.06)^2` = 1,900 games. With today's logging (about 26 total
rows a day) that is 73 game days; with a prediction for every Division I game (3.2, about 150 a day
`[I]`) it is 13. Hold any level change until the v6.1 read on 2027-01-14, then test a season-to-date
league baseline in place of the fixed constant as its own challenger. Effort one day; approval operator.

**C3. Player availability (P1) into spread v7 (ROADMAP 2.13).** The confirmed gain is margin RMSE 11.276
against 11.286. A forward check of a 0.01-point gain needs on the order of 20,000 games `[I: sd 0.5]`,
so it can only ever be decided on the walk-forward ablation. Recommendation: low priority; if run, run
it after 3.2 so the before-and-after check is on all games. It adds a live player-box dependency to a
serving path for a hundredth of a point.

**C4. Nothing else.** Section 8 lists eleven NCAAB ideas already tested without gain. The remaining gap
is a pre-tip injury and lineup feed, which does not exist publicly `[V docs/DEBUG.md, handoff archive]`.

### 2.3 NFL

**What limits each champion.**

- Moneyline `nfl-elo-trend-lr-v4`: two inputs, coefficients fitted on 366 games
  `[V config/models/nfl-elo-trend-lr-v4.json]`. Underconfident this season: states 62.1%, hits 66.9% on
  128 games; all-row slope 1.54 `[V scorecard]`.
- Spread `nfl-spread-structural-v7.2` and total `nfl-total-structural-v7.1`: the engines "sit at the
  closing line" (spread Brier 0.2496 on 1,451 replayed games) and the probabilities were then shrunk by
  logit slopes 0.378 and 0.522 `[V docs/DEBUG.md 2026-11-11; artifacts]`. The spread artifact already
  carries `market_weight: 0.8` `[V]`. Seventeen settled games each since promotion.

**F1. No forward test can resolve this season.** About 78 regular-season and 13 playoff games remain
`[I]`. With an assumed paired error `sd` of 2.5 points `[I]`, the smallest detectable gain at 91 games
is `2.8 x 2.5 / sqrt(91)` = 0.73 points, larger than any plausible improvement. All NFL model work this
winter is replay on the 1,489 games with stored closes since 2021 (detectable gain about 0.18 points).

**F2. Re-ask the margin-implied moneyline.** `nfl-moneyline-margin-v1` was not promoted on 11-22 because
"the accuracy gain is the line inside the margin, not edge" `[V docs/DEBUG.md handoff archive,
section 3 table]`. That was the right call under the goal of the time and is the wrong test under the
goal set on 11-28. Work: re-score it against lr-v4 on all replayed games, on winner rate, Brier and log
loss only. Effort half a day (the model exists). Approval: operator for promotion.

**F3. Refit lr-v4 on full history as the fallback** when no line is captured. 366 games is two seasons;
the game store goes back further. One day, replay only.

**F4. Pre-kickoff capture for NFL** (ROADMAP section 4). Without it, "the last decision before the
start" is hours old on Sundays and a decision-time quote can be recorded as the close. The NCAAF worker
is the template. Effort half a day; risk low (append-only capture, shares the exchange rate limit);
approval: a new scheduled task, so operator.

### 2.4 MLB (the only sport with a full offseason and a fixed date)

**Where it stands.**

- The champions have no scored record: no settled Flat row since 08-01 exists under
  `mlb-moneyline-v9-residual`, `mlb-structural-runline-v4` or `mlb-structural-v10-frozen`
  `[V scorecard]`, and NRFI is not scored at all. Main rows and any September shadow logs were not
  checked `[I]`. The moneyline champion was wired by operator override on 11-02 with a note that its own offline
  evaluation loses to its baseline more often than not `[V config/production.yaml:49-70]`.
- `mlb-nrfi-v4` holdout: log loss 0.6889, Brier 0.2479 on 1,424 games `[V config/models/mlb-nrfi-v4.json]`.
  A constant at the base rate scores about 0.693 and 0.250, so the model is close to no skill.
- Total `mlb-structural-v10-frozen`: fitted on 5,427 games from 2024 to 2026; its out-of-fold error has
  a standard deviation of 4.46 runs and a median of -0.53 against a mean of 0.00, so the error is
  right-skewed and a symmetric distribution around the mean will misstate both tails
  `[V config/models/mlb-structural-v10-frozen.json]`. The limit is the shape of the run distribution
  and who actually starts and bats.
- Run line `mlb-structural-runline-v4`: a code-backed model with no artifact file in `config/models`
  `[V config/production.yaml:83-94]`, so its inputs and fit window could not be read tonight `[I]`.
  First task under M3 is to write down what it uses and reproduce its qualification figures.
- `docs/MLB_OFFSEASON_ROADMAP_2027.md` still gates promotion on closing-line value and return (Gate 4,
  line 100), builds its Phase 2 around a market-residual model (lines 72-79), and quotes prices in
  American odds (line 11) `[V]`. ROADMAP section 6 dropped that framing; the plan was not updated.
- Phase 1 (Statcast, Nov-Dec): per-game pitcher and batter aggregates exist in the live tree
  `[V E:/MP/data/statcast/]`; the rolling tables the plan names were not found `[I]`.

**M1. Rewrite the plan's gates for the accuracy goal.** Paired log loss and Brier against the serving
champion on all games with a date-block bootstrap; run-total error and bias; NRFI Brier against the
base rate; calibration slope between 0.8 and 1.2 on at least 1,000 games. Effort two hours. Approval:
operator (it is a governing plan).

**M2. Be honest about what a season can confirm.** The plan's headline candidate beats v8 by 0.0018 log
loss on 1,782 games with an 82% chance of being better. That implies a standard error near 0.0020 and a
per-game `sd` near 0.083. Confirming a 0.0018 gain forward needs `(2.8 x 0.083 / 0.0018)^2` = about
16,700 games, seven seasons. A gain of 0.005 needs about 2,160 games, readable by mid-September 2027.
So: decide small gains on multi-season walk-forward replay (2021 to 2026), and pre-register a forward
read only for candidates whose replay gain is at least 0.005.

**M3. February serving rehearsal.** Run the whole MLB daily path (ingest, probable starters, lineups,
features, the four champions, ledger write, settle) over ten September 2026 dates from stored raw
captures into a scratch runtime root on C:. It exists to find plumbing faults in models with no scored
serving record, including the NRFI selector that must drop `timestamp_valid: false` rows (ROADMAP section 4).
- Measure: no decline caused by plumbing; replayed numbers equal the offline evaluation's.
- Effort: two to three days. Risk: must not touch the live root. Approval: none for a scratch run.

**M4. Use spring training for plumbing only.** The plan's "200 settled games across 30 dates" detects a
log-loss difference of `2.8 x 0.083 / sqrt(200)` = 0.016, nine times the candidate's gain. It proves the
pipeline runs; it says nothing about accuracy.

**M5. Inputs most likely to reduce error** `[I]`, in order: confirmed lineups at decision time (capture
and wake planning exist: `scripts/capture_mlb_lineups.py`, `scripts/plan_lineup_wakes.py`); bullpen
availability (shadow features exist); hourly weather at first pitch and air density (check
`scripts/mlb_v9_air_density_backtest.py` output before rebuilding). Each goes in through the
shadow-feature pattern, tested on replay under M2.

**M6. NRFI.** Either improve it (confirmed top-three lineup, starter first-inning history shrunk to the
pitcher's overall rate) or record plainly in the plan that it serves at near base-rate skill. It is not
removed: nothing comes off production.

### 2.5 WNBA (off until about mid-May 2027)

- Spread and total run on hand-set weights (`elo_weight` 0.52, `trend_weight` 0.44, `rest_weight` 0.2;
  total 0.60 and 0.40) `[V config/models/wnba-spread-margin-v2.json, wnba-total-margin-v2.json]`. The
  moneyline was fitted on 457 games `[V]`.
- The scorecard's spread bias of -2.87 on 34 games is about one standard error `[I]`: noise.
- The availability challenger improved Brier on 142 games but its injury reports were downloaded
  afterwards, which blocks promotion `[V outputs/wnba_availability_expanded/
  WNBA_AVAILABILITY_DECISION_REVIEW.md]`.

**W1.** Fit the spread and total weights walk-forward on the full game store, as a new version beside
v2. Two days, replay only, any time before May.
**W2.** Start capturing the official injury reports with `observed_at_utc` on the first day of the 2027
preseason, so that by September the availability challenger has about 300 games `[I]` of true
point-in-time input. With an assumed paired Brier `sd` of 0.05 `[I]`, one season detects a gain of about
0.008. Approval: a scheduled capture task, operator.

### 2.6 NCAAF (about 45 games left this season `[I]`)

- `cfb-structural-v5.2` totals are within half a point of 50% by construction (logit slope 0.0095)
  `[V config/models/cfb-structural-v5.2.json]`; margin error 11.67, bias -2.57 on 66 games.
- `cfb-structural-v7.1` beat v5.2 on margin error by 0.815 points (0.244 to 1.461), provisional, with
  inputs that are current-revised and not as published (ROADMAP 2.14).

**A1. Replace the 2027 gate before any 2027 data exists.** The pinned gate's primary test is
closing-line value `[V docs/CFB_V7_2027_GATE.md:38]`, which ROADMAP section 6 says was dropped. The
gate's own rule is that a threshold changed after 2027 data exists is void. So a new gate id with an
accuracy primary (paired margin error of v7.x against v5.2 on all FBS games, weeks 1 to 4 reported
separately because the gap is mostly early season) has to be pinned before week 0, about 2027-08-28
`[I]`. Doing it now costs an hour. Approval: operator.
- Data: about 870 FBS games a season `[I]`. The provisional interval implies a standard error near
  0.31; one full season should roughly halve the half-width, so a 0.8-point gain is confirmable by
  about mid-November 2027 `[I]`.

**A2. As-published inputs for 2027.** v7.1's caveat is that its CFBD inputs are today's revised values.
`scripts/cfbd_snapshot_priors.py` and `scripts/register_cfbd_snapshot_task.ps1` exist `[V]`. Confirm the
snapshot task is registered and saving dated copies through the spring, when preseason ratings,
returning production and transfer data are published and revised. Otherwise the 2027 test repeats the
caveat. Effort one hour to check. Approval: none to check, operator to register a task.

**A3. Label bowl and playoff games** in the scorecard (opt-outs and transfers make them a different
population) so they are not pooled into regular-season fits. Tonight list.

---

### 2.7 Fields for the short items above and below

| Item | Measure that shows it worked | Data or time | Effort | Risk | Approval |
|---|---|---|---|---|---|
| C4 no new NCAAB feature search | none; a decision not to spend time | none | none | misses a real signal; accepted given section 8 | none |
| F3 refit NFL moneyline fallback on full history | paired log loss against lr-v4 on replayed games not used for the fit | replay; all stored seasons | 1 day | low; new version beside v4 | operator to promote |
| W1 fit WNBA spread and total weights | paired margin and total error and Brier against v2, walk-forward | replay on the stored game store (v2 was validated on 916 games `[V artifact]`) | 2 days | low; new version beside v2 | operator to promote |
| M5 MLB inputs | paired log loss or run error against the champion, per input, under M2 | multi-season replay; each input needs its own point-in-time history | 2 to 5 days each | point-in-time leaks in lineup and weather timing | operator to promote |
| M6 NRFI | Brier against the base rate on all games | replay on the 1,424-game holdout window plus 2026 | 2 days | low | operator to promote |
| A2 NCAAF snapshot check | dated snapshot files exist for each week from February | 1 hour now, then weekly | 1 hour | none | operator only if a task must be registered |
| A3 season-type label | bowl and playoff rows reported separately in the scorecard | none | 1 hour | none | none |
| 3.5 one read log | every read of a held-out window has a row before the next study starts | none | 2 hours | none | none |
| 6.5 canary | the health view's "last prediction" is under 24 hours old in every month | none | 1 hour | config change to the canary's primary | operator |
| 6.6 lock-holder logging | the next long `runs.db` wait names its holder | waits for the next occurrence | 2 hours | supervisor code; keep it to a log line | none |
| 7 split `forecast.py` | replay-parity sample (4.1) unchanged before and after each split | one sport per off-season window | 1 day a sport | a behaviour change hidden in a move | none off-season; operator for NBA |
| 7 promotion keeps comments | `production.yaml` diff after a promotion shows only the promoted lines | none | half a day | promotion tool | operator |
| 7 switched-off-sport tests moved | default suite run time | none | half a day | a disabled sport breaks unnoticed until re-enabled | operator |

---

## 3. Calibration and evaluation method

### 3.1 Repair the calibration tournament (top-ten 1)

ROADMAP 2.0 describes one symptom (identity is the fallback and is not held to the acceptance check).
Reading the code and tonight's stored scorecard shows four defects. All four are `[V]`.

1. **The "out-of-fold" score is not out of fold.** In the time-ordered branch every method's prediction
   vector starts as a copy of the raw probabilities, and only rows after the warm-up are overwritten
   `[V src/model_prediction/calibration.py:407-450]`. The warm-up rows therefore count as raw in every
   candidate's log loss, Brier, slope and intercept. Differences between candidates are diluted, and
   the stored `calibrated_oof_brier` that the serving guard compares with `baseline_brier`
   `[V src/model_prediction/calibration_pipeline.py:730-732]` is diluted the same way.
2. **The acceptance test rejects a calibrator exactly when it is most needed.** A candidate is admitted
   only if the slope of outcome on its own output is within 0.5 of 1 `[V calibration.py:503-511]`. When
   the raw probability carries no information, a correct calibrator outputs almost a constant, and the
   slope of outcome on an almost-constant is noise. Tonight's stored record for `ncaab-spread-v7`
   (Flat, 711 rows): identity slope 0.0065, log loss 0.7155; beta, temperature, Platt and isotonic log
   loss 0.7002 to 0.7042 with slopes -0.07 to -0.32; all five fail, identity is served
   `[V E:/MP/outputs/calibration/latest.json]`. The same happens to `ncaab-total-v6` (Flat, 641 rows):
   temperature Brier 0.2534 against 0.2557, expected calibration error 0.014 against 0.047, rejected on
   slope -1.03. ROADMAP 2.0 names only the spread.
3. **The same rule can crown a calibrator that is worse than doing nothing.** When identity fails the
   slope test and one candidate passes, that candidate wins unopposed. `wnba-elo-trend-lr-v4` (Main, 119
   rows): beta is champion with Brier 0.1962 against identity's 0.1882; `cfb-structural-v5.2` moneyline:
   beta 0.1908 against 0.1758 `[V same file]`. The serving guard's Brier check stops these being
   served, but the report still lists them as "recalibrated" and the health file counts them as fixed.
4. **For the six sports in scope the rows are neither de-duplicated nor put in time order.** Only
   esports rows are reduced to one latest decision per contract and sorted by decision time; "non-esports
   records retain the existing extraction behavior" `[V calibration_pipeline.py:86-127]`. The split
   then treats list position as time `[V calibration.py:415-431]`. Whether ledger read order is close
   enough to time order was not checked `[I]`.

Also verified: the daily job runs the tournament with `update_artifacts=True` on every run that settles
(up to 11 a day; tonight's files carry the 19:30 ET run's stamp) `[V src/model_prediction/cli/daily.py:1891-1900]`
and a separate task runs it four more times a day for the report and health file
`[V scripts/register_windows_tasks.ps1:48-49]`, over 163 model groups including every
switched-off sport `[V E:/MP/data/calibration/calibration_health.json]`. Main and Flat rows of the same
pick are fitted as separate groups and the larger sample wins `[V calibration_pipeline.py:541-566]`.

**Work.**
- Score candidates only on rows that were predicted out of fold.
- Replace the slope test with a paired test against identity: admit a candidate only if its
  out-of-fold log loss is lower than identity's with a day-block bootstrap interval that excludes
  zero, and it has at least 15 game days. Identity competes like any other candidate.
- One row per game and market (last decision before the start), sorted by decision time, for every
  sport.
- Fit only the 19 serving champions and registered challengers. Exclude anchor models
  (`nba-anchor-v10`) by an explicit list: recalibrating a devigged market price on 87 picks is fitting
  noise, and a non-identity result there would stop the live cohort as soon as the buyer can see the
  file (section 9, finding B).
- Decide where calibrators live and make every reader use that one place (finding B).
- One writer, once a day after the last settle, and write a promotion-style record when a served
  transform changes.

**Measure.** Walk-forward Brier and log loss of the served probability on all logged games, per
champion, against the raw probability. Expected first effect: NCAAB spread Brier about -0.010.
**Data and time.** See C1: about two and a half weeks after landing for the spread; the total cannot be
confirmed this season.
**Effort.** Two days including tests and a dry run on a restored backup. An audit script that shows what
the repaired tournament would choose, without changing anything served, is on the tonight list.
**Risk.** It changes served probabilities for NCAAB spread (edges mostly vanish) and NCAAB total, and so
what the NCAAB paper cohorts buy. Moving the files without the anchor exclusion can stop the live NBA
cohort (finding B).
**Approval.** Operator. It is ROADMAP 2.0 widened.

### 3.2 A stored prediction for every game (top-ten 2)

- **Problem.** The scorecard's own note: NCAAB Flat rows are not every game priced; moneyline rows
  exist only where the model's probability exceeded the price, and spread and total rows beyond the
  divergence and per-slate limits are not logged `[V outputs/accuracy_scorecard/261203.md]`. The gate
  is in code `[V src/model_prediction/college_basketball_forward.py:1035-1038]`. The stated goal is
  accuracy "on all settled games (no cherry-picked slices)". Today that cannot be computed for NCAAB at
  all, and nowhere for moneylines that are logged by side.
- **Work.** At the end of each sport's forecast step, write one row per game, market and champion
  (and registered challenger) before any pick gate: predicted home margin, predicted total, the model's
  standard deviation, the home-win probability, the line it was priced against, season type, the input
  snapshot hash and `observed_at_utc`. The store already exists: `production.db` has a `predictions`
  table keyed by event, model, market, horizon and decision time, and `ProductionPredictionStore` is
  its only writer `[V src/model_prediction/production_store.py:49, 224]`; today only the WNBA canary
  writes to it `[V src/model_prediction/cli_production.py:1-30]`. The mirror must be fail-soft, as the
  canary's is.
- **Measure.** Coverage: stored predictions divided by completed games, per sport and day, at least
  98%. Then every scorecard figure is recomputed on all games.
- **Data and time.** Useful from the first day. It shortens C2 from 73 game days to 13.
- **Effort.** Two to three days (six slate builders). **Risk.** It adds a write to the scheduled
  forecast path, including the NBA module; it changes no served number. A slow or failing mirror must
  not slow the daily run. **Approval.** Operator, because it touches every forecast path and a schema
  (`_migrate_columns`). A read-only coverage report that measures today's gap is on the tonight list.

### 3.3 Scorecard upgrades (top-ten 3)

`scripts/accuracy_scorecard.py` is the right tool and is run by hand. Add:
- NRFI, which it does not score `[V outputs/accuracy_scorecard/261203.md]`.
- The anchor split of N4, and a season-type label (A3).
- A skill score against two fixed baselines per market (home-court only; league mean total), so a
  Brier of 0.2371 can be read without knowing the season.
- A distribution score (log score or CRPS from the stored mean and standard deviation) for margin and
  total, since most of the open questions are about probability shape.
- The smallest detectable difference beside every interval, so a small-sample row is not over-read.
- Then schedule it: nightly, after the 03:00 backup, against a restore on C:, with the integrity check
  it already does. That makes one job that proves the backup restores, checks the database and
  produces the accuracy record. Alert only on the serving champions.

Effort: one day for the script, half a day for the task. Risk: none to serving; it must read the restored
copy and never the live database. Approval: the script none; a new scheduled task, operator.

### 3.4 Custody of the sealed tests (top-ten 7)

Six tests wait on a date or a count: NBA injury side (850 games), sealed 2026-27 NBA check (2027-04-15),
NCAAB total v6.1 (2027-01-14), NCAAB spread afternoon cut, NCAAB spread W3 (about 12-20), NCAAF
lopsided (about 2030) `[V docs/ROADMAP.md section 3]`. Nothing runs the injury-side collector's report:
"Nothing runs it: run `report.py` now and then" `[V docs/handoffs/HANDOFF.md]`. A capture gap would be
found weeks late.

- **Work.** One registry file listing each test's spec path, spec hash, verdict statistic, read
  trigger, who may read and where the read is logged. One weekly count-only heartbeat: rows collected,
  last capture date, overdue dates, spec hash unchanged. It must print no error figure and read no
  outcome field.
- **Measure.** No test loses more than two days of capture unnoticed. **Effort.** Half a day.
  **Risk.** The heartbeat must be reviewed so it cannot leak a result. **Approval.** None for the file;
  scheduling it, operator.

### 3.5 One read log for every sport

NCAAB has a logged-read file; NBA and NCAAF reads are scattered across reports. A single
`outputs/read_log.jsonl` (test id, date, rows, statistic, who) makes "this window is spent" checkable
before a new study starts. Two hours. No approval.

### 3.6 Rules documents that still state the old goal

ROADMAP 2.7 covers the cohort paragraph in the root `CLAUDE.md`. These are not covered `[V]`:
- `docs/ARCHITECTURE.md:34-35`: the validation contract requires at least 60% called-pick accuracy and
  positive units at a fixed sportsbook price in every complete month. Both are pick-profit tests, and
  the price is written in American odds.
- `docs/ARCHITECTURE.md:51`: "Real-money live order execution is hard-disabled". Live is on.
- `docs/AGENTS.md:5`: "accuracy and profitability rebuild".
- `docs/CFB_V7_2027_GATE.md:38` and `docs/MLB_OFFSEASON_ROADMAP_2027.md:100`: A1 and M1.

Work: one pass that rewrites the validation contract as accuracy gates (paired Brier and log loss
against the champion on the locked holdout, calibration slope bounds, a minimum number of games and
days). Effort two hours. Approval: operator; instruction files change only on his word. A proposed
diff, not applied, is on the tonight list.

---

## 4. Data quality and point-in-time coverage

### 4.1 Nightly replay-parity sample and input-default sentinel (top-ten 8)

- **Problem.** NFL v7 priced every pick on league-average efficiency inputs from 10-27 to 11-12 because
  a broad `except` returned defaults; `input_qualified` stayed true `[V docs/DEBUG.md 2026-11-11]`. An
  NCAAB total code change on 11-12 moved the served mean by about a point and was diagnosed on 12-02
  `[V memory ncaab-total-v6-serving-gap-2026-12-02]`. `system_health._degenerate_served_values` already
  catches a constant market price `[V src/model_prediction/system_health.py:148]`, but nothing checks
  model inputs or that a stored row still reproduces.
- **Work.** (a) Each night take up to 20 of the day's rows per champion from the restored backup,
  recompute the probability from the stored `inference_inputs`, and compare (the scalar replay code
  exists: `scalar_artifact_replay.py`, `learned_replay.py`; the NBA study found 109 of 109 v5 rows
  matched to 7 decimals `[V docs/research/nba-moneyline-accuracy-2026-11-29.md]`). (b) Per champion and
  day, the share of rows where each input equals its documented default, and the count of distinct
  values per input; alert on a jump.
- **Measure.** Time from a silent input fault to an alert: one night, against 16 and 20 days this
  autumn. **Effort.** Two days. **Risk.** Read-only. **Approval.** None to build; scheduling, operator.

### 4.2 Smaller items, each with its evidence

| Item | Evidence | Work | Effort | Approval |
|---|---|---|---|---|
| A final with empty scores must never be stored as 0-0 | ROADMAP section 4; two NCAAB games on 11-27 | Reject at ingest: a basketball or football final of 0-0, or with a missing side, is not a final | 2 h plus a test | none (ingest fails closed) |
| NFL pre-kickoff capture | ROADMAP section 4 | F4 | half a day | operator (task) |
| NBA injury-report capture continuity | rows exist only from 11-21 `[V docs/research/nba-shooting-swings-2026-11-29.md]`; the 850-game test depends on them | Add its age to the capture staleness check in `system_health` | 2 h | none |
| As-published NCAAF inputs | A2 | Confirm the snapshot task | 1 h | operator if a task is missing |
| WNBA injury reports captured at the time | W2 | Capture from preseason | half a day | operator (task) |
| NBA history gaps | ROADMAP section 4: 2026 playoffs missing; three exhibition games in training | Backfill and exclude before any refit | half a day | none |
| Pinned-slug writers without a token side | ROADMAP section 4 | Write `token_side=` in the NBA v10 and NCAAF writers | half a day | operator (NBA pricing module) |
| NCAAB frozen-fit hash differs by line ending | ROADMAP section 4 | Hash the LF-normalised bytes, as the NFL shrink provenance already does `[V config/models/nfl-spread-structural-v7.2.json]` | 1 h | none |

---

## 5. Safety of the real-money path (top-ten 9)

Live is on for `nba-anchor-v10` spread and total at $5 a pick `[V docs/PROJECT_STATUS.md]`. The open
items are in ROADMAP 2.3 to 2.6, 2.8 and section 4. Suggested order, cheapest fail-closed change first:

1. ROADMAP 2.4: a live row with no quote time is refused (one condition).
2. The paper worker's settle of the live book can hold the live lock for over 20 minutes (ROADMAP
   section 4). The buy window is 35 minutes, so one long settle can cost a slate. Give that settle a
   short limit of its own.
3. ROADMAP 2.3 and 2.6: manual BUY honours the $50 stop and the per-game cap; `live-on` needs a code.
4. The read-only matcher for unknown-submit rows, then ROADMAP 2.5, the exit gate (the largest piece).

Additions not in ROADMAP:

- **S1. The buyer's calibration check reads a folder that does not exist.** Finding B in section 9.
  The live guard has two halves: the pick's own record, which works, and the buyer's own calibrator
  lookup, which today always answers "no artifact". Work: decide the one home for calibrators, point
  the buyer and the daily job at it together, exclude anchor models from the tournament first, and send
  the first calibration refusal to Telegram and not only to the log. Effort half a day plus review.
  Risk: this is buyer code on the live path; done in the wrong order it turns paper calibration on and
  can stop live buying. Approval: operator.
- **S2. Nightly reconciliation.** After the last game, one positions read (0.41 s, one page on 12-02
  `[V docs/DEBUG.md]`) compared with the open and same-day-settled live rows: every position has a row,
  every open row has a position, share counts agree. It would catch the unknown-submit case, a partial
  hand sale graded on full shares, and a sale matched to the wrong row by slug, all open in ROADMAP
  section 4. Read-only, alert only. Effort one day. Approval: operator (one more authenticated read on
  the shared rate limit).
- **S3. 2026-12-31.** The 70% taker-fee rebate ends `[V memory nba-v10-loss-review-2026-12-03]`. The
  live cohort buys every pick at a modeled fee of about 3.2% of stake with no stated edge. This is a
  cost fact for the operator to look at on 12-30, not a model question. No work.
- **S4. Switch drill.** Once a month, on a day with no live position: `/liveoff`, confirm the flag and
  the cancel sweep, `/liveon` with the code. The 11-26 notes say only the read-only commands had been
  run for real at that time `[V docs/DEBUG.md handoff archive]`; whether that is still true was not
  checked `[I]`.

---

## 6. Reliability and autonomy of the scheduled system

### 6.1 Host (top-ten 4; ROADMAP 2.1, 2.2, 2.10)

E: is 96% full, 39 GB free of 931 GB, at 19:50 ET tonight `[V df]`. Additions to the roadmap items:
- A preflight in the supervisor: below a free-space floor (say 25 GB) the daily worker still runs but
  raises an alert; below a hard floor (say 8 GB) heavy steps (vacuum, xlsx rebuild) are skipped.
  Effort half a day. Approval: operator (supervisor behaviour).
- The nightly restore in 3.3 runs `PRAGMA integrity_check` on the copy, which is the after-crash check
  the handoff asks for, done every night without touching the live file.

### 6.2 Alerts that mean something

`calibration_health.json` says severe drift for 163 groups `[V]`. Scope the health status to the 19
serving champions, and report the rest in the audit file only. Then one morning Telegram digest: runs
failed or timed out, capture counts, sealed-test heartbeat (3.4), scorecard changes (3.3), parity and
default sentinel (4.1). Effort one day after those exist. Approval: operator (the bot is outside git).

### 6.3 Daily runs at the 60-minute limit

Six of 80 runs since 11-26, cause not investigated `[V docs/DEBUG.md 12-03]`. The per-step "took" lines
are in the daily logs. Work: a parser that tabulates each step's median and 95th percentile by time
slot, and names the step each killed run was in. Effort 3 h. On the tonight list (built against a
fixture, run on copied logs after 02:00 ET so it adds no disk load during the NBA window).

### 6.4 One calibration run a day

Up to fifteen tournament runs a day (evidence in 3.1), each over 163 groups; the daily job's runs can
each change what NCAAB serves between two runs of the same day `[V college_basketball_forward.py:118, docstring]`. Run it
once, after the last settle. Part of 3.1.

### 6.5 The production canary

Its primary model is WNBA moneyline, and WNBA is listed under `off_season_sports`
`[V config/production.yaml:5-11]`. The task still runs every three hours, calls the scoreboard and exits
with no events `[V src/model_prediction/cli_production.py:301-316; scripts/register_windows_tasks.ps1:52-53]`.
From October to May it loads the registry and checks the artifact, then predicts nothing. Either point the primary at an in-season champion so "last
prediction" in the health view is real, or fold it into 3.2, which makes it redundant. Approval:
operator (config).

### 6.6 The 35-second `runs.db` lock on 12-03

Cause not established `[V docs/DEBUG.md 12-03]`. The supervisor now survives it. Cheap next step: log the
holder (process id and command line of whoever has the write lock) when a write waits more than 5 s.
Effort 2 h. Approval: none.

---

## 7. Performance and maintainability

- **File size.** `cli/forecast.py` is 7,087 lines, `portfolio/auto_executor.py` 5,026,
  `portfolio/auto_buyer_ledger.py` 3,529 `[V wc]`. Split `forecast.py` by sport the way the NBA anchor
  and NFL support modules already were, but only with 4.1 in place as the safety net, and in season
  order: MLB and WNBA blocks now (off-season, nothing serving), NCAAF in February, NBA and NCAAB after
  April. Effort about a day per sport. Approval: none for off-season sports under the fast-iteration
  rule; operator before touching NBA.
- **Promotion drops comments** from `production.yaml` and the committed file lagged a promotion
  `[V memory shrink-promotions-2026-11-23; docs/DEBUG.md 12-03]`. Make `promote` round-trip the file, or
  move the notes into fields (several already are). Effort half a day. Approval: operator
  (promotion tool).
- **Served calibrators live in a tracked, permanently dirty tree** (ROADMAP 2.9). Do it together with
  3.1 and finding B, never on its own: the moment the files appear under the runtime root, the buyer
  starts applying them.
- **Tests for switched-off sports** run in the default suite `[I: not counted]`. Moving them beside
  `tests/research` would shorten the suite the pre-commit hook runs. Approval: operator (scope rule).
- ROADMAP items not restated: mypy gate, the network guard (2.17), `production_evidence` xlsx parsing.

---

## 8. Stop doing, delete, and do not retry

**Stop or delete** (each needs the operator unless marked):

| What | Why | Evidence |
|---|---|---|
| All but one of the up-to-fifteen daily calibration runs | 3.1, 6.4 | `[V]` |
| Calibrating switched-off sports for the health status | 6.2 | `[V]` |
| The canary's off-season runs | 6.5 | `[V]` |
| Labelling a calibrator "recalibrated" when its out-of-fold Brier is worse than raw | 3.1 defect 3 | `[V]` |
| `nba_v10_g2.py` (1,229 lines) and `nba_v10_forward.py` (1,652) in the package | ROADMAP section 6 dropped the NBA v10 clocks that score against prices; the code is still in `src` | `[V wc]`; callers not checked `[I]` |
| The Phase F reading list in `docs/AGENTS.md:36-48` | the same file's first section declares those protocols obsolete | `[V]` |
| `watchdog.py`, the unused `combo-international` extra | ROADMAP 2.18, 2.19 | |
| Reading a forward window "to see how it is going" | every lined NCAAF window 2017-2025 and both NBA holdouts are spent `[V memory]` | 3.5 |

**Already tried, found not to help; do not propose again without new information** `[V memory notes and
docs/DEBUG.md handoff archive]`:

- NBA: a trained team-level model against the line; a line-plus-correction model on opening, hour-before
  and closing lines; pricing closer to tip (nothing left in the last hour); shooting skill, shot
  profile, pace, rest and travel; Platt recalibration of the moneyline; schedule, travel and margin
  rating inputs for the moneyline; a single global scale for the v9 moneyline. Open: availability (in
  test), log-odds Elo (N1).
- NCAAB: rest and back-to-back; Elo blend; returning production; polls, coaches, rosters, referees;
  ESPN's own predictor; same-game starters; open-to-close movement; segments, ratings and ensembles;
  twelve pre-game factors in the worst misses; in-season refit; possessions. Confirmed but tiny:
  availability (C3).
- NCAAF: lagged close gap; v5 stack; feature groups on the spread; in-season refit; a refit margin
  slope (helps only FBS against FCS). Open: v7.1 (ROADMAP 2.14), week-dependent slope.
- NFL: the quarterback term adds nothing; a walk-forward tournament picks identity for both markets.
- Sizing: flat against edge-scaled stakes showed no difference; not a lever.

---

## 9. Things that look like live problems now

None of these loses money or corrupts a ledger tonight. A changes served probabilities today. B is a
check that silently does nothing, and a trap for two fixes that are waiting for approval.

**A. The calibration tournament leaves two NCAAB champions unshrunk, and the cause is wider than
ROADMAP 2.0 says.** Detail in 3.1. `[V]` in code and in the 12-04T00:32Z stored scorecard: the
acceptance test is computed partly on raw rows, it rejects every shrinking candidate for both
`ncaab-spread-v7` and `ncaab-total-v6`, and identity, which fails the same test, is served. Effect
today: NCAAB spread picks state about 57% and hit about 49%.

**B. The auto-buyer looks for calibrators in a folder that does not exist, so its calibration step and
half of the live calibration guard do nothing.** Each link `[V]`:
1. The buyer's data root is the runtime root: `DATA = _paths.runtime_root`, `self.data_root = ... else
   DATA` `[V src/model_prediction/portfolio/auto_executor.py:82-83, 3304]`. It calls
   `calibrate_for_serving(model_id, market_type, raw, data_root=self.data_root)` `[V :4391-4393]`, which
   reads `<data_root>/calibration/models/<model>.<market>_calibrator.json` and returns the raw
   probability with reason `no_artifact` when the file is missing
   `[V src/model_prediction/calibration_pipeline.py:814-819]`.
2. The runtime root has no `calibration` folder `[V directory listing of E:/model-prediction-runtime,
   12-03 about 20:40 ET; names only, no database opened]`.
3. The daily job writes the calibrators beside the ledger path, which resolves to the checkout's
   `data/calibration` `[V src/model_prediction/cli/daily.py:1097, 1897-1900; src/model_prediction/
   config.py:191-193; config/model.yaml:15]`. The files there carry tonight's 19:32 ET stamp
   `[V E:/MP/data/calibration/models/]`.

What follows from it:
- No paper cohort is priced through a calibrator at buy time, although the code comment at
  `auto_executor.py:4385-4390` says every gate, edge and size sees the calibrated copy. Example:
  `nba-elo-trend-lr-v5` moneyline has a temperature-1.5 file on 145 rows that passes the serving guard
  (Brier 0.2358 to 0.2339) `[V calibrator file]`; the buyer does not apply it. That happens to agree
  with the 11-29 study, which found a fitted recalibration of v5 made the holdout worse, so nothing
  needs to change tonight.
- The live guard was written with two halves (`docs/DEBUG.md` 11-25: "the buyer's own
  `calibrate_for_serving`" and "the pick's own record"). The first half can never fire. The second
  half works and is what protects the live cohort today.
- **The trap.** ROADMAP 2.9 (stop tracking `data/calibration`), or any tidy-up that moves the files
  under the runtime root, switches buyer-side calibration on in one step, with no code change:
  NBA moneyline paper picks would be flattened by temperature 1.5; NCAAB rows, which the forecast has
  already calibrated, would be calibrated a second time (the docstring at `auto_executor.py:817-826`
  says the buyer "only ever sees that already served number"); and the live NBA cohort would be refused
  whenever an `nba-anchor-v10` file is not identity. Combined with ROADMAP 2.0's proposed fallback that
  is likely within days `[I]`: tonight identity fails the slope test for `nba-anchor-v10` total (slope
  0.29) and beta is the best candidate (Brier 0.2469 against 0.2483, a gain of 0.0014 against the
  guard's 0.001) on 87 rows against the guard's 100 `[V E:/MP/outputs/calibration/latest.json;
  calibration_pipeline.py:688-689]`. It would fail closed: no money at risk, live buying of totals
  stops, an error in the log.
- Not checked `[I]`: that the scheduled buyer's runtime root is `E:/model-prediction-runtime` (the
  documents say so; the buyer was not run), and whether any other path copies calibrators across.

Order that avoids the trap: exclude anchor models from the tournament, decide the one home for
calibrators, repoint the daily job and the buyer in the same change, then repair the tournament (3.1).

**C. `ncaab-moneyline-v7m` is served through a beta calibrator fitted on 110 rows that were logged only
because the model disagreed with the price** `[V calibrator file; scorecard note]`. Known since 11-26
(ROADMAP 2.12 says keep it). Recorded here because it is the clearest case for 3.2: a calibrator fitted
on a selected sample corrects the selection, not the model.

**D. Rules documents contradict the running system** (3.6): `docs/ARCHITECTURE.md:51` says live orders
are hard-disabled. An agent that reads that file as binding, as the root `CLAUDE.md` tells it to, will
reason from a false premise about the real-money path.

**E. Possibly stale roadmap line, not a bug:** N6.

Not verified tonight because it would mean opening live databases: the state of `runs.db` since 19:10
ET, tonight's buy windows, and whether the WebSocket capture ran with games under way.

---

## 10. Calendar, now to the 2027 seasons

League dates are approximate `[I]`.

| When | Fixed events | Work that fits |
|---|---|---|
| Tonight | NBA slate; live cohort buying | Section 11 |
| 12-04 to 12-07 | NCAAF conference championships 12-05; NCAAB spread re-read about 12-06; NBA second forward read about 12-05 | Operator: 3.1 decision, E: space, RAM test. Freeze N1 before the 12-04 tips. Land 3.3 script changes. |
| 12-08 to 12-20 | NFL weeks 14-15; NCAAB W3 read about 12-20; bowls start | 3.1 landed and its 15-game-day check running. 3.2 built (NCAAB first, since it gains most). 3.4 registry and heartbeat. 4.1. |
| 12-21 to 12-31 | Bowls; NFL weeks 16-17; fee rebate ends 12-31 | Operator looks at S3 on 12-30. S1, S2 and the first two safety items. N2 and F2 replays (moneyline from the line). |
| January | NFL week 18 about 01-03, playoffs; CFP final about 01-25; NCAAB conference play; v6.1 read 01-14 at the earliest | Read v6.1 once. NCAAB spread calibration check reads about mid-January at the latest. NFL replay refits (F3). M1 gates rewritten; M2 walk-forward replays start. A1 gate pinned. N3 sigma study. |
| February | Super Bowl about 02-14; MLB camps open mid-month; NBA All-Star break | M3 serving rehearsal on September 2026 dates. Split the MLB and WNBA blocks out of `forecast.py`. NCAAF block split. A2 snapshot check. |
| March | N1 log-loss read if `C1_TUNED` was frozen (about 620 games, early March); N4 bias separable (about 660 games); NCAAB tournaments from about 03-14; MLB opening day about 03-25 to 04-01 | M4 spring plumbing check. MLB champions start serving: watch 4.1 nightly. NCAAB postseason rows labelled. |
| April | N1 log-loss read if `C0_ELO` was frozen (about 820 games, early April); NCAAB final about 04-05; NBA play-in about 04-13; sealed NBA check 04-15; injury-side read at 850 games (mid-April to 05-01) | N6 before the play-in. Read both NBA tests once. NCAAB season review on all games (possible only if 3.2 landed in December). NBA and NCAAB `forecast.py` split after their seasons. |
| May | WNBA opens about mid-May; NBA playoffs | W2 capture from preseason. W1 challenger on Flat. First month of MLB scored on all games. |
| June to August | MLB; WNBA; NBA finals in June | Mid-season MLB read only for candidates pre-registered under M2. NCAAF: v7.x inputs frozen as published, gate A1 already pinned, week 0 about 08-28. NFL refits from F3 and F2 decided before about 09-09. |
| September on | NFL and NCAAF 2027; MLB 0.005-gain reads by mid-September; WNBA ends | W2 read at about 300 games. A1 reads about mid-November. |

---

## 11. Safe to build and test tonight, unattended, before midnight ET

Rules for every item: work in a checkout on C:, not in the live tree; no network call of any kind (the
live buyer shares the address's rate limit during tonight's NBA window); no read of the live databases
or heavy reads on E:; nothing under `portfolio/`, no order or buyer code, no NBA pricing module, and not
`calibration.py`, `calibration_pipeline.py`, `learned_forward.py` or `validation.py`; no change to any
served number, state file, scheduled task or instruction file; `ruff check` plus the one named test
file; commit on the branch in the C: checkout and leave merging to the operator.

| # | Build | Files | Test | Why no served number moves |
|---|---|---|---|---|
| T1 | Scorecard: anchor bias split (N4), NRFI row, season-type label (A3), smallest-detectable-difference column | `scripts/accuracy_scorecard.py`, `tests/test_accuracy_scorecard.py` | `pytest tests/test_accuracy_scorecard.py -o addopts='' -q` | A read-only script nothing imports; run it for real only on a restored backup on C: |
| T2 | Calibration audit: a new script that re-scores each champion's rows out of fold only, one row per game in decision order, shows what identity, the current rule, the ROADMAP 2.0 rule and a paired-test rule would each pick, whether the result would pass the serving guard, and which folder each reader (daily job, NCAAB forecast, NBA total slate, buyer) would load it from (finding B). Include tests on synthetic no-information data that pin the behaviour described in 3.1 | new `scripts/calibration_tournament_audit.py`, new `tests/test_calibration_tournament_audit.py` | `pytest tests/test_calibration_tournament_audit.py -o addopts='' -q` | It imports the fitters and writes only a report; it never writes under `data/calibration` |
| T3 | Slate coverage report: per sport and day, completed games in the local game store against games with a champion row per market in a restored ledger; this measures the gap 3.2 would close | new `scripts/slate_coverage_report.py` and its test | `pytest tests/test_slate_coverage_report.py -o addopts='' -q` | Read-only |
| T4 | Sample-size helper: games needed and smallest detectable difference from an interval and a count, with the day-count floor; used by T1 and by every pre-registration | new `scripts/research/mde.py` and its test | `pytest tests/test_research_mde.py -o addopts='' -q` | Pure arithmetic |
| T5 | Daily-log step timing parser (6.3), built and tested against a small fixture log; run on copied logs after 02:00 ET, not tonight | new `scripts/daily_step_timings.py` and its test | `pytest tests/test_daily_step_timings.py -o addopts='' -q` | Reads text files only |
| T6 | Pre-registration and frozen scorer for N1 (log-odds Elo moneyline, games from 2026-12-04, log loss as the verdict). It must be committed before the first 12-04 tip and must not score any game | new `scripts/nba_research/ml_logodds_fwd/` (spec, scorer, test), `outputs/nba/ml_logodds_fwd/PREREG.md` | the scorer's own test file | Research script outside `src`; nothing serves from it |
| T7 | Sealed-test registry (3.4) as a document, and the count-only heartbeat built against fixtures only; a reviewer must confirm it cannot print an outcome before it is ever pointed at real files | new `docs/research/sealed_tests.md`, new `scripts/sealed_tests_heartbeat.py` and its test | its own test file | No real test data is read tonight |
| T8 | Proposed text, as diff files that are not applied, for 3.6 (`ARCHITECTURE.md` validation contract and the hard-disabled line), M1 (MLB gates) and A1 (NCAAF gate) | new files under `docs/research/proposed_261203/` | none (documents) | The governing files are untouched until the operator says so |

Deliberately not on this list: the calibration repair itself, the every-game prediction mirror, the
buyer alert and reconciliation, any scheduled task, deleting `watchdog.py`, and any edit to
`CLAUDE.md`, `AGENTS.md` or `ARCHITECTURE.md`. Each needs the operator.
