# DRAFT, NOT REGISTERED, NEEDS THE OPERATOR'S YES: forward test of the NCAAB joint ridge (J1)

Written 2026-12-04, after the re-judge in this directory (`PIN.md`, `results.json`). Nothing runs it.

**What had been seen.** No 2026-27 result data, box score or ledger row was loaded and no 2026-27 report
was run to write this. While orienting, record lines on 2026-27 games printed in roadmap documents were
seen: the model scorecard table in `docs/ROADMAP.md` 4A and the first-sighting ledger baseline in the
roadmap phase-1 report `outputs/ncaab/ncaab_improvement_phase1_261127.md`; project notes loaded into the
session also summarise some served-model records. They concern served models, not J1, and none entered a
computation or the choice of candidate.

Registration means: the operator says yes, `registered_after_date` in
`scripts/ncaab_research/candidates_261204/j1_draft.json` is set to the Eastern date of the commit that
registers it, and that commit also records any change to this file. `capture_complete_after_date` is set to
the Eastern date of the last one-time snapshot (below), in a commit made before any prediction is compared
with a result. `forward_status.py draft` refuses to rewrite a spec with either date set. Passing would not
promote anything; serving and promotion stay separate operator decisions.

## Question

On 2026-27 games after the window start (see Population), is served v7's margin mean plus the frozen J1
adjustment more accurate against results than served v7's margin mean?

## Frozen candidate

- `j1_frozen.json`: alpha 10, fit on 23,843 cohort games dated before 2023-12-18; 63 design columns with
  their scaler means and SDs, intercept and coefficients. Nothing is refit.
- The intercept is +0.066 points, the training-window mean of v7's residual. Against v7 plus that constant
  the holdout RMSE difference is -0.1001 instead of -0.1007, so the intercept accounts for about 0.0006.
- Inputs follow the feature lab's definitions (`build_library.py`, N-groups N1-N13 and N15).
- **Added guard (new, not part of the judged definition):** `miss_N6 != miss_N7` is NO_CALL. The two
  indicators carry coefficients of about -2.76 and +2.76 that cancel only when they agree; when they differ
  the adjustment is about -6 points. This happened on 3 training, 1 validation and 0 holdout games.
- Winner probability, both arms: `P(margin >= 1)` under t(8) with v7's scale for the game.

## How far the history supports it

- **J1 rests on essentially one season.** Margin RMSE difference on 2025-26: -0.115 [-0.152, -0.074]
  (5,749 games). On the February to April 2025 part of the holdout: -0.049 [-0.141, +0.049] (1,663 games),
  an interval that spans zero. Its ridge strength was chosen on validation, earlier grids had read these
  windows, and its original rule charged many more prior reads than the three-candidate correction used here.
- Returning production was also judged supported, but with leave-one-season-out coefficients, not
  walk-forward ones: the folds before 2025-26 fit on later seasons. The 2025-26 fold fits on earlier seasons
  only and is below zero on its own (RMSE -0.032 [-0.057, -0.010]). It is not drafted here.

## Inputs, by feed

Every file used is listed in a manifest with path, fetch time and sha256.

**One-time snapshots.** Taken once, before the window starts, committed, never refetched:

- the CBBD 2027 roster: height, first season, ESPN athlete ids (N13) and the CBBD-to-ESPN team mapping that
  N15 also needs. New collection; it needs the operator's yes;
- held, or rebuilt from 2025-26 data by the pinned builder: the arena table, the 2025-26 and 2024-25
  end-of-season ratings, the 2025-26 player boxes (N8, N12) and the Division I list.

**Accruing feeds.** These grow all season, so they may be fetched or backfilled after the window starts.
Each is filtered on the time of the event, never on the fetch time:

| feed | what a target game may use |
|---|---|
| AP polls (CBBD rankings; new collection, operator's yes) | polls with poll date strictly before the game's Eastern day |
| team boxes (`data/features/ncaab/boxscores`) and player boxes (`data/features/ncaab/player_boxes`) | games with an Eastern day strictly before the target's; the target's own boxes are only its outcome |
| schedule (`scoreboard_2027_ext.jsonl`) | game identity; rest and density from games on earlier days |

N7 and N8 are not a feed: they are built from the player boxes under the same filter
(`player_features_261121.py` definitions). A late fetch gives the record as it reads at fetch time.

**History games pass the same checks as outcomes.** A history game that fails the validity checks under
"Final scores" is left out of the rating and player history and counted as a missing player box. The pinned
`forward.py` loader alone would accept any "Final" player box with points present, so an empty ESPN summary
would enter as a 0-0 game; the builder still to be written must add this filter.

**Backfill cutoff: 2027-04-14 23:59 Eastern** for every accruing feed, the schedule and the finals. The
manifest is committed before the first comparison of a prediction with a result, and a file not in it is not
used. The only later fetching is the repair of a BLOCKED state (below), up to 2027-05-31.

## Comparator

Served v7's margin mean replayed for every population game from history strictly before Eastern midnight of
the game day, by served v7's own history rules (not only games with a logged pick). Parity check, reading no
result column: against the earliest pre-tip served `ncaab-spread-v7` Flat row where one exists, at least 200
games must be compared and at least 95% must agree within 0.5 points, else BLOCKED.

## Population

- Season 2026-27, both teams in the **2025-26 Division I list** (`j1_draft.json`, 367 teams, list sha256
  `efe11e59b9fa7bd0e18f0b50601c52bb3068f4d8a7ad04ce22c64cfa9674a53a`; the same 367 ids as the builder's own
  2025-26 set from `build_library.load_events`, checked 2026-12-04).
- Listed in the schedule file, one row per ESPN event id (the entry of the latest-fetched record).
- Eastern game date strictly after the **window start: the later of `registered_after_date` and
  `capture_complete_after_date`**; through the end of the season including postseason.
- Lined or not. No pick, price or edge filter.

**The same list is J1's 2026-27 Division I set for rating history.** The judged definition counts teams with
at least 8 completed games in the season, which is known only after it; `forward_261127/forward.py` used the
prior season's set instead, and so does this test. Rest and games-in-seven use all listed games. The v7
replay keeps v7's own rules.

## Final scores

- **Source:** the team box record `data/features/ncaab/boxscores/<date>/<event_id>.json` with status
  `completed`; the outcome is `home.points - away.points`.
- **Valid only if** both scores are above 0, both sides have field goal attempts above 0 (an empty ESPN
  summary reads 0-0), and `home.team_id` and `away.team_id` equal the schedule's home and away team ids. A
  swapped or different pair gives no outcome.
- **Second source:** a player box whose status begins "Final" must give the same points by team id;
  disagreement gives no outcome.
- **Dedupe:** one outcome per event id. Records of one id under two date folders must agree on both scores
  and team ids, else no outcome.
- **Lost and overdue games:** a population game with no valid final at the cutoff is lost, whatever the
  reason (not captured, postponed, cancelled, failed a check). BLOCKED if lost games exceed 3% of the listed
  population, or exceed 25% of any game date that lost at least 3. In 2025-26 after 12-08, 14 listed games
  (0.3%) never completed.

## NO_CALL

A population game with a valid final is NO_CALL if, and only if:

1. the v7 replay gives it no margin mean or no scale;
2. the frozen builder emits no J1 row for it, or no N7/N8 player-feature row for either of its teams;
3. either team has earlier games in the rating history but a player box for none of them;
4. the manifest holds no AP poll dated before its day;
5. `miss_N6 != miss_N7`.

**A null input is not a NO_CALL.** In a row that exists, a null column (too few games, a roster that does
not match, and so on) follows the frozen rule: z = 0 and that group's missing indicator = 1. A team absent
from the poll in force has 0 points, as defined.

**A missing source is not a per-game NO_CALL; it blocks the read:** the roster snapshot, arena table or a
prior-season input absent or off its hash; a gap of more than 14 days between consecutive stored AP poll
dates from 2026-11-16 to 2027-03-15, or no stored poll dated 2027-03-08 or later; or more than 1% of earlier
team games that have a valid team box lacking a player box.

The **NO_CALL share** is NO_CALL games divided by all population games with a valid final. Lost games are in
neither number. Paired games are that denominator minus the NO_CALL games.

## Size and read rule

- **One read, on or after 2027-04-15**, with the operator's go-ahead (the feature-lab rule ties any J1
  confirmation to the sealed 2026-27 check, not before that date).
- Minimum **3,500 paired games** on **60 game dates**, and NO_CALL share no more than 5%.
- **Where 3,500 comes from:** it is a chosen floor, not an output of the pin. It lies between the two 80%
  power counts for RMSE (3,396 sized on the whole holdout, 4,349 on its games after 12-08). On the latter
  effect, 3,500 games give RMSE power 0.71 and MAE power 0.49. A start after 12-31 (3,545 completed games in
  2025-26) reaches it only if NO_CALL is about 1% or less.
- Primary: paired margin RMSE difference, J1 minus v7, 95% interval from resampling whole game dates (4,000
  draws, seed 17; `metrics.paired`).
- **PASS:** that interval entirely below 0, and the margin MAE and winner log-loss point differences both
  below 0. **FAIL:** the RMSE point difference is not below 0. Otherwise **INCONCLUSIVE**.
- Secondary, no verdict: MAE, winner log loss and Brier with intervals, winner rate, bias, calibration
  slope, games with fewer than 10 prior games against the rest, by month.

## Outcomes of an attempt, and what each permits

The scorer checks in this order, prints only counts for the first two, and writes a read-log line before the
first comparison of a prediction with a result.

| state | when | figures | what is permitted |
|---|---|---|---|
| BLOCKED | pin drift, parity failure, missing source (above), lost-game limits | none | The read is not spent. Data or builder code may be repaired, with a dated amendment committed first; J1's constants, the population, the metrics and these rules may not change. Backfill up to 2027-05-31, then retry. Still blocked on 2027-06-30: closed unread. |
| INSUFFICIENT | not BLOCKED, and under 3,500 paired games or 60 dates, or NO_CALL share over 5% | none | Final for this registration: no longer window, no further backfill, no relaxed rule, no retry. J1 may be tested again only by a new registration on games played after it. |
| PASS, FAIL or INCONCLUSIVE | the comparison ran | all of the above | The read is spent: no rerun, extension, subgroup rescue or amendment. FAIL is final. INCONCLUSIVE supports no promotion; a new test needs a new registration on later games. |

## Power (computed after the results were seen)

The holdout's pooled gain includes early-season games, which a window starting in December barely has. Sizing
uses the 2025-26 holdout games after 12-08 (4,198 games, 111 dates, 3.8% with fewer than 10 prior games):
RMSE -0.090 (SE 0.024), MAE -0.063 (SE 0.022), winner log loss -0.0037 (SE 0.0020). Assumed true effect: 75%
of those.

| window start | games in 2025-26 | RMSE power | MAE power | log loss power |
|---|---|---|---|---|
| after 12-08 | 4,198 | 0.79 | 0.56 | 0.30 |
| after 12-22 | 3,712 | 0.74 | 0.51 | 0.27 |
| after 12-31 | 3,543 | 0.72 | 0.49 | 0.26 |

80% power needs 4,349 games on RMSE, 7,363 on MAE and 16,123 on log loss, so **one remaining season cannot
reach 80%**, and a window start after about 12-31 would likely end INSUFFICIENT. The pin sized on MAE over
the whole holdout (7,151 games); RMSE over the whole holdout gave 3,396. **RMSE as primary was chosen after
seeing results.** The operator may instead keep MAE primary and run into 2027-28 (a longer window needs its
own dated rule before registration).

## Before the read

Counts only: `forward_status.py status --events FILE --finals-dir data/features/ncaab/boxscores --data-root
E:/MP`. `FILE` is `data/research/ncaab_market/pm_gap_261127/scoreboard_2027_ext.jsonl`, an outcome-free
schedule with no completion flag, refreshed only by hand (`pm_gap_261127/espn_extend.py scoreboard`, a
network call). A game counts as final when a team-box file with its id exists (names only), so the count is
an upper bound: it applies none of the content checks above and counts no NO_CALL. The tool was rehearsed on
2025-26 only and never run on 2026-27 data. No J1 prediction is compared with a result. **No read-once
scorer is built**, nor the 2026-27 feature and v7 replay builders it needs, so it is not small. All of them
must be written, reviewed and committed before the read.

## Pins

`j1_draft.json` holds sha256 for the frozen constants, scoring functions, rule, builders,
`forward_status.py`, the v7 serving, multi-season, shadow-rule and scoreboard-statistics sources, the v6
artifact and source, the v7 combiner and the prior-season archive (`files_sha256`, line endings
normalised); for the feature library and the arena table
(`3688e30d662b122bc86a62e06b480f12437d70f951395dd7f3e465af10cb0ab4`); and for the team list. `j1_frozen.json`
is `360aecc46ccd8a9cfd1d236ab8404cbd24578f0e93f3a7a0c27b885e956db83d`. Other shared modules those sources
import are not pinned; the parity check is what covers them. A drifted pin blocks the read unless a dated
amendment, written before the read, says why it cannot move a figure.

## What else looks at these games

- The sealed 2026-27 forward check (sealed_tests A6) covers the same season; decide whether this test is
  part of it or separate before registering.
- The 11-28 to 12-07 spread re-read scores a relative (v7 plus a V7/N1 ridge). Its window ends before any
  registration made from 12-07 on.
- The afternoon cut (A3), W3, v6.1, accuracy scorecards and daily reports show served v7 or v6 results on
  the same games. The comparator is therefore seen; the candidate is not.
- A change to served v7, to its history builder or to the box sources changes the comparator or inputs.
- The 11-27 forward read made J1 NO_CALL on every row (`forward_261127/forward.py`, `J1_NO_CALL`: player
  features and CBBD data absent), so J1 has not been scored on 2026-27.

## Limits carried from history

CBBD rosters are the current revision, arenas are today's, and player-box lists miss a player on 7-9% of
2019-2023 team sides.
