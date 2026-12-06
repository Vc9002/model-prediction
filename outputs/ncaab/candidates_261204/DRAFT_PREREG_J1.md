# DRAFT, NOT REGISTERED, NEEDS THE OPERATOR'S YES: forward test of the NCAAB joint ridge (J1)

Written 2026-12-04, after the re-judge in this directory (`PIN.md`, `results.json`). Nothing runs it.

**What had been seen.** No 2026-27 result data, box score or ledger row was loaded and no 2026-27 report
was run to write this. While orienting, record lines on 2026-27 games printed in roadmap documents were
seen: the model scorecard table in `docs/ROADMAP.md` 4A and the first-sighting ledger baseline in the
roadmap phase-1 report `outputs/ncaab/ncaab_improvement_phase1_261127.md`; project notes loaded into the
session also summarise some served-model records. They concern served models, not J1, and none entered a
computation or the choice of candidate.

**Registration** means the operator says yes, and one commit then: sets `status` to `REGISTERED` and
`registered_after_date` (the Eastern date of that commit) in
`scripts/ncaab_research/candidates_261204/j1_draft.json`; removes the draft wording from this file and
records any other change to it; and adds `rule_text_sha256` to the spec, the sha256 of this file as
registered (line endings normalised). If a pinned file has drifted by then, the draft is rebuilt and
reviewed before registering. `capture_complete_after_date` is set to the Eastern date of the last one-time
snapshot (below), in a commit made before any prediction is compared with a result.
`forward_status.py draft` refuses to rewrite a registered or dated spec. It does not check
`rule_text_sha256`; the scorer must. Passing would not promote anything; serving and promotion stay
separate operator decisions.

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
  end-of-season ratings, the 2025-26 player boxes (N8, N12), the Division I list and the pinned v7
  prior-season archive (2021-22 to 2024-25).

**Accruing feeds.** These grow all season, so they may be fetched or backfilled after the window starts.
Each is filtered on the time of the event, never on the fetch time:

| feed | what a target game may use |
|---|---|
| AP polls (CBBD rankings; new collection, operator's yes) | polls with poll date strictly before the game's Eastern day |
| team boxes (`data/features/ncaab/boxscores`) and player boxes (`data/features/ncaab/player_boxes`) | games with an Eastern day strictly before the target's; the target's own boxes are only its outcome and never decide whether it gets a row |
| schedule (`scoreboard_2027_ext.jsonl`) | game identity, including the target's |
| score history (`data/processed/ncaab/games.jsonl`) | v7 replay: games starting before Eastern midnight of the target's day |
| raw scoreboards (`data/raw/ncaab/<ET date>/scores_ncaab.json`) | v7 replay team statistics, ranks and flags under the same cut; the status of listed games (completed, postponed, cancelled) |

N7 and N8 are not a feed: they are built from the player boxes under the same filter
(`player_features_261121.py` definitions). A late fetch gives the record as it reads at fetch time.

**Target rows come from schedule identity.** The population, each J1 row and both teams' N7/N8 rows are
formed from the schedule entry (event id, teams, start, neutral and conference flags) before any box of the
target is read. The pinned `build_feature_rows` (`player_features_261121.py`, about lines 437-452) emits a
row only for a team-game that has a box file, so the scorer must not use it to choose targets: for each
target team it calls `features_for_game` with a placeholder built from the schedule entry (no box, no
players), with history and prior season from earlier box records and the list of that team's completed games
before the day. The J1 builder likewise takes its target list from the schedule.

**Rest and games-in-seven use completed games**, as the judged builder does: every earlier game of the team
that the raw scoreboard shows completed, against any opponent. `forward_261127/forward.py` passed only games
between listed teams; the builder still to be written must not.

**History games pass the same checks as outcomes.** A history game that fails the validity checks under
"Final scores" is left out of the rating and player history and counts as incomplete (below). The pinned
`forward.py` loader alone would accept any "Final" player box with points present, so an empty ESPN summary
would enter as a 0-0 game; the builder still to be written must add this filter.

**History completeness, one ratio.** Scheduled history games are all schedule-listed games between two
listed teams from 2026-11-02 to the last game of the season, except never-played ones. A game is
**never played** if its date's raw scoreboard shows `STATUS_POSTPONED` or `STATUS_CANCELED` for it and no
team box exists for it; such games are counted, printed and removed from this ratio, from every schedule
list, from the population and from the lost-game limits. A scheduled history game is **incomplete** if it
lacks a valid team box or a valid player box. (The player-feature quality gate, `box_quality`, is part of
the frozen definition and is not counted here.) BLOCKED if incomplete games exceed 1% of scheduled history
games.

**Backfill cutoff: 2027-04-14 23:59 Eastern** for every accruing feed, the schedule and the finals. The
manifest is committed before the first comparison of a prediction with a result, and a file not in it is not
used. The only later fetching is the repair of a BLOCKED state (below), up to 2027-05-31.

## Comparator

Served v7's margin mean, replayed for every population game (not only games with a logged pick), one
Eastern day at a time.

- **History:** the pinned prior-season archive, then score history from `data/processed/ncaab/games.jsonl`
  (first record per event id) and team statistics from the raw scoreboards (read by
  `features/ncaab_scoreboard_stats.py`: completed events, first file in path order), cut at Eastern midnight
  of the target's day. Otherwise served v7's own rules.
- **Validity filter, added for the replay:** a score-history row with either score 0 is dropped, and a raw
  scoreboard entry in which a side has no field goal attempt counts as having no team statistics. The served
  code applies neither.
- **Parity check**, reading no result column. For each population game take the earliest pre-tip served
  `ncaab-spread-v7` Flat row, if any (identity, creation time, `margin_engine`, stored margin mean). A row
  served on the v6 fallback margin (`margin_engine` v6 or absent) is left out of the check, counted and
  printed; the game stays in the population with the replayed v7 as comparator. A row served on v7 whose game
  gets no replay row counts as a disagreement (and the game is NO_CALL). At least 200 v7-served games must be
  in the check and at least 95% of them must agree within 0.5 points, else BLOCKED.

## Population

- Season 2026-27, both teams in the **2025-26 Division I list** (`j1_draft.json`, 367 teams, list sha256
  `efe11e59b9fa7bd0e18f0b50601c52bb3068f4d8a7ad04ce22c64cfa9674a53a`; the same 367 ids as the builder's own
  2025-26 set from `build_library.load_events`, checked 2026-12-04).
- Listed in the schedule file, one row per ESPN event id (the entry of the latest-fetched record), and not
  never played.
- **Every Eastern date from 2026-11-02 through 2027-04-10 needs a successful schedule record**
  (`http_status` 200, an empty game list is fine), and every such date that lists games needs its raw
  scoreboard file. A date without them is a missing source: BLOCKED.
- Eastern game date strictly after the **window start: the later of `registered_after_date` and
  `capture_complete_after_date`**; through the end of the season including postseason.
- Lined or not. No pick, price or edge filter.

**The same list is J1's 2026-27 Division I set for rating history.** The judged definition counts teams with
at least 8 completed games in the season, which is known only after it; `forward_261127/forward.py` used the
prior season's set instead, and so does this test. The v7 replay keeps v7's own rules.

## Final scores

- **Source:** the team box record `data/features/ncaab/boxscores/<date>/<event_id>.json` with status
  `completed`; the outcome is `home.points - away.points`.
- **Valid only if** both scores are above 0, both sides have field goal attempts above 0 (an empty ESPN
  summary reads 0-0), and `home.team_id` and `away.team_id` equal the schedule's home and away team ids. A
  swapped or different pair gives no outcome.
- **Cross-check:** where a player box with status beginning "Final" exists, its `totals.points` (the summary's
  box-score block), matched by team id, and its `score_header` where present must equal the team box points;
  otherwise no outcome. Its `score_scoreboard` is the very value the team box stores and checks nothing. All
  of this is ESPN data: it catches a broken record, not an ESPN error. Without a player box the team box
  stands alone (and the game is incomplete as history).
- **Dedupe:** one outcome per event id. Records of one id under two date folders must agree on both scores
  and team ids, else no outcome.
- **Lost games:** a population game with no valid final at the cutoff is lost, whatever the reason.
  Never-played games are not in the population. BLOCKED if lost games exceed 3% of the population, or exceed
  25% of any game date that lost at least 3. A lost game is also incomplete history, so the 1% limit above
  binds before the 3% one; the per-date limit still matters. Risk: a postponed or cancelled game that the raw
  scoreboard does not mark as such counts as lost and can trip either limit. In 2025-26 after 12-08, 14
  listed games (0.3%) never completed.

## NO_CALL

A population game with a valid final is NO_CALL if, and only if:

1. the v7 replay gives it no margin mean or no scale;
2. the J1 builder, given the schedule entry, emits no J1 row or no N7/N8 row for either team;
3. either team has earlier games in the rating history but a player box for none of them;
4. the manifest holds no AP poll dated before its day;
5. `miss_N6 != miss_N7`.

**A null input is not a NO_CALL.** In a row that exists, a null column (too few games, a roster that does
not match, and so on) follows the frozen rule: z = 0 and that group's missing indicator = 1. A team absent
from the poll in force has 0 points, as defined.

**A missing source is not a per-game NO_CALL; it blocks the read:** the roster snapshot, arena table,
prior-season input or archive absent or off its hash; a date without its schedule record or raw scoreboard
file (see Population); the score history absent; history completeness over its 1% limit; or an AP poll gap
of more than 14 days between consecutive stored poll dates from 2026-11-16 to 2027-03-15, or no stored poll
dated 2027-03-08 or later. A single missing weekly poll leaves a gap of exactly 14 days and passes that
check; it catches only two or more missing in a row, so the scorer also prints every gap over 7 days.

The **NO_CALL share** is NO_CALL games divided by all population games with a valid final. Lost games are in
neither number. Paired games are that denominator minus the NO_CALL games.

## Size and read rule

- **One read, on or after 2027-04-15**, with the operator's go-ahead (the feature-lab rule ties any J1
  confirmation to the sealed 2026-27 check, not before that date).
- Minimum **3,500 paired games** on **60 game dates**, and NO_CALL share no more than 5%.
- **Where 3,500 comes from:** it is a chosen floor, not an output of the pin. It lies between the two 80%
  power counts for RMSE (3,396 sized on the whole holdout, 4,349 on its games after 12-08). On the latter
  effect, 3,500 games give RMSE power 0.71 and MAE power 0.49. After 12-31, 2025-26 had 3,545 completed
  listed games on the scoreboard (3,543 of them in the lined library used for sizing), so a start that late
  reaches the floor only if NO_CALL is about 1% or less.
- Primary: paired margin RMSE difference, J1 minus v7, 95% interval from resampling whole game dates (4,000
  draws, seed 17; `metrics.paired`).
- **PASS:** that interval entirely below 0, and the margin MAE and winner log-loss point differences both
  below 0. **FAIL:** the RMSE point difference is not below 0. Otherwise **INCONCLUSIVE**.
- Secondary, no verdict: MAE, winner log loss and Brier with intervals, winner rate, bias, calibration
  slope, games with fewer than 10 prior games against the rest, by month.

## Outcomes of an attempt, and what each permits

The scorer checks in this order and prints only counts for the first two. **Every attempt appends a line to
an attempt log** (time, commit, state, counts), BLOCKED and INSUFFICIENT included. Before the first
comparison of a prediction with a result it writes the read-log line. **An existing read-log line, or a
logged INSUFFICIENT, refuses any further run.** A crash or kill after the read-log line was written spends
the read, whether or not any figure was printed.

| state | when | figures | what is permitted |
|---|---|---|---|
| BLOCKED | pin or rule-text drift, parity failure, a missing source (above, including a schedule date gap and history completeness), lost-game limits | none | The read is not spent. Data or builder code may be repaired, with a dated amendment committed first; J1's constants, the population, the metrics and these rules may not change. Backfill up to 2027-05-31, then retry. Still blocked on 2027-06-30: closed unread. |
| INSUFFICIENT | not BLOCKED, and under 3,500 paired games or 60 dates, or NO_CALL share over 5% | none | Final for this registration: no longer window, no further backfill, no relaxed rule, no retry. J1 may be tested again only by a new registration on games played after it. |
| PASS, FAIL or INCONCLUSIVE | the comparison ran | all of the above | The read is spent: no rerun, extension, subgroup rescue or amendment. FAIL is final. INCONCLUSIVE supports no promotion; a new test needs a new registration on later games. |

## Power (computed after the results were seen)

The holdout's pooled gain includes early-season games, which a window starting in December barely has. Sizing
uses the 2025-26 holdout games after 12-08 (4,198 games, 111 dates, 3.8% with fewer than 10 prior games):
RMSE -0.090 (SE 0.024), MAE -0.063 (SE 0.022), winner log loss -0.0037 (SE 0.0020). Assumed true effect: 75%
of those.

| window start | 2025-26 lined library games | RMSE power | MAE power | log loss power |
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
an upper bound: it applies none of the content checks above, counts no NO_CALL, does not identify
never-played games, and silently skips a schedule record without `http_status` 200 without reporting the
missing date. The scorer must do all of these. The tool was rehearsed on 2025-26 only and never run on
2026-27 data. No J1 prediction is compared with a result. **No read-once scorer is built**, nor the 2026-27
feature and v7 replay builders it needs, so it is not small. All of them must be written, reviewed and
committed before the read.

## Pins

`j1_draft.json` holds sha256 for the frozen constants, scoring functions, rule, builders,
`forward_status.py`, the v7 serving, multi-season, shadow-rule and scoreboard-statistics sources, the v6
artifact and source, the v7 combiner and the prior-season archive (`files_sha256`, line endings
normalised); for the feature library and the arena table
(`3688e30d662b122bc86a62e06b480f12437d70f951395dd7f3e465af10cb0ab4`); and for the team list. `j1_frozen.json`
is `360aecc46ccd8a9cfd1d236ab8404cbd24578f0e93f3a7a0c27b885e956db83d`. Other shared modules those sources
import (the score-history reader `features/base.py` among them) are not pinned; the parity check is what
covers them. A drifted pin blocks the read unless a dated amendment, written before the read, says why it
cannot move a figure.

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

## To close before registration (third independent review, 2026-12-04: pass with notes)

The review found no route to a second read and no outcome leakage. These still allow two readings, and the
rules freeze at registration:

1. No completeness limit covers the comparator and rest inputs (missing score-history rows, a raw scoreboard
   still showing a game unfinished, missing team statistics). Count them in the 1% ratio or block on them.
2. "Valid player box" is undefined once `box_quality` is excluded; it can decide the 1% block.
3. Name the record that supplies 2026-27 shooting and rebound totals for J1's rating history (the team box
   holds only points, field-goal and free-throw attempts, offensive rebounds and turnovers), and whether a
   game with a valid team box and no player box enters that history.
4. Name the source of the "completed games before the day" list used for N7 and N8, and whether all
   opponents count.
5. Give the attempt log and read log a path, tracked and committed before the comparison.
6. Smaller: name and snapshot the Flat-ledger source for parity (and whether archived or replaced rows count
   toward "earliest"); the replay cuts at each target's day while serving cuts at the earliest upcoming game's
   day; say whether the zero-attempt filter applies before or after choosing the first file; name the data
   root; say that the manifest copy of a raw scoreboard governs if it is refetched.
