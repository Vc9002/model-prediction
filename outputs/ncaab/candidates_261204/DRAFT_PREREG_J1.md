# DRAFT, NOT REGISTERED, NEEDS THE OPERATOR'S YES: forward test of the NCAAB joint ridge (J1)

Written 2026-12-04, after the re-judge in this directory (`PIN.md`, `results.json`). Nothing runs it. No
2026-27 result, box score, ledger row or report was read to write it. Registration means: the operator says
yes, `registered_after_date` in `scripts/ncaab_research/candidates_261204/j1_draft.json` is set to the
Eastern date of the commit that registers it, and that commit also records any change to this file.
`capture_complete_after_date` is set, by a later commit made before any outcome is compared, to the Eastern
date by which every input below was captured.
Passing would not promote anything; serving and promotion stay separate operator decisions.

## Question

On 2026-27 games after the window start (see Population), is served v7's margin mean plus the frozen J1
adjustment more accurate against results than served v7's margin mean?

## Frozen candidate

- `j1_frozen.json`: alpha 10, fit on 23,843 cohort games dated before 2023-12-18; 63 design columns with
  their scaler means and SDs, intercept and coefficients. Nothing is refit.
- Inputs follow the feature lab's definitions (`build_library.py`, N-groups N1-N13 and N15), history
  strictly before Eastern midnight of the game day. A single null input follows the frozen rule (z = 0).
- **Added guard (new, not part of the judged definition):** `miss_N6 != miss_N7` is NO_CALL. The two
  indicators carry coefficients of about -2.76 and +2.76 that cancel only when they agree; when they differ
  the adjustment is about -6 points. This happened on 3 training, 1 validation and 0 holdout games.
- Winner probability, both arms: `P(margin >= 1)` under t(8) with v7's scale for the game.

## Comparator

Served v7's margin mean replayed for every population game from the same history cut (not only games with a
logged pick). Before the read, an outcome-free parity check against the earliest pre-tip served
`ncaab-spread-v7` Flat row where one exists: if fewer than 95% of those games agree within 0.5 points, the
read is BLOCKED.

## Population

Season 2026-27; both teams in the 2025-26 Division I list (`j1_draft.json`, 367 teams); completed; Eastern
game date strictly after the **window start: the later of `registered_after_date` and
`capture_complete_after_date`**; through the end of the season including postseason. Lined or not. No pick,
price or edge filter.

## Data that does not exist yet (without it every game is NO_CALL)

- 2026-27 point-in-time player features (N7, N8, and the player-list groups), built with the existing
  definitions from player boxes.
- The CBBD 2027 roster (N13) and AP polls (N15), each saved with fetch time and sha256. Fetching them is new
  collection and needs the operator's yes. The window starts after the capture, so no game relies on a
  later fetch; a game inside the window that still lacks a source is NO_CALL.
- The 11-27 forward read made J1 NO_CALL on every row for exactly these gaps
  (`forward_261127/forward.py`, `J1_NO_CALL`), so J1 has not been scored on 2026-27.

## Size and read rule

- **One read, on or after 2027-04-15**, with the operator's go-ahead (the feature-lab rule ties any J1
  confirmation to the sealed 2026-27 check, not before that date).
- Minimum 3,500 paired games on 60 game dates, and NO_CALL no more than 5% of the window's games; otherwise
  INSUFFICIENT and no accuracy figure is computed.
- Primary: paired margin RMSE difference, J1 minus v7, 95% interval from resampling whole game dates (4,000
  draws, seed 17; `metrics.paired`).
- **PASS:** that interval entirely below 0, and the margin MAE and winner log-loss point differences both
  below 0. **FAIL:** the RMSE point difference is not below 0. Otherwise INCONCLUSIVE. FAIL is final.
- Secondary, no verdict: MAE, winner log loss and Brier with intervals, winner rate, bias, calibration
  slope, games with fewer than 10 prior games against the rest, by month.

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
reach 80%**, and a window start much after 12-31 would likely end INSUFFICIENT. The pin sized on MAE over
the whole holdout (7,151 games); RMSE over the whole holdout gave 3,396. **RMSE as primary was chosen after
seeing results.** The operator may instead keep MAE primary and run into 2027-28 (a longer window needs its
own dated rule before registration).

## Before the read

Counts only: `forward_status.py status --events FILE --finals-dir data/features/ncaab/player_boxes` (games,
dates, minimum reached, drifted files). `FILE` is
`data/research/ncaab_market/pm_gap_261127/scoreboard_2027_ext.jsonl`, an outcome-free schedule with no
completion flag that is refreshed only by hand (`pm_gap_261127/espn_extend.py scoreboard`, a network call);
a game is counted as final when a player-box file with its id exists (names only). This feed was never run
against 2026-27 data here. The tool does not count NO_CALL games, because no 2026-27 feature builder
exists. No J1 prediction is compared with
a result. **No read-once scorer is built**: it needs the 2026-27 feature and v7 replay builders above, so it
is not small. It must be written, reviewed and committed before the read.

## Pins

Hashes of the frozen constants, scoring functions, rule, builders, v7 serving code, artifact, combiner and
prior-season archive are in `j1_draft.json` (`files_sha256`, line endings normalised; library
`bbca9a5dd909ad6afdfa8968896a322cf931c307ba3a65444f33380fd5eb012b`). `j1_frozen.json`:
`360aecc46ccd8a9cfd1d236ab8404cbd24578f0e93f3a7a0c27b885e956db83d`. A drifted file blocks the read unless a
dated amendment, written before the read, says why it cannot move a figure.

## What else looks at these games

- The sealed 2026-27 forward check (sealed_tests A6) covers the same season; decide whether this test is
  part of it or separate before registering.
- The 11-28 to 12-07 spread re-read scores a relative (v7 plus a V7/N1 ridge). Its window ends before any
  registration made from 12-07 on.
- The afternoon cut (A3), W3, v6.1, accuracy scorecards and daily reports show served v7 or v6 results on
  the same games. The comparator is therefore seen; the candidate is not.
- A change to served v7, to its history builder or to the box sources changes the comparator or inputs.

## Limits carried from history

CBBD rosters are the current revision, arenas are today's, and J1's holdout windows had been read by
earlier grids. Player-box lists miss a player on 7-9% of 2019-2023 team sides.
