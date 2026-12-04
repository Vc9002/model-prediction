# DRAFT, NOT REGISTERED, NEEDS THE OPERATOR'S YES: forward test of the NCAAB joint ridge (J1)

Written 2026-12-04, after the re-judge in this directory (`PIN.md`, `results.json`). Nothing runs it. No
2026-27 result, box score, ledger row or report was read to write it. Registration means: the operator says
yes, `registered_after_date` in `scripts/ncaab_research/candidates_261204/j1_draft.json` is set to the
Eastern date of the commit that registers it, and that commit also records any change to this file.
Passing would not promote anything; serving and promotion stay separate operator decisions.

## Question

On 2026-27 games not yet played at registration, is served v7's margin mean plus the frozen J1 adjustment
more accurate against results than served v7's margin mean?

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
game date strictly after `registered_after_date`; through the end of the season including postseason. Lined
or not. No pick, price or edge filter.

## Data that does not exist yet (without it every game is NO_CALL)

- 2026-27 point-in-time player features (N7, N8, and the player-list groups), built with the existing
  definitions from player boxes.
- The CBBD 2027 roster (N13) and AP polls (N15), each saved with fetch time and sha256. Fetching them is new
  collection and needs the operator's yes. A game dated before the capture it relies on is NO_CALL.
- The 11-27 forward read made J1 NO_CALL on every row for exactly these gaps
  (`forward_261127/forward.py`, `J1_NO_CALL`), so J1 has not been scored on 2026-27.

## Size and read rule

- **One read, on or after 2027-04-15**, with the operator's go-ahead (the feature-lab rule ties any J1
  confirmation to the sealed 2026-27 check, not before that date).
- Minimum 3,400 paired games on 60 game dates, and NO_CALL no more than 5% of the population; otherwise
  INSUFFICIENT and no accuracy figure is computed.
- Primary: paired margin RMSE difference, J1 minus v7, 95% interval from resampling whole game dates (4,000
  draws, seed 17; `metrics.paired`).
- **PASS:** that interval entirely below 0, and the margin MAE and winner log-loss point differences both
  below 0. **FAIL:** the RMSE point difference is not below 0. Otherwise INCONCLUSIVE. FAIL is final.
- Secondary, no verdict: MAE, winner log loss and Brier with intervals, winner rate, bias, calibration
  slope, games with fewer than 10 prior games against the rest, by month.
- Planning, taking 75% of the holdout effect and about 4,200 games (2025-26 had 4,204 completed Division I
  games after 12-08): power about 0.87 for RMSE, 0.57 for an MAE interval below 0, 0.42 for log loss.
- **Choice made after seeing results:** the pin sized the test on MAE (7,151 games), which the rest of one
  season cannot reach. RMSE (3,396 games) is proposed as primary for that reason. The operator may instead
  keep MAE primary and run it into 2027-28.

## Before the read

Counts only: `forward_status.py status --events FILE` (games, dates, minimum reached, drifted files). It
does not count NO_CALL games, because no 2026-27 feature builder exists. No J1 prediction is compared with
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
