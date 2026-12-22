# Choosing rules, written before any candidate was scored

Written 2026-12-21 (ET). Nothing here may change after the first choose-season score.

1. Seasons scored: 2022-23, 2023-24, 2024-25. Every played game counts; none may be dropped.
2. Each season Y uses settings tuned on 2018-19 .. Y-1. The filter then walks through Y one date at a time.
3. C3's two weights (margin, total) are least squares on 2018-19 .. Y-1, held inside 0..1.
4. Widths: constant or per game, picked inside each fold: fit on seasons up to Y-2, better likelihood on Y-1.
5. Score: mean log P(margin, total) over all games of the three seasons together.
6. Winner: the best mean. A simpler candidate within 0.0005 per game of the best wins instead.
   Simplest first: C1, C2, C3, C4.
7. Frozen means: the winner's settings, weights and distribution shape, fitted the same way through
   2024-25. During the comparison window only the team ratings go on learning from finished games.
8. The comparison set is the `event_id`s of `outputs/nba/overhaul_261221/final_rows.csv.gz`, all with a
   tip before 2026-12-04T00:00Z. The saved baselines must first reproduce their published numbers.

## Added before any candidate was scored

Written 2026-12-22 00:45 ET. No choose-season score exists yet.

- **C4** is C2 plus two measures from `shot_form.build_form`, both the shot-luck-adjusted (`adj_`) version:
  `shots` (expected points per 100 possessions, home minus away and their sum) and `pace` (sum only).
  Their weights start at 0 and are tuned like every other setting. No other form column is tried.
- **Shape constants.** The first draft held typed values for the blowout width ratio (1.7), the overtime
  width ratio (1.1) and the overtime prior (-1.5, -0.15, 22.0) without a recorded source. All are gone: the
  first is fitted on this model's own errors in seasons before the target, the others follow from the length
  of overtime and the model's own tie chance. No candidate was scored with the old values.
- C1 to C3 may be scored before C4's table is ready. That run is provisional: the choice is made from one run
  holding all four on the final code.

## Added after review, before any candidate was scored

Written 2026-12-22, saved 01:01 ET. No choose-season score existed then.

- **All four or nothing.** The choice can be frozen only from a run that scored C1, C2, C3 and C4.
- **Width trial (rule 4), a known limit.** The trial for season Y scores season Y-1 with rating settings that
  were tuned on seasons including Y-1. Nothing from season Y is used, so the season being scored does not
  leak. Constant and per-game widths see the same centres, so the trial favours neither by design, but its
  own likelihoods are a little too good and are not reported as accuracy.
- **Proof of the freeze.** git could not take these files on the night of the freeze. The comparison read and
  the slate therefore also accept the SHA-256 of `FROZEN_MANIFEST.json`, given by hand and checked against
  every listed file. The route used is written into the results.
- **Tables.** Models are put side by side only on games that all of them forecast, with the count shown.

## Optimiser starts and limits, added before any candidate was scored

Written 2026-12-22 01:20 ET. No choose-season score exists yet.

- `fit_shape` begins its search from typed values: blowout share logit -2.0 (a share of 0.12), blowout width
  log ratio 0.5 (a ratio of 1.65), total shift -1.0. Widths start at the errors' own spread. It stops after 30
  steps a round for the margin and 80 for the total, or when the loss changes by less than 1e-7 of itself.
- **Where 0.5 came from.** No source was recorded. It was typed in when the fixed ratio of 1.7 was replaced by
  a fitted one, and is close to its logarithm (0.53). It is also close to the old line-centred model's ratio
  (1.58 to 1.64), so a line-based origin cannot be ruled out. It is only where the search begins.
- **Does it matter?** Checked by the auditor (@Larcade) on C2's errors from 2019-2022: starts of 1.11, 1.65
  and 2.7 all end at a ratio of 1.49. The early stop leaves a small effect of the start: blowout share 0.38 to
  0.47 and overtime points 22 to 29, worth at most 0.26 percentage points on any win, cover or over chance.
  On the average total it is worth up to 0.09 points.
  Run to the end, the four starts tried agree, with the share at its typed upper limit of 0.5.
- **Limits of that test.** One candidate (C2), one span of seasons and four starts. C1, C3, C4 and the later
  seasons were not tried. The share sits on its upper limit when the search runs to the end, so that limit
  shapes the answer, and the early stop is part of the frozen method.
- **Two more limits, added 2026-12-22 01:43 ET, after the candidates were scored and C4 was chosen, before the
  freeze.** That test used C2's starting rating settings, not tuned ones, and had all four per-game width facts
  switched off. This changes no rule, setting or choice.

## Two limits of the player ratings, added after the choice and before the freeze was proven

Written 2026-12-22 01:43 ET. Both were reported by @Kuroro. They change no rule, setting or choice.

- **Some hindsight in the rating settings.** The half-lives (730 and 365 days), the ridge of 30 and the 250 prior
  minutes were picked with every season before 2025-11-03 in view. The choice scores for 2022-23 to 2024-25
  therefore carry some hindsight.
- **Games the ratings never see.** `box_games.jsonl` has no player rows or possessions for 90 games of 2024-25,
  2025-04-15 to 2025-06-22 (play-in and playoffs). Player ratings are never updated from them.

## The first read attempt failed, added before any new-model figure on the window was seen

Written 2026-12-22 02:42 ET. This changes no rule, setting or choice.

- **What happened.** The comparison read was started at 02:21 ET and stopped with an error at 02:21 ET, in the check
  that the saved baselines give back their published numbers. That check runs before the new model is walked
  through the window and before `comparison_started.json` is written. Neither that file nor a comparison file was made.
  No figure for nba-pure-v1 on the window was computed or seen.
- **Cause.** `evaluate.py` expected O1's Brier, margin and total errors on 1,550 games. The old study published them
  on the 1,543 games with both a spread and a total line. The dry run used made-up baselines, so it never ran
  the check on the real file.
- **Fix.** O1's four numbers are now checked on the games whose two line columns are both filled, which gives 1,543.
  Published values and tolerance are the same. Only the check changed: the comparison still uses every
  shared game. A new test runs the check on the real baseline file, and fails on the old code.
- **Rerun.** The fix changed the hash of `evaluate.py`, so the choice, the freeze and the dry run were made again,
  with the filter walks computed afresh. A script compared them with the 01:53 ET files: every table, per-game row
  and frozen setting is equal, and only time stamps and that one code hash differ. The earlier files are kept in
  `superseded_2026-12-22_0155/`.
- **Rehearsal.** The whole read was then run into a scratch folder with one constant forecast for every game. In it
  the frozen model was also walked through the window, but only its game count, game order and that its numbers are
  finite were checked. No accuracy figure was computed from it, and its forecasts were neither shown nor saved.
