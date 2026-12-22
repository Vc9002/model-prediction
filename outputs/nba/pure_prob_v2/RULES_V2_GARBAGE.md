# nba-pure next version: rules for idea 6 (garbage time discounted)

Written 2026-12-22 before any run of the idea. The plan and pass rule are in
`outputs/nba/pure_prob_v1/NEXT_VERSION_IDEAS.md` (adopted as fixed). Code:
`scripts/nba_research/pure_prob_v2/garbage.py`. No v1 file and no shared v2 file is changed.

## Cut-off (one, not searched)

A stretch of play is **decided** when it is in the 4th quarter, with 9:00 or less on the clock, and the lead
at its start is 20 points or more.

- It is judged play by play. If the lead falls under 20, the minutes count in full again. So competitive
  time is never under 39 minutes.
- A play's points are decided when its clock reads 9:00 or less and the lead before it was 20 or more.
- Overtime is never decided. The same rule applies to the 4th quarter of a game that went to overtime.
- Time on the clock stands in for possessions.

## What is changed

Only the scores the team filter learns from. With weight `w` on decided time, a side's reading is

    (competitive points + w * decided points) * length / (length - (1 - w) * decided time)

where `length` is 48 minutes plus 5 per overtime. A game with no decided time keeps its final score.

This reads a rate over the minutes that counted and applies it to the whole game, so a decided game's
margin reading grows. A team up 20 from 9:00 to the end reads 20 * 48 / 39 = 24.6 at `w = 0`. The protection
is that each fold picks `w` against final scores, with off in the grid.

Unchanged: v1's tuned filter settings, player strengths, shot form, the forecast-width facts, the shape fit
and all grading. The last two use final scores.

The filter that learns from the adjusted scores also learns the league-wide terms (home court, player gap,
form), so those learn from adjusted scores too.

## Grid and choice

- `w`: off (1), 0.75, 0.5, 0.25, 0. Off calls v1's own walk on v1's own scores.
- Each fold picks `w` on seasons before the target only: lowest one-day-ahead Gaussian loss of the filter's
  forecasts **against final scores**, 2018-19 up to the season before the target (v1's tuning loss without
  its pull toward the start). A tie goes to off.

## Plays

- Sources: `data/research/nba_v10/games/espn_plays/<id>.json.gz` if it exists, else the box capture
  `data/availability/nba/espn_boxscores/<id>.json`. An unusable first file is not replaced by the second.
  No other source.
- A file is opened only by the id of a game of a season up to 2024-25.
- Fields read: a capture's `payload` envelope if it has one, `plays`, and in each play `period.number`, `clock.displayValue`, `homeScore`, `awayScore`.
  A capture is parsed whole, but no other field is touched.
- Each side's score is the highest seen so far. Rows such as timeouts are often logged with an earlier
  score.
- A game uses its full score when there is no file, the file cannot be read, it has no plays, there is no
  4th quarter, or the highest score seen is not the final score.
- **Floor:** if any season from 2017-18 to 2024-25 has usable plays for under 85% of its games, the run
  stops before any forecast with the idea on.

Changed before any forecast was run: the first coverage count (parse only) refused any score that went
down, which left 39% to 83% of games usable and tripped the floor. The floor was not moved.

Known limits:

- 90 games of 2024-25 have no play file and keep their real final score.
- A one-row wrong high score can stick, because the highest score seen is kept. Magne found decided time off
  by more than 30 seconds in 7 of 11,424 games.

## Pass rule

Baseline: v1's C4, `choose_rows_C4.csv.gz` (`af656b2371d4`). Folds 2022-23, 2023-24, 2024-25. No row after
2025-11-02. PASS needs all of: joint log likelihood gain per game at least 0.0005; lower end of the 95%
day-block bootstrap interval above 0; gain above 0 in at least 2 of 3 seasons; margin MAE and total MAE each
worse by no more than 0.01; Brier worse by no more than 0.0002; and the extra bar, margin MAE over the three
folds does not rise. A 99% interval on the gain is reported and is not a bar. A pass is a candidate only and
needs unread games to confirm.

## Run

    python -m scripts.nba_research.pure_prob_v2.garbage --counts    # coverage only, no model
    python -m scripts.nba_research.pure_prob_v2.garbage --run       # once
    python -m scripts.nba_research.pure_prob_v2.garbage --compare

The run first checks that off reproduces v1's rows, and refuses to run a second time. It needs v1 frozen,
its rows and code unchanged, and 5 GB of memory free.

One run. There is no start marker, so the code refuses a second run only after a finished one. The rule, in
words: if the run stops for any reason, report it and do not rerun without @Chief's go.
