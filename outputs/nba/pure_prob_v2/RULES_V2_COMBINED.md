# nba-pure next version: the one combined run (`combined.py`)

Written 2026-12-22 before any run of the combination. Code:
`scripts/nba_research/pure_prob_v2/combined.py`, and `combined_player_settings.py` (idea 7 only). No v1 file and no other v2 file is changed.

## What is combined

The list of ideas is an argument. 2 (overtime out of pace) and 8 (wider shot-form grid) are required. 7
(player settings) may be listed only if its own comparison file says adopt; the code refuses it otherwise.
It is a baseline correction judged by its own fixed test and is never described as a gain. So the run is
2 plus 8, or 2 plus 8 plus 7.

## No new grid, no new search

Every setting an idea chose is read from its `chosen_idea*.json`, per target season.

| Idea | Reused | Refitted because its inputs changed |
| --- | --- | --- |
| 2 | (no choice) | nothing |
| 8 | shot-form setting of each season | nothing |
| 7 | half-life, ridge and prior minutes of each season and market | box priors and (with 2) minutes models, on earlier seasons only, by v1's own fitting code |

In every case the forecast shape is v1's own fit (`fit._finish`) on seasons before the target, against final
scores, as in each idea's own run. v1's tuned filter settings stay fixed.

## How they join

1. Player rows: v1's, or regulation-learned (2), or idea 7's settings (7), or idea 7's settings walked on
   regulation games (2 and 7).
2. Shot-form table: v1's, or idea 8's. Shot form is not touched by idea 2.
3. Scores the filter learns from: final, or regulation (2).
4. Filter: v1's.
5. Shape and every measure: final scores.

## Before the marker

In this order; any failure stops the run and spends nothing:

1. refuse if `started_combined` or `rows_combined.csv.gz` exists, whatever ideas are listed;
2. the saved rows and choices of ideas 2 and 8 still have the hashes pinned in the code;
3. with every idea off, the three folds reproduce v1's rows;
4. with each listed idea alone, the three folds reproduce that idea's saved rows (tolerance 1e-9);
5. every input of the combination is loaded or built; 5 GB of memory free.

Then `started_combined` is written and the three folds run once. Idea 2's refit cache is copied into this
run's own cache folder, so nothing is written into another idea's folder.

### Reproduction check run beforehand

With @Chief's permission (2026-12-22, before go), steps 2 to 4 are also run on their own on real data
(`check --ideas 2 8`): every idea off against v1, 2 alone against its rows, 8 alone against its rows. It
prints pass or fail, time and memory; it builds no input of two ideas together, runs no fold with two on,
forecasts nothing new and writes no marker or result file. The run repeats all of it.

Last run 2026-12-22 04:13-04:17 ET: all three passed (215 s, peak 1.46 GB). It exercises `combined.py` as handed
to review (SHA256 starting e0014da7). `combined_player_settings.py` is not imported by this check and has not
been run on real data; it is covered by synthetic tests only.

## Pass rule

The combination is the candidate only if **both**:

- it passes the general rule of `RULES_V2.md` against v1 (no single idea's extra bar), and
- its joint log likelihood per game is higher than idea 2 alone on the same games.

Otherwise idea 2 alone stays the candidate. The paired day-block interval against idea 2 alone is reported at
95% and 99% whichever way it falls. A candidate still needs unread games to confirm.
