# nba-pure next version, idea 8: wider shot-form grid (`shot_grid.py`)

Written 2026-12-22 before any fold run of this idea. The idea is the "Only if C4 wins" item of
`outputs/nba/pure_prob_v1/NEXT_VERSION_IDEAS.md`. The Common rules of `RULES_V2.md` apply, v1's filter
settings included. No v1 or earlier v2 file is changed.

## Grid

| Setting | v1 ("off") | Added |
| --- | --- | --- |
| shrink, pseudo-attempts (three, free throw) | (100, 20), (300, 50), (1000, 100) | (50, 10), (25, 5) |
| half-life, days | 45, 90, 180 | 30, 20 |
| ridge | 4, 12 | none |

- "Off" is v1's 18 settings. The wide grid is all 5 x 5 x 2 = 50 combinations: v1's 18 and 32 new.
- League-rate half-life (180 days) and priors are v1's.
- Ridge is not extended: the idea names shrinkage and half-life only.

## Choice

- v1's own rule, unchanged (`shot_form.chosen`): for each season, the setting with the lowest squared error
  of next-game points per 100 possessions on fitting seasons (2017-18 on) strictly before that season.
- A new setting replaces v1's only if strictly better. A tie goes to off.
- So each fold's form table holds, season by season up to the target, the setting chosen from earlier seasons.
- Only the `adj_` variant is tuned. The `raw_` columns of the table follow the `adj_` choice, not v1's own
  choice for them; the model reads no `raw_` column.
- Seasons through 2024-25 only.

## Run

- One run. It first checks that the off grid rebuilds v1's form table and that off reproduces v1's rows,
  and it refuses to run a second time (`started_idea8` is written before anything with the wide grid).
- A run needs v1 frozen, its rows and code unchanged (hashes in `choose.json`), and 5 GB of memory free.

## Pass rule

The one in `RULES_V2.md`: joint log likelihood gain per game at least 0.0005; lower end of the 95%
day-block bootstrap interval above 0; gain above 0 in at least 2 of 3 seasons; margin MAE and total MAE each
worse by no more than 0.01; Brier worse by no more than 0.0002. **No extra bar.** A 99% interval of the gain
is reported and decides nothing. A pass is a candidate only and needs unread games to confirm.

`compare.py` takes ideas 1 to 4 only, so `shot_grid.py --compare` applies the same rule with its functions.
