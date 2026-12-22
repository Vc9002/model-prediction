# nba-pure v2, idea 7: player-layer settings chosen per season

Written before any run. Code: `scripts/nba_research/pure_prob_v2/player_settings.py`.

## What changes

v1's C4 rates players with a margin half-life of 730 days, a total half-life of 365 days, ridge 30 and 250
prior minutes. All four were fixed with every season before 2025-11-03 in view. Here each season's player
rows use settings picked from earlier seasons only. Nothing else changes: same box-score prior form, same
minutes model, same injury reports, same v1 score models with v1's own locked filter settings.

## Grid (fixed)

| Setting | Values | Off (v1) |
|---|---|---|
| half-life, days | 120, 365, 730 | margin 730, total 365 |
| ridge | 3, 10, 30, 100, infinite | 30 |
| prior minutes | 125, 250, 500 | 250 |

Half-lives and ridges are the grids of `scripts/nba_v10/player_fit.py`, which made v1's original choice.
Prior minutes never had a grid; these three were fixed here. 45 combinations for each of margin and total,
picked separately.

## How a season's setting is picked

For season S (2020 to 2025), only games of seasons before S exist:

1. The box-score priors are fitted on those games, for every half-life and prior minutes
   (`player_fit.cmd_fit_box`). The minutes model is v1's for season S (it depends on none of the settings).
2. `player_fit.cmd_cv`, v1's own selection code, scores every combination by walk-forward RMSE with actual
   minutes, on seasons 2018-19 to S-1: margin RMSE for the margin setting, efficiency RMSE for the total.
3. The lowest RMSE (6 decimals) wins. A tie with off goes to off. Other ties go to the larger ridge, then
   the first in grid order.

Seasons 2018 and 2019 have no scored season before them and stay off. The season-S rows are then walked with
the chosen settings, so the row of season S never depends on season S or later through the choice.

## Run

One run: `python -m scripts.nba_research.pure_prob_v2.player_settings run`. Off must first reproduce v1's
2022-23, 2023-24 and 2024-25 rows through this module's own walk (tolerance 1e-9). `started_idea7` is written
before anything with the idea on is computed; a second run is refused, also after a crash.

Data: games through 2025-06-30. No line or price. Not from 00:20 to 01:20 ET (the v1 fit code refuses), so the run refuses to start from 22:00 to 01:20 ET.
The comparison also reports how many season and market picks moved off v1's setting.

## Test (the idea's own, from NEXT_VERSION_IDEAS.md)

`... player_settings compare`, after the run, on the same 3,960 games as v1's C4 (`choose_rows_C4.csv.gz`,
af656b2371d4):

**Adopt unless the joint log likelihood is worse than v1's by more than 0.002.** The difference is reported.

Information only, not bars: its 95% and 99% day-block intervals, the difference by season, margin MAE, total
MAE, Brier, and whether the general rule of the other ideas would have passed.

An adopted result is a baseline correction for research. It changes nothing that serves.

An "adopt" is not claimed as a gain: it means the hindsight in v1's settings is removed at an acceptable cost.

Memory: the run needs 8 GB free to start, and before the started_idea7 marker it exits under 5 GB. After the
marker it waits for 5 GB instead of exiting, at most 30 minutes in all and never into 22:00 to 01:20 ET; at
that limit it stops with a message. The wait changes no figure.
