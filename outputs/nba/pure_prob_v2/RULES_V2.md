# nba-pure next version: rules for ideas 3 and 4

Written 2026-12-22 before any fold run of either idea. The plan and pass rule are in
`outputs/nba/pure_prob_v1/NEXT_VERSION_IDEAS.md` (adopted as fixed). Code:
`scripts/nba_research/pure_prob_v2/`. No v1 file is changed.

Idea 2 (overtime out of pace) has its own rules in `RULES_V2_REGULATION.md`, in this folder.

## Common

- Baseline: v1's winner, its `choose_rows_<winner>.csv.gz`. Target seasons 2022-23, 2023-24, 2024-25.
  No row after 2025-11-02.
- v1's tuned filter settings are read from `choose.json` and held fixed. Only the knobs below are searched.
- Every grid holds "off", and off reproduces v1. A tie goes to off.
- Each fold picks its knobs from seasons before the target only.
- One run per idea. The run first checks that off reproduces v1's rows, and refuses to run a second time.
- A run needs v1 frozen, its rows and code unchanged (hashes in `choose.json`), and 5 GB of memory free.

## Idea 3: home advantage (`home.py`)

| Knob | Grid | Where |
| --- | --- | --- |
| `q_home`, daily drift of the home term within a season, per root day | 0, 0.01, 0.02, 0.05, 0.1 | C2, C4 |
| `step`, how much smaller home advantage is on ET dates 2020-12-01 to 2021-07-31 | 0, 0.5, 1.0, 1.5, 2.0 | C1_margin, C2, C4 |

- Points for C1, points per 100 possessions for C2 and C4.
- C1_margin gets the step only: v1 already lets its home advantage drift day by day (`q_level`).
  C1_total has no home term. C3 searches each of its two filters that has one.
- Nothing is added at a season boundary.
- Choice: lowest one-day-ahead Gaussian loss of the filter's own scores on 2018-19 up to the season
  before the target (v1's tuning loss without its pull toward the start). The shape is then v1's own fit.
- Extra bar: absolute mean home-margin error (forecast minus result), three folds together, falls.

## Idea 4: margin and total linked (`shape_link.py`)

`m` is |pre-game margin centre| / 10. Centres are v1's; only the shape is refitted.

| Knob | Grid | What it does |
| --- | --- | --- |
| `width` | off, on | `m` becomes a fifth width fact, for the margin width and the total width |
| `tilt` | 0, -0.75, +0.75, -1.5, +1.5 | the total's centre gets `tilt * m` points |

- Choice (as v1 chooses its widths): fit on the seasons before the last past one, take the pair with the
  best mean joint log likelihood on that last past season; then refit on all past seasons.
- Whether v1's four width facts are used is v1's own choice for that fold, not searched again.
- Extra bar: the new model's 80% total interval covers 78% to 82% of games (both ends included) in each
  half. The halves are cut at the median of |v1 expected margin| (`margin_point`), pooled over the three
  folds; the games at the median go to the lower half.

## Pass rule (`compare.py`)

PASS needs all of: joint log likelihood gain per game at least 0.0005; lower end of the 95% day-block
bootstrap interval above 0; gain above 0 in at least 2 of 3 seasons; margin MAE and total MAE each worse by
no more than 0.01; Brier worse by no more than 0.0002; the idea's extra bar. Otherwise "not adopted".
Each idea is compared alone with v1. A pass is a candidate only and needs unread games to confirm.
