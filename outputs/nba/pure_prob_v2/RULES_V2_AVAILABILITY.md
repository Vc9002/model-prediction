# nba-pure next version: rules for idea 1 (play probability and minutes)

Written 2026-12-22, before any run of this idea and before any choose-season play outcome was looked at for it.
Plan and pass rule: `outputs/nba/pure_prob_v1/NEXT_VERSION_IDEAS.md`. Common rules: `RULES_V2.md` in this folder.
Code: `scripts/nba_research/pure_prob_v2/availability.py`. No v1 file is changed. Seasons through 2024-25 only.

2026-12-22, before any run: `started_idea1` is written here before the first fold with the idea on, and a run refuses
to start if it or `listed_brier_idea1.json` exists, so a crash does not allow a second run.

## What changes

Only two numbers in v1's team projection: a candidate's P(play) and expected minutes per game. Ratings, box
prior, ridge sums, blowout slopes, the v1 play table and every filter setting stay v1's.

- **P(play)** = logistic(logit(v1 table value) + b . x), with v1's table value clipped to [0.005, 0.995] as
  the offset. `x`: intercept, log(1 + missed), second night of a back-to-back, their product, and (report
  group only) the player's own Questionable record. Listed `out` keeps v1's value.
  - `missed`: the team's current-season games with a box score, since the player last played for it. A game
    with no box score counts neither way (2024-25 play-in and playoffs have none).
  - Own record: (times played + 8 g) / (times listed Questionable + 8), where g is the rate over all
    Questionable listings so far; used as logit(record) - logit(g), only on a Questionable listing. It is
    updated after a game day, from the same tip-minus-60 report the forecast read.
- **Three groups, fitted and chosen separately.** *Listed*: on a covered team report, not `out`.
  *Unlisted*: on a covered team, not named. *Unknown*: every candidate, without a report (the `_exavail`
  columns).
- **Return minutes.** A candidate who has missed at least N games has expected minutes x f, f at most 1:
  (sum of actual minutes + 20) / (sum of usual minutes + 20) over earlier first games back after N or more
  missed. Actual minutes are blowout-adjusted as v1 does. Only the first game back is reduced.

## Point in time

A season's model is fitted once, at its first game day, on games of earlier seasons only, and held. Reports
are the latest published at or before tip minus 60 minutes. Who played is read from games of earlier days.
Every season's rows (also 2017-18 to 2021-22, which the filters and shape learn from) carry the model chosen
from the seasons before that season, the same in every fold. Those rows change too: missed games and
back-to-backs need no report.

## Grid (every part has "off"; all off is v1's table lookup itself)

| Part | Values | Chosen by |
| --- | --- | --- |
| Listed P(play) | off; features without own record or with it, each with ridge 1, 10, 100 | Brier on listed players |
| Unlisted P(play) | off; ridge 1, 10, 100 | Brier on unlisted players |
| Unknown P(play) | off; ridge 1, 10, 100 | Brier on unknown candidates |
| Return minutes N | off, 3, 5 | squared error of minutes on returns after 3 or more missed |

- Choice inside the past seasons: fit on the earliest 70% of the observations by date, score the last 30%,
  then refit the chosen setting on all of them. The earlier value in the list wins a tie, so off wins.
- A part with fewer than 2,000 past observations (500 first-games-back for return minutes) is off.
- Fold 2022-23 has one season of reports (2021-22), so its report part is chosen on a split inside 2021-22.
  Season 2021-22 itself has no earlier report, so its listed and unlisted parts are off.

## Extra bar

Play or no-play Brier on listed players is lower than v1's in each of 2022-23, 2023-24 and 2024-25.
Population: candidates with usual minutes above 0, in team-games with enough history, a box score and a
covered, unambiguous team report, whose name is on that report (`out` included; it adds the same to both).
Baseline: v1's table value from the same season's fit. Written to `listed_brier_idea1.json`.

## Limits

A player absent for more than ten team games can drop out of v1's candidate list and get no forecast until
he plays; this idea does not change who is a candidate. Half-lives, ridge and v1's filter settings are v1's.
