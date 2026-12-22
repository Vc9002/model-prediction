# nba-pure next version, idea 5: season carry-over by returning minutes

Fixed 2026-12-22 before any run of this idea. Code: `scripts/nba_research/pure_prob_v2/returning.py`.
Baseline: v1's C4 (`choose_rows_C4.csv.gz`, af656b2371d4), this idea alone, v1's tuned settings unchanged.
No line, price or line-trained number. Seasons through 2024-25 only.

## Share of last season's minutes not returning (per team, per game)

- **Last season:** the team's box scores of season_year - 1, game types of v1 (regular season, play-in, playoffs).
- **Returning**, for one game: a player with minutes last season for this team who either
  - played (minutes > 0) for this team in a game of this season on an **earlier ET date**, or
  - is on this team's official injury report for this game, published by tip - 60 minutes, under any status.
    v1's own call and name matching are used (`team_report`, `match_report`). No report, a team that has
    not submitted, or an ambiguous name means nobody is listed.
- **Share** = 1 - (last-season minutes of returning players) / (all last-season minutes of the team).
  No last-season minutes: share 0. The game's own box is never read for its share.
- **Active games:** the team's games 2 to 15 of the season, counted over all its games in the model's rows.
  Opening night and game 16 on: share 0.
- Game numbers and appearances count the games in the model's rows only (preseason is in neither).
- A game v1 marks unusable is not forecast and gets no added variance, but it still counts as one of
  the team's games and its appearances still count.

## What changes in the filter

Before an active game is forecast, each of the team's state blocks (attack and defence in C4) gets added
variance `K * share / 14`. `K` is the total added over 14 games for a team with nobody back, in
(points per 100 possessions)^2 for C4. Means, `rho`, `tau` and everything else stay v1's.

- **Grid:** K in 0 (off), 0.25, 0.5, 1, 2, 4, 8. One K for both blocks.
- **Choice:** per target season, the best one-day-ahead Gaussian likelihood of margin and total on seasons
  2018-19 to the season before (v1's objective without its pull toward the start). Ties go to off.
- **Check first:** with K = 0 the three folds must reproduce v1's rows.

## Test

The fixed pass rule of `NEXT_VERSION_IDEAS.md`. **Extra bar:** the mean log-likelihood gain over v1, pooled
over the three folds, is above 0 on the games where **either** team is in its games 1 to 15.
A 99% day-block interval of the log-likelihood gain is reported; it is not a bar.
One run. A pass is a candidate only.

## Known limits

- Injury reports start 2021-10. Earlier tuning seasons count appearances only, so their shares run higher
  than in the target seasons.
- A player who rested or was a coach's decision in every earlier game, and is on no report, counts as gone
  until the first appearance.
- A missing box hides that game's appearances.
- Injury reports begin in 2021-10, so K is tuned partly on larger shares (Magne's estimate: about 0.05 larger) and will tend to come out slightly too small for the target seasons.
- A listed new player who shares a first initial and last name with a departed one could be counted as returning; this is a rare matching error, not a leak.
