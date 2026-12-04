# How to quote the NBA-4 and NBA-5 results (added 2026-12-04 after an independent review)

The pin and the JSON outputs are left as written. No verdict changes: nothing is supported.

- **Anchor postseason figures are on closing lines (2019-2026)**, which are later than any serving
  decision: margin MAE 11.38 against 10.35, width ratio 1.09. On lines stamped at least 60 minutes before
  tip (2019-2023) it is 10.72 against 10.19 (difference interval -0.29 to +1.35) and width ratio 1.03
  [0.96, 1.10]. Closing 2025-26 alone is not separated either (12.80 against 10.83, -0.19 to +4.30).
- **NBA-5: the pinned primary is the held window** (02-23 to 04-12, 374 games): availability plus log-odds
  Elo against log-odds Elo, Brier -0.0048 [-0.0097, +0.0003], log loss -0.0131 [-0.0253, -0.0005],
  winners -1.1 points [-3.4, +1.3]. The gain sits mostly in April (95 games, Brier -0.0135, against -0.0007
  for 239 March games). After the unpinned in-window recalibration neither interval is below zero. No
  postseason game is covered. Validation (848 covered games): Brier -0.0027 [-0.0065, +0.0011].
- **Candidates B and C use a width (12.4758) fitted on games through 2023-06-12**, so their stamped
  2019-2023 check and that part of the development window are in-sample for it. B still fails on 2025-26
  and C on development. B's failure rests on 91 games and is not evidence that the line moneyline is worse
  in playoffs.
- v5's postseason Brier is higher mainly because it is less sure, but it also picks fewer winners
  (58.7% against 64.6%). For v5 as served in 2025-26 alone the difference is not established.
- The A2 yield figure is 908 regular-season games from 12-04 on last season's schedule (850 needs about
  93.6% usable), not 913.
- The untyped 2026 rows from 04-13 on are 99 by UTC date, of which 91 are play-in or playoff games.
- **April logger.** `nba_v10_forward.py` passes "regular-season" for upcoming games in `_player_record` and
  `_tc2_for_game`. The A2 verdict is margin-only and unaffected, and postseason games enter A2 only if the
  regular season yields under 850, which the registration already allows. So no amendment is needed to
  protect the verdict. Any fix must not add a new no-call or exclusion path (that would change A2's
  sample); the pre-tip ESPN record carries no season type, and `cli/forecast_nba_anchor_v10.py` already
  reads `season.slug`.
- The test named for the playoff flag exercises `predict()`, not the two logger call sites.
