# Quick 261128-ncaab-data2: other data sources for NCAAB result prediction

status: complete (research only; nothing in src, config, ledgers, calibrators, buyer state or served state changed; nothing scheduled)

## Result

All 10 pre-registered prior-season usefulness tests came back NO-GAIN (Holm p >= 0.82, every holdout delta within about
+-0.02 points of average error). Tested: starters missing at tip (two definitions), ESPN BPI pre-game forecast, open-to-close
line movement. Season 2026-27 outcomes were not read or joined (code refuses that season).

## Sources

- Allowed and captured: ESPN pre-game predictor (BPI), starters at tip (local boxes, plus a forward live poll).
- Forbidden, not scraped: Barttorvik, KenPom, TeamRankings, ScoresAndOdds, Massey (robots.txt or terms).
- Not built: Haslametrics (snapshot only), Polymarket price series (forward-only), The Odds API (paid key), result-based ratings.
- No public injury or lineup feed exists for men's college basketball.

## Open items for the operator

- ESPN terms are UNCLEAR (robots.txt on the API hosts returns 403). Removing the capture code is the only undo.
- BPI history is PIT-probable, not proven frozen; the post-game drift check (`d2_predictor.py drift --pregame-only`) is pending
  until the 2026-11-29 games finish.
- Scheduling the two forward commands is an operator decision; nothing is registered.

## Commits

5eaf7587, 270b2a03, f49ef18e, 929b90ec, 39963d97. Doc: outputs/ncaab/ncaab_data_sources_261128.md.
