# NBA forward read: outcome-free coverage and MDE (quick-261127-fwd)

Generated 2026-11-27T19:36:49.524330+00:00. Addendum sha256 `ec6d2107e156`, frozen fits `22b23cd58c41`. No real 2026-27 score was loaded; MDE and plumbing use fabricated null scoreboards. Prices in cents.

Scores file: `data/historical/nba_games_all.jsonl`, 270 completed regular-season 2026-27 events, last ET date 2026-11-25.

| Member | Unit | n rows | n games | Dates | Median SE | MDE (K=3, 80% power) | INSUFFICIENT-N (pre-read) |
|---|---|---|---|---|---|---|---|
| a\|cover\|V10 vs served | first-sighting v9 spread key | 156 | 129 | 2026-11-08 .. 2026-11-25 | 0.0085 Brier | 0.0253 Brier (phase-1 effect 0.0155) | True |
| S2 stale total | first qualifying DK move per game | 31 | 31 | 2026-11-21 .. 2026-11-25 | 0.1528 ROI | 0.4539 ROI | True |
| ARM B vs ARM A | same rows as V10 | 156 | 129 | same | 0.000295 Brier | 0.000875 Brier | True |

min n = 200 games (phase-1 structure rule convention). V10 is also INSUFFICIENT-N when its MDE exceeds the phase-1 holdout effect (0.0155 Brier).

## V10 input verification (every v9 spread row, outcome-free)

- v9 spread rows: 986; keys 170.
- every-row check: {"ok": 986}.
- first-sighting key causes: {"ok_settled": 156, "ok_not_yet_settled": 14}.
- orientation of OK first sightings: {"away_favoured_away": 33, "home_favoured_away": 52, "away_favoured_home": 42, "home_favoured_home": 43}.

## S2 candidates (price-only)

- DK events 46, capture dates ['2026-11-20', '2026-11-21', '2026-11-22', '2026-11-23', '2026-11-24', '2026-11-25', '2026-11-27'].
- causes: {"priced": 38, "no_qualifying_move": 5, "NO_CALL_NO_RUNG_AT_PRE_LINE_BEFORE_TIP": 3}; priced and settled 31, priced not yet settled 7.
- median Polymarket delay after the DK move 33.8 min; median move 379.8 min before tip.
- the DK capture starts some hours before tip, so the 'first' move is the first one inside the capture window, not the first since the market opened.

## Descriptive priced first sightings (settled games)

- {"nba-anchor-v10|spread": 64, "nba-anchor-v10|total": 64, "nba-elo-trend-lr-v4|moneyline": 48, "nba-elo-trend-lr-v5|moneyline": 96, "nba-moneyline-v9|moneyline": 21, "nba-spread-margin-v5|spread": 16, "nba-spread-margin-v7|spread": 26, "nba-spread-margin-v9|spread": 156, "nba-total-margin-v2|total": 25, "nba-total-margin-v3|total": 3, "nba-total-margin-v4|total": 8, "nba-total-margin-v5|total": 28, "nba-total-margin-v7|total": 26, "nba-total-margin-v9|total": 142, "nba-total-margin-v9.2|total": 25}
- unpriced: {"nba-elo-trend-lr-v4|no_qualifying_row": 17, "nba-elo-trend-lr-v4|orientation_unresolved": 42, "nba-elo-trend-lr-v4|hash_not_found": 5, "nba-moneyline-v7|no_qualifying_row": 29, "nba-spread-margin-v2|orientation_unresolved": 28, "nba-spread-margin-v3|orientation_unresolved": 3, "nba-spread-margin-v4|orientation_unresolved": 8, "nba-spread-margin-v5|hash_not_found": 7, "nba-spread-margin-v5|orientation_unresolved": 9, "nba-total-margin-v5|hash_not_found": 7}

## Fabricated-null plumbing

Verdict **OK** (stop if any share > 10%): v10 6/100; s2 1/100; arm_b_vs_a 7/100. V10 uses the phase-1 plumbing reference (constant train base rate), so a pass would mean the pipeline manufactures skill from noise.
