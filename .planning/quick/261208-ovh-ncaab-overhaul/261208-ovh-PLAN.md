# NCAAB spread and total overhaul: predict the cover (quick 261208-ovh)

Operator 2026-12-08: "overhaul it ... increase the pnl by alot". This request is why units are the selection
score here; the standing accuracy-not-profit rule is otherwise unchanged. Research only: no serving, config,
cohort or ledger change, and no commit.

## What is different from v9 and v10

Those predict the score and compare it with the line. This predicts `result - line` (or whether it is above 0),
and takes the line as an input together with:

- team ratings solved from earlier days' betting lines, and how far today's line sits from them
- each team's earlier results against its line (season mean, last game, last three)
- opening line and the move since it
- the walk-forward v9 forecast minus the line, plus v9's own inputs

## Rule, fixed before any run

- Walk-forward by season: train on all earlier seasons, score 2023, 2024, 2025 (selection) and 2026 (check).
- 64 candidates per market: 8 learners x 2 input sets x 4 confidence thresholds.
- Winner per market: most units on 2023-2025 pooled at a 52.4% price, among candidates with at least 300 bets.
- Then the winner alone is scored on 2025-26, then once on 2026-27 through 12-07. No second pick.
- A winner counts only if its 2025-26 units are positive with a day-bootstrap 95% interval above 0.

## Known limits

2025-26 has been read by earlier studies and 2026-27 several times today, so neither is clean. Past-season lines
are closing lines with no price; this season's are the ledger's lines. Real evidence starts 12-08.

## Result and caveats after review

- Neither winner passes the rule above (spread 2025-26 interval includes 0; total made 8 bets). 2026-27 is a record only.
- The total winner is mostly one early fold (806 of its 1,343 selection bets are 2023) and places no bets today.
- "Real asks": only the stored side was a real ask; the other side is priced at 1 - ask + 0.02.
- Line move is ESPN close - open in training but ledger line - ESPN open in 2026-27.
