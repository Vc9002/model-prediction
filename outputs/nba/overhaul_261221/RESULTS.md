# NBA joint model: final result

Study `nba-joint-v1`, 2026-12-21. One read of 1,550 games from 2025-11-03 on. Nothing has been promoted,
registered or bought.

## The answer

- **The main forecast is more accurate than the current champions on moneyline, spread and total.** It
  passed all the pre-written rules in each market.
- **It is not more accurate than the simple anchor the project already has, or than the market line it takes
  as an input.** The main forecast sees the line 60 minutes before tip. The champions' point forecasts, win
  chances and cover chances do not; the total champion's over chance does (80% of it is that quote).
- **Totals improve even without today's line.** The own view has 0.375 of the 0.573-point total gain.
- **The model's own view, made without the line, did not pass in any market.** It clearly beat the champion
  on total error, but failed the over/under probability rule. That rule compares it with a champion chance
  that is mostly the line. Against the champion's line-free version its over/under Brier is 0.0022 better,
  which is not clear of zero. The Fail stands under the written rule.

## Against the current champions

Lower is better. The change is the new forecast minus the champion, with a 95% interval.

| Market | Measure | Games | Champion | Main forecast | Change | Verdict |
|---|---|---|---|---|---|---|
| Moneyline | Brier | 1,550 | 0.2027 | 0.1985 | -0.0042 (-0.0076 to -0.0009) | Pass |
| Spread | Margin error, points | 1,550 | 11.081 | 10.952 | -0.129 (-0.251 to -0.015) | Pass |
| Total | Total error, points | 1,439 | 14.992 | 14.419 | -0.573 (-0.757 to -0.379) | Pass |

| Market | Own view | Change against champion | Verdict | Why it failed |
|---|---|---|---|---|
| Moneyline | 0.2004 | -0.0023 (-0.0054 to 0.0007) | Fail | Gain not clear of zero |
| Spread | 11.035 | -0.046 (-0.154 to 0.056) | Fail | Gain not clear; better in only 5 of 8 months; cover probabilities worse; worse in December 2025 |
| Total | 14.617 | -0.375 (-0.555 to -0.197) | Fail | Over/under Brier worse by 0.0053, limit 0.001 |

## Against the anchor

| Market | Games | Anchor | Main forecast | Change | Verdict |
|---|---|---|---|---|---|
| Moneyline | 1,547 | 0.1987 | 0.1981 | -0.0006 (-0.0015 to 0.0002) | Equal |
| Spread | 1,547 | 10.925 | 10.928 | +0.004 (-0.014 to 0.021) | Equal |
| Total | 1,546 | 14.399 | 14.403 | +0.004 (-0.019 to 0.024) | Equal |

The plan predicted this direction before the read: better than the champions, equal to the anchor. The
moneyline gain (0.0042) is below the 0.005 to 0.010 it expected.

## What to keep in mind

- **It picks fewer winners.** On 1,543 shared games the main forecast had the winner 68.3% of the time and
  the champion 69.7%. Its probabilities are better, but its favourites were not. Winner rate was not a pass
  rule.
- **The spread pass is fragile.** Cover Brier was 0.00092 worse than the champion's, against a limit of 0.001.
  It was better in 6 of 8 months, exactly the minimum.
- **The moneyline pass is fragile.** In 2026-27 the gain is only 0.00003 over 322 games. Removing the single
  most favourable game would fail the rule that both seasons improve.
- **Totals are the solid result.** They improved in all 8 months and both seasons.
- **Total champion coverage.** The champion has no total for 111 of the 1,550 games, so they are left out of
  that comparison.
- **One correction during scoring.** A safety check held a wrong reference figure for the champion's total
  error (15.100, should be 15.161). It was fixed and committed before any new-model result was seen, and no
  forecast changed. See `DEVIATIONS.md`.
- **Input timing.** Cached player inputs could be slightly too recent in 10 of these games.

## Is a forward check worth running?

The drafted check reads once at 500 new games. Scaling this study's intervals to 500 games:

| Market | Gain seen here | Rough standard error at 500 games | Likely to confirm? |
|---|---|---|---|
| Moneyline | 0.0042 | 0.0030 | No |
| Spread | 0.129 | 0.106 | No |
| Total | 0.573 | 0.164 | Yes |

**Recommendation: check totals only, on paper, with the anchor logged beside it.** Totals have the one gain
500 games can confirm. The strongest point against it is that the anchor does equally well and is simpler, so
the check may only show that the total champion should use the 60-minute line, not that this model is needed.

The draft in `FORWARD_CHECK_PROPOSAL.md` covers all three markets and would be narrowed first.

## Files

`PLAN.md` (rules), `final_tables.md` (all tables), `final.json`, `DEVIATIONS.md`, `FINAL_VERIFICATION.md`
(independent recheck), `FORWARD_CHECK_PROPOSAL.md`.
