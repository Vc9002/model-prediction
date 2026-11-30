# Star news after the pick, NBA (2026-11-29)

Read-only research. Question: how often does a star ruled Out or Doubtful land after a flat-ledger NBA pick was created and before tip, and was the stale pick still a valid prediction at buy time? Judged on whether the pick's side or total matched the realised result, not on profit and not against the market. Design frozen before any outcome was joined: `E:\model-prediction-runtime\research\nba_star_news_after_pick\PREREG.md` (sha256 06e8f453...c73e, recorded in `news_events.json`).

## Verdict

- **Frequent enough to matter operationally, but the sample cannot say it changes accuracy.** With the top-2 minutes definition, adverse star news after the pick hits **6.3% of spread picks (7 of 111) and 7.4% of total picks (9 of 121)**, 4 of 61 and 6 of 61 games. For the v10 picks alone: 4 of 60 games on each market (6.7%). Top-3 stars: 10.8% and 12.4%.
- **Direction is mixed.** Of the K=2 spread cases, 3 hurt the pick side and 4 helped it; of the total cases, 5 hurt (star out against an Over) and 4 helped. A blanket "skip on star news" rule would cancel about as many picks the news helped as it hurt.
- **The effect is not measurable with this data.** Only 8 days (2026-11-21 to 11-29) have official injury rows, so the news group is 4 to 6 games. None of the primary tests is usable (see table). The only suggestive pattern, total picks with star news against them (5 picks, 3 games: 0 wins, mean residual -11.9 points against the line) is exactly the size one would expect by chance with n = 3 games.
- **Tonight's trigger case is not clean evidence of stale-pick harm for the spread.** Zion Williamson Out helped POR -10.5 (star out on the opponent), yet POR won by only 3. It did hurt the Over (star out lowers the expected total), and the total finished 221 against 228.5.

## Frequency (K = star definition, pick = latest flat row per event, market, model before tip; 232 pick rows, 61 games)

| K | spread: picks with adverse news | total: picks with adverse news | v10 spread: games | v10 total: games |
|---|---|---|---|---|
| 1 | 5 / 111 (4.5%) | 6 / 121 (5.0%) | 3 / 60 | 3 / 60 |
| 2 (primary) | 7 / 111 (6.3%) | 9 / 121 (7.4%) | 4 / 60 | 4 / 60 |
| 3 | 12 / 111 (10.8%) | 15 / 121 (12.4%) | 6 / 60 | 6 / 60 |

Star = a team's top K by season-to-date minutes per game, at least 10 games played, box scores strictly before the game date. News = a star not Out/Doubtful at pick time (unlisted counts as not out) who is listed Out/Doubtful in a report published after the pick row's `created_at_utc` and no later than tip. Recovery-only news (Out or Doubtful to Probable or Available) occurred in 0 picks at any K.

- **Exposure lag.** v10 pick rows are created a median 43 minutes before tip (10th to 90th percentile 8 to 99). The adverse K=2 news landed 30 to 60 minutes before tip (median 45, n = 4 v10 games). For games with an evening tip the last pipeline run can be 2 to 3 hours before tip (NO@POR: 155 minutes).
- Two pick rows were created before any official report existed for their game.
- Sample: picks from 2026-11-21 because the official injury rows start then. Ledger picks from 2026-11-13 to 11-20 (374 pick groups) have no injury timeline and are excluded. Only 28% of home and 21% of away top-3 stars appear on any report row at all (healthy stars are unlisted).

## Effect, descriptive (news vs no news, signed residual toward the pick side, event-cluster bootstrap 95% CI)

Spread residual = selection margin + line. Total residual = total - line for Over, line - total for Under. Win rate excludes nothing (a push counts 0.5). Games without a final score (3 on the last day) are dropped.

| Cut (K=2) | picks news / none | win rate news vs none | residual news vs none | difference [95% CI] |
|---|---|---|---|---|
| all models, spread | 7 / 101 | 0.43 vs 0.62 | -1.1 vs +2.4 | -3.5 [-7.3, -1.0] residual, -0.20 [-0.43, -0.06] win |
| all models, total | 9 / 109 | 0.33 vs 0.50 | -0.7 vs +0.2 | -1.0 [-15.1, +14.1], -0.16 [-0.53, +0.27] |
| v10, spread | 4 / 53 | 0.50 vs 0.68 | -2.5 vs +3.7 | -6.2 [-16.0, +3.7] |
| v10, total | 4 / 53 | 0.25 vs 0.60 | -2.3 vs +4.4 | -6.7 [-22.5, +11.5] |

The first row's interval excludes zero but is a bootstrap over 4 games and should be read as not credible: resampling 4 clusters cannot support a 95% interval. The signed-residual direction is the opposite of the news direction in the spread cases: spread picks with news in their favour (4 picks, 4 games) won 25% with mean residual -6.8, and those with news against them (3 picks) won 67% with +6.5. Total picks followed the expected direction: against 5 picks 0% wins (-11.9), for 4 picks 75% (+13.3). Neither pattern is distinguishable from noise.

**Line movement.** The ledger has no row after the pick, no closing line is stored in the payloads, and `market_quotes.db` stops at 2026-11-28 05:38Z, so the line cannot be observed between pick and tip. Run-to-run movement into the pick row is the same with and without star news: the line changed in 20% (news) vs 23% (none) of spread picks and 38% vs 33% of total picks, mean absolute change about 0.4 points.

## Named cases (v10, K = 2 unless noted)

| Game | Pick (created Z) | Star news | Tip | Alignment | Residual vs line |
|---|---|---|---|---|---|
| NOP@SAS 11-21 | home -18.5 spread, under 229.5 (23:54) | Williamson Out, published 00:30Z | 01:00Z | for both | +4.5, +24.5 |
| DET@ORL 11-24 | home +2.5 spread, over 212.5 (23:20) | Cunningham Out, 23:30Z | 00:00Z | spread for, total against | -15.5, -22.5 |
| DAL@PHX 11-27 | away +4.5 spread, over 225.5 (00:54) | Irving, rank 2, Out 01:00Z | 02:00Z | against both | +8.5, -3.5 |
| NOP@POR 11-29 | home -10.5 spread, over 228.5 (20:25) | Williamson Questionable 21:00Z, Out published 22:00Z (05:00 PM ET report) | 23:00Z | spread for, total against | -7.5, -7.5 |

- **NOP@POR:** the Out was on the 22:00Z official report, 37 minutes before the 22:37Z live buy (buyer ledger `executed_at_utc`) and 60 minutes before tip. The 22:07Z time in the request is not the report's stamp; the file records a fetch of 22:31:45Z for a whole batch (fetch time is not a reliable availability time). No pick row exists after 20:25Z.
- **11-28 slate (not K=2 news):** Davis (WAS) Out published 21:00Z and Black (ORL) Out published 20:30Z both landed after the ORL@WAS pick (20:26Z, tip 22:00Z), but both are rank 3 in minutes, so they count only in the K=3 cut. Giddey (CHI) was published Out at 23:15Z, but the IND@CHI pick rows were created at 23:31Z, so by the published stamp the pick was not stale (the fetch was at 23:20Z).

## What it would take to guard, and how many bets

- **Refresh before buy** (re-read the latest official report for the game at buy time and compare with the report snapshot at the pick's creation): the guard that matches the problem. It would touch roughly the numbers above: about 6 to 7% of picks at K=2, 11 to 12% at K=3, i.e. about 3 to 5 games per week with a 5 to 7 game daily slate (47 games a week in this sample), and about 6 to 10 pick-markets per week before the buyer's own edge and cohort filters. How many of those become bets depends on the buyer's cohorts; the buyer ledger holds only 21 rows, so I could not count it.
- **What the refreshed pick would be:** a rerun of the pick with current availability, not a skip. Skip-on-news would drop about as many aligned picks as misaligned ones (3 against, 4 for on spreads; 5 against, 4 for on totals).
- **Cheaper version:** skip only when the star is on the picked team on a spread, or on either team for an Over, because those are the directions where the stale pick is worse; that is about half the K=2 cases.
- Whether the v10 anchor prices injuries at all, and whether the live buyer's 35-minute window could run a refresh in time, were not checked.

## Counts, caveats, not verified

- **Comparisons:** 3 star definitions x 2 model sets x 2 markets x 2 metrics = 24 effect cells, plus alignment splits and 2 line-movement checks. Pre-registered primary tests: 4 (K=2, all models, per market, win rate and residual). No multiplicity correction; none of the results would survive one.
- Sample is 8 days and 61 games; news group 4 to 9 picks; dozens of pick rows share one game, so "picks" overcount independent evidence.
- **Not verified:** pick-to-buy lag for anything but NOP@POR; whether the live models read injuries at all; post-pick market line (no data); star definition sensitivity to name mismatches (about three quarters of stars never appear on a report row, assumed healthy); report publish time is the PDF header slot, not the time the report became visible; scores for 11-29 evening games other than NOP@POR come from the ledger or buyer ledger and 3 pick rows have none; picks from 2026-11-13 to 11-20 are excluded for lack of injury rows; the ESPN injury snapshots (hours apart) were not used.

## Reproduction

```
python scripts/research/nba_star_news_after_pick/news.py     # outcome-free, writes news_events.json
python scripts/research/nba_star_news_after_pick/effect.py   # joins outcomes, writes effect_results.json
```

Outputs: `E:\model-prediction-runtime\research\nba_star_news_after_pick\` (PREREG.md, news_events.json, named_timelines.json, effect_results.json).
