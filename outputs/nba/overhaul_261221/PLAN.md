# NBA joint model (`nba-joint-v1`): plan written before any candidate is scored

Written 2026-12-21. At this point no candidate has been fitted or scored, and no result has been
compared with the newly collected pre-game prices. Changes after this point go in section 11 with a
time and a reason, and none may be made after the final window has been read.

## 1. What is being built

One model family for all three markets. Every probability is read off a single table of
P(home margin, game total) on whole-number scores, so moneyline, spread and total cannot disagree.

Two forecasts come out of that table:

- **Main forecast.** Centred on the line known 60 minutes before tip, blended with our own view if
  past seasons show the blend helps. If a game has no line, it uses the own view.
- **Own view.** Uses nothing from today's market. It learns team strength from earlier games'
  scores and earlier games' closing lines, plus the existing player and injury layer and schedule.
  Because it uses past lines it is labelled *market-informed*, not independent. A scores-only
  version is reported next to it as the independent layer that `docs/ARCHITECTURE.md` asks for.

Why this shape: every line-free NBA model on record trails the pre-game line, and all three current
champions have a line-free centre. A final margin carries about 13 points of noise, a closing line
about 2, so one past line says far more about team strength than one past score. Earlier studies
trained on final scores. I found none that trained on past lines.

## 2. Candidates (this list is closed)

| Id | Idea | Main or own |
|---|---|---|
| W1 | Line-centred joint table, normal shape, ties removed, one width for all three markets | main |
| W2 | Line-centred joint table with NBA shape: peaked centre, key-number weights, overtime lump in totals | main |
| W3 | W1 or W2 with the centre moved toward the own view by a weight learned on earlier seasons | main |
| O1 | Moving team ratings from scores only, plus player layer, injuries and schedule | own |
| O2 | O1 plus earlier closing lines as a second, much less noisy, observation | own |
| O3 | O2 plus a small ridge or boosted correction trained to predict the *line* from our features | own |
| O4 | Player values learned from lines. Built only if O2 and O3 both stay more than 2.0 points (RMS) from the 60-minute line on 2021-23 | own |

Up to seven tries. Hyperparameters are set on fit seasons only and are not counted separately.

Considered, not built:

- *Boosted correction on top of today's line.* Already tried: spread v13's `ATS_Res_Ridge` and
  `ATS_L2_C02` and total v14's classifier do this, and landed at 49.7% and 54.0% on their own
  validation with Brier near 0.25.
- *Possession-by-possession simulation.* The player layer is already possession-based; a simulation
  adds shape, which W2 fits directly from results.
- *Neural or embedding model.* About 10,000 games. Ridge and boosted models on the same data were
  already 0.45 to 0.55 points worse than the line.

W2 has limited novelty. NBA-3 (`dist_261204`) tested Student-t, an empirical residual shape, tie
removal and several widths, and scored lines 4 and 8 points (margin) and 6 and 12 points (total)
away from the consensus. Only tie removal helped. What is new here is that margin, total and
moneyline share one table.

## 3. Windows

| Window | Role | Already used by earlier studies? |
|---|---|---|
| 2007-08 to 2020-21 | fit: result shape (closing lines); ratings from 2017-18; 60-minute lines from 2016-17 | yes, training |
| 2021-22 and 2022-23 | **choose** | yes: closing lines, NBA-2 final read, champion training |
| 2023-24, 2024-25, 2025-10-21 to 11-02 | later walk-forward evidence, shown but not used to choose; joins the fit for the frozen final version | yes, champion training |
| 2025-11-03 to tips before 2026-12-04T00:00Z | **final, read once** | yes: champion validation, several reads |
| tips from 2026-12-04T00:00Z | sealed by tests A1, A2 and A9; never loaded | reserved |

**No window is untouched.** Every finished season has been used by an earlier study, and later games
belong to sealed tests. The final window is new to these candidates and is after every champion's
fit cutoff, but its results have been seen. I have already read closing line against champion there
(margin MAE 10.894 vs 11.019, 11.092 vs 11.356; total 14.458 vs 15.100). So "a line-centred forecast
beats the champion" is a repeat of a known result, not a discovery. The untouched check is forward
paper results (section 10).

Every season is forecast with parameters fitted on earlier seasons only. Ratings move forward one ET
date at a time. The version read on the final window is refitted on all games before 2025-11-03 and
then frozen, which is the champions' own cutoff.

The player layer (`m_v10`, `v10_avail`) has a box prior and a play-probability table fitted on all
games before 2025-11-03. Its numbers for earlier seasons are therefore slightly flattered, for the
champion and for the candidates alike.

## 4. Information rule

- Decision time T = min(ESPN tip, venue start) minus 60 minutes.
- Injury reports, lines and trades count only if stamped at or before T.
- Scores and closing lines count only from games on a strictly earlier ET date.
- Closing lines of the game being forecast are a reference column, never an input.
- `tests` must show that changing any later record leaves a forecast unchanged.

## 5. The 60-minute line, by season

| Seasons | Source | Margin | Total | Moneyline |
|---|---|---|---|---|
| 2016-17 to 2022-23 | stamped sportsbook line history | yes | yes | no |
| 2023-24 | none with a usable stamp | opener only | opener only | opener only |
| 2024-25 | Polymarket trades stamped before T | from moneyline | opener only | yes |
| 2025-26 and 2026-27 | Polymarket trades stamped before T | yes | yes | yes |

These instruments are not equally sharp: the sportsbook history is 0.31 to 0.44 points from the
close on average, trades about 0.77. Every table is split by source. Openers are shown separately
and never pooled with 60-minute lines.

Turning trades into a price: newest fill on the ask side and newest on the bid side at or before T,
averaged; if one is more than 60 minutes older than the other, the newer one alone. Rungs priced
between 15% and 85% only. This rule is checked against one-minute mid prices (prices only, no
results) and then frozen in section 11.

## 6. Baselines, on identical games

1. Current champion: `nba-ml-v13`, `nba-spread-v13`, `nba-total-v14`, run through their serving
   functions on the cached 60-minute inputs. v14's late price-move override needs a price history
   that does not exist for most of the window, so its probability is scored without it. Its total
   forecast is unaffected.
2. Existing anchor on the same 60-minute line: `anchor_mean` with widths 13.792 and 17.615, and
   `Phi(line / 12.48)` for the moneyline.
3. The 60-minute line itself.
4. Closing line, reference only.

For seasons before 2025-11-03 the champions are scored in-sample, which favours them. Those rows are
labelled.

## 7. Metrics

| Market | Primary | Also reported |
|---|---|---|
| Moneyline | Brier | log loss, winner-correct rate, ECE (10 bins), calibration slope |
| Spread | margin MAE | RMSE, bias, cover Brier and side accuracy at the 60-minute line, calibration 4 and 8 points either side |
| Total | total MAE | RMSE, bias, over Brier and side accuracy, calibration 6 and 12 points either side |

The point forecast is the median of the distribution. Differences are paired by game with 95%
intervals from resampling whole ET dates (5,000 draws). They are shown by season, month, phase, line
size, home favourite or not, back-to-back or not, and line source.

## 8. Choosing (2021-22 and 2022-23)

- **Main.** Start at W1. Take W2 if its log loss on the actual (margin, total) is lower with the 95%
  interval clear of zero, lower in both seasons, and neither moneyline Brier (by 0.0005) nor either
  MAE (by 0.02) is worse. Take W3 if at least one primary metric improves with the interval clear of
  zero and none gets worse. Otherwise the blend weight is zero and the report says so.
- **Own view.** Lowest mean squared distance to the 60-minute line, in both seasons; otherwise the
  simpler candidate. The line is used here as a low-noise stand-in for the expected result, because
  1,300 games of final scores cannot separate models this close. The chosen one must not be worse on
  results than O1.
- One version serves all three markets. No market gets its own pick.

## 9. Pass rule (final window)

**Verdict 1, against the champion, per market.** Pass needs all of:

1. The primary metric is better, and the interval is clear of zero after Holm correction over the
   three markets.
2. Better in both season parts, and in at least 6 of the 8 months that have 60 or more games.
3. Calibrated: moneyline slope interval contains 1 or ECE is lower than the champion's; every
   ladder step within 3 percentage points of the observed rate.
4. Mean error no larger than 1.0 point (margin) or 1.5 points (total).
5. Cover or over Brier not worse than the champion's by more than 0.001.
6. Main forecast only: not worse than the 60-minute line it was given by more than 0.001 Brier, 0.05
   margin MAE or 0.07 total MAE. This catches a broken use of the input.
7. No group with 150 or more games where the candidate is worse with the interval clear of zero.

The own view is judged separately on rules 1 to 5 and 7. Neither it nor the champion sees today's
line, so that is the like-for-like comparison of modelling skill.

**Verdict 2, what the main forecast adds over the existing anchor, per market.** "Adds" needs an
interval clear of zero on 2021-23 and the same direction on the final window. Otherwise the report
says "equal to the anchor".

One final read, by me, through a loader that refuses the final window without an explicit flag and
logs every use with the plan and code hashes. If a market fails, that is the result. No second read.

Expected before looking: main forecast better than the champions by about 0.15 margin MAE, 0.5 total
MAE and 0.005 to 0.010 Brier, and equal to the anchor. Own view: a clear gain on totals (about 0.4
MAE), and a margin gain too small to be sure of on about 1,550 games.

## 10. Forward check (proposed, not started)

Flat paper from the day it is wired, both forecasts logged for every game with their 60-minute
inputs. One read at 500 games: same primary metrics and rule 1 against the champions. The overlap with
sealed tests A1, A2 and A9 needs a line in `docs/research/sealed_tests.md`, because the same games
are involved. No result from 2026-12-04 on is read in this study.

## 11. Amendments

All of these were written on 2026-12-21 between 18:50 and 19:10 local time, before any candidate was
fitted or scored on any window. They come from prices, input coverage and code only. One look at
results had happened by then: a descriptive look at how fit-season results (2007-08 to 2020-21)
scatter around the closing line, which is where the shape in W2 comes from.

*Correction, 2026-12-21 18:56 local: the times in the paragraph above are wrong. The amendments were
saved at 18:49:31 and committed at 18:49:37 (`50812cf7`). The final window had been opened once before
that, at 18:47:24, for counts only with scores dropped (`read_log.jsonl`); the counts in amendments 7
and 8 come from it. The amendments themselves are unchanged.*

1. **Price rule frozen as written in section 5.** Checked on 151 games (2026-10-21 to 11-21) against
   one-minute mid prices. Typical gap to the mid: moneyline 0.40 cents, spread 1.49, total 1.75, with
   mean gaps of at most 0.13.
2. **Several quotes, one centre.** Each quote is turned into a centre through the forecast's own
   table. The centres are averaged with weight `(4p(1-p))^6 / (1 + age_minutes/30)`. Spread and total
   rungs count only between 15% and 85%. The moneyline counts as one more margin quote at 0, with the
   same weight and no 15-85% cut. A sportsbook line with its two prices is one quote. In 2024-25 the
   moneyline is the only margin quote, so the forecast's win probability equals the quoted one there.
3. **Spread lines are read from the contract title.** The venue's `line` field had lost its sign from
   May to November 2025.
4. **Thunder moneylines** had been filed as totals ("Thunder" contains "under"). Fixed in
   `prices_t60.py`: a contract without a line is the moneyline.
5. **Which rung the baselines use.** With several rungs, baselines 2 and 3 use the one priced nearest
   50%; for sportsbooks the quoted line. The anchor's moneyline is `Phi(anchor centre / 12.48)`; in
   2024-25 its margin is `12.48 * Phi^-1(moneyline)`. "The line itself" has a moneyline only where one
   was quoted, so none in 2016-17 to 2022-23.
6. **Line used for cover and over scores:** sportsbook line, else the Polymarket rung nearest 50%, else
   the opener. Every forecaster is scored at the same number.
7. **No 60-minute line:** the main forecast uses the own view. Such games count against the champion but
   not against the line or the anchor. The final window has 1,550 games; 1,547 have a moneyline quote,
   1,543 a spread and 1,546 a total.
8. **Champion totals exist for 1,439 of those 1,550 games** (its inputs stop in the 2026 playoffs and
   miss some early-season games). The total verdict against the champion uses those games; the other
   games are reported against the line only.
9. **Overtime counts stop after 2023-24**, so the overtime part is fitted on 2016-17 to 2023-24.
10. **Past line used by the ratings:** the close; if missing, the 60-minute centre; if missing, none.
11. **Input definition corrected in code.** The cached `inj_delta` for totals is not an injury effect: it
    is the 180-day rating with injuries minus another rating without. `data.py` now recovers the real
    one, player total with injuries minus the same total without.
12. **Ratings settings** (noise sizes, carry-over between seasons) are tuned once on 2018-19 to 2020-21
    and used unchanged for 2021-22 to 2024-25. The frozen final version is tuned again on everything
    before 2025-11-03. The rest of the state is learned game by game.
13. **Groups for rule 7, fixed now:** season part, month, phase (early, mid, late, playoffs), absolute
    margin line (0-3, 3.5-6.5, 7-10, over 10), total line (under 225, 225-235, over 235), home favourite
    or not, any back-to-back or none, both injury reports in or not, line source.

*Second set, 2026-12-21 19:16 local, still before any candidate was fitted or scored and before any
helper had reported a number. These only settle wording that could be read two ways.*

14. **Choosing, exact reading.**
    - Main: the comparison games are those of 2021-22 and 2022-23 with a stamped line in both markets.
      For W3, "none gets worse" means that no primary metric has a higher mean loss.
    - Own view: O2 replaces O1, and O3 replaces the winner of that, only if its mean squared distance to
      the 60-minute line is lower in both seasons for the margin **and** for the total. "Not worse on
      results than O1" means: no primary metric worse with its interval clear of zero, and at most one of
      the three with a higher mean loss. If a version fails that, the next simpler one is taken.
    - O4's trigger is read on the margin. It is a condition for building it, not a duty to.
15. **Widths of the own view.** The table of the chosen main shape, widened by the own view's mean squared
    gap to the closing line in earlier seasons (from 2018-19). The main forecast adds nothing for the
    distance between the 60-minute line and the close, which is negligible (0.6 to 1.7 points against 13
    to 18).
16. **Weight in W3.** Regression through the origin of (result - line) on (own view - line), prior mean 0
    and SD 0.1, separately for margin and total, on earlier seasons with stamped lines (from 2018-19).
17. **Rule 2, months:** "6 of the 8" is applied as at least 75% of the months with 60 or more comparison
    games.
18. **What is scored on the final window:** the chosen main forecast, the chosen own view, O1 as the
    independent layer (reported, no verdict), and the four baselines. No other candidate.
19. **The final read has two steps.** Step one freezes every parameter in a file, loads the window once,
    writes all forecasts and results per game to one file and prints counts only. Step two scores that
    file. It first checks that the champions' figures match the published ones for the same dates (spread
    margin MAE 11.019 on 762 games and 11.356 on 466; moneyline Brier 0.2159 and 0.1787; total MAE 15.100
    on 759) and stops before computing any candidate figure if they do not. The same code is rehearsed on
    earlier seasons first.

**Third set, written 19:27 local on 2026-12-21**, after reading the serving code, before opening any
helper's output file and before any candidate was scored.

20. **The champion's over chance is read as it is served.** `cli/forecast_nba_anchor_v10.py` passes the
    60-minute market quote to `price_v14_total_decision` as the centre, so 80% of the served chance is the
    quote and 20% the classifier. Rule 5 and the champion's calibration and ladder for totals use that
    chance, on games with a stamped total line. SPEC.md section 6 had centred it on the champion's own
    four-part total; that version is shown next to it and decides nothing. The champion's point forecast,
    and so the primary metric (total MAE), stays its own four-part total. This makes rule 5 stricter, not
    looser.

**Fourth set, written 19:50 local on 2026-12-21**, after the leak tests of the shared table and before any
candidate was scored. Findings 21 and 22 are fixed in code; 23 to 25 are limits the report states.

21. **Scoring lines use the 15% to 85% cut too.** The anchor, "the line itself" and the number used for
    cover and over take the rung nearest 50% among rungs priced 15% to 85%, as the main forecast already
    does. A worse line would flatter the candidate in rule 6. This changes three games before 2025-11-03
    (totals of 401767913 and 401809937, spread of 401809939) and no game in the final window.
22. **Four wrong dates fixed.** The scoreboard gives 401161490, 401161528, 401161530 and 401161536
    (February 2020) a morning time on the next day. Their lines stop the evening before and the closing
    line file has the earlier date, so the tip is moved back twelve hours. Fit seasons only. Shapes,
    ratings settings, own view, baselines and leak screen were run again on the corrected table.
23. **Injury inputs stay as they are.** They are linked to the later line move (about 0.04 points of move
    per point of injury effect, 2,643 games of 2021-22 and 2022-23). That is not an early report: the
    stamps equal the creation times inside the report files (at most 0.7 minutes apart on 1,500 sampled
    files), and the link is as strong for reports more than 30 minutes old as for new ones. The recorded
    sportsbook line was older than the newest report in 2,131 of the 2,643 games. This slightly favours
    the own view and W3 in the choosing window. The main forecast uses no injury input.
24. **Tip time of the cached player inputs.** They were built for the ESPN tip minus 60 minutes. In 10
    final-window games and 11 earlier ones the venue start was earlier (12 to 300 minutes in the final
    window), so an injury report may be that much too new for the own view and the champions alike. Prices
    already use the earlier time. Stated, not changed.
25. **Smallest trade kept.** The price collector drops very small trades, and its floor depends on the
    contract's lifetime volume, which includes later trading. Every trade kept is a real earlier trade and
    the effect has no direction toward the result. The check against one-minute prices (amendment 1)
    bounds the noise. Stated, not changed.
26. **O4 is not built.** Its trigger is narrowly met: the margin distance to the 60-minute line over
    2021-22 and 2022-23 together is 2.05 points for O2 and 2.03 for O3. A distance of 2.0 points costs
    about 0.12 points of margin MAE, and reaching 1.8 would save about 0.02, too little for any window
    here to confirm. The tries are therefore six: W1, W2, W3, O1, O2 and O3.

## 12. What I had already seen

- Closing line against champion on the final window, from the spread v13 and total v14 reports.
- The spread v13 "2026-27 (308)" column runs to 2026-12-12, so that pooled figure includes about 16
  games from the sealed period. I saw no figure for those games alone.
- The brief states that `nba-total-v14` went 11-23 on Flat paper for Dec 15 to 19.
- NBA-3's result that only removing ties improved the distribution.
