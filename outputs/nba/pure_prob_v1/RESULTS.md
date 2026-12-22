# nba-pure-v1: results

nba-pure-v1 forecasts the NBA win chance, margin and total without any line, price or line-trained number.
The figures below are a **comparison on a window other studies had already read (games from 2025-11-03 through 2026-12-02 ET), not a blind test**. It was read once, on 2026-12-22 at 02:50 ET.

## What it shows

- **Against O1, the old line-free model:** no demonstrated gain. Win chance and margin lean its way, totals lean O1's way, and every range includes zero on the 1,550 games the two share. On the 1,439 games shared by every model, its total error is worse than O1's by 0.094 points, which is borderline (95% range about +0.002 to +0.186 in the independent recheck). Joint log likelihood, the measure the version was chosen on, is level on all 1,550 games and behind O1 on the 1,439 shared by every model (-7.6866 against -7.6806). Bias depends on the set. On all 1,550 games its total bias is -0.02 against O1's +0.46, and its margin bias +0.43 against +0.29. On the 1,439, both of its biases are larger than O1's (table below).
- **Against the champions:** no clear difference on win chance or margin. Totals are better by 0.17 points on 1,439 games (range 0.02 to 0.31). That is one of 17 ranges in the Differences table and one end is near zero, so treat it as weak evidence. It picks fewer winners, by 0.9 percentage points; that range includes zero.
- **Against the main model, which uses the line as an input:** worse on win chance, margin, total and joint likelihood, with ranges that exclude zero. It picks slightly more winners, not clearly.
- **Asked about the line's own numbers:** its cover and over Brier scores are above 0.25, which is what a flat 50% would score. Its over score (0.2576) is the worst of the four models. The champion's over chance is mostly taken from the market and the main model uses the line, so only O1 is a like-for-like comparison there.
- **On the 2026-12-21 slate:** moneyline picks went 8-2, spread 5-5 and total 5-5. Ten games are far too few to judge the model.
- **Next version:** there is a candidate that fits earlier seasons slightly better. It needs new games to confirm it, and nothing here is in use.

**The other models:** O1 is the older line-free model. The champions are the models in use now for winner, spread and total. The main model comes from the joint study finished on 2026-12-21.

**The measures:** Brier and log loss score the win chances, and lower is better. Joint log likelihood scores the whole margin-and-total forecast, and higher (closer to zero) is better. Bias is forecast minus result.

## Side by side

The 1,439 games that every model forecast in full. Lower is better except for winner right and joint log likelihood.

| Measure | nba-pure-v1 | O1 | champion | main |
| --- | --- | --- | --- | --- |
| Brier (win chance) | 0.2009 | 0.2023 | 0.2004 | 0.1969 |
| Log loss | 0.5870 | 0.5896 | 0.5859 | 0.5756 |
| Winner right | 68.9% | 68.7% | 70.0% | 68.7% |
| Margin error, points | 10.974 | 11.000 | 10.939 | 10.837 |
| Total error, points | 14.823 | 14.729 | 14.992 | 14.419 |
| Joint log likelihood | -7.6866 | -7.6806 | none | -7.6473 |
| Margin bias, points | +0.24 | +0.03 | +0.37 | +0.19 |
| Total bias, points | -0.33 | -0.04 | +0.17 | -0.14 |

The champion makes no joint forecast.

## Differences

nba-pure-v1 minus the other model, on every game the pair shares, with 95% bootstrap ranges.

| Against | Measure | Games | nba-pure-v1 | Other | Difference | 95% range |
| --- | --- | --- | --- | --- | --- | --- |
| O1 | Brier (win chance) | 1,550 | 0.2026 | 0.2044 | -0.0018 | -0.0039 to +0.0002 |
| O1 | Log loss | 1,550 | 0.5909 | 0.5948 | -0.0039 | -0.0085 to +0.0008 |
| O1 | Winner right | 1,550 | 68.6% | 68.6% | +0.1 pts | -0.9 pts to +1.1 pts |
| O1 | Margin error, points | 1,550 | 11.084 | 11.130 | -0.046 | -0.113 to +0.019 |
| O1 | Total error, points | 1,550 | 14.769 | 14.745 | +0.024 | -0.078 to +0.124 |
| O1 | Joint log likelihood | 1,550 | -7.6949 | -7.6948 | -0.0001 | -0.0094 to +0.0090 |
| champion | Brier (win chance) | 1,550 | 0.2026 | 0.2027 | -0.0001 | -0.0024 to +0.0021 |
| champion | Log loss | 1,550 | 0.5909 | 0.5911 | -0.0002 | -0.0056 to +0.0053 |
| champion | Winner right | 1,550 | 68.6% | 69.5% | -0.9 pts | -2.0 pts to +0.3 pts |
| champion | Margin error, points | 1,550 | 11.084 | 11.081 | +0.003 | -0.075 to +0.078 |
| champion | Total error, points | 1,439 | 14.823 | 14.992 | -0.169 | -0.308 to -0.019 |
| main | Brier (win chance) | 1,550 | 0.2026 | 0.1985 | +0.0041 | +0.0009 to +0.0072 |
| main | Log loss | 1,550 | 0.5909 | 0.5790 | +0.0119 | +0.0045 to +0.0192 |
| main | Winner right | 1,550 | 68.6% | 68.2% | +0.5 pts | -0.8 pts to +1.7 pts |
| main | Margin error, points | 1,550 | 11.084 | 10.952 | +0.132 | +0.014 to +0.246 |
| main | Total error, points | 1,550 | 14.769 | 14.396 | +0.373 | +0.195 to +0.544 |
| main | Joint log likelihood | 1,550 | -7.6949 | -7.6551 | -0.0398 | -0.0550 to -0.0245 |

## Cover and over Brier

Reported only, never tuned on. The read did not compute ranges for these and did not save the per-game chances, so none can be added without walking the window again.

| Question | Games | nba-pure-v1 | O1 | champion | main |
| --- | --- | --- | --- | --- | --- |
| cover | 1,550 | 0.2556 | 0.2567 | 0.2498 | 0.2507 |
| over | 1,435 | 0.2576 | 0.2562 | 0.2494 | 0.2500 |

## nba-pure-v1 on all 1,550 games

| Measure | Value |
| --- | --- |
| Brier (win chance) | 0.2026 |
| Log loss | 0.5909 |
| Winner right | 68.6% |
| Margin error, points | 11.084 |
| Total error, points | 14.769 |
| Joint log likelihood | -7.6949 |
| Margin bias, points | +0.43 |
| Total bias, points | -0.02 |

How often the result fell inside the forecast range:

| Range | Margin | Total |
| --- | --- | --- |
| 50% | 50.3% | 51.4% |
| 80% | 78.4% | 81.0% |
| 90% | 88.4% | 89.8% |

Margin ranges may be slightly too narrow, clearest at 90%.

## Home win chance: forecast against result

Each cell is average forecast, then share won, then games.

### nba-pure-v1, all 1,550 games

| Forecast | Won | Games |
| --- | --- | --- |
| 7.1% | 0.0% | 7 |
| 15.4% | 10.2% | 88 |
| 25.4% | 20.9% | 134 |
| 35.1% | 38.3% | 162 |
| 44.8% | 43.8% | 219 |
| 55.2% | 57.1% | 231 |
| 64.8% | 63.9% | 255 |
| 74.8% | 72.7% | 220 |
| 84.6% | 81.2% | 186 |
| 92.5% | 89.6% | 48 |

### All models, 1,439 shared games

| Band | nba-pure-v1 | O1 | champion | main |
| --- | --- | --- | --- | --- |
| 0 to 10% | 7.1% / 0.0% / 7 | 8.1% / 0.0% / 8 | 7.2% / 0.0% / 3 | 8.2% / 0.0% / 18 |
| 10 to 20% | 15.4% / 10.2% / 88 | 15.2% / 10.5% / 76 | 16.0% / 8.2% / 73 | 15.2% / 14.9% / 94 |
| 20 to 30% | 25.3% / 21.9% / 128 | 25.1% / 23.4% / 107 | 25.4% / 23.3% / 129 | 25.0% / 23.1% / 117 |
| 30 to 40% | 35.0% / 38.0% / 150 | 35.6% / 31.3% / 134 | 35.5% / 35.0% / 163 | 35.4% / 36.4% / 154 |
| 40 to 50% | 44.7% / 45.1% / 204 | 45.5% / 44.4% / 232 | 45.0% / 41.1% / 219 | 45.0% / 46.9% / 207 |
| 50 to 60% | 55.1% / 56.8% / 213 | 53.9% / 57.5% / 341 | 55.2% / 62.1% / 214 | 55.2% / 54.6% / 216 |
| 60 to 70% | 64.9% / 65.3% / 236 | 64.9% / 68.1% / 188 | 65.0% / 62.6% / 235 | 65.0% / 63.5% / 211 |
| 70 to 80% | 74.7% / 73.6% / 201 | 74.6% / 76.8% / 164 | 74.6% / 74.5% / 208 | 75.1% / 75.4% / 191 |
| 80 to 90% | 84.7% / 81.7% / 164 | 84.9% / 82.5% / 154 | 84.6% / 85.5% / 166 | 85.2% / 81.6% / 190 |
| 90 to 100% | 92.5% / 89.6% / 48 | 92.1% / 88.6% / 35 | 91.9% / 89.7% / 29 | 92.3% / 100.0% / 41 |

## How the version was chosen

Four candidates were scored on 3,960 games of 2022-23 to 2024-25. The best joint log likelihood won.

| Candidate | Brier (win chance) | Log loss | Winner right | Margin error, points | Total error, points | Joint log likelihood |
| --- | --- | --- | --- | --- | --- | --- |
| C1 | 0.2108 | 0.6087 | 65.6% | 10.564 | 14.466 | -7.6165 |
| C2 | 0.2107 | 0.6085 | 65.9% | 10.563 | 14.520 | -7.6189 |
| C3 | 0.2108 | 0.6087 | 65.7% | 10.564 | 14.466 | -7.6164 |
| C4 (chosen) | 0.2104 | 0.6074 | 66.2% | 10.551 | 14.510 | -7.6157 |

C4's lead is narrow and could be chance: +0.0008 over C1 and +0.0007 over C3, and both 95% ranges include zero (about -0.003 to +0.005). C1 and C3 had slightly smaller total errors (14.466 points each, against 14.510).

## Things to know

- **Not committed, then or now.** Sikemux's commit tool refuses this folder because it holds more than 20,000 files. Apart from the design page, committed earlier, the nba-pure files are on disk only. At the time of the read they were fixed by a SHA-256 manifest instead: `0e6fe582efaa066f3091e42239a26126d08b6b761ff0e86d6096ff9340efabbd`.
- **The nightly save failed.** At 00:51 ET on 2026-12-22 the pre-commit checks rejected it, so nothing was committed, pushed or merged.
- **A first attempt failed at 02:21 ET.** It stopped on a wrong game count, before any figure for this model was computed: the check expected O1's published figures on 1,550 games, but they were published on 1,543. Before the second start, a rehearsal walked the model through the window in memory and checked only the game count, order and that the numbers were finite. The check was corrected and the rerun gave the same choice and settings. `RULES.md` has the details.
- **Two sets of champion and O1 numbers.** The side-by-side table uses 1,439 games because the champion lacks 111 totals. The differences use each pair's own games.
- **Those 111 games are not typical.** 77 are 2026 playoff games and 30 are from October and November 2026. On them nba-pure-v1 forecasts totals 3.9 points and home margins 2.9 points too high on average. O1 is further off (6.9 and 3.6), and the main model less (1.5 and 1.9). The side-by-side table therefore says little about the playoffs.
- **Blowout share.** The fitted share sits on its upper limit of 0.50.
- **The rating settings carry some hindsight.** The half-lives (730 and 365 days) and the ridge of 30 were picked on seasons that were also used to choose C4, so the scores on those seasons are a little flattering. `RULES.md` says the same of the 250 prior minutes, but in the code that is a typed constant with no recorded reason, so where it came from is unclear.
- **Games missing from the player ratings.** 90 play-in and playoff games of 2024-25 have no player rows, so the player ratings never learned from them.
- **Thinner inputs in the comparison.** Of the 1,550 games, 81 use each team's last known player strength (75 of them 2026 playoff games) and 109 have no injury report.
- **Totals ran high on the earlier seasons.** On the 3,960 games used to choose the version, forecast totals were 0.51 points too high on average, and high in each season. On the 1,550 comparison games the average is close to zero (-0.02).
- **Two slips during the checks.** A filename search by the auditor also listed a sealed study's folder (`nba_dec26_accuracy`): nine filenames with sizes and times, no contents. In a later recheck, one season count read through a file that includes 2025-26 games, and printed only counts and the latest date. Neither changed a figure.

## The 2026-12-21 slate

Ten forecasts were written at 02:53 ET on 2026-12-22 to `slate_2026-12-21/`, after the games were played. No line was loaded before the forecasts were saved. The box scores of nine of the ten games were already on disk and were read by the form step, but a check showed they do not change its inputs: removing or scrambling them moved the nine games' form inputs by exactly 0. Ratings stop at 2026-12-20. No game was flagged.

Each injury report is stamped at the cutoff itself, 60 minutes before tip, but was fetched 5 to 80 seconds after it. A live run at exactly 60 minutes before tip would not have had these reports yet.

Picks beside results, with the model's chance for each pick. Finals are away-home. Lines are the last Polymarket main lines at or before 60 minutes before tip, read only for grading.

| Game | Moneyline | Spread | Total | Final |
| --- | --- | --- | --- | --- |
| Philadelphia 76ers at Charlotte Hornets | Charlotte Hornets, 56.0%, **right** | Charlotte Hornets +1.5, 58.3%, **right** | under 214.5, 57.8%, **right** | 96-107 |
| New York Knicks at Cleveland Cavaliers | Cleveland Cavaliers, 50.5%, **right** | New York Knicks +1.5, 52.0%, **wrong** | over 219.5, 54.0%, **wrong** | 100-107 |
| Sacramento Kings at Orlando Magic | Orlando Magic, 81.9%, **right** | Sacramento Kings +11.5, 50.8%, **wrong** | under 216.5, 51.4%, **wrong** | 103-136 |
| Portland Trail Blazers at Brooklyn Nets | Portland Trail Blazers, 81.0%, **wrong** | Portland Trail Blazers -9.5, 54.4%, **wrong** | under 220.5, 52.7%, **right** | 95-112 |
| Chicago Bulls at Miami Heat | Miami Heat, 73.2%, **right** | Miami Heat -7.5, 51.9%, **wrong** | under 234.5, 56.5%, **wrong** | 122-128 |
| Phoenix Suns at Minnesota Timberwolves | Minnesota Timberwolves, 73.0%, **wrong** | Phoenix Suns +8.5, 52.3%, **right** | over 220.5, 54.6%, **right** | 119-113 |
| Memphis Grizzlies at New Orleans Pelicans | Memphis Grizzlies, 66.1%, **right** | Memphis Grizzlies -4.5, 54.6%, **right** | under 228.5, 60.3%, **right** | 102-90 |
| Milwaukee Bucks at San Antonio Spurs | San Antonio Spurs, 84.2%, **right** | San Antonio Spurs -11.5, 53.0%, **right** | over 223.5, 56.7%, **wrong** | 103-118 |
| Indiana Pacers at Los Angeles Lakers | Los Angeles Lakers, 75.7%, **right** | Indiana Pacers +9.5, 52.8%, **right** | under 231.5, 59.5%, **right** | 108-109 |
| Denver Nuggets at LA Clippers | Denver Nuggets, 78.2%, **right** | LA Clippers +10.5, 52.9%, **wrong** | over 229.5, 53.2%, **wrong** | 126-88 |

Over the ten games: moneyline 8 of 10 right, spread 5 of 10, total 5 of 10. The average miss was 12.6 points on margin and 15.1 on total. Forecast totals ran 5.0 points too high on average, and home margins 1.0 point too low. The biggest margin misses were Denver at Clippers and Portland at Brooklyn, both about 28 points. Ten games are far too few to judge the model.

The moneyline pick was the favorite in 9 of the 10 games (the exception was the Hornets, who won), and the spread pick was the underdog in 6 of 10.

Pacers at Lakers: the 9.5 and 10.5 spreads were equally close to 50 cents, and the tie rule took 9.5. The pick is the same, and right, at both.

## Next version

**Where it stands:** there is a candidate for the next version: the overtime change, faster shot-form ratings and season-by-season player settings together. It fits the test games better than nba-pure-v1, but there is no evidence that it is better than the overtime change alone. It is not in use anywhere.

**Why this is not settled:** these seasons were also used to choose nba-pure-v1, and eight ideas have been tried on them. The candidate needs new games to confirm it.

All tests use the same 3,960 games from 2022-23 to 2024-25 and compare with nba-pure-v1. Each idea was run once, alone, against bars fixed before its result. Joint log likelihood is per game and measures how well the whole margin-and-total forecast fits; higher is better. Ranges are 95% unless marked.

### First round

| Idea | Outcome | Joint log likelihood change (95% range) | Total error change, points (95% range) | Why |
| --- | --- | --- | --- | --- |
| Overtime out of pace and scores | **Passes, candidate only** | +0.0043 (+0.0017 to +0.0069) | -0.069 (-0.115 to -0.022) | Cleared every bar. Up in all three seasons, but only 2024-25 is clear of zero alone. |
| Moving home advantage | Not adopted | +0.0004 (-0.0004 to +0.0015) | -0.001 (-0.002 to -0.000) | Failed two bars: the gain is under the required 0.0005, and its range includes zero. |
| Margin and total linked | Not adopted | -0.0002 (-0.0011 to +0.0009) | +0.003 (-0.007 to +0.014) | Failed four bars: no gain, a range that includes zero, up in one season of three (two needed), and an 80% total range that held 82.02% of the closer-forecast games (82% allowed). |
| Play probability and minutes | Not adopted | -0.0001 (-0.0009 to +0.0006) | +0.001 (-0.005 to +0.007) | Failed two bars: no gain, and a range that includes zero. Its play or no-play forecasts for listed players did improve in all three seasons, but the game forecasts did not. |

- **What the overtime change does:** better totals, not a better model. Winner and margin show no measurable change.
- **Independent recheck of the overtime change:** the result was recomputed and no leak was found. Expect the gain to shrink on new games.
- **How much a few days or one season matter for it:** without its best 10 days the gain is still +0.0028 (+0.0003 to +0.0054). Without 2024-25 it is +0.0030, but that range just includes zero (-0.0002 to +0.0063). These two ranges were worked out for this page, not in the recheck.

### Second round

- **Returning minutes and garbage time:** switching each one off was the best setting in all three seasons, so the forecasts equal nba-pure-v1. Later checks confirmed that both settings were working, and that every step away from off fitted the earlier seasons worse.
- **Faster shot-form ratings:** a narrow pass. The gain is just over the required 0.0005, and most of it comes from 2024-25. Win-chance Brier, winners, margin error and total error show no clear change.
- **Player settings picked from earlier seasons only:** adopted as a fairer baseline, not a gain. It removes hindsight from nba-pure-v1's settings, and its total error is slightly worse. Its fixed test was "adopt unless worse by more than 0.002". It passed on the point estimate only: the 95% range (down to -0.00204) and the 99% range (down to -0.00255) both reach past that limit. All 12 picks that could vary sit on the edge of the tested grid in at least one value, so better settings may lie outside it.

| Idea | Outcome | Joint log likelihood change (95% range) | Total error change, points (95% range) | Why |
| --- | --- | --- | --- | --- |
| Returning minutes | Not adopted | 0 (forecasts equal v1) | 0 | "Off" chosen in all three seasons |
| Garbage time | Not adopted | 0 (forecasts equal v1) | 0 | "Off" chosen in all three seasons |
| Faster shot-form ratings | Narrow pass, candidate only | +0.00066 (+0.00024 to +0.00109) | -0.003 (-0.007 to +0.002) | Cleared every bar |
| Player settings from earlier seasons only | Adopted as a baseline, not a gain | -0.00051 (-0.00204 to +0.00097) | +0.029 (+0.003 to +0.056) | Not worse by more than 0.002 on the point estimate |

### The combined version

The combination of ideas 2 (overtime out of pace and scores), 7 (player settings from earlier seasons only) and 8 (faster shot-form ratings) passed its fixed rule against nba-pure-v1: joint log likelihood +0.0045 per game (95% range +0.0015 to +0.0076), with most of the gain from 2024-25 and no clear change in winner, margin, total or Brier. Nearly all of that gain comes from idea 2. The combination was not measurably better than idea 2 alone (+0.0002, -0.0014 to +0.0018) and was lower in two of three seasons, so it is a candidate only, and both need confirming on unread games.

**Independent recheck:** every figure and range was reproduced. Settings came only from earlier seasons, and no leak, line or price was found. The folds and idea 7's rating walks were not rerun.

| Measure | nba-pure-v1 | Combined | Difference (95% range) |
| --- | --- | --- | --- |
| Joint log likelihood | -7.61571 | -7.61116 | +0.00455 (+0.00148 to +0.00758) |
| Brier (win chance) | 0.21035 | 0.21021 | -0.00014 (-0.00038 to +0.00009) |
| Winner right | 66.19% | 66.11% | -0.08 pts (-0.43 to +0.28) |
| Margin error, points | 10.551 | 10.548 | -0.003 (-0.012 to +0.006) |
| Total error, points | 14.510 | 14.459 | -0.051 (-0.106 to +0.005) |

**Total error, compared directly:** idea 2 alone changes it by -0.069 points (-0.115 to -0.022), which is clear of zero. The combination changes it by -0.051 (-0.106 to +0.005), which is not. The 0.018-point gap between the two is not clear either (-0.010 to +0.047).

**Limits**

- **The gain over nba-pure-v1 is moderately to quite fragile.** 2024-25 supplies about 72% of it and is the only season clear of zero alone. Without that season the gain is +0.00194 (-0.0019 to +0.0058). Without its best 10 days it is +0.00277 (-0.0001 to +0.0056).
- **The pass does not show that the combination is better than idea 2.** The rule's second test asked only for a higher average, with no margin.
- **Idea 7's settings were not tuned for this use.** They were chosen on final scores but used on regulation scores here. That is not a leak.
- **Idea 7 corrects nothing on new games.** nba-pure-v1's own player settings were already picked before those games, so there idea 7 is just a different choice of settings.
- **The 95% ranges are too generous to the ideas.** They do not allow for all the ideas tried, or for these seasons having chosen nba-pure-v1. The only allowance on this page for the number of ideas is the wider 99% range, +0.00063 to +0.00858 for the combination against nba-pure-v1. That is not firm either: in the independent recheck it crosses zero with games grouped in 28-day blocks, and in one of two ways of splitting them into 14-day blocks.

### Proposed next step

Compare nba-pure-v1, idea 2 alone and the combination side by side on new games. This is a draft plan; nothing is built or running.

It would take several seasons. The table shows the chance of showing a gain of +0.0045 over nba-pure-v1, if the true gain is that large:

| Against nba-pure-v1 | New games needed (80% chance) | Rest of this season (about 800 games) | By the end of 2027-28 (about 2,100 games) |
| --- | --- | --- | --- |
| Idea 2 alone | about 2,700 | 34% | 70% |
| Combination | about 3,600 | 26% | 57% |

The true gain is likely smaller, which would lower these chances. No realistic number of games can separate idea 2 from the combination: it would take 550,000 or more.
