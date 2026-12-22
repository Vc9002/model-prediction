# Forward test of the next pure model: plan

Written 2026-12-22. **Approved by the person 2026-12-22:** idea 2 − v1 is the primary comparison, one read after the 2027-28 playoffs, and the "no errors from 12-04 on" rule is lifted only for this test's own games and only at that read. Research only. Nothing is scheduled.

**Short answer.** Over several seasons the test can show whether a candidate beats v1. It cannot separate idea 2 from the combination. This season alone settles neither.

## 1. Models

Three models forecast the same games from the same data, with no line or price in any: **v1** as frozen 2026-12-22 (manifest `0e6fe582efaa`, 55 files); **idea 2** (v1 with ratings learning from regulation scores, overtime out of pace); and the **combination** (ideas 2 + 8, faster shot-form ratings, + 7, player settings from earlier seasons).

## 2. What is frozen first

- **Fit on seasons through 2024-25, as v1 was**, so a difference comes from the idea and not from extra fitting data.
- **Filter settings are v1's.** The only new fit is each candidate's forecast shape for target 2025-26, made as `fit.freeze` made v1's. It is one fixed-rule fit, not a new idea trial.
- **Ideas 7 and 8 settings stop at 2024-25.** Each takes what its own rule gives for 2025-26 and holds it from then on.
- **2025-26 and later games enter only as history**, as in v1: ratings and player rows learn from their box scores. Nothing is chosen or refit on them.
- **Before freezing**, reproduce each candidate's saved 2024-25 fold rows exactly, then hash code, settings, shapes and past rows.

**Idea 7 changes meaning going forward.** From 2025-26, v1 already uses player-rating settings picked before 2025-11-03, ahead of every test game. There is no hindsight left to correct. In this test, idea 7 is only a different pick of those settings.

**Never counted as test games:**

- Through 2024-25: used to choose and fit.
- 2025-10 to 2025-11-02: in view when v1's player-rating settings were picked.
- 2025-11-03 to 2026-12-02: already read (1,228 games of 2025-26 and 322 of 2026-27, scored in v1's one read).
- The ten games of 2026-12-21: forecast and graded for v1.
- From 12-03 until the first sealed forecast: no candidate forecast existed before them.

## 3. Saving each day's forecasts

- **Morning pass** (about 10:00 ET, clear of the 00:30 memory squeeze): build history and player rows for all three.
- **Tip passes** (every 10 minutes around games): for each game 5 to 60 minutes from tip with no saved forecast, build the row as at tip−60 and forecast all three in one process.
- **Saved once, never overwritten:** rows, forecasts, joint distributions, report publish and fetch times, notes and SHA256 hashes.
- **Proof of time:** `slate.py` can rebuild "as of tip−60" afterwards, so a file alone proves nothing. Each pass adds its hash to a chained log, which shows order and later edits, but on a local clock. A commit and push before tip would be an outside witness; the commit tool refuses this project today. The nightly sync only bounds the time to that night. Results must say which was in force.
- **Missing data:** with no injury report, box score or linescore, use the code's existing fallback, flag it, and give all three the same input. Idea 2 adds the linescore dependency.
- **Failures:** score only games all three forecast before tip. Never backfill. Report counts and reasons for flags and exclusions.
- **Past rows change** (hash mismatch): stop and tell the person. Never bypass.

## 4. Measures, comparisons and the read

**Primary measure:** mean joint log likelihood of (margin, total). Also reported: total error, margin error, Brier and winner rate, with v1's day-block bootstrap intervals.

**Order, approved 2026-12-22** (the person's choice: the combination is the candidate on record, so making idea 2 the main comparison is a new design choice, made after the older-season results were seen):

1. **Idea 2 − v1, primary.** Passes if the 95% interval is above zero.
2. Combination − v1, secondary.
3. Combination − idea 2, reported only.

**Games needed** (80% power, two-sided 5%; per-game spreads allow for same-day clustering, 3,960 games 2022-23 to 2024-25). Power columns use the same gains.

| Comparison | Spread | Gain | Games needed | Power at 800 | at 2,100 | at 3,400 |
|---|---|---|---|---|---|---|
| Idea 2 − v1 | 0.083 | +0.0045 | about 2,700 | 34% | 70% | 89% |
| Combination − v1 | 0.096 | +0.0045 | about 3,600 | 26% | 57% | 78% |
| Combination − idea 2 | 0.053–0.056 | +0.0002 | 550,000–610,000 | — | — | — |

800 games is the rest of this season from early January, playoffs included (estimated from last season's dates); 2,100 is through 2027-28 and 3,400 through 2028-29.

**This season** can only catch serious harm (95% interval about ±0.006) and show that the live pipeline works. Total error does not help: idea 2's −0.069 points needs about 3,700 games. The gains come from games used to pick the ideas, so they are probably too high; at half the gain, 2,100 games give only about 20% power.

**One fixed read: after the 2027-28 playoffs**, whatever the count. If comparison 1 does not pass, the result is "not shown" and v1 stays. Waiting until after 2028-29 for more power must be chosen now, not at the read.

**Choosing between candidates** is fixed now: take idea 2, the simpler one, if it passes. Prefer the combination only if comparison 3 is above zero at 95%. If only the combination passes, report that and leave the choice to the person.

**Sealed until the read.** Only counts of games forecast and excluded; no errors or daily grading (`grade_slate.py` is not used, as it prints results). The person lifted the "no errors from 12-04 on" rule only for these games and only at that read (2026-12-22). The overlap with the study that rule protects is not settled.

## 5. Build, daily running and cost

**To build** (new files only):

1. Freeze script for the two candidates, with the reproduction check.
2. Candidate row builders for seasons after 2024-25, where the v2 code stops today. A new season must roll over without choosing any setting.
3. Forward runner with the chained log. v1's `forecast_slate.py` needs each day's rows added to a manifest by hand, so it cannot run unattended.
4. Sealed read script that refuses to run early.
5. Tests, an independent review and one dry run on a real slate, kept out of the test.

**Daily:** the two kinds of pass above, after result and box-score ingestion, at low priority. They must never block the daily forecast run. No task is scheduled without the person's approval.

**Cost.** Measured: a three-season reproduction walk took 215 s at 1.46 GB peak; the combined research run took 613 s. A daily pass is **not measured**: time three player-row builds and a tip pass in the dry run. Plan on one thread and under 2 GB, and do not schedule unless a tip pass finishes within 10 minutes.
