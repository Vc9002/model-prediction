# NFL next models: audit and plan (2026-12-18)

Operator ask (2026-12-18): "also start working on next models for nfl". Research only. Nothing under
`config/models/`, `config/production.yaml` or the champions changes; nothing is registered or promoted.
Goal per the 2026-11-28 directive: predict results more accurately (Brier, log loss, calibration,
winner-correct, margin and total MAE). Not "beat the market". The line is a legitimate input.

This file was written and committed **before** any candidate below was scored.

## 1. Audit (read-only)

### What serves now (`config/production.yaml` champions)

| Market | Champion | Served form |
|---|---|---|
| Moneyline | `nfl-moneyline-line-lr-v5` | Line only: logistic regression on `home_favouritism_points` (one coefficient, 0.1446; intercept -0.045). |
| Spread | `nfl-spread-structural-v7.2` | v7 engine (80% line, 20% structural, Normal margin sd 13.8) then `sigmoid(0.378 * logit(p))`, clamp 0.35-0.65. Slope fitted on the validation window by operator exception. |
| Total | `nfl-total-structural-v7.1` | v7 total engine then `sigmoid(0.522 * logit(p))`, clamp 0.35-0.65. Fitted on `p_over_b` (recorded game weather). |

All three serve a line-anchored quantity. No NFL challengers are routed in `challengers:`; Flat-only
side models: `nfl-moneyline-margin-v1` (v7 engine win probability), `nfl-elo-trend-lr-v4` (former ML
champion, rollback). Rollback artifacts v5-v8 (spread), v5-v7 (total) remain on disk.

### 2026 ledger record (settled Flat + Main rows, `ledgers.db`, read-only, Brier of the served probability of the side logged)

| Model | Market | n settled | Brier | Window |
|---|---|---|---|---|
| `nfl-elo-trend-lr-v4` | ML | 168 | 0.2151 | 10-04 to 12-03 |
| `nfl-moneyline-line-lr-v5` | ML | 30 | 0.2055 | 12-06 on |
| `nfl-moneyline-margin-v1` | ML | 61 | 0.2004 | 11-15 on |
| `nfl-spread-structural-v7.2` | spread | 47 | 0.2503 | 11-24 on |
| `nfl-total-structural-v7.1` | total | 49 | 0.2572 | 11-24 on |

Correction (2026-12-18, reviewer): the counts are ledger rows, Flat and Main together, so a game a
model logged on both tiers counts twice (the v7.2 spread has 3 Main rows since 12-10). E3 collapses them
to one row per model and game. The windows differ, so these rows are not comparable with each other; the ledger keeps many unsettled
re-priced rows per game (411 Flat rows against 47 settled for v7.2). Spread and total sit at the
coin-flip Brier (0.25) as every replay has shown. Profit is not reported here (directive).

### Season status

As of 2026-12-18 the game store holds 209 unique completed 2026 games (deduplicated by event id;
the raw file has 222 lines). Of 272 regular-season games about 63 remain, plus 13 playoff games
(season ends with the Super Bowl in February 2027): **about 75 games**. That is a sanity check, not a
test. The per-game log-loss difference SD depends on the pair: about 0.026 for two near-identical line
models (E1), about 0.10 for structurally different models (implied by the 12-03 study's 0.0058
detectable effect on 2,132 games). With 75 games that detects differences above roughly 0.006 to 0.023.
Forward evidence that decides anything needs the 2027 season.

### Data available point in time

- nflverse schedule 2015-2026 (`outputs/nfl_research/v9_study/schedule_2015_2026.parquet`): closing
  spread, total and moneylines (no capture time: they support a kickoff decision only, later than
  serving), roof, rest, divisional flag, starting QB ids (**actual starters: retrospective**).
- nflverse team and QB game stats 2015-2026 (same folder).
- Game store `data/processed/nfl/games.jsonl`, efficiency snapshots 2021-2026, openers about 826
  games from 2023-10 (`research/nfl_openers`).
- Pre-kickoff Open-Meteo forecast weather: **only from 2026-11-11** (runtime `weather/`).
- Depth chart / injury rows with timestamps: 2026 only.

### Holdout status by market (what is still unread)

| Market | Unread historical data | Consequence |
|---|---|---|
| Moneyline | None. The 12-03 study scored line-only candidates on 2019-2026. | Any replay gain is design-search evidence; only forward games after this commit are clean. |
| Spread / total | 2025-2026 never read by the v9 scripts, but v7, v7.1, v7.2 fits read 2021-2026. | Not clean for any line-anchored design. Forward games only. |

This session's orientation printed five 2026 week-12/13 schedule rows (scores and lines) while
checking columns. No candidate was scored on them.

### Dead ends (do not re-run)

From `docs/research/nfl_v9_study_2026-12-06.md`, the 12-03 moneyline study and `outputs/nfl/nfl_v7_replay.md`:
- Structural margin (Elo, Joint Ridge, QB EPA, travel, rest, luck) blended into the line: fitted weight
  about zero in every season; spread MAE +0.004 against the line.
- Joint Ridge margin over Elo: fails (CI includes zero, 5 of 8 seasons).
- Structural ML inputs over the line (`nfl-moneyline-margin-v1` vs line-only): adds nothing measurable.
- Refit Elo-trend ML: weak (below the detectable effect).
- v8 unconditional empirical margin PMF with push mass: not promotable.
- Residual flags found by looking at residuals (Denver home totals, week 18, dome totals): design-informed,
  not testable on unread data.
- Wind-under on totals: unproven, conditioned on observed wind (leak).

## 2. Ranked candidates

| Rank | Id | Idea | Why now | Feasible today |
|---|---|---|---|---|
| 1 | E1 | **Moneyline from spread and total together.** The margin's spread grows with the total, so the same spread means a different win probability in a 37-point game than in a 52-point game. Heteroscedastic margin model: mean from the spread, scale from the total. | Untried (the 12-03 study used the spread only). Directly changes the served ML probability. Needs only lines. | Yes, nflverse 2015-2024. |
| 2 | E0 | **Per-game replay archive of v7.2 / v7.1 for 2021-2024**, served transforms applied from the artifacts, no calibrator writes, 2025-2026 never priced. | The v9 study's stated blocker: no paired per-game baseline. Every spread/total candidate needs it. | Yes (subagent run in parallel). |
| 3 | E2 | **Cover and over probability from the same heteroscedastic discrete margin/total model** (push mass at integer lines, scale from the other line). Served spread/total quantity. | Uses E1 machinery; paired against E0 rows. | After E0 and E1. |
| 4 | E3 | **Forward paired scorer from the ledger**: one row per game (last pre-kickoff Flat row per model), all NFL models and the line-only reference scored on the same games, games from 2026-12-19 on. | Creates the only clean evidence there is. Cheap. | Yes; reads ledger read-only. |
| 5 | E4 | **Forecast weather for totals** (Open-Meteo pre-kickoff forecast, retractable roofs treated as indoor, as live does). | Only honest way to test wind/cold. | Accumulate only. Read once at 250 outdoor games with a forecast captured at least 1 h before kickoff (about mid-2027 season). |
| 6 | E5 | **QB starter change known at decision time** (dated depth chart / injury report vs last game's QB). | Largest single NFL line mover; probably already in the line. | 2026 data only; accumulate. |

Not on the list: anything whose gain is structural-over-line (rejected above).

## 3. Experiment E1 (fixed before scoring)

**Data.** `schedule_2015_2026.parquet`, filtered to `season <= 2024` at load (2025-2026 never loaded).
Games with a closing spread, total, both moneylines and both scores (a game missing either moneyline
is dropped, because the moneylines fix the home line's sign); ties excluded (no two-way winner). Regular season
and playoffs. Home line sign checked against the schedule's own moneylines (favourite has the higher
moneyline price as implied probability), not against outcomes.

**Decision time.** Closing line = kickoff. Stated as the upper bound of what a served line-based ML sees.

**Fit.** Season-forward: the model scoring season S is fit on seasons 2015..S-1 only. Scored seasons
2017-2024 (8 seasons). One fixed specification, no grid.

**Candidates.**

| Id | Model |
|---|---|
| BASE (`L_FIT`, the v5 form) | Logistic regression of home win on the home spread (points the home team is favoured by). |
| N0 (reference) | Normal margin, mean `a + b*spread`, constant sd, both fitted on prior-season margins; `P(win) = P(margin > 0)` with ties removed by conditioning on `margin != 0` using a continuity band of ±0.5. |
| C1 | As N0 but `log sd = c + d*log(total_line)` (heteroscedastic Normal, MLE on prior-season margins). |
| C2 | Logistic regression on `spread` and `spread * log(total_line / 44)` (the total enters only as a scale on the spread). |

**Metrics.** Log loss, Brier, winner-correct, calibration slope and intercept, per season and pooled.
Paired differences candidate minus BASE on identical games; bootstrap resampling whole (season, week)
blocks, 5,000 draws, seed 261218, 95% percentile interval; two-sided p from the bootstrap SE; Holm over
C1 and C2.

**Pass rule (a candidate is SUPPORTED ON REPLAY only if all hold).**
1. Pooled log-loss difference vs BASE below zero, interval excludes zero, Holm p < 0.05.
2. Pooled Brier difference below zero.
3. Lower log loss than BASE in at least 6 of the 8 seasons.
4. Calibration slope between 0.8 and 1.2.
REJECTED if the pooled log-loss difference is zero or above; INCONCLUSIVE otherwise. N0 decides
nothing; it separates "Normal margin form" from "total-dependent scale".

**Because no moneyline window is unread,** SUPPORTED means "worth a Flat-only forward log", never a
promotion. A SUPPORTED E1 would become a research artifact under `config/models/research/`
(proposed id `nfl-moneyline-line-total-v6`), Flat-only, scored by E3 on games after this commit, and
read at a pre-set 250 forward games (2027 season). Registration and Flat logging need the operator's
go-ahead.

## 4. What becomes the next registered version

Only a candidate that passes its replay rule **and** its forward read (E3, pre-set count, same pass
rule as written in section 6, against the serving champion on identical games) is proposed for promotion, through
`model_promotion promote` with the operator's approval. Until then nothing is registered.

## 5. Results (2026-12-18, appended after scoring)

**E1: negative (INCONCLUSIVE under the rule; C2 REJECTED).** `outputs/nfl_research/next_models_261218/e1_ml_line_total.md`.
2,201 games 2017-2024, seasons 2015-2024 loaded only. Against BASE (line-only logistic, log loss 0.6070):
C1 (heteroscedastic Normal) -0.0004 [-0.0016, +0.0008], Holm p 0.52, 5 of 8 seasons; N0 (homoscedastic
Normal, reference) -0.0003; C2 (logistic with spread x log total) +0.0017 [+0.0006, +0.0032], 2 of 8.
The fitted elasticity of margin sd with the total is about zero (-0.5 to +0.01 across fits, recent
seasons -0.01 to -0.06): given the spread, the total does not widen the margin. The C1 interval rules
out a log-loss gain larger than 0.0016. Only margin sd against the total was tested, not a total-side
scale from the spread; E2 stays low priority anyway, because a scale change barely moves a probability
priced at the line.

**E0: archive built.** `e0_v7x_replay_2021_2024.{parquet,csv,md}`, 1,139 games, 0 failures, 2025-2026
never priced; per-season Brier reproduces `outputs/nfl/nfl_v7_replay.json` to 1e-9. Served transforms
read from the artifacts (clamp first, slope last, as `nfl_spread_v7.py:287` / `nfl_total_v7.py:263`).

**E0b: served forms against a constant 50% (design-informed: v7.x were fitted on these seasons).**
`e0b_served_vs_coinflip.md`. Log-loss difference vs 50%: v7.2 spread -0.0008 [-0.0020, +0.0004], 2 of 4
seasons; v7.1 total without weather +0.0010 [-0.0017, +0.0037] (worse than 50%), with recorded weather
(leak) -0.0005. In-sample, neither served probability is distinguishable from a coin flip; the total's
only apparent signal comes from observed weather that live does not have.

**E3: scorer built** (`e3_forward_scorer.{md,json}`); forward window opens 2026-12-19. Reworked the
same day after an independent review; the rule it encodes is section 6. Correction to the first
version of this paragraph: the moneyline does have a line-only reference in the ledger, the served
`nfl-moneyline-line-lr-v5`, so the moneyline pairs are v5 against `nfl-moneyline-margin-v1` (and any
later Flat moneyline model). Spread and total each have one logging model since 12-10 (v7.2, v7.1), so
there is **no model pair** for them; E3 pairs each with a declared constant 50% reference on the same
line (`reference:coin-flip-50`, as E0b did in replay) and says so in its output. The first version's
end-of-season "sanity check" outcome look is withdrawn: until a pair reaches its read count, E3 prints
counts only.

**Next:** E4 forecast-weather accumulation check (confirm the runtime capture covers every outdoor NFL
game at least 1 h before kickoff); E5 dated QB-change logging. No candidate qualifies for registration.

**E4: capture coverage confirmed, no fix needed** (`scripts/nfl_research/next_models_261218/e4_weather_coverage.py`,
`e4_weather_coverage.{md,json}`). 73 games from 2026-11-12 (capture live) to 2026-12-18: all 45 outdoor games
have an `open_meteo:forecast` row containing the kickoff hour captured at least 1 h before kickoff (latest
qualifying capture 1.02 to 5.25 h before, median 2.2 h); 28 not expected (indoor or retractable as live
treats them, and the 11-22 Mexico City game, a neutral site the game store does not flag; the script checks
ESPN's summary for each apparent miss). The 1.02 h minimum comes from the hourly :02 daily run before a 13:00
ET kickoff; the margin is thin but the rule holds. Capture runs from the daily for the forecast date only,
so it keeps working for Saturday, holiday and playoff games. 250 outdoor games is still about mid-2027.

**E5: QB-change log started** (`scripts/nfl_research/next_models_261218/e5_qb_change_log.py`,
`e5_qb_change_log.{csv,md}`). No new capture was needed: the daily already archives the nflverse depth chart
hourly inside `data/processed/nfl/efficiency_snapshots/` (since 2026-10-27, about 2.5 GB, no pruning) and ESPN
injury reports in `data/availability/nfl/espn_injury_snapshots/`, each with its capture time. For each team in
each game, at kickoff - 24 h and kickoff - 1 h, the log takes the latest snapshot captured at or before that time
and records projected QB1 (depth-chart rows with `dt` at or before it), last game's starter (most attempts in
the team's previous game in that snapshot's stats), both players' injury status, and a `qb_change` flag. No
outcome or line is read. First build: 836 rows, 408 usable (428 are games before the first snapshot); 39
team-horizon rows flag a change. Caveat seen in the data: the depth chart lags injuries (several projected
QB1s are listed Out on the injury report at decision time, e.g. SEA 11-15, ARI 11-29, NO 12-13), so a
read must combine the two sources rather than trust depth-chart QB1 alone. Re-run the script any time; it
rebuilds from the archives. No read rule is set; that comes before any use with outcomes.

## 6. E3 forward-read rule (fixed 2026-12-18, before any forward outcome; encoded in `e3_forward_scorer.py`)

**Population.** Games with kickoff at or after 2026-12-19 05:00 UTC (00:00 ET). Per model and game, the
latest ledger row of any status created at or before kickoff (Flat and Main collapsed; a row re-priced
after kickoff falls back to the model's last pre-kickoff row). Each run merges these prediction rows into
`outputs/nfl_research/next_models_261218/e3_prediction_rows.csv` (a fixed path, whatever `--out` says), so
the read does not depend on the ledger keeping retired rows. The opt-in task `ModelPrediction-NflE3Snapshot`
(`scripts/register_nfl_e3_snapshot_task.ps1`, daily 06:30, after the 06:00 settle) runs the counts-only
mode to keep that file current; it never passes `--read`. Outcomes come
from final scores in the game store, never from the ledger result column (on 2026-12-18 the score grading
agreed with all 574 settled win/loss ledger rows). Probabilities are oriented to home win, home cover or
over. Two models are paired on a game only when both priced the same home-oriented line. Pushes and ties
are counted and excluded; games without a final score are counted as not yet graded.

**Family (decided by the lead 2026-12-18, before any forward outcome).** Exactly three pairs, the Holm
family: moneyline `nfl-moneyline-line-lr-v5` vs `nfl-moneyline-margin-v1`; spread
`nfl-spread-structural-v7.2` vs `reference:coin-flip-50`; total `nfl-total-structural-v7.1` vs
`reference:coin-flip-50`. The coin reference takes the served model's own line for each game. Other
pairs (a later Flat model) appear in the counts as "not in family" and are never read by this rule.
The family names exact model ids and is frozen. If margin-v1, spread v7.2 or total v7.1 stops logging
before its pair reaches 250 (for example a 2027 retrain under a new id), the family is not silently
changed and no pair is dropped: the read stays refused until the operator or the lead explicitly amends
the family, and the amendment is recorded in this section, with its date and reason, before any read.

**Trigger.** One read of the whole family, by a manual run with `--read`, refused until all three pairs
have at least 250 graded paired games. Each pair is scored on its first 250 graded paired games in kickoff
order; games beyond 250 at read time are ignored, so the read moment cannot choose the sample. Earlier
runs print counts only. The read is written to the fixed `outputs/nfl_research/next_models_261218/e3_reads.json`
(created exclusively, never overwritten); while it exists any further `--read` is refused, whatever
`--out` says. Every later report (the daily counts-only run included) reprints the recorded read from
that file, so rewriting the reports never drops the verdicts. There is no end-of-season outcome look.

**Statistics.** Per-game log-loss difference A minus B (A is the first id in sorted order). 95%
percentile interval from a block bootstrap over NFL weeks (week = the Tuesday-to-Monday ET slate),
5,000 draws, generator seeded with (261218, pair index in the family order above), ratio-of-sums mean per draw; two-sided bootstrap p (twice the smaller tail
share, floored at 1/5000); Holm correction over the three family pairs. Brier difference. Calibration
slope of each model (logistic fit of the outcome on logit p; a constant reference has none).

**Verdict.** A BETTER only if all hold: interval upper bound below zero, Holm p below 0.05, Brier
difference below zero, log-loss difference below zero in both chronological halves, and A's calibration
slope between 0.8 and 1.2. B BETTER is the mirror image (B's slope checked when B has one). Anything else
is INCONCLUSIVE. The halves condition replaces E1's "6 of 8 seasons", which cannot apply to 250 games in
one or two seasons.

**What a verdict means.** For a candidate that also passed its replay rule, A BETTER against the serving
champion is the forward evidence section 4 asks for; a promotion still needs the operator. For spread and
total, a verdict only says whether the served probability beats a coin flip on its own line.
