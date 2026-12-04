# Pin: NCAAF-7 (pace x points-per-drive total) and NCAAF-8 (starter and weather ceiling)

Written 2026-12-04, committed before any outcome is joined by this study. Research only. Prediction accuracy only.
A line is used for one thing: the point at which an over probability is scored.

## Data (read only, absolute paths on E:)

- `E:/MP/data/research/ncaaf_lab_261127/inputs/`: `v5_replay_rows.jsonl` (outcomes), `v71_walk.jsonl` and
  `v71_walk_holdout.jsonl` (v7.1 point-in-time ratings), `history_snapshot.jsonl` (team names, neutral, class).
- `E:/MP/data/research/ncaaf_lab_261127/baseline/baseline_predictions.parquet` (`v71_tot`, `v71_mu`,
  `v71_total_sd`, `v71_p_over`, `v5_tot`, `v5_mu`, `v52_p_over`, `close_total`).
- `E:/MP/data/research/ncaaf_inv_261127/qb_team_game.jsonl` (top passer per team game, 2016 on).
- `E:/MP/data/research/ncaaf_v6/weather_open_meteo/archive/` (Open-Meteo archive, a reanalysis, not station logs).

Every row is kept only if its season is 2025 or earlier and its kickoff is before 2026-08-01Z. No 2026 or 2027
game is used anywhere, so sealed tests A7 and A8 are untouched. No network call is made.

## Already seen (nothing here is a clean test)

- V7 head fit window: phase-1 train, to 2022-09-17.
- Validation (2022-09-18 to 2024-09-07): V7 was screened there, total MAE gain 0.027 [-0.010, 0.066], n 1,763;
  not shortlisted.
- Holdout (2024-09-08 to 2026-01-20): read for other candidates and for v7.1 against v5.2 (total MAE 12.806 against
  12.923, seen). V7's own mean total gain there is not recorded in any output found; `accuracy.py proxy` computed
  its per-row differences on this window and stored only their SD (0.767) and design effects. The shortlist and the
  rule files of structural, model_261128, challenger, cmp and daily show no other V7 total read on it; the
  line-correction study used a pace-by-ppd-minus-line feature there against a different target.
- 2026 through 11-21: V7 gain +0.115 [0.040, 0.186], n 764 (cited, not recomputed).
- v7.1 grid selection ran through 2024-11-14; its prior gammas use 2016-2021 finals; CFBD inputs are current-revised.
- Earlier QB and weather bound tests (2026-11-15) asked a different question (what the closing line lacked).

## NCAAF-7

**Version under test (exact).** `a_total:V7` as frozen on 2026-11-27
(`outputs/ncaaf/challenger_261127/candidate_spec.json`, `total.head`; equal to `frozen_heads.json`). With
`plays = home_e.plays + away_e.plays` from the v7.1 walk row, columns
`[home_e.ppd * plays, away_e.ppd * plays, (home_e.ppd + away_e.ppd) * plays]`;
`adj = icpt + beta . (x - mean) / sd`; total = v7.1 total + adj. Fit: ridge, alpha 1, target actual total minus v7.1
total, on the train window. P(over | line) = `Phi(Phi^-1(v7.1 P(over)) + adj / v7.1 total SD)`.

**Comparators on identical games.** v7.1 (frozen artifact). v5.2 as the serving-engine replay: point total is
v5's `v5_tot`; only P(over) is shrunk (`v52_p_over`).

**Step 0, reproduction gate.** The frozen head on validation must give gain 0.026585 (within 1e-6) on n 1,763, and
v7.1 totals rebuilt from the walk rows must equal `v71_tot` (within 1e-9). A failure stops the study until fixed.

**Primary.** Frozen head, unchanged, on the holdout window (games with v7.1 and v5 predictions).

**Secondaries (do not gate).**
- S1: frozen v7.1 base; head refit per season on all earlier seasons; scored on games dated after 2022-11-11
  (seasons 2022 to 2025).
- S2: everything refit per season on earlier seasons (v7.1 stage 2, total bucket SDs, head), test seasons 2019 to
  2025. v5.2 stays the replay (in-sample before 2022-11-11).
- Frozen head on validation (the reproduction numbers).

**Metrics.** Total MAE, RMSE, bias (mean prediction minus actual), over Brier and log loss at the ESPN closing total
(pushes dropped, probabilities clipped to [1e-6, 1-1e-6]), against a constant 50% as a reference. Gain = comparator
minus candidate (positive is better).

**Diagnostics on the holdout (never selectable).** Splits: season; FBS-FBS against FCS-involved; |v7.1 margin| at
least 17 against below 17. Controls fit like the head on the train window: intercept only; v7.1 margin only; the
sum column only; the home-minus-away column only. For each: gain over v7.1, and V7 minus control.

**Support rule.** SUPPORTED only if all three hold on the primary: (1) total MAE gain against v7.1 has a 95% interval
lower bound above 0; (2) over Brier at the line is not worse than v7.1 (gain >= 0); (3) total MAE is not worse than
v5.2 (gain >= 0). If the gain is positive but (1) fails: NOT SUPPORTED (inconclusive).
**If supported,** the version frozen as the 2027 research definition is the 11-27 head exactly as above (a refit
through 2025 would be a different version with no 2026 read). Nothing is registered, promoted or wired.

## NCAAF-8 (leaks by design; never servable)

**Bases.** v7.1 (`v71_mu`, `v71_tot`) and the v5.2 replay (`v5_mu`, `v5_tot`). Targets: margin and total.

**Residual model.** Ridge, alpha 1, columns standardised on the fit rows, target actual minus base.
Reference columns: the base prediction itself (so level and slope repair is not credited to the leak).
Leaky columns: reference plus the source's features. Gain = MAE(reference) - MAE(leaky). Raw base MAE, and RMSE
gains, are reported too.

**Primary window.** Walk-forward by season, test seasons 2023 to 2025 (both bases past their coefficient fits), fit
rows from 2017 to the season before. Secondary: test seasons 2019 to 2025 (bases partly in-sample).

**Absolute cap.** The same two heads fit in sample on the 2023-2025 test games. A placebo with the leaky feature rows
shuffled within season (200 repeats, seed 261204) shows the optimism; gain, placebo mean and placebo 97.5th
percentile are reported.

**Quarterback.** Cohort: games where both teams have a top passer. From the target game only the identity of the
passer with the most attempts is used (this also absorbs in-game injuries and benchings). All other state comes
from games with a strictly earlier kickoff. Reference QB = the team's season-to-date leader in top-passer attempts,
or with no earlier game that season the previous season's leader. shr(yds, att) = (yds + 150 m) / (att + 150), m =
league yards per attempt of top-passer rows of earlier seasons (7.5 for 2016).
Per side: backup (not the season-to-date leader); changed (not the previous game's top passer this season);
off-season new (first game of the season and not the previous leader); never seen (no earlier top-passer game at
any team); log(1 + earlier attempts); shr(starter) - m; shr(starter) - shr(reference), 0 without a reference.
Margin uses home minus away, total uses home plus away.
- Q1: those seven (what a perfect pregame starter announcement plus past statistics could give).
- Q2: Q1 plus hindsight quality difference: shr of the starter minus shr of the reference using their top-passer
  games for that team in the whole target season except this one (includes later games); 0 when they are the same.

**Weather.** Games the earlier weather script calls eligible (FBS home, outdoor, not neutral, coordinates), with all
three hours present; 3-hour means of wind (mph), precipitation (inch, summed rows averaged as in that script) and
cold max(0, 40 F - temp). Total columns: wind, max(0, wind - 10), precip, precip above 0.01, cold. Margin columns:
wind, precip, cold, and each times base margin / 10. Heads are fit and scored on eligible games; the all-games gain
is that gain times the eligible share (other games unchanged).

**Also reported (descriptive).** Excess MAE of affected games (any side backup, changed or off-season new; wind 15
mph or more; precipitation above 0.01) over the rest, and share x excess: the gain if all excess vanished
(confounded, a rough generous bound).

**Uncertainty (both items).** Bootstrap by calendar week (ISO week of the Eastern date) over paired per-game
differences, 10,000 resamples, seed 261204, 95% percentile intervals. Intervals condition on the fitted heads. No
multiplicity correction; many secondary numbers.

**Smallest useful gain: 0.10 points of MAE over all games** (my choice, about the V7 gain being chased).
Rule, per source and target, base v7.1, walk-forward primary window:
- NOT WORTH BUILDING: the 95% upper bound of the all-games gain is below 0.10 for the most generous tier
  (Q2; weather).
- WORTH CONSIDERING: the capturable tier (Q1; weather) has gain >= 0.10 with lower bound above 0.
- Otherwise UNDETERMINED (if only Q2 passes, say that a starter capture alone is not shown to deliver it).
A ceiling here is a ceiling for these feature encodings and this linear head, not a mathematical one. A
point-in-time capture (announced starter, forecast weather) can only recover part of it.

## Addendum 1 (written after the pinned results of commit 050048ae; changes no pinned verdict)

**Erratum to "Already seen".** The line saying V7's holdout total gain was not recorded in any output is wrong.
`challenger_261127` window W1 is the phase-1 holdout (2024-09-08 to 2026-01-20), its candidate total is v7.1 plus
this head, and `read_log.jsonl` shows W1 read on 2026-11-27T22:09:37Z. The NCAAF-7 primary is therefore a second
look at that window, not a first one. (The result file was not opened by this study.)

**Post-result sensitivity for NCAAF-8 quarterback (exploratory).** The top passer by attempts also absorbs in-game
injuries and benchings, which no pregame capture could know.
- (a) The pinned Q1 walk-forward margin and total gains, split into games with a pinned switch flag (either side
  backup, changed or off-season new) and the rest.
- (b) First-passer starter. From the stored ESPN summaries `E:/MP/data/research/ncaaf_v7/raw/<season>/`, seasons
  2016 to 2025 only (the 2026 folder is never listed or opened): for each team, the passer of the first play in
  drive order, offence = that team, whose type text contains Pass, Sack or Interception and whose text (leading
  bracketed tags removed) begins with the display name of an athlete in that team's box passing list. The target
  game's identity is replaced by this passer; all history stays as pinned (top-passer rows of earlier games).
- Cohort for (b): games where both teams resolve a first passer and have a top-passer row. Q1 by most attempts and
  Q1 by first passer are fitted and scored on those identical games, same heads, same windows, bases v7.1 and v5.2.
  Reported: resolution coverage, agreement of the two identities, gains and intervals, and their paired difference.
- Reading: a first-passer gain below 0.10, or with a lower bound at or below 0, means the capturable share of the
  pinned margin ceiling is not shown. Name matching errors push the first-passer figure toward zero.
