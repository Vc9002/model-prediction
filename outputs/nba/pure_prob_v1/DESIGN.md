# nba-pure-v1: design

One NBA model that works out its own win, spread and total chances. No line, price or market number is
used to build, train, tune, calibrate or pick with it. Research only: nothing is registered, promoted,
served or bought.

Operator request, 2026-12-21: "recreate a model that uses pure probabilities", "stop this anchor".

## Hard rules

1. **Allowed inputs**: past final scores, player box scores, official injury reports published at least
   60 minutes before tip, schedule (rest, back-to-back, 3 in 4), venue (home, neutral, altitude), season
   phase. Inputs are an allow-list in code. Anything not listed raises.
2. **Banned everywhere**, including tuning and calibration: spreads, totals lines, moneylines, prices,
   closes, consensus blocks, anything trained on them (O2, `past_*`, `L_*`, `book_*`, `x_*`, the
   `unified_deep_ref_cache.pkl` gaps, `nba-player-v10.json` `g1`), and cover/over labels.
   Fitting on cover or over results teaches "shrink to the line", which is the anchor again.
3. The line appears in one place: the last step evaluates the finished score distribution at the line to
   give P(cover) and P(over). Nothing is fitted or adjusted after that.
4. Do not reuse the fitted shape of `overhaul_261221` (`fit_shape.py` centres each game on its closing
   line) or its `own_extra_sd`. The pure maths in its `joint.py` may be imported.
5. Point in time: decision is 60 minutes before tip. Ratings use games of earlier days only.
   The `oracle` variant uses who actually played: never use it for a forecast.

## Model

- **Player strength**: `features/nba_player_ratings.py` (`walk`, `game_features`). `avail` variant where
  the injury index covers the date (from 2021-10), else `exavail`. Its settings were picked on score
  error (`player_fit.py cv`), not lines. Its box prior and play-chance table were fitted on all games
  before 2025-11-03, so for the choose seasons refit them on earlier seasons only, or measure and report
  how much that matters.
- **Team form**: score-only filter as in `overhaul_261221/ratings.py` with `use_lines=False`, retuned
  here on score likelihood. Margin and total each get a centre AND a forecast variance per game.
- **Centres**: three candidates, fixed in advance
  - C1: team filter with player strength as an input (the earlier O1 idea, rebuilt on clean inputs)
  - C2: possessions x efficiency: expected home and away points from pace, player strength, rest, venue
  - C3: weighted average of C1 and C2, weight learned on earlier seasons' scores
  Boosted trees on the same features were already tried (score_v1) and did not help. Do not repeat them.
- **Joint distribution** of integer home and away scores (no ties, overtime allowed), centred on the
  model's own walk-forward centres. Width depends on the game (filter variance, early season, expected
  pace, missing-player uncertainty) if that improves the score likelihood. All widths come from the
  model's own past errors.
- One distribution gives every number: P(home win), P(cover x) and P(over x) for any x.

## Added 2026-12-21, before any candidate was scored

- **P**: player strengths refitted season by season (`player_refit.py`), so choose seasons use box priors
  and play-chance tables from earlier seasons only. If it lands, every candidate uses it for the choose
  seasons.
- **C4**: C2 plus shot-luck-adjusted team form (`shot_form.py`): shot volume, free throws, rebounds and
  turnovers per possession, with three-point and free-throw makes pulled toward each shooter's own long-run rate.
- C4 competes in the same choose seasons under the same rule. No further candidate may be added.
- The comparison window is read only after the choice is frozen, the leak audit has passed, and @Chief
  says go. One read.

## Fitting and choosing

- Walk forward by season. Each season uses parameters fitted on earlier seasons only.
- Choose seasons: 2022-23, 2023-24, 2024-25 (all before 2025-11-03). Pick the candidate with the best
  mean joint log likelihood of (margin, total). Ties go to the simpler one.
- Read once: 2025-11-03 to 2026-12-03. Many studies have already read this window, so it is a
  comparison, **not a blind test**, and must be labelled so.
- Games from 2026-12-04T00:00Z: scores may update ratings for live use. Never print, total, plot or
  choose on forecasts versus results there.

## Reported measures

Moneyline Brier, log loss, winner right, reliability; margin and total MAE, RMSE, bias; 50/80/90%
interval coverage for margin and total; mean joint log likelihood. Compared with O1, the current
champions and the previous main forecast on the same games, with day-block bootstrap intervals.
Cover and over Brier are reported and labelled, never optimised. Accuracy is the test, not the market.

## Files and owners

Code in `scripts/nba_research/pure_prob_v1/`, results in `outputs/nba/pure_prob_v1/`.

| File | Owner |
|---|---|
| `inputs.py` (allow-list, history rows and live rows from the same code), `slate.py`, `tests/test_inputs.py`, `tests/test_slate.py` | inputs worker |
| `centres.py`, `shape.py`, `model.py`, `fit.py`, `evaluate.py`, `tests/test_model.py`, `RESULTS.md` | model worker |

Shared interface:

- `inputs.build_history(through: str) -> pandas.DataFrame`: one row per NBA regular-season, cup, play-in
  or playoff game, sorted by tip. Preseason and non-NBA opponents dropped.
- `inputs.build_slate(date_et: str, as_of_utc: datetime) -> pandas.DataFrame`: same columns, no scores.
- Columns: `event_id, season (ending year), date_et, tip_utc, phase, neutral, home_id, away_id,
  home_team, away_team, home_score, away_score, S_home, S_away, U_home, U_away, S_home_exavail,
  S_away_exavail, U_home_exavail, U_away_exavail, injury_known, report_published_utc, eff_base,
  pace_base, poss_hat, total_const, b2b_home, b2b_away, three_in_four_home, three_in_four_away,
  altitude`. `inputs.ALLOWED` is exactly this set; `inputs.check(frame)` raises on any other column.
- `model.load(path) -> PureModel`; `PureModel.update(history)`; `PureModel.forecast(rows)` returns
  per game `p_home, margin_mean, total_mean, margin_sd, total_sd` and a distribution object with
  `p_cover(home_line)` and `p_over(total_line)`, pushes returned separately.
- `slate.py` calls `forecast` first, and only then reads quotes to pick the thresholds. A test must show
  that changing every quote leaves `p_home`, both means, both widths and the full distribution identical.
