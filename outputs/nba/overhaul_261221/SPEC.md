# Build spec for `nba-joint-v1`

Read `PLAN.md` first. The plan decides what is built and how it is judged; this file decides how the
code is split and what the pieces look like. If the two disagree, the plan wins and you tell the lead.

## 1. Rules for every helper

- Work in `E:\MP`. Create or edit **only the files listed as yours** in section 3, all inside
  `scripts/nba_research/overhaul_261221/` and `outputs/nba/overhaul_261221/`. Never edit any other file,
  config, artifact, ledger, runtime state or scheduled task. Do not commit. Do not start other agents.
- Read games **only** through `load_training()` (about 1 s). It holds every game before 2025-11-03.
  Never call `load_games(final=True, ...)` or `final_window_counts`, and never read the raw caches for
  games from 2025-11-03 on. If you must open another prediction file, drop rows with a tip at or after
  2025-11-03 **before** printing or computing anything.
- **Result-based numbers** (anything using `home_score`, `away_score`, `margin`, `total`, `n_ot`) may be
  printed or saved for seasons up to 2021 only (`season <= 2021`). Later seasons are scored once, by the
  lead's scripts. Comparing forecasts with *lines* is allowed for every season you can load.
- Shell setup (Git Bash), always from `E:/MP`:
  `export PYTHONPATH="src;." OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2`, Python is
  `.venv/Scripts/python.exe`. XGBoost and LightGBM need `n_jobs=2`.
- Work that takes over about 20 s or 1 GB runs inside `with heavy_slot("name"):` from `common.py`.
  That is a queue shared by all helpers. Never bypass it. Keep single runs near one minute; cache
  intermediate frames in `data.SCRATCH` (on C:), never large files in the repo.
- Imports in package form: `from scripts.nba_research.overhaul_261221.data import load_training`.
- Tests: `scripts/nba_research/overhaul_261221/tests/test_nba_joint_<part>.py`, run as
  `.venv/Scripts/python.exe -m pytest <that file> -o addopts='' -q`. Never run any other test.
- Style: Python 3.11, type hints on all functions, dataclasses for results with several fields, comments
  that say why, no `print` inside library functions (only under `main()`), ruff clean
  (`.venv/Scripts/ruff.exe check` and `format`, line length 110). Never American odds; use probabilities.
- Never weaken a test to make it pass. If the spec looks wrong, say so with the evidence; do not work
  around it silently.
- Finish with a reply of at most 25 lines: files written, the literal pytest summary line, the key
  numbers and the file each one came from, anything that did not work, anything in the spec you changed.

## 2. Shared data

`load_training() -> (games, inputs)`; the docstring and body of `data.py` describe every column.
Reminders:

- `event_id` is the key (string). `season` is the year a season ends in. `date_et` is `YYYY-MM-DD`.
- A margin line is the **expected home margin** (positive = home favoured). `margin` = home - away.
- `close_*` is the closing line of the game itself: reference and training target only. It must never
  enter a forecast of the same game.
- `inputs[event_id]` has `pure`, `deep`, `ref`, `tot_pure` (dicts or None). `ref` is not used.
- `load_polymarket_quotes()` returns the 60-minute exchange quotes by `event_id`.

`lines.py` (done, by the lead) gives `scoring_lines(games, pm)` (reference numbers `x_margin`, `x_total`,
their quoted chances, sources), `anchor_lines(...)` (existing anchor) and `line_centres(games, pm, tables,
allow_opener=)`.

**Fair line.** For any forecast distribution, `P(X > x | no push)` is evaluated on the half-point grid and
joined linearly. The *fair line* is the x where it is 50%. It is the point forecast (the median) and the
unit in which forecasts and lines are blended.

**Forecast frame**, one row per game and forecaster, used by `baselines.py`, `evaluate.py` and the run
scripts. Missing values are NaN, never 0.5:

| Column | Meaning |
|---|---|
| `event_id`, `name` | game, forecaster (`champion`, `anchor`, `line`, `close`, `W1`, ... ) |
| `p_home` | P(home wins) |
| `margin_point`, `total_point` | point forecast |
| `p_cover`, `p_over` | P(margin > `x_margin` \| no push), P(total > `x_total` \| no push) |
| `p_m_m8`, `p_m_m4`, `p_m_p4`, `p_m_p8` | same as `p_cover` at `x_margin` - 8, - 4, + 4, + 8 |
| `p_t_m12`, `p_t_m6`, `p_t_p6`, `p_t_p12` | same as `p_over` at `x_total` - 12, - 6, + 6, + 12 |
| `log_pmf` | log P(actual margin and total), joint tables only |

**Scored games frame**: `event_id, date_et, season, phase, margin, total, x_margin, x_total, x_src_margin,
x_src_total, b2b_any, injury_covered`.

## 3. Parts and owners

| Part | Files | Output |
|---|---|---|
| A joint table | `joint.py`, `fit_shape.py`, `tests/test_nba_joint_table.py` | `shape_params.json` |
| B own view | `ratings.py`, `correction.py`, `tests/test_nba_joint_ratings.py` | `own_view_settings.json`, `own_view_screen.json`, `SCRATCH/own_view.pkl` |
| C baselines | `baselines.py`, `tests/test_nba_joint_baselines.py` | `SCRATCH/baselines_training.pkl`, `baselines_check.json` |
| D scoring | `evaluate.py`, `tests/test_nba_joint_evaluate.py` | none |
| E leak checks | `leak_screen.py`, `tests/test_nba_joint_leaks.py` | `leak_screen.json` |

## 4. Part A: joint table

```python
@dataclass(frozen=True)
class MarginShape:
    sigma: float
    sigma_wide: float
    wide_share: float = 0.0
    log_g: tuple[float, ...] = ()        # log weights for |margin| = 1..15; 0 beyond

@dataclass(frozen=True)
class OvertimeCurve:                     # logit P(overtime | |margin| = k) = alpha + beta*k + gamma*k^2, gamma <= 0
    alpha: float
    beta: float
    gamma: float

@dataclass(frozen=True)
class TotalShape:
    sigma: float                         # without overtime
    sigma_ot: float
    ot_shift: float = 0.0

@dataclass(frozen=True)
class JointShape:
    version: str                         # "W1" or "W2"
    margin: MarginShape
    total: TotalShape
    overtime: OvertimeCurve | None

def widen(shape: JointShape, extra_sd_margin: float, extra_sd_total: float) -> JointShape   # adds the variance to every component
def shape_to_dict(shape) -> dict; def shape_from_dict(d) -> JointShape

class JointTable:                        # arrays in, arrays out; NaN in gives NaN out
    def __init__(self, shape: JointShape): ...
    def margin_centre(self, x, p=0.5): ...     # a with P(margin > x | no push) = p
    def margin_fair(self, a): ...              # fair line of the margin
    def total_centre(self, x, p, a): ...       # c with P(total > x | no push) = p, given margin centre a
    def total_fair(self, c, a): ...
    def p_home(self, a): ...
    def p_margin_over(self, a, x): ...
    def p_total_over(self, c, a, x): ...
    def log_pmf(self, a, c, margin, total): ...
    def log_pmf_margin(self, a, margin): ...
    def table(self, a, c) -> tuple[np.ndarray, np.ndarray, np.ndarray]   # margins, totals, full matrix for one game
```

**Margin.** `p(m | a)` is proportional to `[(1-e) N(m; a, sigma) + e N(m; a, sigma_wide)] * g(|m|)` on
m = -80..80 **without 0** (no ties). W1: `e = 0`, `g = 1`.

**Total given margin.** A total has the same parity as the margin. With `pi = P(overtime | |m|)`:
`P(t | m) = (1 - pi) f0(t) + pi f1(t)`, each `f` a normal density restricted to totals of that parity and
renormalised; `f0` is centred on `c` with `sigma`, `f1` on `c + ot_shift` with `sigma_ot`. W1: `pi = 0`,
still with parity. Totals run 90..420. The total does not otherwise depend on the margin: in fit seasons
the two surprises are uncorrelated (-0.0007) and the only link found was overtime.

**Fair line.** With no mass on 0 the chance is flat on (-0.5, 0.5); if P(home) is exactly 50% return 0.
On x = k - 0.5, k, k + 0.5 the chance is `A + p_k`, `A / (1 - p_k)`, `A` with `A = P(X > k)`; it never
increases, so the inverse is unique outside flat stretches (take the middle of a flat stretch).

**Speed.** Fits evaluate about 17,000 games many times.
- Margin: precompute the matrix over a centre grid (-45..45, step 0.05) once per shape and interpolate
  `P(margin > x)`, `P(home)`, the fair line and `log Z(a)` in `a`. `log p(m | a)` itself is exact given
  `log Z`. Invert by interpolating the fair line (p = 0.5), and by a few safeguarded Newton or bisection
  steps on the interpolated chance otherwise.
- Total: `P(T > x)` needs four weights per game, parity by overtime: `w[parity, 0] = sum P(m)(1 - pi)`,
  `w[parity, 1] = sum P(m) pi` over margins of that parity; they are smooth in `a`, so interpolate them.
  For a normal of sd 17-21 on a lattice of step 2, `pmf(t | parity) = 2 * phi((t - c)/s)/s` to machine
  precision and `P(T >= t0) = 1 - Phi((t0 - 1 - c)/s) + f'(t0 - 1)/6` with `f` the normal density. Use
  that closed form in fits; the served read-offs sum exactly. Test that both agree within 1e-5.
- Invert the total by Newton on the closed form, then two exact steps.

**`fit_shape.py`.** `fit(history: pd.DataFrame, target_season: int, version: str, half_life_margin,
half_life_total) -> JointShape`. `history` is passed in by the caller and holds only games before the
target; the function must raise if any row has `season > target_season`. Steps:
1. Overtime curve by maximum likelihood on rows with `n_ot` present (`n_ot > 0` = overtime).
2. Pooled extra shape (W2 only): `e`, `sigma_wide / sigma`, `log_g` (15 values, prior N(0, 0.15^2)), and
   for totals `ot_shift` and `sigma_ot / sigma` (labelled rows). Fit it with a **separate sigma per season**,
   because season widths drift from 11.7 to 13.6 and one pooled width would fake fat tails. Weak priors
   `logit e ~ N(logit 0.25, 1)`, `log ratio ~ N(log 1.6, 0.3^2)` pin the ridge between those two.
3. Sigma for the target season: maximise the likelihood with weights
   `0.5 ** (max(0, target_season - 1 - season) / half_life)`, the rest of the shape held fixed.
4. The same for the total sigma; rows without `n_ot` use the overtime mixture.

**Each game's centre comes from the closing line by inversion at 50%, inside the likelihood**
(`a = margin_centre(close_margin, 0.5)`, `c = total_centre(close_total, 0.5, a)`), because key-number weights
and overtime move the median away from the centre (by about 0.9 points in both cases). Do not add free
shift parameters. A season's own sigma only touches its own rows, so gradients are cheap. Aim for well
under a minute per target season. Closing lines are not always half points; the code must accept any value.

Half-lives come from {2, 4, 8, none}, separately for margin and total and for W1 and W2, by mean
one-season-ahead log likelihood over target seasons 2013 to 2021. For targets before 2019 there are too
few overtime counts, so that choice (only) uses the curve from all labelled seasons up to 2021.

`main()` writes `shape_params.json`: `{"half_life": {...}, "shapes": {"W1": {"2019": {...}, ..., "2026": {...},
"final": {...}}, "W2": {...}}, "selection": [...one row per version, half-life, target season...],
"fit_seconds": ...}`. Key `"2019"` is fitted on seasons up to 2018, and so on; `"2026"` on seasons up to
2025; `"final"` on every row of `load_training()` with target 2026. `load_shapes(version) -> dict[str,
JointShape]` reads it back.

**Tests.** Full table sums to 1; no mass on ties or wrong parity; every read-off equals the sum over the full
table (several shapes, centres including 0, favourites of 15, half, whole and quarter points); inversion
round trips within 1e-6 in probability; a normal with `g = 1` reproduces `Phi` within the lattice error;
symmetry `p_home(a) + p_home(-a) = 1`; consistency (`p_home` equals `p_margin_over(a, 0)`); monotone in x and
in the centre; NaN handling; closed form against exact; `fit` recovers known parameters from simulated
games, and raises on rows after the target.

**Report**, for target seasons 2013 to 2021 only: mean log likelihood per game W1 and W2 (margin alone, and
margin with total), chosen half-lives, and the fitted parameters for `"2022"` and `"final"`.

## 5. Part B: own view

A Kalman filter for the margin and one for the total, moving one ET date at a time. All of a date's games
are forecast from the state before that date; only then are that date's lines and scores used.

**Margin state**: 30 team terms `s` (what the market or the scores say beyond the player layer), home
advantage `H`, and coefficients that are learned as games arrive. Row of a game, with starting mean and SD:

| Term | Value in the row | Start |
|---|---|---|
| `s_home`, `s_away` | +1, -1 | 0, `tau_s` |
| home advantage | 1, or 0 if `neutral` | 2.0, 1.0 |
| player gap | `gap_no_injury` | 0.92, 0.10 |
| injury effect | `gap_injury_v10` | 0.92, 0.20 |
| minutes redistribution | `gap_injury_c9 - gap_injury_v10` | 0, 0.20 |
| back-to-back | `b2b_away - b2b_home` | 2.35, 0.50 |
| three in four | `three_in_four_away - three_in_four_home` | 0.25, 0.50 |
| altitude | `altitude` | 1, 1 |
| playoff gap | `gap_no_injury` if playoffs else 0 | 0, 0.10 |
| playoff home | 1 if playoffs and not neutral else 0 | 0, 1 |

Forecast `m = a . x`, forecast variance `a P a'`. After the date, one scalar update per observation: the past
line (noise SD `r_line`) and the final margin (noise SD `r_score`), as independent readings of `a . x`; each
surprise is clipped at 3 of its own SDs. O1 never sees a line. Between dates of one season add `q_team^2 *
days` to the team variances and `q_home^2 * days` to `H`. At the first date of a new season
`s = rho * s`, `P_ss = rho^2 P_ss + tau_s^2 I` (and the matching cross terms).

**Past line of an earlier game**: `close_margin`; if missing `book_margin`; if missing none (the final run
passes a prepared column). Same for totals.

**Player gap before 2018-19**: `gap_no_injury` is missing in season 2018. Use
`(old_player_margin_no_injury - 2.02374 - 2.36571 * (b2b_away - b2b_home) - 0.34096 * (three_in_four_away -
three_in_four_home)) / 0.91247`; skip games without it. The injury columns are 0 before 2021-22, so those
coefficients stay at their start until then. That is expected.

**Total state**: 30 team terms (+1 for both teams), league level (start 222, SD 10; `q_level^2 * days` in
season, `tau_level^2` between seasons), player total minus 222 (0.90, 0.15), `player_total_injury` (0.90, 0.30),
number of teams on a back-to-back (0, 0.5), playoffs (-3, 3). Player total: `player_total_no_injury` from
season 2022 on, `old_player_total_no_injury` before. If missing from 2022 on: the old value plus the mean
difference over the last 200 earlier games that have both; if that is missing too, the mean of the last
200 earlier values, with 5 points added to the noise SD of the forecast and of the updates.

**Settings** (`q_team, q_home, rho, tau_s, r_line, r_score`, and `q_level, tau_level` for totals): season 2018 is
burn-in; maximise the predictive likelihood over seasons 2019 to 2021. **O2: likelihood of the next line.
O1: likelihood of the next score, no line anywhere**, because O1 is the independent layer. Weak
log-normal priors (SD 0.7 around sensible starts) keep O1 away from corners. Those settings are used
unchanged for seasons 2022 to 2025. A second set, `"final"`, is tuned on 2019 up to 2025-11-02.

**O3 (`correction.py`)**: predict `past line - O2 forecast` from `pure` and `deep` for the margin, plus
`tot_pure.feats` for the total where the training seasons have it. No `ref`, no market field (`market`,
`pm_tot_mkt`, `espn_tot_27`, `tot_close_hist`, `spread_mkt`), nothing from the game's own line. Standardise and
fill with training medians. Refit once per season on earlier seasons (from 2019). Ridge against shallow
boosting (`HistGradientBoostingRegressor`, depth 3, 300 rounds, rate 0.03, leaf 60, L2 10): pick per market
by error on seasons 2020 and 2021, each predicted from earlier ones; ridge strength the same way. O3 =
O2 + correction.

API:

```python
@dataclass(frozen=True)
class Settings: ...                                      # one per market; to and from dict
def run_filter(games, market: str, settings, *, use_lines: bool) -> pd.DataFrame   # event_id, forecast, variance; walk-forward over all rows given
def tune(games, market, *, use_lines, score_seasons) -> Settings
def fit_correction(games, inputs, base, market, *, before_season: int | None, kind, strength) -> Correction
def apply_correction(correction, games, inputs, base) -> pd.Series
def own_view(games, inputs, settings, correction_plan) -> dict[str, pd.DataFrame]   # "O1","O2","O3": event_id, own_margin, own_total, var_margin, var_total
```

`own_view` must work on any longer frame with later games appended (the lead runs it on the final window),
with the correction frozen from a given date on. Appending later games must not change earlier rows.

**Outputs.** `own_view.pkl`: the dict above for seasons 2019 to 2026 (training rows). `own_view_settings.json`: both
sets, the O3 choice and its errors. `own_view_screen.json`: for O1, O2, O3 and for the existing player
forecast (`player_margin`, `player_total`) the RMS and mean distance to the 60-minute line (`book_margin`,
`book_total`) by season 2019 to 2023, margin and total, on games where all four exist; and
`blend_weight`: through-origin weight of (result - line) on (own - line) with prior N(0, 0.1^2) on the
weight and its standard error, learned on seasons 2019-2021 only.

**Tests.** The filter equals a brute-force batch Gaussian posterior on a small made-up schedule; changing any
line or score on or after a date leaves all forecasts up to and including that date unchanged; O1
output does not change when every line is altered; appending later games changes nothing earlier; a game
with a missing gap gives NaN, not a guess; recovery of known team strengths on simulated games; the
correction for season Y does not change when seasons from Y on are altered (features, lines, scores).

## 6. Part C: baselines

`champion_forecasts(games, inputs, scoring) -> DataFrame`, `anchor_forecasts(scoring)`, `line_forecasts(scoring)`,
`close_forecasts(games, scoring)`, each returning the forecast frame of section 2. `scoring` is the output of
`scoring_lines`. The functions must work on any games frame, because the lead runs them on the final window.

- **Champion moneyline**: `score_v13_ml_home` in `src/model_prediction/models/nba_ml_v13.py`, artifacts through
  `load_v13_artifacts`.
- **Champion spread**: `score_spread_v13_home(engine_art, pure_feats, thresh_home, is_playoff=...)` in
  `nba_spread_v13.py`. `thresh_home` is the home margin needed to cover, so it equals `x_margin` in our sign.
  Point forecast `p_blend_margin`. The cover chance is asked at `x_margin` and at the four ladder numbers. Check
  in the serving caller which artifact it passes and copy that.
- **Champion total**: `nba_total_v14.py`. Point forecast = the four-part blend (`champion_total_mean` in the games
  frame must agree). Over chance = `(1 - w) * [1 - Phi((x - mean)/sigma)] + w * p_cls_over`, `sigma` and `w` as
  the serving code reads them, **without** the late price-move override, falling back exactly as the
  serving engine does when classifier features are missing. Show in a test that your number equals the serving
  function's own number when the price move is absent.
  **Corrected 19:27 (PLAN.md amendment 20):** serving passes the 60-minute anchor as the centre, not the
  blend. The rows named `champion` carry the served chance; the formula above is kept as
  `champion_own_centre`, shown only.
- NaN for a champion market whose cached inputs are missing. No filling.
- **Anchor**: `anchor_lines` centres; `Phi((centre - x) / sigma)` with 13.792 and 17.615 at every ladder number;
  moneyline `Phi(anchor_margin / 12.48)`.
- **Line**: point = `x_margin` / `x_total` where the source is `books` or `pm`, else NaN; `p_cover` = `p_margin`,
  `p_over` = `p_total`, `p_home` = `p_ml`; ladder NaN.
- **Close**: `close_margin`, `close_total`, `close_p_home`; chances with the anchor widths at the same numbers.

Prefer calling the serving functions row by row; if you vectorise, prove equality to 1e-9 on 300 random
rows. Cache the training-rows result in `SCRATCH/baselines_training.pkl`.

`baselines_check.json`: for each champion, agreement with stored per-game predictions from the original
studies for games **before 2025-11-03** where a file has them (look in `outputs/nba/ml_v13`, `spread_v13`,
`total_v14`; pickles and json there may reach later dates, so filter by tip first); counts of missing by
season; how often the moneyline champion's favourite differs from the sign of the spread champion's
margin, and the mean absolute gap between its win chance and `Phi(p_blend_margin / 12.48)` (no results needed).

## 7. Part D: scoring

`evaluate.py` works only on the two frames of section 2 and is tested only on made-up data.

- `losses(games, forecasts) -> DataFrame`: per game and forecaster `brier, logloss, winner, abs_margin,
  sq_margin, err_margin (= result - forecast), cover_brier, cover_side, abs_total, sq_total, err_total, over_brier,
  over_side, log_pmf`. Probabilities are clipped at 1e-6 for the log loss only. Pushes at the scored
  number are NaN for cover and over columns. A side is "right" if the forecast's chance is on the side that
  happened; exactly 50% counts one half (same for the winner).
- `paired(a, b, date_et, draws=5000) -> Paired(n, diff, low, high, p)`: difference of means on games where both
  exist, resampling whole ET dates, generator `np.random.default_rng(20261207)`, percentile interval,
  `p = 2 * min(share <= 0, share >= 0)` with floor `1/draws`. Vectorise as `interval` does in
  `scripts/nba_research/score_v1/run_study.py`.
- `holm(p: list[float]) -> list[float]` adjusted p-values.
- `summary(...)`: per forecaster and market n, primary metric, the other metrics of PLAN section 7, ECE with 10
  equal-width bins and the slope defined as in `_eval_probs` of `scripts/nba_research/ml_v13/run_study.py`,
  plus a 95% interval for that slope from a date-clustered sandwich variance.
- `ladder(...)`: for the scored number and each ladder step: n, mean forecast chance, observed rate, gap.
- `groups(games) -> dict[str, pd.Series]`: the groups of PLAN amendment 13. Margin line size by `abs(x_margin)`:
  up to 3; above 3 and below 7; 7 to 10; over 10. Total: below 225; 225 to 235; over 235. Home favourite is
  `x_margin > 0`. Season part = `season`. Month = `YYYY-MM` of `date_et`.
- `group_table(...)`: for each group value n, both means, paired difference with interval.
- `verdict_1(games, forecasts, candidate, *, kind) -> dict[market, dict]`: PLAN section 9 rules 1 to 7 for the
  moneyline (`home`), `margin` and `total`; `kind` is `"main"` or `"own"`. For each rule: `applies`, `passed`, and
  the numbers used. Which rules apply: moneyline 1, 2, 3 (slope interval contains 1, or ECE below the
  champion's), 6, 7; margin and total 1, 2, 3 (every ladder step and the scored number within 0.03 of the
  observed rate), 4, 5, 6, 7. Rule 6 only for `"main"`. A market passes when every applicable rule passes.
  Comparison games are those where candidate and champion both have the market (rule 6: candidate and
  line). Months for rule 2 are those with at least 60 comparison games; it needs at least 75% of them.
  "Better" is a strictly lower mean loss.
- `verdict_2(...)`: candidate against the anchor for one window: difference and interval per market.
- `to_markdown(...)` helpers for the report tables, probabilities as percentages with one decimal, losses with
  three (points) or four (Brier, log loss) decimals.

**Tests**: hand-computed small cases for every metric; intervals cover the truth at about 95% on simulated
date-clustered data (300 repeats, fewer draws); pushes, NaN and 50% handling; Holm against a worked
example; for each of the seven rules one made-up data set that fails only that rule and one that passes all;
row order must not matter.

## 8. Part E: leak checks

`tests/test_nba_joint_leaks.py`, on made-up records plus read-only samples of the real files:
- `load_training()` has no row from 2025-11-03 on and no tip at or after 2026-12-04T00:00Z;
  `load_games(final=True)` without a reason raises before reading (point `READ_LOG` at a temp file; never call it
  with a reason).
- `_movement_at`: entries after the cutoff, without a corrected stamp, or without both prices never
  change the answer; an entry exactly at the cutoff counts; order of the list does not matter.
- `prices_t60.quote_at`: fills after the decision time never change the answer; the 60-minute rule between the two
  sides; `oriented`: home and away signs, the Thunder moneyline, a contract that matches neither team.
- `_add_schedule`: adding or removing later games never changes rest, back-to-back or three-in-four values
  of earlier games; a game on the same ET date is not "yesterday".
- `lines.py`: an opener is used only when allowed and always labelled; a stamped sportsbook line beats trades;
  no quote gives NaN; ages are never negative; row order and index of the games frame are kept.
- **Independent recount on real data**: for 300 random training games of 2017 to 2023, recompute the 60-minute
  margin and total line from the raw movement file with your own short code (do not import the loader's
  function) and compare; the same for 200 quotes in `t60_polymarket.jsonl` if the raw fills file given in your
  brief exists. Report any mismatch, do not hide it.

`leak_screen.py`: for every numeric feature in `pure` and `deep`, seasons 2019 to 2021, and in `tot_pure.feats`,
seasons 2024 and 2025, the correlation with `margin - close_margin` and with `total - close_total`, and
z = r * sqrt(n). Write all of them sorted by |z| to `leak_screen.json` with n and the share of missing values. Also
print how many features exceed |z| of 2, 3 and 4 next to what chance would give. This one screen may use
results of 2024 and 2025, because it decides nothing except whether a field is broken. Do not drop or
rank features for modelling; the lead reads the list.

## 9. Part F: putting it together (second wave, starts when parts A to D are done)

Files: `assemble.py`, `run_choose.py`, `run_final.py`, `tests/test_nba_joint_runs.py`. The helper writes and tests
them on seasons up to 2021 and on made-up data. **The lead runs `run_choose.py` and `run_final.py`.**

### 9.1 `assemble.py` (library, no printing, no file writes)

```python
@dataclass(frozen=True)
class Frozen:                         # everything fixed before the first game that is forecast
    label: str                        # "2022", "2023", ... or "final"
    shapes: dict[str, JointShape]     # by version "W1", "W2"
    own_extra_sd: dict[str, tuple[float, float]]   # O1..O3: RMS gap (margin, total) to the close, earlier seasons
    blend_weight: dict[str, dict[str, float]]      # own version -> {"margin": w, "total": w}

def own_gap(own: pd.DataFrame, games: pd.DataFrame, before_season: int | None) -> tuple[float, float]
def blend_weight(own_fair, line_fair, result, prior_sd=0.1) -> tuple[float, float]      # weight, standard error
def read_offs(name, table, scoring, games, a, c) -> pd.DataFrame                        # forecast frame of section 2
def main_forecast(name, frozen_by_season, version, games, pm, scoring, own, *, blend: bool, allow_opener: bool) -> pd.DataFrame
def own_forecast(name, frozen_by_season, version, games, scoring, own) -> pd.DataFrame
```

- `frozen_by_season` maps each season in `games` to its `Frozen`. For the final window every season maps to
  the one labelled `"final"`.
- **Fair lines first.** `line_centres` gives `a_line, c_line, L_margin, L_total`. The own view's `own_margin`,
  `own_total` are fair lines. Blend in fair-line units: `L + w * (own - L)`, where own is missing keep `L`, then
  invert at 50% in the main table (`margin_centre(x, 0.5)`, then `total_centre(x, 0.5, a)`). Without a blend
  use `a_line`, `c_line` as they are.
- **No 60-minute line in a market:** that market's fair line is the own view's, and only that market's width is
  widened (`widen(shape, extra_margin or 0, extra_total or 0)`). Add columns `centre_src_margin`,
  `centre_src_total` (`books`, `pm`, `pm_ml`, `opener`, `own`, `none`).
- Own forecast: fair lines `own_margin`, `own_total` inverted in the widened table.
- `blend_weight`: x = own - line, y = result - line, s2 = mean(y^2), `w = sum(xy) / (sum(x^2) + s2 / prior_sd^2)`,
  standard error `sqrt(s2 / (sum(x^2) + s2 / prior_sd^2))`. Only rows whose line is stamped (never openers).
- `log_pmf` is filled only when the frame has results; forecasts must not depend on the results of the same
  or a later date (test: scramble `margin` and `total` of the scored games; every other column is unchanged).

### 9.2 `run_choose.py`

Applies PLAN section 8 with amendment 14, mechanically, on seasons 2022 and 2023, in this order:
1. Own view by distance: mean squared distance of O1, O2, O3 to the 60-minute fair line of the main table W1
   (`L_margin`, `L_total`), by season and market, on games where all three exist.
2. W1 against W2: joint log likelihood difference with interval, by season; moneyline Brier; both MAEs.
3. Own view against O1 on results, read through the chosen main shape; step down if it fails.
4. W3 (weights from earlier seasons only) against the winner of step 2.
5. Chosen main against the anchor on the same games: the first half of verdict 2.
6. O4 trigger: margin RMS of O2 and O3 over both seasons, against 2.0.

Then, shown but not used: every forecaster (champion, anchor, line, close, W1, W2, W3, O1, O2, O3) on seasons
2022 to 2026 (rows up to 2025-11-02) with `allow_opener=True` for 2024 and 2025, split by season and by line source.
Champion rows here are in-sample; label the column.

Writes `choose.json` (every number and every yes or no with the numbers behind it), `choice.json`
(`{"main": ..., "own": ..., "blend": bool, "decided_utc": ..., "plan_sha256": ..., "code_sha256": ...}`) and
`choose_tables.md`. Forecast rows go to `SCRATCH/choose_rows.pkl`.

### 9.3 `run_final.py`

`freeze`: from `load_training()` and `choice.json`, write `frozen_final.json`: shape `"final"`, own-view settings
`"final"`, the O3 correction if chosen, own-view widths, blend weights (0 if W3 was not chosen), and the hash of
all of it.
`forecast --reason "..."`: refuses without `choice.json` and `frozen_final.json` and refuses if the forecast
file exists. Loads the final window through `load_games(final=True, reason=...)`, once. Runs the own view over
the whole history with the past line = close, else the 60-minute fair line, else none; keeps every frozen
parameter fixed. Writes `final_rows.csv.gz`: one row per game with date, teams, results, reference lines and
sources, group columns, and the forecast columns of champion, anchor, line, close, main, own and O1 as
`<name>.<column>`. Prints only counts of rows and of missing forecasts by forecaster and market.
`score`: reads only `final_rows.csv.gz`. First the reproduction check of amendment 19 (tolerance 0.002 points and
0.0002 Brier, equal n); on failure it exits before any candidate figure is computed. Then all tables and
both verdicts, to `final.json` and `final_tables.md`.
`--rehearse SEASON` on every step (2022 to 2025): the same code path with that season as the window, parameters
frozen before it, games from `load_training()`, and files named `rehearsal_<season>_*` in `SCRATCH`. No
reproduction check there. It must not call `load_games(final=True)`.

Tables in both runs, per market: one row per forecaster with n, primary metric, the other metrics, calibration,
difference to the champion and to the line with interval; by season; by month; by group; the ladder; and the
agreement table: how often the moneyline favourite differs from the side of the margin forecast, and the mean
gap between the win chance and the one the margin forecast implies (`Phi(margin_point / 12.48)`), for the
champions and for ours.

**Tests**: scrambling results changes nothing but `log_pmf`; the blend with weight 0 equals the unblended forecast;
a game without a line gets the own view and is marked; the rehearsal on season 2021 runs end to end (the
helper may run this one, results up to 2021 are allowed); `score` refuses on a tampered champion column;
`forecast` refuses to overwrite and refuses without a frozen file; `run_final.py` never touches the final window
in rehearsal (patch `load_games` to raise).
