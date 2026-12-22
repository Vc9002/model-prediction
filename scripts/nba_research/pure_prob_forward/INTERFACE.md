# nba-pure forward test: interface of `candidates.py`

Owner: candidates.py and freeze_candidates.py builder. Users: `run_forward.py` (@Ywach), `read_forward.py`
(@Kuroro). Changes are agreed with both first. Items marked PROVISIONAL may move while the code is written.

Model keys everywhere, in this order: `MODELS = ("v1", "idea2", "combined")`. `combined` is ideas 2+8+7.

## Calls

```python
from scripts.nba_research.pure_prob_forward import candidates as cd

history = cd.build_history(as_of_date, *, freeze=None, rebuild=False)   # -> cd.History
one = cd.forecast_game(game_id, history, report, tip_utc=None)          # -> cd.GameForecast; tip_utc = live tip if moved (as_of = tip-60)
                                                                        # walked=True: the slow route, only to check the fast one
cd.write_joint(path, one)                                               # -> dict of hashes
cd.load_joint(path)                                                     # -> dict, checks sums
```

- `as_of_date`: str `YYYY-MM-DD`, the ET date of the games to forecast. Scores through the day before.
  Raises if the earlier days' games have not finished (v1's rule).
- `freeze`: path of a freeze file. Default `outputs/nba/pure_prob_forward/FROZEN.json` (does not exist
  until review and go). A trial freeze (`freeze_candidates.py --trial`) works only from its own trial
  snapshot, as that copy's `outputs/nba/pure_prob_forward/FROZEN.json`, not with `--working-tree`: the
  manifest names files relative to the copy.
- `rebuild=False`: a history already saved for this date and freeze is loaded, not rebuilt. It is saved at
  `<RUNTIME>/research/nba_pure_forward/history/<as_of_date>_<freeze sha256[:12]>/history.pkl` with its SHA256 beside it, so the
  morning pass and each tip pass (separate processes) see the same one. `RUNTIME` is
  `$MODEL_PREDICTION_RUNTIME_ROOT`, else `E:/model-prediction-runtime`.
- `game_id`: str, ESPN event id, one of `history.game_ids()`.
- `report`: `v1 inputs.Reports` (normally `inputs.injury_reports()`), or `None` to load it here.
  `forecast_game` itself clamps it to tip minus 60 minutes, so passing a fresh one cannot leak.
- All three models come back, or the call raises. Never a partial result. All three get the same report.
- The caller enforces "saved before tip" and "saved once". `forecast_game` writes nothing.
- Run both on one thread. `build_history` does the work shared by the slate (player states and form rows
  for every game); `forecast_game` only adds the game's own row and its tip-60 report, fits nothing and
  works at any hour.
- `build_history` can refit v1's player model when v1's cache key changes (the key includes the hash of the
  injuries file under `data/`), and v1's fitting code exits from 00:20 to 01:20 ET. Do not start the
  morning build in that window. Refitted rows are still checked against the freeze's digests.
- Rows after 2024-25 come from the live `data/` and are not covered by the freeze's digests; they are only
  logged, as `history_rows_<model>`. Rows through 2024-25 are checked (`PastRowsChanged`).
- Trial, final and dry runs share `<RUNTIME>/research/nba_pure_forward/cache`; idea 7's `idea7_select` and
  `idea7_held` files there are rewritten by each freeze run.
- If `--final` dies after writing `FROZEN.json` and before its snapshot is complete, a rerun refuses until
  that file, its manifest and the partial snapshot folder are removed by hand.

## `History`

| field | type | meaning |
|---|---|---|
| `as_of_date` | str | |
| `built_utc` | str ISO | |
| `season` | int | ending year, 2026 = 2025-26 |
| `schedule` | list[dict] | `event_id, date_et, tip_utc, home_id, away_id, home_team, away_team, neutral` |
| `results_through` | str | last ET date whose scores are inside |
| `freeze_sha256` | str | of the freeze file |
| `sha256` | dict[str,str] | `past_rows_<model>`, `history_rows_<model>` for the three models |
| `flags` | list[str] | history-wide notes (see Flags) |
| `missing_boxes` | dict[str, list[str]] | team_id -> recent event ids with no local box |

`history.game_ids() -> list[str]`, in tip order. Other attributes are private.

## `GameForecast`

| field | type |
|---|---|
| `game_id`, `date_et`, `home_id`, `away_id` | str |
| `tip_utc` | str ISO |
| `as_of_utc` | str ISO, always tip minus 60 min |
| `made_utc` | str ISO |
| `report_published_utc`, `report_fetched_utc` | str ISO or None |
| `flags` | list[str] |
| `input_sha256` | dict[str,str] |
| `models` | dict[str, `ModelForecast`], keys `MODELS` |

`one.as_dict()` -> JSON-safe dict of everything except the arrays and frames.

## `ModelForecast`

| field | type | meaning |
|---|---|---|
| `margin_centre`, `total_centre` | float | the filter's centre (home minus away; home plus away) |
| `margin_var`, `total_var` | float | centre variance |
| `facts` | list[float] | width facts in `centres.WIDTH_COLUMNS` order |
| `p_home`, `margin_mean`, `total_mean`, `margin_sd`, `total_sd` | float | of the joint distribution |
| `joint` | float64 (161, 331) | P(margin, final total), margins -80..80, totals 90..420, sums to 1 within 1e-9 |
| `row` | 1-row DataFrame | the input row used |
| `form` | 1-row DataFrame | the form row used |

With the freeze file's shape for a model, `ScoreDistribution(shape, centre, centre, var, var, facts)`
rebuilds `joint` exactly (for scoring with v1's `evaluate.game_rows`).

## Joint file (`write_joint`)

One `.npz` per saved game (`np.savez_compressed`), v1's slate layout plus a model axis:

| array | dtype, shape |
|---|---|
| `event_id` | str, (1,) |
| `model` | str, (3,) = MODELS |
| `margins` | int, (161,) |
| `totals` | int, (331,) |
| `joint` | float64, (3, 161, 331) |

`write_joint` refuses to overwrite and returns `{"file": sha256 of the file, "joint": sha256 of
joint.tobytes()}`. Keep both: compare the array hash, since compressed bytes need not repeat.

## Flags (strings in `flags`)

- `no injury report: <reason>` / `no player strengths: <reason>` (v1's notes)
- `box score missing: <event ids>` (recent games of either team)
- `form stale: <n> earlier games`
- `linescore missing: <n> games` (idea2 and combined learn those from the minutes fallback; history-wide)

## `input_sha256` keys

`freeze`, `past_rows_<model>`, `history_rows_<model>`, `row_<model>`, `form_<model>`, `report`.
Row, form and table hashes use v1's `fit.rows_digest` (values, not bytes).

## Errors (all subclass `cd.ForwardError`)

| class | when | runner should |
|---|---|---|
| `NotFrozen` | no freeze file | stop |
| `PastRowsChanged` | past-rows digest differs from the freeze | stop and tell the person; never bypass |
| `FrozenMismatch` | code, settings or shape hash differs | stop and tell the person |
| `NotReady` | earlier games not finished | try later |
| `UnknownGame` | id not on that date's schedule | |
| `CannotForecast` | the model refuses the row, or the moved tip is on another ET date | log the game, save nothing |

## Saved forecasts and the chained log (written by `run_forward.py`, read by `read_forward.py`)

Root: `<runtime_root>/research/nba_pure_forward/`. `chainlog.py` is the only code for the log.

- `chain.jsonl`: one JSON record a line, `{seq, utc, kind, event_id, data, prev, hash}`. `hash` is SHA256 of the
  record without it; `prev` of the first line is 64 zeros. An unterminated last line is a crash cut-off.
- Kinds: `start` (freeze_sha256, freeze_manifest_sha256, approved_by, in_test, versions), `seen`, `tip_changed`
  (tip_utc, date_et, old_tip_utc), `morning` (date_et, history_sha256, history_flags, results_through, seconds), `saved` (tip_utc, saved_utc,
  files_sha256, flags), `failed` (reason), `excluded` (reason), `versions` (a change of Python or a package).
  `start` also records freeze_path, manifest_path and copy_root.
- `games/<event_id>/`: `rows.csv` (no score columns), `form.csv`, `forecasts.csv` (model, event_id, centres,
  vars, p_home, means, sds, facts as JSON), `distribution.npz` (the `write_joint` layout), `meta.json`,
  `SHA256SUMS`. A folder is renamed into place once; `chainlog.verify_game` checks it against its `saved` line.
- Exclusion reasons: `MISSED_WINDOW`, `FORECAST_FAILED`, `CANCELLED`, `TIP_PASSED_AT_SAVE`, `INTERRUPTED_SAVE`,
  `TIP_BEFORE_LOG_TIME` (a line of the log is already at or after the tip).
- Second copy of the log and the saves: `chainlog.COPY_ROOT` for the real root, else `<root>_copy`.
- Beside them: `HALT.txt` (written on any hash mismatch; only the person removes it), `run.log`,
  `last_morning.json` / `last_tip.json`, `lock`.
- `passes.jsonl` (runner only): start time, pass and exit code, read by `check`. With `--heads FILE` each pass
  also appends `utc,pass,exit,chain_head,chain_length,saved_rows` to
  `outputs/nba/pure_prob_forward/chain_heads.csv` in the working tree, for the nightly git sync. Only a pass
  on the real root writes it. A row dated after the start line that is not a line of the log means the log
  was cut: passes halt and the read refuses.
- A clock more than 5 minutes behind the last line, or behind a pass time in `passes.jsonl` or the chain-head
  file: exit 3, nothing saved or logged.
- `confirmed_no_games.txt` (in the root, UTF-8, one `YYYY-MM-DD` first on each line): days `check` no longer
  reports as "no games listed". Add a date only after confirming it against a source other than ESPN's
  scoreboard. Nothing else reads it.
- Frozen code runs on `<root>/venv`; `--working-tree` (dry run only) turns the code and environment guards off.
- `heads_failed`: time of the last chain-head write that failed.
