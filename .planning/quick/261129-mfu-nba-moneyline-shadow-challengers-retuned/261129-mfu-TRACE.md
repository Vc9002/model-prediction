# 261129-mfu TRACE: how NBA moneyline serves and how a shadow challenger can run

Read-only trace written before any fit or serving edit. Every later task conditions on it.
Paths are repo-relative; line numbers are at HEAD 50883026 plus the shared tree's uncommitted state.

## Safety baseline (Task 1 step A)

- Foreign uncommitted files in the shared tree: both CLAUDE.md files, `config/production.yaml`,
  `src/model_prediction/auto_buyer_worker.py`, `display_names.py`, `portfolio/auto_executor.py`,
  `portfolio/ncaab_paper_trial.py`, their tests, untracked `portfolio/nba_ml_v6_paper_trial.py` and
  `tests/test_nba_ml_v6_paper_trial.py`, `data/calibration/*`, `outputs/*`.
- `git diff HEAD -- config/production.yaml` is foreign: 12 insertions, 26 deletions (4,843 bytes), saved
  byte-for-byte to the executor scratchpad as `foreign_prod.diff` and compared after every commit.
- `git stash list`: empty. `git diff --cached --name-only`: empty.
- Champions map saved as sorted JSON (`champions0.json`): NBA moneyline `nba-elo-trend-lr-v5`, NBA spread and
  total `nba-anchor-v10`.
- Registry counts at HEAD: 100 entries, 60 available, 40 problem (disabled by scope).
- Research base committed first: 50883026 (doc, four scripts, research test; 5 research tests pass).

## Q1. What serves NBA moneyline

`config/model.yaml` `models.NBA.production_artifact: config/models/nba-elo-trend-lr-v5.json`.
`_forecast_learned_sport` (`src/model_prediction/cli/forecast.py:4251`) reads it at :4294 and calls
`build_learned_moneyline_slate` (:4313, `src/model_prediction/learned_forward.py:641`). The served home
probability is `artifact.probability("moneyline", features)` (`learned_forward.py:848`), then
`selection = home if p >= 0.5`, `model_probability = p or 1 - p` (:922-923). v5's artifact has no `calibration`
block and no top-level Elo keys, so `build_elo` runs with library defaults (NBA K 20, home advantage 70,
offseason regression 0.35, gap 90 days). No residual or calibrator touches this path (the only
`load_serving_calibrator` caller in forecast.py is the NBA total path at :2692).

## Q2. Are Main and Flat rows the raw regression (stop condition)

Yes on both tiers. Code: the same function and the same `candidate.model_probability` feed Main
(`ledger.append_evaluated`, forecast.py:4757) and Flat (same call with `flat_mode=True`). Empirical: for the 400
most recent `nba-elo-trend-lr-v5` moneyline rows in `E:/model-prediction-runtime/ledgers/ledgers.db` (read-only,
351 Flat and 49 Main), recomputing `logistic(intercept + sum(coef * feature))` from each row's stored feature
payload reproduces `model_probability` to 1e-4 on all 400 (0 mismatches). Stop condition 1 does NOT fire.
Action: B's `top_band_logit_stretch` lives in `LearnedMarketArtifact.probability` (where the served
probability is computed), so research and serving share one function.

## Q3. Does the challenger route alone produce NBA rows

No. `challengers_for` (`production_registry.py:740`) is consumed only by NCAAF code
(`models/college_football.py:788`, `models/cfb_structural_v7_challenger.py:110`) and `challenger()` (primary)
by `models/cfb_structural_v62.py:581` and `qualification_registry.py:182`. Nothing iterates the NBA route.
Action: Task 4 adds a Flat-only logger and a hook; the route is its source of ids.

## Q4. Dispatch

- Scheduled job: `cli/daily.py` runs a Main pass at :1092 and a Flat pass at :1135 with `flat_mode=True`,
  `ledger=flat_ledger`, `exposure_ledger=ledger` (Main), `observed_at=forecast_observed_at`.
- Manual `run_forecast`: Main pass at forecast.py:6880, and `_flat_<sport>` pass at :6901 with `flat_mode=True`,
  `ledger=flat_ledger`, `exposure_ledger=ledger`. `flat-forecast` runs the Flat pass as the primary pass (:6874)
  and forces `replace_today` (:6665). `forecast --sport nba` without `--log` has `log=False`, so the write block at
  :4358 is skipped and nothing is written.
- Both dispatchers reach `_forecast_learned_sport(flat_mode=True, ledger=<Flat ledger>)`; the single shared
  point is the end of that function (return dict at :4795). Decision time variable: `decision_observed_at`
  (:4279); under `--force` each candidate gets `event_start - 1 second` (:4387-4393).
- Action: the Task 4 hook binds the return dict and, for NBA with `flat_mode` and `log` true and `ledger`, `registry`,
  `bans` not None, adds a `moneyline_challengers` key through a never-raising wrapper. `data_root` is bound only inside the
  write block (:4359), so the logger resolves it from config itself.

## Q5. Registry availability and routing

`ProductionModelRegistry._resolve_entry` (`production_registry.py`, json_artifact branch ~:540-610) requires:
artifact file present, readable, `compute_artifact_hash(payload) == payload.artifact_hash`, and
`payload.model_version == model_id`. `_resolve_challenger_routes` (:786) routes an id only when it is registered,
available, serves the sport/market, is not that market's champion and is not listed twice. A broken challenger is
left out alone. No stop condition (the champion is untouched; challengers go in a separate list).
`tests/test_production_registry.py` lines ~105-119 pin 100/60/40; target 102/62/40.
Action: both artifacts must carry an embedded hash computed by the same function and
`model_version == model_id`; Task 3 asserts this (G1).

## Q6. Coherence and retire steps

Every NBA coherence step targets Main only: `_supersede_incoherent_moneyline_calls((main_ledger,), ...)`
(forecast.py:2400, `forecast_nba_anchor_v10.py:490`) and the v5 pass's own check reads `exposure_ledger or ledger`
(Main) at forecast.py:4715-4721. The NFL-only `_retire_conflicting_side_calls` is unreachable for NBA.
Challenger rows are written to Flat only and are `qualified=False`, so they are invisible to Main exposure
(`ledger.exposure` skips non-qualified rows) and to every Main-only coherence step.
Action: no exclusion helper is needed; none is added. (A Flat-only row cannot retire or block a v5, spread or total row.)

## Q7. Ledger duplicate key (stop condition)

`ledger._market_duplicate_key` (ledger.py:~480) is `(event_id, market_type, abs(line), sportsbook, model_version)`;
the SQLite unique index `ux_ledger_active_contract_model` (runtime_ledger_store.py:102) includes
`coalesce(model_id, '')`. The model id IS part of both keys, so a challenger row never collides with v5's row for the
same game. `_append_secondary_ledger` (forecast.py:6631) returns None for a new row and the existing pick id for a
duplicate; ValueError re-raises. Stop condition 2 does NOT fire. Action: the logger classifies on that return value.

## Q8. Tests and lifecycle

Tests that name v5 or enumerate registry ids: `tests/test_production_registry.py`, `tests/test_model_naming.py`
(`MODEL_CATALOG` must cover every entry), `tests/test_model_lifecycle.py`, `tests/test_artifact_hash_verification.py`,
`tests/test_production_canary.py`, `tests/test_nba_anchor_v10.py`, `tests/test_nba_anchor_v10_serving.py`,
`tests/test_nba_v9.py`, `tests/test_production_evidence_api.py`. Foreign-modified tests that mention v5:
`tests/test_auto_buyer_cohorts.py`, `tests/test_auto_polymarket_buyer.py`, `tests/test_display_names.py`,
`tests/test_nba_ml_v6_paper_trial.py` (run read-only in Task 3; never edited).
`qualification_registry.generate_qualification_registry` (:182) calls `registry.challenger(sport, market)` for
every supported market, so NBA moneyline gains a primary challenger (A). It loads its evidence only when
`challenger_identity_errors` is empty and records errors otherwise (artifacts carry no `frozen_at_utc`, so the
freeze check reports an error rather than raising). Task 3 runs the lifecycle and qualification tests to confirm.

## Q9. The buyer and other sessions

`portfolio/auto_executor.py` matches candidates by exact model id: `model_id in whitelisted_models` or a cohort
`model_id ==` (:908, :1026, :4041). The live `E:/model-prediction-runtime/auto_buyer_state.json` (read-only)
lists neither new id (0 occurrences). NBA cohorts there: `nba-spread-margin-v9` paper, `nba-elo-trend-lr-v5`
paper, `nba-anchor-v10` live/paper. Neither challenger can be bought. The untracked foreign
`portfolio/nba_ml_v6_paper_trial.py` takes the NBA moneyline rows "the forecast already has open (one template row per
game, any serving model)" and de-duplicates per `event_id` (lines ~255-264), so a challenger Flat row could be picked
as a template for a game if it were the first row seen for that event; the trial overwrites the model fields
(`model_id = nba-moneyline-v9`) and does not copy the template's price fields, so the effect is cosmetic. Report only;
neither file is edited.

## Q10. Ids and display

`nba-elo-logit-v11` and `nba-elo-topband-v5.1`: 0 occurrences in src, config, tests, and 0 ledger rows (read-only
count). `display_names._VERSION.findall` yields `['v11']` and `['v5.1']`, distinct from v5's `v5`. The literals
`elo_k` and `top_band_logit_stretch` are absent from `config/models`. No collision; ids used verbatim.

## Q11. Hash convention

`learned_market.artifact_hash(v5)` equals `production_registry.compute_artifact_hash(v5)` equals the embedded hash
`4f4ad2d7dce2b4413a6956432457139a0c9ee122e361d45badb0549ab2723340`.

## Conditional actions for Tasks 2-4

1. Neither stop condition fired; proceed.
2. B's transform is added to `LearnedMarketArtifact.probability` (one `elif`), A's per-artifact K goes through
   `build_elo(k=...)`; all additive and default-preserving (the scheduled job runs this tree).
3. Registration touches `challengers.NBA.moneyline` only; `champions:` stays byte-identical.
4. The Flat-only logger needs no coherence exclusion (Q6); the hook is the last serving edit.
