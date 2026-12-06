---
phase: 261129-mfu-nba-moneyline-shadow-challengers-retuned
plan: 01
type: execute
wave: 1
depends_on: []
files_modified:
  - docs/research/nba-moneyline-accuracy-2026-11-29.md
  - scripts/research/nba_moneyline_accuracy/common.py
  - scripts/research/nba_moneyline_accuracy/features.py
  - scripts/research/nba_moneyline_accuracy/build_rows.py
  - scripts/research/nba_moneyline_accuracy/study.py
  - scripts/research/nba_moneyline_accuracy/challengers.py
  - scripts/research/nba_moneyline_accuracy/challengers_spec_261129.json
  - scripts/research/nba_moneyline_accuracy/challengers_spec_261129.sha256
  - tests/research/test_nba_moneyline_accuracy.py
  - src/model_prediction/models/learned_market.py
  - src/model_prediction/features/elo_ratings.py
  - src/model_prediction/learned_forward.py
  - src/model_prediction/validation.py
  - config/models/nba-elo-logit-v11.json
  - config/models/nba-elo-topband-v5.1.json
  - config/production.yaml
  - src/model_prediction/sports/naming.py
  - tests/test_production_registry.py
  - src/model_prediction/cli/forecast_nba_moneyline_challengers.py
  - src/model_prediction/cli/forecast.py
  - tests/test_nba_moneyline_challengers.py
  - .planning/quick/261129-mfu-nba-moneyline-shadow-challengers-retuned/261129-mfu-TRACE.md
  - .planning/quick/261129-mfu-nba-moneyline-shadow-challengers-retuned/261129-mfu-SUMMARY.md
autonomous: true
requirements:
  - QUICK-261129-mfu
user_setup: []

estimate:
  tokens: 280000
  raw_tokens: 280000
  tasks: 4
  confidence: low

must_haves:
  truths:
    - "nba-elo-trend-lr-v5 is still the NBA moneyline champion. The champions map and every existing artifact's served probability are unchanged."
    - "Challenger A (nba-elo-logit-v11) and challenger B (nba-elo-topband-v5.1) are registered, available and routed under challengers.NBA.moneyline, and the registry pins read 102 entries, 62 available, 40 disabled."
    - "Each challenger prices the real NBA slate and writes Flat-ledger rows under its own id only, never Main and never the auto-buyer. Where the shadow run could not be observed safely, the report says exactly what was and was not verified."
    - "A's Elo settings were re-chosen on validation over a widened grid pinned before any fit, and the locked holdout was read at most once per newly frozen setting."
    - "B's top-band recalibration was fit on train with its threshold chosen on validation, and it lives in its own artifact, bound to v5's artifact hash."
    - "Both challengers are reported with Brier and log-loss differences against v5 and paired date-block bootstrap 95% intervals, every losing candidate included, on accuracy metrics only."
    - "The new feature and the per-artifact Elo K hold train/serve parity, and each regression test is shown to fail with its fix reverted (in a detached worktree) and pass once it is restored."
    - "Only this task's hunks are committed, and other sessions' uncommitted work in the shared tree is still in place afterwards."
  artifacts:
    - path: scripts/research/nba_moneyline_accuracy/challengers_spec_261129.json
      provides: "pre-registered grid, functional forms, selection rules and the holdout-read rule, sha-pinned before any fit"
    - path: scripts/research/nba_moneyline_accuracy/challengers.py
      provides: "validation-only tuning, one guarded holdout read, and artifact build with reproduction gates"
    - path: config/models/nba-elo-logit-v11.json
      provides: "challenger A: log-odds Elo LR with per-artifact elo_k, home_advantage and offseason_regression"
    - path: config/models/nba-elo-topband-v5.1.json
      provides: "challenger B: v5's moneyline block unchanged plus a top_band_logit_stretch calibration block, bound to v5's hash"
    - path: src/model_prediction/cli/forecast_nba_moneyline_challengers.py
      provides: "Flat-only shadow logger driven by challengers_for('NBA', 'moneyline')"
    - path: tests/test_nba_moneyline_challengers.py
      provides: "transform, parity, artifact, routing and logger regression tests"
    - path: .planning/quick/261129-mfu-nba-moneyline-shadow-challengers-retuned/261129-mfu-TRACE.md
      provides: "traced serving and shadow mechanism (Q1-Q11) that the later tasks condition on"
  key_links:
    - from: config/production.yaml
      to: src/model_prediction/cli/forecast_nba_moneyline_challengers.py
      via: "challengers.NBA.moneyline list read through ProductionModelRegistry.challengers_for"
    - from: src/model_prediction/cli/forecast.py
      to: src/model_prediction/cli/forecast_nba_moneyline_challengers.py
      via: "best-effort call at the end of _forecast_learned_sport in NBA flat mode (reached by both src/model_prediction/cli/daily.py and run_forecast)"
    - from: src/model_prediction/cli/forecast_nba_moneyline_challengers.py
      to: src/model_prediction/learned_forward.py
      via: "build_learned_moneyline_slate(artifact_path=<challenger artifact>)"
    - from: config/models/nba-elo-logit-v11.json
      to: src/model_prediction/features/elo_ratings.py
      via: "artifact key elo_k passed as build_elo(k=...)"
    - from: config/models/nba-elo-topband-v5.1.json
      to: src/model_prediction/models/learned_market.py
      via: "moneyline.calibration.method top_band_logit_stretch in LearnedMarketArtifact.probability"
    - from: src/model_prediction/validation.py
      to: src/model_prediction/learned_forward.py
      via: "elo_logit_probability computed by one shared elo_logit helper on both sides"
---

<objective>
Build two shadow challengers for the NBA moneyline market. The champion `nba-elo-trend-lr-v5` keeps serving: nothing is promoted and the `champions:` map does not change.

- **Challenger A, `nba-elo-logit-v11`.** Elo on the log-odds scale, with its K, home advantage and offseason regression re-chosen on validation over a widened grid. Research candidate C1_TUNED is the starting point and C0_ELO (default settings) is the fallback reference.
- **Challenger B, `nba-elo-topband-v5.1`.** v5 unchanged, plus a narrow recalibration of the top probability band. The stretch is fit on train, the threshold is chosen on validation, and it is applied inside B's own artifact, where the served probability is computed.

Both are registered through the existing `challengers:` route. Each writes Flat-only rows through a new logger, because the route on its own makes no NBA rows (see TRACE Q3). Both are judged only on accuracy: winner-correct, Brier, log loss and calibration, over every settled game in the window.

Purpose: get both ideas running in shadow on live games, with honest holdout numbers and forward evidence accumulating, without touching what serves.

Output:
- a sha-pinned spec
- a research script with one guarded holdout read
- two hash-verified artifacts
- registry entries and the route
- the Flat logger and its hook
- tests with revert-proofs
- a docs addendum, the TRACE file and a quick SUMMARY

Ordering note: the first task is a trace, not a tracer. The orchestrator requires every later step to be conditional on the traced serving and shadow mechanism. The end-to-end proof is Task 4's live preview, scratch-ledger write and scheduled-run rows.
</objective>

<execution_context>
@~/.claude/gsd-core/workflows/execute-plan.md
@~/.claude/gsd-core/templates/summary.md
</execution_context>

<context>
@.planning/quick/261129-mfu-nba-moneyline-shadow-challengers-retuned/261129-mfu-TASK-SPEC.md
@CLAUDE.md
@.claude/CLAUDE.md
@docs/research/nba-moneyline-accuracy-2026-11-29.md
@docs/AGENTS.md
@docs/ARCHITECTURE.md
@.codex/skills/develop-model-prediction/SKILL.md
@scripts/research/nba_moneyline_accuracy/common.py
@scripts/research/nba_moneyline_accuracy/features.py
@scripts/research/nba_moneyline_accuracy/study.py
@src/model_prediction/cli/forecast_nfl_moneyline_shadow.py
@src/model_prediction/models/learned_market.py

## Binding rules (from root CLAUDE.md and the TASK-SPEC; they apply to every task)

**Accuracy, not the market.**
- Judge only on winner-correct, Brier, log loss and calibration, over every settled game in the window.
- Never frame anything as beating the market, CLV or profit.
- Never write American odds in a doc, table or log line. Use percentages.
- The PickRequest `american_odds` field is internal. Fill it only through the existing `probability_to_american(ask)` helper, exactly as the NFL shadow logger does.

**Never do these:**
- run any `model_promotion` command
- edit the `champions:` map
- open `E:/model-prediction-runtime/auto_buyer_state.json` for writing
- edit `tests/test_validation.py`
- change the stable-seed `simulate_game` code or its pin test
- change `ELO_CONFIG` in `src/model_prediction/features/elo_ratings.py`. It is shared by every NBA model.

**Foreign files.** Other sessions own these uncommitted files, so never edit them:
- `src/model_prediction/portfolio/auto_executor.py`
- `src/model_prediction/display_names.py`
- `src/model_prediction/auto_buyer_worker.py`
- `src/model_prediction/portfolio/ncaab_paper_trial.py`
- untracked `src/model_prediction/portfolio/nba_ml_v6_paper_trial.py`
- `tests/test_nba_ml_v6_paper_trial.py`
- their modified tests
- `data/calibration/*.json`
- both CLAUDE.md files
- the other session's hunks inside `config/production.yaml`

Never run `git add -A`, `git add .`, `git stash`, `git reset`, `git checkout --` or `git restore` on any path you do not own. Never reformat a file you did not create.

**Point-in-time.**
- Challenger features use the same `store.games_before(sport, game_date)` cut as v5.
- Quotes are bounded to the candidate's own decision time.
- Use the same decision-time capture that v5's Flat pass already made. Never take a second `utc_now()` for the challengers.
- Fail closed with `NO_CALL_*` reason codes.

**Tests.**
- Micro-targeted only: `pytest <file> -o addopts='' -q` with `MODEL_PREDICTION_*` unset.
- Never run the whole suite.
- Run research tests in the live tree. They read repo-relative `data/processed/nba/games.jsonl`, which a worktree does not have.

**The live tree runs the scheduler.** The scheduled `ModelPrediction-Daily` job runs from this working tree (it showed Status: Running at planning time). Every edit under `src/` goes live at its next run, before any commit. So:
- every shared-code edit must keep the existing defaults bit for bit and be complete in one Edit;
- the `src/model_prediction/cli/forecast.py` hook is the last serving edit of the whole plan;
- revert-proofs are done in a detached worktree, never in the live tree.

**Commits.**
- Stage by explicit path only. Before staging a path, check that `git diff HEAD -- <path>` holds only this plan's hunks.
- Stage `config/production.yaml` through a patch built against HEAD and applied with `git apply --cached`.
- Before each commit, `git diff --cached --name-only` must show only this plan's paths.
- Do not use `--no-verify`. The pre-commit ruff hook briefly stashes and restores other sessions' unstaged files (repo precedent, `.planning/quick/261128-64i-ncaaf-research-model-build-261128/261128-64i-T1-NOTES.md`). So afterwards check that `git stash list` is empty and the foreign files are still modified.
- Format new Python files with `ruff format` before staging, so the hook rewrites nothing.
- End each commit message with the attribution trailer from the executor's own system attribution reminder.

**Command forms.**
- Paths in this plan are repo-root-relative, and every command assumes cwd `e:/MP` in Git Bash.
- Python: `env -u MODEL_PREDICTION_RUNTIME_ROOT -u MODEL_PREDICTION_LEDGER_AUTHORITY PYTHONPATH=src .venv/Scripts/python`.
- Ruff: `.venv/Scripts/ruff`.

## Interfaces traced during planning (confirm in Task 1; do not assume)

**What serves NBA moneyline today**
- `config/model.yaml` `models.NBA.production_artifact: config/models/nba-elo-trend-lr-v5.json` and `minimum_team_history_games: 8`.
- `src/model_prediction/cli/forecast.py::_forecast_learned_sport` (line ~4251) reads `model_config["production_artifact"]` and calls `build_learned_moneyline_slate` in `src/model_prediction/learned_forward.py`.
- The served home probability is `artifact.probability("moneyline", features)` (learned_forward ~line 848).

**v5's artifact (hash `4f4ad2d7dce2b4413a6956432457139a0c9ee122e361d45badb0549ab2723340`)**
- Features: `elo_probability`, `trend_gap`, `defensive_trend_gap`.
- `confidence_threshold`: 0.52544094.
- It has no `calibration` block and no top-level Elo keys.

**`learned_forward.build_learned_moneyline_slate`** (keyword-only arguments):
- Arguments: `sport, game_date, store, client, artifact_path, observed_at, minimum_history_games=50, minimum_team_history_games=10, leagues=None`.
- It builds Elo as `build_elo(history, key, offseason_regression=artifact.raw.get("offseason_regression"), offseason_gap_days=<artifact offseason_gap_days or 90>, home_advantage=artifact.raw.get("home_advantage"))`.
- `_slate_cache` is keyed on the artifact path.
- `_compute_features(...)` adds optional features only when `wanted` (the artifact's moneyline `feature_names`) lists them.

**Elo**
- `src/model_prediction/features/elo_ratings.py::build_elo(games, sport, offseason_regression=None, offseason_gap_days=90, home_advantage=None, team_priors=None, default_prior=DEFAULT_ELO)`.
- K comes only from `ELO_CONFIG[sport]["k"]`. For NBA: K 20, home advantage 70, offseason regression 0.35.

**Training rows**
- `validation.build_walk_forward_rows(store, sport, *, minimum_history_games=50, end_date=None)` calls `build_elo(history, sport)` at line ~393 with no overrides.
- `ValidationRow` is a dataclass and every field after `weather_available` has a default.

**Artifacts**
- `src/model_prediction/models/learned_market.py::LearnedMarketArtifact.probability` applies an optional moneyline `calibration` block: `identity` or `temperature`. Any other method raises ValueError.
- `artifact_hash(payload)` and `build_artifact(...)` use the same canonical form as `production_registry.compute_artifact_hash`.

**Registry and routing**
- `production_registry.ProductionModelRegistry.challengers_for(sport, market)` returns only routed, available entries that are not the champion (`_resolve_challenger_routes`).
- Only NCAAF code consumes it today. The production canary serves `registry.primary` only, which is WNBA and off-season.
- Shadow entries use the existing values `serving_status: shadow`, `evidence_status: unverified`, `replacement_priority: low`, `rollback_model: null` (precedent: `cfb-structural-v6.2`).
- The NBA challengers block is `NBA: {}` at HEAD.

**Callers of `_forecast_learned_sport`**
- `src/model_prediction/cli/daily.py` (the scheduled job) calls it directly: a main pass, then a Flat pass at line ~1135 with `flat_mode=True` and the Flat ledger as `ledger`.
- `run_forecast` calls it for the manual CLI: a main pass, then a `_flat_<sport>` pass at line ~6901.
- `forecast --sport nba` without `--log` runs the main pass only and writes nothing.
- `flat-forecast` forces `replace_today` and clears open Flat rows, so it is not a safe manual run.
- `_forecast_learned_sport` builds its return dict at line ~4795.

**The pattern to copy**
- `src/model_prediction/cli/forecast_nfl_moneyline_shadow.py`:
  - lazy `from . import forecast as _forecast`
  - `_load_exact_artifact_contract`
  - a parent-hash check (`NO_CALL_PARENT_ARTIFACT_HASH_MISMATCH`)
  - `match_executable_quote`
  - `_canonical_market_snapshot_lineage`
  - `evaluate_eligibility` with `_downgrade_unserved`
  - `_append_secondary_ledger` under `_LEDGER_LOCK`
  - `DuplicatePickError` treated as a skip
- It also has `without_moneyline_shadow_rows`, a coherence exclusion.

**Tests that constrain registration**
- `tests/test_model_naming.py::test_catalog_covers_production_registry` requires a `src/model_prediction/sports/naming.py::MODEL_CATALOG` descriptor for every registry entry.
- `tests/test_production_registry.py` lines ~105-119 pin 100 entries, 60 available and 40 disabled today. The target is 102 / 62 / 40.

**Display**
- `display_names._VERSION` shows the last version token of an id. The ids are chosen so their tokens (`v11`, `v5.1`) are distinct from v5's `v5`.

**Auto-buyer**
- It selects rows by exact model id, through `whitelisted_models` and cohort `model_id`.
- The live state lists no NBA whitelist model and neither new id. Cohorts: `nba-elo-trend-lr-v5` paper, `nba-anchor-v10` live/paper, and others.

**Grep baselines at planning time**
- `elo_logit_probability`, `top_band_logit_stretch`, `nba_moneyline_challenger` and both new ids: 0 in src, config and tests.
- The literal `"elo_k"`: 0 in `config/models`.
- `git diff --stat HEAD -- config/production.yaml`: 12 insertions, 26 deletions, all foreign (the other session's promote).
- The index is clean.
</context>

<tasks>

<task type="auto">
  <name>Task 1: Commit the research base, trace the serving and shadow mechanism, and pin the challenger spec before any fit</name>
  <files>docs/research/nba-moneyline-accuracy-2026-11-29.md, scripts/research/nba_moneyline_accuracy/common.py, scripts/research/nba_moneyline_accuracy/features.py, scripts/research/nba_moneyline_accuracy/build_rows.py, scripts/research/nba_moneyline_accuracy/study.py, tests/research/test_nba_moneyline_accuracy.py, scripts/research/nba_moneyline_accuracy/challengers_spec_261129.json, scripts/research/nba_moneyline_accuracy/challengers_spec_261129.sha256, .planning/quick/261129-mfu-nba-moneyline-shadow-challengers-retuned/261129-mfu-TRACE.md</files>
  <precondition>E:/model-prediction-runtime/research/nba_moneyline_accuracy/ holds rows_serving.jsonl (3,712 rows), frozen.json and holdout_results.json, and data/processed/nba/games.jsonl exists in the repo.</precondition>
  <read_first>scripts/research/nba_moneyline_accuracy/study.py, tests/research/test_nba_moneyline_accuracy.py, src/model_prediction/learned_forward.py (lines 641-1000), src/model_prediction/cli/forecast.py (lines 150-245, 4251-4816, 6663-6720, 6873-7020), src/model_prediction/cli/daily.py (lines 1030-1160), src/model_prediction/production_registry.py (lines 90-145, 700-835)</read_first>
  <action>
**A. Safety baseline.** Save these to the executor's scratchpad and summarise them in the TRACE file:
- `git status --short`, the foreign-file list;
- `git diff HEAD -- config/production.yaml`, the foreign production.yaml diff, expected `[HEAD=12+/26- EXPECT==12+/26-]`;
- `git stash list`, expected empty;
- `git diff --cached --name-only`, expected empty;
- the registry champions map as sorted JSON from `ProductionModelRegistry.load(PROJECT_ROOT).champions`;
- the entry, available and problem counts, expected `[HEAD=100/60/40]`.

If the index is not clean, stop and report: never commit other sessions' staged content.

**B. Research base commit.**
1. Run the existing research tests (`tests/research/test_nba_moneyline_accuracy.py`, `[HEAD=5 passed]`).
2. Run `ruff check` and `ruff format --check` on the four research scripts and that test file.
3. Stage exactly these six paths with `git add --`:
   - the doc
   - the four `.py` scripts
   - the research test

   `__pycache__` is gitignored.
4. Commit as `research(nba-ml-261129): commit the NBA moneyline accuracy study as the challenger base`.
5. Afterwards, check that `git stash list` is empty, every foreign path is still modified, and the foreign production.yaml diff is byte-identical to the saved copy.

**C. Trace (read-only).** Write `.planning/quick/261129-mfu-nba-moneyline-shadow-challengers-retuned/261129-mfu-TRACE.md`. Answer each question with file:line evidence, then state the conditional action the answer triggers for Tasks 2-4.

- **Q1, the served-probability path for NBA moneyline.** Trace model.yaml to the slate builder, to `artifact.probability`, to `candidate.model_probability`, to `PickRequest.model_probability`. Read the slate loop from line ~900 through candidate construction and confirm nothing else changes the NBA home probability. The WNBA availability branch is WNBA-only, and the market-residual probability is a separate field. Action if something else changes it: record it. B must then be defined on whatever the served value is, and Task 2 must say so.
- **Q2, the calibrator files.** Grep the consumers of `data/calibration/models/*.calibrator.json` and confirm none is on the learned moneyline serving path. Then run a read-only check: open `E:/model-prediction-runtime/ledgers/ledgers.db` with a `mode=ro` URI and compare every v5 NBA moneyline row, Main and Flat tiers separately, against `p_v5` in rows_serving.jsonl on the selected side. Record the joined count and the maximum gap for each tier. This closes the research's "Main rows not checked" item. Action if any tier's served value is not the raw regression: stop the plan after Task 1 and report. B's placement then needs an operator decision.
- **Q3, challenger route consumers.** Confirm that only NCAAF calls `challengers_for`, that the canary serves `primary` only, and that the route alone writes no NBA rows. Action: build the Flat logger in Task 4. If an NBA consumer already exists, use it instead and record why.
- **Q4, dispatch.**
  - Confirm that both `src/model_prediction/cli/daily.py`'s Flat pass and `run_forecast`'s `_flat_nba` pass reach `_forecast_learned_sport` with `flat_mode=True` and the Flat ledger.
  - Confirm that `forecast --sport nba` without `--log` writes nothing, and that `flat-forecast` forces `replace_today`.
  - Record the variable that holds the decision time in `_forecast_learned_sport` (`decision_observed_at`) and the `--force` per-candidate rule.
  - Action if the two dispatchers do not meet there: record the single point both reach and use it for the Task 4 hook.
- **Q5, the duplicate key.** Does the Flat ledger's duplicate key include the model id? Use code evidence in the ledger module plus a read-only SQL count of NBA or NFL moneyline events that carry more than one model id on Flat (precedent: `nfl-moneyline-margin-v1`). Action if the model id is not in the key: stop and report. Never change the ledger key.
- **Q6, coherence and retire steps.** Does any step on the NBA path, or at ledger append, read open rows on the same event and retire or block conflicting sides? Check `validate_cross_market_pick_coherence`, `_retire_conflicting_side_calls` and supersede calls. Action if one exists: Task 4 adds an exclusion helper modelled on `without_moneyline_shadow_rows` that filters only the two new ids, wired at that step.
- **Q7, replace and restore.** What do `_clear_today_open`, `_open_rows`, `_restore_unreplaced`, `_declined_slots` and `_evaluated_slots` do to non-champion ids on the NBA Flat tier, in both the scheduled and the manual path? Record whether challenger rows are expected to be re-logged on every run or kept from first sighting, with duplicates skipped. Either is acceptable; record which.
- **Q8, tests and lifecycle.**
  - List every core test that loads the real registry or enumerates its ids: `tests/test_production_registry.py`, `tests/test_model_naming.py`, `tests/test_model_lifecycle.py`, `tests/test_artifact_hash_verification.py`, `tests/test_production_canary.py`, `tests/test_nba_anchor_v10.py`, `tests/test_nba_anchor_v10_serving.py`, plus any foreign-modified test, such as `tests/test_display_names.py`.
  - Record what `model_lifecycle` and `qualification_registry` do once NBA moneyline gains a primary challenger.
  - Record what `production_registry` requires before a `json_artifact` entry counts as available.
- **Q9, the buyer and other sessions.**
  - Confirm from `src/model_prediction/portfolio/auto_executor.py` (read-only) that candidates are matched by exact model id.
  - Confirm, read-only, that neither new id appears in `E:/model-prediction-runtime/auto_buyer_state.json` `[HEAD=0 EXPECT==0]`.
  - Read the untracked `src/model_prediction/portfolio/nba_ml_v6_paper_trial.py` (another session's file, read-only) and record whether it would use challenger rows as per-game templates and whether it dedups per game.
  - Action: report only. Never edit either file.
- **Q10, ids and display.**
  - Grep config, src and tests, and run a read-only ledger count, for `nba-elo-logit-v11` and `nba-elo-topband-v5.1` `[HEAD=0 EXPECT==0]`.
  - Confirm `display_names._VERSION` yields `v11` and `v5.1`.
  - Confirm `"elo_k"` and `top_band_logit_stretch` are absent from `config/models` `[HEAD=0]`.
  - Action on a collision: pick a free id with a distinct version token, and use it everywhere in Tasks 2-4.
- **Q11, the hash convention.** Confirm that `learned_market.artifact_hash` and `production_registry.compute_artifact_hash` agree on the v5 artifact.

**D. Pin the spec before any fit.** Write `scripts/research/nba_moneyline_accuracy/challengers_spec_261129.json`. It fixes the following, which Claude chose under the TASK-SPEC's discretion:

- **ids:** `nba-elo-logit-v11` (A) and `nba-elo-topband-v5.1` (B).
- **Inputs, as sha256 hashes:**
  - rows_serving.jsonl (3,712 rows);
  - `config/models/nba-elo-trend-lr-v5.json` and its `artifact_hash`;
  - frozen.json and holdout_results.json. These two record the earlier C-family holdout read.
- **Windows:** train to 2025-06-22, validation to 2026-02-22, holdout after. These are v5's own windows, applied through `study.split_rows`.
- **A, the grid.** The widened grid is a superset of `study.ELO_GRID`:
  - K in {4, 6, 8, 10, 12, 16, 20, 24, 28}
  - home advantage in {30, 50, 70, 90, 110, 130}
  - offseason regression in {0.2, 0.35, 0.5, 0.65, 0.8, 1.0}

  That is 324 points.
- **A, the score.** Validation Brier of study's train-fit standardised logistic regression on `logit(elo)`. This is exactly study's `elo_score` procedure, with `common.logit` and its EPS of 1e-6. Ties go to the lower K, then the lower home advantage, then the lower regression.
- **A, the reproduction gate.** At the original 60 points, the scores must equal `frozen.json`'s `elo_params_validation_brier` to 6 decimals.
- **A, the edge rule.** Freeze the widened grid's validation optimum as A, because the operator asked for the retuned settings. If that optimum sits on the widened grid's edge, flag it prominently in every table and the addendum, and report C0_ELO (default settings: K 20, home advantage 70, regression 0.35) beside it as the fallback reference. Edge means K = 4 or 28, home advantage = 30 or 130, or regression = 0.2. Regression 1.0 is the parameter's natural maximum and does not count as an edge. There is no second widening. Also report the validation-Brier gap between the optimum and its nearest interior neighbour, so the reader can see how flat the surface is.
- **A, the holdout-read rule.**
  - If A's frozen settings equal (12, 90, 0.5), reuse study's recorded C1_TUNED holdout row with no new outcome read.
  - If they equal (20, 70, 0.35), reuse the recorded C0_ELO row.
  - Otherwise do one guarded read, labelled "second read of this holdout for the C family, non-blind".
- **A, the confidence threshold.** `learned_market.learn_confidence_threshold` on validation, with the `target_hit_rate` and `minimum_calls` taken from v5's own artifact training block. If that block lacks them, use v5's threshold and record it.
- **B, the form.** Fold to the favoured side: q = max(p, 1-p). When q >= t, set logit(q') = logit(t) + s*(logit(q) - logit(t)). Below t the map is the identity. It is symmetric, so f(1-p) = 1 - f(p).
- **B, the threshold grid.** t in {0.70, 0.72, 0.74, 0.76, 0.78, 0.80}. Skip any t whose train band holds fewer than 50 rows.
- **B, the fit.** s is fit on train band rows by minimising log loss, bounded to [0.25, 4.0].
- **B, the selection.** t is chosen by validation Brier over all validation games, ties to the higher t. If no t lowers validation Brier against v5, B is still frozen at the best t and labelled "no validation gain", because the operator asked for both.
- **Comparison:**
  - candidate minus v5, with `common.paired_block_bootstrap`: 4,000 draws, seed 261129, resampling dates;
  - 95% intervals, plus Holm over the challengers newly read on the holdout;
  - metrics: winner-correct, Brier, log loss, calibration slope, ECE and favourite-band reliability;
  - every grid point and every t reported, losers included;
  - no market input in any metric.
- **Disclosures.** The holdout is not blind for A or B, because v5's qualification block showed its top band (see the doc, section 2).
- **Forward rule (descriptive pin only).**
  - Window: NBA games after 2026-11-28, scored by point-in-time replay over all settled games and cross-checked against the Flat rows' served probabilities.
  - When: once 400 or more such games have settled.
  - Criterion: the 95% interval of the Brier difference excludes zero in the good direction, and log loss has the same sign.
  - This informs a future operator decision only. It never triggers a promotion.

Write `challengers_spec_261129.sha256` in `sha256sum` format. Commit the spec, its sha file and TRACE.md by explicit path as `research(nba-ml-261129): PIN challenger spec and serving trace before any fit`. Run the same post-commit checks as in B.

Make no edit under `src/` or `config/` in this task.
  </action>
  <verify>
    <automated>env -u MODEL_PREDICTION_RUNTIME_ROOT -u MODEL_PREDICTION_LEDGER_AUTHORITY PYTHONPATH=src .venv/Scripts/python -m pytest tests/research/test_nba_moneyline_accuracy.py -o addopts='' -q && (cd scripts/research/nba_moneyline_accuracy && sha256sum -c challengers_spec_261129.sha256) && git log -2 --name-only --format='%h %s' && STASH="$(git stash list)" && test -z "$STASH"</automated>
  </verify>
  <done>
- Two commits exist: the research base (6 paths) and the PIN (3 paths), and nothing else is in them.
- TRACE.md answers Q1-Q11 with evidence and the conditional action each answer triggers.
- The spec's sha checks out.
- `git stash list` is empty `[EXPECT==0]`, and the foreign production.yaml diff is unchanged (12+/26-).
- If Q2 or Q5 hit a stop condition, the executor stops after this task and reports.
  </done>
</task>

<task type="auto" tdd="true">
  <name>Task 2: Shared transform and Elo K plumbing, validation-only tuning of both challengers, one guarded holdout read, and the research addendum</name>
  <files>src/model_prediction/models/learned_market.py, src/model_prediction/features/elo_ratings.py, scripts/research/nba_moneyline_accuracy/challengers.py, tests/test_nba_moneyline_challengers.py, tests/research/test_nba_moneyline_accuracy.py, docs/research/nba-moneyline-accuracy-2026-11-29.md</files>
  <read_first>.planning/quick/261129-mfu-nba-moneyline-shadow-challengers-retuned/261129-mfu-TRACE.md, scripts/research/nba_moneyline_accuracy/challengers_spec_261129.json, scripts/research/nba_moneyline_accuracy/study.py, scripts/research/nba_moneyline_accuracy/common.py, src/model_prediction/models/learned_market.py, src/model_prediction/features/elo_ratings.py, tests/test_learned_market.py, tests/test_elo_ratings.py</read_first>
  <behavior>
- `top_band_logit_stretch(p, threshold, stretch)`:
  - It is the identity whenever max(p, 1-p) < threshold, bit for bit.
  - It is continuous at the threshold and monotone in p for stretch > 0.
  - It is symmetric: f(1-p) = 1 - f(p).
  - stretch 1.0 is the identity everywhere.
  - stretch > 1 moves a top-band favourite further from 0.5.
- `LearnedMarketArtifact.probability`:
  - A moneyline `calibration` block of `{method: top_band_logit_stretch, threshold, stretch}` returns `top_band_logit_stretch` of the raw logistic probability.
  - A threshold outside (0.5, 1), or stretch <= 0, raises ValueError (fail closed).
  - An artifact with no calibration block returns exactly what it returned before, checked on the real v5 artifact over a grid of feature vectors.
  - The temperature and identity paths are unchanged.
- `build_elo(..., k=None)`:
  - With `k=None` it gives ratings identical to before for every sport tested (nba, wnba, generic).
  - `k=20.0` equals the default for nba.
  - `k=12.0` gives different ratings on a non-trivial history.
- `elo_logit(p)` equals `common.logit` (EPS 1e-6) on a grid that includes 0 and 1.
- `ELO_LOGIT_PROBABILITY_FEATURE == 'elo_logit_probability'`.
- `scripts/research/nba_moneyline_accuracy/challengers.py`:
  - It refuses to run when the spec's sha256 does not match.
  - `validate` reads no outcome dated after 2026-02-22. Scrambling holdout outcomes leaves every frozen value unchanged.
  - `holdout` refuses a second run.
  - The widened grid is a strict superset of `study.ELO_GRID`.
  - B's stretch fit uses train rows only. Scrambling validation and holdout outcomes leaves s unchanged for a fixed t.
- Research twin: on a synthetic history, `features.elo_walk(k=12, home_advantage=90, offseason_regression=0.5)` equals `build_elo(k=12, home_advantage=90, offseason_regression=0.5)` rebuilt per prior date to 1e-9. The existing research test covers defaults only.
  </behavior>
  <action>
**Preconditions from TRACE.** Q1 and Q2 must show that the served v5 probability is the raw logistic regression on both tiers; otherwise the executor has already stopped. Q10's ids are used verbatim.

**RED.**
1. Write the core tests from `<behavior>` into a new `tests/test_nba_moneyline_challengers.py`, covering the transform, the artifact calibration branch, `build_elo` k and `elo_logit`.
2. Append the research tests to `tests/research/test_nba_moneyline_accuracy.py`. Reuse its `_load` helper; give `challengers` a tmp output directory through monkeypatch so the real result files are never touched.
3. Run both files and confirm they fail for the expected missing-symbol reasons.

**GREEN: library pieces.** Each is one additive edit, inert for every existing caller, because the scheduled job runs this tree.

1. In `src/model_prediction/models/learned_market.py`:
   - Add the constant `TOP_BAND_LOGIT_STRETCH_METHOD = "top_band_logit_stretch"`.
   - Add a pure `top_band_logit_stretch(probability: float, threshold: float, stretch: float) -> float` implementing the pinned form. Clamp to the module's existing [1e-6, 0.999999] range and validate its parameters.
   - Add one `elif method == TOP_BAND_LOGIT_STRETCH_METHOD` branch in `probability()`. Leave the identity and temperature branches and the unknown-method ValueError untouched.
   - Comment why: B's recalibration must live where the served probability is computed (TRACE Q1/Q2), and one function is shared by the research fit and serving.
2. In `src/model_prediction/features/elo_ratings.py`:
   - Add a keyword `k: float | None = None` to `build_elo`. The `EloBook` gets `config["k"]` when k is None, else `float(k)`. Do not touch `ELO_CONFIG`.
   - Add `ELO_LOGIT_PROBABILITY_FEATURE = "elo_logit_probability"` and a pure `elo_logit(probability: float) -> float`, the log-odds with the 1e-6 clamp matching `common.logit`, so research predictions reproduce exactly.

**GREEN: `scripts/research/nba_moneyline_accuracy/challengers.py`** (research only):
- Imports `study`, `common` and `features` from its own directory, and `top_band_logit_stretch` from `model_prediction.models.learned_market` (the single implementation).
- Module names collide across research suites. Other research tests put their own `common` and `features` on `sys.path`, as the `_load` docstring in `tests/research/test_nba_moneyline_accuracy.py` warns. So in the research tests, load `challengers` and its siblings through that `_load` helper under unique module names. Inside the script, insert its own directory at the front of `sys.path` before importing its siblings, so they resolve to this study's files when it is run as a script.
- Every subcommand first checks the spec sha256 and exits non-zero on a mismatch.
- Results go to `common.OUT` (`E:/model-prediction-runtime/research/nba_moneyline_accuracy/`).

**Subcommand `validate`:**
1. Load rows with `study.load_rows()`, which keeps its incremental-Elo gate, and split them with `study.split_rows()`.
2. Run A's reproduction gate: rescore the original 60 points and compare against frozen.json to 6 decimals. Abort on failure.
3. Score all 324 points with the pinned procedure, using `features.elo_walk` plus `study.Fitted` on train and Brier on validation.
4. Apply the tie rule and the edge flag. The optimum is frozen even on an edge, with C0_ELO reported beside it.
5. For the frozen A setting, record the raw-space coefficients from `Fitted.coefficients()`, the learned confidence threshold and its selection block, and the train and validation predictions.
6. B: for each t, fit s on the train band, score validation Brier, select t by the pinned rule, and record every t: n, s and validation Brier.
7. Compute validation comparisons against v5 for A-final, B, C0_ELO and C1_TUNED with `common.paired_block_bootstrap`, labelled in-sample for selection.
8. Write `challengers_frozen.json` and `challengers_validation.json` and print a summary.
9. Before writing, assert that the latest date of any outcome read is no later than 2026-02-22.

**Subcommand `holdout`:**
1. Refuse if `challengers_holdout.json` exists. Exit through a `SystemExit` whose message contains the exact text `refusing a second run`, matching `scripts/research/nba_moneyline_accuracy/study.py`, because the Task 2 verify matches that text.
2. Load the frozen settings.
3. A:
   - If the frozen setting equals a recorded study candidate's setting (C1_TUNED or C0_ELO), copy that recorded holdout row from holdout_results.json and read no holdout outcome for A.
   - Assert that A's holdout predictions equal the corresponding study predictions within 1e-9. Recompute those predictions from study's frozen settings; this uses no outcomes.
   - Otherwise compute A's row and label it a second read.
4. B: compute its row, the first read for B.
5. For each newly read challenger, compute:
   - the paired bootstrap against v5, with 95% intervals and Holm across the newly read set;
   - the regular-season-only rows;
   - calibration slope, ECE, and favourite-band reliability (the 80%+ band especially), for v5, A and B.
6. Include the recorded C0_ELO, C1_TUNED and A1_PLATT holdout rows for context, labelled "previously read".
7. Write `challengers_holdout.json`, plus `challengers_holdout_rows.jsonl` holding event_id, date, p_v5, p_A, p_B and outcome per holdout game. Print a summary.

**Run.** Run `validate` once, inspect it, then run `holdout` once. If any gate in `validate` fails, do not run `holdout`; report instead. A failing validation result is not a gate. Losers are reported, not hidden.

**Docs addendum, part 1.** Append `## 8. Addendum 2026-11-29: two shadow challengers` to `docs/research/nba-moneyline-accuracy-2026-11-29.md`, written in the doc's existing voice. Cover:
- the pin (spec sha and commit);
- the widened-grid result: chosen setting, edge flag, the gap to its nearest interior neighbour, the C1_TUNED and C0_ELO validation Brier beside it, and where the full 324-point table lives;
- B's t table (t, train band n, s, validation Brier);
- the validation table and the holdout table, each against v5 with 95% intervals and Holm, previously read rows labelled;
- the top-band reliability before and after;
- a verdict per challenger in the doc's own taxonomy (established, inconclusive, rejected, not verified);
- the non-blind and second-read disclosures;
- the forward rule;
- a reproduction block with the new commands.

Accuracy metrics only and percentages only. Nothing about the market or profit.

**Commit.**
1. Run ruff check and ruff format --check on the touched `.py` files. Run `ruff format` only on the new `scripts/research/nba_moneyline_accuracy/challengers.py` and the new `tests/test_nba_moneyline_challengers.py`.
2. Stage the six paths explicitly and commit as `research(nba-ml-261129): validation-only tuning, top-band transform, Elo K override and one guarded holdout read`. Run the post-commit stash and foreign checks.

**Worktree proof.**
1. Create a detached worktree at the new commit in the scratchpad.
2. Confirm `model_prediction.__file__` resolves inside the worktree.
3. Run `tests/test_nba_moneyline_challengers.py`, `tests/test_learned_market.py` and `tests/test_elo_ratings.py`.
4. Revert-proof R1: in the worktree copy only, make the new calibration branch return the raw probability unchanged. Run the B transform tests and record that they fail. Restore with `git -C <worktree> checkout -- src/model_prediction/models/learned_market.py` and record that they pass.
5. Revert-proof R2: in the worktree only, make `build_elo` ignore `k`. Record that the k test fails, then that it passes once restored.
6. Remove the worktree.
  </action>
  <verify>
    <automated>env -u MODEL_PREDICTION_RUNTIME_ROOT -u MODEL_PREDICTION_LEDGER_AUTHORITY PYTHONPATH=src .venv/Scripts/python -m pytest tests/test_nba_moneyline_challengers.py tests/test_learned_market.py tests/test_elo_ratings.py -o addopts='' -q && env -u MODEL_PREDICTION_RUNTIME_ROOT -u MODEL_PREDICTION_LEDGER_AUTHORITY PYTHONPATH=src .venv/Scripts/python -m pytest tests/research/test_nba_moneyline_accuracy.py -o addopts='' -q && .venv/Scripts/ruff check src/model_prediction/models/learned_market.py src/model_prediction/features/elo_ratings.py scripts/research/nba_moneyline_accuracy/challengers.py tests/test_nba_moneyline_challengers.py tests/research/test_nba_moneyline_accuracy.py && test -f E:/model-prediction-runtime/research/nba_moneyline_accuracy/challengers_holdout.json && ( env -u MODEL_PREDICTION_RUNTIME_ROOT -u MODEL_PREDICTION_LEDGER_AUTHORITY .venv/Scripts/python scripts/research/nba_moneyline_accuracy/challengers.py holdout 2>&1; true ) | grep -q "refusing a second run"</automated>
  </verify>
  <done>
- Both challengers are frozen from validation only, under the pinned rules, and the branch that fired is recorded.
- The holdout was read once at most: A only if its setting is new, B once. The second run is refused.
- Every candidate, loser or not, is in the result JSONs and the addendum, with paired bootstrap 95% intervals against v5.
- The library edits leave every existing default bit-identical.
- R1 and R2 revert-proofs are recorded with real test output.
- One commit holds only the six paths, and the stash list is empty.
  </done>
</task>

<task type="auto" tdd="true">
  <name>Task 3: Train/serve plumbing for the log-odds feature, the two hash-verified artifacts with reproduction gates, and registration through the challengers route</name>
  <files>src/model_prediction/learned_forward.py, src/model_prediction/validation.py, scripts/research/nba_moneyline_accuracy/challengers.py, config/models/nba-elo-logit-v11.json, config/models/nba-elo-topband-v5.1.json, config/production.yaml, src/model_prediction/sports/naming.py, tests/test_production_registry.py, tests/test_nba_moneyline_challengers.py</files>
  <read_first>.planning/quick/261129-mfu-nba-moneyline-shadow-challengers-retuned/261129-mfu-TRACE.md, E:/model-prediction-runtime/research/nba_moneyline_accuracy/challengers_frozen.json, src/model_prediction/learned_forward.py (lines 60-130, 641-730), src/model_prediction/validation.py (lines 60-140, 364-400 and where rows are constructed), tests/test_learned_forward.py (stub client and first slate test), tests/test_production_registry.py (lines 95-130), tests/test_model_naming.py, src/model_prediction/sports/naming.py (the NBA descriptors near nba-anchor-v10), config/production.yaml (the nba-elo-trend-lr-v5 entry, allowed_models, artifact_map, the challengers block)</read_first>
  <behavior>
- **Serving.** `build_learned_moneyline_slate` passes `k=artifact.raw.get("elo_k")` to `build_elo`. For an artifact without `elo_k` (every existing one), the Elo and the probabilities are unchanged.
- **Feature.** `_compute_features` emits `elo_logit_probability = elo_logit(elo_prob)` only when the artifact lists it, and emits nothing new otherwise.
- **Training rows.** `build_walk_forward_rows(..., elo_k=None, elo_home_advantage=None, elo_offseason_regression=None)` keeps every existing field identical to before. Each row's new `elo_logit_probability` equals `elo_logit(row.elo_probability)`.
- **Parity.** On a synthetic store, the validation row and the serving feature for the same scheduled game, under the same overridden Elo settings (K 12, home advantage 90, regression 0.5), are equal to 1e-12. With the k passthrough removed they differ. Use the stub-client pattern from `tests/test_learned_forward.py`.
- **A's cap.** A's artifact serves more than 0.84 for a home side whose `elo_probability` is 0.92. v5's formula cannot exceed about 0.84, which is the defect the research found.
- **B's artifact.**
  - Its moneyline block, minus `calibration`, equals v5's moneyline block exactly.
  - Its `parent_artifact_hash` equals v5's `artifact_hash`.
  - Its probability equals `top_band_logit_stretch(v5 probability)` on test vectors, and equals v5 exactly on mid-band vectors.
- **Both artifacts** load through `LearnedMarketArtifact.load`, and `production_registry.compute_artifact_hash` matches their embedded hash.
- **Registry.**
  - 102 entries, 62 available, 40 disabled.
  - `challengers_for('NBA', 'moneyline')` returns `[nba-elo-logit-v11, nba-elo-topband-v5.1]`.
  - `champion('NBA', 'moneyline')` is still `nba-elo-trend-lr-v5`.
  - There is no NBA item in `challenger_problems`.
  - The champions map equals Task 1's saved baseline.
  </behavior>
  <action>
**RED.** Add the behaviour tests to `tests/test_nba_moneyline_challengers.py`. Update `tests/test_production_registry.py`:
- pins 100 to 102 and 60 to 62, with 40 unchanged;
- one dated comment line per new entry, in the file's existing style;
- a test for the NBA route and the unchanged champion.

Run them and confirm they fail.

**GREEN: serving and training mirror.** Each edit is complete and additive, because the live scheduler runs this tree.

1. In `src/model_prediction/learned_forward.py`:
   - Add `k=artifact.raw.get("elo_k")` to the existing `build_elo` call in `build_learned_moneyline_slate`.
   - In `_compute_features`, add a branch gated on `ELO_LOGIT_PROBABILITY_FEATURE in wanted` that sets the feature to `elo_logit(elo_prob)`. Use the `elo_prob` already chosen there.
   - Comment the shadow-feature pattern: the branch stays inert until an artifact's `feature_names` lists it.
2. In `src/model_prediction/validation.py`:
   - Grep first for any code that serialises, hashes or field-enumerates `ValidationRow` (`asdict`, field lists, caches, row hashes). If a cache or hash would change for existing callers, stop and report rather than proceed.
   - Then add `elo_logit_probability: float = 0.0` as the last `ValidationRow` field.
   - Add keyword-only `elo_k`, `elo_home_advantage` and `elo_offseason_regression`, all defaulting to None, to `build_walk_forward_rows`, passed to `build_elo` as `k`, `home_advantage` and `offseason_regression`. With all three None, the call is exactly today's `build_elo(history, sport)`.
   - Set `elo_logit_probability = elo_logit(elo_probability)` wherever rows are constructed.
   - Leave `tests/test_validation.py` untouched.

**GREEN: the `artifacts` subcommand of `scripts/research/nba_moneyline_accuracy/challengers.py`.** It takes `--check` (gates only, no write) and `--write`.

A artifact:
- Build it with `learned_market.build_artifact` (sport `nba`, model_version `nba-elo-logit-v11`).
- Moneyline block: `feature_names [elo_logit_probability]`, the frozen raw-space coefficient and intercept at full float precision, the learned `confidence_threshold`, `positive_class home`.
- Training block: fit, threshold-selection and holdout windows with observation counts, the frozen Elo settings, the spec sha, the research doc path, `market_inputs_used: false`.
- Qualification block: `qualified: false`, plus the validation and holdout numbers and the verdict from `challengers_holdout.json`.
- Then add the top-level keys `elo_k`, `home_advantage`, `offseason_regression` and `offseason_gap_days: 90`, and recompute `artifact_hash` with `learned_market.artifact_hash`.

B artifact:
- Deep-copy v5's JSON and set:
  - `model_version` to `nba-elo-topband-v5.1`;
  - `parent_model_version` to `nba-elo-trend-lr-v5`;
  - `parent_artifact_hash` to v5's hash;
  - the moneyline `calibration` to `{method: top_band_logit_stretch, threshold: t, stretch: s}`.
- Replace `qualification` with B's research block (`qualified: false`).
- Add a `recalibration` sub-block under `training`: s fit on train, t chosen on validation, the spec sha.
- Recompute the hash.

Gates (exit non-zero on any failure):
- **G1:** both artifacts load, and the two hash functions agree.
- **G2:** `validation.build_walk_forward_rows(FeatureStore(<repo data root>), "nba", end_date="2026-11-29", elo_k=K, elo_home_advantage=H, elo_offseason_regression=R)` reproduces `features.elo_walk(K, H, R)` on all 3,712 rows to 1e-9. This takes about 40 seconds.
- **G3:** A's `artifact.probability` over those rows' `elo_logit_probability` equals the A predictions that `scripts/research/nba_moneyline_accuracy/challengers.py validate` recorded, to 1e-9.
- **G4:** B's `artifact.probability` over v5's three features equals `top_band_logit_stretch(p_v5)` and the recorded holdout-run B predictions to 1e-12. On rows below the band, it equals v5's artifact probability exactly.
- **G5:** B's moneyline block minus `calibration` equals v5's.

Run `--check`, then `--write`. Write each JSON in the same layout as `config/models/nba-elo-trend-lr-v5.json`. After writing, run `--check` again.

**Registration (working tree, scoped Edits only, no reformatting).**

1. `config/production.yaml`: insert two `models:` entries right after the `nba-elo-trend-lr-v5` entry's note, each with:
   - `model_id`
   - `sport: NBA`
   - `market: moneyline`
   - `implementation: json_artifact`
   - `artifact: config/models/<id>.json`
   - `enabled: true`
   - `serving_status: shadow`
   - `evidence_status: unverified`
   - `replacement_priority: low`
   - `rollback_model: null`
   - a `note:` giving:
     - the quick id 261129-mfu;
     - what the challenger is;
     - its holdout verdict and deltas;
     - "Flat-only shadow challenger, never champion, never Main, never the auto-buyer; promotion is a separate governed model_promotion decision";
     - for B, the parent-hash binding.

   Put provenance in `note:` and not in YAML comments, because the other session's promote stripped comments. Also:
   - add both ids to `allowed_models` after `nba-elo-trend-lr-v5`;
   - add both to `artifact_map` after `nba-elo-trend-lr-v5`;
   - replace `NBA: {}` under `challengers:` with an NBA mapping whose `moneyline` is the two-item list, A then B.

   Touch no other line, the `champions:` map included.
2. `src/model_prediction/sports/naming.py`: add a `MODEL_CATALOG` descriptor for each id, after `nba-anchor-v10`. Use the field conventions `test_model_naming` checks: `standard_name` like `nba-moneyline-elo-logit-v11` and `nba-moneyline-elo-topband-v5.1`, a human-readable `display_name`, and a one-line description that says "shadow challenger".

**Tests to run.**
- `tests/test_nba_moneyline_challengers.py`
- `tests/test_learned_forward.py`
- `tests/test_elo_ratings.py`
- the single node `tests/test_validation.py::test_train_serve_parity_for_v9_features`
- `tests/test_production_registry.py`, `tests/test_model_naming.py`, `tests/test_model_lifecycle.py`, `tests/test_artifact_hash_verification.py`, `tests/test_production_canary.py`
- every NBA test TRACE Q8 listed (at least `tests/test_nba_anchor_v10.py` and `tests/test_nba_anchor_v10_serving.py`)
- every foreign-modified test that Q8 found enumerating registry ids, run read-only. If one fails solely because of the new ids, do not edit it. Record it for the report.

**Commit** (the scheduler-safety step comes first):
1. Check `schtasks //query //tn ModelPrediction-Daily //fo list`. If its Status is Running, wait for it to finish, bounded to 30 minutes. The pre-commit hook briefly stashes the foreign production.yaml hunks.
2. Confirm `git diff --cached --name-only` is empty.
3. Build the production.yaml patch against the current HEAD:
   - copy `git show HEAD:config/production.yaml` to the scratchpad twice, as head and own;
   - apply the identical registration edits to the own copy with the Edit tool;
   - write a unified diff with labels a/config/production.yaml and b/config/production.yaml;
   - run `git apply --cached --check`, then `git apply --cached`;
   - confirm `git diff --cached -- config/production.yaml` shows only own hunks;
   - confirm `git diff -- config/production.yaml` (index against working tree) equals the saved foreign diff.
4. Stage the other eight paths explicitly. Each is clean at HEAD per Task 1; recheck with `git diff HEAD -- <path>`.
5. Run ruff check and ruff format --check on the staged `.py` files.
6. Commit as `feat(nba-ml-261129): log-odds Elo feature, per-artifact Elo K, two shadow challenger artifacts and their challengers route`.
7. Post-commit:
   - the stash list is empty;
   - the foreign files are still modified;
   - `git diff HEAD -- config/production.yaml` is byte-equal to Task 1's saved foreign diff;
   - the champions JSON equals the baseline.

**Worktree proof.**
1. Create a detached worktree at the commit.
2. Run the core tests listed above.
3. Revert-proof R3: drop the `k=` passthrough in the worktree's copy of `src/model_prediction/learned_forward.py`. Record that the parity and passthrough test fails, restore it, and record that it passes.
4. Revert-proof R4: make the worktree's `elo_logit_probability` branch emit raw `elo_prob`. Record that the parity and cap tests fail, then that they pass once restored.
5. Remove the worktree.
  </action>
  <verify>
    <automated>env -u MODEL_PREDICTION_RUNTIME_ROOT -u MODEL_PREDICTION_LEDGER_AUTHORITY PYTHONPATH=src .venv/Scripts/python -m pytest tests/test_nba_moneyline_challengers.py tests/test_learned_forward.py tests/test_elo_ratings.py "tests/test_validation.py::test_train_serve_parity_for_v9_features" tests/test_production_registry.py tests/test_model_naming.py tests/test_model_lifecycle.py tests/test_artifact_hash_verification.py tests/test_production_canary.py -o addopts='' -q && env -u MODEL_PREDICTION_RUNTIME_ROOT -u MODEL_PREDICTION_LEDGER_AUTHORITY PYTHONPATH=src .venv/Scripts/python scripts/research/nba_moneyline_accuracy/challengers.py artifacts --check && env -u MODEL_PREDICTION_RUNTIME_ROOT -u MODEL_PREDICTION_LEDGER_AUTHORITY PYTHONPATH=src .venv/Scripts/python -c "from model_prediction.production_registry import ProductionModelRegistry as R; from model_prediction.config import PROJECT_ROOT as P; r=R.load(P); assert (len(r.entries),len(r.available_entries()),len(r.problem_entries()))==(102,62,40); assert [e.model_id for e in r.challengers_for('NBA','moneyline')]==['nba-elo-logit-v11','nba-elo-topband-v5.1']; assert r.champion('NBA','moneyline').model_id=='nba-elo-trend-lr-v5'; assert not [p for p in r.challenger_problems if 'NBA' in p]; print('registry ok')"</automated>
  </verify>
  <done>
- Both artifacts exist, are hash-verified, and pass G1-G5.
- Train/serve parity holds for `elo_logit_probability` and the per-artifact K, and every existing default is unchanged.
- Both challengers are registered, available and routed `[HEAD=100/60/40 EXPECT==102/62/40]`, with v5 still champion and the champions map byte-equal to the baseline.
- R3 and R4 revert-proofs are recorded.
- One commit holds only the nine paths, with production.yaml staged through the HEAD-based patch. The foreign production.yaml diff is unchanged.
  </done>
</task>

<task type="auto" tdd="true">
  <name>Task 4: Flat-only challenger logger and its forecast hook (last serving edit), commit, and evidence that both run in shadow</name>
  <files>src/model_prediction/cli/forecast_nba_moneyline_challengers.py, src/model_prediction/cli/forecast.py, tests/test_nba_moneyline_challengers.py, docs/research/nba-moneyline-accuracy-2026-11-29.md, .planning/quick/261129-mfu-nba-moneyline-shadow-challengers-retuned/261129-mfu-SUMMARY.md</files>
  <read_first>.planning/quick/261129-mfu-nba-moneyline-shadow-challengers-retuned/261129-mfu-TRACE.md (Q4-Q7, Q9), src/model_prediction/cli/forecast_nfl_moneyline_shadow.py, src/model_prediction/cli/forecast.py (lines 100-245, 4251-4460, 4530-4816), src/model_prediction/learned_forward.py (LearnedForwardCandidate fields, match_executable_quote at ~line 985)</read_first>
  <behavior>
- **What gets logged.** `log_nba_moneyline_challengers` writes one row per priced game per routed challenger:
  - only to the Flat ledger passed in, with `model_version` equal to the challenger id and `model_artifact_hash` equal to that artifact's hash;
  - with eligibility downgraded to paper through `_downgrade_unserved`;
  - never to the Main ledger.
- **Skips and blocks.**
  - A game with no timestamp-valid executable quote is skipped with `NO_CALL_MONEYLINE_QUOTE_UNAVAILABLE`.
  - A duplicate is skipped as `duplicate` and is not counted as logged. `_append_secondary_ledger` (src/model_prediction/cli/forecast.py ~line 6631) returns None for a new row and the existing pick id on a duplicate; it does not raise. So classify on its return value, and test that a duplicate on a re-run is not counted. The NFL shadow logger counts these as logged; do not copy that.
  - An empty route logs nothing and returns `no_challengers_routed`.
  - B with a `parent_artifact_hash` that differs from the current champion artifact's hash is blocked with `NO_CALL_PARENT_ARTIFACT_HASH_MISMATCH` and logs nothing. A still logs.
  - An exception inside one challenger leaves the other's rows in place and returns an error status for that challenger.
- **The wrapper.** `run_nba_moneyline_challengers_best_effort` never raises.
- **The hook.** After the hook in `_forecast_learned_sport`, the v5 Flat result keeps every pre-existing key and value even when the challenger logger raises. Only the new `moneyline_challengers` key is added, and only in NBA flat mode with logging on.
- **Decision time.** The challengers use the same decision-time capture v5's pass used; no second `utc_now()` is taken. Under `--force`, the per-candidate event-start-minus-one-second rule mirrors v5's.
- **Coherence.** If TRACE Q6 found a coherence or retire step, a challenger row never blocks or retires a v5, spread or total row.
  </behavior>
  <action>
**RED.** Add the logger and hook tests to `tests/test_nba_moneyline_challengers.py`. Use a fake Flat ledger object and monkeypatch `build_learned_moneyline_slate`, `match_executable_quote` and the registry load. Follow `tests/test_learned_forward.py`'s stub style. Run them and confirm they fail.

**GREEN: `src/model_prediction/cli/forecast_nba_moneyline_challengers.py`.** This is a new module copying `forecast_nfl_moneyline_shadow.py`: lazy `from . import forecast as _forecast`, and the module docstring explains why it exists (TRACE Q3: the route alone produces no NBA rows).

1. Read-only `nba_moneyline_challenger_slates(*, args_date, config, observed_at)`:
   - Load `ProductionModelRegistry.load(PROJECT_ROOT)` once.
   - For each entry in `challengers_for("NBA", "moneyline")`, call `_forecast._load_exact_artifact_contract(model_id)`.
   - If the artifact carries `parent_artifact_hash`, load the current champion's exact artifact and require a hash match; otherwise the entry is blocked.
   - Build the slate with `build_learned_moneyline_slate`. Use the same store (`FeatureStore(Path(ledger_path(config)).parent)`), an `ESPNClient()`, `observed_at`, and `minimum_team_history_games` from `config["models"]["NBA"]` that v5's pass uses.
   - Wrap each challenger in its own try/except.
   - Return per-challenger dicts: model_id, status, reason, candidates.
2. `log_nba_moneyline_challengers(*, args_date, config, registry, bans, flat_ledger, observed_at, force=False, data_root=None)`. When `data_root` is None, resolve it from config as `Path(ledger_path(config)).parent`, exactly as `_forecast_learned_sport` does:
   - Quote: `match_executable_quote(data_root, "nba", args_date, candidate)`. The candidate's own `model_input_snapshot` bounds the quote to decision time.
   - Lineage: `_canonical_market_snapshot_lineage`.
   - Build the `PickRequest` with the field set the NFL shadow uses, plus `elo_probability`, `trend_gap` and `defensive_trend_gap` from `feature_basis` when present:
     - `calibration_method`: `learned_lr` for A and `top_band_logit_stretch` for B;
     - `risks`: "Shadow challenger, Flat only; accuracy evidence for a possible future operator decision; never Main, never the auto-buyer".
   - `request.validate` uses the v5 decision-time rule.
   - Under `_forecast._LEDGER_LOCK`: `evaluate_eligibility` with Flat exposure, then `_downgrade_unserved`, then `_append_secondary_ledger(flat_ledger, request, eligibility, now, "nba_moneyline_challenger:flat_ledger")`.
   - A None return is a logged row. A pick-id return is a `duplicate` skip, with the existing pick id recorded. A ValueError is a skip with its reason.
   - Return `{model_id: {status, logged, logged_event_ids, skipped}}`.
3. `run_nba_moneyline_challengers_best_effort(**kwargs)` calls the logger. It catches every exception, logs it with `_logger.warning(..., exc_info=True)`, and returns `{"status": "error", "reason": ...}`.
4. If TRACE Q6 found a coherence or retire step, add the exclusion helper modelled on `without_moneyline_shadow_rows`, filtering only the two ids, and wire it at exactly that step. Otherwise add nothing there.
5. Run `ruff format` on the new module.

**Live, read-only preview, before the hook.**
1. Run `nba_moneyline_challenger_slates` on today's real NBA slate in Eastern time, using the runtime root the scheduled worker uses. Find it from TRACE or `run_supervisor`'s worker env, else use `E:/model-prediction-runtime`. If today's games have all started, use tomorrow's slate.
2. Alongside, call `build_learned_moneyline_slate` with v5's artifact.
3. Print one line per game: teams, start time in Eastern, v5, A and B home-win probability as percentages, and the challenger statuses. Save the output to the scratchpad and quote it in the SUMMARY.
4. Then run a scratch-ledger write. Call `log_nba_moneyline_challengers` with `flat_ledger` set to a `MultiSportPickLedger` rooted in a new scratchpad directory (sqlite authority), the real `data_root` for quotes, and the real entity registry and bans, built the way `run_forecast` builds them. Read the written rows back from the scratch ledger and print them.

   Before any append, print the scratch ledger's resolved SQLite DB path and assert that it lies under the new scratchpad directory. With sqlite authority the path may resolve through RuntimePaths or `MODEL_PREDICTION_RUNTIME_ROOT` rather than the directory argument. For this step, set the authority explicitly and unset the runtime-root variable in the process that builds the scratch ledger, while still passing the real `data_root` for quotes. If the assertion fails, append nothing.
5. If a scratch ledger cannot be built without writing under the runtime root, or the path assertion fails, skip that step and record why.
6. Never run `forecast --log`, `flat-forecast` or `run_supervisor` manually. They write the live Main and Flat ledgers and re-run the NBA spread and total champion path.

**The hook, the last serving edit, in one Edit.**
1. First check that `ModelPrediction-Daily` is not Running. If it is, wait, bounded to 30 minutes.
2. In `src/model_prediction/cli/forecast.py`, import `run_nba_moneyline_challengers_best_effort` next to the NFL shadow import.
3. At the end of `_forecast_learned_sport`, bind the return dict to a local. When the sport is NBA, `flat_mode` and `log` are true, and `ledger`, `registry` and `bans` are not None, set its `moneyline_challengers` key to the wrapper's result, passing:
   - `flat_ledger=ledger`, which is the Flat ledger in flat mode;
   - `observed_at=decision_observed_at`;
   - `force`;
   - `config`, `registry`, `bans` and `args_date`.

   Do not pass `data_root`. In `_forecast_learned_sport` it is bound only inside the `if log and to_log and ...` block (~line 4359), so an empty slate would raise a NameError before the wrapper is entered. The logger resolves it from config itself. As a second guard, also wrap the whole hook statement in its own try/except in `src/model_prediction/cli/forecast.py`, logging with `exc_info=True`, so nothing on that line can fail v5's Flat pass. Add a test in which the slate is empty (`to_log` empty) and the hook still returns v5's result unchanged.
4. Return the dict.
5. Immediately run `python -c "import model_prediction.cli.forecast, model_prediction.cli.daily"`, `ruff check` and `ruff format --check` on `src/model_prediction/cli/forecast.py`, and the hook test.

**Tests to run.**
- `tests/test_nba_moneyline_challengers.py`
- `tests/test_production_registry.py`
- `tests/test_learned_forward.py`
- the NBA tests listed in TRACE Q8
- any existing test file that exercises `_forecast_learned_sport` (find it with grep; run only that file)

**Commit.**
1. The index is empty, and each of the three code paths holds only own hunks against HEAD.
2. Stage `src/model_prediction/cli/forecast_nba_moneyline_challengers.py`, `src/model_prediction/cli/forecast.py` and `tests/test_nba_moneyline_challengers.py` explicitly.
3. Commit as `feat(nba-ml-261129): Flat-only NBA moneyline shadow challenger logger and forecast hook`.
4. Post-commit stash and foreign checks, and the champions JSON equals the baseline.

**Worktree proof.**
1. Create a detached worktree at the commit and run the tests above.
2. Revert-proof R5: in the worktree, make the slate function ignore the route (return no challengers). Record that the routing test fails, then that it passes once restored.
3. Revert-proof R6: in the worktree, drop the parent-hash check. Record that the mismatch test fails, then that it passes once restored.
4. Remove the worktree.

**Scheduled-run evidence.**
1. Read `ModelPrediction-Daily`'s last and next run times.
2. Run a bounded wait: a background until-loop polling a read-only `mode=ro` query of `E:/model-prediction-runtime/ledgers/ledgers.db` for Flat rows of the two ids with today's event dates. Cap it at the next run's start plus 60 minutes, and never more than 2 hours from the commit.
3. Show the rows: id, event, selection, model probability as a percentage, status, created time and artifact hash. Show v5's Flat row for the same events beside them.
4. Grep the daily log under the runtime root for `moneyline_challengers` and any challenger warning.
5. If no row lands inside the window, record precisely what was verified (the preview, the scratch write, the tests and the revert-proofs), what was not (a live Flat row), and the next scheduled run time.

**Docs addendum, part 2, and the quick record.**
1. Append "Shadow wiring" to the same doc section 8:
   - the ids and artifact hashes;
   - the route, and that removing an id from `challengers.NBA.moneyline` stops its rows;
   - that rows are Flat only and the auto-buyer cannot select them (exact-id matching, TRACE Q9);
   - the Q9 note on the other session's NBA ML paper trial;
   - the evidence rows, or the precise pending status;
   - every commit hash;
   - an updated "Not verified" list.
2. Write `.planning/quick/261129-mfu-nba-moneyline-shadow-challengers-retuned/261129-mfu-SUMMARY.md`:
   - what was built;
   - the holdout deltas with intervals for A and B;
   - the shadow evidence;
   - the R1-R6 revert-proof outputs;
   - every commit hash;
   - foreign-test findings from Q8;
   - what is unverified.
3. Commit the doc and the SUMMARY by explicit path as `docs(nba-ml-261129): shadow challenger addendum and quick record`.
  </action>
  <verify>
    <automated>env -u MODEL_PREDICTION_RUNTIME_ROOT -u MODEL_PREDICTION_LEDGER_AUTHORITY PYTHONPATH=src .venv/Scripts/python -m pytest tests/test_nba_moneyline_challengers.py tests/test_production_registry.py tests/test_learned_forward.py -o addopts='' -q && env -u MODEL_PREDICTION_RUNTIME_ROOT -u MODEL_PREDICTION_LEDGER_AUTHORITY PYTHONPATH=src .venv/Scripts/python -c "import model_prediction.cli.forecast, model_prediction.cli.daily; from model_prediction.cli.forecast_nba_moneyline_challengers import run_nba_moneyline_challengers_best_effort, nba_moneyline_challenger_slates; print('import ok')" && .venv/Scripts/ruff check src/model_prediction/cli/forecast_nba_moneyline_challengers.py src/model_prediction/cli/forecast.py tests/test_nba_moneyline_challengers.py && .venv/Scripts/python -c "import sqlite3; c=sqlite3.connect('file:E:/model-prediction-runtime/ledgers/ledgers.db?mode=ro', uri=True); print(c.execute(\"select model_id, ledger_tier, count(*) from ledger_records where model_id in ('nba-elo-logit-v11','nba-elo-topband-v5.1') group by 1,2\").fetchall())"</automated>
  </verify>
  <done>
- The logger, the wrapper and the hook exist, and each challenger's rows reach only the Flat ledger under its own id.
- The live read-only preview shows real-slate probabilities for v5, A and B.
- The scratch-ledger write shows real rows, or there is a recorded reason it was skipped.
- The scheduled-run query shows live Flat rows for both ids, or the report states exactly what was and was not verified, with the next run time.
- R5 and R6 are recorded.
- The committed files across the plan's commits equal the frontmatter `files_modified` set. Check this with `git diff --name-only <base>..HEAD`, where base is the commit before Task 1's first.
- The stash list is empty, the foreign files are intact, and the champions map is unchanged.
- The SUMMARY and the docs addendum are committed.
  </done>
</task>

</tasks>

<threat_model>
## Trust Boundaries

| Boundary | Description |
|----------|-------------|
| repo artifact to serving process | challenger JSON artifacts are loaded by the scheduled daily job from the shared working tree |
| production.yaml registry to the routing code | the challengers route decides which artifacts the new logger runs |
| challenger rows to the auto-buyer | Flat rows are readable by the paper/live auto-buyer and other sessions' paper trials |
| this session to the shared git tree | other sessions' uncommitted hunks share files, the index and the working tree |
| locked holdout to research decisions | outcome data after 2026-02-22 must not shape any setting |

## STRIDE Threat Register

| Threat ID | Category | Component | Severity | Disposition | Mitigation Plan |
|-----------|----------|-----------|----------|-------------|-----------------|
| T-mfu-01 | Tampering | config/models/nba-elo-logit-v11.json, nba-elo-topband-v5.1.json | high | mitigate | Each artifact's hash is checked on load: `LearnedMarketArtifact` and `_load_exact_artifact_contract` both fail closed. G1 checks that the two hash conventions agree. B is bound to v5's `artifact_hash` and is blocked with `NO_CALL_PARENT_ARTIFACT_HASH_MISMATCH` (R6 proves the check). |
| T-mfu-02 | Elevation of Privilege | champions map and promotion | high | mitigate | No `model_promotion` command and no edit to `champions:`. The champions JSON is compared byte for byte with the Task 1 baseline after every commit. `_resolve_challenger_routes` rejects a champion listed as a challenger, and the Task 3 verify asserts v5 is still champion. |
| T-mfu-03 | Elevation of Privilege | auto-buyer (real money) | high | mitigate | Rows are Flat only, downgraded to paper with `_downgrade_unserved`. The auto-buyer matches exact model ids through the whitelist and cohorts, and the state file lists neither id (TRACE Q9, read-only). `E:/model-prediction-runtime/auto_buyer_state.json` and `src/model_prediction/portfolio/auto_executor.py` are never edited. |
| T-mfu-04 | Information Disclosure | point-in-time features and quotes | high | mitigate | The same `games_before` cut as v5, the same decision-time capture (no second `utc_now()`), and quotes bounded by the candidate's `model_input_snapshot`. The research `validate` asserts that no outcome after 2026-02-22 is read. The research twin and parity tests run against `build_elo`. |
| T-mfu-05 | Tampering | shared git tree and index | high | mitigate | Explicit-path staging. production.yaml goes through a HEAD-based patch with `git apply --cached`. Checks: the index is clean before staging; after commit the stash list is empty, the foreign files are still modified, and the foreign production.yaml diff is byte-equal. Verification runs in a detached worktree, and revert-proofs never run in the live tree. |
| T-mfu-06 | Denial of Service | scheduled `ModelPrediction-Daily` NBA run | medium | mitigate | Every shared-code edit is default-preserving and lands in one Edit. The hook is the last serving edit and goes through the never-raising wrapper. An import check and the hook test run immediately after. Serving and commit edits wait while the daily task shows Running, bounded to 30 minutes. |
| T-mfu-07 | Repudiation | holdout discipline and evaluation integrity | medium | mitigate | A sha-pinned spec is committed before any fit. A guarded single holdout read refuses a second run. A reuses the recorded holdout rows when its setting matches C1_TUNED or C0_ELO. Non-blind and second-read disclosures, every loser reported, accuracy metrics only. |
| T-mfu-08 | Tampering | v5 served probability | high | mitigate | v5's artifact and moneyline path are not changed. Tests show existing artifacts' probabilities and `build_elo` defaults are bit-identical, and that the v5 Flat result keeps every existing key and value when the challenger logger raises. |
| T-mfu-SC | Tampering | npm/pip/cargo installs | low | accept | No package install in this plan. Every library used is already in the environment (numpy, scikit-learn, scipy). |
</threat_model>

<verification>
- Research: `tests/research/test_nba_moneyline_accuracy.py` passes in the live tree. The spec sha checks out. `scripts/research/nba_moneyline_accuracy/challengers.py holdout` refuses a second run with its refusal message.
- Core, micro-targeted:
  - `tests/test_nba_moneyline_challengers.py`
  - `tests/test_learned_market.py`, `tests/test_elo_ratings.py`, `tests/test_learned_forward.py`
  - `tests/test_validation.py::test_train_serve_parity_for_v9_features`, the file itself unchanged
  - `tests/test_production_registry.py` (102/62/40), `tests/test_model_naming.py`, `tests/test_model_lifecycle.py`, `tests/test_artifact_hash_verification.py`, `tests/test_production_canary.py`
  - the NBA tests from TRACE Q8

  All pass, in the live tree and again in the detached worktree.
- Revert-proofs R1-R6 are recorded with real failing and passing output.
- The registry API check: two NBA moneyline challengers in order, v5 still champion, and the champions JSON equal to the baseline.
- Shared-tree integrity after each commit:
  - the stash list is empty;
  - the foreign files are still modified;
  - `git diff HEAD -- config/production.yaml` is byte-equal to the Task 1 foreign diff (12+/26-);
  - the committed file set across the plan equals `files_modified`.
- Shadow: the live read-only preview, the scratch-ledger rows, and the scheduled-run Flat rows, or a precise statement of what was not observed.
- Ruff check is clean on every touched `.py` file.
</verification>

<success_criteria>
- Two shadow challengers, `nba-elo-logit-v11` and `nba-elo-topband-v5.1`, are registered, routed and logging Flat rows, or are shown pending the next scheduled run with every other layer verified. Champion v5 is unchanged.
- Holdout Brier and log-loss differences against v5, with paired date-block bootstrap 95% intervals, are reported for both, including every losing candidate, on accuracy metrics only, with the non-blind disclosure.
- Train/serve parity holds for the new feature and the per-artifact K. Each challenger's regression test is proven by revert, fail and restore.
- Commits hold only this plan's hunks. Other sessions' work is intact. Nothing was promoted, no buyer state was touched, and no whole-suite pytest was run.
</success_criteria>

<output>
Create `.planning/quick/261129-mfu-nba-moneyline-shadow-challengers-retuned/261129-mfu-SUMMARY.md` when done. It holds:
- what was built;
- holdout deltas with intervals;
- the shadow evidence;
- revert-proof outputs;
- every commit hash;
- foreign-test findings;
- what is unverified.
</output>
