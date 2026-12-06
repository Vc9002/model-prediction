---
phase: 261202-ijd-shadow-ml-nba-challenger-nba-ml-v10-and-
plan: 01
type: execute
wave: 1
depends_on: []
files_modified:
  - src/model_prediction/models/nba_ml_v10.py
  - tests/test_nba_ml_v10.py
  - scripts/nba_research/ml_v10/challenger.py
  - tests/research/test_nba_ml_v10_challenger.py
  - config/models/research/nba-ml-v10.json
  - outputs/nba/ml_v10_challenger/manifest.json
  - outputs/nba/ml_v10_challenger/reproduction.json
  - outputs/nba/ml_v10_challenger/fit_selection.json
  - outputs/nba/ml_v10_challenger/holdout_result.json
  - outputs/nba/ml_v10_challenger/same_game_holdout.csv
  - outputs/nba/ml_v10_challenger/same_game_live.csv
  - outputs/nba/ml_v10_challenger/wf2027_models.json
  - outputs/nba/ml_v10_challenger/result.json
  - outputs/nba/ml_v10_challenger/read_log.jsonl
  - outputs/nba/ml_v10_challenger/REPORT.md
  - docs/ROADMAP.md
  - .planning/quick/261202-ijd-shadow-ml-nba-challenger-nba-ml-v10-and-/261202-ijd-SUMMARY.md
autonomous: true
requirements:
  - QUICK-261202-ijd
user_setup: []

estimate:
  tokens: 420000
  raw_tokens: 420000
  tasks: 3
  confidence: low

must_haves:
  truths:
    - "Nothing that serves changed. The protected NBA modules and artifacts (v9, v9.1, anchor-v10, player-v10), config/model.yaml, the anchor serving CLI, the replay harness and the features package equal HEAD. config/production.yaml, auto_buyer_state.json, cohorts, ledgers and real-money paths are never written. No registry entry is added and model_promotion is not run; the report gives the reason."
    - "nba-ml-v10 is a trained model. Each head (home margin, total, P(home win)) is chosen on VALIDATION from ridge/logistic and XGBoost candidates, plus a margin-derived Normal for the win head. Its inputs are point-in-time team-level features from one function, day_features, which serves fit, replay, holdout, live era, forward test and factory alike. The headline model takes no market line as input."
    - "A feature for a game on ET date D uses only games that started before ET midnight of D, and only seasons Y-2..Y. The builder raises PITViolationError on any later record and fails closed with NO_CALL reasons. On every live-era game, serving-path features (live store) equal training-path features (frozen history store) (gate G-P)."
    - "Fitting uses TRAIN only. Hyperparameters, early stopping and head selection use VALIDATION only. No fit, selection, canary, importance or walk-forward input is dated 2026-07-01 or later. The locked holdout and the live era are each read exactly once, after the frozen artifact and the read code are committed; read_log.jsonl records both reads."
    - "The report gives same-game paired comparisons: identical games, identical outcomes, identical metrics, date-cluster bootstrap intervals and IMPROVES / NO-DIFFERENCE / WORSE labels. nba-ml-v10 is compared against v10 (the close on the holdout, the stored decision-time anchor in the live era), against the underlying v9-family engine, and against served lr-v5 for the live moneyline. It also has per-day and per-market tables, agreement on the picked side, calibration bins, the largest disagreements with who was closer, trivial baselines, importance, leak canaries and the expanding-window walk-forward. It says plainly where the ML model does not hold up."
    - "Accuracy is the only frame: no market-relative framing and no odds-style prices (check passes). The report also carries the pre-registered forward test and states that promotion is a separate operator decision."
  artifacts:
    - path: src/model_prediction/models/nba_ml_v10.py
      provides: "TargetGame, FeatureRow, NoCall, PITViolationError, FEATURE_NAMES, LINE_AWARE_FEATURE_NAMES, season_of(), day_features() (the single feature path), head evaluators, NBAMLV10Model, nba_ml_v10_model() factory (fails closed on hash or golden-prediction mismatch)"
    - path: scripts/nba_research/ml_v10/challenger.py
      provides: "research CLI: build-history, features, v91-replay, gate, fit, holdout, live, report, check; guarded loaders, chronological split, candidate fits and selection, canaries, importance, walk-forward, date-cluster bootstrap, read-once log, renderer"
    - path: config/models/research/nba-ml-v10.json
      provides: "frozen TRAIN-fitted heads (headline and line-aware), feature spec, window, Elo and trend constants, baselines, golden predictions, data hashes, artifact_hash"
    - path: outputs/nba/ml_v10_challenger/REPORT.md
      provides: "operator report: gates, selection, what the model learned, leak checks, walk-forward, holdout and live-era same-game comparisons, line-aware variant, forward test, caveats, promotion statement"
    - path: outputs/nba/ml_v10_challenger/result.json
      provides: "every reported number, labels, read counts, input sha256s, forward-test spec"
  key_links:
    - from: scripts/nba_research/ml_v10/challenger.py
      to: src/model_prediction/models/nba_ml_v10.py
      via: "day_features() and the head evaluators are the only feature and prediction path for every fit, validation, holdout, live and forward number (train/serve parity by construction)"
    - from: src/model_prediction/models/nba_ml_v10.py
      to: src/model_prediction/features/elo_ratings.py
      via: "build_elo(window, 'nba', k=20.0, home_advantage=70.0, offseason_regression=0.35, offseason_gap_days=90); TrendEngine and team_schedule_load from features/trends.py and features/schedule_load.py"
    - from: scripts/nba_research/ml_v10/challenger.py
      to: src/model_prediction/validation.py
      via: "chronological_split (default 60/20/20 on complete dates) on duck-typed rows with a .date attribute"
    - from: scripts/nba_research/ml_v10/challenger.py
      to: src/model_prediction/models/nba_v91.py
      via: "NBAStructuralV91Engine.from_artifact on the verified research artifacts nba-spread-margin-v9-1 / nba-total-margin-v9-1 for the holdout and live-era reference replays (read-only)"
    - from: scripts/nba_research/ml_v10/challenger.py
      to: E:/model-prediction-runtime/ledgers/ledgers.db
      via: "sqlite3 URI file:...?mode=ro; ledger_records, ledger_tier flat, sport nba, model_id nba-anchor-v10 (spread, total) and nba-elo-trend-lr-v5 (moneyline), status settled or superseded"
---

<objective>
Build nba-ml-v10, a SHADOW machine-learning NBA model. It is trained point in time on 16 completed seasons of ESPN history, and it predicts home margin, game total and P(home win) from team-level features. No market line is an input of the headline model.

Choose each head's model family on validation only, freeze the artifact and the read code in commits, and then read two windows once each:
- the locked walk-forward holdout (2023-05-08 to 2026-06-13)
- the live era (every settled game with a nba-anchor-v10 Flat row, ET 2026-11-21 onward)

Each read is a same-game comparison against the serving nba-anchor-v10 and its underlying hand-built engines.

Accuracy is the only frame (root CLAUDE.md, operator directive 2026-11-28). The metrics are:
- margin and total MAE, RMSE and bias
- winner-correct rate
- Brier, log loss and calibration of P(home win)

The market line is an input of v10 and of the labelled line-aware variant, and it is a reference forecaster. It is never a target. No CLV, edge or profit figure is a success test. STATE.md's "forecasts must beat the market" core value is stale; CLAUDE.md wins.

Nothing that serves changes, nothing is registered, nothing is promoted. v10 and v9.1 stay bit-for-bit untouched.

Output:
- the module, research CLI, tests and the frozen research artifact
- outputs/nba/ml_v10_challenger/ (REPORT.md, result.json, the two same-game CSVs and the gate files)
- one ROADMAP open item
- the quick SUMMARY
</objective>

<execution_context>
@~/.claude/gsd-core/workflows/execute-plan.md
@~/.claude/gsd-core/templates/summary.md
</execution_context>

<context>
@CLAUDE.md
@.claude/CLAUDE.md
@.codex/skills/develop-model-prediction/SKILL.md
@src/model_prediction/models/nba_anchor_v10.py
@config/models/nba-anchor-v10.json

Pattern to reuse (read, do not edit): `.planning/quick/261202-3t9-ncaab-total-v6-shadow-challenger-correct/261202-3t9-PLAN.md` and its SUMMARY, `scripts/ncaab_research/total_v6_1/challenger.py` (guarded loaders, read-once log, `--dry-run` reads, bootstrap draw matrix, Inclusion-line renderer, `check`), and `outputs/ncaab/total_v6_1_challenger/REPORT.md` (report layout and labels).

Read on demand (sections only, not whole files):
- `src/model_prediction/features/base.py` lines 44-73 and 100-199, 270-290: `GameRecord`, `FeatureStore.load_games` (NBA drops preseason, all-star, exhibition, ALLSTAR/EXHIBITION competitions) and `games_before` (cutoff = ET midnight at the start of D).
- `src/model_prediction/features/elo_ratings.py` lines 40-200: `ELO_CONFIG['nba']` (k 20, home_advantage 70, offseason_regression 0.35), `EloBook.update`, `build_elo(history, sport, offseason_regression, offseason_gap_days=90, home_advantage, k)`.
- `src/model_prediction/features/trends.py` lines 32-66, 117-200, 259-352: `HALF_LIVES (3, 10, 25)`, `TeamTrend` fields, `TrendEngine(games, offseason_gap_days, offseason_retention, isolate_postseason)`, `league_baseline`.
- `src/model_prediction/features/schedule_load.py` lines 20-47: `team_schedule_load` (rest_days_capped, back_to_back, games_last_7_days).
- `src/model_prediction/validation.py` lines 634-697: `chronological_split`.
- `src/model_prediction/nba_replay_harness.py` lines 72-92 and 160-187: `file_sha256`, `load_closing_lines` (home-margin line convention), the harness row fields.
- `src/model_prediction/nba_v10_engines.py` (53 lines): how v9 and v9.1 engines are built and called with `season_types`.
- `src/model_prediction/cli/forecast_nba_anchor_v10.py` lines 180-271: serving builds `NBAStructuralV91Engine.from_artifact(...)` and calls `predict_games(history, upcoming, season_types=...)`.
- `src/model_prediction/models/ncaab_spread_v6.py` lines 175-191: `artifact_hash` / `load_verified_artifact` (same canonical hash as `production_registry.compute_artifact_hash`).
- `outputs/nba/nba_improvement_phase1_261127.md` lines 23-120: the 2026-11-27 current-season rule, deep-vs-production parity FAIL for v9, in-sample flags. Cite; do not edit.
- `outputs/nba/v10_diagnosis/ERROR_DIAGNOSIS.md` headline table: v9.1 and the close on validation (prior reads of this period).

## Facts established while planning (measured read-only on 2026-12-02; they override the brief)

1. **Identity is free.**
   - `nba-ml-v10` / `nba_ml_v10` appears nowhere in src, scripts, tests, config, docs, outputs or .planning, and in no ledger `model_id`.
   - The untracked `src/model_prediction/portfolio/nba_ml_v6_paper_trial.py` and `tests/test_nba_ml_v6_paper_trial.py` belong to another session.
   - Module `src/model_prediction/models/nba_ml_v10.py`, id `nba-ml-v10`.
2. **v10 is not a trained model.** The anchor artifact has lambda 0 in both markets (validation corr -0.0155 and -0.0297, CIs include 0). sigma is spread 13.792 and total 17.615. The served projection is the anchor: devigged ESPN consensus, else the Polymarket mid. Underlying engines: `nba-spread-margin-v9-1` (artifact_hash f2fa79e9...) and `nba-total-margin-v9-1` (7364a664...).
3. **Data census.**
   - **Deep archive.** `data/research/nba_v10/games/scoreboard_index.jsonl`, sha256 d1f6852254a5b9e908d3abb1f1f94ba67b9b36f92a0a56a9695c75d97c1351fc.
     - 26,461 rows; 24,669 after the FeatureStore NBA filters, 2007-10-30 to 2026-11-19, no ties.
     - Rows carry ESPN team ids.
   - **Four franchise renames by team id:** 17 New Jersey Nets to Brooklyn Nets, 25 Seattle SuperSonics to Oklahoma City Thunder, 3 New Orleans Hornets to New Orleans Pelicans, 30 Charlotte Bobcats to Charlotte Hornets. Elo and trends are keyed by name, so names are canonicalised by team id.
   - **Live store** (what serving's `FeatureStore('data')` reads): `data/processed/nba/games.jsonl`.
     - Exactly 4,000 raw rows; 3,792 after filters, 2024-01-01 to 2026-12-02. Seasons: 2024 839 rows, 2025 1,397, 2026 1,397, 2027 367.
     - Whether 4,000 is a rolling cap is unverified. If it is, the season-2024 rows run out after about 839 more appended rows, and from then on the window check fails closed for every 2026-27 game.
     - `data/historical/nba_games_all.jsonl` is a different 4,000-row file (596 rows without season fields). This task does not use it.
   - **Deep vs live:** 3,915 overlapping events. One field differs: event 401901822 home_score, 116 deep vs 117 live. 85 events are live-only (ET 2026-11-20 evening to 2026-12-01; the tail after the deep archive ends). 5 regular-season games dated 2024-01-01T00/01Z are deep-only and fall outside every live-era window.
   - **Closing lines.** `data/research/nba_v10/closing_lines/nba_closing_lines_2007_2026.jsonl`, sha256 d183855f5a8af88c141a881df571c0eccd368edc094dbd232dc005567f5d6e1d, 2007-10-30 to 2026-06-14, keyed by ESPN event_id.
     - They carry no capture time, so they are a benchmark only.
     - Each row has both `home_spread` (negative = home favoured) and `spread` + `whos_favored`. `nba_replay_harness.load_closing_lines` converts to the home-margin convention (+ = home favoured), which is the convention of v10's `anchor_mean`.
   - **Not reusable as built:**
     - `validation.build_walk_forward_rows` yields a binary outcome and gap features only (no margin or total targets) and rebuilds Elo on full history every date. Only `chronological_split` is reused; the components (`build_elo`, `TrendEngine`, `team_schedule_load`, `FeatureStore.games_before`) are reused directly.
     - `travel_timezone_displacement` keys are abbreviations with no NBA full names, so it returns 0 for every NBA game. It is not a feature.
   - **Existing replays not reused as comparison data:**
     - lab 261127 `served_deep_*.jsonl`: v9 and v9.1 on all-history roots, regular season only, 1,231 rows per season; its deep-vs-production parity FAILED at margin p95 1.31.
     - The v10 harness rows: 2024-01-29 to 2026-02-22 only; `replay()` stops at 2026-02-23 by default.
   - **Reproduction target.**
     - The live store looks like a rolling window: the 5 deep-only regular-season games dated 2024-01-01T00/01Z sit just before its first row. The store behind the harness golden v9 rows (games sha256 4dd2cf82..., 2026-11-20) therefore held earlier games and cannot be rebuilt, so the golden rows are not a usable reproduction target.
     - The frozen lab 261127 inputs and outputs are the target: `data/research/nba_lab_261127/replay_root/processed/nba/games.jsonl` (sha256 634c8a580978f7c88e96a60ea8f99983ce1b1e75eb4debed3d8a49b934d5473a) and `data/research/nba_lab_261127/base/served_deep_<season>.jsonl`. These rows carry `v91s_model_margin`, `v91s_p_home_ml` and `v91t_model_total` from the harness engines `v91_spread_final` / `v91_total_final`.
     - Pinned dates (game counts): 2018-12-01 (7), 2020-12-22 (2), 2022-12-01 (1), 2023-12-01 (6), 2024-12-01 (10), 2025-12-01 (9). Total 35 games.
   - **Availability census.**
     - The injury index (`data/research/nba_v10/player/injury_index.jsonl`) covers game dates 2021-10-03 to 2026-02-22.
     - No scheduled job captures current-season box scores (PREREG_FORWARD.md amendment).
     - The served v9 availability term (live ESPN injuries) is not replayable (lab 261127).
     - Availability features would therefore fail closed on every live-era game and on every training row before 2021-10. The headline model is team-level; the census goes in manifest.json and the report.
4. **Split (planning; rows = completed filtered games with ET date in [2010-10-01, 2026-07-01); split on all row dates).**

   | Window | Dates | Games | Games with a close | Seasons |
   |---|---|---|---|---|
   | All rows | 3,277 | 20,500 | | |
   | Train (to 2020-03-09) | 1,966 | 12,539 | 12,535 | 2011 to 2020 |
   | Validation (2020-03-10 to 2023-05-07) | 655 | 3,972 | 3,970 | 2020 to 2023 |
   | Holdout (2023-05-08 to 2026-06-13) | 656 | 3,989 | 3,989 | the last 27 games of 2022-23, then 2023-24, 2024-25, 2025-26 |

   - `validation.chronological_split` defaults give validation start 2020-03-10, holdout start 2023-05-08 and last date 2026-06-13.
   - Holdout mix: 3,693 regular-season, 278 post-season and 18 play-in games; 466 of them are dated 2026-02-23 or later.
   - The executor records the exact values; nothing is tuned to them.
   - Rows start in 2010-11 because the window-completeness rule (below) needs a season-(Y-3) game in history, and the archive starts with season 2008.
5. **The holdout is not unread, and it favours the references.**
   - v9.1's B5/B6/B7 constants and the anchor lambda were fitted on 2024-01-29 to 2026-02-22, inside this holdout.
   - The harness validation (2025-11-03 to 2026-02-22) was read repeatedly: v9.1 tuning, G1, player-v10, the 261201-46q diagnosis.
   - The NBA registry holdout (from 2026-02-23) was touched twice, and lab 261127 read its deep holdout once.
   - lr-v5 was fit on 2024-01-08 to 2025-06-22.
   - So the holdout is unscored for nba-ml-v10 but not unread. The 2026-02-23 onward slice is reported separately.
6. **Live era (ledger read-only).**
   - v10 Flat rows start 2026-11-21T19:21Z. Final pre-tip rows (max `created_at_utc` strictly before `event_start_utc`, settled + superseded) cover 84 events.
   - 75 of them fall on ET dates 2026-11-21 to 2026-12-01, across 10 dates (11-26 has no games). All 75 are scored, and the two score sources agree: the settled-row `home_score` / `away_score` equal the live-store scores on all 152 settled rows (75 events, 0 mismatches). `event_id` is the ESPN id.
   - Games per date: 11-21 5, 11-22 7, 11-23 10, 11-24 3, 11-25 9, 11-27 11, 11-28 5, 11-29 10, 11-30 7, 12-01 8.
   - Stored in `feature_payload_json.model_input_snapshot`: `anchor_mean`, `blended_mean`, `contract_line` (home-margin convention for spread), `lambda` 0.0, `model_mean`, `model_source`, `anchor_source`, `sigma`, `side`, `probability`, `decision_time_utc`.
   - The spread `model_source` is `nba-spread-margin-v9` on ET dates through part of 2026-11-28 and `nba-spread-margin-v9-1` after. The total is `nba-total-margin-v9-1` throughout. `anchor_source` is `espn_consensus_devig` or `polymarket_mid` and varies by row.
   - **v10-only numbers read in planning (disclosed; they are the extraction gate):**

     | Quantity, 75 games | Value |
     |---|---|
     | Anchor margin MAE | 9.67 |
     | Anchor total MAE | 14.83 |
     | Anchor total minus actual | +4.38 |
     | corr(anchor margin, actual margin) | +0.43 |
     | Mean actual home margin | +1.55 |

     No ML number exists yet.
   - The served moneyline `nba-elo-trend-lr-v5` has Flat rows on all 75 events. Join on `event_id`: its `event_start_utc` uses a -0500 offset, so never join on the timestamp string.
   - HEAD's config/production.yaml routes NBA spread/total to v9 / v9.2. The working tree, through another session's uncommitted hunk, routes them to nba-anchor-v10. This confirms the file is off limits.
7. **Libraries.** xgboost 3.4.1, scikit-learn 1.9.0, numpy 2.5.2 and scipy 1.18.0 are installed and pinned in pyproject. No package install.
8. **Dirty shared tree.**
   - 144 dirty paths; HEAD is 807aa0b91f69a8a05b08710e415730d1a74be2dc.
   - Dirty protected paths, with `git hash-object` at planning:

     | Path | State | hash-object |
     |---|---|---|
     | config/production.yaml | M | 582263370dd52400e4db52b13a697ac1c75a3626 |
     | src/model_prediction/auto_buyer_worker.py | M | b9ac955ca2bb760ab3cbcb431867b88f96ddd02d |
     | src/model_prediction/portfolio/auto_executor.py | M | ba051b48c28264b6e947d3a7a42d05152c823b49 |
     | src/model_prediction/portfolio/nba_ml_v6_paper_trial.py | ?? | 8502ef15a9839777d3ff869535103d5207516c6c |

   - Every other protected path below is clean, and docs/ROADMAP.md is clean.
9. **Registry: none added.**
   - config/production.yaml carries another session's NBA champion-route hunk.
   - tests/test_production_registry.py pins entry counts.
   - The forward test is a read-only replay: future v10 Flat rows plus nba-ml-v10's projection computed from history, so it needs no serving lane.

## Pinned specification (hard-coded in code, asserted, never changed after any outcome is seen)

Constants:
- PLAN_BASE = 807aa0b91f69a8a05b08710e415730d1a74be2dc
- ROW_START = 2010-10-01, ROW_END = 2026-07-01 (exclusive).
  - No fit, early stopping, selection, canary, importance or walk-forward input is dated on or after ROW_END. Assert in every loader that feeds a fit.
  - The 2026-11-27 current-season rule stands for every fit. 2026-27 outcomes enter only the Task 3 live read.
- LIVE_START = 2026-11-21.
  - The live window runs to the latest ET date whose v10 games are all scored at read time.
  - The planning check uses ET dates through 2026-12-01.
- SEED = 20261202. Bootstrap draws B = 10,000.
- ET date of any game = its start converted with `domain.EASTERN`. For live-era rows, assert this equals `event_start_utc` minus 5 h, the operator's rule; it does in this window.

Frozen history store (built once in Task 1; Tasks 2 and 3 refuse if its sha256 changed):
- Path: `data/research/nba_ml_v10/history_root/processed/nba/games.jsonl` (untracked).
- Content: the deep archive rows UNION the live-store rows, keyed by event_id. On overlap the live record wins, for serving parity and latest corrections.
- Names are canonicalised by ESPN team id to each id's latest observed name.
- Rows are written in the scoreboard schema, so `FeatureStore(history_root parent of processed)` applies the standard NBA filters and `games_before`.
- Record in manifest.json: the union counts (overlap, live-only, deep-only, differing fields with event ids), the rename map, and the live-store sha256 at build time.

Window and fail-closed rules (in the module):
- Season of a game = its `season_year` when present, else the date rule (ET month >= 8 gives year + 1, else year). For the target game the same rule applies; the 2020 bubble games carry season_year 2020.
- For a target on ET date D in season Y, H = every passed history game. Assert each starts before ET midnight of D; otherwise raise `PITViolationError`. The window is W = games in H with season >= Y-2.
- NoCall reasons, in this order:
  1. `NO_CALL_HISTORY_WINDOW_INCOMPLETE`: H has no game of season <= Y-3, so the store may not reach the window start.
  2. `NO_CALL_THIN_HISTORY`: fewer than 300 regular-season games in W.
  3. `NO_CALL_TEAM_UNSEEN`: home or away has no game in W.
- `TargetGame(event_id, event_start_utc, home_team, away_team, season_type, season_year)` has no score fields. A training target is built from a GameRecord by dropping its scores.

FEATURE_NAMES: 31, in this order. Every value is a float; Elo and TrendEngine are built once per `day_features` call on W.
1. `elo_diff`: `rating(home) - rating(away)` from `build_elo(W, 'nba', k=20.0, home_advantage=70.0, offseason_regression=0.35, offseason_gap_days=90)`. These constants equal `ELO_CONFIG['nba']` today and are passed explicitly, so a config edit cannot move the model.
2-9. Trend levels relative to LB:
   - Engine: `TrendEngine(W, offseason_gap_days=60.0, offseason_retention=0.40, isolate_postseason=True)`, the v9.1 artifact's trend settings. LB = its `league_baseline`.
   - `home_off_hl10`, `home_def_hl10`, `away_off_hl10`, `away_def_hl10` = `team_trend(team).offense['hl10'] - LB` and `.defense['hl10'] - LB`.
   - `home_off_hl25`, `home_def_hl25`, `away_off_hl25`, `away_def_hl25`: the same with 'hl25'.
10-13. `home_off_momentum`, `home_def_momentum`, `away_off_momentum`, `away_def_momentum` (`TeamTrend.offensive_momentum` / `.defensive_momentum`).
14-15. `home_win_rate_hl10`, `away_win_rate_hl10`.
16-17. `home_cs_games`, `away_cs_games` (`TeamTrend.current_season_games_played`).
18-19. `home_season_margin_pg`, `away_season_margin_pg`: the team's mean point margin over its season-Y games in W (0.0 if none).
20-21. `home_prev_margin_pg`, `away_prev_margin_pg`: the same over its season-(Y-1) regular-season games (0.0 if none).
22-27. Schedule, each from `team_schedule_load(W, team, target start)`:
   - `home_rest_days`, `away_rest_days` (`rest_days_capped`)
   - `home_b2b`, `away_b2b` (0/1)
   - `home_games_last_7`, `away_games_last_7`
28. `league_total_baseline` (B): mean final total of the last 300 regular-season games in W, by start.
29. `league_home_margin_trailing`: mean home margin of the last 1,230 regular-season games in W.
30. `postseason`: 1.0 if the target season_type is post-season, playoffs or play-in-season, else 0.0.
31. `days_into_season`: days from the first ET date of any season-Y game in W to D (0 if none).

Line-aware features:
- LINE_AWARE_FEATURE_NAMES = FEATURE_NAMES + (`line_margin`, `line_total_rel`).
- `line_margin` is the home-margin line, + = home favoured. `line_total_rel` = line total - B.
- History and holdout take the close from `load_closing_lines`. The live era takes the final v10 row's `anchor_mean` (spread row for margin, total row for total): the decision-time consensus. This is labelled as a train/serve skew, because the model was trained on closes.

Targets and canary:
- Targets: `margin` = home - away final points; `total_rel` = total - B (total prediction = B + head output); `home_win` = 1 if home won. Assert there are no ties.
- Canary field (never a feature): `elo_diff_post` = elo_diff after applying the target game's own result through `EloBook.update` to a copy of the day's Elo book. It is stored in the rows file and masked exactly like y.

Candidates. Every fit uses non-NoCall TRAIN rows only; line-aware fits use train rows with a close.
- **R (ridge family).**
  - Margin and total heads: `StandardScaler` + `Ridge(alpha)`.
  - Win head: `StandardScaler` + `LogisticRegression(C=1/alpha, max_iter=5000)` (default L2/lbfgs).
  - alpha in {0.01, 0.1, 1, 10, 100, 1000}.
  - Scaler statistics come from train.
- **X (XGBoost).**
  - Estimators: `XGBRegressor(objective='reg:squarederror')` / `XGBClassifier(objective='binary:logistic', eval_metric='logloss')`.
  - Grid: max_depth in {2, 3, 4} x min_child_weight in {20, 100}.
  - Fixed: learning_rate 0.03, n_estimators 3000, early_stopping_rounds 100 on the validation rows, subsample 0.8, colsample_bytree 0.8, reg_lambda 1.0, tree_method 'hist', n_jobs 1, random_state SEED.
  - Frozen tree count = best_iteration + 1. Slice the booster to those trees (`booster[: best_iteration + 1]`) before scoring validation and before `save_raw`, so selection-time, frozen and restored predictions are identical.
  - X is early-stopped on the same validation rows that rank the candidates, which gives it a small advantage over R inside the tie band. The selection section of the report says so.
- **D (win head only).** P(home) = Phi(mu_margin / s), with mu_margin from the selected margin head and s in {10.00, 10.25, ..., 16.00} (25 values).

Selection on VALIDATION (non-NoCall rows), sequential:
1. Margin head by MSE.
2. Total head by MSE of total_rel.
3. Win head by log loss (p clipped to [1e-6, 1 - 1e-6]). D uses the selected margin head.

Each step picks the best point estimate. A tie (within 0.01 points^2 for MSE, 0.0002 for log loss) goes to the earlier candidate in this order:
1. R, alpha 1000 down to 0.01
2. D, s ascending
3. X, depth ascending, then min_child_weight 100 before 20

Every candidate's validation score is recorded with an informational paired date-cluster CI against the head's HCO baseline. Line-aware heads reuse the selected family and hyperparameters per head; X re-runs early stopping on validation rows with a close, and D re-selects s on the same grid. Line-aware results are always labelled and never the headline.

Baselines (fit on TRAIN; reported in every window; never candidates):
- **HCO (home court only):**
  - margin = train mean margin
  - total = B + train mean total_rel
  - P(home) = train home win rate
- **ELO (Elo only):**
  - margin = a + b*elo_diff (OLS on train)
  - P(home) = logistic(c + d*elo_diff) (LogisticRegression C=1e12 on train)
  - total = the HCO total, labelled "Elo carries no total information"

Checks before the pin (TRAIN/VALIDATION only; nothing here touches the holdout):
- **G-S line sign (blocking).** On train rows with a close, corr(line_margin, margin) >= 0.30 and corr(line_total, total) >= 0.30. Failure means an orientation bug: stop.
- **C-SHUF shuffled label (blocking).**
  - Each selected head configuration is refit on train with its target permuted by `default_rng(SEED).permutation`. X uses the frozen tree count without early stopping; D uses the canary margin head.
  - On validation, all three must hold:
    - margin MSE >= 0.995 x HCO margin MSE
    - total MSE >= 0.995 x HCO total MSE
    - win log loss >= HCO log loss - 0.001
- **C-FUT-a future record (blocking, Task 1).** `day_features` raises `PITViolationError` when a record at or after the cutoff is in its history. This is shown by a synthetic test, and on real data by injecting each of 5 pinned rows' own game into its history. The 5 rows are the first validation-date game of each validation season plus the first holdout-date game, by (date, event_id).
- **C-FUT-b leaked post-game Elo (sensitivity, non-blocking).** `elo_diff_post` is added as a 32nd column, and the selected margin and win configurations are refit (X with early stopping on validation). The canary bites if both hold:
  - validation margin MSE <= 0.90 x the real selected margin MSE
  - `elo_diff_post` ranks first by permutation importance

  If it does not bite, the report says "canary insensitive". It does not block.
- **Importance.** For each selected head, permutation importance on validation: 5 repeats, rng SEED, mean increase of the head's selection score per feature. Also record XGBoost `total_gain` (X) or standardized coefficients (R). Keep the top 15.
- **Walk-forward on validation (P-wf).** Frozen hyperparameters and tree counts are refit on all non-NoCall rows dated before each segment start, and each segment is scored. Segment starts are the validation start and the first ET date of each later season inside validation. Report per segment: margin MAE, total MAE and win log loss for P-frozen, P-wf, HCO and ELO.

Frozen artifact `config/models/research/nba-ml-v10.json`:
- Identity and status:
  - model_id and model_version `nba-ml-v10`
  - status `research_shadow`, not_served true
  - reference_model `nba-anchor-v10`; reference_engines `nba-spread-margin-v9-1`, `nba-total-margin-v9-1`
  - rollback_model `none (never served)`
- Feature spec: the two name lists, window_prior_seasons 2, the Elo / trend / baseline constants, the NoCall rules.
- Windows: ROW_START, ROW_END and the split boundaries.
- Data hashes: history-store sha256 and feature-rows sha256.
- Per head (headline and line-aware): the family and hyperparameters, plus one of:
  - R: scaler mean and scale, coef, intercept
  - X: base64 of `get_booster().save_raw('ubj')` and the tree count
  - D: s
- The HCO and ELO baseline parameters.
- golden: the five pinned validation rows (event_id, feature vectors, line inputs) and every head's expected output.
- code commit and `artifact_hash`, computed with the canonical helper (`ncaab_spread_v6.artifact_hash`).
- If the JSON would exceed 20 MB, put each booster in a sidecar `config/models/research/nba-ml-v10/<head>.ubj` whose sha256 sits inside the hashed artifact, add the sidecars to the commit and disclose it.

The factory `nba_ml_v10_model()`:
- loads through `load_verified_artifact` and verifies any sidecar sha256
- recomputes every golden output and requires each within 1e-6
- raises ValueError on any mismatch (fail closed)

Comparisons and statistics:
- **Holdout comparison sets.**
  - A-v10: holdout rows without NoCall that have a close (planning 3,989). On the holdout, v10 = the close: margin = `line_margin`, total = `line_total`, P(home) = Phi(line_margin / 13.792). That last one is the v10 artifact's spread machinery at contract line 0, labelled derived; v10 serves no moneyline.
  - A-v91: rows with a v9.1 replay projection. v9.1 gives spread mean, total mean and `p_home_ml` from the spread-artifact engine's moneyline.
  - A-3: the intersection, used for the headline three-way table.
- **Live-era references.**
  - v10 = stored `blended_mean` (asserted equal to `anchor_mean` at lambda 0), with derived P(home) = Phi(blended_mean_spread / row sigma).
  - The stored underlying `model_mean`, labelled per row by `model_source` (v9 or v9-1).
  - lr-v5 as served: P(home) = `model_probability` if selection is home, else 1 - it, from its final pre-tip Flat row joined on event_id.
- **ML versions.** P-frozen (the artifact) is the headline everywhere.
  - P-wf on the holdout: refits at the holdout start and at each holdout season start, on all rows before them; this happens inside the single holdout read.
  - P-wf2027 in the live era: a refit on all rows before ROW_END, with weights written to wf2027_models.json.
  - The line-aware variant is reported in its own section.
- **Metrics per model and set:**
  - n
  - margin MAE, RMSE, bias (model minus actual)
  - total MAE, RMSE, bias
  - winner-correct: against margin references, from the margin sign (exactly 0 counts 0.5); against probability-only references (lr-v5), from P(home) vs 0.5
  - win Brier, win log loss
  - calibration in the large
  - 10 fixed P(home) bins (n, mean predicted, observed rate)
  - Wilson 95% intervals for rates
- **Paired differences** (ML minus reference, per game, on the identical game list):
  - Five labelled metrics: margin abs error, total abs error, win log loss, win Brier, winner-correct.
  - Squared errors are reported but not labelled.
  - Against the stored engine in the live era: margin, total and winner-correct only. Against lr-v5: win log loss, Brier and winner-correct only.
- **Bootstrap.**
  - One draw matrix per window (holdout; live): `default_rng(SEED).integers(0, n_dates, size=(B, n_dates))` over the window's sorted dates, with per-row weights by bincount. Every statistic and subset in that window shares it. 95% percentile intervals.
  - Labels: IMPROVES if the whole CI is on the ML's better side, WORSE if on its worse side, NO-DIFFERENCE otherwise.
  - No family correction. The report states how many labels exist and that about 1 in 20 null comparisons shows a non-NO-DIFFERENCE label by chance.
  - A window with fewer than 20 dates carries a FEW-CLUSTERS flag on every label and prints an iid game-level bootstrap interval (same B and seed) beside it. The live era (10 dates) is descriptive.
- **Live picked side.**
  - Spread: home if mean > `contract_line`, away if below, no side if equal. v10's side is the stored `side`, which at lambda 0 is the raw engine direction.
  - Total: over/under against `contract_line`.
  - Moneyline: P(home) > 0.5.
  - Report the agreement rate, plus, for disagreements, which side the result favoured. This is descriptive, not a success test.
- **Largest disagreements.** Holdout top 15 and live top 10, per market, by |ML - v10|. Show date, teams, ML, v10, engine, actual, abs errors and the closer model (tie = "tie").
- **Slices** (descriptive, labels shown): holdout per season, regular vs postseason, and ET 2026-02-23 onward; live per ET day and per market.

Forward test (rule pinned now; numbers filled after the holdout read):
- **Cohort.** Final pre-tip v10 Flat rows (spread and total) of games on ET dates after the ET date of the Task 3 commit. nba-ml-v10 P-frozen is applied read-only to features from a history built with the Task 1 union rule (deep archive + current live store), not the capped live store alone.
- **Primary metric.** Paired per-game margin abs error, nba-ml-v10 minus v10 stored `blended_mean`. Secondary: total abs error vs v10, and win log loss vs served lr-v5.
- **Sizing.** n_min = max(500, ceil(DEFF * ((1.959964 + 0.841621) * s_d / delta)^2)), where:
  - delta = the holdout paired improvement on A-v10 (v10 MAE minus ML MAE; positive = ML better)
  - s_d = its per-game SD
  - DEFF = holdout cluster-bootstrap variance / (s_d^2 / n)
  - If delta <= 0 the status is "not powerable; no forward test is worth running".
- **Timing.** State the earliest date n_min accrues at the observed 7.5 games a day, and whether it fits before 2027-06-30.
- **Pass rule.** Mean difference < 0 and the 95% date-cluster upper bound < 0, read once at n_min. FAIL is final.
- **What a pass means.** It only makes nba-ml-v10 eligible for the governed path (production_feature_ablation / roadmap_challenger, then `python -m model_prediction.model_promotion promote` by the operator).
- The holdout delta is measured against the close, which is later information than the decision-time anchor, so the sizing is conservative for the ML model.

Executor rules:
- **Blackout.** No heavy step (`features`, `v91-replay`, `fit`, `holdout`) starts between 00:20 and 01:20 ET, when scheduled runs hit memory pressure. Each heavy subcommand refuses in that window, as the harness's `_blackout_guard` does.
- **Parallelism.** ProcessPoolExecutor with at most 4 workers, `OPENBLAS_NUM_THREADS=1`, a `__main__` guard and module-level workers.
- **Paths.** Resolve from `Path(__file__)` inside function bodies, never as default arguments (3t9 deviation 3). The only default outside the repo is the runtime ledger, `--ledger`, default E:/model-prediction-runtime/ledgers/ledgers.db, opened only as `file:...?mode=ro`.
- **No writes outside the repo.** Nothing under the runtime root, no network call.
- **Tests.** Load the script with `importlib.util.spec_from_file_location` under the unique name `nba_ml_v10_challenger_under_test`. Run only the two new test files with `-o addopts=''`; never `pytest tests/`.
- **Seeded streams.** Do not touch `simulate_game` or any existing seeded stream.
- **Shared main tree.** The executor runs sequentially on the shared main tree, not in a worktree. It may use parallel subagents for independent steps, and the SUMMARY names which it used. Candidates:
  - Task 1: `features` and `v91-replay` run concurrently in the background once the history store exists, while the gate code and tests are written.
  - Task 2: the canary and importance runs.
- **Commits.** Stage by explicit path only. Inspect `git diff --cached --name-only` before every commit. Every commit message contains `261202-ijd` and ends with the trailer `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>` (operator instruction).
- **Hook bypass.** The pre-commit hook stashes the shared tree. Run `ruff check`, `ruff format --check` and `mypy` on the touched files by hand, commit with `--no-verify`, and report it.
</context>

<tasks>

<task type="tracer">
  <name>Task 1: Tracer, from the frozen history store through day_features to the parity, PIT and replay gates; outcome-free</name>
  <files>src/model_prediction/models/nba_ml_v10.py, tests/test_nba_ml_v10.py, scripts/nba_research/ml_v10/challenger.py, outputs/nba/ml_v10_challenger/manifest.json, outputs/nba/ml_v10_challenger/reproduction.json</files>
  <precondition>data/research/nba_v10/games/scoreboard_index.jsonl has sha256 d1f6852254a5b9e908d3abb1f1f94ba67b9b36f92a0a56a9695c75d97c1351fc, data/research/nba_v10/closing_lines/nba_closing_lines_2007_2026.jsonl has d183855f5a8af88c141a881df571c0eccd368edc094dbd232dc005567f5d6e1d, data/processed/nba/games.jsonl exists, data/research/nba_lab_261127/replay_root/processed/nba/games.jsonl has sha256 634c8a580978f7c88e96a60ea8f99983ce1b1e75eb4debed3d8a49b934d5473a and the served_deep_2019/2021/2023/2024/2025/2026 files exist, and E:/model-prediction-runtime/ledgers/ledgers.db opens with mode=ro</precondition>
  <action>
At the very start, record the `git hash-object` of the four dirty protected paths (Facts 8) into a dict, `protected_dirty_hashes`, for reproduction.json. This task never opens those files for writing.

**Module.** Create `src/model_prediction/models/nba_ml_v10.py` following .claude/CLAUDE.md conventions: type hints, frozen dataclasses, `_logger`, relative imports.
- **Docstring:**
  - shadow-only, never routed, not registered
  - compared against nba-anchor-v10
  - team-level by design (the availability census)
  - points to the report
- **Public names:**
  - `NBA_ML_V10_VERSION = "nba-ml-v10"`
  - `FEATURE_NAMES` and `LINE_AWARE_FEATURE_NAMES` exactly as pinned
  - the Elo, trend and baseline constants
  - the NoCall reason constants
  - `PITViolationError(ValueError)`
  - `TargetGame` (no score fields) and `target_from_record(GameRecord)`
  - `season_of(...)`
  - `FeatureRow`: event_id, date, season_year, values (a tuple aligned to FEATURE_NAMES), league_total_baseline, history_games, window_games, history_max_start_utc
  - `NoCall`: event_id, date, reason
- **`day_features(history, targets, as_of_date)`** implements the pinned window, guard, NoCall order and the 31 features:
  - It builds Elo and TrendEngine once per call on W.
  - It is the only feature path.
  - It never reads a target's outcome; a TargetGame cannot carry one.
- **`postgame_elo_diff(history, record, as_of_date)`** computes the canary on a copy of the Elo book. It lives in the module so the canary and the real feature share one Elo build.
- Leave the heads, `NBAMLV10Model` and the factory for Task 2.
- No other file under src/ imports this module. Do not edit any protected file.

**Tests.** Create `tests/test_nba_ml_v10.py` (synthetic, fast) covering:
- `PITViolationError` for a history record exactly at the ET-midnight cutoff and one after it
- window membership: season Y-3 excluded, Y-2 included; missing season_year uses the date rule; an October-2020 game with season_year 2020 stays in season 2020
- each NoCall reason and its precedence
- vector length and order equal FEATURE_NAMES
- two GameRecord lists that differ only in the target's own scores give identical features
- B uses the last 300 regular-season totals and ignores postseason
- rest and back-to-back values match `team_schedule_load`
- an AST walk of `src/model_prediction` shows no module other than nba_ml_v10.py imports it

**Script.** Create `scripts/nba_research/ml_v10/challenger.py`, an argparse CLI. Task 1 adds these subcommands; each heavy one honours the blackout.
- **`build-history`**
  - Writes the frozen union store and its manifest block, per the pinned rule: live wins on overlap, canonical names by team id.
  - Refuses to overwrite an existing store whose sha256 differs, unless `--rebuild` is passed and disclosed.
- **`features`**
  - Covers every ET date with filtered games in [ROW_START, ROW_END). history = `FeatureStore(store).games_before('nba', D)`, then `day_features`.
  - Rows go to `data/research/nba_ml_v10/feature_rows.jsonl` (untracked). Each row holds: features or NoCall reason, `line_margin` / `line_total` from `load_closing_lines`, y (margin, total, home_win), `elo_diff_post`, `history_max_start_utc`.
  - Computes the split with `validation.chronological_split` on all row dates and records it.
  - Also writes `data/research/nba_ml_v10/live_feature_rows.jsonl` for every store game on ET dates LIVE_START..2026-12-01, with features only and no outcome.
  - Asserts that no training row is dated on or after ROW_END.
- **`v91-replay`**
  - Covers every holdout date, plus the last 30 validation dates, which feed the Task 3 dry run.
  - Engines: `NBAStructuralV91Engine.from_artifact` on the hash-verified `config/models/research/nba-spread-margin-v9-1.json` (spread mean, margin SD, moneyline `p_home`) and `nba-total-margin-v9-1.json` (total mean, total SD).
  - History is the same window W from the frozen store. `season_types` comes from the store records; UpcomingGame lines are the close.
  - Assert market_blend_weight == 0.
  - Rows (no outcomes) go to `data/research/nba_ml_v10/v91_rows.jsonl`.
- **`gate`** writes `reproduction.json` and `manifest.json` and computes no accuracy metric on any outcome:
  - **G-W (blocking).**
    - every row's history_max_start before its ET-midnight cutoff
    - window start season = Y-2
    - zero training rows on or after ROW_END
    - NoCall counts by reason, every NoCall row listed
  - **G-P (blocking).** On every store game on live-era ET dates 2026-11-21..2026-12-01, features from the serving path (`FeatureStore('data').games_before`, the live store, then `day_features`) equal the frozen-store features within 1e-9.
    - Record the number of dates whose window histories are record-identical.
    - List every differing game with the history events that differ.
    - Any difference on a record-identical date is a code bug: stop.
  - **G-H (blocking).** The replay plumbing reproduces the frozen lab rows (Facts 3, reproduction target) within 0.005 on `v91s_model_margin`, `v91s_p_home_ml` and `v91t_model_total`, on the 35 games of the 6 pinned dates.
    - Setup: the same replay function used for the holdout, with the engines built from the hash-verified research artifacts, on full history (no window) from `FeatureStore(data/research/nba_lab_261127/replay_root)`.
    - If it fails, rerun with the harness registry engines (`nba_v10_engines.engine_registry(REPO)['v91_spread_final']` and `['v91_total_final']`):
      - If those match, the research artifacts differ from the lab configs engine-wise. Report the differing parameters and stop.
      - If those also fail, the plumbing is wrong. Fix it.
    - Record `engines_used` and the replay-root sha256.
  - **G-L (measured, non-blocking).** The v9.1 engines (and v9 for spread rows whose `model_source` is nba-spread-margin-v9) are replayed for the 75 live-era games under two history rules and compared with the stored `model_mean` of their final pre-tip v10 rows:
    - `full_store`: serving-like history, the full live store with no window
    - `window`: the pinned three-season window from the frozen store, which is the rule of the holdout v9.1 replay

    Per market and per rule, record matched, exact (<= 0.01), and the signed mean and median of stored minus replay. The caveat in the report describes the `window` gap, because that is the reference actually scored on the holdout. Only projection fields are read.
  - **C-FUT-a (blocking).** On the 5 pinned rows, injecting the row's own game into its history raises PITViolationError.
  - **Availability census** (into manifest): the injury-index first and last game dates, box-score coverage of the live era, the share of live-era games an availability feature would serve.
  - **manifest.json** also holds:
    - row counts, the split boundaries and counts per split
    - live rows, v91 rows
    - the union counts and the rename map
    - sha256 of: the scoreboard index, the closing lines, the live store, the history store, feature_rows, live_feature_rows, v91_rows, nba_ml_v10.py

**Run order.** `build-history`, then `features` and `v91-replay` (they may run concurrently in the background), then `gate`. Planning runtime is roughly 10-20 minutes for each heavy step with 4 workers.

**JSON keys the verify reads (use these exact names).**
- reproduction.json:
  - `G_W`: `ok`, `rows_on_or_after_row_end`, `no_call_by_reason`
  - `G_P`: `ok`, `games`, `dates`, `max_abs_diff`, `identical_history_dates`, `differing`
  - `G_H`: `ok`, `dates`, `rows`, `max_abs_diff`
  - `G_L`: `spread` and `total`, each with `full_store` and `window`, each of those with `matched`, `exact`, `signed_mean`, `signed_median`
  - `C_FUT_A`: `ok`, `rows_tested`
  - `protected_dirty_hashes`
- manifest.json:
  - `rows`, `rows_no_call`, `min_date`, `max_date`
  - `split` with `validation_start`, `holdout_start`, `last_date`, `n_train`, `n_validation`, `n_holdout`
  - `live_rows`, `v91_holdout_rows`, `v91_dryrun_rows`
  - `union`, `renames`, `availability_census`, `sha256`
  </action>
  <verify>
    <automated>.venv/Scripts/python scripts/nba_research/ml_v10/challenger.py gate && .venv/Scripts/python -c "import json; r=json.load(open('outputs/nba/ml_v10_challenger/reproduction.json')); assert r['G_W']['ok'] and r['G_W']['rows_on_or_after_row_end']==0, r['G_W']; assert r['G_P']['ok'] and r['G_P']['games']>=75 and r['G_P']['max_abs_diff']<=1e-9, r['G_P']; assert r['G_H']['ok'] and r['G_H']['max_abs_diff']<=0.005, r['G_H']; assert r['C_FUT_A']['ok'] and r['C_FUT_A']['rows_tested']>=5, r['C_FUT_A']; assert {'spread','total'}<=set(r['G_L']), r['G_L']; m=json.load(open('outputs/nba/ml_v10_challenger/manifest.json')); s=m['split']; assert abs(m['rows']-20500)<=5 and m['max_date']<'2026-07-01' and s['validation_start']=='2020-03-10' and s['holdout_start']=='2023-05-08' and m['v91_holdout_rows']>=3900, (m['rows'], s, m['v91_holdout_rows'])" && .venv/Scripts/python -m pytest tests/test_nba_ml_v10.py -o addopts='' -q && .venv/Scripts/ruff check src/model_prediction/models/nba_ml_v10.py tests/test_nba_ml_v10.py scripts/nba_research/ml_v10/challenger.py && .venv/Scripts/ruff format --check src/model_prediction/models/nba_ml_v10.py tests/test_nba_ml_v10.py scripts/nba_research/ml_v10/challenger.py && git diff --quiet HEAD -- src/model_prediction/models/nba_anchor_v10.py src/model_prediction/models/nba_v9.py src/model_prediction/models/nba_v91.py src/model_prediction/models/nba_player_v10.py src/model_prediction/models/ncaab_spread_v6.py config/models/nba-anchor-v10.json config/models/nba-spread-margin-v9.json config/models/research/nba-anchor-v10.json config/models/research/nba-spread-margin-v9-1.json config/models/research/nba-total-margin-v9-1.json config/model.yaml src/model_prediction/cli/forecast_nba_anchor_v10.py src/model_prediction/nba_replay_harness.py src/model_prediction/nba_v10_engines.py src/model_prediction/features src/model_prediction/validation.py src/model_prediction/learned_forward.py scripts/nba_v10 scripts/nba_research/lab_261127 scripts/nba_research/challenger_261127 scripts/nba_research/forward_261127 scripts/nba_research/daily_261127 outputs/nba/v10_forward/PREREG_FORWARD.md outputs/nba/v10_harness</automated>
  </verify>
  <done>
- The frozen history store, the feature rows (all dated before 2026-07-01), the live feature rows and the v9.1 rows exist, with sha256s in the manifest.
- The split matches the planning boundaries (validation 2020-03-10, holdout 2023-05-08).
- G-W, G-P, G-H and C-FUT-a pass. G-L is recorded with its numbers.
- The module tests pass, ruff is clean, and the clean protected paths equal HEAD ([HEAD=exit 0 EXPECT=exit 0]).
- No accuracy metric was computed on any outcome.
- Commit this task's five files by explicit path, after checking `git diff --cached --name-only` shows only them. Use `--no-verify` with hand-run ruff and mypy, message containing `261202-ijd`, and the operator's trailer.
  </done>
</task>

<task type="auto" tdd="true">
  <name>Task 2: Candidate fits on TRAIN, selection on VALIDATION, baselines, canaries, importance, walk-forward, frozen artifact and factory; committed as pin 1 before any holdout or live read</name>
  <files>scripts/nba_research/ml_v10/challenger.py, src/model_prediction/models/nba_ml_v10.py, tests/test_nba_ml_v10.py, tests/research/test_nba_ml_v10_challenger.py, config/models/research/nba-ml-v10.json, outputs/nba/ml_v10_challenger/fit_selection.json</files>
  <behavior>
    - **Guards:**
      - The loader masks y and `elo_diff_post` on rows dated on or after the holdout start, unless allow_holdout=True.
      - A row dated on or after 2026-07-01 handed to any fit raises ValueError naming the date.
      - `holdout_outcomes_read` stays 0 through fit.
    - **Split:** chronological_split boundaries on synthetic dated rows equal the 60/20/20 complete-date rule.
    - **Candidates:**
      - The R alpha grid, the X grid and the D s-grid are exactly the pinned sets.
      - X uses n_jobs 1 and the seed, and two fits on the same data produce identical predictions.
    - **Selection:**
      - On planted synthetic data, the best candidate wins.
      - Ties within the bands follow the pinned order (R before D before X; higher alpha first; shallower depth first).
      - D uses the selected margin head.
    - **Baselines:** HCO and ELO recover planted means and slopes (tolerance 0.05).
    - **C-SHUF logic:**
      - A synthetic model with leaked labels fails the thresholds.
      - A model fitted on permuted labels passes them.
    - **Importance:** permutation importance ranks a planted strong feature first and is deterministic for the seed.
    - **Walk-forward:** each segment's refit uses only rows dated before the segment start.
    - **Artifact and factory:**
      - The artifact round-trips. The factory raises on an artifact_hash mismatch, on a sidecar sha256 mismatch and on a golden-prediction mismatch.
      - A booster restored from base64 predicts identically.
    - **Real-data parity** (in tests/research/test_nba_ml_v10_challenger.py, not the core file, because the live store rolls):
      - For ET date 2026-11-29, `nba_ml_v10_model().predict` on live-store history equals the artifact heads applied to the frozen-store feature rows (1e-9).
      - Every history start is before 2026-11-29 ET midnight.
      - The test skips with a stated reason if data/processed/nba/games.jsonl or the frozen history store is absent, or if either path returns a NoCall for that date. That happens once the live store's season-2024 rows roll off.
    - **Existing hash test:** the new artifact self-verifies under `compute_artifact_hash` (ASCII, sort_keys, compact separators), so tests/test_artifact_hash_verification.py stays green. It rglobs config/models and passes at HEAD (4 passed).
  </behavior>
  <action>
**RED.**
- Write `tests/research/test_nba_ml_v10_challenger.py` (harness, synthetic, plus the one real-data parity test) and extend `tests/test_nba_ml_v10.py` (factory, golden, synthetic only) for the behavior list.
- Run them and see them fail. Record the failing run in the SUMMARY.

**GREEN.**

**`fit` subcommand.** It:
- loads feature rows through the guarded loader and verifies the history-store and feature-rows sha256 against the manifest
- splits with `chronological_split`
- runs G-S on train
- fits HCO and ELO, every R and X candidate per head, and the D grid, all through the module's head evaluators
- selects per the pinned sequence and tie order on validation
- fits the line-aware heads
- runs C-SHUF (blocking), C-FUT-b (sensitivity), permutation importance and P-wf over the validation segments
- also reports P-frozen vs HCO and vs ELO on validation, with informational paired CIs: these are the attribution numbers

Write `fit_selection.json` with:
- split windows and counts
- every candidate's parameters and validation score, with the informational CI against HCO
- the selected heads
- the line-aware heads
- baselines
- G-S
- canaries
- importance
- P-wf per segment
- `holdout_outcomes_read` 0
- the input sha256s
- the code commit
- `artifact_sha256`

**Module (Task 2 part).** Add:
- head evaluators (R from scaler, coef and intercept; X from the restored booster; D from s)
- `MLPrediction`: event_id, margin, total, p_home, model_version, features
- `NBAMLV10Model.predict(history, targets, as_of_date, lines=None)`, which calls `day_features` and returns MLPrediction or NoCall; with lines it returns the line-aware outputs too
- `nba_ml_v10_model(path=None)`, which resolves its path inside the body, loads with `load_verified_artifact` and fails closed on hash, sidecar or golden mismatch

**Artifact.** Freeze `config/models/research/nba-ml-v10.json` as pinned.

**Run `fit` once.** Selection is mechanical. Never change grids, tie bands, thresholds, features or the seed after seeing validation scores.
- If a code bug forces a rerun, keep the first output as `fit_selection_run1.json` and disclose it in Deviations.
- If C-SHUF or G-S fails, stop and report; do not loosen the threshold.

**AMENDMENT RECORD (2026-12-02, written by the orchestrating session after Task 2's first run).** The pinned single-shuffle C-SHUF failed on the first real fit (`outputs/nba/ml_v10_challenger/fit_failure.json`). The operator, asked directly in the orchestrating session, chose "re-pin the canary, keep the failure on record". C-SHUF-v2 (20 independent shuffled-label fits per head, seeds SEED+1..SEED+20; a head passes only if the real head's validation score is strictly better than the best null score; the old check kept as informational) was implemented by the orchestrating session, the official fit was run once with it, and pin 1 is commit 2d90aa7a. Task 2 is complete. REPORT.md Deviations must state that C-SHUF was amended after the pinned check failed, why, and that the operator approved it. No other pinned item changed.

**LAMBDA REFIT (operator request 2026-12-02; pinned here, before any holdout or live read).** v10's lambda is 0 because its underlying engine (v9.1) carries no information beyond the line. Refit lambda with the ML heads as the underlying model, using exactly the anchor's own recipe, and report whether it leaves 0:
- Per market (spread, total), on TRAIN rows that have a close: `lambda_raw` = through-origin OLS slope of (actual - close) on (ML mean - close), where the ML mean is the SELECTED line-free head (never the line-aware head). Clip at 0 for the served value, keep `lambda_raw` and a 95% date-cluster bootstrap CI (same bootstrap settings as the rest of the plan). `sigma` = RMS of (actual - anchored prediction) on train, as in v10.
- Anchored prediction = close + lambda * (ML mean - close); the win probability follows from the anchored margin with that sigma.
- Check on VALIDATION only: corr(ML mean - close, actual - close) with a CI, and the lambda-anchored MAE and log loss against the v10 close-only value. Selection among nothing: this step has no free hyperparameter, so there is nothing to tune; do not add one.
- If lambda_raw is not distinguishable from 0 (CI includes 0) on a market, say so plainly in the report: the ML features then carry nothing beyond the line either. Never nudge lambda above its fitted value, and do not report a profit, edge or CLV figure for it.
- Write `lambda_ml` (per market: `lambda_raw`, `lambda_ci`, `lambda_served`, `sigma`, `val_corr`, `val_corr_ci`) into `fit_selection.json` and into the frozen artifact as a labelled shadow variant `nba-ml-anchor-v10` (NOT served, not registered). Task 3 reads it once on the holdout and on the live era as an extra same-game row against v10.

**Commit pin 1.** Commit the code, both test files, the artifact (plus any sidecars) and `fit_selection.json` by explicit path, with the same commit rules. Nothing is read from the holdout or the live era before this commit.

**`fit_selection.json` keys the verify reads:**
- `holdout_outcomes_read`
- `selected` with `margin`, `total`, `win`, each holding `family` (R, X or D) and `params`
- `windows` with `train_start`, `validation_start`, `holdout_start`, `holdout_end`
- `line_sign` with `ok`
- `canaries` with `C_SHUF` (`ok`) and `C_FUT_B` (`bites`)
- `artifact_sha256`
  </action>
  <verify>
    <automated>.venv/Scripts/python -m pytest tests/test_nba_ml_v10.py tests/research/test_nba_ml_v10_challenger.py tests/test_artifact_hash_verification.py -o addopts='' -q && .venv/Scripts/python -c "import json; f=json.load(open('outputs/nba/ml_v10_challenger/fit_selection.json')); assert f['holdout_outcomes_read']==0, f['holdout_outcomes_read']; sel=f['selected']; assert sel['margin']['family'] in ('R','X') and sel['total']['family'] in ('R','X') and sel['win']['family'] in ('R','X','D'), sel; assert f['windows']['holdout_end']<'2026-07-01' and f['line_sign']['ok'] and f['canaries']['C_SHUF']['ok'], (f['windows'], f['line_sign'], f['canaries']); assert 'bites' in f['canaries']['C_FUT_B']" && .venv/Scripts/python -c "import sys; sys.path.insert(0,'src'); from model_prediction.models.nba_ml_v10 import nba_ml_v10_model; m=nba_ml_v10_model(); print(m.version)" && test ! -e outputs/nba/ml_v10_challenger/holdout_result.json && test ! -e outputs/nba/ml_v10_challenger/read_log.jsonl && .venv/Scripts/ruff check src/model_prediction/models/nba_ml_v10.py tests/test_nba_ml_v10.py tests/research/test_nba_ml_v10_challenger.py scripts/nba_research/ml_v10/challenger.py && .venv/Scripts/ruff format --check src/model_prediction/models/nba_ml_v10.py tests/test_nba_ml_v10.py tests/research/test_nba_ml_v10_challenger.py scripts/nba_research/ml_v10/challenger.py && git diff --quiet HEAD -- src/model_prediction/models/nba_anchor_v10.py src/model_prediction/models/nba_v9.py src/model_prediction/models/nba_v91.py src/model_prediction/models/nba_player_v10.py src/model_prediction/models/ncaab_spread_v6.py config/models/nba-anchor-v10.json config/models/nba-spread-margin-v9.json config/models/research/nba-anchor-v10.json config/models/research/nba-spread-margin-v9-1.json config/models/research/nba-total-margin-v9-1.json config/model.yaml src/model_prediction/cli/forecast_nba_anchor_v10.py src/model_prediction/nba_replay_harness.py src/model_prediction/nba_v10_engines.py src/model_prediction/features src/model_prediction/validation.py src/model_prediction/learned_forward.py scripts/nba_v10 scripts/nba_research/lab_261127 scripts/nba_research/challenger_261127 scripts/nba_research/forward_261127 scripts/nba_research/daily_261127 outputs/nba/v10_forward/PREREG_FORWARD.md outputs/nba/v10_harness</automated>
  </verify>
  <done>
- Every behavior test passes after being seen failing.
- G-S and C-SHUF pass. C-FUT-b is recorded, biting or "canary insensitive".
- The artifact verifies and the factory loads it with golden predictions.
- fit_selection.json records the mechanical selection, with holdout_outcomes_read 0.
- No holdout_result.json and no read_log.jsonl exist ([HEAD=absent EXPECT=absent]).
- The pin-1 commit holds only this task's files (checked with `git diff --cached --name-only`).
  </done>
</task>

<task type="auto">
  <name>Task 3: Read code pinned, holdout read once, live era read once, report, check, forward spec, ROADMAP item, SUMMARY</name>
  <files>scripts/nba_research/ml_v10/challenger.py, tests/research/test_nba_ml_v10_challenger.py, outputs/nba/ml_v10_challenger/holdout_result.json, outputs/nba/ml_v10_challenger/same_game_holdout.csv, outputs/nba/ml_v10_challenger/same_game_live.csv, outputs/nba/ml_v10_challenger/wf2027_models.json, outputs/nba/ml_v10_challenger/result.json, outputs/nba/ml_v10_challenger/read_log.jsonl, outputs/nba/ml_v10_challenger/REPORT.md, docs/ROADMAP.md, .planning/quick/261202-ijd-shadow-ml-nba-challenger-nba-ml-v10-and-/261202-ijd-SUMMARY.md</files>
  <action>
**Step A, pin 2 (no reads).** Add `holdout`, `live`, `report` and `check`, each read subcommand with a `--dry-run` mode, and their synthetic tests. Run the tests.

Run the dry runs (Obs 263). Neither writes nor logs anything:
- `holdout --dry-run` runs the identical scoring code on the last 30 validation dates. Their outcomes are already used, and the v9.1 rows exist for them.
- `live --dry-run` builds the live cohort and runs the planning check. It computes the reference-only metrics already read in planning and an identity compute (v10 against itself), and prints no ML number.

Commit by explicit path before any real read.

Read subcommand rules:
- `holdout` and `live` refuse unless `git diff --quiet HEAD --` passes on the script, the module and the artifact.
- A code fix found during a read is committed and disclosed before the rerun. Never change features, heads, windows, seed, metrics or labels.

Synthetic tests to add:
- final pre-tip selection: created == start is excluded; the latest before start wins; -0500 offsets parse as instants
- lr-v5 P(home) orientation
- picked-side rules and the 0.5 winner credit
- labels at CI boundaries and the FEW-CLUSTERS flag
- Wilson intervals
- the bootstrap draw equals the reference draw for the seed
- read-once refusals
- `check()` failures

**`holdout`.**
- **Refuses if:**
  - holdout_result.json exists
  - the artifact sha256 differs from fit_selection.json
  - `git cat-file -e HEAD:config/models/research/nba-ml-v10.json` fails
  - the history-store, feature-rows or v91-rows sha256 differs from the manifest
- Every refusal and the extraction check (holdout counts equal the manifest's n_holdout and the A-v10 n) run BEFORE one line is appended to read_log.jsonl (UTC time, HEAD sha, artifact sha).
- Loads rows with allow_holdout=True and scores, on A-v10, A-v91 and A-3:
  - P-frozen, P-wf (refits inside this read)
  - line-aware (close input)
  - `nba-ml-anchor-v10` (lambda refit on the ML heads, the `lambda_ml` block of fit_selection.json; close + lambda_served * (ML mean - close)), paired against v10 on margin MAE, total MAE, win log loss and Brier; with lambda_served 0 it equals v10 by construction and the report says so
  - HCO, ELO
  - v10 (close; derived P(home))
  - v9.1 (replay)
- Every pinned metric, paired difference, label, calibration bin, slice and disagreement table.
- P-wf against P-frozen, labelled secondary.
- The forward-test inputs (delta, s_d, DEFF, n_min, earliest date).
- Writes holdout_result.json and same_game_holdout.csv, one row per holdout game in A-v10 or A-v91, with these columns:
  - event_id, date, season, season_type, teams
  - actual margin, total, home_win
  - P-frozen, P-wf and line-aware margin / total / p_home
  - v10 margin / total / p_home
  - v9.1 margin / total / p_home
  - HCO and ELO outputs
  - set flags

**`live`.**
- Refuses unless holdout_result.json exists, and refuses a second run.
- Builds the cohort exactly as pinned, from the ledger opened read-only.
- Before any ML number, a planning check on ET dates through 2026-12-01; any mismatch stops the run before the log append:
  - n == 75 on 10 dates
  - `blended_mean` == `anchor_mean` on every row (1e-9)
  - anchor margin MAE 9.67 +- 0.05, anchor total MAE 14.83 +- 0.05, anchor total bias +4.38 +- 0.05
  - corr(anchor margin, actual) > 0
  - the ET date via `domain.EASTERN` equals UTC minus 5 h on every row
- Actual scores come from the settled row's decision payload, else the frozen store by event_id, else the live store. Unmatched games are counted, never guessed.
- The reported tables use every scored game up to the latest fully scored ET date at read time; the planning check stays on dates through 2026-12-01.
- ML projections:
  - P-frozen from `live_feature_rows.jsonl`, which G-P proved equal to the serving path
  - P-wf2027 refit on all rows before ROW_END, its weights written to wf2027_models.json with a sha256
  - line-aware with the final rows' `anchor_mean` as line inputs, labelled as trained on closes
  - `nba-ml-anchor-v10` with the final rows' `anchor_mean` as the anchor and `lambda_ml` from the artifact, paired against v10 (descriptive, 10 date clusters)
- References: v10 (stored), the stored engine `model_mean` labelled per row by `model_source`, and lr-v5 as served.
- Tables:
  - overall
  - per market (moneyline, spread, total)
  - per ET day
  - picked-side agreement
  - disagreements (top 10 per market)
  - calibration bins
  - labels with FEW-CLUSTERS flags and iid sensitivity intervals
- Writes same_game_live.csv, one row per live game, with these columns:
  - event_id, ET date, teams
  - anchor_source, model_source
  - contract lines
  - actuals
  - P-frozen, P-wf2027 and line-aware outputs
  - v10 blended means and derived p_home
  - stored engine means
  - lr-v5 p_home
  - v10 stored sides and ML sides
- Appends its read_log line after its checks, then merges everything into result.json.

**`result.json` keys the verify reads.**
- `holdout`:
  - `reads`, `n_vs_v10`, `n_vs_v91`
  - `labels` with `vs_v10` and `vs_v91`, each holding `margin_mae`, `total_mae`, `win_log_loss`, `win_brier`, `winner_correct`
- `live`:
  - `reads`, `n`, `n_dates`
  - `labels` with:
    - `vs_v10`: the same five
    - `vs_engine`: `margin_mae`, `total_mae`, `winner_correct`
    - `vs_lr_v5`: `win_log_loss`, `win_brier`, `winner_correct`
- `forward_test` with `n_min` or `status` = "not powerable".
- `input_sha256`, `artifact_sha256`.
- `protected_dirty_hashes_end`, compared with Task 1's values. Any change is reported. This task never writes those files.

**`report`.** Renders REPORT.md from result.json, fit_selection.json, reproduction.json and manifest.json. Sections, in order:
1. Scope and what did not change, including the registry decision and its reasons
2. Facts established while planning
3. Data, history window and gates (G-W, G-P, G-H, G-L, C-FUT-a, availability census, union and renames)
4. Model family selection on validation (every candidate) and baselines
5. What the model learned (importance, gain or coefficients, attribution vs HCO and ELO)
6. Leak checks and line sign (G-S, C-SHUF, C-FUT-a, C-FUT-b)
7. Walk-forward (validation segments; holdout segments)
8. Locked holdout: same-game comparison vs v10 (the close) and vs v9.1 (replay)
9. Live era from 2026-11-21: same-game comparison vs v10, the stored engine and lr-v5
10. Line-aware variant (labelled)
11. Pre-registered forward test
12. Caveats
13. Promotion
14. Deviations
15. Reading

The renderer:
- puts an "Inclusion:" line (window, n, dates, filter) within the 3 lines above every table
- states every probability in % or as a 0-1 value
- leaves the literal placeholder `TO BE WRITTEN` in Reading and Deviations

**`check`.** Fails on:
- a missing section
- a table without an Inclusion line in the 3 lines above it
- the case-insensitive banned-framing list: `\bCLV\b`, `closing[- ]line value`, `beat(s|ing)? the (market|close|line)`, `\bedge\b`, `out-?predict`
- the odds-token regex `(?<![\w.])[+-](1\d\d|[2-9]\d\d)(?![\w.])`
- the placeholder

**Run.** `holdout` once, then `live` once, then `report`. A code bug (not a disliked result) is handled as follows:
- fix it
- keep the first output as `*_run1.json`
- disclose it in Deviations

**Hand-written sections.** Every number is quoted from result.json.
- **Caveats must state:**
  - On the holdout, v10 is the close: post-decision information that favours v10.
  - The holdout is not unread (Facts 5). v9.1, the anchor lambda and lr-v5 were fitted or tuned inside it.
  - G-L's replay-vs-served gap for the engine reference.
  - The live era is 75 games on 10 dates, descriptive only, and its v10-only numbers were seen in planning.
  - The spread engine reference is v9 before 2026-11-28 and v9-1 after.
  - The line-aware variant is trained on closes and served on decision-time anchors.
  - The frozen model is fit on seasons through 2019-20. P-wf shows what refitting changes.
  - The live store's possible 4,000-row cap would make the window fail closed late in 2026-27.
  - The v10 forward track (PREREG_FORWARD.md) scores line moves, not outcomes; its scripts were not run.
- **Reading** (10-20 lines, plain words):
  - whether nba-ml-v10 predicts margins, totals and winners more accurately than v10 and than the v9-family engine, on the holdout and in the live era, metric by metric with intervals
  - whether it beats the trivial baselines, which shows whether any gain is attributable
  - what it learned
  - where it does not hold up, stated plainly
  - whether the forward test is worth running
- **Promotion** must say:
  - promotion is a separate operator decision
  - `python -m model_prediction.model_promotion promote` was not run
  - no registry entry exists
  - the artifact is research_shadow and not served

Run `check` until it exits 0, editing prose only.

**ROADMAP.** If `git status --short docs/ROADMAP.md` prints nothing, add one open-item bullet to docs/ROADMAP.md. It names:
- the nba-ml-v10 forward read, with n_min and earliest date or "not powerable"
- the live-store cap observation
- the operator decision

Otherwise skip the edit and say so in the SUMMARY.

**SUMMARY.** Write `.planning/quick/261202-ijd-shadow-ml-nba-challenger-nba-ml-v10-and-/261202-ijd-SUMMARY.md` with:
- commits
- gates
- the selection per head
- canaries
- the holdout and live headline tables with labels
- the forward spec
- deviations, including `--no-verify`
- which parallel subagents were used
- the statement that nothing outside this plan's files changed

Do not commit the SUMMARY or edit STATE.md; the orchestrator owns them.

**Commit.** Commit the read outputs, REPORT.md and the ROADMAP item by explicit path, with the same rules. Do not push.
  </action>
  <verify>
    <automated>.venv/Scripts/python -m pytest tests/test_nba_ml_v10.py tests/research/test_nba_ml_v10_challenger.py tests/test_artifact_hash_verification.py -o addopts='' -q && .venv/Scripts/python scripts/nba_research/ml_v10/challenger.py check && .venv/Scripts/python -c "import json; r=json.load(open('outputs/nba/ml_v10_challenger/result.json')); f=json.load(open('outputs/nba/ml_v10_challenger/fit_selection.json')); assert r['holdout']['reads']==1 and r['live']['reads']==1, (r['holdout']['reads'], r['live']['reads']); assert r['artifact_sha256']==f['artifact_sha256']; L={'IMPROVES','NO-DIFFERENCE','WORSE'}; M=('margin_mae','total_mae','win_log_loss','win_brier','winner_correct'); h=r['holdout']['labels']; assert all(h[ref][m] in L for ref in ('vs_v10','vs_v91') for m in M), h; v=r['live']['labels']; assert all(v['vs_v10'][m] in L for m in M) and all(v['vs_lr_v5'][m] in L for m in ('win_log_loss','win_brier','winner_correct')), v; assert r['holdout']['n_vs_v10']>=3900 and r['live']['n']>=75 and r['live']['n_dates']>=10, (r['holdout']['n_vs_v10'], r['live']['n']); assert 'n_min' in r['forward_test'] or r['forward_test'].get('status')=='not powerable'; lines=[l for l in open('outputs/nba/ml_v10_challenger/read_log.jsonl') if l.strip()]; assert len(lines)==2, len(lines)" && .venv/Scripts/python -c "import subprocess; out=subprocess.run(['git','log','807aa0b91f69a8a05b08710e415730d1a74be2dc..HEAD','--grep=261202-ijd','--name-only','--format='],capture_output=True,text=True,check=True).stdout.split(); ok=('src/model_prediction/models/nba_ml_v10.py','tests/test_nba_ml_v10.py','scripts/nba_research/ml_v10/','tests/research/test_nba_ml_v10_challenger.py','config/models/research/nba-ml-v10','outputs/nba/ml_v10_challenger/','docs/ROADMAP.md','.planning/quick/261202-ijd','.planning/STATE.md'); bad=[p for p in out if not p.startswith(ok)]; assert out and not bad, bad" && .venv/Scripts/ruff check scripts/nba_research/ml_v10/challenger.py tests/research/test_nba_ml_v10_challenger.py && .venv/Scripts/ruff format --check scripts/nba_research/ml_v10/challenger.py tests/research/test_nba_ml_v10_challenger.py && git diff --quiet HEAD -- config/models/research/nba-ml-v10.json src/model_prediction/models/nba_anchor_v10.py src/model_prediction/models/nba_v9.py src/model_prediction/models/nba_v91.py src/model_prediction/models/nba_player_v10.py src/model_prediction/models/ncaab_spread_v6.py config/models/nba-anchor-v10.json config/models/nba-spread-margin-v9.json config/models/research/nba-anchor-v10.json config/models/research/nba-spread-margin-v9-1.json config/models/research/nba-total-margin-v9-1.json config/model.yaml src/model_prediction/cli/forecast_nba_anchor_v10.py src/model_prediction/nba_replay_harness.py src/model_prediction/nba_v10_engines.py src/model_prediction/features src/model_prediction/validation.py src/model_prediction/learned_forward.py scripts/nba_v10 scripts/nba_research/lab_261127 scripts/nba_research/challenger_261127 scripts/nba_research/forward_261127 scripts/nba_research/daily_261127 outputs/nba/v10_forward/PREREG_FORWARD.md outputs/nba/v10_harness</automated>
  </verify>
  <done>
- The holdout and the live era were each read exactly once: read_log.jsonl has 2 lines ([HEAD=absent EXPECT=2 lines]), both timestamped after the pin-2 commit.
- REPORT.md passes check. Every table has n and an Inclusion line.
- Labels exist for the pinned metrics in both windows. They are whatever the data say; nothing asserts that nba-ml-v10 wins.
- The artifact sha256 equals the pin-1 value.
- Every commit carrying `261202-ijd` touches only this plan's paths.
- The SUMMARY is written.
  </done>
</task>

</tasks>

<threat_model>
## Trust Boundaries

| Boundary | Description |
|----------|-------------|
| research code to serving config | config/production.yaml (dirty with another session's NBA route hunk), config/model.yaml, the v10 and v9.1 artifacts and the buyer state decide what serves and trades |
| research code to the runtime ledger | ledgers.db under the runtime root is live evidence written by scheduled runs |
| evaluation windows to the fit | holdout and 2026-27 outcomes must not shape features, heads, hyperparameters or selection |
| pinned analysis to results | grids, tie bands, thresholds, seed, metrics and labels could drift after outcomes are seen |
| live store to features | the live store is rewritten many times a day and may be capped at 4,000 rows; history composition decides features |
| shared dirty checkout to commits | 144 unrelated dirty paths, including portfolio/auto_executor.py, auto_buyer_worker.py and the untracked NBA ML v6 trial |

## STRIDE Threat Register

| Threat ID | Category | Component | Severity | Disposition | Mitigation Plan |
|-----------|----------|-----------|----------|-------------|-----------------|
| T-261202-ijd-01 | Elevation of privilege | config/production.yaml, config/model.yaml, auto_buyer_state.json | high | mitigate | No registry entry, route, cohort or buyer change. An AST test proves nothing under src/ imports the module. Commits are explicit-path, with `git diff --cached --name-only` inspection, and the final verify checks that every `261202-ijd` commit touches only allowlisted paths. |
| T-261202-ijd-02 | Tampering | runtime ledgers.db | high | mitigate | SQLite is opened only as URI `file:...?mode=ro`; nothing is written under the runtime root. Outputs go to outputs/ and data/research/nba_ml_v10 only. |
| T-261202-ijd-03 | Information disclosure | holdout and 2026-27 outcomes into the fit | high | mitigate | Every fit loader asserts ROW_END. Loaders mask y and `elo_diff_post` on holdout rows unless allow_holdout. `holdout_outcomes_read` = 0 is recorded and tested. Live-era rows carry no outcome until the `live` read. |
| T-261202-ijd-04 | Information disclosure | point-in-time features | high | mitigate | `day_features` raises on any record at or after ET midnight. TargetGame carries no score fields. C-FUT-a is real-data and synthetic. G-W audits every row. G-P proves serving-path equals training-path features on the live era. |
| T-261202-ijd-05 | Repudiation | post-hoc changes to the analysis | high | mitigate | Everything is pinned in this plan and asserted in code. Pin 1 (artifact) and pin 2 (read code) are committed before the reads. Each read is logged, refuses a second run, and runs its refusals and extraction checks before the log line. Reruns keep `*_run1.json` and are disclosed. |
| T-261202-ijd-06 | Tampering | v10, v9, v9.1 modules and artifacts | high | mitigate | Every task verify runs `git diff --quiet HEAD` on the clean protected list. The v9.1 engines are loaded hash-verified and only read. |
| T-261202-ijd-07 | Spoofing | replayed references presented as served | medium | mitigate | The holdout v10 is labelled "the close (post-decision)", the derived P(home) is labelled, G-L measures the engine replay-vs-served gap, and live-era references use stored served values. |
| T-261202-ijd-08 | Denial of service | scheduled runs on a memory-pressured host | medium | mitigate | Heavy subcommands refuse during 00:20-01:20 ET; at most 4 workers with OPENBLAS_NUM_THREADS=1. |
| T-261202-ijd-SC | Tampering | npm/pip/cargo installs | high | mitigate | No package install: xgboost, scikit-learn, numpy and scipy are already pinned and present. Any install attempt is out of scope and stops for a blocking human check. |
</threat_model>

<verification>
Baselines (measured while planning):
- `git diff --quiet HEAD --` on the clean protected list in every task verify: [HEAD=exit 0 EXPECT=exit 0 after every task].
- Dirty protected hash-objects, recorded at Task 1 start and re-read at Task 3 end: [HEAD=582263370dd5 / b9ac955ca2bb / ba051b48c282 / 8502ef15a983 EXPECT=unchanged by this task; any change is reported with its source].
- config/models/research/nba-ml-v10.json: [HEAD=absent EXPECT=present after Task 2, unchanged by Task 3].
- outputs/nba/ml_v10_challenger/: [HEAD=absent EXPECT=present after Task 1].
- holdout_result.json and read_log.jsonl: [HEAD=absent EXPECT=absent after Task 2; present after Task 3, read_log with 2 lines].
- Rows and split: [HEAD=20,500 rows on 3,277 dates, validation 2020-03-10, holdout 2023-05-08 EXPECT rows within +-5, boundaries equal].
- Live cohort: [HEAD=75 games on 10 ET dates through 2026-12-01; anchor margin MAE 9.67, total MAE 14.83, total bias +4.38 EXPECT equal within the pinned tolerances].

Tests and lint:
- Only the two new test files run, plus tests/test_artifact_hash_verification.py, which rglobs config/models and so is directly affected by the new artifact [HEAD=4 passed EXPECT=4 passed]. All run with `-o addopts=''`. `pytest tests/` is never run (project rule).
- ruff check, ruff format --check and mypy pass on every touched .py file.

Commits:
- Order:
  1. Task 1
  2. Task 2 (pin 1: selection and artifact)
  3. Task 3 step A (pin 2: read code, after the dry runs)
  4. Task 3 reads and report

  `git log --oneline -4` shows this order. Both read_log.jsonl timestamps come after the pin-2 commit time.
</verification>

<success_criteria>
- The operator has one report that says plainly whether a trained, line-free NBA model predicts margins, totals and winners more accurately than the serving nba-anchor-v10 and its hand-built engines. It answers this:
  - on a locked walk-forward holdout of about 4,000 games
  - on the 75-plus settled live-era games (descriptive)
  - with same-game paired intervals, baselines, importance, leak checks and a walk-forward
- nba-ml-v10 exists as a hash-verified, golden-checked, non-serving research artifact with a pre-registered forward test that needs no wiring.
- Nothing that serves, trades or is registered changed. Promotion is left to the operator.
</success_criteria>

<output>
Create `.planning/quick/261202-ijd-shadow-ml-nba-challenger-nba-ml-v10-and-/261202-ijd-SUMMARY.md` when done
</output>
