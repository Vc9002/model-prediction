# T3 progress note (not committed)

Commit: 7dcb4d51 fix(ncaab): require margin_engine v7 for v7 buyer cohorts; surface v7->v6 fallback count (quick-261126-uwm T3)
13 files: cohort_engine_guard.py (new), auto_executor.py (4 hunks, blob-staged), auto_buyer_report.py,
ncaab_spread_v6.py, ncaab_v7_serving.py, college_basketball_forward.py, tests/test_auto_buyer_cohorts.py,
test_auto_buyer_report.py, test_ncaab_v7_serving.py, test_college_basketball_forward.py, test_auto_buyer_live_fixes.py,
test_auto_buyer_resting_lifecycle.py, test_live_order_safety.py.

## Staging proof
- The method was validated before the edits: the CR-stripped working file minus the other session's patch hashed to the HEAD blob f5986a64.
- After the edits:
  - The CR-stripped pre-edit copy differed from the current copy by exactly my 4 hunks.
  - The other session's patch reverse-applied cleanly (offset 9, no fuzz).
  - The staged blob compiled.
- `git diff --cached` on auto_executor showed 4 hunks and 0 other-session lines.
- `git show HEAD -- auto_executor.py | grep -c '^+        "ncaaf",'` gives 0. The same grep on the unstaged `git diff` gives 1. The unstaged diff is still 13 insertions, the other session's two hunks.
- The pre-commit hook stashed and restored the unstaged files. I took sha256 of all 109 other-session dirty or untracked files, auto_executor.py among them, before the commit and checked them after: all OK, and auto_executor.py is still CRLF and byte-identical.
- Detached worktree at HEAD (E:/MP-wt/uwm-t3v, since removed):
  - test_auto_buyer_cohorts, report, v7_serving, live_fixes, resting_lifecycle and live_order_safety: 532 passed, 1 skipped.
  - v7_serving plus forward: 60 passed, 1 skipped.
  - The skip is the untracked research component cache at test_ncaab_v7_serving.py:69. It is data/ and absent from worktrees.
  - A scratchpad worktree path failed first (Filename too long). Nothing was created.

## Live evidence (read-only, after the fact)
- The 00:30 ET daily (05:30Z) ran with the T3 working tree. daily_2026-11-27.log carries the NCAAB result
  `"margin_engine": {"configured_engine": "v7", "games": 2146, "v7_served": 2098, "v6_served": 48,
  "v6_served_d1_vs_d1": 0, "slate_fallback": null}`. That confirms the sink. With no fallback, no ERROR line was emitted.
  `games` counts upcoming entries, and the forecast builds one per priced market line (game_key = identity_index), so it is not distinct events.
- Auto-buyer cycles since 05:02Z ran the gate from the working tree:
  - today's skip log has 0 rejected_margin_engine;
  - paper ncaab-spread-v7 rows passed the gate and stopped later at rejected_future_slate;
  - the live pass is skipped while live is disabled.

## (a) Cohort engine gate (UWM-T3a)
- New module `src/model_prediction/portfolio/cohort_engine_guard.py`:
  - `ENGINE_TAGGED_COHORT_MODELS` = {ncaab-spread-v7: v7, ncaab-moneyline-v7m: v7}
  - `required_margin_engine`, `load_pick_margin_engines` and `margin_engine_refusal`.
  - The loader is read-only (`mode=ro`), reads 500 ids per chunk, and parses `feature_payload_json` in Python. It lists one tag per ledger copy, '' when a copy is untagged or its JSON is bad, and returns None when the DB is missing or raises sqlite3.Error.
  - The refusal returns None for any model outside the map. For a v7 id it returns, in order: unreadable (engines None); missing (no entry, or any '' copy); `margin_engine_<tag>` for the first copy that disagrees.
- `auto_executor.py` got four hunks, all far from the other session's @@ -913 / @@ -3528 hunks:
  - the import, with `_load_pick_margin_engines` aliased so tests can monkeypatch it;
  - a `rejected_margin_engine` counter;
  - the engine load next to `_load_pick_input_flags`, run only when a cohort's model is in the map, otherwise `{}`;
  - the gate right after `result.cohort_matched += 1`. It increments the counter, calls `skip_log.note(detail=<reason>)`, logs a warning, then `continue`.
- `auto_buyer_report.py` parity:
  - `_pick_context` carries `margin_engine` from the decision-payload snapshot features.
  - `_match_cohort(..., margin_engine=)` returns None when a v7 id's tag is not v7.
  - `_base_rows` passes the tag through. The stored-label override is untouched.
- Real-ledger smoke (read-only, E:/model-prediction-runtime/ledgers/ledgers.db):
  - The 5 most recent ncaab-spread-v7 picks and the 5 most recent ncaab-moneyline-v7m picks each gave ['v7'] with refusal None.
  - Census of every copy: spread-v7 has 1,917 flat rows, all v7. v7m has 764 flat rows, all v7. There is no Main copy.
  - Buyer JSONL: 16 live and 11 paper v7-id rows, 0 refusals.
  - Report path (`_pick_context`, decision payload): all 16 live and 11 paper rows are tagged v7. 16 live and 3 paper rows have no stored cohort label, and all of them are v7-tagged, so the report labels on real data do not change.

## (b) Visible fallback (UWM-T3b)
- `ncaab_spread_v6.py`:
  - `_v7_margins` resets `_last_v7_fallback` on each call. It records `unrecognised_engine:<value>` or `v7_error:<Class>: <msg>`.
  - `predict_spreads` sets `last_margin_engine_summary` after the loop with configured_engine, games, v7_served, v6_served, v6_served_d1_vs_d1 (both teams in `self.team_priors`, no v7 margin) and slate_fallback.
  - No `feature_basis` key changed and no prediction value changed; the existing pins pass.
  - Both attributes are initialised to None in `__init__`, so `test_v7_id_is_the_v6_artifact_with_the_v7_engine`'s `vars()` comparison holds.
- `predict_spreads` is called once per slate in `forecast_ncaab_sport`, at the single `predict_games` call (~:852). The summary therefore describes the full slate. v7's internal research v6 instance is a different object, so its own summary never overwrites the served model's.
- `college_basketball_forward.py`:
  - The module has two small pure helpers: `_v7_configured` and `_v7_fallback_count` (D1-vs-D1 games v6 served under a v7 configuration).
  - `result["margin_engine"]` holds the summary.
  - It logs at ERROR when the count is above 0, or when a v7-configured slate has a slate_fallback. It does not append to `result["errors"]`; a test asserts status stays "ok".
- Sink:
  - `data/logs/daily_<date>.log` gets the printed daily report JSON (`step2_3_forecast_and_log`: 11 hits in daily_2026-11-26.log). The NCAAB result dict is printed there, so `"margin_engine": {...}` lands in the log. This is the confirmed sink.
  - The ERROR logger line: the daily CLI configures no handler (root handlers [] after importing cli.daily), so a model_prediction.* record at WARNING or above goes through logging.lastResort to stderr as bare message text. run_daily.ps1 pipes `2>&1 | Out-File`.
  - Positive control: auto_buyer_ledger's `logger.warning("Settlement traversal counted ...")` appears in daily_2026-11-20 and 2026-11-26 as `python.exe : Settlement traversal counted 0 pending rows; ...`, wrapped in PowerShell's NativeCommandError block.
  - So the line format is `python.exe : NCAAB ncaab-spread-v7: v6 served N D1-vs-D1 game(s) under the v7 engine (slate fallback: ...)`, with no `[ERROR]` prefix.

## (c) Season-rollover guard (UWM-T3c): IMPLEMENTED
- In `NCAABV7Serving.margins`, after `merged_history`, the guard computes `season_now = self._model.current_season(history, parse_utc(upcoming[0].event_start_utc))`. That is the same input `components()` uses, since `clean` keeps the order of `upcoming`. If `asof_map` is set and `season_now` is not in `tier_by_season`, it raises a ValueError naming the season and the map span. `_v7_margins` catches it, so the whole slate falls to v6 and is counted by (b).
- The guard is not in `ncaab_v7_multiseason._install_maps`.
- The test builds the instance with `object.__new__` and SimpleNamespace archive/_model. No real archive is loaded.
- Real-data check (read-only; real archive plus E:/MP/data/processed/ncaab/games.jsonl):
  - The map covers seasons 2022-2027.
  - Slates for 2026-11-27 and 2026-11-28 give season_now 2027, which is in the map, so nothing changes today.
  - A 2027-11-20 slate gives season 2028 and would raise.

## Tests (MODEL_PREDICTION_* unset, -o addopts= -q -p no:cacheprovider)
- Baseline before edits (19 files): 1012 passed.
- New tests:
  - test_auto_buyer_cohorts.py: 16 tests (guard units, loader, live, paper, unreadable, a no-tagged-cohort pass never reads SQLite).
  - test_auto_buyer_report.py: 7 parity tests.
  - test_ncaab_v7_serving.py: 6 tests (summary plus rollover).
  - test_college_basketball_forward.py: 9 tests (the helper plus a result/ERROR integration test).
- Fixture changes (inputs, no assertion weakened):
  - The test_auto_buyer_cohorts `_isolate` autouse fixture stubs `_load_pick_margin_engines` to ['v7'].
  - test_auto_buyer_live_fixes, test_auto_buyer_resting_lifecycle and test_live_order_safety: before the stub, 63 of their tests failed because the tmp setup has no tagged ledger. The same stub went next to each file's `_load_pick_input_flags` stub, and they then passed 331.
  - test_auto_buyer_report: the ledger fixture now writes `features.margin_engine` when the pick sets it. The v7 rows `pa`, plus a new ledger row for `pc` (which had no ledger context), carry 'v7'. The derived-label test writes a tagged ledger row for `pq`.
- Final run (29 files, main tree): 1165 passed, 2 failed. The 2 failures were in test_ncaab_tier1_guardrails, and that file passes alone (19 passed) and passed in the earlier batch run.
  - The failing ids were test_high_probability_picks_are_capped_to_one_unit_on_the_persisted_row and test_balanced_totals_line_comes_from_fresh_bbo_mids_not_slate_prices.
  - Cause, INFERRED (their assertion output was not captured): the module sets `NOW = datetime.now(UTC)` at import, and its quotes are 60 s old against the 300 s freshness rule. In a 9-minute combined run under load, the quotes would have gone stale before those tests ran.
  - Not a T3 effect: the file passes alone at the same code.
- The 29 files: the plan's 12, plus every clean file that names a v7 id or the changed modules:
  - auto-buyer: audit_1126, limit_price_edge, ops_live_guards, tracking, telegram_control, auto_buyer_clv, ordering_and_lineage;
  - calibration_pipeline;
  - NCAAB: ncaab_restore_wiring, main_totals, scoreboard_features, tier1_guardrails, ncaab_v6, v6_review_fixes, v7_multiseason, v7_shadow;
  - production_registry.
- After the last edit (a mypy narrowing on one line of college_basketball_forward), test_college_basketball_forward was rerun: 43 passed.
- ruff check and ruff format --check pass on all 13 files. The pre-commit ruff and ruff-format hooks passed.
- mypy --follow-imports=silent: guard, v7_serving, spread_v6 and report are clean. college_basketball_forward has 7 errors, none in T3 lines; my one new union-attr error was fixed.
- The other session's dirty test files (test_ncaab_auto_buyer_paper_trial, test_auto_polymarket_buyer, test_auto_buyer_worker_pair) were run and not edited. They all pass.

## Revert-to-prove
- (a) buyer gate. `margin_engine_refusal` was forced to None, in the guard module; auto_executor.py was not touched. Three tests failed: live_v7_cohort_refuses (bought p-none, p-v6, p-v7), paper_v7_cohort_refuses and unreadable_engine. Restored: 3 passed.
- Report parity. The check was disabled and 4 failed: the [v6]/[None] cases of both parity tests. Restored: 7 passed.
- (b) summary assignment. It was dropped and 5 failed: counts_the_fallback, no_fallback, partial, engine_summaries and rollover_counted. Restored, they passed.
- (c) guard. It was disabled and 2 failed: past_the_conference_maps and rollover_counted. Restored, they passed.
- Forecast wiring. The result key and alarm were disabled and 3 of 3 `on_the_result_and_logged_at_error` cases failed. Restored.
- Restoration was exact: `git diff` of the 4 reverted files was byte-identical to the pre-revert snapshot, and the sha256 of all 5 files was OK.

## Deviations
1. Commit trailer. The launch prompt asked for `Co-Authored-By: Claude Sonnet 5.5`. I used `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`, as T2 did, because the plan, the harness attribution rule and the model actually running all say Opus. Amend if Sonnet is wanted.
1b. Precondition slip. The one-line mypy fix to college_basketball_forward.py landed at 05:30:18Z, 15 s after the 00:30 ET daily started (05:30:03Z). I did not re-check runs.db before that edit. The file was complete and valid at every write, and the change has no behavioural effect. The daily completed normally with the new result key.
1c. Revert-to-prove ran on the live tree.
    - The reverts took place between about 05:22Z and 05:27Z. Each was restored, and the guard was restored at 05:23:35Z. runs.db shows no auto-buyer or daily run in that window: auto-buyer ran 05:15:01-05:15:41 and then 05:30:01. The only other runs were nba-pretip-capture (05:20), ncaaf-prekickoff-capture (05:25) and 4 auto-buyer-cancel runs. The cancel worker does not import auto_executor.
    - The commit hook ran at 06:16:33Z. The last run before it was auto-buyer-cancel at 06:16:02-06:16:04, and none was in progress.
    - The skip-log evidence ("0 rejected_margin_engine") covers cycles 05:31, 05:45, 06:01, 06:10 and 06:15. All of them come after the gate landed (05:02:26Z) and fall outside the revert window.
2. Subject: the launch prompt's subject, not the plan's.
3. Three clean test files were stubbed and added to the commit: test_auto_buyer_live_fixes, test_auto_buyer_resting_lifecycle and test_live_order_safety. The plan allowed this.
4. The cohort skip record carries the refusal kind in `detail` (via `skip_log.note`). The plan did not name this.
5. The report's unlabelled-row derivation now requires the v7 tag. A historical v7 row with no stored cohort label and no ledger context drops to "unlisted". Real data: 0 rows affected.

## Gate-masking trace
A scratch pytest plugin wrapped `auto_executor._load_pick_margin_engines` with an autouse fixture and logged every call by test id. I ran it over the 14 unstubbed affected files: drawdown, input_gate, audit_1126, limit_price_edge, ops_live_guards, tracking, telegram_control, calibration_pipeline, ncaab_restore_wiring, auto_buyer_clv, ordering_and_lineage, and the 3 dirty files. The fixture ran in all 495 tests and recorded 0 loader calls. No unstubbed test reaches the gate, so none can pass because the gate refuses first.

## Plan-vs-reality finding (not fixed)
- `games` and `v6_served_d1_vs_d1` count upcoming entries, which are priced market lines (2,146 on the 11-27 slate), not distinct games. The ERROR text says "game(s)". The count is truthful about entries that v6 served, but it overstates games when one game has several lines. Fix later by counting distinct (away, home, start), or rename the key.

## Residual risks / watch items
- Dual tier: every v7/v7m copy today is flat. If a future Main writer drops the tag, the row refuses (fail closed). Watch for it.
- The paper-trial whitelist path (`portfolio/ncaab_paper_trial.py`, the `paper_ncaab_spread_v6_trial` path) is not cohort-driven and is not gated. It is the other session's file and was left alone.
- The engine read is a second pick_id IN-query on the 1.7 GB ledger per pass, the same cost as `_load_pick_input_flags`.
- The unknown-engine branch has configured_engine '<value>' rather than 'v7', so it does not alarm at ERROR. The v7 factory hard-sets 'v7'.
- v7's own skip of a game that is D1-vs-D1 in the v6 map is counted as a fallback. A game v7 skips because it is not D1 in v7's own map, but is D1 in v6's map, counts too. That is the intended alarm.
- The ERROR line has no `[ERROR]` prefix in the daily log (lastResort). The result key is the dependable sink.
