# NCAAB deep audit: work packages (HEAD 0abfd0a3, 2026-11-26)

Orientation facts:
- Total v6 window in runtime state is now 5-8% (operator 2026-11-26; backup auto_buyer_state.pre_total_5_8_20261127T014039Z.json); CLAUDE.md/HANDOFF/PROJECT_STATUS still say 5-12%.
- Two buyer books: root auto_buyer_ledger.jsonl has 25 rows (16 spread v7, 8 total v6, 1 manual) = the 24 live buys; paper_auto_buyer/auto_buyer_ledger.jsonl has 18 rows.
- Registry labels: ncaab-moneyline-v7m is serving_status: candidate though champion; ncaab-spread-v7 is evidence_status: historical_only.

## COMMON BLOCK (applies to every WP)

Repo `E:\MP`, HEAD `0abfd0a3`; runtime `E:\model-prediction-runtime`. Read `E:\MP\CLAUDE.md` ("The one invariant", "Durable contracts"). READ-ONLY.

Forbidden:
- Writing, editing, creating or deleting any file, scratch files included.
- Any `python -m model_prediction ...` CLI (settle, forecast, calibrate, model_promotion, auto-buyer, telegram_control).
- Any `scripts/*` replay or ablation (they write outputs/).
- Any `scripts/ncaab_research/grader*.py` (appends to read_log.jsonl and burns a pre-registered read).
- Network calls, git mutations, taking any .lock.
- Touching auto_buyer_state.json except to read it.

Allowed:
- Grep, Read, Glob.
- `E:\MP\.venv\Scripts\python -I -c ...` importing repo modules and calling pure functions in memory.
- SQLite via `sqlite3.connect('file:<path>?mode=ro', uri=True)` (no sqlite3 CLI exists).

Data facts:
- Ledger: `E:\model-prediction-runtime\ledgers\ledgers.db` (~1.7 GB), tables ledger_records, ledger_events, ledger_runs. The 4 KB ledgers.db at the runtime root is a decoy. docs/NCAAB_LOSS_AUDIT_2026-11-10.md cites an old path.
- Casing: ledger_records.sport = 'ncaab' lowercase; buyer JSONL uses 'NCAAB'. Tiers: main, flat.
- Status: most rows 'superseded'; the 30 UConn/UMass/Rutgers collision rows are 'archived'. Always filter status.
- Query discipline: filter on sport first, never load whole tables. Writers are live and the host has suspected bad RAM.
- model_probability COLUMN is RAW; json_extract(decision_payload_json,'$.model_probability') is the served value.
- Spread v7 scope: analyse ncaab-spread-v7 rows from 2026-11-21 only; never pool with v6-id rows. Engine split: COALESCE(json_extract(json_extract(decision_payload_json,'$.model_input_snapshot_json'),'$.features.margin_engine'),'v6').
- Buyer books: live = <runtime>\auto_buyer_ledger.jsonl; paper = <runtime>\paper_auto_buyer\auto_buyer_ledger.jsonl. Confirm from fields.
- Prices are % or cents. Never American odds (market_quotes.american_odds exists; don't use it in output).

Already known or decided - do NOT re-report:
- Buy window gates on GROSS edge.
- docs/handoffs/HANDOFF.md section 3 "leave as is" rows.
- Park items OD-1..OD-7, SC-3, SC-4/4b, RO-1 (HANDOFF section 0 item 8).
- The 11-26 hardening commits (docs/DEBUG.md line-3 entry).
- No market-relative skill (v7 RMSE 11.46 vs close 11.19).
- School-only Oklahoma St / St Mary's non-D1 collisions (declined by decline_non_d1).
Review agents here have reported already-fixed bugs: re-check every claim at HEAD.

Evidence standard:
- CONFIRMED needs a HEAD file:line plus a concrete pick_id/row, or a deterministic in-memory repro.
- Code-reading alone, or n < 30 without an interval, is HYPOTHESIS. The 24 live and 18 paper rows always need a CI.

Output:
1. Findings ranked CRITICAL/HIGH/MED/LOW. Each: title, CONFIRMED|HYPOTHESIS, file:line, evidence (query + result), impact, suggested fix.
2. TAINTED_PICK_IDS list (pick_id + reason).
3. Open questions.
Keep the final report under ~1200 words, dense, no preamble.

## WP1 - Point-in-time and leakage; train/serve parity (v7 spread, v7m ML, v6 total)
Questions: can any served NCAAB number use information with observed_at > decision time? Do research/fit inputs equal serving inputs?
Start:
- src/model_prediction/features/base.py:270 games_before, ET-midnight cutoff.
- college_basketball_forward.py: :618 history load; :631 `observed = utc_now()` (check ordering vs slow calls and quote reads at :888 and :505-524); :810 predict_games; :416 and :438 P1 shadow (verify it can never reach probability/edge/units).
- models/ncaab_v7_serving.py: ARCHIVE_PATH:49 (data/archive/ncaab_v7_prior_seasons.jsonl.gz), load_archive:131, _ServingStats:177, et_midnight:194, NCAABV7Serving:200.
- models/ncaab_v7_multiseason.py (research fit); models/ncaab_spread_v6.py (factories ncaab_spread_v7_model, ncaab_moneyline_v7m_model); models/ncaab_total_v6.py (conference/tier priors, offseason_retention).
- features/ncaab_scoreboard_stats.py, features/ncaab_possessions.py; data/historical/ncaab_games_all.jsonl.
- outputs/ncaab/ncaab_v7_multiseason_frozen.json and data/research/ncaab_market/v7ms_components.jsonl (pinned by tests/test_ncaab_v7_serving.py:22-23, :71, :111).
Method:
1. Audit every timestamp comparison: date vs datetime granularity, same-ET-day handling.
2. Check whether conference/tier membership, neutral-site flags and the D1 map are as-of or current-season-applied-to-past.
3. In history look for non-final, postponed or 0-0 rows treated as completed; duplicate/revised event_ids (JSONL is ingest-ordered: max-scan).
4. In memory, re-predict a few past slates with history cut strictly before each tip; compare with stored decision_payload_json features.
5. Diff research feature construction vs serving, field by field.
6. Check whether CBBD/ESPN line or stat inputs used in research are current-revised rather than as-published.
CONFIRMED = a specific game whose served feature changes under a strict PIT cut.

## WP2 - Team identity resolution (forecast, settle, buyer, execution)
Question: do any other UConn/CCSU-style collisions or orientation flips remain, now or historically, in any of the four matchers?
Start:
- college_basketball_forward.py: _normalize_name:147, alias table ~150-215, _event_team_names:226, _resolve_ncaab_team:276.
- data_sources/ncaab_team_crosswalk.py.
- cli/settle.py: _normalize_settle_name:493, _team_matches_espn_competitor:536, _find_espn_result:577, _alias_team_matches:753, _resolve_side_by_name_tokens:1114.
- polymarket_matching.py: team_matches:119, match_spread_side:192.
- Memory: C:\Users\Vince\.claude\projects\e--MP\memory\project_ncaab-uconn-ccsu-collision-2026-11-18.md.
Method:
1. Pull distinct (away, home, event_id, market_slug from payload/rationale) for sport='ncaab' since 2026-11-01, all statuses.
2. For each, run the pure resolvers in memory and check slug team tokens against resolved teams.
3. Round-trip every history team name and every Polymarket name seen in odds/ncaab/*/polymarket_snapshots.jsonl through each matcher.
4. Flag many-to-one mappings and substring hits onto a different D1 school.
5. Check home/away orientation vs ESPN for non-neutral games.
6. Check settle matcher and forecast resolver agree for the same game.
CONFIRMED = a pick_id priced or graded for the wrong team/orientation.

## WP3 - Model quality vs market; are the 5-12% edge buckets meaningful?
Questions: calibration, Brier, log-loss on served probability; margin/total error vs closing line; by season, conference, line bucket, edge bucket. Does any edge bucket show realised hit rate above break-even beyond chance? Is "edge" mostly model error?
Start:
- ledger_records (settled, flat and main; ncaab-spread-v7 from 11-21; ncaab-total-v6; ncaab-moneyline-v7m).
- outputs/ncaab/research_261120/baseline_scorecard.json, .../P1_player_availability/confirmation_v5.md, outputs/ncaab/ncaab_v7_multiseason.md, ncaab_v6_settled_replay.md.
- Historical lines: data/research/ncaab_market/espn_lines.jsonl, v6_projections.jsonl, pit_features.jsonl.
- Calibrators: data/calibration/models/ncaab-*.json, calibration_pipeline.py:43-60 (engine-pure pools) and :738 (load_serving_calibrator).
Method (in memory only): reliability tables, Brier/log-loss with bootstrap CIs; hit rate vs break-even (ask) per edge bucket (0-5, 5-8, 8-12, 12%+) with binomial CI; over/under split (~78% overs); (model - close) vs (result - close) slope; optimal shrink-to-market lambda.
Hypotheses: the 5-8% total window was chosen post hoc on 27 bets; calibrators fitted on post-collision or v6-pooled rows.
CONFIRMED = statistically supported miscalibration or bucket claim, with CI.

## WP4 - Ledger, settlement, CLV and PnL correctness
Questions: are ML/spread/total grades correct incl. pushes and integer lines? Duplicate/doubleheader games? Is close captured after decision and before tip? Do PnL formulas and the three grading paths agree?
Start:
- pricing.py:57 grade_pick; sports/ncaab.py:158 grade_event.
- cli/settle.py: :82 _settle_all_unsettled, :684 _close_after_decision_kwargs, :763, :1144 _settle_by_resolution, :2098.
- portfolio/auto_buyer_ledger.py: :1975, :2131 _resolve_closing_probability_for_auto_buyer, :2235 settle_auto_buyer_ledger.
- pretip_close_capture.py:244; data_sources/polymarket_us.py:894 CLOSE_AFTER_DECISION_SPORTS.
- <runtime>\reports\auto_buyer\2026-11-25\close_clv.jsonl.
Method:
1. For every settled NCAAB row since 11-16 recompute result and PnL with the pure grader from stored scores and line; diff vs stored result and pnl_units.
2. GROUP BY ledger_tier, model_id, canonical_event_id, market_type, selection, line HAVING count(*)>1 over settled rows.
3. Count closes equal to the decision price (fake zero CLV); closes observed before decision or after tip.
4. Reconcile the live book: does sum(pnl_usd) equal -$74.90? Check each row's cost/fee/result against the SQLite row with the same pick_id.
5. Push accounting 0U push vs settlementPx (awareness only).
CONFIRMED = a row whose stored grade/PnL differs from deterministic recompute.

## WP5 - Market/price fidelity: ask, fees, edge, net_edge, freshness, pinned markets
Question: is the recorded edge on the 5-12% rows real, or an artefact of a stale, wrong-side, wrong-line, untraded-alternate or placeholder quote?
Start:
- college_basketball_forward.py: :956 edge = probability - ask; :945 has_executable_quote; :1061 50% placeholder; :356 _main_line_markets; :395 _model_line_divergence; :505-524 _quote_balance and quote age; :526 _reselect_total_main_lines.
- college_contract_evidence.py: :40 _valid_quote (:58 transact_time optional), :87, :103.
- config/model.yaml NCAAB block: max_quote_age_seconds 1800, commented as inert.
- portfolio/auto_buyer_ledger.py:158-212 (fees); polymarket_matching.py:192.
- Data: <runtime>\market_quotes.db table market_quotes (NCAAB rows stop 2026-11-26 05:42Z; confirm casing and cause), <runtime>\odds\ncaab\<date>\polymarket_snapshots.jsonl, <runtime>\research\college_contract_candidates.
Method, per settled cohort row:
1. Find quotes for same selection and line just before/after quote_observed_at_utc; compare ask, bid-ask width, depth with recorded values.
2. Verify spread sign/side convention (away line = negative of home line).
3. Check whether edge concentrates in wide/thin books or alternate lines.
4. Confirm edge is on the selection's own YES ask, not its complement.
The live book's sampled row lacks fee, net_edge, cohort, quote_observed_at_utc fields that paper rows carry; check across all live rows.
CONFIRMED = a pick_id whose recorded ask or side contradicts the quote archive.

## WP6 - Auto-buyer NCAAB cohort logic and risk caps (no live execution)
Questions: does the paper twin buy exactly what live would? Is cohort edge the saved decision edge or re-priced? Is the $25 per-game cap shared across books and across a game's spread/total/ML? Do blacklist_models (v7, v7m) and cohorts conflict? Does anything limit correlated same-slate overs given _apply_same_direction_total_cap? Can superseded re-prices be bought; how are they deduped?
Start (logic is in portfolio/auto_executor.py, not the 97-line auto_buyer_worker.py):
- :302, :401 _parse_one_cohort, :457, :826 _game_key, :837 _row_in_cohort, :893 _match_cohort.
- :1625 and :1800-2135 (cap normalisation, max_game_stake_usd default 2.50 at :510).
- :2192, :2239 _evaluate_paper_cohorts, :3513.
- :4150-4265 per-game room, "this book's earlier fills".
- portfolio/auto_buyer_report.py:179 second _match_cohort (check parity); portfolio/auto_buyer_drawdown.py; run_supervisor._worker_env (OD-4 known).
- State <runtime>\auto_buyer_state.json (read-only).
- Tests: tests/test_auto_buyer_cohorts.py, test_auto_buyer_worker_pair.py, test_auto_buyer_mode_boundary.py, test_ncaab_auto_buyer_paper_trial.py.
Method:
1. In memory apply _match_cohort/_row_in_cohort to a dict copy of the state over NCAAB ledger rows 11-21..11-26.
2. Diff vs actual buys in both JSONL books.
3. Compute worst-case exposure per game and per slate under the code paths.
CONFIRMED = a reproduced mismatch or cap breach on real rows.

## WP7 - Test coverage, code health, config/state drift
Questions: silent fallbacks breaking fail-closed? dead code? where do config, registry, state and docs disagree? untested critical branches?
Start:
- tests/test_ncaab_v7_serving.py:198 and :211 pin a v7 -> v6 fallback on missing archive/unknown engine, served under the v7 id.
- college_basketball_forward.py:110 _load_ncaab_calibrators; :138 _served_probability when calibrator None; calibration_pipeline.py:738.
- config/production.yaml:846-900 (v7m candidate, v7 historical_only), champions block :1056.
- config/model.yaml NCAAB block: keys claimed unread; min_edge 0.035.
- Ledger-authority code default vs CLAUDE.md (memory says code defaults to xlsx).
- Possibly dead: models/ncaab_spread_v4.py, ncaab_spread_v5.py, ncaab_total_v4.py, ncaab_total_v5.py, ncaab_v7_shadow.py; portfolio/ncaab_paper_trial.py and <runtime>\auto_buyer_ncaab_spread_paper_trial.json.
- 5-12% vs 5-8% drift between state and docs.
Method: trace call graphs with Grep; map each tests/test_ncaab_*.py and test_college_basketball_forward.py to functions covered; run `ruff check` on NCAAB files without --fix. Pytest only for single named NCAAB test files: `-o addopts='' -q -p no:cacheprovider` with MODEL_PREDICTION_* env vars unset. Never the suite. (This is the one exception to "no scripts"; pytest may create .pytest_cache-like files only if not disabled - keep -p no:cacheprovider.)
CONFIRMED = a reachable fallback path shown by code trace plus a test or row.
