# Handoff — open work (refreshed 2026-12-12, about 03:35 ET)

Decisions and engineering backlog: `docs/ROADMAP.md`. What serves and buys: `docs/PROJECT_STATUS.md`. The
12-07 handoff is in `docs/DEBUG.md`, "2026-12-07 — Handoff archive"; the version before this refresh is in git
history. Delete this file when every item is done. Scheduled tasks run the working tree in `E:\MP`: check
`runs.db` for `started` rows before editing source, and do not create checkouts or large copies on E: (use C:).

Closed since 12-07 (checked 12-12, dropped from the list): buyer window and 20 s submit lead are committed
(`5c2fa0bd`; `COHORT_BUY_WINDOW_MIN_MINUTES` 3.0, `LIVE_MIN_SUBMIT_LEAD_SECONDS` 20); NCAAF capture runs at :09
(`register_windows_tasks.ps1:128`); the dashboard restarted 12-09 09:58 ET, after the 12-07 `settle_ok` change;
`ncaab_all_games_coverage.py` read 12-12: 158 finished games, 158 stored, 143 with a line, target 98% met.

## Next actions

1. **NCAAB spread re-read (ROADMAP row 22) still cannot run as registered.** It scores served `ncaab-spread-v7`
   Flat rows for ten dates, 11-28 to 12-07, and refuses if a date has none. v8 has served since 12-06: 12-06 has
   v7 rows, 12-07 has none (checked in the ledger 12-07, no results read; not rechecked). The operator decides: a
   dated change to `docs/research/ncaab_spread_v7_clean_reread_261204.md` before any read (nine dates, which also
   changes its "fewer than ten dates is INSUFFICIENT" rule), or drop it. The same change should settle whether
   Saint Joseph's at Villanova (12-05, wrong home advantage on its earliest row) is reported with and without.
   Do not run the focus `daily_report.py` over these dates first.
2. **NBA re-price journal note is still owed.** `E:\model-prediction-runtime\nba_pretip_reprice\shadow.jsonl`
   holds 83 `replace` entries (18 on 12-07); mode is `apply`, window 30 min
   (`nba_pretip_reprice.json`). Two research scorers read re-priced rows (`ml_v10/challenger.py` final-row
   rule, `forward_261127/pnl.py` last-row tally). No note about it exists in ROADMAP, DEBUG or PROJECT_STATUS
   (searched 12-12); `docs/DEBUG.md` line 256 only describes the plan to go to apply.
3. **Buyer follow-ups (12-10 review, code committed).**
   - Still to check: a :55 or :25 run re-prices a game 5 min out, and the 12-10 MIN@SAC case (IOC at 50c,
     2 min out, filled nothing; no backup order can rest that late). Third review passed; watch missed fills.
   - Two nits, each can only cause a false not-bought alarm: a pass longer than 3 min loses its own refusals
     (`since` in `_reason_for`), and a `rejected_tip_time_mismatch` in the last 20 s replaces an earlier
     deliberate refusal.
   - Stale: `health_watch.GAP_WATCH` has `nba-pretip-capture` at a 10.0 min cadence (5 tests pin it) but the task
     runs every 5 min, so a gap alarm fires at 30 min, not 15. The "every 10 minutes" comment at
     `register_windows_tasks.ps1:41` is stale, and the `COHORT_BUY_WINDOW_MIN_MINUTES` comment's "IOC only"
     holds for even-minute tips only.
4. **Hand BUY and the live switch (ROADMAP section 2, row 3).** A hand BUY now honours the per-game cap, daily
   spend cap and net loss stop (`f8f7d4e8`, `16db9dd2`); it still ignores `enabled` and `live_enabled`
   (`manual_buy_guard.py` reads the state file for caps only). Decide whether the switch should stop hand orders.
   Root `CLAUDE.md`, `docs/PROJECT_STATUS.md` and ROADMAP rows 3 and 37 were brought in line 12-12.
5. **About 12-20:** NCAAB W3 read (ROADMAP section 3). **From 12-21:** ROADMAP row 31 (all-games store scoring).
   **By about 12-31:** ROADMAP row 28 (NCAAB joint ridge forward test). The 70% fee rebate ends 12-31.

## Watch

- First live use of `nba-total-v14` `alt_away_tired` (DEN or UTA home against a tired visitor). Not seen.
- First daily run that straddles a kickoff: the started game must keep its pregame rows (`docs/DEBUG.md` 12-05).
- NCAAB player boxes, the W3 read: game `401928625` has no local final. Take the `--accept-*` counts from
  `w3-coverage` at read time (detail in the 12-07 archive).
- Open NFL spread and total picks should have a quote on their own line (not checked since the 12-06 games).
- Per day on a busy slate: `skipped_run_budget` captures, paper stale and unmapped rejections, buyer durations.
- Not verified in this refresh (dated 12-08, no outcome recorded in DEBUG): the first scheduled NFL far-date
  capture over the WebSocket (`step1l_nfl_week_ahead_quotes` should show `ws_captured`), and the health step's
  cold run after the two 12-08 indexes (`audit_seconds` in `outputs/health/data_gap_monitor_status.json`).
  Recheck once or drop.

## Forward tests (collecting; counts only until each read)

Nothing runs these. Registry: `docs/research/sealed_tests.md`.

- `nba-total-v14` price-move override: running since 12-11 (operator yes), `scripts\nba_research\total_v14\side_by_side.py`,
  one read at 400 fired games (ROADMAP row 33).
- `scripts\nba_research\capture_health.py` every day or two (`MODEL_PREDICTION_RUNTIME_ROOT` set). OK 12-12
  (last record 00:55 UTC, no problems).
- `scripts\pending_tests_status.py`: counts for the waiting tests in one go. Ran 12-12, all commands exited 0, no
  read taken. One warning to check by hand: 2026-12-09 has a scoreboard file listing no game, accepted as no games.
- `scripts\nba_research\ml_logodds_fwd\report.py` and `scripts\nba_research\injury_side\report.py` now and then;
  backfill any `overdue_dates`. Do not edit either spec or the scorer constants.
- NCAAB, before tips: `scripts\ncaab_research\focus_261127\shadow_logger.py`.

## Operator-only steps

- Test Telegram `/slate` from the phone.
- Released copy: needs the `.env` copy and an admin registration.
- Approve `ledgers.db` ANALYZE and archive (02:00-08:00 ET only).
- Check the exchange cash balance: the 12-05 buyer review said a cash shortfall needed a deposit (not re-checked).
- Hardware: RAM test (ROADMAP row 2). E: space (row 1) was 85% full, 153 GB free, on 12-08 (not rechecked).
- Decide: should the daily run skip its 23 s calibration step when nothing has settled since the last one? Its
  output was identical between such runs on 12-07 apart from timestamps. It feeds served probabilities.

## Git

- Branch `refactor/cleanup-2026-11-11` is level with origin at `6b16e9b6` (PR #45 merged 12-11 23:30 ET).
  `ModelPrediction-GitSync` commits, pushes and merges at 23:30 ET (status in the runtime `logs/git_sync`).
- Uncommitted as of 12-12: only generated files. 118 calibrator and health files under `data/calibration/`
  (timestamps and model-list order), 4 under `outputs/calibration/` and `outputs/health/`, and 12 untracked
  `features_*.parquet` files (94 MB) under `outputs/ncaab/spread_v9/` and `total_v9/`. The sync skips parquet on
  purpose ("excluded type"); keep them out of commits (public repo). No source, test or doc changes.
- Keep `data/polymarket_rebates.jsonl` and other account files out of commits (public repo).

## Unapplied work saved from another session's temp folder

Under `C:\Users\Vince\mp-backups\claude-temp-261210\` (notes, patches and scripts copied 12-10; the rest of
temp folder `s\744180469530`, which older docs still cite, was deleted). Still there 12-12:
`fix_allgames\fix_allgames.patch` (clearer champion-mismatch message and 2 tests; do not weaken the check),
`health_check\bestpicks_health.patch` (edits the Rainmeter skin outside the repo; tell the operator first),
`release\release_plan.md` (released copy; needs its B1-B7 code fixes; folder listing not rechecked).

## Rollback pointers

- NBA total v14: `backups\production.pre-nba-total-v14.yaml` and `backups\auto_buyer_state.pre-nba-total-v14.json`
  under the runtime root.
- NBA totals back to live (only on the operator's word): `auto_buyer_state.pre_nba_total_paper_20261207T100055Z.json`
  is the state before the switch-off.
- NBA v12 buy window: set the live cohort's `buy_window_minutes` back to 15 first (reverting
  `COHORT_BUY_WINDOW_MIN_MINUTES` drops the live cohort as invalid). State backups
  `auto_buyer_state.pre_v12_window9_20261210T224729Z.json` and `...T230029Z.json` show the old value.
- Pretip re-price off: set `E:\model-prediction-runtime\nba_pretip_reprice.json` to `off` or delete it.
- NFL moneyline v5: `model_promotion rollback --sport NFL --market moneyline` does not edit `config/model.yaml`.
  Set the three `models.NFL` keys and the two registry `serving_status` lines back by hand, then run
  `tests/test_nfl_moneyline_line.py`.
- WebSocket capture off: `POLYMARKET_CAPTURE_WS=off` in `.env`.
- NCAAB spread calibration code rollback must also restore
  `data/calibration/models/ncaab-spread-v7.spread_calibrator.json` to the committed identity version before the
  next forecast.
- Indexes of 12-08 (`DROP INDEX` after removing them from the two schemas, or the next open rebuilds them):
  `idx_ledger_records_model_status` in `ledgers.db`, `idx_market_quotes_with_depth` in `market_quotes.db`.
- Settle split: restore the settlement steps in `scripts/run_daily.ps1` from before `1ac11e2b` and disable
  `ModelPrediction-Settle`.
