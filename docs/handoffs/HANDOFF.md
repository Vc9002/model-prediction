# Handoff — open work (checked 2026-12-07, about 16:30 ET)

Decisions and engineering backlog: `docs/ROADMAP.md`. What serves and buys: `docs/PROJECT_STATUS.md`. The
previous handoff is in `docs/DEBUG.md`, "2026-12-07 — Handoff archive". Delete this file when every item is
done. Scheduled tasks run the working tree in `E:\MP`: check `runs.db` for `started` rows before editing
source, and do not create checkouts or large copies on E: (use C:).

## Next actions

00. **Review of the 12-10 buyer changes** (false `not_bought_near_tip` alarms fixed, uncommitted). Open:
    (a) Fixed 12-10 22:33 ET: the 20 s lead is now also checked right before the POST
    (`OrderTicket.min_submit_lead_seconds`, auto-buyer only). Uncommitted.
    Watch: the 12-10 MIN@SAC IOC at 50c, 2 min out, filled nothing and no backup order can rest that late.
    Third review 12-10: passed. Two nits left, each can only cause a false not-bought alarm: a pass longer
    than 3 min loses its own refusals (`since` in `_reason_for`), and a `rejected_tip_time_mismatch` in the
    last 20 s replaces an earlier deliberate refusal.
    (b) Done 12-10 22:48 ET: NCAAF capture moved to :09 (operator, elevated), off the NBA capture's minutes
    and the buyer's even-minute passes; `scripts/register_windows_tasks.ps1` matches.
    (c) Minor: `health_watch.GAP_WATCH` still assumes a 10 min NBA cadence (5 tests pin it) and a 09:05
    NCAAF window start; "every 10 minutes" comments are stale; the `COHORT_BUY_WINDOW_MIN_MINUTES`
    comment's "IOC only" holds for even-minute tips only.
    The buyer was off 12-10 19:05 to 20:34 ET (operator), so the 19:30 and 20:00 tips have no buys.

0. **NBA v12 spread buys about 2 min before tip (12-10, operator).** Live `buy_window_minutes` 3 (paper
   twin 9; at 3 it would never buy). `ModelPrediction-NbaPretipCapture` runs every 5 min at :00/:05 since
   12-10 about 20:28 ET (operator ran the elevated change; at :02/:07 the :57 re-price came too late). The
   first four fills (18:58 ET) were 1.9 min out. Still to check: a :55 or :25 run re-prices a game 5 min
   out. NCAAF capture shares those minutes on game days. Uncommitted code
   the state file depends on: `COHORT_BUY_WINDOW_MIN_MINUTES` 3 (reverting it drops the live cohort as
   invalid), `LIVE_MIN_SUBMIT_LEAD_SECONDS` 20. To undo: set the live window back to 15 first; state backup
   `auto_buyer_state.pre_v12_window9_20261210T224729Z.json` shows the old value.

1. **NCAAB spread re-read (ROADMAP row 22) cannot run as registered.** It scores served `ncaab-spread-v7` Flat
   rows for ten dates, 11-28 to 12-07, and refuses if a date has none. v8 has served since 12-06: 12-06 has v7
   rows, 12-07 has none (checked in the ledger, no results read). The operator decides: a dated change to
   `docs/research/ncaab_spread_v7_clean_reread_261204.md` before any read (nine dates, which also changes its
   "fewer than ten dates is INSUFFICIENT" rule), or drop it. The same change should settle whether Saint
   Joseph's at Villanova (12-05, wrong home advantage on its earliest row) is reported with and without.
   Do not run the focus `daily_report.py` over these dates first.
2. **Due now:** the NBA re-price journal (`E:\model-prediction-runtime\nba_pretip_reprice\shadow.jsonl`) holds
   18 `replace` entries from apply mode. Two research scorers read re-priced rows (`ml_v10/challenger.py`
   final-row rule, `forward_261127/pnl.py` last-row tally), and the note they were owed at the first replace
   was not found.
3. **Restart the dashboard.** It has run since 12-06 02:36 ET, so it has not loaded the 12-07 `settle_ok`
   change. `stop_dashboard.ps1` disables the task: `Enable-ScheduledTask`, then `Start-ScheduledTask`.
4. **About 12-11:** `.venv\Scripts\python.exe scripts\ncaab_all_games_coverage.py` (counts only, target 98%).
5. **About 12-20:** NCAAB W3 read (ROADMAP section 3).

## Watch

- Daily run length. Four speed changes made the evening of 12-07, uncommitted
  (`.planning/quick/261207-spd-daily-run-time/SUMMARY.md`). Check on 12-08 07:02: first scheduled NFL far-date
  capture over the WebSocket (`step1l_nfl_week_ahead_quotes` should show `ws_captured`; it took about 230 s
  over REST). The long runs on 12-07 blocked no NBA re-price. The 16:02 slowness is unexplained.
- Health step (26-138 s on 12-07): two indexes added 12-08 01:02 ET so its counts no longer read the ledger or
  quote tables. Not yet seen cold; `outputs/health/data_gap_monitor_status.json` now reports `audit_seconds`.
- First live use of `nba-total-v14` `alt_away_tired` (DEN or UTA home against a tired visitor).
- First daily run that straddles a kickoff: the started game must keep its pregame rows (`docs/DEBUG.md` 12-05).
- NCAAB player boxes, the W3 read: game `401928625` has no local final. Take the `--accept-*` counts from
  `w3-coverage` at read time (detail in the archived handoff).
- Open NFL spread and total picks should have a quote on their own line (not checked since the 12-06 games).
- Per day on a busy slate: `skipped_run_budget` captures, paper stale and unmapped rejections, buyer durations.

## Forward tests (collecting; counts only until each read)

Nothing runs these. Registry: `docs/research/sealed_tests.md`.

- `scripts\nba_research\capture_health.py` every day or two (`MODEL_PREDICTION_RUNTIME_ROOT` set). OK on 12-07.
- `scripts\pending_tests_status.py`: counts for the waiting tests in one go.
- `scripts\nba_research\ml_logodds_fwd\report.py` and `scripts\nba_research\injury_side\report.py` now and then;
  backfill any `overdue_dates`. Do not edit either spec or the scorer constants.
- NCAAB, before tips: `scripts\ncaab_research\focus_261127\shadow_logger.py`.

## Operator-only steps

- Test Telegram `/slate` from the phone.
- Released copy: needs the `.env` copy and an admin registration.
- Approve `ledgers.db` ANALYZE and archive (02:00-08:00 ET only).
- Check the exchange cash balance: the 12-05 buyer review said a cash shortfall needed a deposit (not re-checked).
- Hardware: RAM test (ROADMAP row 2). E: space (row 1) was 85% full, 153 GB free, on 12-08 (94% on 12-07).
- Decide: should the daily run skip its 23 s calibration step when nothing has settled since the last one? Its
  output was identical between such runs on 12-07 apart from timestamps. It feeds served probabilities.

## Git

- Branch `refactor/cleanup-2026-11-11`, 5 commits ahead of origin, not pushed.
- Uncommitted: these doc edits, NBA-7 (`docs/ROADMAP.md`, `docs/research/sealed_tests.md`,
  `scripts/nba_research/score_v1/`, `outputs/nba/score_v1/`), and generated files under `data/` and `outputs/`.
- Keep `data/polymarket_rebates.jsonl` and other account files out of commits (public repo).

## Unapplied work saved from another session's temp folder

Under `C:\Users\Vince\mp-backups\claude-temp-261210\` (notes, patches and scripts copied 12-10; the rest of
temp folder `s\744180469530`, which older docs still cite, was deleted):
`fix_allgames\fix_allgames.patch` (clearer champion-mismatch message and 2 tests; do not weaken the check),
`health_check\bestpicks_health.patch` (edits the Rainmeter skin outside the repo; tell the operator first),
`release\release_plan.md` (released copy; needs its B1-B7 code fixes).

## Rollback pointers

- NBA total v14: `backups\production.pre-nba-total-v14.yaml` and `backups\auto_buyer_state.pre-nba-total-v14.json`
  under the runtime root.
- NBA totals back to live (only on the operator's word): `auto_buyer_state.pre_nba_total_paper_20261207T100055Z.json`
  is the state before the switch-off.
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
