# Handoff — open work (refreshed 2026-12-12, about 03:35 ET)

Decisions and engineering backlog: `docs/ROADMAP.md`. What serves and buys: `docs/PROJECT_STATUS.md`. The
12-07 handoff is in `docs/DEBUG.md`, "2026-12-07 — Handoff archive"; the version before this refresh is in git
history. Delete this file when every item is done. Scheduled tasks run the working tree in `E:\MP`: check
`runs.db` for `started` rows before editing source, and do not create checkouts or large copies on E: (use C:).

Closed since 12-07 (checked 12-12, dropped from the list): buyer window and 20 s submit lead are committed
(`5c2fa0bd`; `COHORT_BUY_WINDOW_MIN_MINUTES` 3.0, `LIVE_MIN_SUBMIT_LEAD_SECONDS` 20); NCAAF capture runs at :09
(`register_windows_tasks.ps1:128`); the dashboard restarted 12-09 09:58 ET, after the 12-07 `settle_ok` change;
`ncaab_all_games_coverage.py` read 12-12: 158 finished games, 158 stored, 143 with a line, target 98% met.

Closed since 12-12 (this session, dropped/noted): `nba_pretip_reprice` journal note written in `docs/DEBUG.md` (12-12 entry: `shadow.jsonl` holds `101` `replace` entries — `73` `nba-total-v14`, `28` `nba-anchor-v12-spread`); `register_windows_tasks.ps1:41` (`every 5 minutes`) and `auto_executor_cohorts.py:43` (`for even-minute tips`) comments updated; `calibration.py` default OOF-vs-identity fallback bug and `polymarket_us.py` started-NBA-event quote-coverage false warning fixed; `ncaab-{spread,total}-v10` AND two-stage GBDT+Ridge `ncaab-{spread,total}-v11` implemented (`src/model_prediction/models/ncaab_{spread,total}_v1{0,1}.py`), hash-verified (`config/models/research/ncaab-{spread,total}-v1{0,1}.json`), and **promoted (`ncaab-spread-v11`, `ncaab-total-v11`) to production champions + Paper Auto-Buy cohorts** (`config/production.yaml`, `college_basketball_forward.py`, `model_ledger.py`, `E:\model-prediction-runtime\auto_buyer_state.json` & `auto_buyer_ncaab_spread_paper_trial.json`) with **`ncaab-spread-v8` & `ncaab-total-v6` demoted to `rollback` and blacklisted/disabled**; `ncaab-{spread,total}-v12` (`src/model_prediction/models/ncaab_{spread,total}_v12.py`, `config/models/research/ncaab-{spread,total}-v12.json`) built on `<= 2026`, tested strictly out-of-sample on `1,694` current `2026-27` games (`outputs/ncaab/v12_research/CURRENT_SEASON_2026_27_TEST.md`), and wired as Flat shadow challengers; **`ncaab-{spread,moneyline,total}-v13`** (`src/model_prediction/features/ncaab_v13_features.py`, `src/model_prediction/models/ncaab_{spread,moneyline,total}_v13.py`, `config/models/research/ncaab-{spread,moneyline,total}-v13.json`) built on `<= 2026`, tested strictly out-of-sample on `1,694` current `2026-27` games (`outputs/ncaab/v13_research/CURRENT_SEASON_2026_27_TEST.md` — `ncaab-spread-v13` swept #1 Spread + ML LogLoss, dedicated `ncaab-moneyline-v13` was sole profitable ML ask model `+2.29u`/`+2.10u`, `ncaab-total-v12` stayed #1 Total while `v13` beat `v11`/`v10` on P&L `+12.64u`), and wired as Flat shadow challengers (`challengers.NCAAB.{spread,moneyline,total}`); full paired `2026-12-12` ET replay (`outputs/ncaab/v11_overhaul/REPLAY_2026_12_12.md`) and 2023–2026 OOF comparison (`REPORT.md`, `GAME_BY_DAY_SUMMARY.md`) recorded. (Note: check `A4`/`A5` sealed test provenance if scoring mixed pre/post-promotion dates.)

## Next actions

1. **NCAAB spread re-read (ROADMAP row 22) still cannot run as registered.** It scores served `ncaab-spread-v7`
   Flat rows for ten dates, 11-28 to 12-07, and refuses if a date has none. v8 has served since 12-06: 12-06 has
   v7 rows, 12-07 has none (checked in the ledger 12-07, no results read; not rechecked). The operator decides: a
   dated change to `docs/research/ncaab_spread_v7_clean_reread_261204.md` before any read (nine dates, which also
   changes its "fewer than ten dates is INSUFFICIENT" rule), or drop it. The same change should settle whether
   Saint Joseph's at Villanova (12-05, wrong home advantage on its earliest row) is reported with and without.
   Do not run the focus `daily_report.py` over these dates first.
2. **Buyer & calibration follow-ups (12-10 / 12-12 reviews).**
   - Still to check: a :55 or :25 run re-prices a game 5 min out, and the 12-10 MIN@SAC (`401937116`) case (IOC at
     50c, 2 min out, filled nothing; no backup order can rest that late). Watch missed fills and late line flips
     (`401910090` MIL@MEM: paper won `home -7.5`, live lost `away +8.5`).
   - Two `not_bought_check` nits, each can only cause a false not-bought alarm: a pass longer than 3 min loses its own
     refusals (`since` in `_reason_for`), and a `rejected_tip_time_mismatch` in the last 20 s replaces an earlier
     deliberate refusal.
   - Stale: `health_watch.GAP_WATCH` has `nba-pretip-capture` at a 10.0 min cadence (5 tests pin it) but the task
     runs every 5 min, so a gap alarm fires at 30 min, not 15.
   - Open operator decisions from 12-12 review: whether `ncaab-spread-v8` spread (`35–59` paper, Brier `0.2614`,
     slope `0.0775`) should join `SHADOW_ONLY_CALIBRATIONS`/`BEST_OOF_FALLBACK_GROUPS` or pause its paper cohort;
     and whether `nba-elo-trend-lr-v5` (`temperature=1.7` fit on disk, unused because `auto_executor.py` reads
     `self.data_root` and `forecast.py` leaves NBA ML raw) stays raw until `A1` / ROADMAP row 36 resolves.
3. **Hand BUY and the live switch (ROADMAP section 2, row 3).** A hand BUY now honours the per-game cap, daily
   spend cap and net loss stop (`f8f7d4e8`, `16db9dd2`); it still ignores `enabled` and `live_enabled`
   (`manual_buy_guard.py` reads the state file for caps only). Decide whether the switch should stop hand orders.
   Root `CLAUDE.md`, `docs/PROJECT_STATUS.md` and ROADMAP rows 3 and 37 were brought in line 12-12.
4. **About 12-20:** NCAAB W3 read (ROADMAP section 3). **From 12-21:** ROADMAP row 31 (all-games store scoring).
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
- Approve `ledgers.db` ANALYZE and archive (02:00-08:00 ET only). Not run 12-12: the archive step is not defined
  anywhere (only "ANALYZE/archive approval" in `docs/DEBUG.md` 12-07), and the ledger is live under the buyer.
  Say what to archive first.
- Run from an elevated PowerShell (a session cannot, it is not admin):
  `powershell -NoProfile -ExecutionPolicy Bypass -File E:\MP\scripts\host_maintenance_elevated.ps1 -ArmMemoryTest`.
  It disables the daytime `ScheduledDefrag` task (last ran 12-09 10:22 ET), registers a weekly E: re-trim at Sunday
  03:30, and arms the Windows memory test for the next boot without rebooting (ROADMAP rows 1 and 2). Reboot when
  the buyer and games are idle. XMP off is a BIOS change and stays yours.
- Exchange cash: the buyer's own check read `buying_power_usd` 88.72 and `open_orders_usd` 0 at 02:00 ET 12-12
  (`auto_buyer_state.json`, `last_live_run.live_cash_check`); no shortfall. E: free space was 147 GB on 12-12.
  The other big folders are `data/research` (9.5 GB, untracked sealed-test evidence) and the runtime `backups`
  (2.2 GB, mirrored offsite): nothing deleted.
- Decide: should the daily run skip its 23 s calibration step when nothing has settled since the last one? Its
  output was identical between such runs on 12-07 apart from timestamps. It feeds served probabilities.

## Git

- Branch `refactor/cleanup-2026-11-11` was level with `main` at `fe6b5eb7` (PR #46) on 12-12.
  `ModelPrediction-GitSync` commits, pushes and merges at 23:30 ET (status in the runtime `logs/git_sync`).
  Its "unmerged paths" check counted git's CRLF warning line as a path (failed once 12-12 on an LF-written
  file); fixed in `scripts/daily_git_sync.ps1`, proven only by the next real run.
- 12 untracked `features_*.parquet` files (94 MB) under `outputs/ncaab/spread_v9/` and `total_v9/`: the sync skips
  parquet on purpose ("excluded type"); keep them out of commits (public repo).
- `Books_Tracker.md` (personal wagers) moved to `E:\model-prediction-runtime\manual_trackers\` and untracked 12-12;
  it stays in git history of the public repo, so only a history rewrite would remove it.
- Graphify: `graphify-out/` rebuilt 12-12 (untracked). Three per-game atlas tables
  (`outputs/ncaab/ncaab_atlas_*_games_261128.md`) were left unextracted on purpose.
- Worktrees retired 12-12: `E:\MP-wt\ncaaf-v51` (its v5.1 files are identical on main, landed in `04afc3e2`) and
  `E:\MP-wt\t3fix-scratch` (all 8 edited files' added lines are already on main). Backups, in case:
  `C:\Users\Vince\mp-backups\worktree-retire-20261212\` (`ncaaf-v51.bundle`, the 14 untracked work files, the
  scratch tree's uncommitted diff and its HEAD). `E:\MP-wt\nba-v91` and `opsfix` were plain folders with no
  `.git`: `nba-v91` an 11-23 snapshot (695 of 833 source files identical to main, 137 older versions in history,
  1 fixture differing only in line endings), `opsfix` only a mypy cache. Deleted 12-12, nothing unique in either.
  `E:\MP-wt` is now empty (a session cannot remove it).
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
