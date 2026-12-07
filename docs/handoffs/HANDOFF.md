# Handoff — open work (2026-12-07, ~03:15 ET)

## Newest: forecast speedup and settlement split (read first)

The daily runs 18 times a day since 12-07 about 03:25 ET (00:30, then hourly 07:02-23:02;
`scripts\set_daily_triggers.ps1`, run elevated; the old 11 times are in git history of
`register_windows_tasks.ps1`). On the first busy day, check no run is skipped (exit 75) and no run is much over
8 minutes (a longer one blocks the :10 NBA re-price pass).

Next action: after the 06:00 ET settle and the 07:02 ET daily, check `runs.db` (both succeeded),
`data/logs/settle_2026-12-07.log`, that the daily log shows no settlement step, and the daily's duration
(expected about 4 minutes; it was 4.8 with settlement on a small evening slate, 12.9 before the speed work).

- `ModelPrediction-Settle` registered by the operator 12-07 about 03:05 ET (01:00 and 06:00). `run_daily.ps1`
  no longer settles. Undo: restore the settlement steps in `run_daily.ps1` (`git diff`), disable the task.
- All speed patches are applied to the working tree and NOT committed (commit only on the operator's ask).
  They supersede the "Stopped work" section below: those builders were resumed, reviewed and applied, except
  settle costs (never built) and the Rainmeter `health_check\bestpicks_health.patch` (outside the repo, not
  applied, tell the operator first). `fix_allgames.patch` also not applied.
- Known: model workbooks can show settled games as open while a settle runs (display only).
- Split reviewed twice (passed with nits). Fixed: a failed or 21 h silent settle now alerts (`health_watch`),
  settle logs are pruned, dashboard reads `settle_ok` from the settle log (needs a dashboard restart).
  Accepted: a stopped settle can alert twice (same as `production`); calibration sees the night's results at 07:00.
- Commit `e847a1ff` already holds the v14 and v8 wiring (item 3 below is partly done). The operator chose to
  let the 8 old `ncaab-spread-v7` main rows settle.
- NFL spread/total v9 study (negative, nothing registered): `docs/research/nfl_v9_study_2026-12-06.md`.
- Pre-commit bug check 12-07 about 04:00 ET: fixed `nba-total-v14` `alt_away_tired` (always 0 live; now set for DEN/UTA
  home games with a tired visitor; applies from the next forecast run). 5,959 tests over changed modules: 8 timing
  ones pass alone, 6 stale tests updated. **Still failing, operator's call (all fail on `e847a1ff` too):**
  3 darts + 1 Euroleague manual forecast refuse because disabled sports have no champion route (root `CLAUDE.md`
  says manual runs work); 2 `test_qualification_integrity` pin retired MLB challengers; `cfb-structural-v2`
  default `total_sd` 16.0 vs artifact 19.2 (not served); `write_xlsx_rows_atomic` falls back to a plain copy on a
  locked file while the test expects an error.

**Status: OPEN.** Delete this file when every item is done. Everything below "Carried over" is the previous
handoff, kept verbatim. Scheduled tasks run the working tree in E:\MP. Nothing here is committed. Do not create
checkouts or large copies on E: (use C:).

## What the operator asked for (2026-12-06 ~05:40 ET)

All helper agents stopped (done). Then: NBA total v14 into production replacing `nba-anchor-v10` + live
auto-buyer; NCAAB `ncaab-spread-v8` fully in production + paper auto-buy; run the daily after wiring; verify
picks and models are valid; make sure NBA is good for today (first tip 3:30 PM ET) and live auto-buy works.
The operator wrote "nba spread v14" once; v14 is a TOTAL model (spread stays `nba-anchor-v12-spread`).

## Done (verified, all uncommitted)

NBA total v14:
- `config/production.yaml` (backup `E:\model-prediction-runtime\backups\production.pre-nba-total-v14.yaml`): new
  `nba-total-v14` entry (rollback `nba-anchor-v10`), champion NBA total = `nba-total-v14`, allowed_models and
  artifact_map entries, `nba-anchor-v10` serving_status rollback. Registry loads; `champion('NBA','total')` is
  `nba-total-v14`, available.
- Runtime `auto_buyer_state.json` (backup `backups\auto_buyer_state.pre-nba-total-v14.json`): `nba-anchor-v10`
  total live and paper-twin cohorts disabled; `nba-total-v14` total LIVE (flat 1U, edge window [-25%,25%),
  `buy_window_minutes: 15`) and paper twin added. Rollback: restore that backup and the yaml backup.
- Daily run 05:42 ET (exit 0, 12 min) wrote 7 flat + 7 main `nba-total-v14` totals and 7+7 `nba-anchor-v12-spread`
  spreads; the old v10 total rows were retired. `p_cls_over` on the live rows is 47-57%, so the "P_logitO 0.0%"
  seen earlier was only the research harness (`scripts/nba_research/total_v14/run_today_yesterday.py` refits its
  own logit); the production engine is fine. Rows carry `calibration_method: anchor_normal` like v12.
- BUG FIXED: `compute_pm_drift` read the checkout's legacy `data/` root while live Polymarket snapshots are
  under the runtime root, so drift was always 0.0 and the drift override never fired. Now uses
  `rerouted_data_root` (`src/model_prediction/models/nba_total_v14.py`). With the fix, today's drifts are
  0 / +1.0% / 0 / +2.0%(just under) / -4.0% / +2.0%(just under) / 0, so no side flips. New test
  `tests/test_nba_total_v14_pm_drift.py` (3 tests; fails with the old root). Also lint fixes in that file.
- Reprice dry run (`default_pricer`, read-only) prices 28 calls for 12-06 with `nba-total-v14` and the same sides as
  the ledger rows, so the pretip re-price (mode `apply`, 30 min window) handles v14.
- Tests updated for the new champion: `tests/test_production_registry.py` (106 entries, 66 available, total
  champion set), `tests/test_nba_anchor_v10_serving.py` (baseline yaml sets v10 serving_status production),
  `tests/test_auto_buyer_cohorts.py` (exempt list). Passed: registry + anchor v10 + serving + wiring + cohorts +
  reprice (490+ tests), research `test_total_v14` (5).
- critical-reviewer pass done; fixed what it verified: (1) no injury report covering the game date now keeps the
  game on the structural fallback instead of scoring the classifier on all-unknown players, (2) per-game guard in
  `TotalV14ProductionEngine.predict_games` (one bad game falls back, never aborts the slate), (3) NaN/inf feature or
  logit raises instead of clamping to a confident over, (4) quote sanity filter in `compute_pm_drift` (ask sum must
  be 0.90-1.20, drops placeholder rungs), (5) logger catches an unscorable classifier and logs `v14_fallback`, rows say
  "(structural stand-in)" in the rationale when it is used. New tests `tests/test_nba_total_v14_pricing.py` (6).
  Not changed (design notes for the operator): served drift is as of the daily's decision time, not tip-5min as in
  the research (the pretip reprice, mode apply, narrows this); replay does not re-derive the side; hand-written
  yaml instead of `model_promotion`; the operator_override text cites ROI (project rule says accuracy only).
- 07:00 ET daily (exit 0) after the hardening: 7 flat + 7 main `nba-total-v14`, 0 fallbacks, game 401937099 now
  drift +2.97% so the override picks over; state file cohorts enabled: v14 live + paper, v12 spread live + paper,
  NCAAB v8 spread/moneyline paper, ncaab-total-v6 paper, nba-elo-trend-lr-v5 ML paper.

NCAAB v8:
- Champion NCAAB spread AND moneyline = `ncaab-spread-v8` (yaml, model.yaml, code). Daily wrote v8 rows: flat
  spread 33, flat moneyline 16, main spread 14, main moneyline 8. Paper cohorts in state: v8 spread [3.5%, 12%),
  v8 moneyline >=12%; v7 and v7m cohorts disabled; `ncaab-total-v6` paper <5% still on.
- Tests passed: test_ncaab_v5, test_ncaab_auto_buyer_paper_trial, test_ncaab_spread_v8, test_ncaab_all_games,
  test_college_basketball_forward (95 passed), ruff clean on the NCAAB files.
- Not a bug: the 05:06 all-games refusal was the champion map flipping to v8 mid-run (see section 2 below).
- Leftover: 8 open `ncaab-spread-v7` MAIN spread rows from the 05:15 ET daily remain open next to v8 main rows
  (no cohort buys them; they settle normally). Decide whether to leave them.

## Still open (do next)

1. After the 07:00 ET daily: confirm 7+7 `nba-total-v14` rows still open (picks_check.py in the scratchpad),
   no refusal/errors in `data/logs/daily_2026-12-06.log`, and `nba-total-v14` p_cls/pm_drift fields present.
2. 08:00-08:10 ET buyer pass: check `auto_buyer_state.json` `last_run`/`last_live_run`, no alarms in the cycle
   history, paper buyer bought NCAAB v8 rows in band, and (before 3:00 PM ET) live cohorts see v14 rows.
3. Commit (operator has not asked this session; the earlier commit ask was one-time): files listed by
   `git status` for v14/v8/yaml/tests plus `run_supervisor.py` 90-minute limit; keep
   `data/polymarket_rebates.jsonl` and other account files out (public repo). `scripts/ncaab_research` and
   `src/model_prediction` must be committed before the sealed W3 read (earliest 2026-12-20).
4. Optional hygiene: apply `fix_allgames.patch` (message-only plus 2 tests) after v8 is committed.
5. Memory: `project_flip-fix-applied-off-2026-12-05.md` says apply is off (it is ON); add a v14 memory.

## Stopped work (UNREVIEWED, nothing applied to E:\MP)

Builders stopped on operator order; scratch trees under
`C:\Users\Vince\AppData\Local\Temp\claude\s\744180469530\scratchpad\`: `speed_daily` (items 1, 2, 5),
`speed_settle` and `speed_settle_costs`, `speed_imports` (lazy imports), `health_check` (may patch the Rainmeter
`BestPicks.py` outside the repo, tell the operator first). Resume only with reviewer pass and backups, never
while a daily/buyer run is in flight.

## Facts from this session

- `run_supervisor.py` daily limit 3600 -> 5400 s (uncommitted).
- Cold data moved to `C:\MP-cold` with junctions: `outputs/research`, `E:\model-prediction-offsite-backups`,
  `data/raw`, `data/odds`, `data/availability/mlb`, `data/providers/bet_better`. E: free 38 -> 58.5 GB. The offsite
  backups now sit on C:.
- Open for the operator: Telegram `/slate` test from the phone; released-copy needs `.env` copy and admin
  registration; `ledgers.db` ANALYZE/archive approval (02:00-08:00 ET only).

## 2. NCAAB all-games refusal at 05:06 ET (not a logic bug)

The champion map flipped to v8 mid-run while the already-imported code still served v6 (`NCAAB moneyline champion
does not match executable model ncaab-spread-v6`). Do not weaken the check. Optional clearer message plus two tests:
`...\scratchpad\fix_allgames\fix_allgames.patch` (applies cleanly; 24 tests passed in scratch). Stored
`moneyline_model_id` is now `ncaab-spread-v8` for joins. Finish yaml and code edits together; partial edits during a
live daily make the champion checks refuse.

## Carried over (previous handoff, verbatim)

# Handoff — open work (2026-12-04)

**Status: OPEN.** Delete this file when every item is done. Decisions and the full open list are in
`docs/ROADMAP.md`. The previous handoff is archived verbatim in `docs/DEBUG.md`, "2026-12-03 — Handoff
archive". Nothing is pushed. Scheduled tasks run the working tree: check `runs.db` for `started` rows
before editing source in `E:\MP`, and do not create checkouts or large copies on E: (use C:).

## Auto-buyer work approved 2026-12-05 about 22:00-22:30 ET (do this first)

**2026-12-06 02:40 ET addendum (newest).** Applied since: (a) decision capture + replay (OFF by default; flag
`decision_capture: true` in auto_buyer_state.json; reviewer nits to fix BEFORE turning it on: stub cash_check/
available_cash_usd balances written to records, iter_records catches no zlib.error, TraceSkipRecorder.reject_all lacks the
base guard, prune while the dashboard lives can dangle blob refs; also measure real bytes per pass first). Backups
`backups\decision_capture_20261206`. (b) Telegram `/slate` in TelegramBot.py (backup in backups\reporting_hook_20261206).
(c) FILE SPLIT applied 02:27 ET: auto_executor.py 5415->4192 lines (+5 auto_executor_*.py modules), forecast.py 7111->4364
(+7 forecast_*.py + late_bound.py), auto_buyer_ledger.py 3669->2671 (+5 auto_buyer_ledger_*.py), buyer_capture.py
fingerprints the split parts. Rollback: C:\Users\Vince\AppData\Local\Temp\split_backup_20261206_022656 (restore the
four files, delete the new modules; exact commands in scratchpad split_plan.md section 10). Tests on the live tree:
2924 passed, 8 failed: 5 old (test_cli nba v10 vs v12 wording, nba_moneyline_challengers champion, 3 darts champion
mismatch) and 3 timing-flaky worker-wait tests that pass alone. NOT YET exercised by real workers: buyer workers stop at
02:00 ET and resume ~08:00 ET, and the 07:00 ET daily is the first run of the split forecast.py: CHECK that daily run
(runs.db status, log) and the first 08:00 chores/buyer runs. Dashboard restarted 02:36 ET. New files and the modified
originals must be committed together (nothing is committed).
Still open: reporting-tool false-alarm nits (pass now=None in live build_held_index, widen SKIP_CYCLE_SLACK ~150 s,
OSError in read_live_ledger should raise, more tests); released copy (needs B1-B7 fixes, .env copy by operator, admin
registration, see scratchpad release_plan.md); stale tests: test_cli nba spread/total wording still expects v10.

**2026-12-06 00:45 ET status (newest, read this first).** Applied and live since the lines below were written:
- Flip fix in **apply mode** (`E:\model-prediction-runtime\nba_pretip_reprice.json` = apply, window 30; delete or set
  `off` to stop). Live NBA anchor cohorts buy at 15 min (`buy_window_minutes`), paper twins at 35. First real replace
  waits for a game 2-30 min from tip whose side or line flips; check `nba_pretip_reprice\` journal and the capture log
  for it. Backups `backups\flip_fix_20261206`. Two research scorers read re-priced rows (`ml_v10/challenger.py` final-row
  rule, `forward_261127/pnl.py` last-row tally): add the addendum when the first replace happens.
- Small-bug batch (strict state switches, git timeout, state replace retry, drawdown keeps disabled cohorts, ROI with
  fee): backups `backups\bugbatch_20261206`. Uncommitted; `auto_buyer_report.py` is on the sealed NCAAB A3 read's clean-file
  list, so commit before that read. Cycle-history rotation NOT built (design in the bugbatch notes).
- Reporting tools: modules, scripts, tests in; chores hook (not-bought check first in the 5-min chores worker) and the
  telegram `slate` CLI command applied 00:41 ET; backups `backups\reporting_hook_20261206`. First hooked run: 0 alerts,
  0.08 s. NOT applied: `telegram_bot_slate.patch` for `Rainmeter\Skins\BestPickAudit\@Resources\TelegramBot.py`
  (tell the operator first). Open nits (false-alarm direction): pass `now=None` to build_held_index in live mode, widen
  SKIP_CYCLE_SLACK to ~150 s, let non-FileNotFound OSError raise in read_live_ledger, add tests for matchup key and
  audit sell fill.
- Widget: BestPicks.py ignores `cohort_live_alarms` rows in cycle_signal (backup in backups\buyer_fixes_20261206).
- Still in scratch, not applied: file splits, decision capture and replay (agents running), released copy plan in
  `scratchpad\release\release_plan.md` (needs B1-B7 code fixes, operator `.env` copy, admin registration).
- Dashboard restarted 00:40 ET (PID changes on every restart; reload tabs).

Review: `E:\model-prediction-runtime\reports\auto_buyer\review_2026-12-05.md`. Operator said "go for it" on the
fixes, "do whatever will fix the picks flipping" and "i approve all" for the ten ideas below.

**2026-12-05 23:41 ET: operator set `buy_window_minutes: 15` on the two live NBA cohorts (nba-anchor-v12-spread spread, nba-anchor-v10 total); paper twins stay at 35; re-price still OFF (no mode file), so those cohorts now buy the daily-priced row up to 20 min later with no re-price. Backup `auto_buyer_state.json.pre-buy-window-15-20261206T044032Z.bak`. Undo: remove the key from those two entries.**

**State 2026-12-05 23:30 ET:** the fix batch (item 1) is APPLIED and live since 22:42 ET (backups under
`backups\buyer_fixes_20261206`; all four workers exit 0, `live_settle_ok` mark written). The flip fix (item 2)
is APPLIED with everything OFF (about 23:25 ET; backups `backups\flip_fix_20261206`; two critical reviews, second
passed with minors; 259 narrow tests pass). Off means: no `nba_pretip_reprice.json` mode file under the runtime
root, no `buy_window_minutes` on any cohort. Only the newest-open-row buyer guard is active (no slot holds two open
rows today). Operator steps still waiting, in order: (a) write
`E:\model-prediction-runtime\nba_pretip_reprice.json` = `{"mode": "shadow", "window_minutes": 30}` and compare
`nba_pretip_reprice\shadow.jsonl` with the buyer over a few game nights; (b) with operator go: `"apply"` and
`"buy_window_minutes": 15` on the two live NBA cohorts in `auto_buyer_state.json` (deploy code first, never the key
first; paper twins stay at 35 min; rollback while the key is set stops live buys). Known minors left (apply mode
only): journal read error treated as empty (`_read_journal`), no age bound on journal entries, no recheck of
deadline after the 25 s buyer-lock wait, `restore_unreplaced_picks` refuses when another model shares the slot.
Pending scorers `ml_v10/challenger.py` and `forward_261127/pnl.py` last-row tally would read a re-priced row (addendum
text in the agent report: add to their README when apply goes on). Admin step still open: run
`scripts\register_auto_buyer_chores_task.ps1` as administrator. Reporting tools (slate cash plan, digest, not-bought
check) are built in `fix\tools`, not yet applied. Original plan text follows.

1. **Fix batch (applied, see above).** Built in
   `C:\Users\Vince\AppData\Local\Temp\claude\s\744180469530\scratchpad\fix\work` (untouched twin `..\base`,
   widget copy `..\BestPicks.work.py`). Backups: `E:\model-prediction-runtime\backups\buyer_fixes_20261206`.
   Items: corrupt-ledger-line and stale-settle buy blocks, alarms to cycle history and Telegram, fallback leg
   rechecks the switch, hand-sale accounting, submit timings, chores task at 08:01:10 (operator re-registers as
   admin), paper role reads open rows only. Open-bets loss stop is built as `loss_stop_counts_open_bets`,
   **off** (it stops buying at about 9 unsettled $5 bets). Top-up fix held (touches double-buy dedup). Cash
   shortfall needs a deposit. Apply as hunks, after tests, critical review and tonight's bets settling.
2. **Flip fix.** Per-cohort buy window (live NBA anchors about 12-15 min, paper twin stays 35) plus a light
   NBA spread/total re-price right after the 10-minute capture: unstarted in-window games only, one open row
   per game-market per tier, never retire without a replacement, no `--replace-today`, dedup tested across a
   flip, check which row the pending NBA scorers read. Side-file trial and a replay before live follows it.
3. **Then:** slate cash plan, nightly one-line-per-bet digest, T-10 "not bought" alert (read-only, can run
   in parallel); per-pass decision capture and replay; fake exchange; split decide from execute and remove
   unused buy branches only after replay (paper trials use the whitelist pass); state-change rehearsal.

Uncommitted and live already: the v12 `KeyError: 'total'` fix in `cli/forecast_nba_anchor_v10.py` and its test.

## Next action

1. Operator decisions with a date on them (`docs/ROADMAP.md` section 2): row 22 (the NCAAB spread re-read,
   runnable from 12-08), row 23 (the NBA line-moneyline forward test counts only games after approval), row 28
   (NCAAB ridge forward test, decide by about 12-31). Then the manual BUY limits (row 3), E: space and
   drive-optimisation time, RAM test (below). Rows 24-27, 29 and 30 can wait.
2. First-run checks for the two switch-ons (below).
3. After Sunday's NFL games (12-06): the week-ahead capture now keeps open-pick lines; check that open NFL
   spread and total picks have a quote on their own line.

Code changed in live paths on the morning of 12-04, each reviewed; revert the commit to undo: quote-capture
empty-run status (`c325c818`), ledger reads drop retired rows in the query (`461fbc40`). The 07:00, 09:00 and
10:30 daily runs exited 0 on every step (the last two on both changes). The 09:00 and 10:30 runs had nothing
new to settle, so settlement was rehearsed about 10:55 on two copies of last night's ledger backup, old code
against new: 18 open picks (Main and Flat; NBA, NCAAB, NCAAF) settled with made-up scores gave identical rows,
records and event contents apart from random event ids and clock columns.

The WebSocket capture and positions-only read were checked through the 12-03 game evening and are closed
(`docs/DEBUG.md` 12-04). WebSocket off switch: `POLYMARKET_CAPTURE_WS=off` in `.env`.

Checked on 12-03 after the day's changes went live: the 16:30 and 18:00 ET daily runs exited 0 on every
step with no backfill errors; the first NBA buy window (18:56 ET) bought and filled both v10 orders with
no alarms. `logs/supervisor/supervisor_errors.log` holds five lines from a 35-second database lock at
17:05 ET; nothing was lost.

Current state (what serves, buys and runs): `docs/PROJECT_STATUS.md`.

## Switched on 12-04 about 01:03-01:08 ET: check the first runs

- **NFL moneyline** `nfl-moneyline-line-lr-v5` (paper only; promotion `promo-20261204T060238Z-0dd170`, commit
  `15d48d17`). No NFL moneyline row was open at the switch. On the first run that forecasts the 12-06 games:
  a v5 row for every game with 10 games of team history, no `NO_CALL_NFL_SPREAD` in the daily log, no
  reopened v4 row, nothing new in the buyer ledger for NFL moneyline. Rollback:
  `model_promotion rollback --sport NFL --market moneyline`, which does not edit `config/model.yaml`: set the
  three `models.NFL` keys and the two registry `serving_status` lines back by hand, then run
  `tests/test_nfl_moneyline_line.py` (it pins served file against champion).
- **NCAAB spread calibration, recorded figure only** (operator choice B; commits to `284c1530`). The 07:00 ET
  daily on 12-04 (its step 1d runs `calibrate --all --update-artifacts`; the separate Calibrate task does not
  write artifacts) wrote a beta calibrator at 07:03 into
  `data/calibration/models/ncaab-spread-v7.spread_calibrator.json` (735 rows; a 0.114, b 0.0001, c 0.039, so
  the recorded figure sits near 49-50% for almost any stated chance). **Checked on the 07:00 daily (exit 0):**
  all 23 new v7 spread rows (17 Flat, 6 Main) carry `shadow_calibrated_probability` and the
  "[Calibrated chance ..]" sentence, `calibration_method` is `identity`, the calibration reason is
  `shadow_only_decisions_use_raw`, edge still uses the model's own figure, and the dashboard's picks
  endpoints serve the rows. The 09:00 rows carry it too. Still to look at: the NCAAB paper buys around
  tonight's first tips (18:00 ET). **Rolling back the code must also restore that calibrator file to the
  committed identity version before the next forecast**, or the older guard applies the map to decisions.

## Kickoff-during-refresh fix (12-05 about 17:10-17:30 ET): not yet exercised live

In the working tree, not committed (`cli/commands.py`, `domain.py`, `tests/test_ncaab_restore_wiring.py`); to undo,
restore those three files from HEAD. The 18:00 and 19:30 ET runs exited 0 with no traceback and ran the restore step,
but no game they had cleared kicked off while they ran. On the first daily run that does straddle a kickoff, check that
the game still has its pregame rows. The repair of the 11-27 rows and its backup are in `docs/DEBUG.md` 12-05. Also uncommitted from the same session
(small guards, `docs/DEBUG.md` 12-05): `cli/settle.py`, `dashboard/common.py`, `data_sources/polymarket_us_ws.py`,
`portfolio/auto_buyer_ledger.py`, `portfolio/auto_executor.py`, the snapshot-root lines in `cli/commands.py`,
`tests/test_roadmap_small_guards.py`. The dashboard process needs a restart to pick up its change.

## NCAAB all-games store: first live run checked (12-05)

The 00:30 ET run exited 0; `step3c_ncaab_all_games` was `ok`: 121 board games stored in 9.7 s, 107 priced, 13
unlisted (5 Division I, 8 not), 1 flipped (above), 0 forecast unavailable. Of that run's 189 NCAAB rows for the
date, 187 (157 spread, 28 total, 2 moneyline) matched the store exactly on margin or total, raw probability,
line and score history; the other 2 are one game served with home and away reversed (fixed `7cc5c3da`; first
run checked 12-05 07:00 ET; `docs/DEBUG.md` 12-05).

The 12-05 03:01 backup holds it (`research.20261205T080001Z.db.xz`; restored to a temporary copy:
integrity `ok`, 121 rows). Still to do, after about a week:
`.venv\Scripts\python.exe scripts\ncaab_all_games_coverage.py` (counts only, target 98%). A rollback of an
NCAAB champion turns `tests/test_ncaab_all_games.py::test_real_champions_...` red, because it names v7 and
v7m. To turn the store off, revert its commits (`6b3aa6f5`, `905ba1a3`, `027d93a2`). **Do not compute accuracy
from the store** before reading its note in `docs/research/sealed_tests.md`.

## Check the NBA test captures every day or two (added 12-04)

`.venv\Scripts\python.exe scripts\nba_research\capture_health.py` with
`MODEL_PREDICTION_RUNTIME_ROOT=E:/model-prediction-runtime`: counts and dates only, exit 1 means look.
Clean on 12-04 at about 06:20, 07:20, 09:15 and 10:09 ET (12-03: 3 of 3 games usable).

For progress of A3, A4, A5, the spread re-read, rule 8.5 and the line moneyline, plus the A1/A2 capture
check, in one go (counts only, about a minute, nothing scheduled): `.venv\Scripts\python.exe
scripts\pending_tests_status.py`. A1 and A2 cohort counts are not shown, and exit 0 does not mean no gaps:
read each block. On 12-04: A3 60 of 150 afternoon picks; W3 191 settled of 700; v6.1 20 paired of 1,263;
rule 8.5 39 settled of 400.

## NCAAB spread re-read: operator's yes needed (ROADMAP row 22)

Once, on or after 12-08: `scripts\ncaab_research\focus_261127\spread_reread.py read`
(`status` counts only). Before the read, decide whether to report it with and without Saint Joseph's at
Villanova (12-05; its earliest row has a wrong home advantage) and write that as a dated addendum line
(`docs/research/sealed_tests.md`). Do not run the focus `daily_report.py` over 11-28 to 12-07 first. The scorer's last
fix (empty player boxes kept out of the research history) came after its third and last review.

## NBA log-odds moneyline forward test (frozen 12-03, collecting)

`outputs/nba/ml_logodds_fwd/PREREG.md`, commit `ae4da78f`. Games from 2026-12-04T12:00Z; one read at 820
games, or all games from 2027-04-16 (near season end either way). Nothing runs it: run
`.venv\Scripts\python.exe scripts\nba_research\ml_logodds_fwd\report.py` now and then; before the read it
prints counts only. Look at `overdue_dates` and `empty_scoreboard_dates` and backfill. Do not edit the spec
or the scorer constants.

## NBA injury side test (collecting)

Games tipping from 2026-12-04T00:00Z (19:00 ET on 12-03); one read at 850 games, likely mid-April to 05-01. Nothing runs it: run
`scripts/nba_research/injury_side/report.py` now and then (counts only before the read; backfill any
`overdue_dates`). Spec `outputs/nba/v10_injury_side/PREREG.md`; do not change it or the scorer constants.

## NCAAB

Analyse spread v7 only on `ncaab-spread-v7` rows from 11-21. Forward checks split on
`COALESCE(json_extract(json_extract(decision_payload_json,'$.model_input_snapshot_json'),'$.features.margin_engine'),'v6')`.
Rollback order: moneyline, then spread. Research commands, nothing scheduled (run with
`.venv\Scripts\python.exe` from `E:\MP`): `scripts\ncaab_research\focus_261127\shadow_logger.py` before
tips (appends a row per pre-tip game-market), `scripts\ncaab_research\focus_261127\daily_report.py` after a
day settles.

Since 12-04 `daily_report.py` withholds the W3 total accuracy (and the spread re-read window) until those
reads are logged. Read commands for the afternoon cut, W3 and v6.1 are in `docs/ROADMAP.md` section 3; run
them from `E:\MP` only, with `scripts\ncaab_research` and `src\model_prediction` committed clean. Operator
choices still open, each dated before the read: W3 window from 11-27 or 11-28, and the choices listed in the
three notes files beside the scorers.

### The W3 total read has one game with no local final (looked at 12-04 about 10:05 ET)

ESPN event `401928625` (Lindenwood at Missouri State, 11-30): no team box on disk, and the stored player box
is an empty "Final" summary. The daily capture on 12-01 failed it with
`ncaab_home_possession_components_missing`. ESPN's summary on 12-04 is final and lists player stats but still
no team stats, and the current parser fails the same way, so a backfill would not clear it today. First-seen
player boxes are never rewritten. Unless ESPN adds the team stats and the date is backfilled
(`cli ncaab-player-box-backfill --since 2026-11-30 --until 2026-11-30`, which writes into the live box
tree; not run), the read needs `--accept-events-without-final 1`. Counts on 12-04 also showed 4 games without
a usable player box (`--accept-player-box-holes 4`); this game is expected to stay among them. Take both
numbers fresh from `w3-coverage` at read time. The game is also missing from the two teams' box-score history.
ESPN now has stats for the other three empty boxes (`docs/ROADMAP.md` section 4, NCAAB player boxes).

## Hardware (operator)

- Three bugchecks with no driver frame (`0x139` 11-07, `0x133` 11-19, `0x1a` 11-21) and single-bit flips
  in `market_quotes.db` (11-18). No RAM test has completed. Run `mdsched.exe` or MemTest86 overnight.
  First cheap test: XMP off for a week (the kits are mixed and run at 1.2 V). After any crash run
  `PRAGMA integrity_check` on the runtime databases.
- E: is nearly full and its stalls stop every worker at once (12-02 lines up with Windows "Optimize
  Drives"; storage driver reset 11-29). Free space and move optimisation to 02:00-08:00 ET.

## Auto-buyer speed-up and chores split (12-05 evening)

Applied to the working tree 18:58 ET, uncommitted. Notes and undo patch:
`.planning/quick/261205-abs-auto-buyer-speed/`.

- Operator: register the new task from an administrator PowerShell
  (`scripts\register_auto_buyer_chores_task.ps1`), then check the first `auto-buyer-chores` run and that the
  next buyer run reports `delegated_to_chores_worker`.
- Restart the dashboard (`stop_dashboard.ps1` disables the task: `Enable-ScheduledTask`, then
  `Start-ScheduledTask`).
- Watch per day: `skipped_run_budget` captures, paper stale and unmapped rejections, buyer durations in
  `runs.db`. The new capture bounds had not yet run on a busy slate when applied.
- Undo: `git apply --reverse --ignore-whitespace <patch>` and delete `auto_buyer_chores.py`,
  `auto_buyer_chores_worker.py`, `tests/test_auto_buyer_chores.py`, `tests/test_auto_buyer_run_budget.py`,
  `scripts/register_auto_buyer_chores_task.ps1` (unregister the task first if registered). Do not
  `git checkout` these files: they also hold other uncommitted edits.
- Not done: reading only open picks in the paper role; lock-holder list in `auto_buyer_lock.py`.
