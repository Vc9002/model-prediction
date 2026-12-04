# Handoff — open work (2026-12-03)

**Status: OPEN.** Delete this file when every item is done. Decisions and the full open list are in
`docs/ROADMAP.md`. The previous handoff is archived verbatim in `docs/DEBUG.md`, "2026-12-03 — Handoff
archive". Nothing is pushed. Scheduled tasks run the working tree: check `runs.db` for `started` rows
before editing source in `E:\MP`, and do not create checkouts or large copies on E: (use C:).

## Next action

1. Operator: `docs/ROADMAP.md` section 2 (first: calibration, row 0; new: NFL moneyline, row 16), E: space
   and drive-optimisation time, RAM test (below).
2. After Sunday's NFL games (12-06): the week-ahead capture now keeps open-pick lines; check that open NFL
   spread and total picks have a quote on their own line.
3. After an evening with games under way: WebSocket capture `ws_failure`, `ws_captured`, `ws_omitted`,
   live-pass 429s (logged with `Retry-After`). Off switch: `POLYMARKET_CAPTURE_WS=off` in `.env`. Clean
   on 12-03 through the 21:00 ET daily.

Checked on 12-03 after the day's changes went live: the 16:30 and 18:00 ET daily runs exited 0 on every
step with no backfill errors; the first NBA buy window (18:56 ET) bought and filled both v10 orders with
no alarms. `logs/supervisor/supervisor_errors.log` holds five lines from a 35-second database lock at
17:05 ET; nothing was lost.

## Auto-buyer state

Live ON: `nba-anchor-v10` spread and total, flat 1U = $5, saved edge -25% to under 25%. All other
cohorts paper. $25 a game, $500 spend, $50 net loss a day (hand sales not counted), 35-minute buy window.
The NBA moneyline v6 paper trial is committed and enabled (`auto_buyer_nba_ml_v6_paper_trial.json` under
the runtime root). Controls: `enabled` stops both books; `live_enabled` stops the live book and cancels its
resting orders; Telegram `/status`, `/orders`, `/liveoff`, `/pause`.

## Calibration (nothing changed; waits for the operator)

`scripts/calibration_tournament_audit.py --ledgers-db <restored backup> --served-dir E:\MP\data\calibration`
shows what each rule would choose (`outputs/calibration_audit/261203.md` and `_notes.md`). Any shrinking of
NCAAB probabilities moves two running reads: the 11-27 forward reads (spread about 12-06/07, W3 about
12-20) and the afternoon-tip test, which picks games by saved edge
(`docs/research/ncaab_spread_v7_afternoon_test.md`, target 2027-02-28).

## NBA log-odds moneyline forward test (frozen 12-03, collecting)

`outputs/nba/ml_logodds_fwd/PREREG.md`, commit `ae4da78f`. Games from 2026-12-04T12:00Z; one read at 820
games, or all games from 2027-04-16 (near season end either way). Nothing runs it: run
`.venv\Scripts\python.exe scripts\nba_research\ml_logodds_fwd\report.py` now and then; before the read it
prints counts only. Look at `overdue_dates` and `empty_scoreboard_dates` and backfill. Do not edit the spec
or the scorer constants.

## NBA injury side test (collecting)

Games from 2026-12-04; one read at 850 games, likely mid-April to 05-01. Nothing runs it: run
`scripts/nba_research/injury_side/report.py` now and then (counts only before the read; backfill any
`overdue_dates`). Spec `outputs/nba/v10_injury_side/PREREG.md`; do not change it or the scorer constants.

## NCAAB

Serving: moneyline `ncaab-moneyline-v7m`, spread `ncaab-spread-v7`, total `ncaab-total-v6`. Analyse
spread v7 only on `ncaab-spread-v7` rows from 11-21. Forward checks split on
`COALESCE(json_extract(json_extract(decision_payload_json,'$.model_input_snapshot_json'),'$.features.margin_engine'),'v6')`.
Rollback order: moneyline, then spread. Research commands, nothing scheduled (run with
`.venv\Scripts\python.exe` from `E:\MP`): `scripts\ncaab_research\focus_261127\shadow_logger.py` before
tips (appends a row per pre-tip game-market), `scripts\ncaab_research\focus_261127\daily_report.py` after a
day settles.

## Hardware (operator)

- Three bugchecks with no driver frame (`0x139` 11-07, `0x133` 11-19, `0x1a` 11-21) and single-bit flips
  in `market_quotes.db` (11-18). No RAM test has completed. Run `mdsched.exe` or MemTest86 overnight.
  First cheap test: XMP off for a week (the kits are mixed and run at 1.2 V). After any crash run
  `PRAGMA integrity_check` on the runtime databases.
- E: is nearly full and its stalls stop every worker at once (12-02 lines up with Windows "Optimize
  Drives"; storage driver reset 11-29). Free space and move optimisation to 02:00-08:00 ET.
