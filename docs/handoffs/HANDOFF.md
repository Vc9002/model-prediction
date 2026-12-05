# Handoff — open work (2026-12-04)

**Status: OPEN.** Delete this file when every item is done. Decisions and the full open list are in
`docs/ROADMAP.md`. The previous handoff is archived verbatim in `docs/DEBUG.md`, "2026-12-03 — Handoff
archive". Nothing is pushed. Scheduled tasks run the working tree: check `runs.db` for `started` rows
before editing source in `E:\MP`, and do not create checkouts or large copies on E: (use C:).

## Next action

**Today (12-05):** check the first run with the home and away fix (07:00 ET; section below). The 18:00 ET run
is the last that can retire the two Saint Joseph's +10.5 rows before the 19:30 tip.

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

## One NCAAB game served with home and away reversed (found 12-05; fixed `7cc5c3da`, first run to check)

**First run with the fix:** both open rows for ledger event `339806` should read `superseded`, with no new row,
`NO_CALL_HOME_AWAY_CONFLICT` in the daily log, other NCAAB rows as usual, and the all-games store still
counting one `orientation_flipped`. To turn it off, revert `7cc5c3da`. What follows describes the 00:30 run.

**Saint Joseph's at Villanova, 12-05 19:30 ET** (ESPN `401929280`; ESPN lists Villanova as home, not neutral,
at Xfinity Mobile Arena in the Big 5 Classic). The forecast served it as Villanova at Saint Joseph's. Open Flat
and Main spread rows from the 00:30 run: Saint Joseph's +10.5, 2U, saved edge 21.2%, raw chance 73.2%,
expecting Villanova by 4.1; with ESPN's home team the same model expects Villanova by 10.3. Paper only, and
21.2% is outside the spread paper band (5% to under 8%). Nothing was changed or removed. Later runs that day
will reprice it from the same inputs unless Polymarket changes its ordering. Cause: home and away come from
Polymarket's side `ordering` (`data_sources/polymarket_us.py:903`, `college_basketball_forward.py:236`); the
neutral flag comes from the event or ESPN's board (`:775-833`), whose home and away are never compared.

## NCAAB all-games store: first live run checked (12-05)

The 00:30 ET run exited 0; `step3c_ncaab_all_games` was `ok`: 121 board games stored in 9.7 s, 107 priced, 13
unlisted (5 Division I, 8 not), 1 flipped (above), 0 forecast unavailable. Of that run's 189 NCAAB rows for the
date, 187 (157 spread, 28 total, 2 moneyline) matched the store exactly on margin or total, raw probability,
line and score history; the other 2 are the reversed game.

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
(`status` counts only). Do not run the focus `daily_report.py` over 11-28 to 12-07 first. The scorer's last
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
