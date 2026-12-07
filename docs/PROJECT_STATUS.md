# Project status: the current state, in one place

**As of 2026-12-04, about 10:55 ET; the NCAAB all-games paragraph, the home and away defect and decision rows 31-32 updated to 12-05 about 07:20 ET.** This page says what is running now. It holds no history: when a fact
changes, change it here and write the story in `docs/DEBUG.md`. Open decisions live in
`docs/ROADMAP.md`, next actions in `docs/handoffs/HANDOFF.md`, and every other document is mapped in
`docs/INDEX.md`.

Where this page and a file below disagree, the file wins: `config/production.yaml` and
`config/model.yaml` for what serves, the runtime `auto_buyer_state.json` for what buys.

**Instruction files that lag this page** (they change only on the operator's word): root `CLAUDE.md`
still describes NCAAB live cohorts and a $250 loss stop; `.claude/CLAUDE.md` says real orders are never
run automatically and the buyer runs every 15 minutes; `docs/AGENTS.md` points at a rebuild sprint and a
Phase F protocol from before the 11-13 and 11-28 directives.

## Goal and scope

- Predict results more accurately (margin and total error, winner rate, Brier and log loss,
  calibration). Beating the market is not a goal or a test (operator, 2026-11-28).
- Forecast daily: NBA, NCAAF, NFL, MLB, WNBA, NCAAB. Other sports are switched off, not deleted.
- MLB's season is over; WNBA is off until about mid-May 2027.

## What serves

| Sport | Moneyline | Spread | Total | NRFI |
|---|---|---|---|---|
| NBA | `nba-elo-trend-lr-v5` | `nba-anchor-v10` | `nba-anchor-v10` | |
| NCAAF | `cfb-structural-v5.2` | `cfb-structural-v5.2` | `cfb-structural-v5.2` | |
| NFL | `nfl-moneyline-line-lr-v5` | `nfl-spread-structural-v7.2` | `nfl-total-structural-v7.1` | |
| MLB | `mlb-moneyline-v9-residual` | `mlb-structural-runline-v4` | `mlb-structural-v10-frozen` | `mlb-nrfi-v4` |
| WNBA | `wnba-elo-trend-lr-v4` | `wnba-spread-margin-v2` | `wnba-total-margin-v2` | |
| NCAAB | `ncaab-moneyline-v7m` | `ncaab-spread-v7` | `ncaab-total-v6` | |

`nba-anchor-v10` gives its own model no weight: its probability is the devigged market price.
`nfl-moneyline-line-lr-v5` (from 12-04, paper only) prices the home win from the point spread alone; it was
fit on closing lines and has no untouched holdout. Rollback target `nfl-elo-trend-lr-v4`.
Analyse NCAAB spread v7 only on `ncaab-spread-v7` rows from 2026-11-21.

## What buys

Auto-buyer: enabled, **live ON**. Unit $5. Limits: $25 a game, $500 spend and $50 net loss a day (hand
sales not counted). It buys within 35 minutes of the start. The state file's top-level `mode: paper`
covers everything outside the cohorts; a cohort's own `mode` decides.

| Cohort | Book | Saved edge | Sizing |
|---|---|---|---|
| `nba-anchor-v10` spread | **live**, with a paper twin | -25% to under 25% | flat 1U |
| `nba-anchor-v10` total | **live**, with a paper twin | -25% to under 25% | flat 1U |
| `nba-elo-trend-lr-v5` moneyline | paper | 5% to under 25% | flat 1U |
| `ncaab-moneyline-v7m` moneyline | paper | 12% and up | edge-scaled |
| `ncaab-spread-v7` spread | paper | 5% to under 8% | edge-scaled |
| `ncaab-total-v6` total | paper | 0% to under 5% | edge-scaled |

`nba-spread-margin-v9` is a disabled cohort. A separate NBA moneyline paper trial is enabled
(`auto_buyer_nba_ml_v6_paper_trial.json`; the model id inside is `nba-moneyline-v9`). The NCAAB spread
paper trial file is disabled.

Controls: `enabled: false` stops both books; `live_enabled: false` stops the live book and cancels its
resting orders; Telegram `/status`, `/orders`, `/liveoff`, `/pause`. A hand BUY (CLI or dashboard) does
**not** obey the live switch, the caps or the loss stop (`docs/ROADMAP.md` section 2).

## What runs (Windows Task Scheduler, local time)

| Task (`ModelPrediction-*`) | When |
|---|---|
| Daily (ingest, forecast) | 00:30, then hourly 07:02 to 23:02 (18 a day, since 12-07) |
| Settle (every open pick; since 12-07) | 01:00, 06:00 |
| Calibrate | 01:00, 07:00, 13:00, 19:00 |
| Production (canary) | every 3 hours from 00:05 |
| AutoBuyer | every 5 minutes |
| AutoBuyerLive, AutoBuyerCancel | every 2 minutes |
| NbaPretipCapture | every 10 minutes from 11:00 |
| NcaafPrekickoffCapture | every 10 minutes from 09:05 |
| BackupOffsite | 03:00 |
| Dashboard (`ModelPredictionDashboard`) | long-running, http://127.0.0.1:8765/ |
| RebuildShadow | disabled |

Scheduled tasks run the working tree in `E:\MP`: check `runs.db` for `started` rows before changing
source there.

## Where the data is

Runtime root `E:\model-prediction-runtime`: `runs.db` (run history), `ledgers/ledgers.db` (the ledger
authority), `auto_buyer_ledger.jsonl` and `paper_auto_buyer/`, `auto_buyer_state.json`,
`logs/supervisor/`, `backups/`. Daily logs are in `data/logs/` in the checkout.

From the evening of 12-04 each daily run ends by storing a prediction for every NCAAB game on ESPN's Division I
board that has not started, picked or not (`research/research.db`, table `ncaab_game_predictions`; report step
`step3c_ncaab_all_games`; first live run 12-05 00:30 ET: 121 games in 9.7 seconds, and 187 of 189 served rows
matched it exactly, the other 2 being one game served with home and away reversed). It changes no pick, holds no
result and never fails the run. Coverage, counts only: `python scripts/ncaab_all_games_coverage.py`.

## Tests collecting data

Nothing here may be read early. Full registry, with what contaminates what:
`docs/research/sealed_tests.md`.

| Test | Read |
|---|---|
| NCAAB spread v7 re-read (**waits for your yes**); W3 total-bias read | on or after 12-08; about 12-20 or later |
| NCAAB total v6.1 forward | 2027-01-14 or later |
| NCAAB spread v7 afternoon against evening tips | 150 afternoon picks, or 2027-02-28 |
| NBA log-odds Elo moneyline (frozen 12-03) | 820 games, else all after 2027-04-16 |
| NBA injury side | 850 games, else on or after 2027-05-01 |
| NBA moneyline shadows v11 and top band (study rule 8.5) | 400 games, and only after the log-odds read |
| NCAAB sealed final; NCAAF 2027 gate; NCAAF lopsided tilt | 2027-04-15; after the 2027 bowls; about 2030 |

All but the NCAAB sealed final and the NCAAF 2027 gate have a read command (the NCAAF tilt through its own
script). Nothing is scheduled to count or health-check any of them; `scripts/nba_research/capture_health.py`
checks the two NBA captures when run by hand, and `scripts/pending_tests_status.py` runs it with the counts
modes of the NCAAB tests, the NBA shadows and the unapproved line moneyline.

## Known weaknesses

- **Calibration.** `ncaab-spread-v7` probabilities overstate, and by operator choice (12-04) every pick, edge,
  stake and paper buy still uses them unshrunk. A calibrated figure (about 49% to 50% for any raw value) is
  recorded and shown beside each new spread pick. The nightly tournament has further defects
  (`outputs/calibration_audit/261203_notes.md`, ROADMAP section 4A NCAAB-4). The NCAAF stated spread cover
  chance carries no measurable information either (ROADMAP 4A NCAAF-5).
- **NCAAB home and away.** The forecast takes both from Polymarket. From 12-05 03:36 ET a non-neutral game that
  ESPN has the other way round gets no pick (`7cc5c3da`; first run checked 07:00 ET); 10 early-November neutral
  games served as home games are unexplained (ROADMAP row 32).
- **Host.** E: is 96% full; no RAM test has completed after three bugchecks and one database bit flip
  (ROADMAP section 2 rows 1 and 2).
- **Live safety.** The system cannot sell a position; a live row with no quote time skips the quote age
  check; the buyer looks for calibrators in a folder that does not exist (ROADMAP section 2;
  `docs/research/roadmap_brainstorm_261203.md` section 9).

## Release verdict

Paper operation with two live NBA cohorts. Nothing is pushed to a remote. Older status sections and
verdicts are in `docs/DEBUG.md`, "PROJECT_STATUS archive".
