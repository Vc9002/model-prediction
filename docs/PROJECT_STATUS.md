# Project status: the current state, in one place

**Serving, buying, host and release lines checked 2026-12-21; the other sections date from 12-04
and 12-05.** This page says what is running now. It holds no history: when a fact
changes, change it here and write the story in `docs/DEBUG.md`. Open decisions live in
`docs/ROADMAP.md`, next actions in `docs/handoffs/HANDOFF.md`, and every other document is mapped in
`docs/INDEX.md`.

Where this page and a file below disagree, the file wins: `config/production.yaml` and
`config/model.yaml` for what serves, the runtime `auto_buyer_state.json` for what buys.

**Instruction files that lag this page** (they change only on the operator's word): `docs/AGENTS.md`
points at a rebuild sprint and a Phase F protocol from before the 11-13 and 11-28 directives. Root
`CLAUDE.md`, `.claude/CLAUDE.md` and `PRODUCT.md` were brought in line with "What buys" on 2026-12-11 and now
point here for which cohorts are live. Root `CLAUDE.md` still names one live cohort "as of 2026-12-07";
no cohort is live now.

## Goal and scope

- Predict results more accurately (margin and total error, winner rate, Brier and log loss,
  calibration). Beating the market is not a goal or a test (operator, 2026-11-28).
- Forecast daily: NBA, NCAAF, NFL, MLB, WNBA, NCAAB. Other sports are switched off, not deleted.
- MLB's season is over; WNBA is off until about mid-May 2027.

## What serves

| Sport | Moneyline | Spread | Total | NRFI |
|---|---|---|---|---|
| NBA | `nba-ml-v13` | `nba-spread-v13` | `nba-total-v14` | |
| NCAAF | `cfb-structural-v5.2` | `cfb-structural-v5.2` | `cfb-structural-v5.2` | |
| NFL | `nfl-moneyline-line-lr-v5` | `nfl-spread-structural-v7.2` | `nfl-total-structural-v7.1` | |
| MLB | `mlb-moneyline-v9-residual` | `mlb-structural-runline-v4` | `mlb-structural-v10-frozen` | `mlb-nrfi-v4` |
| WNBA | `wnba-elo-trend-lr-v4` | `wnba-spread-margin-v2` | `wnba-total-margin-v2` | |
| NCAAB | `ncaab-spread-v11` | `ncaab-spread-v11` | `ncaab-total-v11` | |

The table is the `champions:` map of `config/production.yaml`. `config/model.yaml` still names the earlier
`active_production_version` values for NBA (`nba-elo-trend-lr-v5`) and NCAAB (`ncaab-spread-v8`,
`ncaab-total-v6`); those models are now rollbacks in the registry.

`nfl-moneyline-line-lr-v5` (from 12-04, paper only) prices the home win from the point spread alone; it was
fit on closing lines and has no untouched holdout. Rollback target `nfl-elo-trend-lr-v4`.
`nba-total-v14` serves from 12-06; `nba-ml-v13` (rollback `nba-elo-trend-lr-v5`) from 12-12;
`nba-spread-v13` (rollback `nba-anchor-v12-spread`) and NCAAB `ncaab-spread-v11` (moneyline + spread,
rollback `ncaab-spread-v8`) and `ncaab-total-v11` (rollback `ncaab-total-v6`) from 12-13. The NCAAB spread v7
tests still read `ncaab-spread-v7` rows from 2026-11-21 only.

**NBA spread shadows (2026-12-15).** Three Flat-only research challengers log beside the spread champion
under `challengers.NBA.spread`: `nba-anchor-v11-spread` (gate G1 failed, so accuracy evidence only, its
`main_min_edge` is null), `nba-spread-margin-v9-1`, and the `nba-spread-v13-engine` control, which repeats
the champion's own engine probability so any divergence is visible. They write Flat paper rows only —
never Main, never the auto-buyer — and removing the route turns them off. The `nba-spread-v14-*` and
`nba-spread-v15-*` bundles are not registered yet: their artifacts carry `model_id` rather than the
`model_version` the registry checks, and neither has a reviewed serving path.

**NBA joint model study (`nba-joint-v1`, 2026-12-21).** The one final read is done. **The main forecast is
equal to the existing anchor on moneyline, margin and total.** It also passed every rule against the current
champions on all three, but it takes the 60-minute market line as an input and their forecast centres do not
use today's line. Our own view (nothing from today's market; market-informed by earlier closing lines)
failed on all three under the full rule set, though its total MAE was better than the champion's. Nothing is promoted, registered, served or
bought. A forward check is proposed, not started, and waits for the operator's decision (`docs/ROADMAP.md`
NBA-8).

## What buys

Auto-buyer: enabled, **paper only. No cohort is live**: `live_enabled: false` and top-level `mode: paper`.
Live buying has been off since 2026-12-17 (`nba-anchor-v10` total was live for part of 12-16). Unit $5.
Limits: $25 a game, $500 spend and $50 net loss a day (hand sales not counted). Buy windows:
`nba-total-v14` total 15 minutes, `nba-spread-v13` 9 minutes, everything else within 35 minutes (state
`max_event_lookahead_hours: 0.583333`).

| Cohort (enabled) | Book | Saved edge | Sizing |
|---|---|---|---|
| `nba-total-v14` total | paper | -25% to under 25% | flat 1U |
| `nba-ml-v13` moneyline | paper | 1.5% to under 25% | flat 1U |
| `ncaab-spread-v11` moneyline | paper | 12% and up | edge-scaled |
| `ncaab-spread-v11` spread | paper | 3.5% to under 12% | edge-scaled |
| `ncaab-total-v11` total | paper | 0% to under 12% | edge-scaled |
| `ncaab-total-v12` total (challenger, from 12-19) | paper | -25% to -0.5% | flat 1U |
| `nba-spread-v13` spread | paper | 0% to under 25% | flat 1U |

Two separate paper trials are also enabled: NBA moneyline (`auto_buyer_nba_ml_v6_paper_trial.json`, model
`nba-moneyline-v9`) and NCAAB spread (`auto_buyer_ncaab_spread_paper_trial.json`, model `ncaab-spread-v11`).
The pretip re-price is in apply mode (`nba_pretip_reprice.json`, 30-minute window).

Controls: `enabled: false` stops both books; `live_enabled: false` stops the live book and cancels its
resting orders; Telegram `/status`, `/orders`, `/liveoff`, `/pause`. A hand BUY (CLI or dashboard) honours
the per-game cap, the daily spend cap and the net loss stop since 12-11 (`portfolio/manual_buy_guard.py`) but
still does **not** obey the live switch (`docs/ROADMAP.md` section 2, row 3).

## What runs (Windows Task Scheduler, local time)

| Task (`ModelPrediction-*`) | When |
|---|---|
| Daily (ingest, forecast) | 00:30, then hourly 07:02 to 23:02 (18 a day, since 12-07) |
| Settle (every open pick; since 12-07) | 01:00, 06:00 |
| Calibrate | 01:00, 07:00, 13:00, 19:00 |
| Production (canary) | every 3 hours from 00:05 |
| AutoBuyer, AutoBuyerChores | every 5 minutes |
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
| NCAAB spread v7 re-read (**waits for your yes**); W3 total-bias read | re-read blocked as registered (ROADMAP row 22); about 12-20 or later |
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

- **Calibration** (NCAAB notes written about v7, not re-checked for v8). `ncaab-spread-v7` probabilities overstate, and by operator choice (12-04) every pick, edge,
  stake and paper buy still uses them unshrunk. A calibrated figure (about 49% to 50% for any raw value) is
  recorded and shown beside each new spread pick. The nightly tournament has further defects
  (`outputs/calibration_audit/261203_notes.md`, ROADMAP section 4A NCAAB-4). The NCAAF stated spread cover
  chance carries no measurable information either (ROADMAP 4A NCAAF-5).
- **NCAAB home and away.** The forecast takes both from Polymarket. From 12-05 03:36 ET a non-neutral game that
  ESPN has the other way round gets no pick (`7cc5c3da`; first run checked 07:00 ET); 10 early-November neutral
  games served as home games are unexplained (ROADMAP row 32).
- **Host.** E: is 86% full, 139 GB free (12-21); no RAM test has completed after three bugchecks and one database bit flip
  (ROADMAP section 2 rows 1 and 2).
- **Live safety.** The system cannot sell a position; a live row with no quote time skips the quote age
  check; the buyer looks for calibrators in a folder that does not exist (ROADMAP section 2;
  `docs/research/roadmap_brainstorm_261203.md` section 9).

## Release verdict

Paper operation; no live cohort since 2026-12-17. Older status
sections and verdicts are in `docs/DEBUG.md`, "PROJECT_STATUS archive".
