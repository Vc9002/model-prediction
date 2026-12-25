# Sealed, forward and pre-registered tests with no final read (as of 2026-12-03)

Roadmap item T7 (`docs/research/roadmap_brainstorm_261203.md` 3.4). Built from specs, code and documents in commit
`655def6f`; no scorer was run. `outputs/nba/ML_VS_LADDER_FORWARD.md` (a scorer's output) was opened by mistake while
looking for a spec; nothing in it is used here. `[I]` marks an inference. Everything else carries a file reference.
Section 3.4 counts six tests: A2, A3, A4, A5, A7 and its "sealed 2026-27 check" (A6 `[I]`). The rest were added here.

**One rule for all:** a command that prints an outcome, error or return figure for a test's games is a look. For A1 and
A2, running the report at or after the trigger *is* the read.

**No forced backfills inside a test window.** `cli forecast --force` stamps each appended row one second before
that game's start (`cli/forecast.py`, `effective_now`), so a row written after the game looks pre-tip to a scorer
that takes the latest pre-tip row (A3, A5, the NBA cross-checks). Do not run it over dates inside a pending
test's window; if it was run, date it and say so before that test's read.

## A. Registered and waiting

**A1. NBA log-odds Elo moneyline (`C0_ELO` against `nba-elo-trend-lr-v5`)**
- Spec `outputs/nba/ml_logodds_fwd/PREREG.md` (frozen in `ae4da78f`, 12-03 20:39 ET). Scorer `scripts/nba_research/ml_logodds_fwd/report.py`.
- Operator approved the registration as frozen, in chat on 2026-12-03 about 22:12 ET, before its first game. The spec file is left unchanged.
- Population: all 2026-27 regular-season games with a final, tips from 2026-12-04T12:00Z to before 2027-04-13 (`PREREG.md:79-91`).
- Read once: first 820 games, else on or after 2027-04-16 (under 600 games or 15 dates is INSUFFICIENT) (`:93-101`).
- Before: counts, dates, exclusion reasons, spec hash. No probability or outcome (`:142-153`).
- Feed: game store and raw scoreboard files from the daily ingest. A missing final blocks the read; an empty scoreboard file is accepted as "no games" and can hide a gap (`:111-125`). Nothing schedules the report (`:186`).
- Run (live checkout): `.venv/Scripts/python.exe scripts/nba_research/ml_logodds_fwd/report.py`
- Contamination: the study's rule 8.5 (section C) scores a close relative (v11) on the same games; its scorer holds that read until this test is read; the accuracy scorecard scores served v5 (`:148-153`). A change to Elo features or settings trips BLOCKED_CODE_DRIFT (`:157-160`; `ELO_CONFIG["nba"]` is shared, `docs/research/nba-moneyline-accuracy-2026-11-29.md:204`). A 2026 playoff backfill (ROADMAP section 4) can flip `history_reproduces_study_holdout` `[I]` (`:162-164`).

**A2. NBA injury side (v10 line against line plus half the player model's injury adjustment)**
- Spec `outputs/nba/v10_injury_side/PREREG.md`; scorer `scripts/nba_research/injury_side/report.py`.
- Population: games tipping from 2026-12-04T00:00Z with a usable record 30 to 120 minutes before tip (`PREREG.md:31-50`). That is 19:00 ET on 12-03, so late 12-03 games are in the cohort; the freeze commits (14:26 to 14:44 ET) precede it.
- Read once: first 850 games, else on or after 2027-05-01 (under 200 is INSUFFICIENT); more than 10 overdue finals blocks it (`:48-57`).
- Before: counts and exclusion reasons only; an operator-requested look is logged as descriptive (`:58-61`).
- Feed: task `ModelPrediction-NbaPretipCapture` (`scripts/register_windows_tasks.ps1:104`) writes `<runtime>/research/nba_v10_forward/player_log.jsonl` (`src/model_prediction/nba_v10_forward.py:1497`); finals from the daily ingest.
- **Fails silently:** research runs in a thread after the capture's exit code is fixed (`nba_pretip_capture_worker.py:9-16`); it is skipped in memory or blackout windows, on short budget or a cold state build (`:145-151`; `nba_v10_forward.py:1458,1468`), and a step error is only a warning (`:1397`). No `system_health.py` check names this log. A stale box feed turns records into NO_CALLs (`nba_v10_forward.py:789-793`).
- Run: `MODEL_PREDICTION_RUNTIME_ROOT=E:/model-prediction-runtime .venv/Scripts/python.exe scripts/nba_research/injury_side/report.py`
- Contamination: deleting `nba_v10_forward.py` (proposed, brainstorm section 8, line 639) would end the capture. Changing the research anchor sigma would change logged consensus means mid-cohort `[I]` (`nba_v10_forward.py:479`).
- Incidental look 12-16: while inspecting the columns of `outputs/nba/spread_v13/dataset_cache.pkl` for a pre-12-04 replay comparison, an agent printed one row and saw one cohort game's final score (San Antonio at Boston, tipped 12-12T01:00Z, 12-11 ET, ESPN 401909456). Nothing was computed, selected or changed from it, and it is in none of the comparison tables.

**A3. NCAAB spread v7, tips before against after 17:00 ET**
- Spec `docs/research/ncaab_spread_v7_afternoon_test.md` (registered 11-25).
- Population: `ncaab-spread-v7` Flat spread CALLs from 11-21, saved edge 5% to under 12%, executable quotes, one per game (`:15-29`).
- Read: at 150 afternoon picks; if not reached by 2027-02-28, report as inconclusive (`:49-53`). Before: counts only, labelled interim.
- Feed: daily forecast, quote capture and settlement into the Flat ledger. Rows without a valid executable quote drop out of the population without an alarm `[I]`. Sources: spec `:86-92`.
- Run (live checkout; added 12-04): `scripts/ncaab_research/spread_v7_afternoon/afternoon.py` (counts), then `read --allow-outcomes`, once. Choices the registration did not cover: `NOTES_261204.md` beside it.
- Contamination: `cli auto-buyer-report` and `/api/auto-buyer/daily-report` print the record per tip window (`portfolio/auto_buyer_report.py:768,860-862`), secondary data but the same question. Any NCAAB spread calibrator that reaches decisions moves saved edge and so who is in the band. The 12-04 switch-on does not: it records a calibrated figure only (operator choice B), and saved edge, `serving_probability` and `calibration_method` are unchanged. C reads and the focus daily report score the same games.

**A4. NCAAB W3: total-v6 bias-correction candidate against served v6**
- Spec `scripts/ncaab_research/challenger_261127/addendum_challenger_261127.json:121` (addendum-4).
- Population: game days from 11-27, served total v6 at the earliest pre-tip row, local finals. Read once, not before 12-20 and with at least 700 games. Primary: total MAE; secondary: over Brier.
- Before: coverage counts only; the candidate's total accuracy is withheld (`outputs/ncaab/ncaab_focus_261127.md:610-612`).
- Feed: daily v6 Flat rows; box directories from a daily step that fetches the previous day only and only logs a failure (`cli/daily.py:771-781`). A missed day needs a manual backfill `[I]`.
- Run (live checkout; added 12-04): `scripts/ncaab_research/challenger_261127/challenger.py w3-coverage` (counts, prints only), then `read --window W3 --allow-2027-history --allow-2027-outcomes`, once; any gap needs its exact count accepted by flag. Choices addendum-4 did not cover: `W3_READ_NOTES_261204.md`.
- Contamination: since 12-04 the focus daily report withholds the candidate's total accuracy and the research total bet records until the W3 read is logged (focus total = same ridge, `focus_261127/model.py:6-7,48`). Its `dev_pick` and `prior_pick` total records are still shown. A5 is a close relative on overlapping games. A served total-level change (brainstorm C2) would change the comparator.

**A5. NCAAB total v6.1 forward**
- Spec: section 9 of `outputs/ncaab/total_v6_1_challenger/REPORT.md:310-323` (the same file holds completed reads).
- Population: final pre-tip v6 Flat total rows, ET dates after 12-02. Read once at 1,263 paired games, not before 2027-01-14. Primary: over/under log loss; secondary: total MAE. FAIL is final.
- Before: the spec does not say. Treat as counts only `[I]`.
- Feed: daily v6 Flat rows and finals; no separate capture, no count job. Flat rows are not every priced game (brainstorm 3.2).
- Run (live checkout; added 12-04): `scripts/ncaab_research/total_v6_1/forward_read.py` (counts), then `read --allow-forward-outcomes`, once. Choices section 9 did not cover: `FORWARD_READ_NOTES_261204.md`.
- Contamination: the A4 read (about 12-20) shows a v6 level correction on the first weeks of this cohort; the report already notes days from 11-27 are seen for served v6 and a level shift (section 10, caveat 6). Any v6 serving change alters the inputs. A calibrator change should not alter the paired comparison, which rebuilds v6 from stored projections in the past reads (`challenger.py:1395-1403`) `[I for the unwritten forward read]`.

**A6. NCAAB sealed 2026-27 forward final (protocol 261120)**
- Spec `scripts/ncaab_research/protocol_261120.md:29,44` and `.json:18`; also cited by `feature_lab_261127/rule_feature_lab_261127.json:1654`.
- Population: 2026-27 season; only candidates that passed the confirmation window (which ones: not listed `[I]`). Not before 2027-04-15, once, with written operator go-ahead.
- Before: the protocol says no 2026-27 outcome-by-line-by-model number from its tools. **Partly spent:** an operator-ordered read used games through 11-26 (`outputs/ncaab/ncaab_forward_261127.md:16-19`); `docs/DEBUG.md:165` says the check stays sealed.
- Feed: daily rows, boxes and lines. Run: none; the grader refuses the locked season.
- Contamination: every scorecard, daily report and A3 to A5 read looks at 2026-27 NCAAB games.

**A7. NCAAF lopsided / FBS-vs-FCS totals tilt**
- Spec `outputs/ncaaf/cfb_lopsided_prereg.json`. Games kicking off after 2026-11-15T06:28:59Z; lopsided closing spread (28+) or FBS-vs-FCS. Read at the first 704 qualifying games (about 2030).
- Before: INSUFFICIENT N only. **`evaluate --show-interim` prints a running mean; do not use it** (`scripts/cfb_lopsided_prereg.py:361`).
- Feed: none stored; fetched from ESPN at evaluation, so it depends on ESPN keeping that history. A failed odds fetch aborts.
- Run: `python scripts/cfb_lopsided_prereg.py verify` (no game data) or `evaluate` (network). Contamination: other studies of closing-total error on post-11-15 lopsided games `[I]`.

**A8. NCAAF v7 family 2027 gate**
- Spec `outputs/ncaaf/cfb_v7_2027_gate.json`, summary `docs/CFB_V7_2027_GATE.md` (names v7.1). FBS-involved games, 2027 week 0 to the last bowl, Flat only; one verdict after the bowls; monthly descriptive tables allowed (`:34-57`).
- Feed: daily v7.1 Flat rows; ESPN pregame capture, fail-soft and not a material daily error (`cli/daily.py:249-261`); `ModelPrediction-NcaafPrekickoffCapture` (`register_windows_tasks.ps1:113`). Live 2027 play-by-play is listed as missing (`CFB_V7_2027_GATE.md:66`). Whether the CFBD snapshot task is registered: not checked.
- Run: **no scorer** (no `.py` file names the gate id).
- Contamination: any v7 refit after week 0 restarts the count; the gate's primary is a market test that ROADMAP section 6 dropped (`docs/ROADMAP.md:162`), and changing it voids this gate id.

**A9. NBA December challengers (winner: v13 plus the pregame spread; totals: v14 HGBR corrected for recent misses)**
- Spec `scripts/nba_research/dec26_accuracy/winner.spec.json` and `total.spec.json` (frozen in `d69b87ca`, 12-16; hashes in that directory's `README.md`). Scorer `score.py` beside them. Registered 12-16.
- Population: regular-season and postseason games with a final whose T-60 cutoff is at or after 2026-12-31T17:00Z. Each model is read against its own unchanged base (nba-ml-v13; the v14 HGBR leg) from one immutable pre-tip record per game.
- Read once per model: when 500 cohort games have a record and the ET date holding the 500th is over. Winner: squared home-win probability error. Totals: absolute point error. Pass needs a paired record for at least 90% of cohort games and, scored on the paired games, the upper end of the 97.5% date-cluster bootstrap interval below zero; misses and their causes are published. A missing final blocks the read. Pre-cohort amendment 12-16 (recorded by @Chief): the coverage rule was "a paired record for every game"; no extra task for the early-tip dates 01-17, 01-18 and 02-15, whose games count as misses.
- Before: record counts and NO_CALL reasons only. **No error, correction value or outcome figure for any game tipping from 2026-12-04T00:00Z.** The totals correction reads finals from that date on as its trailing lookback at forecast time, machine-only (allowed 12-16). The record files under `<runtime>/research/nba_dec26_accuracy/` hold forecasts and the correction, and `<runtime>/research/nba_dec26_accuracy_forward/` holds finals: do not open or summarise either. Fitting and the frozen splits use earlier games only. Lookback base forecasts for 12-03 to the first live day are a marked replay.
- Feed: `ModelPrediction-NbaPretipCapture` starts `forward.py tick` while `<runtime>/research/nba_dec26_accuracy_forward/enabled` exists; Polymarket spread captures under `<runtime>/odds/nba/`. A game with no record, no base forecast or (winner) no usable spread is a coverage gap. No `system_health.py` check names this job.
- Run: counts `.venv/Scripts/python.exe scripts/nba_research/dec26_accuracy/forward.py counts`; read `.venv/Scripts/python.exe scripts/nba_research/dec26_accuracy/score.py --model winner` (or `total`), with `MODEL_PREDICTION_RUNTIME_ROOT` set. Below the trigger `score.py` prints counts only.
- Contamination: the cohort overlaps A2's and A1's. **Each read prints outcome figures on games that are also in A2's cohort** (v13 and v14 both sit on v10 basketball features), and the winner read scores moneyline accuracy on games also in A1's; date and log whichever read comes first for the other. A change to nba-ml-v13, the v14 engine, or the shared v10 state mid-cohort changes a base.

**A10. NBA no-line new-games test (`nba-pure-v1` against idea 2, overtime out of pace, and the 2+8+7 combination)**
- Plan `outputs/nba/pure_prob_v2/FORWARD_TEST_PLAN.md`; code and data contract `scripts/nba_research/pure_prob_forward/` (`INTERFACE.md`). Operator approved the test on 2026-12-22, paused it that day, and restarted it on 2026-12-23.
- Status 2026-12-24: **frozen, not started**. The rehearsal passed and the final freeze was made 2026-12-24T07:00:58Z at commit `e05bcd40`: `FREEZE_MANIFEST.json` sha256 `360274773f3451f9495822166c24ad5a888d13bf34e71a6b072fe1f61a0016a3` (1,729 files), `FROZEN.json` sha256 `6e7ae9895725904fea99207d2206b1dffb1da655044338f5bb0e51860ed142dd`, both in `outputs/nba/pure_prob_forward/`. The start waits for the operator to approve registering its two scheduled tasks as administrator; the first counted slate is added here then.
- Population: NBA games with all three forecasts saved before the actual tip, from the first sealed forecast on. Never backfilled. Never counted: anything before that forecast, including the ten games of 2026-12-21.
- Read once: after the 2027-28 playoffs, whatever the count. Primary: idea 2 minus v1 on mean joint log likelihood of margin and total, passing if the 95% interval is above zero. Combination minus v1 is second; combination minus idea 2 is reported only.
- Before: saved-row counts, chain hashes and missed-game reasons only. No forecast graded, no error or outcome figure.
- Read command: `scripts/nba_research/pure_prob_forward/read_forward.py`, which refuses while a saved game lacks a final. A past-row hash mismatch writes `HALT.txt`; only the operator clears it.
- Contamination: its 2026-27 games overlap the A1, A2 and A9 cohorts, whose reads print outcome figures on the same games. Research only: no line or price goes in, nothing is served.

## B. Dropped, superseded or dormant, never finally read (running one is still a look)

| Test and spec | Trigger | State, command, hazard |
|---|---|---|
| NBA v10 test A, line movement (`outputs/nba/v10_forward/PREREG_FORWARD.md` s.2, s.5; from 11-21) | 400 games per market | Dropped `[I: covered by ROADMAP:164]`. Same capture as A2. `scripts/nba_v10/forward_report.py`, counts only below n (`nba_v10_forward_report.py:237-243`) |
| NBA v10 test B, injury latency (same file s.3) | 100 events | As above; same command |
| NBA gate G2 (`docs/NBA_REVIEW_AND_V10_PLAN_2026-11-20.md` s.6, s.9) | 150 picks; kill at 300 | Dropped `[I]`. `scripts/nba_v10/g2_report.py` renders criteria even while PENDING `[I from :149-164]` |
| NBA 12% stored-edge gate (same plan s.9; picks after 11-22T02:00Z) | 150; final at 300 | Dropped `[I: profit]`. `gate_forward_report.py` prints returns below n (`:120-137`). v9 spread/total picks have likely stopped `[I]` |
| NBA moneyline book against spread ladder (`scripts/nba_v10/ml_vs_ladder_forward.py` docstring; after 11-22T12:00Z) | 60 signals | Dropped `[I: profit]`. The script prints returns while PENDING; manual |
| NBA player-layer locked holdout, from 2026-02-23 (`outputs/nba/v10_player/PREREG.md:35-37`) | none | Never loaded by that layer; plan s.6 calls it touched twice and exploratory only |
| NFL early-line log (`docs/DEBUG.md:331`) | readable about 12-07 to 12-10 | Dropped (`ROADMAP.md:164`) but the daily job still logs it (`cli/daily.py:1524`); no registered statistic found |
| MLB v10 prospective confirmation, F1C (`config/research/phase_f_state.yaml:2,6`; `docs/PHASE_F_EXECUTION_PROTOCOL.md`) | checkpoints from 250 games | State says capture ACTIVE; `scripts/mlb_v10_prospective_shadow.py` is in neither the daily job nor the task script. `docs/AGENTS.md:5-9` calls old locks obsolete |
| `mlb_moneyline_v2` sealed test (`outputs/rebuild/test_consumption_registry.json:15`) | open-ended | Unconsumed; rebuild tree frozen (root `CLAUDE.md`, Scope) |
| `ncaab-spread-v6` 5-8% edge forward pin (`docs/PROJECT_STATUS.md:100`; from 11-12) | about 50 picks (`git show f9026bad:docs/ROADMAP.md`, line 414) | Superseded by v7; forward checks now split on margin engine (`docs/DEBUG.md:320`) |
| 2026-09 research generation, forward candidate pairs (`docs/PROJECT_STATUS.md:219`; `docs/REBUILD_SPRINT_2026-09.md:157,584`) | no fixed count found `[I]` | Manual `scripts/*research*.py` capture and scoring, not scheduled; `score_research_forward.py`, `evaluate_captured_pairs.py` and `evaluate_research_incumbents.py` score outcomes |

Checked, not pending: the `A_ml_w0` backcast confirmation (read, commit `2e8b2bca`); the P1 confirmation (read, `docs/DEBUG.md:316`);
the `nba-ml-v10` forward rule (ruled not powerable, its report s.11); the NBA ML v6 paper trial (no read rule in `portfolio/nba_ml_v6_paper_trial.py`).

## C. Reads that are dated or described but not pinned (write the addendum before looking)

- **NBA second forward read**, about 12-05, on 200 settled v9 games; needs a new addendum (`outputs/nba/nba_forward_261127.md:160`). **It will not arrive** (checked 12-04, row counts only): 16 games have v9 spread/total Flat rows created on or after 11-27, and none after 11-28.
- **NCAAB spread v7 re-read** (research ridge against served v7). Registered 12-04, **waiting for the operator**: `docs/research/ncaab_spread_v7_clean_reread_261204.md`, window 11-28 to 12-07 (11-27 was compared by the 11-28 full-cohort read), once on or after 12-08, `scripts/ncaab_research/focus_261127/spread_reread.py` (`status` counts only). Since 12-04 the focus daily report withholds research and shadow spread accuracy and bet records for the window until the re-read's log exists; if the re-read is declined, lifting that seal is a dated code change.
- **NCAAB V10 calibration re-read**, spread late December, totals about April (`ncaab_forward_261127.md:197-204`).
- **NBA moneyline study rule 8.5** (v11 and topband v5.1 against v5, descriptive), at 400 settled games after 11-28 (`nba-moneyline-accuracy-2026-11-29.md:304-306`). Shadow rows come from the daily hook, fail-soft. Scorer added 12-04: `scripts/nba_research/ml_rule85/report.py` (default: counts and parity; `read`: once, and only after A1 is read), choices in `outputs/nba/ml_rule85/SCORER_NOTE.md`. Seen since: the 12-04 line-moneyline study scored v5 (not the challengers) on 11-29 to 12-02 (`outputs/nba/ml_line_261204/`).
- **NBA moneyline priced from the spread line**, forward replay against v5. Built 12-04, **not registered, waiting for the operator** (`outputs/nba/ml_line_fwd/PREREG_DRAFT.md`; `scripts/nba_research/ml_line_fwd/report.py`, counts by default). Reads once on or after 2027-05-02, after A1 and A2; refuses without a committed approval file.
- **NCAAB shadow logs**: `focus_261127/shadow_logger.py` and `total_261128/fm_shadow_logger.py` are manual; a day not run before tips has no live record. The second has no scoring rule at all.
- **MLB 2027 spring gate** (`docs/MLB_OFFSEASON_ROADMAP_2027.md:94-103`): March 2027; to be re-written for the accuracy goal (brainstorm M1).

**A prediction store that is not a test (from 12-04, evening).** `research/research.db`, table
`ncaab_game_predictions` (ROADMAP NCAAB-1) holds a prediction for every Division I game and no result. Its games
include the games of A3, A4, A5 and the NCAAB spread re-read, so joining it to finals, or printing any error,
winner or calibration figure from it, is a look at them. Before the first such figure, write an addendum here
saying which tests it counts against. `scripts/ncaab_all_games_coverage.py` prints counts only.

**A served row with a known input defect (logged 12-05 about 01:15 ET, before the game was played).** Saint
Joseph's at Villanova, 12-05 (ESPN `401929280`): the served `ncaab-spread-v7` Flat spread row from the 00:30 ET
run has home and away the opposite way round from ESPN's board, which lists a non-neutral game
(`docs/DEBUG.md` 12-05). The game falls inside the NCAAB spread re-read window, whose registered population
includes it; nothing in that registration or its scorer is changed. Whether to report the read with and without
it must be decided, as a dated line in the addendum, before the read. A3: the row's saved edge (21.2%) is
outside the 5% to under 12% band as of this note; a later run could move it. No A4 or A5 total row existed for
the game at this time. **Added 12-05 about 03:38 ET:** from commit `7cc5c3da` (merged 03:36 ET) the forecast
declines such a game, so no later row can be written for it, and the next run retires the open rows without
restoring them. The re-read's loader (`scripts/ncaab_research/forward_261127/forward.py`, `load_ledger_rows`)
filters no status, so the retired 00:30 row stays its earliest row for this game. A3 counts settled rows, so
the retired row drops out of it. From this commit on, a game of this kind enters none of these tests through a
new row. **Added 12-05 about 07:20 ET:** the 07:00 ET run retired both open rows (Flat and Main) and wrote no
new one for the game. **Added 12-05 about 15:30 ET, before the game:** ESPN changed its listing (now neutral,
Saint Joseph's home) and the 15:00 ET run wrote new Flat and Main rows priced as neutral, saved edge 9.0%,
inside A3's 5% to under 12% band as of this note. No test registration or scorer is changed. The re-read's
loader still takes the earlier, defective 00:30 row as this game's earliest, so the with-and-without decision
still applies.

## Calendar

| When | Event |
|---|---|
| 12-08 or later | C: NCAAB spread re-read (pinned 12-04, needs the operator's yes) |
| about 12-07 to 12-10 | NFL early-line "readable" (dropped) |
| 12-20 or later | A4 W3 (`challenger.py read --window W3`, once) |
| late December | C: NCAAB V10 spread re-read |
| 2027-01-14 or later | A5 v6.1 (`forward_read.py read`, once) |
| after the A1 read | C: NBA rule 8.5 (400 games arrive about late January `[I]`) |
| 02-28 | A3 deadline (`afternoon.py`; its inconclusive read opens 03-01) |
| March `[I]` | MLB spring gate |
| about April | A1 at 820 games, else 04-16; C: NCAAB totals re-read; A6 not before 04-15 |
| about mid-March `[I]` | A9 at 500 games from 12-31, one read per model |
| mid-April to 05-01 `[I]` | A2 at 850 games, else on or after 05-01 |
| after the last 2027 bowl | A8 |
| after the 2027-28 playoffs | A10, once |
| about 2030 | A7 |

## Incidental looks logged 2026-12-04

Research runs on 12-04 were limited to earlier seasons or cutoffs, but these figures were seen while
searching or orienting. None entered a fit, a choice or a verdict, and no registered scorer ran.

- NBA distribution study: one pick row dated 11-09 with its result and an 82-game accuracy block from the
  11-27 daily folder (`outputs/nba/dist_261204/NOTE.md`). NBA playoff study: 2026-27 aggregate accuracy
  figures in project documents.
- NCAAB studies: 2026-27 record lines in the roadmap scorecard and older reports; a text search over
  `outputs/ncaab/*.md` printed opening-weeks slope and error under carry-over settings and segment
  summaries; its reviewer's search may have shown one interval fragment (relevant to A3 to A6 as prior
  exposure to 2026-27 summaries).
- NCAAF studies: aggregates of 2026 windows that end after the A7 cutoff, in existing cards,
  `docs/DEBUG.md` and a recheck script's text; the 2026 forward card's V7 row (through 11-21).

## Incidental look logged 2026-12-07 (A2)

An operator-requested loss review (descriptive; it does not change the A2 read) printed accuracy figures that
include A2 games. Seen: this season's `nba-anchor-v10` spread and total error for its player forecast against the
line over 93 games, 7 of them from 12-04 on; per-game player margin and line for the 7 games of 12-06 and one of
12-05; and `nba-total-v14` / `nba-anchor-v12-spread` records for 12-05 and 12-06. The injury adjustment x, the
half-adjusted number and the A2 scorer were not computed or run.

The same session also saw:
- A2: the first `score_v1` run scored margin on a set that included games dated 12-03 ET (evening tips are in
  the cohort). The cutoff was moved to exclude that day and the study rerun.
- A1: `nba-elo-trend-lr-v5` record, Brier and calibration by band over settled games through 12-06.
- Rule 8.5: `nba-elo-logit-v11` and `nba-elo-topband-v5.1` records and Brier for the 12-06 slate.

2026-12-08 00:40 ET, an NBA record query for the operator also returned, and did not report:
- Rule 8.5: `nba-elo-logit-v11` and `nba-elo-topband-v5.1` Flat win/loss counts, all settled games through 12-06.

## Final read logged 2026-12-23 (mlb-pa-runs-v1, MLB 2021-2023)

- Read once on 2026-12-23 about 08:40 ET. 2021 was warm-up; 4,860 games of 2022 and 2023 were scored. **These seasons are spent for this model: no retuning, no second read.**
- Files sit outside the repo in `C:/Users/Vince/mp-overnight/`: plan `design/MLB_PREREG.md` (SHA-256 `7bb7d5b7...b6e4`), `mlb_pa_runs_v1/CLARIFICATIONS.md` (`92ed7e63...ec3c`), code-and-settings hash `2713e9e7...f63796c`, output `mlb_pa_runs_v1/output/read/`, write-up `mlb_pa_runs_v1/RESULT.md`.
- Gain is the comparison's error minus the new model's, with a 99.58% interval (12 comparisons share 5%). The comparison is a refit of the public inputs behind what served, not the listed champions.

| Version | Margin MAE | Total MAE | Moneyline log loss |
|---|---|---|---|
| S, projected starter | +0.0720 (0.0438 to 0.1002) **pass** | +0.0013 (-0.0244 to 0.0275) fail | +0.00166 (-0.00275 to 0.00614) fail |
| P, actual starter | +0.0764 (0.0454 to 0.1071) **conditional pass** | -0.0009 (-0.0283 to 0.0267) fail | +0.00249 (-0.00222 to 0.00725) fail |

- A pass earns a forward shadow run only, not a promotion. P also needs the starter captured before each game. That run is not registered yet; add it to section A before its first game.
- Limits: the structure was chosen knowing 2024-26 baseball, and an odds file already on disk held most of these scores (no recorded use found).
- WNBA 2015-2023 was read later the same day; see the next section.
- MLB 2021-2023 first-inning runs were reserved for `mlb-first-inning-line-v1` and are now **spent too**; see its section below.

## Final read logged 2026-12-23 (wnba-lineup-ratings-v1, WNBA 2015-2023)

- Read once on 2026-12-23, finished 21:18 ET, exit 0. 1,316 games scored, 995 of them never used in this project before. **These seasons are spent for this model: no retuning, no second read.**
- Files sit outside the repo in `C:/Users/Vince/mp-overnight/`: plan `design/WNBA_PREREG.md` (SHA-256 `ddbe8535...5e8e`), `wnba_lineup_ratings_v1/CLARIFICATIONS.md` (`1565da83...`), code-and-settings hash `b39e0447...ae5522`, output `wnba_lineup_ratings_v1/output/read/results.json` (`b98f769f...1c6f`).
- Gain is the error of the comparison (B1 in the plan) minus the new model's, with a 99.58% interval (12 comparisons share 5%). A pass also needs the minimum average gain and a gain above 0 on the 995 never-used games.

| Market | Gain | Minimum | Never-used games | Result |
|---|---|---|---|---|
| Margin MAE | +0.0993 (-0.057 to 0.259) | 0.10 | +0.0755 | fail |
| Total MAE | +0.4501 (0.187 to 0.715) | 0.12 | +0.5503 | **pass**, not fragile (95% week interval 0.266 to 0.640) |
| Moneyline log loss | +0.0041 (-0.0056 to 0.0141) | 0.004 | +0.0025 | fail |

- Levels, new model against B1: total MAE 12.95 against 13.40, margin MAE 9.80 against 9.90, winner correct 67.9% against 66.6%. The new total MAE was lower in all seven seasons scored.
- **Most of the total's gain is not from knowing who played.** Against the same model without its player ratings the total gain is only +0.077 (-0.017 to 0.173, described only). By the plan's wording the finding is mostly better bookkeeping, with a lineup effect not shown on totals.
- Before the read, the gates on the design games had opened for the total only. All three markets were scored and reported anyway.
- A pass earns a forward shadow run on the 2027 season only, not a promotion. That run is not registered yet; add it to section A before its first game.

## Final read logged 2026-12-23 (mlb-first-inning-line-v1, MLB 2021-2023 first innings)

- Read once on 2026-12-23, 23:47 to 23:53 ET, exit 0. 2021 was warm-up; 4,704 games of 2022 and 2023 were scored. **Result: FAIL, model dropped. These first innings are spent: no retuning, no second read.** A new first-inning test needs games not yet played.
- Files sit outside the repo in `C:/Users/Vince/mp-overnight/`: plan `new_idea/PREREG_DRAFT.md` (SHA-256 `3ae555fd...f95b0`), `mlb_first_inning_line_v1/CLARIFICATIONS.md` (`c1ac4474...`), `frozen.json` (`b5858ece...`), output `mlb_first_inning_line_v1/output/results.json` (`ed96ce09...69ed`), write-up `BUILD_REPORT.md` step 8.
- Gain is the comparison's game log loss minus the new model's. All four conditions had to pass.

| Condition | Gain | Interval | Result |
|---|---|---|---|
| 1. Against served v4: at least 0.0010 and 99.58% interval above 0 | +0.003905 | -0.000951 to 0.008772 | **fail** (interval includes 0) |
| 2. Against toned-down v4: 95% interval above 0 | +0.004419 | 0.001234 to 0.007600 | pass |
| 3. Against the league rate: average above 0 | +0.009196 | none required | pass |
| 4. NRFI log loss: average above 0 against served v4 and league rate | +0.001545, +0.003243 | none required | pass |

- "Served v4" here has a level correction added; raw v4, which is what serves, scored 1.192657 against the new model's 1.187469.
- The betting line alone scored 1.187863, only 0.000394 behind the new model. So most of the gain probably comes from the line (inferred, not tested; no interval was computed).
- One of the 12 shared comparisons was used.

## Incidental look logged 2026-12-25 (A1, A2, A7)

Just after midnight ET the operator asked how the models are doing. The space-wide chief agent ran one read-only
count on the live ledger and reported it for this log. Seen: settled Flat and Main win/loss and units, in total
and by week, for

- `nba-ml-v13` (Flat only, total only), `nba-spread-v13` and `nba-total-v14`;
- `ncaab-spread-v11`, moneyline and spread, not split by tip time;
- `cfb-structural-v5.2`;
- `nfl-spread-structural-v7.2` and `nfl-total-structural-v7.1`, games before 2026-12-19 only.

Not looked at, as reported: NFL from 12-19 on, NCAAB totals, any challenger or shadow, any Brier or error figure.

What it touches: the NBA counts include games in the A1 and A2 cohorts (tips from 12-04 on), and the football
counts include games after the A7 cutoff. The NCAAB counts are 2026-27 games, so they add to the exposure already
noted under A3 to A6. A9 (cutoffs from 12-31) and A10 (not started) had no games yet. No registered statistic was
computed, no registered scorer ran, and nothing was chosen or changed from it.

## Gaps found

1. **No way to read:** A6 and A8. (A3, A4, A5 and rule 8.5 got read commands on 12-04. They have run on synthetic or counts-only inputs; none has scored its real sample.)
2. **No scheduled scorer, count or heartbeat** for any test; `scripts/sealed_tests_heartbeat.py` is not in this commit. A2 is the most exposed: its capture can stop with every exit code green. Since 12-04 a manual check covers A1 and A2: `python scripts/nba_research/capture_health.py` (counts only, never reaches a read path). `scripts/pending_tests_status.py` runs it together with the counts modes of A3, A4, A5, the spread re-read, rule 8.5 and the line moneyline (from the live checkout; about a minute on 12-04; A1 and A2 cohort counts are left out on purpose; nothing schedules it).
3. **"Sealed 2026-27 NBA check"** (`ROADMAP.md:68`, "pre-registration in `outputs/nba/`"): no NBA spec with that date was found. It is probably A6 mislabelled `[I]`. Needs the operator's confirmation, as does what remains sealed in A6 after the 11-27 read.
4. **Spec against code, NBA v10 test A:** the paired player-minus-v9 slope required by `PREREG_FORWARD.md` s.5 is not in `nba_v10_forward_report.py` (also noted at `docs/DEBUG.md:329`), and its v9 comparator has likely stopped `[I]`. `DEBUG.md:325-329` says let the clocks run; `ROADMAP.md:164` says dropped. A PASS from that script would not meet the spec.
5. **A2 text against code:** the spec says the daily job ingests only yesterday and today (`PREREG.md:53`); since `0cc19e62` `scripts/run_daily.ps1` also backfills days 7 to 2 back, time-bounded. Harmless, but the spec is frozen. `HANDOFF.md` says "from 12-04"; the cutoff is UTC (see A2).
6. **A4 window:** pinned from 11-27; the focus document suggests counting from 11-28 because 11-27 totals were shown (`ncaab_focus_261127.md:73-75`). Decide by amendment before the read. Also, brainstorm 3.4 calls W3 a spread test and `ROADMAP.md:63` points at
   `focus_261127/`; addendum-4 in `challenger_261127/` makes it a total test.
7. **A3 text against state:** it describes a live cohort; every NCAAB cohort is now paper (`ROADMAP.md:15`).
8. **A8 is stale:** comparator named v5 while v5.2 serves (`config/production.yaml`, NCAAF champions); its dropped primary needs a new gate id before 2027 data exists (brainstorm A1).
9. **Before any calibration change that reaches decisions** (ROADMAP 4A NCAAB-4 or brainstorm 3.1): decide A3 first; note the Brier secondaries of A4. The daily job can already rewrite calibrators on its own (brainstorm 3.1).
