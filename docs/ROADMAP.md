# Roadmap and open work

**Revision 2026-12-03.** The previous, longer revision (college football overhaul narrative, dated
execution notes from 10-23 to 11-22 and closure detail) is `git show f9026bad:docs/ROADMAP.md`. Add new
open items here; do not start a second planning document.

## 1. Operating facts

- **Scope:** NBA, NCAAF, NFL, MLB, WNBA, NCAAB (root `CLAUDE.md`, "Scope").
- **Goal:** accurate prediction. Work is judged on the models' own results (margin and total error,
  winner rate, Brier and log loss, calibration), not on beating the market (operator, 2026-11-28).
- **What serves, what buys and what runs:** `docs/PROJECT_STATUS.md` (the one current-state page).
- **Promotion:** `python -m model_prediction.model_promotion promote|rollback` only, against the
  validation contract in `docs/ARCHITECTURE.md`. Nothing comes off production because it lost.

## 2. Needs the operator (recommendation first)

| # | Decision | Recommendation | Why |
|---|---|---|---|
| 1 | Free space on E: and move Windows "Optimize Drives" for E: to 02:00-08:00 ET | **Do it.** | Nearly all recent scheduled-run failures were whole-machine stalls; two on 12-02 line up with drive optimisation, and the storage driver reset once on 11-29. E: was 96% full (the project is about 28 GB of it, mostly research data that must be kept). |
| 2 | RAM test (MemTest86 overnight, or XMP off for a week) | **Do it.** | Three bugchecks with no driver frame and single-bit flips in a database; detail in `docs/handoffs/HANDOFF.md`. |
| 3 | A manual CLI/dashboard BUY ignores the live switch, the per-game and daily caps and the $50 stop | Honour the $50 stop and per-game cap; refuse when the quote has no exchange start. | A hand order can exceed every limit the buyer keeps. |
| 4 | A live cohort row with no quote time skips the 6-hour quote age check | Refuse for live. | Unknown age is not fresh. |
| 5 | `sell-position` always refuses, so the system cannot exit a live position | Build a dedicated exit gate (held slug from the account, market open, fresh bid, pre-tip by default). | Exits happen by hand outside the system today. |
| 6 | `live-on --confirmed` in the repo CLI needs no code (the Telegram bot asks for one) | Require a one-time code there too. | Same switch, weaker lock. |
| 7 | Root `CLAUDE.md` still describes NCAAB live cohorts and a $250 loss stop (`docs/AGENTS.md` also lags) | Update that paragraph to match section 1. | Instructions disagree with the running state; instruction files change only on your word. |
| 8 | Turn on same-key retry of ambiguous order POSTs | Leave off until a real fallback shows the exchange honours `Idempotency-Key`. | A wrong guess is a double order. |
| 9 | Stop tracking `data/calibration/` (or pin hashes) | Stop tracking. | The tree is permanently dirty, and served calibrators are untracked or modified files, so a git checkout can change what is served. |
| 10 | Move old ledger snapshots and backups (at least 8.9 GB under the runtime `ledgers/`) off E:; later, archive retired rows out of `ledgers.db` (2.2 GB) | Move the snapshots now. | Space and read times. Nothing was deleted. Manual `ledgers.pre-*` snapshots also use up nightly backup retention slots. |
| 11 | NCAAB total v6 leans over by about 2 points; read the v6.1 forward test (2027-01-14 at the earliest) | Read it once when due. | v6.1 mostly removes overconfidence; nothing is registered. |
| 12 | NCAAB: v7m calibrator, `ncaab-moneyline-v7m` `serving_status` label, same-slate direction cap, 12 live closes recorded before the fill | Keep the calibrator; fix the label; leave the closes. | Detail in the 11-26 audit entry in `docs/DEBUG.md`. |
| 13 | NCAAB player availability (confirmed small accuracy gain): walk-forward ablation toward promotion | Optional; worth one ablation before March. | Margin RMSE 11.276 against 11.286 for v7. |
| 14 | NCAAF champion: `cfb-structural-v7.2` (the only servable form of v7.1) against v5.2 | Your call, on all three markets together. Compared 12-04 on identical games (4A, NCAAF-3): better on margin and winner chance, total not better and worse on FBS-vs-FCS. | Margin MAE -0.73, about 61% of it from FBS-vs-FCS games; not separated from the research ridge; its preseason inputs are current-revised. It has no registry entry. Not promoted without you. |
| 15 | Register a free CollegeFootballData key (`CFBD_API_KEY` in `.env`) | Yes if NCAAF work continues. | Returning production and history. An 11-27 report says a key may already be there (not checked; secret files are not read). |
| 16 | History corrections: 21 ledger rows priced off 5 collided quote records, 8 line-move duplicate pairs, 64 test rows in the runtime buyer cycle history | Remove the test rows by their exact signature; leave the ledger rows. | Governed edits only. |
| 17 | One full test-suite run, needed before adding an automatic no-network guard to the tests | Allow one. | Some tests reached the live exchange until today. |
| 18 | `watchdog.py` is not wired to anything | Delete. | Health alerts run elsewhere. |
| 19 | The unused `combo-international` extra is still in `pyproject.toml` and `uv.lock` | Remove at the next lock refresh. | Its adapter is gone. |
| 20 | Paid data (for example a multi-book odds feed) | Not now. | No accuracy gain shown that needs it. |
| 22 | NCAAB spread v7 against the research ridge, 11-28 to 12-07: approve the one read | Yes. | Registered and built 12-04 (`docs/research/ncaab_spread_v7_clean_reread_261204.md`); one command on or after 12-08. Without your yes it is never run. |
| 23 | NBA moneyline priced from the spread line: approve a season-long forward replay test (scorer built; draft `outputs/nba/ml_line_fwd/PREREG_DRAFT.md`) | Yes, soon; do not switch now. Its section 13 lists 20 choices to confirm; section 11 says how approval is recorded. | History favours the line clearly; the only live-captured window (86 games) does not. Only games after approval count (from 12-05 at the earliest). |
| 24 | Run `scripts/nba_research/capture_health.py` from the scheduled health check | Yes. | The NBA injury capture can stop with every run green; today the check is manual. |
| 25 | NCAAB moneyline formula: home is priced as P(margin > 0.5) and away as the rest, so the away side gets the whole tie band (`models/ncaab_spread_v6.py`, about line 632) | Fix as a new versioned rule after the spread read, with its own forward registration and a calibrator refit. | An even neutral-site game prices about 48.1-48.3% home before calibration. The symmetric rule gained 0.0010 log loss on 2022-23 to 2024-25 (found after the read, so post hoc) and nothing measurable on 2025-26 (-0.00003 [-0.0011, +0.0010]). |
| 26 | NCAAF spread picks: the stated cover chance carries no measurable information (4A, NCAAF-5) | Before week 0 of 2027, record a calibrated figure beside each pick as for NCAAB; leave decisions and margins as they are. | Saying 50% scores as well as anything fitted; the margin forecast is the thing to improve. |
| 27 | NBA forward logger marks upcoming playoff games as regular season (`nba_v10_forward.py`, `_player_record` and `_tc2_for_game`) | Fix before 04-13: carry ESPN's season slug through the pre-tip record, without adding any new no-call path. | Playoff totals are logged about 9 points high. The injury test's margin verdict is unaffected, so it needs no amendment for this. |
| 28 | NCAAB joint ridge rating: register a forward test for the rest of this season (draft in `outputs/ncaab/candidates_261204/`) | Decide by about 12-31. If yes, the draft's open points are closed and the scorer written first; also say how it relates to the sealed 2026-27 check. | The only NCAAB candidate with a clear margin gain on past seasons; power falls the later it starts. |
| 29 | NCAAF starting-quarterback capture before 2027 (4A, NCAAF-8) | My judgement: hold, and revisit if the transfer to a pregame-knowable gain can be measured cheaply. | The leaky ceiling passes its bar on margin (totals fail); whether a gain of 0.10 can be reached with what is knowable before kickoff is not established either way. |
| 30 | NCAAF 2027 accuracy gate (draft `outputs/ncaaf/champions_261204/DRAFT_GATE_2027.md`) | Decide before week 0: whether to register it, A7 approval, whether the FBS-vs-FCS total bias vetoes or is only reported, and what happens to the old v7 gate (A8, which has no scorer). | The old gate cannot be read; the new one has five prerequisites and a short list still to settle. |
| 31 | When the NCAAB all-games store (NCAAB-1) may be scored | My judgement: from 12-21, after the W3 read, allow margin error, winners, moneyline Brier and cover Brier on games from 12-08, not split by tip time, logged as a partial look at A3; totals figures not before the v6.1 read (01-14 or later). Write that into `docs/research/sealed_tests.md` before the first figure. | The store's games are in the waiting NCAAB tests, so without a rule no figure may be printed from it. Cover and over chances exist only for Polymarket-listed games at forecast-time lines; the past figures were all games at closing lines, and which total they used has to be confirmed before totals are paired. |
| 32 | NCAAB home and away: **fixed 12-05** (operator "yes fix"; `7cc5c3da`; `docs/DEBUG.md`) | Nothing to decide now. Still open and not looked into: 10 neutral games from 11-07 to 11-11 were served as home games, cause not established (possible lead, unchecked: ESPN changed this game's site flag on game day, `docs/DEBUG.md` 12-05). | A non-neutral game ESPN has the other way round now gets no pick (`NO_CALL_HOME_AWAY_CONFLICT`). It declines; it does not decide which source is right. |

## 3. Waiting on a date or on data (do not read early)

Every forward test, with its read rule and what would contaminate it: `docs/research/sealed_tests.md`.
It also lists the NBA log-odds moneyline test frozen on 12-03 and gaps in several rows below.

| What | When / trigger | How |
|---|---|---|
| NCAAB spread v7 re-read (11-28 to 12-07) | on or after 12-08, once, needs your yes (row 22) | `scripts/ncaab_research/focus_261127/spread_reread.py` |
| NCAAB W3 read | about 12-20 (700+ games) | `scripts/ncaab_research/challenger_261127/challenger.py`: `w3-coverage`, then `read --window W3 --allow-2027-history --allow-2027-outcomes`; choices in `W3_READ_NOTES_261204.md` |
| NBA second forward read | not coming: the 200 settled v9 games will not arrive (16 games have v9 rows after 11-26, none created after 11-28) | `outputs/nba/nba_forward_261127.md` |
| NCAAB spread v7 afternoon cut | 150 afternoon picks, else from 03-01, once | `scripts/ncaab_research/spread_v7_afternoon/afternoon.py` (counts), then `read --allow-outcomes`; registration `docs/research/ncaab_spread_v7_afternoon_test.md` |
| NCAAB total v6.1 forward read | 2027-01-14 at the earliest, 1,263 paired games, once | `scripts/ncaab_research/total_v6_1/forward_read.py` (counts), then `read --allow-forward-outcomes`; rule in `outputs/ncaab/total_v6_1_challenger/REPORT.md` |
| NBA injury side test | 850 games (mid-April to 05-01), once; counts only before | `scripts/nba_research/injury_side/report.py`, spec `outputs/nba/v10_injury_side/PREREG.md` |
| NBA moneyline shadows v11 and top band against v5 (study rule 8.5) | 400 settled games after 11-28 and the log-odds test read, once | `scripts/nba_research/ml_rule85/report.py`; its questions are in `outputs/nba/ml_rule85/SCORER_NOTE.md` |
| Sealed 2026-27 NBA check | 2027-04-15 | pre-registration in `outputs/nba/` |
| NCAAF lopsided / FBS-vs-FCS tilt | 704 qualifying games (about 2030) | `python scripts/cfb_lopsided_prereg.py evaluate` |
| MLB offseason rebuild and hourly weather, judged on result accuracy | before April 2027 | `docs/MLB_OFFSEASON_ROADMAP_2027.md` |
| NCAAF v7 pre-registered 2027 gate; availability and red-zone features | 2027 season | `docs/DEBUG.md` 2026-11-21 |
| Total (`tsc-`) position key on the exchange | first stored live total position snapshot | dedup handles the full slug meanwhile |
| Manual spread sync grades every `asc-` spread as home | one real away-side synced payload | |

## 4. Engineering still open

Money and safety paths:
- Netted (offset) exit: derived profit leaves the entry fee in. No such row is in the live ledger yet;
  confirm what basis the exchange's realized profit uses before changing it. Also: a plain push records 0
  while keeping the fee; a partial hand sale is later graded on full shares; sale detection matches by slug
  with no entry-time filter; a settle pass without an account snapshot can book a sold row as held.
- Read-only matcher for `ORDER_STATE_SUBMIT_UNKNOWN` rows against exchange positions, then a governed
  resolve command.
- Honour `Retry-After` on account reads (429s are now logged with it); the outer cash check does not retry.
- The paper worker's settle of the live book can hold the live lock for over 20 minutes.
- Some pre-tip live passes spend 20-118 s in the live phase (10 of 535 on 12-03/04), each while the paper
  worker or the daily ran. Add per-step times to the pass result before naming a cause (`docs/DEBUG.md` 12-04).

Data and pricing:
- The dashboard edge scanner (`/api/polymarket/scan`; its tab is disabled) reads `data/odds` in the
  checkout, which stopped growing on 11-04, so it scans nothing. Before pointing it at the runtime root: a
  lone logged pick with the same two mascots can still belong to another college game (match school names),
  and the scan reads only the last date folder per sport, which under the runtime root is a future date.
  Deleting the scanner is the other option. The daily step already scans the runtime root and can record to
  the paper edge ledger under the scanner gate alone, so these wrong matches are not dormant; two games with
  the same pairing within 6 hours also count as one (newest pick wins, not nearest start).
- Other readers still on the checkout's `data/odds`: `validate-models`,
  `/api/polymarket/rehearsal` (no dashboard caller found; it runs the scanner, so it waits on the item above).
  `auto_executor` reads `polymarket_picks.xlsx` under the runtime root, where it is never written (no effect
  expected from how its keys are built; not checked against rows).
- NFL has no pre-kickoff capture for open ledger rows and is not in `CLOSE_AFTER_DECISION_SPORTS`, so a
  decision-time quote can be recorded as its close.
- `learned_forward.match_executable_quote`: a newer `timestamp_valid: false` row can shadow a good pregame
  quote. Looked at 12-03 and left as is: such a row was observed after the exchange's start, so falling back
  to an older quote could price a game already under way. Consumers already refuse invalid rows. Before MLB:
  the NRFI selector must drop such rows.
- Pinned-slug resolution for writers that record `market_slug=` without `token_side=` (NBA v10, NCAAF
  v5.1), including `dashboard/backtests._resolve_pick_quote`.
- NBA v10: spread rows carry no underlying artifact hash; upcoming games are treated as regular season
  (fix before April, row 27); 99 rows dated 04-13 to 06-14-2026 (UTC) in `nba_games_all.jsonl`, 91 of them
  play-in or playoff games, carry no `season_type` or `status`, and those games have no player boxes
  (checked 12-04).
- `config/model.yaml` NBA `spread_production_artifact` / `total_production_artifact` still name the v9
  files. Checked 12-04: no code reads those two keys; drop them at the next config edit.
- NCAAB player boxes: ESPN sometimes returns an empty summary that is stored as a final box and, by the
  first-seen contract, never captured again (4 of 1,808 through 12-03). The research history loader
  (`forward_261127/forward.py::event_from_player_box`) reads it as a 0-0 game; in a dry run it moved 6
  of 244 research spread projections, by up to 0.23 points. Only the 12-08 re-read scorer leaves them
  out; other research that loads 2026-27 history does not. Checked 12-04 about 11:00 ET (yes/no flags only):
  ESPN now lists player stats for all four. Three (events `401917547` 11-26, `401920737` and `401929289`
  11-27) also have team stats there and could likely be recaptured by moving the empty file aside and
  backfilling the date; that changes first-seen evidence and was not done or parsed. The fourth
  (`401928625`, 11-30) has a second fault: its summary still has no team stats, so the team box fails with
  `ncaab_home_possession_components_missing`, and the game has no local final and is missing from both
  teams' box history. Open: recapture a summary that was empty, and decide what a team box does without team
  stats.
- Calibration: a fit with no defined slope still passes the acceptance check outside the NCAAB spread
  fallback (`docs/DEBUG.md` 12-03).
- NBA ML research: the total head sits on a stale league baseline; drop the three World-vs-USA
  exhibitions from training; availability needs a replayable point-in-time source.
- Account reads: `_paginate` treats a page with no `eof` flag as the last (money path, needs a yes).
- Quote capture, empty run (07:00 ET 12-03: 467 events, nothing captured, cause unconfirmed): since 12-04
  a slate that lists games with no usable market reports `status: error` with the markets dropped by
  reason, and bare leagues are logged. Open: the cause, at its next occurrence. The daily run is not
  failed by it.
- Player-box rows marked final with empty scores were read as 0-0 by a research script on 11-27; no
  settled ledger row for NBA, NCAAB, NFL, NCAAF or WNBA is graded at 0-0 (checked on the 12-03 backup).
- NCAAF: refresh the `calibration` block of `cfb-structural-v4`; a denser college QB availability source.

Quality and platform:
- Accuracy check of the serving champions: `python scripts/accuracy_scorecard.py --ledgers-db <restored backup> --shrink`
  (read-only; `scripts/restore_backup.py` unpacks a nightly backup, tested 12-03; the 12-04 `runs`,
  `production` and `ledgers` backups restored and passed the integrity check).
- mypy is not enforced on the package; add a gate once the live-module errors are cleared.
- `PickLedger.settle`/`void`/`update_closing` read a whole tier and sport per pick. Retired rows are now
  filtered in the query (`461fbc40`, 12-04, its own test and review): on a restored backup Flat NCAAB went
  from 1.83 to 0.57 s per read, NCAAF 1.65 to 0.14, NBA 1.03 to 0.07. Reading by pick id is still open; it
  is the settlement path, so change it with its own tests and review.
- Daily runs sometimes reach the 60-minute limit. Stack dumps now land in the daily log; per-phase timers
  in the settle row loop are not built. Daily logs stay in `data/logs/` and `httpx` request lines are most
  of them. None hit it from 12-03 06:00Z to 12-04 06:00Z (11 runs, 10-30 min).
- `production_evidence` still parses every xlsx ledger export (about 16 s unloaded for 27,000 rows
  on 12-03; 43 s and 1 GB traced earlier); the warmed
  `flat-picks` dashboard entry lacks the quote and order fields; re-sample dashboard memory growth.
- Small: `scripts/dedup_ncaaf_settled_picks.py` updates rows without a ledger event; NCAAB frozen-fit
  files differ by line ending from their pinned hash; `BestPicks.py` (outside the repo) names its temp file
  by process id only. A tennis row whose settlement raises is listed in `failures` and skips the resolution
  fallback (tennis is switched off).
- Four artifacts that do not verify their hash are known and left alone (`nba-moneyline-v8`,
  `nba-spread-margin-v8`, `nba-total-margin-v8`, `tennis-games-markov-v3`;
  `tests/test_artifact_hash_verification.py`).

Switched-off sports (esports overhaul evidence gaps, hockey, tennis and others) have no open work here;
see `docs/ESPORTS_OVERHAUL_2026-10.md` and root `CLAUDE.md` before re-enabling.

## 4A. Accuracy plan: NBA, NCAAB, NCAAF (added 2026-12-04)

Added at the operator's request. Nothing here is approved to serve; most items were studied on 12-04 (status
in each row, results under each sport, decisions in section 2). Each item is research that ends
in a recommendation; a change to what serves, to what the daily job records, or to a running test needs the
operator's yes. Success means more accurate against results than the serving champion on the same games.
Effort figures are estimates. "BR" marks ideas already written up in
`docs/research/roadmap_brainstorm_261203.md`.

**Where each model stands** (settled Flat picks since 08-01, `outputs/accuracy_scorecard/261203.md`; bias is
predicted minus actual):

| Model | Games | Right (stated) | Error |
|---|---|---|---|
| NBA moneyline v5 | 144 | 61.1% (68.8%) | Brier 0.237 |
| NBA spread, total (anchor-v10, the market anchor) | 85 | 61.2% (51.1%), 58.8% (51.1%) | margin MAE 9.80; total MAE 14.54, bias +3.86 |
| NCAAB moneyline v7m (logged picks only) | 110 | 52.7% (66.6%) | margin MAE 10.11 |
| NCAAB spread v7 (logged picks only) | 523 | 48.9% (57.3%) | margin MAE 9.75 |
| NCAAB total v6 (logged picks only) | 640 | 51.8% (56.3%) | total MAE 12.96, bias +1.06 |
| NCAAF v5.2 | 66 (4 days) | winner 69.7% (70.0%) | margin MAE 11.67, bias -2.57; total MAE 11.61 |

**Still to do:** NCAAB-1 coverage check and its all-games report; NCAAB-4 after the 12-06/07 spread read;
NCAAF-1 by February (needs row 15); NCAAF-2 before week 0 (your call). The decisions the studies raised are
rows 22 to 30.

### NBA

| Item | What and why | Success test | Effort, timing |
|---|---|---|---|
| NBA-1 | **Built 12-04**: `python scripts/nba_research/capture_health.py` (counts only; exit 1 means look). Checks a usable pre-tip record per listed game, injury report age, overdue finals, bad scoreboard files. Run every day or two until it is scheduled (row 24). | A gap is seen within two days; no outcome is printed. | done; scheduling open |
| NBA-2 | **Studied 12-04** (result below). Moneyline priced from the anchor line (BR N2). | Forward replay test (row 23). | study done; decision open |
| NBA-3 | **Studied 12-04, nothing supported** (result below). Spread and total distribution (BR N3, N4): width by season phase, total level, postseason, shape. | Revisit playoff margin width with NBA-4. | done |
| NBA-4 | **Studied 12-04, nothing supported** (result below). Open: the forward logger treats upcoming games as regular season (row 27). | Logger fix before 04-13. | study done; decision open |
| NBA-5 | **Studied 12-04, not established** (result below; exploratory, holdout reused). Injury availability in the moneyline. | None until fresh games exist; no `ELO_CONFIG["nba"]` change before the log-odds read. | done |
| NBA-6 | **Built 12-04**: `python scripts/nba_research/ml_rule85/report.py` (counts and parity) and `... read` (once) for the v11 and top-band shadows. Choices and seven open questions: `outputs/nba/ml_rule85/SCORER_NOTE.md`. | Read at 400 games and only after the log-odds test is read. | done; questions open |

**NBA-2 result** (`scripts/nba_research/ml_line_261204/`, `outputs/nba/ml_line_261204/`; research only,
latest game scored 12-02). `P(home wins) = Phi(anchor line / 12.48)` against v5 on identical games;
negative Brier difference favours the line, 95% intervals by game date.

| Games | Line used | Winners line / v5 | Brier line / v5 | Brier difference |
|---|---|---|---|---|
| 2,643, 2021-22 and 2022-23 | stamped at least 60 min before tip | 67.0% / 63.3% | 0.2139 / 0.2274 | -0.0135 [-0.0175, -0.0094] |
| 1,548, 2025-10-21 to 11-19-2026 | ESPN open (no time stamp) | 68.2% / 67.1% | 0.2006 / 0.2090 | -0.0084 [-0.0130, -0.0039] |
| 86, 11-21 to 12-02 | live captures | 54.7% / 60.5% | 0.2510 / 0.2461 | +0.0049 [-0.0109, +0.0212] |

Adding v5 to the line showed no further gain on 2021-23. No window is blind. No stamped line exists from
2023-24 to 11-20-2026. Review notes: the 2016-18 training seasons are incomplete (Elo warm-up); the
combination test also refits the line's weight, so it does not isolate v5; the recent window ends 11-19
(9 games of 11-20 are in no window); the ESPN open's time cannot be checked.

Forward test, built 12-04 and **not registered** (row 23; `scripts/nba_research/ml_line_fwd/report.py`,
counts by default; spec `outputs/nba/ml_line_fwd/PREREG_DRAFT.md`; reviewed): candidate frozen as
`Phi(m / 12.475780760081138)` with `m` the anchor mean of the latest ESPN consensus spread 60 to 150 minutes
before tip; reference v5's final pre-tip Flat row (replay where unusable, counted apart); 2026-27
regular-season games after approval; one read on or after 2027-05-02, after the log-odds and injury tests;
at least 600 games on 80 dates with 90% captured, else insufficient; pass only if both Brier and log-loss
differences have 95% intervals below zero. A dry count over 11-21 to 12-03 found a capture for 89 of 90
games.

**NBA-3 result** (`scripts/nba_research/dist_261204/`, `outputs/nba/dist_261204/` with `NOTE.md`; research
only, reviewed). Closing lines and results 2007-08 to 2025-26; walk-forward development 2012-13 to 2024-25
(about 16,790 games), 2025-26 read once (1,322). Log loss against a normal on the line whose width is refit
on the three previous seasons; negative is better; 95% intervals by date.
- Nothing met the pinned rule. Season-to-date, phase and total-line widths: no gain (phase width slightly
  worse on margin). Season-to-date total level: no gain.
- Student-t and empirical shapes: about -0.003 on margin in development, not confirmed on 2025-26
  (Student-t -0.0033 [-0.0080, +0.0012]); mixed on totals.
- The served width (13.79 margin, 17.62 total) against the refit width on the 1,228 games from 2025-11-03:
  -0.0022 [-0.0055, +0.0011] margin, +0.0005 [-0.0005, +0.0015] total. Central 50% / 80% coverage on the
  same games 51.7% / 79.8% and 48.3% / 79.4%. No change indicated.
- The November-to-February widening does not recur in earlier seasons (late against early season margin
  RMSE 0.998 [0.97, 1.03] in development). 2025-26 shows it on point estimates only (late against early
  1.08 [0.96, 1.22], February against November 1.19 [0.98, 1.40]; both intervals include 1).
- Playoff margins are wider (season-standardised ratio 1.09 [1.04, 1.14] in development, 1.15
  [0.96, 1.34] in 2025-26); an adjustment helped in development only. Totals show no playoff widening.
- Removing the impossible tie from the margin distribution improves log loss on both windows but not
  development CRPS; mostly mechanical.
- Seen before the pin and unused, both 2026-27 results: one pick row dated 11-09-2026 with its result, and
  an 82-game accuracy block from the 11-27 daily folder.

**NBA-4 and NBA-5 results** (`scripts/nba_research/playoffs_261204/`, `outputs/nba/playoffs_261204/` with
`NOTE.md`; research only, seasons through 2025-26, all windows seen before, reviewed). Postseason means play-in
plus playoffs.
- v5 formula rebuilt over 2018-19 to 2025-26: winners 58.8% against 64.6% regular season, Brier 0.2352 against
  0.2191 (+0.016 [+0.007, +0.025]), mainly because it is less sure. As served in 2025-26 alone the difference
  is not established (+0.022 [-0.006, +0.052], 91 games).
- Closing-line margin MAE 11.38 against 10.35 and width ratio 1.09 [1.03, 1.15]; on lines stamped 60 minutes
  before tip (2019-2023) only 10.72 against 10.19 and 1.03 [0.96, 1.10]. Totals show no widening.
- No candidate (v5 slope, line winner chance, wider line chance) met its rule.
- Availability added to the log-odds Elo, held window 02-23 to 04-12 (374 games): Brier -0.0048
  [-0.0097, +0.0003], log loss -0.0131 [-0.0253, -0.0005]; validation (848) Brier -0.0027 [-0.0065, +0.0011].
  No postseason game is covered.
- April: the forward logger passes "regular-season" for upcoming games, so logged playoff totals sit about 9
  points above what the player model intends. Margins and the injury-test verdict are unaffected.

Longer term: a decision-time minutes projection, for 2027-28. Tried without gain: Platt scaling, rest and
travel, a margin rating on the moneyline, trained ridge or XGBoost margin and total models (0.45 and 0.55
points more error than the anchor, 3,989 games), line plus availability for margin, shooting, shot profile,
pace, weekly refit.

### NCAAB

| Item | What and why | Success test | Effort, timing |
|---|---|---|---|
| NCAAB-1 | **Storing since 12-04 evening** (approved that day; `ncaab_all_games.py`, last step of the daily run). Every not-yet-started Division I board game, with a Polymarket line only where the forecast priced that pairing. Total rows covered 609 of 1,188 D1 games through 11-27. Earlier games are not backfilled. | At least 98% coverage (`scripts/ncaab_all_games_coverage.py`, check after a week); all metrics on all games. | The all-games accuracy report is not built: its games are in the waiting NCAAB tests (`docs/research/sealed_tests.md`) |
| NCAAB-2 | **Built 12-04** (reviewed, pass with notes): counts and read-once commands for the afternoon cut, W3 and v6.1, with a shared one-read marker; the focus daily report withholds the W3 total accuracy and the spread re-read window until those reads are logged. | Each test can be read once. Choices the registrations did not cover: the notes file beside each scorer. | done; choices open |
| NCAAB-3 | **Re-judged 12-04** (result below): returning production and the joint ridge hold up on past seasons, availability partly. Forward test for the ridge drafted, not registered. | Row 28. | study done; decision open |
| NCAAB-4 | Honest spread probability. A walk-forward rescale moves Brier 0.261 to 0.251 (351 picks) with a latest slope of 0.00: the stated cover chance carries little information, so the real gain needs better margins. Since 12-04 a calibrated figure is recorded beside each pick; decisions still use the raw one. | Brier, log loss, calibration. | nothing before the 12-06/07 spread read |
| NCAAB-5 | **Studied 12-04, not supported** (result below). Adaptive total level (extends row 11). | Wait for the 01-14 v6.1 read. | done |
| NCAAB-6 | **Studied 12-04, no support for a fitted map** (result below). | None. See row 25. | done |
| NCAAB-7 | **Studied 12-04, nothing supported** (result below): early season and mismatches. No preseason roster snapshot is held, so openers have no point-in-time roster input. | None; capturing preseason rosters would be the new input. | done |

**NCAAB-5 and NCAAB-6 results** (`scripts/ncaab_research/level_ml_261204/`, `outputs/ncaab/level_ml_261204/`;
prior seasons only, 2025-26 read once, all windows seen before, so exploratory).
- Trailing total correction (28-day, shrunk), 2025-26, 5,749 lined games: MAE 13.590 against 13.606 for v6
  (-0.016 [-0.039, +0.008]) and 13.558 for the walk-forward v6.1 level (+0.032 [+0.001, +0.065]). It also
  trailed a fixed shift (+0.027 [+0.010, +0.047]); that reference is v6.1's all-rows level, non-D1 games
  included, about 0.7 points smaller than a D1-only one, so it does not show that adapting is worse than a
  static level on the same games.
- v7m raw moneyline against a Platt map, 2025-26, 5,752 games: log loss difference +0.00001
  [-0.0013, +0.0013]. The raw figure is the model's own; serving adds the live calibrator.

**NCAAB-3 result** (`scripts/ncaab_research/candidates_261204/`, `outputs/ncaab/candidates_261204/`;
research only, prior seasons, every window seen before, so provisional; reviewed). Candidate minus the v7
engine, 95% intervals by date; negative is better.

| Candidate, games | Margin MAE | Margin RMSE | Winner log loss |
|---|---|---|---|
| Returning production, 2023-26, 22,963 | -0.016 [-0.025, -0.006] | -0.025 [-0.036, -0.015] | -0.0015 [-0.0021, -0.0009] |
| Availability (row 13), 2023-26, 22,963 | -0.010 [-0.018, -0.002] | -0.017 [-0.025, -0.009] | -0.0010 [-0.0015, -0.0004] |
| Joint ridge, 02-09-2025 to end of 2025-26, 7,412 | -0.067 [-0.100, -0.031] | -0.101 [-0.135, -0.064] | -0.0042 [-0.0069, -0.0016] |

- Returning production helps only in games with under 10 played, and its coefficients are leave-one-season-out
  (2025-26 alone, which uses earlier seasons only, is also below zero).
- Availability fails its confirmation window (2018-20 and 2022; 2022 goes the wrong way).
- The ridge rests on essentially one season (Feb-Apr 2025 alone spans zero); its winner rate is not
  distinguishable.
- Forward draft for the ridge (`DRAFT_PREREG_J1.md`): one read on or after 2027-04-15, at least 3,500 games;
  power about 0.71 on the primary at 75% of the past effect. Its scorer and 2026-27 builders are not written,
  and its last section lists what must be closed before registering.

**NCAAB-7 result** (`scripts/ncaab_research/early_261204/`, `outputs/ncaab/early_261204/` with `NOTE.md`;
research only, development 2017-18 to 2024-25, 2025-26 read once, windows seen before; reviewed).
- A margin stretch by games played, one also by predicted size, stronger carry-over and a continuity-scaled
  carry-over: none met the rule. Carry-over kept choosing v7's own settings (tested at its two lowest game
  weights only).
- The compression at large lines is mostly relative to the line: grouped by its own margin, v7's bias is
  within 0.2 in development, though +1.2 at margins of 20 or more in 2025-26 (449 games).

Tried without gain: rest, density, travel, altitude, team home court, polls, ESPN predictor, same-game
starters, line movement, in-season refit, four factors, shot profile, bench, form, a boosted joint model,
rating-method variants (about 0.01 margin MAE at most), a fixed total shift, a segment total correction.

### NCAAF

Only championship weekend and the bowls remain, so a forward read now would be underpowered; most of this
targets 2027.

| Item | What and why | Success test | Effort, timing |
|---|---|---|---|
| NCAAF-1 | Capture preseason and FCS inputs as published, with dates. Margin MAE 14.61 under 3 games of history against 13.29 later (replay of the serving engine); FBS-vs-FCS margin MAE 16.3 with a 10-point one-way miss (123 games). Missed weeks cannot be rebuilt. | Margin error early season and FBS-vs-FCS in 2027. | hours; needs row 15; running by February |
| NCAAF-2 | A forecast that takes the line as an input (v6.2 shadow exists; NBA anchor precedent). On 2026 games the closing line alone had margin and total MAE 11.87 and 12.25 (747 games), the serving-engine replay 13.74 and 12.91 (764); earlier lines will do less well than closing ones. | Margin and total MAE, bias, winner on decision-time lines against v5.2. | 1-2 days; your call; pin before week 0 |
| NCAAF-3 | **Compared 12-04** (result below); a new 2027 gate is drafted, not registered. | Rows 14 and 30. | study done; decisions open |
| NCAAF-4 | **Studied 12-04** (result below): stacking the models helped; weighting by games played did not. | A clean test only in 2027. | done |
| NCAAF-5 | **Studied 12-04** (result below): no fitted rescaling kept measurable information in the stated spread cover chance. | See row 26. | study done; decision open |
| NCAAF-6 | **Studied 12-04** (result below): served margins are only mildly compressed; no stretch supported; v7.1's 2026 weeks 1-4 error was not unusual. | None. | done |
| NCAAF-7 | **Studied 12-04, not supported (inconclusive)** (result below): pace by points-per-drive total term. Nothing registered. | None. | done |
| NCAAF-8 | **Studied 12-04** (result below): on a leaky ceiling and the pinned rule, the actual starting quarterback is worth considering for margin; quarterback totals and observed weather not worth building. | Row 29. | study done; decision open |

**NCAAF-3 and NCAAF-4 results** (`scripts/ncaaf_research/champions_261204/`,
`outputs/ncaaf/champions_261204/` with `NOTE.md`; research only, 1,685 identical games of 2025 and 2026 before
11-15, every window read before; reviewed).

| Model | Margin MAE | Total MAE | Winners | Brier |
|---|---|---|---|---|
| v5.2 (serving, engine replay) | 13.29 | 12.88 | 74.6% | 0.1679 |
| v5.1 | 13.15 | 12.90 | 74.5% | 0.1688 |
| v7.1 (and v7.2 on these measures) | 12.56 | 12.87 | 75.6% | 0.1593 |
| research ridge | 12.69 | 12.95 | 75.2% | 0.1599 |

- Margin against v5.2: v7.1 -0.73 [-1.08, -0.41], ridge -0.61 [-0.91, -0.31]; v7.1 against the ridge -0.12
  [-0.36, +0.11]. FBS against FBS the v7.1 gain is -0.33, and -0.21 [-0.60, +0.25] in 2026.
- FBS-vs-FCS totals are worse under v7.1 (+0.91 MAE, bias -5.3 against -1.7).
- A stack of the models: -0.15 [-0.26, -0.05] against v7.1 with one weight set; weights by games played added
  nothing.
- Draft 2027 gate (`DRAFT_GATE_2027.md`): one three-market decision. It has registration prerequisites,
  including how it sits with sealed tests A7 and A8, and would be expected to fail on its FBS-vs-FCS total-bias
  condition if that is made a veto.

**NCAAF-5 and NCAAF-6 results** (`scripts/ncaaf_research/spread_261204/`, `outputs/ncaaf/spread_261204/`;
research only, every window read before, so exploratory; reviewed, pass with notes). Figures are the stored
replay of the serving engine, which widens the spread from the raw projection; the served model widens from
the line (the study's rescale toward that gives cover Brier 0.268 and 0.279).
- Cover chance at the closing line, 2023-25 (2,686 games) and 2026 (737): replay Brier 0.2698 and 0.2830
  against 0.2500 for either cover-fitted rescaling. Both rescalings collapse to a constant 50% (one hit its
  search bound), so this is not a fix that restores information; applied to the winner chance either would
  move moneyline Brier from 0.170 to about 0.250. A width fitted on margin errors does not help (the stated
  margin spread is about right, multiplier 0.97-1.01). Calibration slope of the stated cover chance 0.002 and
  -0.14.
- The 1.3-1.5 slope is the raw projection; served margins (after the stretch) are 1.07 and 1.16. No stretch
  was supported under the pinned rule; a separate FBS-FCS fit came close (margin MAE -0.055, adjusted interval
  reaching +0.007; the gain was in FCS games).
- v7.1 weeks 1-4 of 2026 (331 games): margin MAE 13.25 against 13.13 for 2017-25, inside the prior range.
  Prediction spread was unusually wide and the home bias is inconclusive. Its preseason inputs are
  current-revised.

**NCAAF-7 and NCAAF-8 results** (`scripts/ncaaf_research/total_261204/`, `outputs/ncaaf/total_261204/` with
`NOTE.md`; research only, no 2026-season game used, all windows seen before; reviewed). Gains are error
reductions.
- Total term on v7.1, 09-2024 to 01-2026 (1,691 games): total MAE 12.778 against 12.807 for v7.1 (gain 0.029
  [-0.012, 0.074]) and 12.927 for the v5.2 replay (gain 0.149 [-0.017, 0.315]). Its over probability is better
  than v7.1 only within noise and worse than v5.2 and a constant 50%. All of the net gain is in FCS-involved
  games (a holdout breakdown the pin never lets select, not corrected for multiple looks). The item rested on
  a first 2026 read through 11-21 (gain 0.115 [0.040, 0.186], 764 games; cited, not recomputed).
- Ceiling with the actual starting quarterback (taken as the game's most-attempts passer, so it absorbs
  in-game injuries and benchings; leaks by design), 2023-25: margin MAE gain 0.145 [0.077, 0.217] on v7.1,
  0.178 on v5.2. Using only the first passer, on the 2,338 games where both exist, 0.057 [0.007, 0.109]
  remains against 0.136 (exploratory), so a gain of 0.10 knowable before the game is neither shown nor
  excluded. Totals: nothing.
- Observed weather: no worthwhile gain.

Tried without gain: weekly refit, week-calibrated margins, a 71-feature screen, lagged quarterback, coach,
rest, SP+ and polls (returning-production and portal group hurt), distribution shapes, key numbers,
half-life, caps, garbage-time filter, adaptive home field, an FCS rolling term, the v6.1 level tracker.

## 5. Closed

2026-12-05 (`docs/DEBUG.md` 12-05): a game kicking off during a refresh no longer loses its pregame picks; the 35
NCAAF rows lost on 11-27 were reopened and settled.

2026-12-05 (`docs/DEBUG.md` 12-05, "small guards"): a torn quote line, unreadable money in the paper quarantine,
non-finite dashboard numbers, a malformed tennis settlement and a silent markets socket are handled; the manual
`polymarket-snapshot` and `polymarket-clv --sport --date` commands use the runtime quote archive.

2026-12-04 (`docs/DEBUG.md` 12-04, "switch-ons"): former rows 0 and 21 are done. NCAAB spread calibration
switched on as a recorded figure only (operator choice B; decisions unchanged). NFL moneyline champion is now
`nfl-moneyline-line-lr-v5` (paper only).

2026-12-04 (`docs/DEBUG.md` 12-04): the WebSocket daily capture and the buyer's positions-only dedup read held
up through a game evening. Two things found on the way are listed in section 4.

2026-12-03 (traces in `docs/DEBUG.md`, "2026-12-03 autonomous run"): the daily job no longer waits on a
lock it does not need, keeps its logs and backfills missed finals; the run supervisor no longer loses or
mislabels runs when its database is locked; capture and buyer open-row reads use the open-contract index;
the NBA ML v6 paper trial is isolated from other books; unused code removed (sport adapter layer,
two-stage and stream stubs, Kalshi and international combo clients); stale tests re-pinned; four college
football challengers added to the model name catalog.

Earlier, but still listed as open until this revision: NCAAF groups 80/81 backfill, FCS-vs-FCS append and
pregame capture wiring (`171f158d`, `a029a071`, `c7c28386`); NCAAF pre-kickoff close, v7 core and 2027
gate (`55207786`, `86d1c38e`, `b623b8a1`); v7 champion path built as v7.2 (`72d33cd9`); the NCAAB
replay-versus-served gap, a code change (`9db6bec8`); edge-scanner cross-date fallback (`00ab319e`);
recapture of unfinished capture files and the dashboard quote cache (`f207373b`, `f0d6ddf8`); the daily job
no longer runs a second buyer cycle (`080be3667`); hand-sold bets keep their profit and are graded from the
market (`1e78f705`); buyer cleanup and removals (`3767c9ff`); the first live fallback read-back
(`order_readback`, 12-01).

## 6. Dropped: judged only against the market or on profit

Dropped under the 2026-11-28 objective. Reports stay in `outputs/` and scripts still run: decision-time
market tests for NCAAF and the closing-line primary of its 2027 gate; the MLB market-residual
"mispricing" framing; cross-exchange arbitrage; model-minus-market re-tests; paper cohort keep rules based
on closing-line movement; the maker fee poller and maker cohort proposal; daily-profit scoreboards and
profit tables; the NFL early-line log; NBA v10 forward clocks that score against prices.

## 7. Document map

- Status and release verdict: `docs/PROJECT_STATUS.md`
- Audit history and every bug trace: `docs/DEBUG.md`
- Rules: root `CLAUDE.md`, `docs/AGENTS.md`, `docs/ARCHITECTURE.md`, `docs/PROMOTION_POLICY.md`
- Open work in flight: `docs/handoffs/HANDOFF.md`
- MLB offseason: `docs/MLB_OFFSEASON_ROADMAP_2027.md`
