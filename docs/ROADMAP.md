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
| 14 | NCAAF `cfb-structural-v7.1`/`v7.2` as champion | Review on accuracy: v7.1 beat v5.2 on margin error by 0.82 points (provisional; its CFBD inputs are current-revised). | Not promoted without you. |
| 15 | Register a free CollegeFootballData key (`CFBD_API_KEY` in `.env`) | Yes if NCAAF work continues. | Returning production and history. An 11-27 report says a key may already be there (not checked; secret files are not read). |
| 16 | History corrections: 21 ledger rows priced off 5 collided quote records, 8 line-move duplicate pairs, 64 test rows in the runtime buyer cycle history | Remove the test rows by their exact signature; leave the ledger rows. | Governed edits only. |
| 17 | One full test-suite run, needed before adding an automatic no-network guard to the tests | Allow one. | Some tests reached the live exchange until today. |
| 18 | `watchdog.py` is not wired to anything | Delete. | Health alerts run elsewhere. |
| 19 | The unused `combo-international` extra is still in `pyproject.toml` and `uv.lock` | Remove at the next lock refresh. | Its adapter is gone. |
| 20 | Paid data (for example a multi-book odds feed) | Not now. | No accuracy gain shown that needs it. |

## 3. Waiting on a date or on data (do not read early)

Every forward test, with its read rule and what would contaminate it: `docs/research/sealed_tests.md`.
It also lists the NBA log-odds moneyline test frozen on 12-03 and gaps in several rows below.

| What | When / trigger | How |
|---|---|---|
| NCAAB spread v7 re-read; W3 read | about 12-06/07; about 12-20 (700+ games) | `scripts/ncaab_research/focus_261127/` |
| NBA second forward read | about 12-05, needs a new addendum | `outputs/nba/nba_forward_261127.md` |
| NCAAB spread v7 afternoon cut | pre-registered, forward only | `docs/research/ncaab_spread_v7_afternoon_test.md` |
| NCAAB total v6.1 forward read | 2027-01-14 at the earliest, 1,263 paired games, once | `outputs/ncaab/total_v6_1_challenger/REPORT.md` |
| NBA injury side test | 850 games (mid-April to 05-01), once; counts only before | `scripts/nba_research/injury_side/report.py`, spec `outputs/nba/v10_injury_side/PREREG.md` |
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
- Other readers still on the checkout's `data/odds`: `validate-models`, `polymarket-clv --sport --date`,
  `/api/polymarket/rehearsal` (no dashboard caller found); `polymarket-snapshot --sport` writes there.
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
  (fix before April); the 99 play-in and playoff rows of 04-13 to 06-14-2026 in
  `nba_games_all.jsonl` carry no `season_type` or `status` (checked 12-04; earlier text said they were missing).
- `config/model.yaml` still names the v9 NBA spread and total artifacts while `nba-anchor-v10` serves:
  check whether anything still reads them.
- Calibration: a fit with no defined slope still passes the acceptance check outside the NCAAB spread
  fallback (`docs/DEBUG.md` 12-03).
- NBA ML research: the total head sits on a stale league baseline; drop the three World-vs-USA
  exhibitions from training; availability needs a replayable point-in-time source.
- WebSocket reader: no warning when the socket returns nothing without a failure; `_paginate` treats a
  page with no `eof` flag as the last.
- Quote capture reports `ok` when events are found but no market survives parsing (07:00 ET 12-03: 467 events,
  nothing captured, cause unconfirmed). Report it as a failure and log why markets were dropped. Check
  whether it recurred at 07:00 ET on 12-04.
- Player-box rows marked final with empty scores were read as 0-0 by a research script on 11-27; no
  settled ledger row for NBA, NCAAB, NFL, NCAAF or WNBA is graded at 0-0 (checked on the 12-03 backup).
- NCAAF: refresh the `calibration` block of `cfb-structural-v4`; a denser college QB availability source.

Quality and platform:
- `tests/test_ncaab_v5.py::test_ncaab_v5_production_registry_and_champions` fails: it still expects a v5 or
  v6 NCAAB moneyline champion (v7m since 11-21).
- Accuracy check of the serving champions: `python scripts/accuracy_scorecard.py --ledgers-db <restored backup> --shrink`
  (read-only; `scripts/restore_backup.py` unpacks a nightly backup, tested 12-03).
- mypy is not enforced on the package; add a gate once the live-module errors are cleared.
- `PickLedger.settle`/`void`/`update_closing` read a whole tier and sport per pick; time it first.
- Daily runs sometimes reach the 60-minute limit. Stack dumps now land in the daily log; per-phase timers
  in the settle row loop are not built. Daily logs stay in `data/logs/` and `httpx` request lines are most
  of them. None hit it from 12-03 06:00Z to 12-04 06:00Z (11 runs, 10-30 min).
- `production_evidence` still parses every xlsx ledger export (about 16 s unloaded for 27,000 rows
  on 12-03; 43 s and 1 GB traced earlier); the warmed
  `flat-picks` dashboard entry lacks the quote and order fields; re-sample dashboard memory growth.
- Small: `_manual_position_rows` stops at a torn line (that import is off by default);
  `_get_quarantined_underperforming_models` raises on non-numeric ledger values (legacy paper pass only);
  tennis settle paths and dashboard `_number` unguarded; `scripts/dedup_ncaaf_settled_picks.py` updates
  rows without a ledger event; NCAAB frozen-fit files differ by line ending from their pinned hash;
  `BestPicks.py` (outside the repo) names its temp file by process id only.
- Four artifacts that do not verify their hash are known and left alone (`nba-moneyline-v8`,
  `nba-spread-margin-v8`, `nba-total-margin-v8`, `tennis-games-markov-v3`;
  `tests/test_artifact_hash_verification.py`).

Switched-off sports (esports overhaul evidence gaps, hockey, tennis and others) have no open work here;
see `docs/ESPORTS_OVERHAUL_2026-10.md` and root `CLAUDE.md` before re-enabling.

## 4A. Accuracy plan: NBA, NCAAB, NCAAF (added 2026-12-04)

Added at the operator's request. Nothing here is started or approved to serve. Each item is research that ends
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

**Suggested order:** NCAAB-2 and NBA-1 before 12-20 (so running tests are not lost or spent by accident);
NCAAB-1 before conference play; then NBA-2 and NCAAB-3; NCAAF-1 by February; NCAAF-2 and 3 before week 0.

### NBA

| Item | What and why | Success test | Effort, timing |
|---|---|---|---|
| NBA-1 | Count-and-age monitor on the injury and log-odds test captures. The injury capture can stop with every exit code green (`docs/research/sealed_tests.md`). | A gap is seen within two days; no outcome is printed. | half a day; now |
| NBA-2 | Moneyline priced from the anchor line (BR N2). On a 1,203-game replay with closing lines: Brier 0.193 against 0.206 for v5 (partly in-sample). | Walk-forward on decision-time lines: Brier, log loss, winner, reliability. | 1-2 days; score no game after 12-03 |
| NBA-3 | Spread and total distribution (BR N3, N4): width by season phase (closing-line margin RMSE 12.24 in November, 15.58 in February), total level, postseason, shape. | Log score, CRPS, interval coverage. | 2 days; leave the research anchor alone while the injury test runs |
| NBA-4 | Postseason plan: v5 playoff Brier 0.2305 (251 games) against 0.2125 regular season; the forward logger treats upcoming games as regular season. | Playoff accuracy on past seasons, and a dated amendment or a decision to wait (the logger fix changes injury-test totals). | 1-2 days; before 04-13 |
| NBA-5 | Finish injury availability in the moneyline: validation Brier -0.0036 (95% -0.0077 to +0.0004, 856 games); holdout not covered, report rows run past the 02-22 feature cut. | Paired Brier and log loss against the log-odds Elo, labelled exploratory (holdout reused). | 1-2 days; no `ELO_CONFIG["nba"]` change before the log-odds read |
| NBA-6 | Write the missing scorer for the v11 and top-band moneyline shadows (rule at 400 games). | Scorer pinned before late January; read held until the log-odds test is read. | half a day |

Longer term: a decision-time minutes projection, for 2027-28. Tried without gain: Platt scaling, rest and
travel, a margin rating on the moneyline, trained ridge or XGBoost margin and total models (0.45 and 0.55
points more error than the anchor, 3,989 games), line plus availability for margin, shooting, shot profile,
pace, weekly refit.

### NCAAB

| Item | What and why | Success test | Effort, timing |
|---|---|---|---|
| NCAAB-1 | Store every game's prediction before the pick gates (BR 3.2). Total rows covered 609 of 1,188 D1 games through 11-27. | At least 98% coverage; all metrics on all games. | 2-3 days; needs your yes; served numbers unchanged |
| NCAAB-2 | Read commands and count monitoring for pinned tests that have none (afternoon cut, W3, v6.1; sealed_tests "Gaps found"). | Each test can be read once, exactly as pinned. | about a day; before 12-20 |
| NCAAB-3 | Re-judge, on result accuracy, candidates set aside earlier on other criteria: returning production (margin RMSE -0.025, moneyline log loss -0.0010, 22,947 games) and a joint ridge (margin MAE -0.066, RMSE 11.45 to 11.35). Includes the row 13 availability ablation. | Paired margin error and log loss against v7 on all D1 games. Windows already read, so provisional until a forward addendum. | 1 day to pin, 3-5 to build; ridge from December, returning production for October 2027 |
| NCAAB-4 | Honest spread probability. A walk-forward rescale moves Brier 0.261 to 0.251 (351 picks) with a latest slope of 0.00: the stated cover chance carries little information, so the real gain needs better margins. Since 12-04 a calibrated figure is recorded beside each pick; decisions still use the raw one. | Brier, log loss, calibration. | nothing before the 12-06/07 spread read |
| NCAAB-5 | Adaptive total level (extends row 11): a trailing residual correction shrunk toward zero. v6 already takes its league average from history, and an in-season scoring level did not beat last season's in the ratings study. | Replay 2022-23 to 2025-26: total MAE, bias, over log loss against v6 and v6.1. | 1-2 days; serve nothing before the 01-14 read |
| NCAAB-6 | Moneyline v7m probability on all games: raw against a map fitted on earlier seasons' all-D1 predictions. | Log loss and reliability. | under a day; study only (row 12), any switch after the spread read |
| NCAAB-7 | Early season and mismatches: margin RMSE 13.34 with no games played against 11.18 at 8 or more; margins compressed at lines of 20 or more (bias -1.98, 1,513 games). Try a stretch by predicted margin and games played, stronger carry-over, a roster-continuity prior. | Margin error by those groups on history; expect small gains. | ready by November 2027 |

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
| NCAAF-3 | One champion decision on accuracy and a new 2027 gate: v5.2, v5.1, v7.1/v7.2 and the research ridge on identical games (v7.1 against the ridge never paired). The old gate has no scorer and its primary was dropped. | Paired margin and total error. | 2-4 days; before week 0 |
| NCAAF-4 | Combine the line-free models with weights by games played (ridge plus v5 plus an earlier-lines term gave +0.195 margin walk-forward, with design hindsight; v7.1 not yet tried in it). | Walk-forward margin MAE; clean test in 2027. | 3-4 days |
| NCAAF-5 | Spread cover probability too confident (replay cover Brier 0.283; the same kind of shrink improved v7.1 by 0.016, provisional). | Cover Brier, log loss, slope; margins unchanged. | a day |
| NCAAF-6 | Margins too compressed (actual-on-predicted slope 1.3 to 1.5) and why v7.1's weeks 1-4 error ran high in 2026. | Cause found or ruled out; weeks 1-4 margin MAE. | a day |
| NCAAF-7 | Register a version of the pace by points-per-drive total (v7.1 total MAE better by 0.115 on its first 2026 read). | Walk-forward total MAE, bias, over Brier; confirm in 2027. | 2 days |
| NCAAF-8 | Ceiling test for actual starter and observed weather (leaks by design, never servable), to decide whether capturing them is worth it. | Size of the margin and total gain. | a day |

Tried without gain: weekly refit, week-calibrated margins, a 71-feature screen, lagged quarterback, coach,
rest, SP+ and polls (returning-production and portal group hurt), distribution shapes, key numbers,
half-life, caps, garbage-time filter, adaptive home field, an FCS rolling term, the v6.1 level tracker.

## 5. Closed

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
