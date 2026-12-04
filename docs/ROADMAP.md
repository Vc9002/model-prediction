# Roadmap and open work

**Revision 2026-12-03.** The previous, longer revision (college football overhaul narrative, dated
execution notes from 10-23 to 11-22 and closure detail) is `git show f9026bad:docs/ROADMAP.md`. Add new
open items here; do not start a second planning document.

## 1. Operating facts

- **Scope:** NBA, NCAAF, NFL, MLB, WNBA, NCAAB (root `CLAUDE.md`, "Scope").
- **Goal:** accurate prediction. Work is judged on the models' own results (margin and total error,
  winner rate, Brier and log loss, calibration), not on beating the market (operator, 2026-11-28).
- **Money:** paper is the operating mode. Real orders come from the scheduled auto-buyer only for cohorts
  the operator set to `mode: live`. The runtime `auto_buyer_state.json` is the authority. On 2026-12-03:
  live ON for `nba-anchor-v10` spread and total (flat 1U = $5, every pick with saved edge from -25% to
  under 25%); every NCAAB and other NBA cohort is paper. Limits: $25 a game, $500 spend and $50 net loss
  a day (hand sales not counted), 35-minute buy window.
- **Champions** (`config/production.yaml` is the authority):

| Sport | Moneyline | Spread | Total | NRFI |
|---|---|---|---|---|
| NBA | `nba-elo-trend-lr-v5` | `nba-anchor-v10` | `nba-anchor-v10` | |
| NCAAF | `cfb-structural-v5.2` | `cfb-structural-v5.2` | `cfb-structural-v5.2` | |
| NFL | `nfl-elo-trend-lr-v4` | `nfl-spread-structural-v7.2` | `nfl-total-structural-v7.1` | |
| MLB | `mlb-moneyline-v9-residual` | `mlb-structural-runline-v4` | `mlb-structural-v10-frozen` | `mlb-nrfi-v4` |
| WNBA | `wnba-elo-trend-lr-v4` | `wnba-spread-margin-v2` | `wnba-total-margin-v2` | |
| NCAAB | `ncaab-moneyline-v7m` | `ncaab-spread-v7` | `ncaab-total-v6` | |

- **Promotion:** `python -m model_prediction.model_promotion promote|rollback` only, against the
  validation contract in `docs/ARCHITECTURE.md`. Nothing comes off production because it lost.

## 2. Needs the operator (recommendation first)

| # | Decision | Recommendation | Why |
|---|---|---|---|
| 0 | The nightly calibration can leave an overconfident probability unshrunk: every shrinking candidate for `ncaab-spread-v7` fails its slope check, and the fallback is identity, which is not held to it | **Fix the fallback** to the best out-of-fold candidate when identity fails the check too, after your yes. | On 351 forward-scored logged picks `ncaab-spread-v7` states 57.5% and hits 48.4%; Brier 0.2612 as served against 0.2508 with a one-slope shrink (the fallback candidate itself, beta on the stored scorecard, was not tested this way; Flat rows are not every priced game). It changes what the NCAAB paper cohorts buy (spread edges mostly vanish). `outputs/accuracy_scorecard/261203.md`. Same evening, `scripts/calibration_tournament_audit.py` (read-only; `outputs/calibration_audit/261203.md` and `_notes.md`): the stricter repair (held-out rows only, one per game, a method must beat identity with a day-block interval over 15 fitted days) admits nothing yet. The NCAAB spread has 13 days (beta -0.0190 log loss, 95% -0.0301 to -0.0072) and the rule would drop the applied NCAAB moneyline beta (6 fitted days). Your calls: that day floor, and whether to land anything before the 11-27 NCAAB forward reads finish (about 12-06 to 12-20) and the afternoon-tip test, which picks games by saved edge. Also found: a calibration fit with no defined slope is read as slope 1 and passes the check. |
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
| 15 | Register a free CollegeFootballData key (`CFBD_API_KEY` in `.env`) | Yes if NCAAF work continues. | Returning production and history. |
| 16 | NFL moneyline: a line-based model predicts clearly better than the serving `nfl-elo-trend-lr-v4` on replay | Your call to build a serving path for it (a decision-time line, `NO_CALL_*` when missing). The small no-line option is a refit of v4's own form. | `outputs/nfl_research/ml_accuracy_261203/REPORT.md`: log loss 0.6085 to 0.6130 against 0.642 to 0.644 at the closing line (a kickoff decision), gain about 0.02 at opening lines; winner-correct up 3.3 to 3.9 points. No window is blind. Nothing was promoted; the existing margin artifact cannot serve as it stands. |
| 16 | History corrections: 21 ledger rows priced off 5 collided quote records, 8 line-move duplicate pairs, 64 test rows in the runtime buyer cycle history | Remove the test rows by their exact signature; leave the ledger rows. | Governed edits only. |
| 17 | One full test-suite run, needed before adding an automatic no-network guard to the tests | Allow one. | Some tests reached the live exchange until today. |
| 18 | `watchdog.py` is not wired to anything | Delete. | Health alerts run elsewhere. |
| 19 | The unused `combo-international` extra is still in `pyproject.toml` and `uv.lock` | Remove at the next lock refresh. | Its adapter is gone. |
| 20 | Paid data (for example a multi-book odds feed) | Not now. | No accuracy gain shown that needs it. |

## 3. Waiting on a date or on data (do not read early)

| What | When / trigger | How |
|---|---|---|
| WebSocket daily capture with games under way; live logs after the positions-only index | next NBA/NCAAB evening | `ws_failure`, `ws_captured`, `ws_omitted`, live-pass 429s; `live_polymarket_positions` |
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
  (fix before April); 2026 playoff games are missing from `nba_games_all.jsonl`.
- NBA ML research: the total head sits on a stale league baseline; drop the three World-vs-USA
  exhibitions from training; availability needs a replayable point-in-time source.
- WebSocket reader: no warning when the socket returns nothing without a failure; `_paginate` treats a
  page with no `eof` flag as the last.
- Player-box rows marked final with empty scores were read as 0-0 by a research script on 11-27; no
  settled ledger row for NBA, NCAAB, NFL, NCAAF or WNBA is graded at 0-0 (checked on the 12-03 backup).
- NCAAF: refresh the `calibration` block of `cfb-structural-v4`; a denser college QB availability source.

Quality and platform:
- Accuracy check of the serving champions: `python scripts/accuracy_scorecard.py --ledgers-db <restored backup> --shrink`
  (read-only; `scripts/restore_backup.py` unpacks a nightly backup, tested 12-03).
- mypy is not enforced on the package; add a gate once the live-module errors are cleared.
- `PickLedger.settle`/`void`/`update_closing` read a whole tier and sport per pick; time it first.
- Daily runs sometimes reach the 60-minute limit. Stack dumps now land in the daily log; per-phase timers
  in the settle row loop are not built. Daily logs stay in `data/logs/` and `httpx` request lines are most
  of them.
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

## 5. Closed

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
