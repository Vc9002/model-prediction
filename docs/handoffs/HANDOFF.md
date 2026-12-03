# Handoff — open work (trimmed 2026-11-22)

**Status: OPEN.** Delete this file when every item below is done or dropped. The previous 13-section
version (NCAAB, NFL 7-12, NCAAF, NBA v10 logs) is archived verbatim in `docs/DEBUG.md`, entry
"2026-11-22 — Handoff archive". Nothing is pushed. The scheduled tasks run the working tree, so check
`runs.db` for `started` rows before editing source in `E:\MP`.

## Polymarket US API work (2026-12-02), open items

1. **WebSocket daily capture: first run passed** (05:30Z 12-03: 96 of 96 in 1.19 s, no failure, no rate-limit
   pause). Still to check, a run with games under way (19:30 or 21:00 ET 12-03): `ws_failure`, `ws_captured`,
   `ws_omitted`, live-pass 429s. Off switch: `POLYMARKET_CAPTURE_WS=off`, `0` or `false` in `.env` (any other
   value leaves it on). Pre-tip, pre-kickoff and the buyer's capture stay REST. The lower-priority REST tier is
   capped at 1 s (`293b7aee`; `POLYMARKET_CAPTURE_SECONDARY_SECONDS` overrides, 0 removes the cap).
2. **The buyer's duplicate-bet index reads positions only** (`4f3ed0e3`, live 03:30:41Z on 12-03). Overnight
   passes were clean and the live phase fell from about 27 s to under 2 s (`docs/DEBUG.md`, 12-03). Still to
   check on a busy pre-tip evening: `live_polymarket_positions` and "before its last page" in live logs.
   Rollback: put `portfolio_snapshot().get("positions")` back in `_build_bought_index` by hand
   (`auto_executor.py` carries another session's uncommitted edits, so `git revert` will refuse).
3. **E: drive stall, 12-03 about 03:35-03:57Z:** no live pass completed between 03:34 and 03:58. A session's
   temporary checkouts on E: line up with the slow passes (details in `docs/DEBUG.md`). **Do not create
   checkouts or large file copies on E: beside live jobs; use C:.** E: is 96% full: free space. Consider whether
   the paper worker's live-book settle should hold the live lock under a shorter limit than its 25-minute timeout.
4. **Connection reuse: declined** (rolled back `10525d5d`). With a page pause long enough to keep the old page
   rate it saves only about 0.16 s on unpaged reads, against one failed pass in eight pooled ones.
5. Ledger writer gaps found in review, no affected row seen. **Fixed (`1e78f705`, quick-261203-0th):** the settle
   pass no longer re-grades a `manual_sell` row (`docs/DEBUG.md`, 12-03); the six sold rows were backfilled with
   `pick_result` by the scheduled live run at 06:20Z on 12-03. Still open: a netted (offset)
   exit's derived profit leaves the entry fee in (about line 1843); a plain push records 0 while keeping the fee
   (exchange refund behaviour not confirmed); a partial manual sale leaves the row open and is later graded on full
   shares, without the partial sale's realized P&L. Since hand sales no longer count toward the live loss stop
   (12-03), also open: sale detection matches by slug with no entry-time filter, and a settle pass without an
   account snapshot can book a sold row as held (`docs/DEBUG.md`, 12-03).
6. **In season now:** `learned_forward.match_executable_quote` can lose a pregame NBA/NCAAB price when a newer
   `timestamp_valid: false` row shadows it (fails closed; train/serve parity file, change deliberately).
   Before MLB season: the NRFI selector (`cli/forecast_market_select.py`) must drop such rows. Minor: no
   warning when the socket returns nothing without a failure; WS rows are appended up to 10 s after receipt
   while the unpinned resolver in `dashboard/backtests.py` keeps the last line; `_paginate` treats a page with
   no `eof` flag as the last one; `tests/test_auto_buyer_clv.py` or `tests/test_polymarket_rebates.py` tries
   the public gateway (blocked in our runs; unblocked it would share the live buyer's rate limit).
7. First full daily capture on the new code, before the WebSocket (00:30Z 12-03): 1,750 captured, 132 priority
   contracts, 143 NBA/NCAAB without a quote, 8 rate-limit pauses; the same slot on 12-01 gave 1,539, 105, 110
   and 13. Compare a few more days before judging.
8. **Daily runs hit their 60-minute limit 6 times in 80 since 11-26** (latest 02:00Z 12-03, killed in the final
   log-cleanup step; 12-02 15:30Z stopped inside the unified daily). Cause not investigated; compare the
   per-step "took" lines in `data/logs/daily_<date>.log`.

Record: `.planning/quick/261202-pma-polymarket-us-api/` (SUMMARY and FOLLOWUP).

## NBA injury side test (2026-12-03, collecting)

Games from 2026-12-04; one read at 850 games, likely mid-April to 05-01. Nothing runs it: run
`scripts/nba_research/injury_side/report.py` now and then (counts only before the read; backfill any
`overdue_dates`). Spec `outputs/nba/v10_injury_side/PREREG.md`; do not change it or the scorer constants.

## Next action

NCAAB. **Audit DONE (11-26); step-0 fixes DONE (11-27, quick-261126-uwm, commits 6a089478 5d99fd88 7dcb4d51 11c5fcbf).** Audit: no grading, identity,
quote or PIT defect explains the live 7-17 / -$74.90; no edge bucket beats break-even. Evidence: `.planning/quick/261126-uwm-ncaab-step-0-audit-fixes-resolver-mascot/`
(`audit-evidence/`, `261126-uwm-SUMMARY.md`, T1..T4-NOTES.md). Fixed: resolver mascot guard + six aliases; buyer CLV close bounded by send time and 415 stale
NCAAB closes filtered from CLV pools (no ledger mutation); buyer refuses v7/v7m cohort rows not tagged `margin_engine == v7`, v7->v6 fallback count on
`result["margin_engine"]`, season-rollover guard; first-sighting fee-netted report: `python -m model_prediction.ncaab_first_sighting_report --ledgers-db E:/model-prediction-runtime/ledgers/ledgers.db`.
First-sighting result: spread v7 98-93 (-3.9% net), total v6 95-88 (-1.3%), v7m 63-51 (-13.1%); nothing significant.
Open operator decisions: (a) v7m beta calibrator (item 4, recommend only; live since 11-26 ~20:16Z, n=102, maps raw 0.73 -> 0.59, silences 12%+ paper cohort; calibrators
live untracked under repo `data/calibration`, a git checkout could revert what is served); (b) keep the total 5-8% window?; (c) a buyer direction cap (correlated same-slate overs);
(d) blank the 12 live 11-25 closes observed before the fill (governed ledger edit) and whether to correct the 415 stale closes by mutation instead of the filter;
(e) any NCAAB cohort paper-only; (f) `ncaab-moneyline-v7m` `serving_status: candidate` label (`tests/test_model_lifecycle.py` asserts production/active);
(g) docs drift: CLAUDE.md/PROJECT_STATUS say 5-12% and $250/day, state says total 5-8% and $50. Not gated: `ncaab_paper_trial` (other session's file).
Other session's uncommitted edits remain in `auto_executor.py`, `auto_buyer_worker.py`, `ncaab_paper_trial.py`, display_names, nba_ml_v6_paper_trial: stage only own hunks.
Next phase: model improvement (line-anchored residual model, pregame availability capture, soft segments, tempo for totals), judged on (model - line) vs
(result - line) with a positive lower bound; promotion only via `model_promotion` with operator approval.

NCAAB FULL-COHORT CORRECTION (11-28): the earlier side-by-side was a selective subset (quote-filtered, one row/key) and is SUPERSEDED. Full cohort (1,188 settled D1 games, 66 rules, addendum sha 61511b0caacb): research model more accurate by point estimate only (spread dMAE +0.085, total +0.150, ML +0.419; not distinguishable after Holm), but bet-every-game research TOTALS lose -31.3U vs served +8.8U (research worse, -2.00 U/day [-3.36,-0.68], Holm 0.03: its P(over) is 50.3-53.8% so it always takes the over); no rule's CI above zero (25 of 66 positive, 39 negative). Ledger as served: all 3,431 settled rows -203.8U (model-opinion rows -189U; real-ask rows -13.6U). Real money -$74.90 on 24 fills (11-25 only); paper +$5.58. 11-27 is the first clean day and was used by this read (W3 should count from 11-28).

NCAAB FOCUS DONE (11-27/28, research only): standalone ncaab-research-model-261127 (scripts/ncaab_research/focus_261127/model.py, spec sha a6335dc1bc74, NOT registered) + side-by-side vs served on 522 decision points 11-10..11-26 (all PROVISIONAL): research more accurate by point estimate in every market, nothing distinguishable; PnL served -30.4U, served-prob control -5.3U, research -1.4U (research total +6.2U is all overs chosen by price, not skill). Real-money NCAAB fills: -$74.90 on 24 live fills 11-25 only. Daily commands: focus_261127/shadow_logger.py, daily_report.py, buyer_results.py (read-only, not scheduled). Found: PIT leak in phase-1 V4 columns when box history runs past decision (model does not use V4). Next: W3 read ~12-20 (>=700 games), spread needs ~10 clean dates ~12-06/07, NCAAB maker paper poller.

DAILY-PROFIT RERUN DONE (11-27, research only): outputs/{ncaab,ncaaf,nba}/*_daily_profit_261127.md; no rule's daily PnL distinguishable from zero, served models lose; forward scoreboards scripts/{ncaab,ncaaf,nba}_research/daily_261127/scoreboard.py (read-only, not scheduled); NCAAB player features built (no gain); NCAAB/NCAAF daily test files collide when run together (shared module names). Open: CBBD key check blocked by secret guard; nothing served changed.

NCAAB NEW PRE-GAME DATA CAPTURED (11-28, research only, quick 261128-ncaab-newdata): AP/Coaches polls 2017-18..2026-27 (323 usable, 37 fail-closed), head coach per team-season (noisy, 40/40 sampled match ESPN core), 2026-27 rosters (height/class), previous-game starters and referee crews (1,183 games) are in `data/research/ncaab_market/new_261128/` (code `scripts/ncaab_research/data_261128/`, doc `outputs/ncaab/ncaab_new_data_261128.md`). Injuries: ESPN publishes none for NCAAB (0 of 3,572 players), so there is nothing to accumulate; past-season rosters unusable (empty or latest-profile). Daily snapshot is not scheduled: `.venv/Scripts/python.exe scripts/ncaab_research/data_261128/capture.py injuries --days 3`.

NCAAB OTHER DATA SOURCES DONE (11-28, research only, quick 261128-ncaab-data2): doc `outputs/ncaab/ncaab_data_sources_261128.md`. Barttorvik, KenPom, TeamRankings, ScoresAndOdds, Massey are FORBIDDEN (robots/terms) and were not scraped; no public NCAAB injury feed exists (ScoresAndOdds and CBS pages empty). Captured and tested on 2022-23..2025-26 only (pins `2f63750d1de6`, `47f9cec2790e`): ESPN BPI predictor (2 seasons, 12.1k rows), same-game starters at tip (local boxes), open-to-close movement: all 10 tests NO-GAIN vs the closing line (BPI corr 0.96 with the line, weight -0.004); 2026-27 outcomes never read.
Code `scripts/ncaab_research/data2_261128/`, data `data/research/ncaab_market/new2_261128/` (ignored), evidence `outputs/ncaab/data2_261128/`; nothing scheduled.
Open: BPI is PIT-probable not proven frozen (160/160 refetches equal); forward commands `d2_predictor.py forward --days 3` (daily) and `d2_starters.py forward` (every 10 min on game days); remaining gap is a real timestamped injury/lineup feed (paid: The Odds API USD 30/mo adds many books' lines, not injuries).

CHALLENGERS + NCAAB/NCAAF INVESTIGATIONS DONE (11-27, research only, nothing served/promoted/changed; primary test set = settled 2026-27 games per operator): challengers outputs/{ncaab,ncaaf,nba}/*_challenger_261127.md (NCAAB total-v6-bc +0.164 MAE n.s., NCAAF v7.1+V6+V7 more accurate than v5.2 but -8.1% PnL at ask, NBA availability adds nothing beyond the line); NCAAB inv: ncaab_inv_{segments,ratings,calibration,ensemble}_261127.md (nothing beats served/close; ensemble plumbing stop re-pinned 10%->14.25% before read, disclosed); NCAAF spread inv: ncaaf_inv_{weekly,features,linecorr,maker}_261127.md + ncaaf_cmp_v71_v62_261127.md (gap to close is mostly weeks 1-4; V2 cap-35 +0.037 MAE provisional; no feature group helps; line+correction = no gain; maker ~0 gain under rebated fee, fee tier UNVERIFIED). Open operator decisions: maker paper poller (step 0, no money) and the proposed ncaaf-maker-exp live cohort; shadow-logs (NCAAB total-v6-bc, decision-time Polymarket-implied centre, line-implied moneyline); v7.1 promotion review; NBA line-anchored margin shadow; subagents could not write SUMMARY.md (content in hand-backs/docs).

FORWARD ACCURACY READS DONE (11-27, accuracy-only, no PnL; operator goal is accuracy not beating the market): outputs/{ncaab,ncaaf,nba}/*_forward_accuracy_261127.md. NCAAF: v7.1 beats served v5.2 on margin MAE by 0.815 [0.244,1.461] (provisional), V6 cover Brier +0.0161, V7 total MAE +0.115 (first read); cohort ends 11-21. NBA: v9 margin 0.68 pts worse than a line baseline (Holm 0.034, labelled INSUFFICIENT-N by the pinned MDE rule); v9 cover prob flat 43-57%. NCAAB: no candidate improves after Holm; served total v6 biased -2.01 pts (leans over), A1 shift +0.185 MAE [0.031,0.328] Holm 0.117; NCAAB agent redefined INSUFFICIENT-N before the join (disclosed in its doc). Open decision: governed promotion review of NCAAF v7.1 (+V7 totals); NBA injuries/availability for v9; NCAAB total bias correction.

FORWARD PNL READS DONE (11-27, descriptive, second logged read per sport): outputs/ncaab/ncaab_forward_pnl_261127.md, outputs/ncaaf/ncaaf_forward_pnl_261127.md, outputs/nba/nba_forward_pnl_261127.md. No ROI distinguishable from zero (MDE 17-100 pts); every served NBA model negative net of fee; NCAAF v7.1 rules negative at the real ask; in-season refit (ARM B) changes almost no bets. Open: NCAAB missing control (same edge rule with feature adjustment 0) needs an authorised third read; NCAAB no-ask bets counted as 0-PnL W/L in a few arm-A rules (units fine); NBA/NCAAF new-feature candidates not buildable for 2026-27 (need box scores/PBP/CFBD; new fetches = operator decision); NCAAB commit 1c24b7ab contains a mutation-test copy of forward_pnl.py (guard replaced by pass), restored in ad7a121b.

FORWARD READ ON SETTLED 2026-27 GAMES DONE (11-27, research only): the phase-1 "no tests on 2026-27" rule was a misreading; operator said test on them. NCAAB/NBA all passers INSUFFICIENT-N (NBA 129 games; NCAAB 202-228 rows); NCAAF V6 calibration CONFIRMED-FORWARD (provisional, calibration not edge). In-season refit (ARM B) NO-DIFFERENCE in all three. Verdicts: outputs/ncaab/ncaab_forward_261127.md, outputs/ncaaf/ncaaf_forward_261127.md, outputs/nba/nba_forward_261127.md. Open: second reads need new addenda (NBA ~12-05, NCAAB spread ~late Dec); NCAAB J1 needs 2026-27 PIT player features (CBBD fetch = operator decision); NBA anchor-v10 one-row-per-game recount; PnL-basis tables (first sighting, real ask, fee) not yet built; pinned frozen_fits CRLF/LF sha mismatch in NCAAB.

MODEL IMPROVEMENT PHASE 1 DONE (11-27, research only, nothing served/promoted/changed): quick-261127-2zu (NCAAB), -3kq (NCAAF), -3kr (NBA). Verdict documents:
`outputs/ncaab/ncaab_improvement_phase1_261127.md`, `outputs/ncaaf/ncaaf_improvement_phase1_261127.md`, `outputs/nba/nba_improvement_phase1_261127.md` (plus SUMMARY.md in each quick dir).
Result: no new or improved feature, price gap or structural rule beats the close net of the taker fee in any sport (0 GO). Provisional model-side gains only:
NCAAB V10 beta calibration of cover/over probabilities (cover Brier +0.0071, over +0.0072) and joint ridge J1 (spread MAE -0.066 pts); NBA a|cover|V10 (v9 cover prob is ~50% at the close);
NCAAF V6 (same). These show served probabilities are overconfident vs the close, not an edge; check first whether the live calibrators already apply an equivalent shrink.
NBA S2 stale total line: value confirmed on 2016-23 history (54.4%) but not actionable (Polymarket still offering the pre-move price is untested; live stale gap net of fee -0.7c).
Operator decisions open: (1) The Odds API vs ESPN capture for a synchronized pre-tip book+Polymarket ladder (ESPN/Disney and Polymarket terms flag automated extraction); (2) maker (resting) order fee premise: Polymarket fee page showed 0.0695 with a 70% API taker rebate through 2026-12-31, applicability unverified;
(3) whether to shadow-log V10 probabilities forward (proposed first action in the NCAAB doc); (4) 261120 sealed seasons were spent as training rows; the 2026-27 forward check stays sealed to 2027-04-15; (5) NCAAB rule A1 amendment was post-hoc for train/validation, holdout read once.
Disclosure: during probing, one executor's scratch commands printed 2026-27 winner flags of one played game and parsed auto-buyer rows; nothing outcome-bearing was stored or scored. Serving ingestion already drops half/quarter/team-total spread/total markets (polymarket_us.py FULL_GAME_LINE_*).

NCAAB MISSING-FACTORS STUDY DONE (11-28, research only, accuracy scope): `outputs/ncaab/ncaab_missing_factors_261128.md` + machine list `outputs/ncaab/missing_factors_261128.json` (quick 261128-ncaab-missing-factors, pin sha 04e99524be98). Worst 15% by error (total v6 92 of 609, spread v7 45 of 300): none of 12 pre-game factors (rest, travel, altitude, early rating, roster turnover, form, tempo, tier, neutral, density, extreme, last-game absence proxy) is more common in big misses than elsewhere (Holm K=24; spread INSUFFICIENT-N, 7 dates); misses are about 1.2x (total) / 1.5x (spread) the model's own stated SD. Open: a real pre-tip injury/lineup feed (DATA GAP); POST-HOC leads (team-specific repeat misses, altitude home courts) untested. Data defect: 11-27 player-box 'Final' records with empty point totals scored as 0-0 finals (Northeastern at Northwestern, Penn State at Mississippi State); check the ledger's grading of them.

0. **Auto-buyer (LIVE OFF, PAPER ON since 11-26 ~12:55 ET; $50/day loss stop saved for live; open items), section 0 below.**
1. **Operator, hardware (blocks trust in everything else):** run a real RAM test, see section 1.
2. Check the first scheduled daily runs after the daily-speed merge, section 2.
3. NCAAB P1 (player availability) confirmation read is DONE (11-26, CONFIRMED, small; behind the market line). Promotion into v7
   needs a walk-forward ablation and an operator decision, section 4.

## 0. Auto-buyer: LIVE OFF, PAPER ON (11-26 ~12:55 ET); $50/day loss stop saved

**LIVE OFF AGAIN ~17:55Z at the operator's request** ("actually turn live off and keep paper on"; state v1329): `live_enabled: false`,
`enabled: true`; no live order was placed while it was on (0 ledger rows, 0 resting). The $50/day stop below stays saved.
**Briefly LIVE 2026-11-26 17:41Z at the operator's request:** `live_enabled: true`, `max_daily_loss_usd` 250 -> 50 for every day
(operator: "for everyday stop loss of 50"); state v1327, backup `auto_buyer_state.pre_loss50_live_on_20261126T174152Z.json`.
First run 17:42Z clean, 0 orders; live cash $95.95. Cohorts unchanged (decision (a) not taken); GTD read-back still unverified.
Earlier history: the operator turned live off
after the first live day (11-25, also the cumulative record: 24 settled buys) went 7-17, -$74.90 on $177 (`ncaab-spread-v7` 5-11 -$45.23, `ncaab-total-v6` 2-6
-$29.67). Live cohorts stay configured and skipped (`LIVE_DISABLED`). Paper cohorts: `ncaab-moneyline-v7m` 12%+; paper twins
(`paper_twin: true`, approved 11-26) of spread v7 and total v6 at saved edge [5%, 12%); `nba-anchor-v10` spread and total
[0, 25%), `nba-spread-margin-v9` spread 12%+ (restored 11-26 06:39Z alongside v10; backup
`auto_buyer_state.pre_v9_paper_back_20261126T063905Z.json`; one buy per game+market, so a v9/v10 collision goes to whichever buys
first, 3 of 34 recent games) and `nba-elo-trend-lr-v5` moneyline [5%, 25%) (NBA totals paper-only in code, 7f0e7517). Review each
NBA paper cohort at ~50 buys: keep if mean close-price movement after fee is positive. $5/unit, $25/game, $500/day spend,
$50/day loss stop (every day; was $250 until 11-26), 35-min buy window. Switches: `enabled` is the master (false stops both books); `live_enabled` stops only the live
book and cancels its resting orders by id; the dashboard has a separate "Live (real money)" button. Operator decisions: spread v7
is judged ONLY on `ncaab-spread-v7` rows from 11-21 on (memory `feedback_spread-v7-scope-v7-id-only.md`); the buy window stays on
GROSS edge (fees recorded and shown as `net_edge`, never gating). Telegram (buyer-only alerts, health alerts, edit-in-place
messages, `/open`, `/today`) lives outside the repo in the Rainmeter `@Resources` folder; backups `*.pre-telegram-buyer.bak`,
`*.pre-telegram-v2.bak`.

**Next action first:**
1. **Operator decision waiting:** (a) total v6 loss-limit options if live comes back (cap same-slate overs, narrow to 5-8%, flat 1U).
   Decided and done 11-26: (b) P1 one-shot read run: CONFIRMED (corr delta +0.0048, one-sided 95% lower +0.0021, n 20,826; margin
   RMSE 11.276 vs v7 11.286 vs line 11.132), card `outputs/ncaab/research_261120/P1_player_availability/confirmation_v5.md`;
   (c) removed the `manual-bet-sync` worker and the legacy v6 live bucket (3767c9ff), state key deleted (backup
   `auto_buyer_state.pre_drop_v6_bucket_20261126T065736Z.json`); the whitelist pass STAYS (paper trials incl. the other session's
   NBA ML v6 trial use it; the scheduled global pass is also the ungoverned live path when no `cohorts` key exists, removable only
   as a separate real-money change); tennis/NCAAF gates kept; (d) Telegram 142 unpinned by the operator; (e) refuse, see below.
2. **Before any live re-enable:** the first live GTD fallback (11-26 00:01 UTC, total v6 over, 20 shares) was cancelled
   `cancelled_unverified_gtd` on a 404 read-back, before the retry fix. No fallback has been read back through the new path
   (`fallback_verified_via` is empty), so whether the exchange echoes `tif`/`goodTillTime` is unproven. The dashboard is on the current code (see item 4).
3. **Telegram control (operator: "full + cancel orders").** Repo CLI `python -m model_prediction.telegram_control` (dd7b56d7,
   f2c429bb, 40f20d0b) + the Rainmeter `TelegramBot.py` (backups `*.pre-telegram-control*.bak`): `/status`, `/orders`, `/cancel N`
   (exact full id from the last `/orders` list <= 10 min, `--exact`, never cancel-all), `/liveoff`, `/pause` (live off then master
   off), `/resume` (paper only, live forced off), `/liveon` (6-digit code, 60 s, single use). Owner chat + user id only, forwarded
   messages refused. Audit `E:\model-prediction-runtime\auto_buyer_telegram_audit.jsonl`. Only read-only `status`/`orders` have run
   against the real runtime; the account-wide open-orders read is unproven with real resting orders (union with ledger markets and a
   `partial` flag cover it). PASS WITH NITS after 3 review cycles (DEBUG 2026-11-26). The `Telegram.py` temp file now carries the
   thread id (5b952a21 cleanup, deployed); `BestPicks.py:327` (Rainmeter widget, no threads) still uses a PID-only name.
4. **Pinned-market refuse (operator (e)), ce7565f8 + 9c245f0f + 57701e0d, PASS WITH NITS after 3 cycles.** A pick with a recorded
   market is never name-matched: refused (with a reason in the dashboard and the buyer skip log) when its slug was never captured
   (day-1/day+1 files searched first, exchange start within 300 s), or no snapshot is pregame against min(row start, exchange start),
   or the pinned side has no ask. Naive/unreadable times fail closed. Dashboard restarted onto it (listener PID 21136, 11-26 ~02:30 ET;
   note `stop_dashboard.ps1` disables the task, re-enable with `Enable-ScheduledTask ModelPredictionDashboard`). Its follow-ups are DONE in item 7 (execution gate also uses the exchange start, unreadable start = started,
   `_pick_quote_refusal` removed, docstrings fixed).
5. **Cleanup batches landed** (ac9a5b82 and 5b952a21, critical-reviewed PASS WITH NITS). The two P1 nits are fixed in 5b952a21
   (`_p1_in_progress` before `PlayerBoxIndex.load`; non-object `.parse_failed` marker counts as no failures).
6. **Early December:** re-test spread v7 once teams have 8+ games (same v7-id-only rule); read the pre-registered afternoon test
   (`docs/research/ncaab_spread_v7_afternoon_test.md`, one cut 17:00 ET) forward only; review cohorts on the paper twins and Flat rows,
   since live is paused.

7. **Audit and hardening run, 2026-11-26 14:00-~19:00 ET (operator away; Opus planned and reviewed, Sonnet executed, every batch critical-reviewed, nothing pushed before the wrap-up).**
   Plan, verdicts and the park list: scratchpad `EXEC_PLAN_1126.md` / `PROJECT_AUDIT_1126.md` (summarised here and in `docs/DEBUG.md` "2026-11-26 autonomous audit"). Live stayed OFF throughout.
   - Landed, in order: a6e458a5 (execution gate also uses the exchange's own start; unreadable start = started in `_event_already_started`), 5b952a21 (cleanup: P1 nits, shared tip tolerance, stale wording), 835551d8 + 5e72a46d (executor: GTD echo read in s/ms/us/ns, overflowing starts refuse, inline rationale slug binds, overflow-safe post-POST paths), 8b17356e (reconcile treats an unreadable start as started, one-shot cancel, drawdown keeps undatable rows), e42d75ce (the auto-buyer ticket now binds the row's own `market_slug=`; spend/loss count unreadable rows; paper fills recheck the start), 9929f918 + d6927718 + b8062592 + 3a555061 + dee1a3e7 + 2965e55a (settlement: ambiguous resolution side stays OPEN instead of voiding after 7 days; manual ESPN match exact-first, both orientations, own league only, doubleheaders by start within 90 min and a 30 min lead, Eastern scoreboard day; `_run_scheduled_sync` renamed `_run_manual_sync`), 48fd2b0d (loss stop counts a blank-start settled row with a corrupt stamp; overflow on settle/reconcile/post-POST paths), 3d864533 + 6edbdaf1 + 126c9a7f + dfdf68fb + ad01fc42 (an unreadable `cumQuantity` is an UNKNOWN fill, never a known zero; non-finite pnl/cost fail closed toward the $50 stop and the $500 cap; stuck unreadable fills stamp `fill_unreadable_at_utc` and the buyer cycle alarms ONCE via a cycle-owned `*_alarmed_at_utc` marker (also for `cancel_abandoned`), guarded so a ledger read error or a failed state save cannot lose it; unreadable pending exposure counts at the cap).
   - Behaviour changes you should know: (i) an ambiguous settlement side now stays open and shows in the settle failures every run (system_health degrades on an open row >72 h past start until you settle or void it by hand: `settle --pick-id --away-score --home-score` or `void`); (ii) a row with a stuck unreadable fill needs a manual resolution and raises ONE `fallback_fill_unreadable` alarm; (iii) a manual row whose placeholder-start doubleheader has one game postponed stays ambiguous (no 48h void) until a manual Win/Loss/Push override; (iv) the dashboard/Telegram/status loss and spend figures now include unreadable rows at the caps.
   - NOT done (cut line, all optional hygiene): B5 SC-4 restricted pinning for slug-only writers (NBA v10, NCAAF v5.1 record `market_slug=` with no `token_side=`, so those paper rows still name-match; 0 mismatches in 9 paper rows), RO-3 display, Q-4; B6/B7 test hardening T-1..T-9; B8 RO-1 edge-scanner mascot join (research ledger gets wrong-game probabilities), HY-2/3; B9 docs D-5..D-7; B10 BestPicks.py temp-file name. Known unguarded: `_get_quarantined_underperforming_models` float() on garbage, dashboard `_number` (display only), tennis settle paths.
8. **PARK: decisions for the operator** (recommendation first):
   - **OD-4 (before live returns): on Windows the daily job's step 12 also runs a full buyer cycle on every daily run (11 a day), because `MODEL_PREDICTION_AUTO_BUYER_DECOUPLED` is set only in the old macOS plist.** It runs under `auto_buyer.lock` and checks the same switches, so it is not a double-buy risk, but it is a second scheduled path that WILL trade live once live is on. Recommend setting `MODEL_PREDICTION_AUTO_BUYER_DECOUPLED=1` for the daily worker (`run_supervisor._worker_env` for `daily`), then re-checking `_auto_buyer_cycle_owns_live_reconcile`.
   - OD-1 manual CLI/dashboard BUY ignores `live_enabled`, the daily/game caps and the $50 stop (by design: explicit operator action). Recommend honouring the $50 stop and the per-game cap. OD-1b: when the quote has no exchange start the manual path falls back to the row start only; recommend refusing like the buyer. OD-2: a live cohort row with no `market_quote_observed_at_utc` skips the 6 h source-quote age check; recommend refusing for live.
   - OD-3 / RM-3: `sell-position` always refuses ("no live side resolver"); a live position cannot be exited through the system. Recommend a dedicated exit gate (held slug from the account, market open, fresh bid, pre-tip by default, post-tip only with an explicit flag).
   - OD-5: delete `polymarket_combos.py` (an ungated exchange write nothing calls), `kalshi_client.py`, `scripts/run_stealth_24_7.bat` and test-only helpers. OD-6: the repo `live-on --confirmed` needs no code; only the Telegram bot asks for one; recommend a one-time code or env token in the repo CLI too. OD-7: wording of root CLAUDE.md ("$50 stop", the `live_enabled` switch), the `.claude/CLAUDE.md` rewrite, and the "no real money can ever be executed" claims in README/ROADMAP/ARCHITECTURE.
   - SC-3: the manual sync grades every `asc-` spread as home; needs one real away-side synced spread payload to derive the side; until then consider refusing to grade synced spreads (read-only query Q-B in the plan lists the rows). SC-4b: refuse slug-only rows whose recorded slug was never captured (decide after counting how often NBA v10 slugs are missing from the day files). P-1/P-2 history checks: Q-A found no SC-1 damage in the six sports (52 collision rows, all graded from real ESPN scores); two disabled-sport dota2 LEGION rows could be spot-checked (`84b54259f19041da`, `dd2965a2aca54d68`). T-10: an autouse network/subprocess guard in conftest needs one full-suite run (your OK).
   - Pre-existing and unrelated: `tests/test_dashboard_polymarket.py::test_real_config_keeps_polymarket_edge_features_disabled` and `::test_dashboard_polymarket_scan_is_disabled_by_real_config` fail at base HEAD (the real config has the Polymarket edge features enabled).
   - Slug-only live rows: before ANY non-NCAAB live cohort, write `token_side=` in the NBA v10 / NCAAF v5.1 writers or expect gate refusals from the new RM-2 binding.

**Landed 11-25/26 (refactor/cleanup-2026-11-11, not pushed; every change critical-reviewed; full traces in `docs/DEBUG.md` "2026-11-25/26"):**
- hih Tasks 1-3 (14bc409f, c2af49a8, 0db5d783, 327b8ccc, 34199a47, d0390627, 8d7bfd0d, eb82edd5) and Task 4 (coordinator: task
  `ModelPrediction-AutoBuyerCancel` registered 11-26 00:18 ET via UAC, S4U, every 2 min from 08:00 for 18 h; first run clean).
- Fixes: wrong-team spread refused in both copies (894f9542, 3c1dfd4a); late-tip age extension (7f77fb44) and the ET-date daily
  re-price clear (cb8493b3); B7 on the pick's own calibration (1e49d24c); ESPN reverse-listed settlement (8baae50b, d6152144).
- Ops batch 35eaade9..f252f5af and 6ffea002: own `auto_buyer.lock`, failure alarms and balance check, backups, dashboard stop script,
  IOC finality, tip cross-check, SQLite-only live picks, GTD read-back retry.
- Buyer fixes (d7cc13b7, 2f47ef30, 6c598b19, 40273c7d, 0f088043, e202406a) and the live/paper switch (76f0b63c, 3847e750, a7b4f9a5).
- Tracking (62848c71, 31200d50, db1a29e5, 415266fe, f34943e5): live fill log, skip log, close-CLV daily report, paper twins.
- Improvements: one spread-side resolver (7de8fdfe), edge on the sent price (f10bf007), recorded market pin and 13 aliases
  (9398ea7b), pin guards and the mascot-rule fix (3385dbd7, f7eaaa9a, a389afef, 0ad1e461).
- NCAAB P1 shadow feature, inert (9efb85af, 50ad838f, d445f435); the coordinator ran the backfill: 1,419 boxes, 0 missing.
- Research (nothing served changed): spread v7 no market-relative skill (model-minus-market coefficient about -0.2); v7 shrink-to-market
  lambda 0, no challenger built; total v6 no proven edge, about 78% overs; rest/back-to-back and Elo blend dropped; injury P1 a small real
  signal, not tradeable; afternoon gap probably noise.


## 1. Suspected bad RAM (open, operator action)

- Three unexplained bugchecks with no driver frame: `0x139` 11-07, `0x133` 11-19, and `0x1a` MEMORY_MANAGEMENT
  (param `0x404`) 11-21 12:44. Plus single-bit flips in `market_quotes.db` (11-18) and python.exe crashes.
- Windows Memory Diagnostic ran after the 11-21 reboot and was **canceled** (event 1103 at 12:44:45), so there is
  still no completed RAM test. `bcdedit` needs an elevated shell; re-arm with `bcdedit /bootsequence {memdiag}` or run
  `mdsched.exe`, or use MemTest86 overnight (multiple passes).
- DIMMs: G.Skill F4-3200C20-16GVK (16 GB, CL20) mixed with 2 x Corsair CMK16GX4M2B3200C16 (8 GB, CL16); Windows
  reports 3200 MT/s at a configured voltage of 1.2 V, which is below the 1.35 V these XMP kits normally need. Cheap
  first test: disable XMP/DOCP (JEDEC speed) for a week, then test DIMMs one at a time.
- Checked 2026-11-22 after the 11-21 crash: full `PRAGMA integrity_check` on `ledgers.db` (1.5 GB), `runs.db`,
  `production.db`, `market_quotes.db` and `dashboard_cache.db` all return `ok`. Re-run after every crash; `quick_check` does
  not compare indexes.

## 2. Daily speed and exit-1 runs (landed 2026-11-22, quick-261122-spd; watch the first runs)

- **Exit-1 causes (runs.db 11-12 to 11-22, 3 of 91 daily runs): none is a code defect.** Low host memory (11-12, 11-13),
  native heap corruption in the ingest step (11-20), a host bugcheck (11-19): all section 1. "Zero exit-1 in a week" is not
  reachable in code while the RAM fault persists. No ingest retry was added: it would only turn a hardware fault green.
- **Timing (53 reports 11-15..11-22):** mean 1,086 s; capture pool 731 s (request-rate bound, not fixable here); forecast
  phase 284 s. The old 1,200 s figure was mostly sports now switched off.
- **Changed:** per-model xlsx appends spool to `<name>.xlsx.pending.jsonl` (fsync'd) and the workbook is rebuilt once when the
  daily deferral exits (estimated saving 100-150 s/run, not yet measured); `cli/event_horizon.py` skips NBA/NFL/WNBA/MLB-moneyline
  scoreboard tasks (and NBA/NFL/WNBA spread and total) when a well-formed scoreboard has no game left (saves about 15-20 s on
  non-game days). Fail-open: any fetch error or odd date means the task runs. NCAAF, MLB totals and NRFI stay ungated.
- **Verify after the first scheduled runs:** report keys `timing.event_horizon_probe_seconds` and `forecast_tasks_skipped_no_event`;
  `forecast_seconds` should drop versus the 284 s mean; no `*.pending.jsonl` left under `model_ledgers/` once a run ends.
- **Known limits:** the dashboard's direct xlsx read lags model-ledger rows until the run's flush; the startup fold covers
  `<data_root>/model_ledgers` and the ledger path's `model_ledgers` only; one empty-but-200 scoreboard would skip a league's
  tasks for that run (the 6-hourly cadence limits it). Batching `supersede_open_rows`/`restore_unreplaced_picks` was declined
  (about 7 ms/row; audit-first ordering).

## 3. Decisions recorded 2026-11-22 (operator said "go ahead"; every one is "leave as is", reversible)

| Item | Decision | Why |
|---|---|---|
| Non-binary terminal markets stay open; no age-out void | Leave as is. A hand-void handles a real non-binary settle. `portfolio/auto_buyer_ledger.py` (~2173) still books a push; leave. | A silent age-out void is how 207 rows got a wrong outcome. Revisit only if open-row count grows. |
| v9 unread/defaulted artifact keys | Leave logged and pinned (`tests/test_nba_v9_artifact_keys.py`). | v9 is not whitelisted; a new version needs a `model_promotion` run with evidence. |
| Paper quote age unbounded (`max_quote_age_seconds`) | Leave. | Paper picks use decision-time executable quotes; real-money path has its own freshness gate. |
| Auto-buyer live-order path gated only by saved `mode` (`paper`) | Leave. | Real-money execution is a separate gated path by operator rule; do not add a second switch silently. |
| NBA moneyline evidence label (`nba-elo-trend-lr-v5` is `historical_only`) | Leave `historical_only`; the whitelist entry stays inert. | Flipping to `predictively_qualified` is a governed config change and the replays show no NBA edge. Needs an explicit yes. |
| Calibration pipeline can change a served transform without a promotion record | Leave. | Serving already requires own-model fit provenance and >= 100 outcomes (quick-261112-11j). |
| NFL v7 evidence label / NFL Main follows artifact not registry; NFL totals in buyer | Closed: leave serving (operator directive 11-15). | Nothing comes off production. |
| NCAAF: 243 Main v4 rows on 16.2 arithmetic; ESPN-consensus rows in Main; Main totals | Leave. Rows are labelled `espn_consensus_indicative`. | Same directive. |
| NFL `nfl-moneyline-margin-v1` promotion | Not promoted. | Accuracy gain is the line inside the margin, not edge; needs Vincent's yes and `model_promotion promote`. |
| 205 voided esports rows (CS2 197, Dota2 7, LoL 1) | **Closed: the voids are correct, do not re-grade.** No alias, window or script change. | Investigated 2026-11-22: 162 of the 205 are BO3 `defwin` (forfeit) or `canceled` at the event time; Polymarket settles those at the last fair price, not to the walkover winner. 0 of 205 have exactly one unambiguous finished series (12h/24h windows). All 117 markets are `RESOLVED` with non-binary `settlementPx`; 8 control win/loss rows settled binary. |
| Push books 0U on a market that really settles at the last price (e.g. 0.52) | Open, small: grading those at `settlementPx` would be more faithful than 0U, but it adds a new result type to the ledger. Not done. | Only matters if paper PnL is ever reconciled against real fills. |

## 4. NCAAB

- Serving: moneyline `ncaab-moneyline-v7m`, spread `ncaab-spread-v7`, total `ncaab-total-v6` (buyer state blacklists v7 and v7m; the legacy global NCAAB buyer stays disabled by operator state; the cohorts in section 0 override it).
- **Addendum v4 scorecards read 2026-11-22** (22,947 D1 games with a closing spread, 2023-2026, leave-one-season-out; `outputs/ncaab/research_261120/`):
  **P1 player availability is DEV_ELIGIBLE** vs served v7: spread corr delta +0.0065 (K-adj CI +0.0013..+0.0121), margin RMSE -0.017 pt,
  moneyline log loss -0.00065 (K-adj CI -0.0011..-0.0002), cover log loss -0.0008 (K-adj CI includes zero). Still **no edge**: its
  corr with (result minus closing line) is +0.003 (CI -0.011..+0.018), closing-line RMSE 11.19 vs 11.44; the shuffled-outcome control
  degrades it (corr delta -0.019), as a clean control should. **P2 returning production is NOT_ELIGIBLE** (late-fold corr delta
  -0.0014; the RMSE and log-loss gains do not move corr vs the line). **P1 sealed confirmation read 2026-11-26: CONFIRMED**
  (2018-20 + 2022, pooled corr delta +0.0048, one-sided 95% lower +0.0021; 2022 alone -0.0008). Small accuracy gain, no edge: margin
  RMSE 11.276 vs v7 11.286 vs closing line 11.132. Next, only if wanted: walk-forward ablation of v7 + P1 and an operator promotion decision.
- Rollback: moneyline first (`model_promotion rollback --sport NCAAB --market moneyline`), then spread.
- Forward check: split on `COALESCE(json_extract(json_extract(decision_payload_json,'$.model_input_snapshot_json'),'$.features.margin_engine'),'v6')`; the v7 cohort includes `ncaab-moneyline-v7m` rows.
- Open: the ledger `model_probability` column is raw while the payload is served (readers fixed); check settled NCAAB rows carry close != decision price.

## 5. NBA v10 forward clocks (research only, nothing blocking)

- Weekly: `python scripts/nba_v10/g2_report.py` (G2: n=150 picks) and `python scripts/nba_v10/forward_report.py` (test A: 400 games per market; test B: 100 events). Both stay PENDING until their pre-registered n.
- Task `ModelPrediction-NbaPretipCapture` runs every 10 min, 11:00-02:00 ET.
- Open before 400 games: `forward_report.py` lacks the test-A paired player-minus-v9 slope (PREREG_FORWARD.md section 5); v10 spread rows carry a null `model_artifact_hash`; upcoming games are treated as regular season (fix before April); 2026 playoff games are missing from `nba_games_all.jsonl`.

## 6. NFL / NCAAF watch items

- NFL early-line log (`scripts/nfl_early_line_log.py`, run daily): score `data/research/nfl_early/early_lines.jsonl` against closing line and result once games settle (clean prospective test of the opener/line-move signal). CLV and opener tests become readable roughly 2026-12-07 to 2026-12-10.
- NCAAF: `cfb-structural-v5.2` champion since 2026-11-23 (v5 with totals shrunk to ~50%), v5 rollback. Owed (low): refresh the `calibration` block in `config/models/cfb-structural-v4.json`; `ELO_CONFIG["ncaaf"]` is dead code to remove when `elo_ratings.py` is next touched.
- **NEXT (operator-approved 2026-11-23): champion serving path for `cfb-structural-v7.1`** (NCAAF spread and moneyline; totals keep a shrink). The v7 family only prices Flat/research through `cfb_structural_v7_challenger.price_challenger_slate`, and `college_football.cfb_model` requires one artifact for all three markets, so this needs a v7.1-based champion artifact with a total shrink, Main gates, replay snapshots, `_SERVING_CLASSES`, the Main version list (`cli/forecast.py` ~5933), the buyer whitelist (both layers) and `model.yaml active_production_version`. Evidence: `outputs/ncaaf/cfb_v71_report.md` (vs v5 on the holdout: margin MAE -0.667, Brier -0.0079). Caveat: its CFBD inputs are current-revised, not as-published.
- NFL spread: `nfl-spread-structural-v7.2` champion since 2026-11-23 (slope 0.378 fitted on validation by operator exception, quick-261123-6q6); NFL spread Main picks effectively stop.
- **Watch (2026-11-23 promotions, quick-261123-2w2):** NCAAF total picks and NFL total Main picks should drop to near zero. A v5.2 total can still reach Main if the leaning side's ask is <= ~48c (lopsided book): 0 of 906 past v5 total decisions had such an ask. A nightly calibrator fitted on v5.2's ~50% totals could stretch them back out; check `data/calibration/models/cfb-structural-v5.2.total_calibrator.json` stays identity.

## Done when

Sections 1, 2 and 4 are resolved and sections 5 and 6 have no open item, then delete this file.
