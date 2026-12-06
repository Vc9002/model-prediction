# T3 notes (quick-261127-2zu Task 3, uncommitted progress log)

## Operator decisions in force (operator asleep; conservative defaults)
- OUTCOME_JOIN_2027 = NO. 2026-27 sealed (protocol 261120).
- OPERATOR HARD RULE (coordinator message, overrides plan): NO testing on settled 2026-27 games. Never read,
  join, print or score results/margins/totals/settled status/graded outcomes for any 2026-27 game (ledger,
  ESPN archive, anywhere). Outcome-based statistics use seasons before 2026-27 only. For 2026-27 rows only
  outcome-free quantities (ask vs fair gap, CLV vs close-fair, maker-fill, coherence); never filter or split by
  settled status or result. Realised-ROI fields: "not run: operator rule, no tests on settled 2026-27 games".
  Written into the pinned rule file too.
- Rule pinned + sha256 committed before any outcome join (even historical seasons).
- ESPN extension = NEW files only; paced single worker, generic UA.

## Consequences decided
- First-sighting keys: do NOT call load_rows / load_event_context (they read scores, status, result). Own
  mode=ro query selecting only key fields (model, market, selection, line, edge, ask, created_at, event_id,
  provenance) plus an archived-flag for the collision exclusion. No status/result/score columns read.
- ESPN extension scoreboard: own slim parser that never reads score / statistics / completion fields. Odds are
  fetched for every scheduled event in the window regardless of state.
- Historical scoreboards: 2026-27 records are dropped by date before any event field is parsed.
- Auto-buyer ledger maker check: whitelist of fee/fill fields only; no status/pnl/result read.

## Progress
- [x] ESPN ext fetched 2026-11-02..26: 1,451 scheduled events, 1,134 rule-1 lined (spread+total, open+close), 1,048 ML decimal.
- [x] Pin commit a5258d62 (rule sha b7946dc8...), before any outcome load.
- [x] pm_gap run: all three markets NO-GO (CLV negative); results commit 5aa02aaa.
- [x] tests 58 passed in ~1 s; ruff check + format clean.
- Scoped proof: src/ tests/ config/ dirty-file sha256s unchanged (baseline in scratchpad t3/).

## Decisions / deviations logged
- Did not call load_rows/load_event_context (they read scores/status/result); own named-column query.
- cell_stats import dropped (ROI not run).
- Post-hoc descriptive additions: re-oriented key pass (157 neutral-site keys have ledger home/away reversed vs
  ESPN; all neutral), tight-pair and crossed-book coherence counts, two-sided-mean note, fee-page banner note.
- Fee page probe (1 GET) snippets were raw HTML; banner: "70% API taker rebate through Dec 31"; no re-fetch.
- Commit trailer: dispatch's Sonnet trailer used (harness reminder says Opus); reported.
