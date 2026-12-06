# T1 execution notes (quick-261127-3kr Task 1) — uncommitted

Operator asleep; conservative defaults, each logged here.

## Decisions

- D1 Line source for the lab = Kaggle archive (`nba_closing_lines_2007_2026.jsonl`), converted to the harness
  convention (`home_margin_line = -home_spread`). On the 2,811 cached-harness overlap rows, 2,798 lines match
  exactly; 13 rows differ (12 margin / 10 total, different numbers, never sign flips). In every one the archive
  agrees with the ESPN book-median close within 0.5, the cached `data/odds/.../nba_closing_lines_2024_2026.jsonl`
  does not. Classified SOURCE-MISMATCH (not a convention bug); probability parity is computed on exact-line rows
  only, mismatches reported. Deviation from "lines must match exactly": the convention is proven exact on 2,798.
- D2 Cohort = scoreboard_index regular-season, season_year 2018-2026, both team ids <= 30, with an archive line:
  STD 10,749 + CC (NBA Cup final) 3 = 10,752 (matches planning count). ALLSTAR 14 and 3 STD non-NBA excluded.
- D3 Replay history mirrors production FeatureStore filtering (it drops competition_type ALLSTAR/EXHIBITION but the
  index uses "EXH"; preseason is dropped by season_type anyway). Not "fixed".
- D4 Parity order: (1) wiring check on a production-history root (prod games.jsonl filtered to season_year <= 2026)
  for 3 cached dates, expect ~0 diff; (2) deep-history replay of the overlap window only (2024-01-29..2026-02-22,
  incl. playoff/play-in ids present in the cache); (3) on FAIL, one retry with season_year >= target-2 window;
  (4) neither passes -> fallback. Full 9-season replay runs only with the deciding variant.
- D5 Moneyline close source precedence: archive `ml_devig_prob_home`, else ESPN `selected.close_ml_devig_home`;
  else not computable for that game.
- D6 Production-root runs use a filtered copy of production games.jsonl (season_year <= 2026) under
  data/research/nba_lab_261127/prod_root, never the live file with 2026-27 rows.
- D7 Stint extraction is attempted last, time-boxed; NOT-BUILT is recorded in the manifest at commit 1 if not done.
- D8 Commit trailer: task brief demands `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>`; harness
  reminder says Opus 5.5. Followed the task brief verbatim; flagged in the handback.

- D9 inventory SQL also reads payload home_team / away_team (not outcome fields; needed to orient the snapshot
  long/short ask for spread and moneyline). Logged as a deviation from the column list.
- D10 Cohort is 10,749 (3 archive rows lack a spread); split exact = validation 2023-01-05, holdout 2024-12-03
  (planning estimate 2023-01-11; chronological_split semantics recomputed exactly).
- D11 Parity: wiring PASS; deep FAIL (margin p95 1.31 > 1.0, total median 0.55 > 0.5); window FAIL (margin p95
  1.34). target_a_branch = fallback. Built served_prod_rows (cached 2,811 + prod-root replay 2026-02-23..04-12, 375).
  Full 9-season replay run with deep history, labelled parity-FAIL.
- D12 Source register: Wikipedia refused the generic UA (403, twice) -> arena km DATA-GAP (N7 schedule-only).
  Sports-Reference terms and bot-policy pages returned 403 -> terms UNVERIFIED; no further fetch (N14 dropped).
  Referee assignments page states "posted at approximately 9:00am ET each game day" (N12 gate input).
  ESPN (Disney) terms prohibit automated extraction: flagged for the operator (held data used, no new capture).
- D13 Stints: NOT-BUILT (capacity; N13 gate fails closed).
- D14 Research box files with an empty team-statistics block (173 events) use the research player box sum
  (box_source = player_sum).

- D15 baseline.py is committed in commit 1 (not commit 2): the test file imports it and it pins the scoring code
  before any real outcome join. Commit 2 = baseline.json + baseline_card.md (+ any code fix, visible as a diff).
- D16 G1 target sources: 13.967 / 18.183 from G1.md; 14.591 from V91_ABLATION.md (v9 val 762 row).
- D17 Dry run: baseline.build / render_card ran on real served rows with FABRICATED scores (scratchpad script);
  no real outcome joined before commit 1.
- D18 Task 3 text hardcodes "2023-01-11 on" for S1; Task 1's exact split (validation 2023-01-05) supersedes it.

## Progress / resume point

- COMPLETE. Commit 1 0fea3294 (rule pinned, sha 6ff34210f65a...), commit 2 70aeaaac (baseline.json + card).
- G1 gate PASS (13.9668 / 18.1828 / 14.5906 on 762). outcome_join_audit 14,519 joins, max 2026-04-12, seasons 2018-2026.
- Dirty-file check: 128 of 136 other-session files unchanged; 8 changed by concurrent NCAAB/NCAAF sessions
  (their notes, plans, pm_gap and feature_lab files; another session committed 82b267ed meanwhile); none touched here.
