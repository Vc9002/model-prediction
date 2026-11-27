# T1 executor notes (quick 261127-2zu, Task 1 only)

Started 2026-11-27 ~07:45 UTC (~02:45 ET). Operator asleep; conservative defaults, logged here.

## Binding operator rules (dispatcher + coordinator message)

- OPERATOR HARD RULE (coordinator, 2026-11-27): NO testing on settled 2026-27 games. Never read, join, print
  or score results/margins/totals/settled status/graded outcomes of any 2026-27 game, from any source, in any
  script, test, fixture or report. Every fit, screen, holdout and outcome-based statistic uses seasons before
  2026-27 only. 2026-27 data may be used only for outcome-free inventory (row counts, coverage dates) and, in
  Task 1 step 6, Polymarket bid/ask prices of pre-start rows (no status/resolution field). Any step needing
  2026-27 outcomes is skipped with "not run: operator rule, no tests on settled 2026-27 games". Written into the
  pinned rule file too.
- 2026-27 stays SEALED (protocol 261120). OUTCOME_JOIN_2027 = no.
- Task 1 is outcome-free until the rule + sha256 are committed.

## Interpretation decisions

1. "Outcome-free" = no TARGET-GAME outcome (own score, margin, total, result) on any library row, and no
   statistic relating any feature to any outcome. Prior-game box scores (strictly earlier Eastern dates) are
   point-in-time feature INPUTS, used in code only. On real data the build prints only counts, null rates,
   ranges; no RMSE/correlation/accuracy check on real data (no c_ppp-style `sanity`). Math is proven on
   synthetic fixtures. (Advisor-confirmed; the plan's own step order builds the library before the pin.)
2. Lock filter first: any record with season_year >= 2027 or Eastern date >= 2026-07-01 is skipped on its
   date/season fields BEFORE any event or score field is touched. Tested.
3. Live box trees `data/features/ncaab/boxscores` and `data/features/ncaab/player_boxes` are NOT read (they
   hold 2026-27 boxes). Team boxes come from the C1 cache (boxes_d1_2022_2026.jsonl.gz) and espn_boxscores.
4. Rule-before-build discipline: families/groups/grids drafted in the rule BEFORE the full build; after the
   build only mechanical fields are filled (split dates, coverage restrictions, price, measured counts).
5. One fixed value per open definition (no new grids): see rule JSON `fixed_definitions`.
6. cbbdata credentials absent (CBBDATA_API_KEY / USERNAME / PASSWORD not set): Torvik archive = DATA-GAP, no
   login attempted. Barttorvik: no request sent at all.
7. Commit trailer: dispatcher said `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>` exactly; branch
   history mixes Sonnet/Opus. Using the dispatcher's exact line.
8. `outputs/ncaab/research_261120/P1_player_availability/confirmation_v5_preds.jsonl` is ANOTHER SESSION'S
   UNTRACKED file; it is the 2019/2020/2022 served-baseline source. Read only; sha recorded in the manifest.
9. Dirty-file sha snapshot (128 files) taken before any write: scratchpad dirty_before.sha.

## Stage log

- [x] 1a (2026-11-27 ~08:40 UTC): FEATURE_INVENTORY.md, SOURCE_REGISTER.md written; price assumption computed
  (`build_library.py price`, gitignored data/research/ncaab_market/feature_lab_261127/price_assumption.json):
  first pre-start near-line two-sided side per contract, 26 date dirs 2026-11-02..11-27; median ask 51.0c,
  p75 53.0c, median bid 49.0c for spread (2,558 sides), total (3,251) and moneyline (218); taker price
  51.0c + fee 1.749c = 52.749c; maker reference 49.0c, zero fee. 2026-27 Polymarket PRICES were read (no
  outcome, status or resolution field).
  CBBD calls: 7 probes + 12 season pulls (teams/roster + rankings, 2019-2026 cohort seasons) = 19 of 100;
  2,731 remaining. cbbdata: 0 calls (no credentials). N14 dropped (CBBD coaches 404). N13 (height + tenure
  with program) and N15 (AP poll points) retained pending the 90% coverage rule.
  ESPN terms (Disney ToU clause x) restrict automated extraction: NEW bulk ESPN backfills (PBP, predictor)
  labelled EXCLUDED-TERMS pending operator decision. Surface to orchestrator.
- [ ] 1b: tracer (2019) running; then full library, rule pin, verify-pin -> commit

## Decisions added in 1a/1b

10. Rule ranking inside a shortlist cell uses improvement / bootstrap SE (cells mix MAE and Brier metrics);
    the plan's "point improvement" wording is ambiguous for mixed-metric cells. Logged as a deviation.
11. Target (a) moneyline cell: V10-moneyline plus spread-market candidates re-scored on moneyline Brier (same
    fit, not a new screen test); holdout stays protected by the fixed K_h = 15 Bonferroni.
12. ALREADY-TESTED candidates at the holdout use alpha 0.05 / (15 + prior K of their market) (charging rule).
13. One fixed value per open definition (rule `fixed_definitions`): lambda_base 3, V9 g0 10, N9 EWMA half-life
    5 games, close game |margin| <= 3 with a 4-game .500 prior, rest "no previous game" -> 7+ bucket, V4 prior =
    current-conference mean of prior-season final margin ratings, prior season for 2022 = 2021,
    high-major = top 7 conferences by prior-season mean rating, D1 = >= 8 completed scoreboard games.

## Resume point

If interrupted: run `build_library.py build` (resumable per-season caches under
data/research/ncaab_market/feature_lab_261127/cache/<code-sha>/), then `pin`, `verify-pin`, the Task 1 tests,
ruff, then commit the eight owned files by explicit pathspec.
