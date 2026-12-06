---
phase: quick-261127-3kq
plan: 1
subsystem: ncaaf-research
tags: [ncaaf, research, feature-lab, structural, walk-forward, prior-seasons-only]
requires:
  - phase: quick-261123-6q5
    provides: v7.2 artifact and champion path (read-only, untouched)
provides:
  - prior-season guard, guarded loaders and outcome join (ncaaf_common_261127)
  - data inventory, feature inventory, source register, historical baseline card
  - feature-lab validation screen (K 71) and one-shot holdout (K_h 15)
  - structural card (16 prior-season verdicts, maker vs taker, outcome-free 2026 quote counts)
  - phase-1 synthesis, Holm over 31 tests, one next step
affects: [ncaaf, cfb-structural-v7.1, cfb-structural-v7.2, auto-buyer-quote-matching]
actuals:
  tasks: 4
  commits: 8
tech-stack:
  added: []
  patterns:
    - "Prior-season guard: season <= 2025 AND kickoff < 2026-08-01, guarded loaders, join_outcomes raises on current season"
    - "Canonical-JSON rule sha pinned and committed before any outcome join; one logged holdout read per rule"
key-files:
  created:
    - outputs/ncaaf/ncaaf_improvement_phase1_261127.md
    - outputs/ncaaf/baseline_261127/baseline_card.md
    - outputs/ncaaf/feature_lab_261127/feature_lab_card.md
    - outputs/ncaaf/structural_261127/structural_card.md
    - scripts/ncaaf_research/FEATURE_INVENTORY_261127.md
    - scripts/ncaaf_research/SOURCE_REGISTER_261127.md
  modified: []
key-decisions:
  - "Nothing beat the close: 0 GO-PROVISIONAL across all betting cells and 16 structural rules"
  - "a_spread IMPROVES-MODEL-PROVISIONAL via V6 only: calibration of v7.1 cover probability toward 50% at the close, not a better forecast and no edge"
  - "Next step departs from the plan's mechanical rule 1: no v7.1+V6 challenger; instead the Odds API historical backfill (2020-2025), operator decision on terms and cost first"
  - "No served, promoted, config or calibrator change; v7.1/v7.2 promotion stays the operator's governed decision"
requirements-completed:
  - Q261127-F-PRIOR-SEASONS-ONLY
  - Q261127-F-INVENTORY-AND-BASELINE
  - Q261127-F-NEW-AND-IMPROVED-FEATURES
  - Q261127-F-STRUCTURAL
  - Q261127-F-SYNTHESIS
completed: 2026-11-27
status: complete
---

# Quick 261127-3kq: NCAAF model improvement phase 1 Summary

**No new or improved feature made v7.1 a better forecaster, and nothing beat the ESPN close net of fees. The single
holdout pass (V6) only shrinks v7.1's cover probability to about 50% at the close.**

Date: 2026-11-27. Research and docs only. Prior seasons 2016-2025 only, under the operator's hard rule. No serving,
promotion, config, calibrator, ledger, quotes-db, auto_buyer_state or runtime-root write.

## Task Commits

| Task | Commits | What |
|---|---|---|
| T1 inventory and baseline | 8e9221de (guard), d937edd8 (pin, rule `b7b84bb9a994`), 70f98534 (card, OK) | prior-season guard, inventories, source register, v5.2 and v7.1 vs the ESPN close |
| T2 feature lab | 244171d3 (pin, rule `ab1c496a81b9`), b9c3ec03 (results, OK) | 71-test validation screen, one holdout read, K_h 15 |
| T3 structural | 7c94421d (pin, rule `cded4f8ec9c9`), 23bf8e7f (card, OK) | 16 rules, maker vs taker, outcome-free 2026 quote counts |
| T4 synthesis | this commit | `outputs/ncaaf/ncaaf_improvement_phase1_261127.md`, this SUMMARY |

## Verdicts

| Stream | Verdict |
|---|---|
| A baseline (K 0) | descriptive. v7.1 beats v5.2 by 0.4535 [0.2222, 0.6718] margin-MAE points on validation. Both trail the close (v7.1 +0.4411 spread, +0.3722 total), and both trail the CFBD opener too. |
| B a_spread | IMPROVES-MODEL-PROVISIONAL (V6 cover Brier +0.0086 [0.0035, 0.0144]; mean distance from 50% 8.1 to 0.7 points; calibration only). V2 and N4 are NO-IMPROVEMENT. |
| B a_total / a_moneyline | NO-IMPROVEMENT / NO-IMPROVEMENT |
| B b_spread / b_total | NO-GO / NO-GO (nothing passed the validation screen) |
| C (16 rules) | 0 GO-PROVISIONAL, 11 NO-GO, 5 INSUFFICIENT-N; MDE 12-58 ROI points |

- Holm over 31 (15 holdout slots + 16 Stream C): only a_spread V6 survives, with adjusted p 0.031.
- Holdout gap on identical rows:
  - margin MAE: v7.1 12.2441, v5.2 12.7676, close 11.8115;
  - total MAE: v7.1 12.8061, v5.2 12.9226, close 12.5849.

## Next step

On the prediction side: none, because the market is efficient to our data. The most promising untested source is a
prior-season (2020-2025) backfill of timestamped multi-book lines from The Odds API. Its expected value is low.

First operator action: read The Odds API terms page, then decide yes or no on one month of a paid tier ($59 for
100K credits or $119 for 5M). The credits are sized in a pinned rule before any spend.

## Open item

Polymarket `market_type` pools full-game markets with half, quarter and team-total families. Whether live
serving-side quote matching separates them is unchecked.

## Verification

- **Plan T4 verify** (`.venv/Scripts/python -c ...` over the report headers, the three prior_season_audit outcome
  joins, the rule shas and the statuses) printed:

  ```
  ok ['OK', 'OK', 'OK']
  ```

- **American-odds grep.** The pattern `(^|[^0-9.,])[+-][1-9][0-9]{2}([^0-9.%]|$)` and a case-insensitive "american"
  search over both files returned no match.
- **Isolation.** Task 4 opened no database and read no outcome. It committed with `git commit --only` and the two
  paths; `git show --stat HEAD` lists only those two files.
- **Not checked.** `commits: 8` in the frontmatter is a hand count of this plan's commits on a branch shared with
  other sessions, not a measured rev-list.

## Deviations

- The next step departs from the plan's mechanical rule 1 (no v7.1+V6 challenger).
- Holm puts the 11 empty holdout slots at p = 1, which is the card's convention.
- Screen K is 71, not 75 (N8 dropped).
- The 23bf8e7f commit message has a count erratum (correct: 11 NO-GO, 5 INSUFFICIENT-N).
- Upstream disclosures T1 D15, T2 D8/D22/D25/D27 and T3 D9/D15/D16/D18 are listed in the report's Deviations
  section.
- Commit trailers use the harness line (Claude Opus 5.5), not the orchestrator's Sonnet 5.5.
- The task-observer skill was not invoked.

## Auth gates

None.

## Known Stubs

None.
