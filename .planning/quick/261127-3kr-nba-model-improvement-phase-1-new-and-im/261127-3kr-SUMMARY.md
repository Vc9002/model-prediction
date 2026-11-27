---
phase: quick-261127-3kr
plan: 1
subsystem: nba-research
tags: [nba, feature-lab, walk-forward, holdout, holm, polymarket, stale-line, research-only]

requires:
  - phase: quick-261127-2zu / quick-261127-3kq
    provides: the NCAAB / NCAAF phase-1 lab pattern (guarded outcome join, pinned rule sha, one-shot holdout)
provides:
  - prior-season baseline of v9 / v9.2 / lr-v5 against the close, with an outcome-free 2026-27 ledger inventory
  - NBA PIT feature library (ladder V1-V10, groups N1-N12, J1 / J2) with a pinned rule, validation screen and one-shot holdout
  - Stream S structure card (S1, S2 spread, S2 total) plus outcome-free current-season execution descriptives and capture designs
  - phase-1 synthesis with verdicts, a Holm table over 18 tests and one next step
affects: [nba-v9, nba-v9.2, nba-lr-v5, nba-anchor-v10, polymarket-capture, auto-buyer]

actuals:
  tokens: 228521   # chars/4 over the added lines of this plan's 9 task commits plus the two Task 4 files
  tasks: 4
  commits: 11      # this plan's commits by hash (9 for T1-T3 plus 2 for T4); not a branch rev-list, other sessions' commits interleave; no plan_head_before / plan_head_after for the same reason

tech-stack:
  added: []
  patterns:
    - "single guarded outcome join (assert_prior_season + prior-season-only scoreboard) with an audit in every result JSON"
    - "rule JSON + sha256 committed before any outcome join; one logged holdout read"

key-files:
  created:
    - outputs/nba/nba_improvement_phase1_261127.md
    - .planning/quick/261127-3kr-nba-model-improvement-phase-1-new-and-im/261127-3kr-SUMMARY.md
    - outputs/nba/lab_261127/ (baseline_card.md, baseline.json, inventory.json, base_manifest.json, library_manifest.json, shuffled_plumbing.json, validation_screen.json/.md, holdout.json, read_log.jsonl, feature_lab_card.md, structure_card.json/.md)
    - scripts/nba_research/lab_261127/ (lab_common.py, inventory.py, build_base.py, baseline.py, features.py, evaluate.py, structure.py, three rule JSONs + sha256, DATA_INVENTORY.md, SOURCE_REGISTER.md, FEATURE_INVENTORY.md)
    - tests/research/test_nba_lab_base_261127.py, test_nba_lab_features_261127.py, test_nba_lab_structure_261127.py
  modified: []

key-decisions:
  - "Nothing beat the line: v9 / v9.2 / lr-v5 trail the close in every prior-season window, and no candidate improved them or produced a fee-netted edge"
  - "a|cover|V10 passes only as a logit-slope calibration of v9's cover probability to about 50% (Brier 0.2657 to 0.2501); labelled IMPROVES-MODEL-PROVISIONAL, not a better model, no serving change recommended"
  - "S2 total VALUE-CONFIRMED on teamrankings history only (54.4%, K_S bound 53.2% vs 52.25%); not actionable: the Polymarket premise is untested"
  - "Next-step rule 1 declined as a recorded deviation; rule 3 gives the synchronized 5-min pre-tip DraftKings + Polymarket capture as a proposal only"
  - "Holm over m = 18 (14 empty holdout slots at p = 1): S2 total 0.0008, a|cover|V10 0.0042, S2 spread 1, S1 1"

patterns-established:
  - "Synthesis reads committed cards only; the only arithmetic is Holm over pinned p-values"

requirements-completed:
  - Q261127-NBA-CURRENT-SEASON-BAN
  - Q261127-NBA-BASELINE-INVENTORY
  - Q261127-NBA-IMPROVE-EXISTING
  - Q261127-NBA-NEW-FEATURES
  - Q261127-NBA-STRUCTURE
  - Q261127-NBA-SYNTHESIS

duration: about 1h50m (plan wall, 03:16 to 05:10 ET); Task 4 about 15 min
completed: 2026-11-27
status: complete
---

# Quick 261127-3kr: NBA model improvement phase 1 Summary

**Nothing beat the line on prior seasons: v9, v9.2 and lr-v5 trail the close everywhere, 91 screened candidates
produced no forecast improvement and no fee-netted edge, the only model "pass" is a shrink of v9's cover probability
to 50%, and the only structural lead (S2 total stale-line value, 54.4% on 2016-17 to 2022-23 history) rests on an
untested Polymarket premise.**

## Performance

- Duration: about 1h50m for the plan (Task 1 03:16-04:01, Task 2 04:14-04:54, Task 3 to 04:34, Task 4 to about
  05:10 ET).
- Tasks: 4 of 4.
- Files: 2 written by Task 4; 30+ across the plan (see key-files).

## Verdicts (from the synthesis)

| Stream / cell | Rule sha (12) | Verdict |
|---|---|---|
| B improve-our-model, spread | `9b248c3c8e9a` | IMPROVES-MODEL-PROVISIONAL (V10 cover calibration only) |
| B improve-our-model, total | `9b248c3c8e9a` | NO-IMPROVEMENT |
| B improve-our-model, moneyline | `9b248c3c8e9a` | NO-IMPROVEMENT |
| B edge vs line, spread | `9b248c3c8e9a` | NO-GO |
| B edge vs line, total | `9b248c3c8e9a` | NO-GO |
| S1 ML vs spread coherence | `a46f84a644ab` | NO-GO (-4.8% [-9.2%, -0.3%]) |
| S2 stale line, spread | `a46f84a644ab` | NO-GO (53.3%, K_S bound 51.7%) |
| S2 stale line, total | `a46f84a644ab` | VALUE-CONFIRMED (54.4%, K_S bound 53.2%; not actionable) |

GO-PROVISIONAL 0, INSUFFICIENT-N 0. a|cover|V10 is PROVISIONAL (holdout windows read before, close has no capture
time, no forward window under the ban). S2 total is capped at VALUE-CONFIRMED by its untested Polymarket premise.

## Exact next step

Prediction side: none (the market is efficient to our data). The one step is a PROPOSAL: the synchronized 5-minute
pre-tip DraftKings + Polymarket ladder capture, a price-only, outcome-free test of whether Polymarket still offers
the pre-move price after a book moves. First operator action: decide the DraftKings line source (the existing ESPN
capture under the Disney terms flag, or a licensed feed such as The Odds API after reading its terms). Nothing is
built, scheduled or bought before that.

## Commits (this plan, by hash)

| Task | Commit | Message |
|---|---|---|
| 1 | 0fea3294 | pin baseline rule, outcome-free inventory and base tables |
| 1 | 70aeaaac | prior-season baseline of v9 / v9.2 / lr-v5 against the close |
| 2 | faa59819 | pin feature-lab rule, PIT feature library and inventory before any outcome join |
| 2 | 78dc3521 | amend feature-lab rule before any real outcome join: plumbing target and market grouping |
| 2 | d50353d5 | amend feature-lab rule: V10 cover / over plumbing permutes the residual |
| 2 | d6f3eaa5 | feature-lab evaluator and its tests, committed before any real outcome join |
| 2 | 39d54ff8 | feature-lab plumbing, validation screen, one-shot holdout and card |
| 3 | 349939c1 | pin Stream S structure rule before any outcome join |
| 3 | 71164ece | Stream S structure card |
| 4 | 6737aa98 | docs(nba-research): phase 1 synthesis and verdict (quick-261127-3kr T4) |
| 4 | (fix-up commit) | docs(nba-research): phase 1 synthesis fix-ups: S2 limit attribution, status counts, descriptive wording (quick-261127-3kr T4) |

## Verification (Task 4 verify, real output)

```
$ .venv/Scripts/python -c "...required headers, no signed three-digit token, SUMMARY exists..."
ok
$ .venv/Scripts/python -c "...three outcome_join_audit blocks..."
ok season ban held in all three result files
$ .venv/Scripts/python scripts/nba_research/lab_261127/lab_common.py guard-selftest
guard-selftest ok: synthetic 2026-27 rows refused, 2025-26 row accepted
```

Audits: baseline.json 14,519 joins, holdout.json 10,749, structure_card.json 19,670; all max ET date 2026-04-12,
max season 2026; `current_season_outcome_joins` 0.

## Groups dropped before the pin

- N13 stint-level lineup RAPM / on-off: stints NOT-BUILT in Task 1 (gate fails closed).
- N14 external preseason win totals: DATA-GAP (Basketball-Reference terms unreadable).
- Partial: N7 travel km (arena source refused; schedule-only parts kept). Coverage restrictions: N1-N4 and N9 from
  2018-19 (Task 1 box defect set to missing), N11 from 2021-22.

## Deviations from Plan

- First-sighting ROI on 2026-27 rows not run (operator hard rule); replaced by the outcome-free inventory and the
  prior-season replay.
- Target (a) used the fallback branch (parity FAIL, T1 D11); the lab B0 sits behind served (spread -0.094, total
  -0.614 MAE on validation), so "no improvement" does not show the groups add nothing to v9.
- Feature-lab rule amended twice before any real outcome join (T2 D12); evaluate.py committed before the real join
  (T2 D15); J1 ablations read holdout outcomes for non-shortlisted models, descriptive (T2 D17).
- Task 1 base-table defect (173 all-zero player_sum rows; misaligned 2017-18 TOV / STL / BLK / PF) set to missing in
  Task 2, not fixed in Task 1 files (T2 D6).
- Structure card p-values added after the run as reporting-only normal approximations (T3 E14); used in the Holm table.
- Next-step rule 1 (shadow challenger "v9 + V10") declined in the synthesis: V10 is a near-constant 50%.
- Holm: 14 empty holdout slots at p = 1 by convention.
- Commit trailer: the brief's `Claude Sonnet 5.5` was used, not the harness's Opus 5.5 (T1 D8, T2 D11, T4 F8).
- STATE.md / ROADMAP.md / requirements were not updated by the executor; the orchestrator owns them.

## Auth gates

None.

## Known stubs

None.

## Threat flags

None. No new network endpoint, auth path or schema; no write under src/, config/, calibrators,
auto_buyer_state.json or the runtime root.

## Self-Check: PASSED

- FOUND: outputs/nba/nba_improvement_phase1_261127.md
- FOUND: .planning/quick/261127-3kr-nba-model-improvement-phase-1-new-and-im/261127-3kr-SUMMARY.md
- FOUND (ancestors of HEAD): 0fea3294, 70aeaaac, faa59819, 78dc3521, d50353d5, d6f3eaa5, 39d54ff8, 349939c1, 71164ece
- Rule stamps match result JSONs: 9b248c3c8e9a (holdout.json), a46f84a644ab (structure_card.json); read_log.jsonl 1 read.
