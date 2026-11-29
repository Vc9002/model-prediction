---
phase: 261129-l0u-pre-registered-single-read-of-fable-idea
plan: 01
subsystem: ncaaf-research
tags: [ncaaf, pre-registration, single-read, lagged-market-gap, v5-stack, accuracy]
requires:
  - ncaaf-research-model-261128 (spec 7c8904f5, predictions_2025_2026.jsonl)
provides:
  - pre-registered 2025 verdicts for Fable ideas 1 and 2 (idea 1, idea 2 alone, idea 1+2)
  - in-repo regenerated 2018-2024 table, harness, tests, pins, result and report
affects: [docs/ROADMAP.md research items (orchestrator)]
tech-stack:
  added: []
  patterns: [pin-then-read, one-read season_set claim, mutation-proofed leak tests]
key-files:
  created:
    - scripts/ncaaf_research/model_261128/nf_fable.py
    - scripts/ncaaf_research/model_261128/nf_fable_pin.py
    - scripts/ncaaf_research/model_261128/nf_fable_report.py
    - scripts/ncaaf_research/model_261128/fable_spec_261129.json
    - scripts/ncaaf_research/model_261128/addendum_fable_261129.json
    - tests/research/test_ncaaf_model_261128_fable.py
    - outputs/ncaaf/model_261128/fable_261129/result_fable_261129.json
    - outputs/ncaaf/model_261128/fable_261129/report_fable_261129.md
  modified:
    - outputs/ncaaf/model_261128/read_log.jsonl
decisions:
  - "Idea 1 KILLED, idea 2 alone KILLED, idea 1+2 SURVIVES on the pinned rule (see table)"
  - "nf_report.py left untouched; errata table carried in the new report"
status: complete
actuals:
  tokens: 36000
  tasks: 3
  commits: 6
plan_head_before: 734def45f5761ded605b81a7ebf9be593600facb
plan_head_after: the read commit (the commit that adds this file)
---

# Phase 261129-l0u Plan 01: Pre-registered single 2025 read of Fable ideas 1 and 2 Summary

One guarded 2025 read of the lagged market-gap correction (idea 1), the v5 stack (idea 2) and their combination; only the combination clears the pinned kill rule, and its lower bound is 0.0136 MAE points.

## Result (season 2025, 934 base games, 90% bootstrap by game, 2000 resamples, seed 0)

| test | paired MAE gain | 90% interval | verdict |
|---|---|---|---|
| I1M margin, idea 1 | +0.1061 | [-0.0017, +0.2149] | KILLED |
| I1T total, idea 1 | +0.0245 | [-0.0790, +0.1374] | KILLED |
| I2M margin, idea 2 | +0.0118 | [-0.0999, +0.1239] | KILLED |
| I12M margin, idea 1+2 | +0.1587 | [+0.0136, +0.2964] | SURVIVES |

Idea-level: idea 1 KILLED (both components fail; I1M misses by 0.0017), idea 2 alone KILLED, idea 1+2 SURVIVES. Four intervals, no multiplicity correction.

Base 2025 accuracy: margin MAE 12.4377, total MAE 12.8382 (equals result_261128.json 2025 new/all within 1e-9, n 934). I12M margin MAE 12.2790; the ESPN close is 11.8977 on 924 lined games (reference only). Tripwire not hit. Descriptive buckets, cluster-by-date intervals, per-arm accuracy and the secondary plain record are in `outputs/ncaaf/model_261128/fable_261129/report_fable_261129.md`. Secondary record (not a criterion, assumed 50 cent price): spread base 470-454-0 (+16.00 U), I1 488-436-0 (+52.00 U), I2 465-459-0 (+6.00 U), I12 478-446-0 (+32.00 U); totals base 463-468-0 (-5.00 U), I1 and I12 454-477-0 (-23.00 U).

Frozen coefficients (2018-2024, 5,952 rows): I1M b 0.605394; I1T b 0.749360; I2M [-0.436224, -0.342313, 0.495643]; I12M [-0.447812, -0.306328, 0.441931, 0.523487].

## Commits and pins

- T1 archive, table, harness, rehearsal: 8faff037
- Commit A (tests, read command): 216375d2
- First pin: 96b7df71 (spec 3bf8dad8..., addendum 0244f6fb...), superseded before any read
- Commit A2 (count and text fixes, decoupled tests): 5088b73b
- Final pin: cabcee4e (spec 3bf8dad8d3e88c4fa33175df1e3d64da59685b2983906f5e820de6295221d70e, addendum 7a5416e4f514e707a20ca89974558d61773868f56710c10c362133de5a847fc4)
- Read commit: the commit that adds this file
- Read-log row: season_set fable_ideas_2025_261129, 2026-11-29T21:05:03+00:00, head cabcee4e, appended before any sealed load; the sealed_2025_2026 row is preserved. The read ran once with no errors.

## Deviations from Plan

1. **[Rule 1 - Bug] First pin superseded.** Review before the read found (a) `candidate_counts_outcome_free` counted FBS-FCS twice (252 vs the true 126; key collision between the Fable bucket and game_class), (b) a garbled bootstrap sentence in the rule text, (c) the four tests were built in one expression so one empty arm could drop the others. Fixed in 5088b73b, spec sha unchanged, re-pinned in cabcee4e while the read log still held one row.
2. **Trailer.** Commits carry `Co-Authored-By: Claude Sonnet 5.5` per the session attribution reminder instead of the plan's Opus 5.5.
3. **Clarifications pinned before the read** (RULES_VERBATIM): accuracy arm definitions (I2 keeps the base total, I12 uses the I1T total, both scored on v5-available games with base_v5 alongside), games ordered by (et_date, kickoff_utc, event_id) before resampling, lined = has a spread close.
4. **Equivalent mutants.** Because the admission rule has overlapping guards, mutating only the strict date check or only the kickoff lag left the invariance tests green; added isolating unit cases so each guard is proven alone (verified by mutating the source: each single-guard mutant fails `test_admitted_earlier_rule`; the combined mutant fails three tests).
5. **Archive line endings.** The three `.out` files had CRLF originals; git stores them LF-normalised (autocrlf), so committed blobs equal the `sha256_lf_normalised` in PROVENANCE.json, not the original-byte sha. Working-tree bytes equal the originals.
6. `rehearsal_2024.md` is regenerated by the pre-read `rehearse` and now would render the pin table; it was restored to the T1 version so the read commit stays at the plan's paths. The pre-commit hook briefly stashes and restores other sessions' unstaged files during each commit.

Reproduction: all Fable walk-forward point values (2021-2024) matched with the pinned admission rule directly; no sequential-admit diagnostic was needed. The regenerated 2018-2024 table equals Fable's scratchpad table on all 17 fields (0 mismatches, 0 team-id disagreements); two table builds were byte-identical.

## Open risks and disclosures

- **Serving line-source parity: RISK_OPEN_UNTESTED.** Coefficients are fitted on ESPN consensus closes; a served version would use another line source; no overlap window outside sealed 2026 exists to test it.
- Not a fresh holdout: 2025 base accuracy was read on 2026-11-28; the v5 constants were chosen with sight of 2016-2025 (I2M and I12M optimistic); the base heads are two seasons ahead on 2025; the design is exploratory (Fable ran 14 walk-forward tests, chose k = 2 with sight of 2021-2024).
- The I12M survival rests on a lower bound of +0.0136 and is mostly H1 and gp3-5 (descriptive); H2 gain is +0.0368 with an interval spanning 0.
- nf_report decision: its LF sha 640bf8e3... equals the value recorded in addendum_compare_261128.json and the committed report still prints the buggy cell, so nf_report.py is byte-identical and the report carries the errata table (M2, M3, M4, M8, T2 print another arm's value; 0.0005 shown as 0.001; decisions unaffected).
- 2026 was never read. Task-observer observation 258 logged (mutation proofs on redundant guards).

## Known Stubs

None.

## Self-Check: PASSED

Files verified present: nf_fable.py, nf_fable_pin.py, nf_fable_report.py, spec, addendum, test file, result, report. Commits 8faff037, 216375d2, 96b7df71, 5088b73b, cabcee4e are ancestors of HEAD. verify-pin, nf_spec verify-spec and nf_compare verify-pin are ok; 36 tests pass; ruff clean.
