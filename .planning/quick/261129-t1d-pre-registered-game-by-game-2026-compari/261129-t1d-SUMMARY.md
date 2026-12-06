---
phase: 261129-t1d-pre-registered-game-by-game-2026-compari
plan: 01
subsystem: ncaaf-research
tags: [ncaaf, pre-registration, single-read, game-by-game, fable-combined-model, production-comparison]
requires:
  - fable_spec_261129.json (sha 3bf8dad8, frozen coefficients, no refit)
  - 261128 pinned flat cohort (pick_predictions_2026.jsonl, 929 dedup rows)
provides:
  - pre-registered single 2026 read: Fable combined model vs production as logged, game by game
  - 2026 confirmation of the 2025 I12M and I1T verdicts
  - harness, 36 tests with mutation proofs, pin, result, report and CSV
key-files:
  created:
    - scripts/ncaaf_research/model_261128/nf_fable26.py
    - scripts/ncaaf_research/model_261128/nf_fable26_pin.py
    - scripts/ncaaf_research/model_261128/nf_fable26_report.py
    - scripts/ncaaf_research/model_261128/addendum_fable26_261129.json
    - tests/research/test_ncaaf_model_261128_fable26.py
    - outputs/ncaaf/model_261128/fable_2026_261129/result_fable26_261129.json
    - outputs/ncaaf/model_261128/fable_2026_261129/report_fable26_261129.md
    - outputs/ncaaf/model_261128/fable_2026_261129/game_by_game_2026.csv
  modified:
    - outputs/ncaaf/model_261128/read_log.jsonl
decisions:
  - "Pinned verdict: NOT SHOWN BETTER (both components not distinguishable)"
  - "2026 confirmation: I12M NOT CONFIRMED, I1T CONFIRMED"
status: complete
actuals:
  tokens: 160000
  tasks: 3
  commits: 4
plan_head_before: bb8606a98ba6ed6f3a760a5b4973c51e501cbeb8
plan_head_after: the read commit (the commit that adds this file)
---

# Phase 261129-t1d Plan 01: Pre-registered 2026 game-by-game comparison, Fable combined model vs production Summary

One guarded 2026 read of the frozen Fable combined model (I12M margin, I1T total) against production as logged on the 261128 flat cohort (929 game-market rows, flat 1 unit at the logged ask). Pinned verdict: **NOT SHOWN BETTER**. The read ran once with no errors; every committed 261128 and l0u number it republished was reproduced.

## Verdict by the pinned rule (90% intervals, 2000 resamples of whole games, default_rng(0))

| component | interval | label |
|---|---|---|
| paired PnL per pick, flat/ALL_dedup/ALL/ALL at 0% (793 pairs, 353 games) | [-0.0917, +0.0470] (point -0.0205) | not distinguishable |
| margin MAE gain vs production's logged projection, flat leg (365 games) | [-0.3170, +0.4834] (point +0.0865) | not distinguishable |

BEATS PRODUCTION needed both lower bounds above 0. No LEAK-SUSPECT tripwire hit (Fable margin MAE 12.8438 vs ESPN close 11.8675 on 747 lined games; spread win rate 45.5% on 189 decided bets).

## Headline, 0% rule, pooled (929 cohort rows)

| arm | bets | W-L-P | win rate | ROI | PnL (u) |
|---|---|---|---|---|---|
| production, flat 1u at logged ask | 929 | 499-425-5 | 54.0% | -3.4% | -31.61 |
| production, as logged (ledger units) | 929 | 499-425-5 | 54.0% | -2.7% | -30.01 |
| base model | 553 | 264-286-3 | 48.0% | -13.0% | -72.01 |
| Fable | 523 | 254-266-3 | 48.8% | -10.0% | -52.45 |

Fable minus production on identical picks: PnL per pick -0.0205 [-0.0917, +0.0470]; win-rate difference -0.0558 [-0.0904, -0.0218]. At 3.5%: Fable 313 bets 140-170-3, 45.2%, -13.8%, -43.16 u; paired -0.0087 [-0.0789, +0.0577]; win-rate difference -0.0927 [-0.1394, -0.0457]. At 5%: Fable 229 bets 97-129-3, 42.9%, -17.3%, -39.64 u; paired -0.0043 [-0.0748, +0.0599]; win-rate difference -0.1151 [-0.1705, -0.0579]. Per-market and per-provenance cells, all three thresholds, are in the report (sections 3 to 5, 10) and the result JSON.

By market at 0% (production flat 1u / base / Fable, PnL u): moneyline +6.99 / -12.50 / -9.35; spread -4.12 / -25.92 / -20.56; total -34.49 / -33.58 / -22.54. Paired per pick: moneyline -0.0398 [-0.1834, +0.0739]; spread -0.0702 [-0.1801, +0.0480]; total +0.0487 [-0.0354, +0.1319]. No market interval excludes zero.

## Accuracy

- Flat leg against production's logged projections (365 games, 1 excluded not final): margin MAE production 12.3360, Fable 12.2495 (gain +0.0865, [-0.3170, +0.4834]); total MAE production 13.8252, Fable 13.0461 (gain +0.7791, [+0.4595, +1.1057]).
- Flat plus main (descriptive, 675 games): margin gain +2.7143 [+2.1484, +3.3082] (production 15.0953, Fable 12.3811); total gain +0.5822 [+0.3139, +0.8507]. The two legs differ materially (the flat plus main set pools more games and logged-projection sources); only the flat leg decides and no cause was investigated.
- All 837 final 2026 games: base margin MAE 12.8241, total 12.9631; Fable 12.7120 and 12.7666; v5.2 reconstruction (764 games) 13.5831 and 12.9069. ESPN close on 747 lined games: margin 11.8675, total 12.2510 (reference only).

## 2026 confirmation of the 2025 verdicts (gap games excluded, 25 of 837)

| test | n | paired MAE gain | 90% interval | label |
|---|---|---|---|---|
| I12M margin | 762 | +0.1232 | [-0.0608, +0.3081] | NOT CONFIRMED |
| I1T total | 812 | +0.2026 | [+0.1015, +0.3029] | CONFIRMED |
| I1M (descriptive) | 812 | +0.1141 | [-0.0167, +0.2395] | - |
| I2M (descriptive) | 762 | +0.0627 | [-0.0760, +0.2000] | - |

## Fallback counts (cohort, 929 rows)

FULL 712; NO_CALL_V5_RAW_MISSING (NO_V5_MARGIN_BASE) 149; NO_CALL_LAG_CLOSE_NOT_ON_DISK (LAG_GAP_BASE) 65; NO_BASE_PREDICTION 3. All 2026 final games: 762 / 50 / 25 / 0.

## Disagreement subsets at 0% (production flat 1u on those rows)

AGREE 420 rows (206-211-3, -43.01 u); OPPOSITE_PRICED 103 (production 55-48-0, +10.85 u; Fable 48-55-0, -9.45 u); OPPOSITE_NO_PRICE 133 (production 68-63-2, +5.62 u; Fable record 63-68-2, no PnL); FABLE_PASS 270 (production 169-101-0, -4.08 u); NO_PREDICTION 3. Other thresholds in the report.

## 2025 reconstruction comparison (assumed 50 cent price, labelled a reconstruction)

On 934 common games: spread, I12 478-446-0 (+32.0 u), base 470-454-0 (+16.0), v5.2 reconstruction 472-452-0 (+20.0); total, I12 454-477-0 (-23.0), base 463-468-0 (-5.0), v5.2 reconstruction 475-456-0 (+19.0). Paired I12 minus v5.2: spread +0.0128 u/game [-0.0428, +0.0664], total -0.0450 [-0.1071, +0.0171]. The I12 record equals the committed l0u result (478-446-0, 454-477-0).

## Consistency checks (all equal)

Production flat 1u (929, 499-425-5, -31.6131), base model at 0% (553, 264-286-3, -72.0089), base decision counts, base paired at 0% (781 pairs, [-0.1300, +0.0172]), base 2026 all-games accuracy against result_261128.json, and the Fable 2025 I12 plain record against result_fable_261129.json: no mismatch.

## Commits and pins

- T1 harness, outcome-free facts, rehearsal: e11e03d0
- Commit A (tests, read command, rules text): f5443230
- Pin: 6cdac428 (addendum sha256 106bdf6f701d9ea8b52c436127459ffaa142723e0ce2c77d16b33df7b59e08a4; fable spec 3bf8dad8d3e88c4fa33175df1e3d64da59685b2983906f5e820de6295221d70e)
- Read commit: the commit that adds this file
- Read-log row: season_set fable_ideas_2026_261129, 2026-11-30T03:36:16+00:00, head 6cdac428, appended after every ungated load and before any gated load; the two earlier rows are preserved. The read ran once, errors none, blocks B1 to B10 all done.
- Pre-pin review done: rules text printed and read end to end before commit A, selfcheck (independent recount) ok before the pin commit.

## Interpretations (accepted as written)

I-1 cohort = the 929 dedup rows of flat|ALL_dedup|ALL|ALL (the 2,372 figure is flat plus main; the 585 flat rows settled since the pin are out of scope). I-2 fallbacks: lag gap -> base on both heads; no v5 raw -> base margin and I1T total; no base prediction -> no_prediction. I-3 accuracy leg: production projection from the earliest pinned flat row of the game that logged one, Fable computed at that row's T_row.

## Deviations from Plan

1. **[Rule 1 - Bug, pre-pin] Unmapped rows have no frame keys.** The 12 unmapped pinned rows carry no et_date_frame or frame_selection; the first preflight run failed with a KeyError. Added a `row_et` helper and a `selection` fallback in the game-by-game table, then re-ran the preflight before commit A.
2. **[Rule 3] Explicit data paths in `load_2025_inputs`.** nf_fable's loaders bind their default `path` at definition time, so the positive-path test could not redirect them; the harness now passes `path=nf_fable.LINES` and `path=nf_fable.REPLAY` explicitly (same files in the read).
3. **Added a positive-path test** (advisor suggestion): the real `claim_read`, `unlock_after_claim`, real gated loaders and blocks B1 to B10 on synthetic 2024-2026 files with all paths redirected, which proves the 2026 branch runs and that the claim row and `guard_2026` agree.
4. **Mutation proofs live in the tests.** The three mutants (gap check dropped, plain T_G rule instead of T_row, leaky admission) are applied in-process with `monkeypatch`; each test asserts the unmutated invariant holds and that the mutant is detected. The 2024 gap count under the lab-file presence is 0, so the I12M and I1T 2024 points equal the l0u values to 1e-12 on the same n.
5. **Tracer gate.** T1's automated verify (projections, preflight, rehearse, asserts, ruff, three verifiers, read-log 2 rows) ran end to end before the T1 commit; it was not re-run after the commit because the projections file is content-pinned (verified unchanged: content sha de70ec57...).
6. **Trailer.** Commits carry `Co-Authored-By: Claude Sonnet 5.5` per the session attribution reminder.
7. **Commit count.** `git rev-list` since the plan head counts 6 because a concurrent session committed 2 NBA commits on the same branch during this plan; this plan's own commits are the 4 listed above.
8. The advisor call before the pin commit timed out; the pin proceeded on the selfcheck and the verify-pin results.

## Open risks and disclosures

- **Serving line-source parity: RISK_OPEN_UNTESTED.** Coefficients were fitted on ESPN consensus closes; ledger prices are Polymarket or consensus quotes; the 2026 closes are the same ESPN file family fetched on 2026-11-15 after the fact.
- The v5 replay admits games kicked off before the target (later than T_row) and differs from what production logged live: over 71 pairs the median absolute difference is 1.2 points for the margin (max 7.2) and 1.0 for the total (max 8.3).
- Close coverage ends at ET 2026-11-14 and v5 at ET 2026-11-20, hence 214 of 929 cohort rows on a fallback.
- Not a fresh holdout: 2026 outcomes were read once before (sealed_2025_2026); the unlock is a tripwire, not a lock; the 585 flat rows settled after the 261128 pin and the main tier are not compared.
- 492 of 929 cohort rows have no executable opposite price, so an opposite preference there is excluded; the paired difference on those rows equals minus production's PnL on Fable's passes.

## Known Stubs

None.

## Self-Check: PASSED

Files verified present: harness, pin, report module, addendum and stamp, tests, result, report, CSV (929 rows). Commits e11e03d0, f5443230, 6cdac428 are ancestors of HEAD. verify-pin (nf_fable26_pin, nf_fable_pin, nf_compare), nf_spec verify-spec and selfcheck are ok; 36 tests pass; ruff clean; report check returns no failures.
