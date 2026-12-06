# NBA feature lab card (quick-261127-3kr T2)

Rule `nba-feature-lab-rule-1` sha256 `9b248c3c8e9ad15f` (commit faa59819), mode real. Outcome join audit: n 10749, ET dates 2017-10-17 to 2026-04-12, seasons [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026] (2026-27 refused by the guard).

Every GO is PROVISIONAL: the holdout windows were read by earlier NBA work, the close has no capture time, and the current-season ban leaves no forward window. A first-sighting ROI on 2026-27 rows was NOT run (forbidden by the operator hard rule).

## Verdicts per (target, market)

| target | market | verdict | shortlisted | passing at K_h = 15 |
|---|---|---|---|---|
| a | moneyline | NO-IMPROVEMENT | none | none |
| a | spread | IMPROVES-MODEL (PROVISIONAL) | a|cover|V10 | a|cover|V10 |
| a | total | NO-IMPROVEMENT | none | none |
| b | spread | NO-GO | none | none |
| b | total | NO-GO | none | none |

Screen K = 91 (target a 48, target b 43); holdout K_h = 15. Plumbing: NO-LEAK (max share 0.055 of candidates with a plain lower bound above 0 under shuffled outcomes).

## Plain reading

- a|cover|V10 passes at K_h: a recalibration of the served probability (logit_slope), Brier 0.2657 -> 0.2501 (a coin flip scores 0.2500; log loss 0.6934 vs ln 2 = 0.6931). It shrinks the served probability toward 50%: it is not a better margin and not an edge against the close.
- Target (a) margin / total / moneyline: 0 of 45 non-calibration candidates had a plain 95% validation lower bound above 0. Best validation point: a|spread|N11 0.0871 [-0.2325, 0.3882]; the same-pipeline B0 alone sits -0.090 vs served on that metric, and the best candidate's increment over B0 is 0.177.
- Target (b) residual vs the close: 0 of 43 non-calibration candidates had a plain 95% validation lower bound above 0. Best validation point: b|total|V7 1.1502 [-0.1377, 2.4749].
- MDE for the markets with no holdout read (empty shortlist): at the realised holdout n 2155 the hit-rate excess over break-even detectable at K_h = 15 (one-sided, 80% power) is 3.8 pts if every game were bet; an edge GO would need a hit rate near 56.1% at the 52.25 cents taker cost.
- Holm floor: with 4000 draws the smallest one-sided p is 1 / 4001, so no Holm-adjusted p over 91 tests can fall below 0.023.

## One-shot holdout (shortlist only)

| candidate | n | primary | point | plain 95% | K_h lower | Holm p (screen) | vs B0 increment [95%] | side record / taker ROI [95%; K_h lower] |
|---|---|---|---|---|---|---|---|---|
| a|cover|V10 | 2145 | brier | 0.0155 | [0.0107, 0.0205] | 0.0090 | 0.023 | - | - |

## MDE at the realised n (one-sided alpha 0.05 / 15, power 80%)

| candidate | n | primary SE | MDE | hit-rate MDE (pts) |
|---|---|---|---|---|
| a|cover|V10 | 2145 | 0.0025 | 0.0088 | - |

## Groups

- Dropped before the pin: {"N13": "stints NOT-BUILT in Task 1 (gate fails closed)", "N14": "DATA-GAP: Basketball-Reference terms unreadable, nothing fetched"}.
- Coverage restrictions: N1 restricted to seasons [2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]; N11 restricted to seasons [2022, 2023, 2024, 2025, 2026]; N2 restricted to seasons [2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]; N3 restricted to seasons [2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]; N4 restricted to seasons [2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]; N9 restricted to seasons [2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026].
- Prior reads charged: N11: x3p ablation v2 (no arm beat zero), player-v10 G1 with availability (FAIL); V1: G1 v9 baseline (Elo ratings; worse than the close), player-v10 G1 RAPM ridge (FAIL); V10: v92_total_shrink (fit 2025-11-03 .. 2026-02-22, inside the holdout), ML margin-weight refit (worse); V2: V91 ablation B5 rolling baseline (kept); V3: V91 ablation B1 OT sample (dropped); V4: G1 v9 baseline (early-season Elo weight); V5: v9 hand-set HCA 1.75 (undocumented history); V6: V91 ablation pace term 0.55 pts per possession; V8: V91 ablation B6 fitted b2b / 3-in-4 (kept for totals): charged for totals; V9: v9 offseason retention 0.4 (undocumented history).

## Ablations (J1 drop-one-group on the holdout, descriptive)

- a|spread|J1: full -0.0631; largest drop costs N8 0.0280, N6 0.0148, V2 0.0121, V7 0.0105.
- a|total|J1: full -0.7175; largest drop costs V2 0.3455, N1 0.0946, V9 0.0734, V7 0.0721.
- b|spread|J1: full -2.8580; largest drop costs V7 0.2796, N7 0.1892, N6 0.0686, N4 0.0632.
- b|total|J1: full -2.0883; largest drop costs N12 0.9813, V5 0.5582, N7 0.2937, V7 0.0785.

## Caveats

- The served v9 availability term (live ESPN injuries) is not replayable and is absent from served and lab rows alike.
- In-sample windows: the v9.2 shrink (2025-11-03 .. 2026-02-22) and lr-v5 fit (2024-01-08 .. 2025-06-22) overlap the target (a) validation and holdout rows.
- The close has no capture time: every ROI here is a PROXY at the pinned taker cost of 52.25 cents per $1 (maker reference 49.5 cents, UNVERIFIED-MAKER-PREMISE).
- The holdout windows were read before by earlier NBA work: unscored for this rule, not unread.
- Officials (N12) are post-game records (PIT_UNVERIFIED-HISTORICAL); N12 can never carry a GO alone.
- Target (a) uses the fallback branch: every candidate is a full lab model containing B0, so a win over served can come from B0 alone; the vs-B0 increment column attributes it.
- 2017-18 box fields (tov / stl / blk / pf) and the player_sum box rows are invalid in the Task 1 base table; N1-N4 and N9 are restricted to 2018-19 on.
- Every interval is reported twice: the plain 95% bound (the operator's stated bar) and the K-adjusted bound that decides the verdict.
