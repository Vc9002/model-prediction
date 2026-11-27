# NCAAF spread (B): the features we could not build for 2026, built and tested on settled 2026 games

Research only (quick-261127-inv-ncaaf-new-features). Nothing served, promoted, configured, calibrated or written to a
ledger or buyer state changed; no `src/` edit. Prices are in percent or cents. Rule (addendum)
`scripts/ncaaf_research/inv_features_261127/rule_inv_features_261127.json`, sha `705de79982b1`, committed in
f86bb015 before any 2026 outcome was joined; one logged read at 2026-11-27T23:40:18Z (`read_log.jsonl`).

## Headline: served vs candidates on the same 747 settled 2026 games (W2)

W2 = the v7.1 2026 walk cohort with an ESPN close: 747 games, 2026-08-29 to 2026-11-14, 12 ISO weeks. Every 2026
game is out-of-sample for every fit (train window ends 2022-09-17). Improvement = control loss minus candidate loss
(positive = candidate better).

| Predictor | Margin MAE | RMSE | Bias (actual - pred) | Cover Brier at close (n 737) | ML Brier (n 747) |
|---|---|---|---|---|---|
| Served v5.2 (v5 engine) | 13.682 | 17.046 | +2.487 | 0.2830 | 0.1714 |
| v7.1 (raw) | 12.889 | 16.058 | -1.678 | 0.2664 | 0.1610 |
| **Control V** (v7.1 + train mean residual) | 12.887 | 16.056 | -1.658 | 0.2664 | 0.1610 |
| **Candidate V:V2** (v7.1 + V2 cap-35 walk correction) | **12.850** | 16.015 | -1.466 | 0.2661 | 0.1611 |
| ESPN close | 11.867 | 14.956 | +0.697 | 0.25 (50% by construction) | n/a |
| **Control L** (close + train mean residual) | 11.880 | 14.965 | +0.874 | 0.2503 | 0.1494 |
| **Candidate L:N2** (close + N2 havoc / line correction) | 11.882 | 14.943 | +0.849 | 0.2502 | 0.1494 |

References reproduce the forward accuracy read on the same rows (close 11.8675 / RMSE 14.956 / bias 0.697 on 747,
`outputs/ncaaf/forward_261127/acc_result.json`).

### Confirmation family (K_c = 2, Holm, one-sided, week-clustered bootstrap)

| Member | Pinned as | Improvement vs its control, points [95% CI week; date] | Holm p | MDE (80%) | vs served v5.2 | vs close | Verdict |
|---|---|---|---|---|---|---|---|
| V:V2 | best-of-screen (failed the prior screen) | **+0.037** [0.008, 0.066; 0.008, 0.064] | 0.017 | 0.035 | +0.833 [0.236, 1.466] | **-0.982** [-1.360, -0.568] | **CONFIRMED-FORWARD (PROVISIONAL; V:V2 itself passes the shuffled-residual null in 2 of 5 seeds)** |
| L:N2 | best-of-screen (failed the prior screen) | -0.001 [-0.059, 0.050; -0.063, 0.058] | 0.500 | 0.049 | +1.801 [0.960, 2.620] | -0.014 [-0.071, 0.044] | NOT-CONFIRMED |

How to read it:
- **V:V2 is real-looking but tiny.** It closes 0.037 of v7.1's 0.98-point gap to the close (about 4%). Its cover
  and ML Brier do not move (0.2661 vs 0.2664; 0.1611 vs 0.1610). Why PROVISIONAL:
  - it failed the prior screen (Holm 0.33) and failed the phase-1 locked holdout (-0.0028 [-0.017, 0.012]);
  - in the shuffled-outcome check, V:V2 itself reached a lower bound above 0 in 2 of 5 seeds (201 and 204). That
    check permutes residuals within week, which keeps each week's mean residual. So part of V2's gain is a mean
    shift: its correction lowers v7.1's home margin by 0.19 points on average (outcome-free figure), toward v7.1's
    2026 over-prediction (bias -1.66).
  - The exact split, in squared error, from the logged RMSE and bias (MSE = RMSE squared, error variance = MSE minus
    bias squared): the MSE gain is 1.308. Of that, 0.599 (46%) is the smaller squared bias and 0.709 (54%) is
    smaller game-to-game error variance. So roughly half of V2's gain is a mean shift. This is arithmetic on the
    logged numbers; no 2026 outcome was re-read. The same split for MAE is not computable without a re-read.
- **L:N2 adds nothing on top of the close.** Its MDE (0.049) is above its validation effect (0.028), so the read could
  not rule out an effect that size. It does rule out anything as large as the 0.25-point bar.
- **"vs served" is not a feature win.** Any line-anchored predictor beats served v5.2 by about 1.8 points, and any
  v7.1-based one by about 0.8. Compare each candidate with its own control, not with served.

### PnL (spread, W2 first-sighting verified-quote keys, 1 unit, real snapshot ask, 0.07 p (1 - p) fee) - DESCRIPTIVE

95 spread keys across 5 ISO weeks (quotes start 2026-10-20). The week CI is unusable (bounds reach -100%), so the
game-clustered CI is shown. Bet when P(selection) - ask - fee >= 0.

| Rule | Bets | W-L-P | Units net | ROI net | 95% CI game | iid ROI MDE |
|---|---|---|---|---|---|---|
| Candidate V:V2 | 45 | 19-26-0 | -8.63 | -19.2% | [-45.4, 7.8] | 40.0 pts |
| Control V (v7.1, correction neutral) | 47 | 18-29-0 | -12.52 | -26.6% | [-51.9, 1.6] | 38.5 pts |
| Candidate L:N2 | 15 | 6-9-0 | -2.83 | -18.9% | [-72.2, 34.3] | 74.5 pts |
| Control L (close + mean, correction neutral) | 15 | 8-7-0 | +1.37 | +9.2% | [-45.3, 63.2] | 76.5 pts |
| Served, same rule (its own as-served probability at the key's contract) | 36 | 17-19-0 | -3.44 | -9.6% | [-41.3, 21.1] | 45.4 pts |
| Served as served, Flat v5 / v5.2 | 41 | 17-24-0 | -8.27 | -20.2% | [-48.1, 8.0] | 42.1 pts |
| Served as served, Main v5 / v5.2 | 10 | 5-5-0 | -0.43 | -4.3% | [-62.5, 53.8] | 89.6 pts |

- Every v7.1-arm rule loses 13% to 28%, which matches the known "raw v7.1 spreads lose about 25% at the real ask".
  V2 loses about 7 ROI points less than its control on nearly the same keys. That is well inside an MDE of about 40
  points.
- The line arm bets rarely (13 to 29 keys), because its probabilities sit near 50%.
- No rule in this table has a game CI that excludes 0. In the full table (`result_card.md`), V:N10 (-26.8%
  [-52.3, -0.6]) and V:N12 (-26.7% [-51.8, -1.4]) exclude 0 on the negative side (descriptive, 38 rules, no
  multiplicity correction). **No positive PnL conclusion is possible at this n.**

## What was built for 2026 (the "Not built" list from `ncaaf_forward_pnl_261127.md`)

| Item | Status | How |
|---|---|---|
| N1-N6 (pass/rush splits, havoc, situational, luck, special teams, EPA) | **BUILT** | The 2026 ESPN summaries were already held locally: 1,416 games in the research crawl (fetched to 11-21) and 127 more in the runtime live store (fetched to 11-27T02:30Z). They are frozen in `raw2026_manifest.json`; no ESPN scraping. Parsed with phase-1 `pbp_extra.parse_game`, scored by the **frozen** phase-1 EP model. Parity on held 2025 games: max diff 3.6e-15. |
| V3, N12 (home edge, form, SOS) | **BUILT** | One LibraryState walk from 2016 to 2026. The 2016-2025 output equals phase-1 `library.parquet` exactly (8,620 rows, 127 columns, diff 0). |
| V4, N7, N9, N10, N11 | **BUILT** | **1 CFBD call**: `/games` 2026 (quota 2,713 -> 2,712; the key was in .env and was never printed). CFBD ids equal ESPN event ids (1,619 of 1,620, 0 date mismatches). Projected to the phase-1 non-score whitelist. Venues, coaches (incl. 2026), 2026 AP polls (weeks 1-12) and SP+ 2025 were already held. |
| V1, V2 | **BUILT** | 8 v7.1 walks on the full 2016-2026 inputs. The reproduction walk equals the v7.1 2026 walk exactly (764 games, diff 0). |
| QB status (phase-1 N8, dropped) | **BUILT as new group Q** | Phase 1 said "raw plays carry no athlete ids", but the held summaries carry `boxscore.players` passing lines with athlete ids in every season 2016-2026 (25 of 25 sampled games per season). Q uses the last ADMITTED game's primary passer: change vs the game before, career starts, share of season attempts, and EB-shrunk career yards per attempt. It is lagged (who started last game), never this game's starter. |
| Returning production / portal | **BUILT as new group P** | Unused columns of the held CFBD team-season priors: portal-in stars / count, portal net, returning passing / rushing / receiving PPA share, returning usage, early-week interactions. v7.1 already uses returning_off_ppa_pct and portal_out_stars_sum. Portal exists 2021 on only; portal-in destination is as-of-fetch (approximate PIT); returning is current-revised. FBS-vs-FCS games get 0 plus an indicator, as N9 does. |
| J1 (joint) | **BUILT** | Ridge over every group's spread columns (100 columns). |

Coverage on W2: 100% for every group except P (98%). W3 (62 fresh games, 11-21 to 11-26) has no V1 / V2 (the walks
end at the 11-21 research crawl), and only about 50% of W3 for N9, N10 and P (FCS-heavy).

## Discovery on prior seasons (the ideas log, K_screen = 38)

Phase-1 chronological split: train to 2022-09-17, validation to 2024-09-07. Fits on train only, choices on validation
only, outcomes through the phase-1 guarded `join_outcomes`. There are two arms of 19 groups each (V1-V5, N1-N7,
N9-N12, Q, P, J1):
- **L:** close + ridge(group) on (actual - close).
- **V:** v7.1 + ridge(group) on (actual - v7.1).

Each control carries the train mean residual, so an intercept alone cannot pass. Configs are alpha {1, 10, 100,
1000} times the ladder variants. Full table: `outputs/ncaaf/inv_features_261127/discovery_screen.md`.

- **Erratum:** the `discover.py` docstring and the d1a6da1a / 043dde1b commit messages say "20 per arm, K_screen
  40". The list has 19 per arm; the code applied Holm over the 38 live candidates, and the pinned rule records 38.
- **Nothing passed the screen** (Holm over 38 at 0.05). The best results:
  - L:N2: +0.028 [0.006, 0.051], raw p 0.0075, Holm 0.28.
  - V:V2 cap35: +0.020 [0.004, 0.034], Holm 0.33.
  - V:V5: +0.018, Holm 1.0.
  - V:N2: +0.017, Holm 1.0.
  - The new groups did nothing: Q (L +0.007, V -0.009) and P (L -0.006, V -0.044).
- **Pinned for 2026 by the pre-fixed rule:** each arm's validation-best, labelled BEST-OF-SCREEN (FAILED SCREEN).
  The V and N groups were screened on this same validation window in phase 1, so the screen is PROVISIONAL.
- **Shuffled plumbing on prior seasons** (features permuted within date): worst share 0.026, no leak.
- **2026 shuffled-outcome check:** worst share 0.079, under the 0.10 stop. Passers, by seed:
  - seed 201: L:Q, V:V2, V:V4;
  - seed 203: L:N11, V:N11;
  - seed 204: L:V1, V:V2, V:V4;
  - seed 205: L:V2, L:V3.

### All 38 candidates on 2026 (W2, DESCRIPTIVE except the family; full table in `result_card.md`)

- **Within ±0.045 points of their control:** every group except P and J1 (the largest positive is V:V4, +0.043
  [-0.026, 0.153]). Four 95% CIs exclude 0:
  - V:V2 (family);
  - L:N11 rivalry / motivation, +0.036 [0.003, 0.074] (descriptive, no multiplicity correction);
  - L:P, -0.127 [-0.249, -0.008];
  - V:P, -0.207 [-0.435, -0.005].
- **Harmful:** P (L -0.127, V -0.207) and J1 (L -0.147, V -0.237), which overfit.
- **Cover Brier** moves by at most 0.001 for every group except P (0.002 to 0.003 worse). **ML Brier** moves by at
  most 0.005.
- **W3 (62 fresh games, capture line, descriptive):** close 10.06, served 10.47, v7.1 10.76. Most groups are within
  ±0.2 of their control. P and J1 hurt (-0.6 to -1.2). V1 and V2 are not built for W3 and show 0.

## What is still missing or untested

- **Point-in-time starter, injuries, depth charts:** no dated source (ESPN rosters and CFBD `/roster` are
  current-only). Q is a last-game proxy.
- **As-published returning production and portal-in:** CFBD values are current-revised and the portal-in destination
  is as-of-fetch, so P is approximate. It hurt anyway.
- **Totals (V7 and total cells):** not run (this task is spread / margin).
- **W3 for V1 / V2:** needs walks past 11-21.
- **Games 11-15 to 11-20:** 17 of 764 W2 games have no ESPN close in the held line files, so they are absent from the
  accuracy read. They are in the PnL set, which needs no close.
- **CFBD `/stats/game/advanced` and `/ppa`:** current-revised CFBD model output; not used (N2 and N6 come from ESPN
  plays).

## Recommendation (recommendation only; nothing changed)

1. **Do not add any of these feature groups to a served model.** The one forward confirmation (V2's cap-35
   transformed-points walk) is worth 0.037 margin points, and about half of it (in squared error) is a mean shift. It
   failed the phase-1 holdout,
   moves no probability, and loses money on the same keys as v7.1.
2. **If anything, record V2 cap-35 as a candidate component for a future v7.x walk** and re-test it on a fresh window
   (2027 or 2026 post-11-21 with walks extended) before any use. Do not refit or tune it on 2026.
3. **The gap to the close (about 1 point of MAE) is not a missing-feature problem** that box-score, play-by-play,
   schedule, QB-continuity or roster-prior data can close. Effort is better spent on (A) early season and (C) the
   line-plus-correction framing, both covered by the sibling investigations, and on (D) execution.

## Protocol and commits

| Commit | What |
|---|---|
| 13601bce | Inventory, frozen 2026 summaries manifest, CFBD `/games` 2026 (1 call) |
| d1a6da1a | PIT library 2016-2026, 2026 extras, Q and P groups, V1 / V2 2026 walks; discovery rule fixed before any screen number |
| 043dde1b | Prior-season screen (K 40) and the pinned family |
| f86bb015 | Addendum pin sha `705de79982b1` (frozen fits with coefficient hashes, K_c 2, bars, PnL rule) and tests, before any 2026 outcome |
| 976f93bf | Outcome-free coverage and MDE |
| 3a0b7d38, d73ae1c4 | Pre-read fixes, rule sha unchanged: PnL coverage counts the PnL event set (95 spread keys, not 79); outcome-free inputs built before the claim; W2 outcomes taken from the sha-pinned v5 replay rows (the local finals file lacks 264 of 747), W3 from local finals |
| 9a202d2d | The one logged read (`result.json`, `result_card.md`, `read_log.jsonl`) |

Tests: `tests/research/test_ncaaf_inv_features_261127.py`, 7 passed.
- Opt-in refusal; join with opt-in; phase-1 guard still refuses 2026; addendum stamp and the unedited phase-1 pin;
  one-read refusal; QB parsing; Q uses admitted games only.
- Each guard test was proven to fail with its guard removed (opt-in: `DID NOT RAISE InvOptInError`; one-read:
  `DID NOT RAISE SystemExit`), then restored.
- `ruff check` is clean on the touched files.

## Disclosures

- **P-group FCS zeroing** was chosen after seeing outcome-free coverage only (the first build left FCS sides null,
  which put train coverage at 60-94%). It was decided before any validation number.
- **Shuffle definition change.** The forward shuffled-outcome definition was changed after a SYNTHETIC dry run. It
  first permuted raw margins, which lets any predictor that shrinks the anchor pass (18% on synthetic). It now
  permutes residuals against each arm's anchor. That meant two uncommitted re-pins before the committed sha; no 2026
  outcome had been joined.
- **Prior holdout.** It was not re-read here. The V and N groups' phase-1 holdout results are quoted from phase 1.
- **`clv_exclusions`** is not applied to the PnL keys (same as the phase-1 forward `pnl.py` key rule).
- **Walk restart.** The first V1 / V2 walk run omitted `OPENBLAS_NUM_THREADS=1` and was killed for speed. Its partial
  outputs, in this task's own data dir, were deleted and the walks re-run; the reproduction is exact.
- **Runtime summaries.** The 127 runtime-only 2026 summaries were fetched by the live job after kickoff + 5 h. They
  are admitted at kickoff + 5 h, the rule every prior season uses.
- **Commit trailer** is the harness's (Claude Opus 5.5), not the brief's Sonnet 5.5, as in phase 1.
- **Pre-commit** stashed and restored other sessions' unstaged files during commits; it restored cleanly. Only this
  task's paths were committed (`git commit --only`).
- **Blocked post-hoc look.** A post-read mean-shift decomposition that re-joined the 2026 outcomes was blocked by the
  harness permission classifier, as a second look at the one-read set. It was not worked around. The 0.19-point shift
  quoted above is outcome-free.
