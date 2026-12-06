# NCAAF 2026 PnL: phase-1 features and arm A (frozen through 2025) vs arm B (weekly refit)

Descriptive read only (addendum-2), written 2026-11-27 from `outputs/ncaaf/forward_261127/pnl_result.json`. Each
bet is 1 unit at the real Polymarket ask, net of the taker fee 0.07 x p x (1 - p). Prices are in percent or cents.
**Every ROI MDE is 34 to 99 points, so no row here can confirm or reject anything.** Week CIs rest on 2 to 4 ISO
weeks; prefer the game-clustered CI.

## PnL table (cohort keys: 286 graded first-sighting keys, 2026-10-20 to 2026-11-21: 95 spread, 90 total, 101 ML)

| Rule | Arm | n | W-L-P | Units net | ROI net % | ROI gross % | 95% CI, game-clustered | ROI MDE (points) |
|---|---|---|---|---|---|---|---|---|
| v7.1 raw, spread | A | 47 | 18-29-0 | -12.52 | -26.6 | -24.1 | [-51.9, 1.6] | 38.5 |
| v7.1 raw, spread | B | 45 | 18-27-0 | -10.52 | -23.4 | -20.7 | [-49.8, 3.8] | 39.7 |
| v7.1 raw, total | A | 41 | 15-26-0 | -12.26 | -29.9 | -27.5 | [-57.8, -1.8] | 40.9 |
| v7.1 raw, total | B | 47 | 18-29-0 | -12.50 | -26.6 | -24.0 | [-51.4, 1.7] | 38.5 |
| v7.1 raw, ML | A | 38 | 18-20-0 | -6.51 | -17.1 | -14.6 | [-45.2, 13.4] | 42.4 |
| v7.1 raw, ML | B | 37 | 17-20-0 | -6.76 | -18.3 | -15.7 | [-47.5, 12.8] | 43.4 |
| **V6 beta, spread** (the phase-1 provisional passer; F1 CONFIRMED-FORWARD) | A | 17 | 8-9-0 | -0.69 | -4.0 | -0.5 | [-52.1, 43.9] | 71.3 |
| **V6 beta, spread** | B | 13 | 6-7-0 | -0.65 | -5.0 | -1.4 | [-53.0, 44.0] | 83.0 |
| V6 isotonic, total | A | 8 | 1-7-0 | -6.03 | -75.4 | -74.5 | [-100.0, -26.1] | 69.0 |
| V6 isotonic, total | B | 10 | 2-8-0 | -6.06 | -60.6 | -59.2 | [-100.0, -1.5] | 73.6 |
| V6 beta, ML | A | 49 | 28-21-0 | -4.78 | -9.8 | -7.3 | [-33.0, 15.0] | 34.1 |
| V6 beta, ML | B | 48 | 27-21-0 | -5.62 | -11.7 | -9.4 | [-34.7, 12.3] | 34.5 |
| V5 week-calibrated margin, spread (improved) | A | 44 | 20-24-0 | -5.71 | -13.0 | -10.0 | [-39.7, 16.4] | 40.8 |
| V5 week-calibrated margin, spread (improved) | B | 44 | 18-26-0 | -9.34 | -21.2 | -18.5 | [-47.8, 7.3] | 40.5 |
| V5 week-calibrated margin, ML (improved) | A | 43 | 22-21-0 | -6.61 | -15.4 | -12.9 | [-40.9, 12.4] | 38.2 |
| V5 week-calibrated margin, ML (improved) | B | 40 | 20-20-0 | -6.24 | -15.6 | -13.1 | [-42.1, 13.6] | 40.4 |
| V7 pace x points per drive, total (improved) | A | 44 | 17-27-0 | -11.32 | -25.7 | -23.1 | [-52.1, 1.5] | 40.0 |
| V7 pace x points per drive, total (improved) | B | 48 | 18-30-0 | -13.50 | -28.1 | -25.6 | [-52.4, -2.9] | 37.9 |
| V5 vs close, spread, 1 point (improved) | A | 14 | 5-9-0 | -4.54 | -32.4 | -30.1 | [-73.2, 21.4] | 70.5 |
| V5 vs close, spread, 1 point (improved) | B | 13 | 5-8-0 | -3.54 | -27.2 | -24.7 | [-71.1, 17.5] | 74.5 |
| V7 vs close, total, 1 point (improved) | A | 16 | 10-6-0 | +2.93 | +18.3 | +22.4 | [-29.1, 65.0] | 66.3 |
| V7 vs close, total, 1 point (improved) | B | 28 | 14-14-0 | -1.38 | -4.9 | -1.6 | [-39.2, 29.5] | 51.3 |

**What was actually served** (each model's own first-sighting keys; the cells with at least 30 bets):

| Tier, model, market | n | W-L-P | Units net | ROI net % | ROI gross % | 95% CI, game-clustered |
|---|---|---|---|---|---|---|
| flat v5, spread | 102 | 57-45-0 | +7.67 | +7.5 | +11.3 | [-10.9, 25.0] |
| flat v5, total | 104 | 48-56-0 | -11.89 | -11.4 | -8.4 | [-28.6, 5.4] |
| flat v5, ML | 96 | 69-27-0 | +2.83 | +3.0 | +5.2 | [-12.1, 17.8] |
| flat v6.2, spread | 68 | 33-35-0 | -3.71 | -5.5 | -2.1 | [-23.9, 12.7] |
| flat v6.2, total | 63 | 36-27-0 | +6.22 | +9.9 | +13.7 | [-9.8, 28.5] |
| flat v6.2, ML | 62 | 19-43-0 | +5.28 | +8.5 | +14.0 | [-49.3, 92.7] |
| flat v3, ML / spread / total | 44 / 36 / 35 | 25-19 / 18-18 / 17-18 | -6.84 / -1.39 / -2.76 | -15.5 / -3.9 / -7.9 | | |
| main v5, spread | 31 | 17-14-0 | +2.03 | +6.5 | +10.3 | [-26.1, 39.1] |
| main v5, total | 31 | 12-19-0 | -7.92 | -25.5 | -22.9 | [-56.6, 5.5] |

- **v5.2, the current champion**, has only 2 to 5 settled first sightings per market and tier, all on one week:
  - Main: 2 ML at -0.54U and 2 spreads at +0.03U.
  - Flat: 3 ML at -0.40U, 5 spreads at +0.89U, 4 totals at +1.80U.
- The full per-model table, including v2, v4, v5.1, v7 and v7.1, is in `forward_261127/pnl_card.md`.

## Arm A (previous seasons) vs arm B (with this season's settled games)

**Arm B is a partial refit.** Each 2026 week, it refits v7.1's stage 2, the total SDs, every head and every
calibrator. The fit set is all seasons <= 2025 plus the 2026 games settled at least 5 hours before that week's first
decision. **The margin pmf (SD model and key multipliers) was held at arm A's fit**, because a warm-started refit did
not move (318 s, nit 0).

Both arms bet the same key at the same price with the same outcome, so on keys both bet the difference is 0 by
construction. The arms differ only on keys one arm bets and the other does not:

| Rule | Both bet: n, units | Only A: n, units | Only B: n, units | B minus A, units |
|---|---|---|---|---|
| v7.1 raw, spread | 45, -10.52 | 2, -2.00 | 0, 0 | +2.00 |
| v7.1 raw, total | 40, -11.26 | 1, -1.00 | 7, -1.23 | -0.23 |
| v7.1 raw, ML | 37, -6.76 | 1, +0.25 | 0, 0 | -0.25 |
| V6 beta, spread | 13, -0.65 | 4, -0.04 | 0, 0 | +0.04 |
| V6 isotonic, total | 4, -4.00 | 4, -2.03 | 6, -2.06 | -0.03 |
| V6 beta, ML | 47, -5.85 | 2, +1.07 | 1, +0.23 | -0.84 |
| V5 a_spread | 41, -6.34 | 3, +0.62 | 3, -3.00 | -3.62 |
| V5 a_moneyline | 40, -6.24 | 3, -0.37 | 0, 0 | +0.37 |
| V7 a_total | 42, -11.18 | 2, -0.14 | 6, -2.31 | -2.17 |
| V5 b_spread | 12, -2.54 | 2, -2.00 | 1, -1.00 | +1.00 |
| V7 b_total | 16, +2.93 | 0, 0 | 12, -4.31 | -4.31 |

Training on this season's games changed a few bets per rule and moved PnL by at most about 4 units, in both
directions; summed over the 11 rules it is -8.0U. This agrees with the confirmatory F2 read (no difference in cover
Brier). Cumulative units by ISO week, per rule and arm, are in `pnl_card.md`. Most of every loss lands in weeks 46
and 47 (2026-11-09 to 2026-11-22).

## Reading it

- **Every v7.1-based rule loses money at the real ask, with or without the new and improved features.** Raw v7.1
  loses 17 to 30% per bet. It disagrees with the market and the market is right, which is phase 1's "no edge vs the
  close", now in units.
- **The improved features tested here change little.** V5 (week-calibrated margin) and V7 (pace x points per drive)
  lose about as much as raw v7.1.
- **The one positive row is V7 vs close, totals, arm A (+2.93U on 16 bets), and it is noise.** The ROI MDE is 66
  points and arm B turns it negative.
- **V6 (the confirmed calibration) does what F1 says.** It shrinks v7.1 to near 50%, so it bets only 13 to 17
  spreads and loses about 0.7U, about break-even. It cuts losses; it does not create edge.
- **Served baseline:** v5 Flat spreads +7.5% (n 102) and v6.2 Flat totals +9.9% (n 63) are the best cells, with
  CIs of plus or minus about 18 points around them.

## Coverage and what was not built

- **Quotes.** 3,853 2026 first-sighting keys (tier, model, event, market, selection); **2,740 have no verified
  Polymarket quote** and are not priced. Of the 1,113 that have one, 1,056 recovered to the right contract, 25 were
  wrong-event quotes (excluded) and 28 had no snapshot record.
- **Built point-in-time for 2026.** V5 (spread, ML; and vs close for spreads), V7 (totals; and vs close) and V6
  (spread, total, ML). Each head was refit on prior seasons with the identical phase-1 code and reproduces its
  validation-screen number exactly.
- **Not built:**

| Feature | Why |
|---|---|
| V1, V2 | Need a v7.1 re-walk through 2026 at the alternate half-lives / transformed points |
| V3, N12 | Need the phase-1 library state machine re-run with 2026 admitted |
| V4, N7, N9, N10, N11 | Need 2026 CFBD games, coaches or venue context, which is not held |
| N1-N6 | Need 2026 play-by-play extras, which were never extracted |
| N8 | Dropped in phase 1 |
| J1, J2 | Need all of the above |

  So for most of the **new** features (N-groups) the PnL question is unanswered. Building them is a separate,
  larger job.
- **Structural rules** on these keys have n of 0 to 3: the early-season and FCS segments predate the verified
  quotes, which start 2026-10-20. Results are in `pnl_card.md`.

## Protocol

| Commit | What |
|---|---|
| 2bc17a90 | Addendum-2 `rule_forward_pnl_261127.json` (sha `b936a33df0de`), the frozen heads and the outcome-free coverage, all before the read |
| 6e384415 | Retry R1 (sha `f0b2f695cb72`) |
| 5b3a3431 | The one completed read |

- **The first addendum-2 read failed.** Its claim (2026-11-27T20:28:07Z) died with a MemoryError in the arm B
  process pool before any statistic was computed or printed. R1 records that failure, changes only the pool from 7
  to 2 workers, and allows one read under its own sha.
- **The completed read** ran 2026-11-27T20:31:34Z.
- **Bet rules.** For heads and calibrators: bet when probability minus (ask + fee) >= 0. For the b cells: the
  phase-1 validation-chosen threshold of 1 point. No tuning on 2026.
- **Not touched:** existing addenda, A1, A2 and `outputs/ncaab`. Nothing served or promoted changed.
- **Tests:** `tests/research/test_ncaaf_forward_pnl_261127.py` covers the fee, push, grading, paired counts and the
  one-read guard.
