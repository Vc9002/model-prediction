# NBA forward PnL on settled 2026-27 games (quick-261127-fwd, addendum-2, DESCRIPTIVE)

This is the second and last logged read of 2026-27 outcomes (`outputs/nba/forward_261127/pnl/read_log.jsonl`,
2026-11-27T20:26Z). It runs under addendum-2 (`nba-forward-addendum-2-pnl`, sha256 `f2246e23f149`, commit 2ea0f825),
which was pinned before the read. The outcome-free bet counts were committed first (5b01644c). Games run 2026-11-08 to
2026-11-25.

How each bet is scored:
- Stake: 1 U flat on the first-sighting key, at the real ask recovered from the snapshot.
- Net is after the 0.07 × p × (1 − p) taker fee; gross ignores the fee.
- A win pays (1 − cost) / cost, a loss is −1, and a push is 0 but still counts as a bet.
- CIs are date-clustered bootstrap intervals; d = number of game dates. **With fewer than 10 dates the CI is
  unreliable.**
- The MDE is the smallest ROI the sample could detect (single test, 80% power, unclustered, so optimistic). It is huge
  everywhere. **No row carries a verdict.**

Read-1 reconciliation passed: v9 spread, all keys, n 156, -6.18% (read 1: -6.2%); S2 n 31, -35.04% (read 1: -35.0%).

## PnL table

| Rule | Kind | n (games, d) | W-L-P | Units net / gross | ROI net [95%] | ROI gross | ROI MDE | Mean cost |
|---|---|---|---|---|---|---|---|---|
| Served v9 spread, all keys | served | 156 (129, 18) | 77-79-0 | -9.64 / -4.61 | -6.2% [-14.4, +1.1] | -3.0% | 21 pts | 52.7 c |
| Served v9 spread, real edge >= 0 | served | 137 (126, 18) | 66-71-0 | -10.71 / -6.33 | -7.8% [-19.5, +3.6] | -4.6% | 23 | 52.5 c |
| Served v9.2 total, all keys | served | 25 (22, 3) | 10-15-0 | -5.78 / -5.11 | -23.1% [unreliable] | -20.4% | 54 | 52.1 c |
| Served v9.2 total, real edge >= 0 | served | 14 (14, 3) | 6-8-0 | -2.29 / -1.88 | -16.4% [unreliable] | -13.4% | 73 | 51.4 c |
| Served lr-v5 moneyline, all keys | served | 96 (96, 13) | 60-36-0 | -11.50 / -9.70 | -12.0% [-24.4, +2.3] | -10.1% | 20 | 70.6 c |
| Served lr-v5 moneyline, real edge >= 0 | served | 50 (50, 12) | 30-20-0 | -3.69 / -2.49 | -7.4% [-30.1, +15.4] | -5.0% | 31 | 63.8 c |
| Served v9 total (champion to 11-24), all keys | served | 142 (117, 16) | 67-75-0 | -17.20 / -13.00 | -12.1% [-23.3, -0.0] | -9.2% | 22 | 53.7 c |
| Served v9 total, real edge >= 0 | served | 99 (88, 15) | 49-50-0 | -6.43 / -3.27 | -6.5% [-23.2, +10.7] | -3.3% | 27 | 52.6 c |
| **V10 cover shrink, ARM A (frozen to 2025-26)** | improved feature, phase-1 passer | 114 (97, 18) | 55-59-0 | -5.83 / -1.98 | -5.1% [-24.8, +12.6] | -1.7% | 26 | 50.9 c |
| **V10 cover shrink, ARM B (weekly refit with 2026-27)** | same, refit | 117 (100, 18) | 57-60-0 | -5.01 / -1.02 | -4.3% [-23.9, +12.5] | -0.9% | 25 | 50.9 c |
| Line baseline, ARM A (frozen) | transparent baseline | 111 (99, 17) | 61-50-0 | +8.39 / +12.63 | +7.6% [-12.7, +24.4] | +11.4% | 26 | 51.1 c |
| Line baseline, ARM B (weekly refit) | same, refit | 114 (97, 18) | 55-59-0 | -5.83 / -1.98 | -5.1% [-24.8, +12.6] | -1.7% | 26 | 50.9 c |
| **S2 stale total** | structure rule, phase-1 passer | 31 (31, 5) | 11-20-0 | -10.86 / -10.20 | -35.0% [unreliable] | -32.9% | 46 | 54.6 c |
| anchor-v10 spread, first sighting per game (pinned unit) | served challenger | 34 (34, 5) | 18-16-0 | -0.23 / +0.92 | -0.7% [unreliable] | +2.7% | 45 | 53.4 c |
| anchor-v10 total, first sighting per game | served challenger | 34 (34, 5) | 13-21-0 | -9.46 / -8.62 | -27.8% [unreliable] | -25.4% | 45 | 53.1 c |
| anchor-v10 spread, last pre-tip sighting (descriptive) | served challenger | 34 (34, 5) | 24-10-0 | +11.09 / +12.62 | +32.6% [unreliable] | +37.1% | 45 | 53.3 c |
| anchor-v10 total, last pre-tip sighting (descriptive) | served challenger | 34 (34, 5) | 22-12-0 | +7.64 / +9.07 | +22.5% [unreliable] | +26.7% | 45 | 52.8 c |

Reading the table:
- **Every served model lost money net of fees.** v9 spread -9.6 U, v9 total -17.2 U, v9.2 total -5.8 U, lr-v5 -11.5 U.
  The "real edge >= 0" filter does not help.
- **New and improved features.** The only phase-1 feature-lab passer that can be built for 2026-27 is the V10 cover
  shrink, at -5.1% net. All 91 other lab candidates are **NOT-BUILDABLE** from local data:
  - every lab candidate needs team-box possessions;
  - there are 0 of 270 box scores for 2026-27 locally, and play-by-play and officials are missing too;
  - building them needs new ESPN fetches, which is an operator decision (the terms flag from phase 1 still applies).
- **The S2 passer lost -10.9 U** over 31 bets.
- **anchor-v10 depends on which row you count.** On the pinned first-sighting unit it is 31-37 (spread -0.2 U, total
  -9.5 U). On the last pre-tip row it is 46-22 (+18.7 U), which matches the memory note's 46-22 / 43-19. The side
  flips between first and last sighting; the earlier review found 55 of 62 event/markets flipped. The last row is not
  available at decision time unless you bet at the last run. That is the same gap the memory note flagged (27-35 vs
  43-19). With 5 dates, no interval here is reliable.
- **V10 and both ARM-B rules are effectively one cheap-side rule.**
  - Why: they predict a near-constant 49.4-49.6% home cover. The side rule then bets whichever side is priced at
    49-50 c or less, and gross is about break-even (-1.7%).
  - Consequence: line ARM B and V10 ARM A placed the identical 114 bets (same keys, same sides). ARM B's line fit
    (slope 1.0015, sigma 13.3) is also near-constant.
  - Line ARM A is different: fit on the train split, its slope is 0.963, so it leans to the underdog on big lines. It
    made +8.4 U (61-50), with an interval that spans 0.

## ARM A (frozen through 2025-26) vs ARM B (weekly refit with 2026-27 games settled strictly before each decision)

Refits ran at 00:00 ET on 11-08, 11-15 and 11-22. The in-season keys used were 0, 58 and 118 (0, 45 and 96 games), at
most 1.1% of the training rows. The first refit uses no in-season game, so every decision before 11-15 gets the
all-prior-seasons fit.

| Model | Bets | A | B | Paired B - A per key [95%], d 18 |
|---|---|---|---|---|
| V10 cover shrink | both, same side | 111: 53-58, -6.70 U | 111: identical | |
| | both, opposite sides | 0 | 0 | |
| | only one arm | only A: 3, 2-1, +0.86 U | only B: 6, 4-2, +1.69 U | |
| | neither | 36 keys | | **+0.83 U over 120 keys; per key +0.007 [-0.027, +0.043]** |
| Line baseline | both, same side | 87: 46-41, +3.74 U | 87: identical | |
| | both, opposite sides | 3: 3-0, +2.69 U | 3: 0-3, -3.00 U | |
| | only one arm | only A: 21, 12-9, +1.97 U | only B: 24, 9-15, -6.57 U | |
| | neither | 21 keys | | **-14.23 U over 135 keys; per key -0.105 [-0.241, +0.029]** |

- **Training on this season's games changes almost nothing for V10.** Its coefficients barely move (slope -0.029,
  -0.027, -0.029), so 111 of 114 bets are shared.
- **For the line baseline, ARM B did worse (-14.2 U).** The cause is that it is refit on all prior seasons, not the
  in-season games:
  - B0, the all-prior fit with no 2026-27 games, already has slope 1.0015;
  - in-season games moved the slope by under 0.002;
  - the A-vs-B gap is the train-split slope (0.963) vs the all-prior slope (1.0015).
  - The 95% interval spans 0, so this is not evidence either way.
- **Not refit in either arm:**
  - served v9 spread, v9 / v9.2 totals and lr-v5 moneyline: their replay failed phase-1 parity, so a refit would not
    be the served model;
  - anchor-v10: its lambda is fixed;
  - S2: its thresholds are fixed by rule, with no fit.
- **Served v9 spread keys where V10 ARM A does not bet the served side:** 98 keys, 49-49, -6.48 U, -6.6%
  [-20.6, +8.3].

## Cumulative net units by game ET date (selected dates)

| ET date | v9 spr | v9.2 tot | lr-v5 ML | V10 A | V10 B | line A | line B | S2 | anchor spr (first) | anchor tot (first) |
|---|---|---|---|---|---|---|---|---|---|---|
| 2026-11-08 | -0.4 | 0.0 | 0.0 | -2.1 | -2.1 | -3.1 | -2.1 | 0.0 | 0.0 | 0.0 |
| 2026-11-10 | -0.4 | 0.0 | 0.0 | -5.4 | -5.4 | -8.3 | -5.4 | 0.0 | 0.0 | 0.0 |
| 2026-11-12 | -3.3 | 0.0 | 0.0 | -10.5 | -9.5 | -8.7 | -10.5 | 0.0 | 0.0 | 0.0 |
| 2026-11-14 | -3.5 | 0.0 | -3.1 | -10.8 | -9.8 | -6.9 | -10.8 | 0.0 | 0.0 | 0.0 |
| 2026-11-16 | -8.1 | 0.0 | -1.7 | -9.0 | -7.2 | -3.4 | -9.0 | 0.0 | 0.0 | 0.0 |
| 2026-11-18 | -8.0 | 0.0 | -6.9 | +0.6 | +2.4 | +7.2 | +0.6 | 0.0 | 0.0 | 0.0 |
| 2026-11-20 | -7.9 | 0.0 | -8.1 | -2.4 | -0.6 | +8.0 | -2.4 | 0.0 | 0.0 | 0.0 |
| 2026-11-21 | -9.2 | 0.0 | -7.4 | -6.5 | -4.6 | +5.8 | -6.5 | -1.4 | -1.2 | +0.7 |
| 2026-11-22 | -8.6 | 0.0 | -10.0 | -7.5 | -4.8 | +7.7 | -7.5 | -5.5 | +1.2 | -4.5 |
| 2026-11-23 | -6.3 | -2.3 | -12.1 | -8.7 | -6.8 | +6.4 | -8.7 | -10.9 | +4.3 | -10.7 |
| 2026-11-24 | -7.4 | -2.4 | -12.2 | -7.8 | -6.0 | +6.4 | -7.8 | -10.2 | +3.2 | -11.8 |
| 2026-11-25 | -9.6 | -5.8 | -11.5 | -5.8 | -5.0 | +8.4 | -5.8 | -10.9 | -0.2 | -9.5 |

- Every date is in `pnl_results.json` (`cumulative_units_by_date`).
- Per-bet rows are in `outputs/nba/forward_261127/pnl/pnl_rows.jsonl`. Any later cut of that file is post-hoc.
- v9.2 serves totals from 11-24 and lr-v5 serves moneylines from 11-13; S2 and anchor depend on the 11-21 capture.

## Disclosures

- **Outcomes were already seen.** Read 1 had already reported outcome cells for the served models, S2 and anchor per
  key. To avoid choosing thresholds after the fact, every unpinned rule uses only the operator's example rule
  (candidate probability − real ask ≥ 0), and "all keys as served" is shown beside it.
- **Single-test MDEs.** Each ROI MDE is single-test and unclustered, so the true MDE is larger.
- **Unreliable intervals.** v9.2, S2 and anchor have 3 to 5 game dates; their intervals are marked unreliable.
- **Reads and edits.** This is the last allowed read under addendum-2 (the guard refuses a second). Addendum-1 and its
  verdicts (all INSUFFICIENT-N) are unchanged. Nothing under `scripts/nba_research/lab_261127/`, `src/`, `config/` or
  `outputs/ncaab/` was edited.
