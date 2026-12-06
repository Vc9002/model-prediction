# NBA research challenger "v9-avail-candidate": build, test, compare (quick-261127-fwd, addendum-4)

**Research only.** The candidate is not served, not promoted and not wired into any job. Nothing under `src/`, the
config, the ledger or the buyer state was written. The spec was pinned before any candidate outcome read: addendum-4
sha256 `716669dfb4ed`, commit 66a7e6d7, candidate hash `4d00aa3c8196`, outcome-free counts in 013f54d6.

**What it is.** Line + availability correction: home margin = line + c_m, total = line + c_t.
- Why the line: phase 1 and the addendum-3 read found v9's margin is less accurate than the line itself.
- The correction comes from point-in-time official NBA injury reports, weighted by each player's minutes over the
  team's last 10 games. These are the phase-1 N11 features, rebuilt point-in-time; they matched the phase-1 library
  exactly on 400 of 400 2025-26 games.
- It is trained on 2021-22 to 2025-26 only, with a 60/20/20 date split and the ridge alpha chosen on validation.
- The fitted correction is small: −3.14 points per unit of minutes-share lost (home minus away) on the margin. On
  2026-27 games the average absolute correction is 0.23 points on the margin and 0.49 on the total.

## Headline: settled 2026-27 games (W2, PRIMARY test set, through 2026-11-25)

The candidate is frozen on 2025-26 and earlier, so these games are out-of-sample for it. They are labelled
PROVISIONAL only because reads 1 to 3 looked at these games for the old models.

Games covered:
- 123 spread and total games (6 have no injury report by the decision time, so the candidate makes no call);
- 90 moneyline games;
- 17 game dates, 2026-11-08 to 11-25.

### Accuracy (same games; improvement > 0 means the candidate is more accurate)

| Comparison | n (dates) | Reference / candidate | Improvement [95%] | K-adjusted [98.3%] | Holm p | MDE | Label |
|---|---|---|---|---|---|---|---|
| P1: candidate vs the line itself (margin MAE) | 123 (17) | 10.768 / 10.817 | **−0.049 [−0.094, −0.007]** | [−0.104, +0.003] | 0.045 | 0.077 | INSUFFICIENT-N |
| P2: candidate vs served v9 (margin MAE) | 123 (17) | 11.481 / 10.817 | **+0.66 [+0.13, +1.25]** | [+0.03, +1.37] | 0.028 | 1.11 | INSUFFICIENT-N |
| P3: candidate vs served total (total MAE) | 123 (17) | 14.774 / 14.308 | +0.47 [−0.01, +0.96] | [−0.12, +1.07] | 0.060 | 0.89 | INSUFFICIENT-N |

The pinned rule labels any test with fewer than 200 games INSUFFICIENT-N.

| Other accuracy, same games | Candidate | Served | Line / baseline |
|---|---|---|---|
| Cover Brier at the served line | 0.2516 | v9 0.2620 | line baseline A 0.2494; coin flip 0.2500 |
| Over Brier at the served line | 0.2498 | 0.2492 | n/a |
| Total MAE | 14.31 | 14.77 | line 14.32 |
| Moneyline accuracy / Brier (90 games) | 64.4% / 0.2278 | lr-v5 61.1% / 0.2247 | n/a |

### PnL (1 U flat, first-sighting keys, real ask from the snapshot, fee-netted)

The same bet rule applies to every model: bet the side where the model's probability minus the real ask is at least
0.

| Rule | n (games, d) | W-L | Units net / gross | ROI net [95%] | ROI MDE |
|---|---|---|---|---|---|
| Spread: v9 as served (all keys) | 156 (129, 18) | 77-79 | −9.64 / −4.61 | −6.2% [−14.4, +1.1] | 21 pts |
| Spread: v9 probability, rule | 143 (127, 18) | 69-74 | −10.68 / −6.08 | −7.5% [−20.4, +5.5] | 22 |
| **Spread: candidate, rule** | 100 (86, 17) | 44-56 | −13.61 / −10.54 | **−13.6% [−37.4, +8.9]** | 27 |
| Spread: line baseline A, rule | 111 (99, 17) | 61-50 | +8.39 / +12.63 | +7.6% [−12.7, +24.4] | 26 |
| Total: v9 as served | 142 (117, 16) | 67-75 | −17.20 / −13.00 | −12.1% [−23.3, −0.0] | 22 |
| Total: v9 probability, rule | 125 (106, 16) | 66-59 | +0.09 / +4.38 | +0.1% [−16.3, +16.6] | 24 |
| **Total (v9-era keys): candidate, rule** | 77 (69, 15) | 39-38 | −1.58 / +1.06 | **−2.1% [−26.1, +21.7]** | 31 |
| Total: v9.2 as served | 25 (22, 3) | 10-15 | −5.78 / −5.11 | −23.1% (unreliable, 3 dates) | 54 |
| Total: v9.2 probability, rule | 17 (15, 3) | 7-10 | −3.32 / −2.84 | −19.5% (unreliable) | 66 |
| **Total (v9.2-era keys): candidate, rule** | 17 (16, 3) | 11-6 | +4.26 / +5.01 | +25.1% (unreliable) | 66 |
| Moneyline: lr-v5 as served | 96 (96, 13) | 60-36 | −11.50 / −9.70 | −12.0% [−24.4, +2.3] | 20 |
| Moneyline: lr-v5 probability, rule | 93 (93, 13) | 44-49 | +8.72 / +12.86 | +9.4% [−15.3, +35.1] | 42 |
| **Moneyline: candidate, rule** | 43 (43, 12) | 18-25 | −8.64 / −7.46 | **−20.1% [−47.1, +5.6]** | 47 |

The candidate made no call on 7 spread keys, 9 v9-total keys and 6 moneyline keys, because no injury report existed
by the decision time.

**Plain reading of W2.**
- **Availability did not improve on the line.** The candidate's margin was 0.05 points per game *worse* than the line
  itself, with a plain 95% interval below 0.
- **It beats served v9 (+0.66 points), but only because it starts from the line.** The line alone beats v9 by about
  the same amount.
- **On PnL** every interval spans 0. The candidate's spread and moneyline bets lost more than the served ones did
  under the same rule.

## W1: prior-season holdout (2025-26 games after 2025-10-24, n 1,203, 161 dates)

This window was partly read before: the phase-1 holdout, the v9.2 shrink fit, the availability ablation and the
anchor work all touched 2025-26. "Served" here is the phase-1 **replay** of v9, which failed deep parity and has no
live availability term.

| Comparison | Reference / candidate | Improvement [95%] | K-adjusted | Holm p | Label |
|---|---|---|---|---|---|
| P1: candidate vs close line (margin MAE) | 10.817 / 10.809 | +0.008 [−0.014, +0.030] | [−0.019, +0.035] | 0.502 | **NO-DIFFERENCE** |
| P2: candidate vs v9 replay (margin MAE) | 11.470 / 10.809 | +0.66 [+0.44, +0.88] | [+0.39, +0.94] | 0.0015 | IMPROVES-ACCURACY (from the line) |
| P3: candidate vs v9 total replay (total MAE) | 15.353 / 14.516 | +0.84 [+0.46, +1.21] | [+0.38, +1.29] | 0.0015 | IMPROVES-ACCURACY (from the line) |

Other W1 numbers:
- Cover Brier at the close: candidate 0.2498, v9 replay 0.2650, coin flip 0.2500.
- Total MAE: candidate 14.52, line 14.50.
- Moneyline: the candidate (line-based here) is right 70.2% of the time with Brier 0.193; the lr-v5 replay (partly
  in-sample) is right 68.0% with Brier 0.206.
- PnL proxy with both sides priced at the pinned 50.5 c plus fee, so these are not real prices:
  - candidate spread +1.3% [−6.1, +8.1] on 733 bets;
  - v9 replay −8.3% [−13.6, −3.1];
  - candidate total −1.2% [−7.5, +5.0];
  - v9 total replay −8.7%.

## W3: fresh games (after 2026-11-25)

- There are **0** settled games that can be built PIT now, so the read refused, as pinned.
- At about 7.2 games a day, 200 fresh games should be settled around **2026-12-24**.
- MDE at 200 games: P1 0.060, P2 0.87, P3 0.70 points.
- This needs ongoing local injury-report capture (the runtime PDFs are being captured) and ingested scores. Nothing
  new is scraped.

## Recommendation (no action taken)

**Do not shadow-wire v9-avail-candidate.** The pinned bar was: W2 P1 positive with its 95% interval above 0, and W1
P1 not WORSE. W2 P1 is negative (−0.049 [−0.094, −0.007]) and W1 P1 is NO-DIFFERENCE (+0.008). Official
injury-report availability, measured 60 or more minutes before tip, adds nothing to the line. The line already prices
it.

**The accuracy gain that does replicate is "start from the line".** A line-anchored margin beats v9 by about 0.66
points per game in both the prior season and 2026-27. If the goal is more accurate predictions, the candidate worth a
governed shadow is v9 replaced by line + a small learned correction. The correction should not be this availability
term. Any promotion goes through `model_promotion`, not this research.

## Proposed shadow-wiring plan (PLAN ONLY, no code changed)

If the operator still wants this, or a line-anchored successor, in shadow:
1. **Model.** Add a research-tier model id (for example `nba-spread-line-avail-shadow`) as a frozen artifact under
   the runtime `models/`. Its contract: line + c(availability); its inputs are the official report rows observed by
   the decision time and minutes over the last 10 settled games. It fails closed with `NO_CALL_NO_REPORT_AT_CUTOFF` /
   `NO_CALL_NO_MINUTES_HISTORY`.
2. **Data.** Schedule the existing injury-report PDF capture and parser for every slot. The research archive stopped
   2026-11-20; the 11-20 game day only saw the previous night's report. Keep the live box captures for the minutes
   history.
3. **Serving path.** Follow the shadow-feature pattern: a dispatch branch in `learned_forward.py`, gated by its own
   feature-name constant, and inert until an artifact lists it. Write to the flat / research ledger only, with zero
   units. Do not add it to the buyer whitelist or cohorts.
4. **Evaluation.** Use the W3 rule above: P1 vs the line at 200 or more fresh games, Holm K = 3, real-ask PnL
   descriptive. Then the walk-forward validation contract, and the `model_promotion` command if, and only if, it
   passes.

## Disclosures

- **W1 crash and one re-run.** The first W1 read crashed in its reporting code (an AttributeError) after logging the
  read and before any result was written or printed. I fixed the bug, which was in reporting only (the spec is
  unchanged), and re-ran once through a narrow `--resume-after-crash` guard: exactly one prior attempt, no results
  file. Both attempts are in `read_log_w1.jsonl`.
- **Line mismatch.** The candidate is trained on residuals to the **close** line, the only line history held, which
  already prices late news. It is applied to the earlier Polymarket decision line.
- **Moneyline candidate differs by window.** In W2 it is the Polymarket ML mid plus the correction. In W1, which has
  no mid, it is close-line based. The W1 moneyline numbers are descriptive only.
- **Report-capture gap.** Runtime injury-report PDFs for 11-21 to 11-27 were parsed read-only with the existing
  parser into `outputs/nba/challenger_261127/injury_rows_runtime.jsonl.gz` (sha256 in `candidate.json`).
- **Untouched files.** Other sessions' untracked files (`injury_latency_events.csv` and others) were not used or
  touched. Nothing under `outputs/ncaab/`, `src/` or `config/` was edited.
