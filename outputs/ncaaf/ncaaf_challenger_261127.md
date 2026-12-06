# NCAAF research challenger "v7.2-candidate" vs the served model (v5 / v5.2)

**Research only.** The candidate is `ncaaf-research-v71-v6-v7-candidate-261127`; it is **not** the src model
`cfb-structural-v7.2`. It is not served, not promoted and not wired into any job. No `src/` or config file was
edited, and nothing was written to a ledger or state file.

**What the candidate is.** Frozen v7.1 (stage 2 fit <= 2022-11-11) for the margin and P(home win), plus two
phase-1 heads fit on the train window only:
- **V7** (pace x points per drive) is added to v7.1's total, and the same shift is applied to P(over).
- **V6**, a beta calibration, is applied to v7.1's P(home cover).

Spec sha `827d292c7f39`. Addendum-4 `rule_challenger_261127.json` (sha `01669542b355`) was committed in 768f7535
before any read; the three window reads are in 2e09321f. Prices are in percent or cents.

## Headline: all settled 2026 games the candidate and the served model can both be built for (W2 + W3)

The candidate's fits stop in 2025, so every 2026 game is out-of-sample for it.
- **W2:** 764 games, 2026-08-29 to kickoff 2026-11-21T01:00Z. Served = v5.2 as the v5 engine replay.
- **W3:** 62 fresh games, 2026-11-21 to 2026-11-26 (58 of them on 2026-11-21). Served = the champion as served:
  cfb-structural-v5 before 2026-11-23 and v5.2 after, using its ledger projection and moneyline probability.

The pooled column is the game-weighted mean of the two window estimates. It has no CI, because each window allows
only one logged read; W2 dominates it (764 of 826 games).

### Accuracy (positive difference = candidate more accurate)

| Metric | Served | Candidate | Difference, W2 (n, 95% CI week; date) | W2 verdict | Difference, W3 (n, 95% CI date) | Pooled point estimate (826) |
|---|---|---|---|---|---|---|
| Margin MAE (points) | 13.74 / 10.47 | 12.93 / 10.76 | **+0.815** (764, [0.244, 1.461]; [0.269, 1.371]) | IMPROVES-ACCURACY | -0.289 (62, [-0.949, -0.043]) | +0.73 |
| Margin RMSE | 17.17 / 13.47 | 16.16 / 13.39 | MSE +33.6 ([10.6, 57.7]) | IMPROVES-ACCURACY | MSE +2.1 | |
| Total MAE (points) | 12.91 / 11.15 | 12.78 / 11.43 | +0.126 (764, [-0.136, 0.397]) | INSUFFICIENT-N (MDE 0.37) | -0.277 (62, [-4.04, -0.14]) | +0.10 |
| Total RMSE | 16.04 / 14.13 | 15.78 / 14.16 | MSE +8.0 ([0.5, 16.5]) | IMPROVES-ACCURACY | MSE -1.0 | |
| Winner accuracy % | 73.7 / 76.7 | 74.5 / 74.2 | +0.8 points ([-1.0, 3.0]) | INSUFFICIENT-N | -3.3 points | |
| ML Brier | 0.1727 / 0.1751 | 0.1618 / 0.1831 | **+0.0109** (764, [0.0034, 0.0193]) | IMPROVES-ACCURACY | -0.0141 (60, [-0.0158, 0.0165]) | +0.0091 |
| ML log-loss | 0.515 / 0.529 | 0.484 / 0.540 | +0.031 ([0.007, 0.056]) | IMPROVES-ACCURACY | -0.029 | |
| Cover Brier at the line | 0.283 / n/a | 0.250 / 0.251 | **+0.0328** (737, [0.0134, 0.0518]) | IMPROVES-ACCURACY | served has no probability at the capture line | |
| Over Brier at the line | 0.250 / n/a | 0.259 / 0.261 | -0.0088 (747, [-0.0175, 0.0003]) | INSUFFICIENT-N | n/a | |

How to read the table:
- **Values** are given as W2 / W3.
- **W2 verdicts** use each metric's own p (W2 is provisional, so no Holm adjustment).
- **W3 week CIs** are not usable: there are 2 ISO-week clusters, so only the date CI is shown.
- **Over Brier:** v5.2's over probability is shrunk to exactly 50%, so its Brier is 0.250 by construction.

### PnL (settled 2026, W2 + W3 summed)

Each bet is 1 unit on a first-sighting key at the real snapshot ask, net of the 0.07 p (1 - p) fee. The rule is to
bet when probability minus ask minus fee >= 0.

| Rule | Market | Bets | Units net (W2 / W3) | ROI net |
|---|---|---|---|---|
| Candidate | moneyline | 83 | +2.71 (-6.51 / +9.22) | +3.3% |
| Candidate | spread | 34 | -1.48 (-0.69 / -0.79) | -4.4% |
| Candidate | total | 91 | -18.03 (-11.32 / -6.71) | -19.8% |
| **Candidate, all** | | **208** | **-16.80** | **-8.1%** |
| Served, same rule (its own as-served probability at the key's contract) | moneyline | 69 | +7.32 (-5.58 / +12.90) | +10.6% |
| Served, same rule | spread | 85 | +7.71 (-3.44 / +11.15) | +9.1% |
| Served, same rule | total | 81 | -15.88 (-17.79 / +1.91) | -19.6% |
| **Served, same rule, all** | | **235** | **-0.85** | **-0.4%** |
| Served as served, Flat v5 | ML / spread / total | 96 / 102 / 104 | +2.83 / +7.67 / -11.89 | +3.0% / +7.5% / -11.4% |
| Served as served, Main v5 | ML / spread / total | 17 / 31 / 31 | -2.49 / +2.02 / -7.92 | -14.6% / +6.5% / -25.5% |

- **Uncertainty:** the ROI MDE is 38 to 284 points for every row, and game-clustered CIs span about plus or minus
  30 to 90 points. These are descriptive, not a test.
- **Served as served (W2 / W3 split):** Flat v5 ML -0.29 / +3.12, spread -8.27 / +15.94, total -13.08 / +1.20.
  Main v5 ML -1.35 / -1.14, spread -0.43 / +2.45, total -10.24 / +2.32.
- **v5.2 (champion since 2026-11-23)** has only 2 to 5 settled first sightings per market and tier.

**What the headline says.**
- **Accuracy:** on the settled 2026 games, the candidate predicts results more accurately than the served v5.2:
  margin (+0.8 points of MAE), winner probability (ML Brier +0.011) and cover probability (+0.033). On totals it is
  level. The 62 fresh W3 games lean the other way on point estimates, but at that n nothing can be told apart (MDE
  2.35 margin points).
- **Money:** being more accurate on results does not make money against Polymarket. The candidate's own bets lose
  16.8U, about the same as or worse than the served model's. The market is still more accurate than both (W2 margin
  MAE: ESPN close 11.87, candidate 12.93).

## Windows: confirmatory vs provisional

| Window | Games | Status | Why |
|---|---|---|---|
| W1, phase-1 holdout 2024-09-08..2026-01-20 | 1,691 | PROVISIONAL | Read before by phase 1. No Polymarket quotes, so no PnL. |
| W2, settled 2026 to 11-21 | 764 | PRIMARY test set, PROVISIONAL | Out-of-sample for the candidate, but earlier reads looked at these games for the old models and rules, and the candidate was assembled from phase-1 findings. |
| W3, fresh 2026 games after 11-21 | 62 | The only confirmatory window | INSUFFICIENT-N on every metric (pinned family margin MAE, total MAE, ML Brier, Holm; MDE 2.35 / 1.49 points / 0.039). |

W1 agrees with W2: margin MAE +0.557 [0.289, 0.833], ML Brier +0.0068 [0.0025, 0.0113] and cover Brier +0.0157
[0.0096, 0.0224], all IMPROVES-ACCURACY; total MAE +0.149 [-0.024, 0.323], NO-DIFFERENCE.

**How W3 was built.** 121 games in the window were priced by the production v7.1 serving path
(`price_v7_slate`), read-only from the runtime crawl, with each game fit at its research decision time. The research
projection from the captured inputs reproduces the serving mean within 7e-5 points. 62 of those games have a served
v5/v5.2 projection; the rest are games the served model did not cover (mostly FCS).
- **Data cutoff:** the local live play-by-play and the ESPN finals cover games through kickoff 2026-11-27T01:00Z.
  No scraping was needed.
- **Lines** for cover and over are the last ESPN pre-kickoff capture, not a post-final close.

**Shuffled-outcome check:** a within-week derangement of the candidate's margin and total passed 0 of 10 trials in
each window.

**Next fresh-data confirmation.** At the per-game spread of the paired differences seen in W1, confirming W2's
effect sizes on fresh games needs about:
- margin MAE (+0.8 points): about 520 games;
- ML Brier (+0.011): about 760 games;
- a 0.25-point margin effect: about 5,500 games.

The rest of 2026 (conference championships and bowls, about 50 FBS games) cannot get there. **The earliest
realistic confirmation is about weeks 6-7 of the 2027 season (early to mid October 2027), with about 520 fresh games**,
provided the candidate is shadowed from week 1.

## Recommendation (recommendation only, not a decision)

**Keep shadowing.** On the settled 2026 games and on the prior-season holdout, the candidate is more accurate than
the served v5.2 on margin, winner probability and cover probability. Its frozen-on-2025 fits make 2026 out-of-sample
for it. But:
- the only truly fresh window (62 games) cannot confirm anything, and its point estimates lean the other way;
- the total-side gain (V7) is small;
- it makes no money against the market.

A promotion review would really be a review of the v7.1 family's margin model against v5. That is the operator's
open v7.1 / v7.2 decision, which this does not make. The research candidate adds only the V6 cover calibration and
the V7 total head to v7.1.

## Proposed shadow wiring (plan only; no code was changed)

1. **Artifact.** Add `config/models/cfb-structural-v7.1-v6v7.json` (hash-verified like v7.1's), carrying v7.1's
   fields plus `cover_calibration` (the three pinned beta coefficients) and `total_head` (the V7 ridge parameters
   from `frozen_heads.json`).
2. **Pricing.** Add a v7-family version in `src/model_prediction/models/cfb_structural_v7.py`, which already
   switches on artifact fields:
   - `price_game` / `model.price` would add the V7 adjustment to `mu_total`, shift P(over) and P(under), and apply
     the beta calibration to P(home cover) and P(away cover);
   - margin and moneyline are unchanged.
3. **Routing.** Register it in `config/production.yaml` as a Flat-only NCAAF challenger (`challengers.NCAAF`). It
   is then priced by `models/cfb_structural_v7_challenger.price_challenger_slate`, which
   `models/college_football.build_cfb_slate` already calls after the champion. `cli/forecast._forecast_cfb_sport`
   keeps any version outside v2–v5 to the research and Flat tiers, so the shadow carries zero Main units and never
   reaches the buyer.
4. **Shortcut.** It needs no new data, because the served v7.1 Flat rows already store the expected-metric inputs
   (`model_inputs.home_expected` / `away_expected`). Until wired, `scripts/ncaaf_research/challenger_261127` can
   rebuild the candidate for any priced game from those inputs.

## Reproduction

- **Rebuild W3** (no outcomes read): `python scripts/ncaaf_research/challenger_261127/challenger.py build`.
- **Then:** `coverage`, `rule`, `verify-pin`, and `run --window W1|W2|W3 --opt-in <token>`.
- **Reads:** each window allows exactly one, logged in `outputs/ncaaf/challenger_261127/read_log.jsonl`.
- **Artifacts:** `outputs/ncaaf/challenger_261127/` (candidate_spec, w3_rows and w3_manifest, coverage, and
  result_W1/W2/W3).
- **Tests:** `tests/research/test_ncaaf_challenger_261127.py` covers the pins, the research-only name, contract
  complementarity, V6/V7 effects, the one-read-per-window guard, opt-in and MDE scaling.
