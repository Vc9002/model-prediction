# Model research report, 2026-11-27

Written for: Vincent, to decide what to do next with NCAAB, NCAAF and NBA.

## Bottom line
1. **Beating the market:** no model, feature or betting rule beat the market after fees in any of the three sports. On the settled 2026-27 games the served models lose money after fees, though every result is inside noise (a few weeks of games).
2. **Accuracy:** a few real gains exist, mostly from fixing bias and overconfidence, and from NCAAF v7.1 replacing v5.2.
3. **Training on this season's games:** no difference so far, because there are too few of them.
4. **Nothing was changed.** Serving, config, calibrators, ledger and buyer state are untouched. Everything is research.

## How it was tested
- **Test set:** the settled 2026-27 games.
- **Training:** every candidate was trained on seasons through 2025-26 only.
- **Pre-registration:** each plan was committed before any result was read, with the smallest effect the sample could detect. Each test was read once.
- **Provisional labels:** a few games were read more than once, so those results are labelled provisional.
- **PnL:** 1U flat at the real Polymarket ask, net of the taker fee 0.07 x p x (1 - p), first sighting only.

## Results by sport

### NCAAF
| Question | Answer |
|---|---|
| Is v7.1 more accurate than the served v5.2? | Yes. Margin error 12.93 vs 13.74 points (+0.8 [0.24, 1.46]). Provisional. |
| Is it as accurate as the ESPN close? | No. The close is 11.87. |
| Do V6 (cover calibration) and V7 (total feature) help? | V6 fixes calibration (+0.0161 cover Brier). V7 cuts total error by 0.115 points (first read). Neither creates bets that win. |
| Does it make money? | No. v7.1-based rules lose 8% to 27% at the real ask. |
| Is the 2026 gap to the close an early-season problem? | Mostly. Weeks 1-4 carry 79% of the excess. From week 5 it is indistinguishable from prior seasons. |
| Do new features help (play-by-play, QB, returning production, portal)? | No. One margin-cap tweak gained 0.037 points, and half of that is a mean shift. |
| Does a line-plus-correction model help? | No. Nothing beats the line. |
| Does trading as a maker help? | About zero under the rebated fee (0.0695 with 70% rebated, unverified for this account). |

### NBA
| Question | Answer |
|---|---|
| Is v9 accurate? | No. Its margin is 0.68 points worse than a plain fit to the line. Its cover probability carries no information. |
| Does injury and availability information help? | No. It adds nothing beyond the line. |
| Do the served models make money? | No. v9 spread -6.2%, v9 total -12.1%, lr-v5 moneyline -12.0% net of fees. |
| Is the stale-total idea real? | No. Polymarket doesn't keep the old price after a line move. |

All NBA tests came back INSUFFICIENT-N (129 games against the 200 needed).

### NCAAB
| Question | Answer |
|---|---|
| What is wrong with the served models? | Total v6 runs about 2 points high this season, and its probabilities are overconfident. |
| What fixes it? | A 1.79-point shift improves total error by +0.185 [0.031, 0.328]. It hurt on prior seasons, so it may be specific to this season. |
| Do other fixes help? | No. Segment corrections, rating and recency changes, calibration and a line blend all failed to beat the served model or the close. |
| Does it make money? | No. Spread v7 -6.2%, total v6 -3.4%, v7m moneyline -12.5% net of fees. |

All the confirmatory NCAAB tests came back INSUFFICIENT-N or NO-DIFFERENCE.

## What this means
- **The market is hard to beat.** The served models add little beyond the line. The ESPN close beats every model on accuracy.
- **The fixes that work are small:** removing the total bias in NCAAB, shrinking overconfident probabilities, and moving NCAAF from v5.2 to v7.1.
- **Samples are small.** A few weeks of games can only detect effects of 17 to 100 ROI points, so several results are INSUFFICIENT-N, not disproven.

## Decisions for you
1. **NCAAF:** do you want a governed promotion review of v7.1 (with V6 calibration and V7 totals)?
2. **Shadow logs (read-only, outside the daily run):** the bias-corrected NCAAB total, the decision-time Polymarket-implied centre, and a line-implied moneyline probability.
3. **Maker execution:** do you want the free paper poller (step 0)? The real-money maker cohort should wait for step 0.
4. **Data:** fetch the missing 2026-27 NCAAB player and CBBD data, and NBA box scores (ESPN's terms flag automated extraction)?

## Caveats
- **Terms:** ESPN and Polymarket site terms forbid automated extraction.
- **Fees:** the maker fee and the 70% rebate are unverified for this account.
- **Commit signatures:** several research commits are signed Opus 5.5, not Sonnet 5.5. They are not amended.
- **Summaries:** subagents couldn't write SUMMARY.md, so some quick-task summaries exist only in the hand-backs.

## Where the details are
`outputs/{ncaab,ncaaf,nba}/*_261127.md` (one verdict doc per test) and `docs/handoffs/HANDOFF.md`.
