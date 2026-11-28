# Model research report, 2026-11-27 (accuracy and profit only)

Written for: Vincent, to decide which models to improve or promote.

Two questions only: (1) how close are the predictions to what actually happened, and (2) how much did the bets make or lose. Everything is on settled 2026-27 games, with candidates trained on seasons through 2025-26. Nothing served was changed.

## Bottom line
- **Accuracy:** NCAAF v7.1 is clearly more accurate than the served v5.2. The other gains are small fixes: removing bias and overconfidence.
- **Profit:** no model or rule made a profit that can be told apart from luck. After fees the served models lose or are about break-even.
- **Training on this season's games:** no difference so far, because there are too few of them.

## NCAAF (764 settled games)
**Accuracy** (lower error is better):
| | Margin error (points) | Winner correct | Moneyline Brier | Cover Brier | Total error |
|---|---|---|---|---|---|
| Served v5.2 | 13.74 | 73.7% | 0.173 | 0.283 | 12.91 |
| v7.1 | 12.93 | 74.5% | 0.162 | 0.266 | 12.90 |
| v7.1 + V6 calibration | same | same | same | 0.250 | same |
| v7.1 + V7 total feature | same | same | same | same | 12.78 |

v7.1 cuts margin error by 0.8 points [0.24, 1.46]. V6 and V7 are smaller gains.

**Profit** (1U per bet at the real ask, net of fees):
| Rule | Bets | Result |
|---|---|---|
| Served as served (flat v5): spread / total / moneyline | 102 / 104 / 96 | +7.5% / -11.4% / +3.0% |
| Served v6.2 as served | 193 | +7.8U, +4.0% |
| v7.1-based candidate, same bet rule | 208 | -16.8U, -8.1% |
| Served model, same bet rule | 235 | -0.9U, -0.4% |

v7.1 is more accurate but its bets lose, mostly on totals. No NCAAF profit figure here is reliable, because the intervals are wide.

**Where the errors are:** weeks 1-4 carry most of the 2026 shortfall. New features, a line-plus-correction model and maker execution did not help.

## NBA (129 settled games)
**Accuracy:**
| | Margin error | Cover Brier | Winners correct |
|---|---|---|---|
| Served v9 | 11.25 | 0.261 (worse than a coin flip, 0.250) | - |
| Simple line-based fit | 10.57 | 0.249 | - |
| Injury / availability candidate | 10.82 | 0.252 | 64.4% (lr-v5: 61.1%) |

The served v9 margin is about 0.7 points less accurate than the simple fits, and its cover probability carries no information. Injury information did not add anything.

**Profit:** v9 spread -6.2%, v9 total -12.1%, lr-v5 moneyline -12.0%. The availability candidate was -13.6% on spread and -20.1% on moneyline. Every interval includes zero.

## NCAAB (495 total games, 254 spread games)
**Accuracy:**
| | Served | Best fix |
|---|---|---|
| Total error | 12.83 | 12.64 with a 1.79-point shift (+0.185 [0.031, 0.328]) |
| Total bias | -2.01 (predicts too many points) | -0.2 |
| Spread margin error | 9.89 | no fix helped |
| Moneyline winners correct | 55.8% | no fix helped |

The shift hurt on prior seasons, so it may be specific to this season.

**Profit:** spread v7 -6.2%, total v6 -3.4%, moneyline v7m -12.5%. The bias-corrected total was -5.7%, which cannot be told apart from the served model. Intervals all include zero.

## What to do next
1. **NCAAF:** a governed promotion review of v7.1 with V6 calibration and V7 totals. It is the one clear accuracy gain, but its bets lose.
2. **NCAAB:** shadow-log the bias-corrected total. It is a small fix and needs fresh games to confirm.
3. **NBA:** rebuild v9's margin so it is at least as accurate as the simple line-based fit.
4. **Profit:** none of these results is a profitable rule yet. Use more settled games before judging it, and keep betting small.

## Caveats
- A few weeks of games can only detect profit differences of 17-100 points, so most profit results are "not enough data".
- A few games were read more than once, so those results are provisional.
- Several research commits are signed Opus 5.5 instead of Sonnet 5.5.
- Details are in `outputs/{ncaab,ncaaf,nba}/*_261127.md` and `docs/handoffs/HANDOFF.md`.
