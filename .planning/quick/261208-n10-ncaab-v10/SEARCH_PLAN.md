# v10 search (operator 2026-12-08: improve v9 100 times). Written before any score.

Variants per market (A = inputs v9 already extracts, P = shuffled-noise placebo, B = library): {'spread': {'A': 100, 'P': 20, 'B': 28}, 'total': {'A': 100, 'P': 20, 'B': 28}}

- Rank: RMSE of the forecast without the line, folds 2023 and 2024 pooled. The search frame holds no later season.
- Winner: the best tier A variant or tier A ensemble (mean of the best 3, 5 or 10; or greedy up to 10). One per
  market, no second pick. Tier B is reported as leads only (no live extractor).
- A winner that does not beat the best placebo on 2023-24 is labelled noise.
- Check: the frozen winner once on folds 2025 and 2026 against v9, with a date-cluster interval, split by games
  played under 8 and 8 or more. These seasons were read in earlier rounds, so this is development evidence.
- Fold 2023 trains on 2022 alone, where prior-season player columns are empty.
- Earlier candidate count: 18.

## After the review (pass with nits)

- The 2023-24 gain is a selection score, not evidence: the greedy blend was fitted to those rows. The placebo
  comparison was not like for like (placebos got no blending), so do not cite it.
- Result: slightly lower margin and total error than v9; no better at winners or at sides against the line.
- The 2026-27 reproduction check for totals covers the 855 lined games, not all 1,621.
- A spread push would be graded wrongly in the season script; these games had none.

