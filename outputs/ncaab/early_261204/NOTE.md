# How to quote the NCAAB-7 result (added 2026-12-04 after an independent review)

The pin and JSON outputs are left as written. Nothing meets the pinned support rule; no serving change.

- **"Points only" is measured against the walk-forward refit reference, not served v7.** Against v7 in pooled
  development, S2 is slightly worse (margin RMSE +0.0005, MAE +0.0013) and S1 flat (-0.00007, +0.0007). Two
  held-season intervals below zero are outside the pinned rule and are not support.
- **Compression:** in 2017-18 to 2024-25, v7's favourite-signed bias grouped by its own margin is within
  0.18 and slopes are 0.94-1.01. In 2025-26 it is larger: +0.73 at own margin 15-20 and +1.22 at 20+ (449
  games), against +2.26 at lines of 20+. Grouping by line selects games differently from grouping by v7's own
  mean. Development seasons before 2022-23 use v7 constants fitted on later seasons, and 2022-23 and 2023-24
  are leave-one-season-out. Opener misses also include a home-side level term (intercept +1.6 development,
  +4.0 in 2025-26).
- **Carry-over:** prior form and strength (2 or more) were tested at previous-season game weight 0 or 0.1
  only; every choice sits at the top weight and lowest strength. Higher weights rest on v7's earlier
  selection and were not re-tested.
- Not covered by tests: the continuity fit, the tiered carry-over, the label override and the read-once
  guard.
