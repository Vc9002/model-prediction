# NCAAB forward read 2026-27: outcome-free coverage and MDE (quick 261127-fwd-ncaab-forward-read)

Written before any 2026-27 target outcome is joined. n is the pre-join row count (pushes and games
without a local final drop out at the join). MDE: one-sided Bonferroni alpha 0.05/K, K = 5, power 80%, per-row SD from the <= 2025-26 phase-1 holdout, no cluster inflation
(the date-clustered CI will be wider). ARM B is two-sided.

| Member | n rows | dates | range | per-row SD | MDE | phase-1 effect (bar) | n for MDE = bar | pre-join |
|---|---|---|---|---|---|---|---|---|
| a:spread:V10 | 229 | 5 | 2026-11-22 .. 2026-11-26 | 0.0821 | 0.0172 | 0.0071 | 1347 | INSUFFICIENT-N |
| a:total:V10 | 205 | 12 | 2026-11-10 .. 2026-11-26 | 0.0888 | 0.0196 | 0.0072 | 1539 | INSUFFICIENT-N |
| a:spread:J1 | 0 | 0 | - | n/a | n/a | n/a | - | INSUFFICIENT-N |
| a:total:N3 | 204 | 12 | 2026-11-10 .. 2026-11-26 | 0.0229 | 0.0051 | 0.0009 | 6141 | INSUFFICIENT-N |
| B:a:total:V10 | 205 | 12 | 2026-11-10 .. 2026-11-26 | 0.0091 | 0.0022 | 0.0072 | - | powered |

INSUFFICIENT-N rule (pinned): n = 0, or fewer than 10 Eastern game dates, or MDE above
the bar. It takes precedence over the CI: an underpowered member is INSUFFICIENT-N even if its
adjusted bound clears 0 (then reported as an underpowered positive, never a confirmation).

J1: J1's design includes N7/N8 (2026-27 PIT player features: none built) and N13/N15 (CBBD 2027 roster / AP poll: not cached; fetching is new scraping). Whole groups would be imputed, which is not the fitted model; fail closed.
