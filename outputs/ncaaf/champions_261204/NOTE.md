# NCAAF-3 and NCAAF-4: answer to the pin, with its limits (2026-12-04)

Research only; nothing promoted or served. Figures are from `compare.json` and `combine.json`: 1,685 identical games
(2025, and 2026 before 2026-11-15T06:28:59Z), 95% intervals by season-week. Negative differences favour the first
model. Every window had been read before, so everything is exploratory.

## Which deserves the champion decision

- **v7.1 and the ridge both qualify against v5.2 and are not separated from each other.** Margin MAE against v5.2:
  v7.1 -0.729 [-1.077, -0.414], ridge -0.607 [-0.906, -0.312]. v7.1 minus ridge -0.12 [-0.36, +0.11].
- v5.1 also beats v5.2 (-0.140 [-0.221, -0.053]) but is below both.
- None fails the pinned total MAE and Brier screen. v5.1's log loss is worse than v5.2's with the interval above zero
  (+0.0042 [+0.0009, +0.0071]); the rule does not screen log loss.
- The choice between the two rests on non-numeric limits. The ridge has no serving path, and it skipped CFBD priors
  because they are revised data. v7.1 uses those priors as revised today, so its point edge over the ridge is not
  clean.
- The servable form of v7.1 is v7.2, which has no `config/production.yaml` entry. All three NCAAF markets must name
  one artifact, so a decision for v7.2 moves the total too.
- v7.2's margin, total projection and winner figures are v7.1's by construction. Its one forecast difference, the
  over probability (an even split of non-push mass), was not scored here. Nothing here supports its totals: total
  MAE v7.1 minus v5.2 is -0.001 [-0.20, +0.20] pooled and +0.91 [+0.47, +1.30] on FBS-FCS, where total bias is -5.31
  against -1.72.

So: v7.2 is the form to put to the operator, as a decision on all three markets, mainly on margin and winner
probability (pooled Brier, v7.1 minus v5.2, -0.0085 [-0.0132, -0.0043]), with the total stated as unimproved and
worse on FBS-FCS.

## The gain is concentrated

About 61% of the pooled -0.73 comes from the 249 FBS-FCS games. FBS-FBS: pooled -0.33 [-0.59, -0.06], 2025 -0.43
[-0.77, -0.12], 2026 alone -0.21 [-0.60, +0.25]. This weakens the power case for the draft 2027 gate
(`DRAFT_GATE_2027.md`).

## NCAAF-4

Stacking helped; weighting by games played did not. `global` minus v7.1 -0.153 [-0.261, -0.052];
`by_games_played` minus `global` +0.016 [-0.037, +0.074]. `by_games_played` meets the pinned rule (against v7.1
-0.137 [-0.253, -0.014], against the ridge -0.259 [-0.484, -0.060]), but its gain over v7.1 is mostly 2026
(2025 -0.04 [-0.18, +0.12]). Design hindsight as stated in the pin; only 2027 can test it.

## Limits on the comparison

- Decision times differ. v5.x admit any history row that started before kickoff; v7.1 cuts at the earlier of kickoff
  and 08:00 ET with a 5-hour result buffer; the ridge uses 09:00Z and earlier dates only. The difference favours
  v5.x.
- The v5.2 arm is an engine replay with the weather and QB-availability channels inert, and it widens blowout spread
  from the model's own line, where serving uses the market line. These are not ledger rows.
- v7.1's neutral-site fix followed a read of residuals that included games inside the compared window.
- v5.2's margin slope (1.3189) was fitted on the 11-12 "pre-fix" replay rows; a recheck on 11-21
  (`cfb_v5_margin_slope_recheck.md`) recommended a refit, which v5.2 does not carry. How much of the gap that is was
  not measured.
- v5.1's winner probability is computed by a different route from the champion replay. The pin gives "engine variants
  differ" as the cause; that was not verified.
- The pin was amended once, before `compare` ran: the champion load check had cited the ridge study's refit of the
  raw projection (12.889) instead of the served engine (12.951, reproduced).
- 2023-24 figures are descriptive selection windows.
- A7: no row at or after the cutoff entered a computation. While orienting and while checking review points, existing
  cards with aggregates on later 2026 games were read (challenger, v7.1/v6.2, forward, daily and ridge reports, the
  v5 margin-slope recheck).
