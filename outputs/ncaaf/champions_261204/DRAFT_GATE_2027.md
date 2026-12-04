# DRAFT, NOT REGISTERED: NCAAF champion accuracy gate for 2027

Proposed id `ncaaf-champion-accuracy-2027` (new id). It does not edit `cfb_v7_2027_gate.json` or
`docs/CFB_V7_2027_GATE.md`. It binds only if the operator approves it and it is committed before 2027 week 0.

- **Arms.** `cfb-structural-v5.2` against the `cfb-structural-v7.1` family (v7.2 has the same margin, total and
  winner figures), both artifacts frozen by hash at week 0. A refit after week 0 restarts the count. The gate is the
  same whichever of the two is serving: if v7.x is promoted earlier, v5.2 keeps being recorded and a failed read is
  grounds to roll back.
- **Population.** Every FBS-involved game from week 0 through the conference championships, not only priced games
  or picks. Each arm's margin, total and home-win probability recorded with `observed_at_utc` before kickoff; the
  last record before kickoff counts. Bowls and playoff games are reported apart. A per-game log of both arms does
  not exist yet and must be built before week 0 (operator approval needed).
- **Inputs.** As served. v7.x preseason inputs must be dated as-published captures taken before week 0; if they are
  not, the read says so and does not speak to as-published accuracy.
- **Read.** Once, after the 2027 conference championships, on games both arms recorded. Needs at least 600 games
  over at least 12 weeks and 95% coverage of eligible finals; otherwise INSUFFICIENT. Before that: counts only.
- **Statistics.** Paired per-game difference, v7.x minus v5.2; 95% percentile bootstrap resampling weeks, 10,000
  draws, seed fixed at registration.
- **Margin and moneyline.** PASS if the margin MAE interval lies below zero and the winner Brier interval does not lie
  wholly above zero. FAIL if the margin MAE point difference is not below zero. Anything else: NOT ESTABLISHED.
- **Total, decided apart.** v7.x takes the total only if its total MAE interval lies below zero and its FBS-FCS total
  bias is no larger in size than v5.2's. Otherwise the total stays as it is.
- **Reported, not deciding.** Weeks 1-4 and 5+, FBS-FBS and FBS-FCS, margin and total bias (predicted minus actual),
  winner-correct, log loss. The research ridge and any stack of arms are descriptive only, and only if their weights
  and code are frozen before week 0.
- **Scorer.** A read command with a counts-only mode is committed and run on synthetic or counts-only input before
  week 0, with the read logged once. Without it the gate is not registered (the old gate's defect).
- **Power.** The 2025 and 2026 week intervals for v7.1 minus v5.2 imply a season margin standard error of about 0.17
  to 0.32 points. Power for a 0.73-point gain is then about 99% to 63%, and for a 0.4-point gain about 65% to 25%.
