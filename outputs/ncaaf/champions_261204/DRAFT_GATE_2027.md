# DRAFT, NOT REGISTERED: NCAAF champion accuracy gate for 2027

Proposed id `ncaaf-champion-accuracy-2027` (new id). It does not edit `cfb_v7_2027_gate.json` or
`docs/CFB_V7_2027_GATE.md`. It binds only if the operator approves it and it is committed before 2027 week 0.

## Before it can be registered

1. **A8** (`cfb-v7-2027-forward-gate-1`) reaches one verdict after the 2027 bowls on the same games. This gate reads
   earlier. The operator either retires A8, recorded in `docs/research/sealed_tests.md`, or keeps it, and then this
   gate is read only after A8's verdict is logged. A8 has no scorer today, and its text says v5 keeps serving.
2. **A7** (`cfb_lopsided_prereg.json`) covers 2027 games that are FBS-vs-FCS or have a closing home spread of 28 or
   more in size. This gate's margin and winner figures, and condition 4 below, report errors on those games, which
   the sealed-test rule counts as a look. That needs the operator's written approval, logged against A7. Without it,
   A7 games leave every figure and condition 4 is dropped; the operator accepts at registration that the FBS-FCS
   total is then unchecked. On 2025-26 about 61% of the margin gain came from FBS-FCS games.
3. A registry entry for `cfb-structural-v7.2` in `config/production.yaml` (it has none).
4. A per-game log of both arms (below), which does not exist.
5. A committed read command with a counts-only mode, run on synthetic or counts-only input, logging its one read.

## Gate

- **One decision for moneyline, spread and total together.** `cfb_model()` requires all three NCAAF markets to name
  one artifact, and of the v7 family only v7.2 can serve. A per-market champion would need a serving change first
  and is not part of this gate.
- **Arms.** Comparator: `config/models/cfb-structural-v5.2.json`, `artifact_hash`
  `3389a15af7d677b054b06a4759120a1c6ccaf511476be9aa4ffcd1a171f0106b`. Candidate:
  `config/models/cfb-structural-v7.2.json`, `artifact_hash`
  `807204808070d934a9379b3ebc6912a8a34b756d9f88a0bf9502e9703a33e4c0`. Any refit of either needs a new gate id.
- **What v7.2 would serve as its total.** v7.1's projected total, with total probability logit slope 0.0: over and
  under split the non-push mass evenly at every line.
- **Population.** Every FBS-involved game from week 0 through the conference championships, not only priced games
  or picks. Each arm's margin, total and home-win probability recorded as that artifact would serve them, with
  `observed_at_utc` before kickoff; the last such record counts. Bowls and playoff games are reported apart.
- **Inputs.** v7.2 preseason inputs must be dated as-published captures taken before week 0; if they are not, the
  read says so and does not speak to as-published accuracy.
- **Read.** Once, after the 2027 conference championships (and after A8's verdict if A8 is kept). Needs at least 600
  games both arms recorded, over at least 12 weeks, and 95% coverage of eligible finals. Before that: counts only.
- **Statistics.** Paired per game, v7.2 minus v5.2; 95% percentile bootstrap resampling weeks, 10,000 draws, seed
  fixed at registration.

## Conditions and verdict

1. Margin MAE: interval wholly below zero.
2. Winner Brier: interval not wholly above zero.
3. Total MAE on games outside A7's membership (the closing spread is read for membership only; a game without one is
   left out of this figure): interval not wholly above zero.
4. FBS-FCS total bias (needs the A7 approval): the interval of |mean bias v7.2| minus |mean bias v5.2| is not wholly
   above zero. Needs at least 100 FBS-FCS games; with fewer, PASS is not available. On 2025-26 (249 games) the
   point biases were -5.31 (v7.1 total, which v7.2 uses) against -1.72, so the model as it stands would fail on point
   values; the interval was not computed.

- **PASS:** every condition in force holds.
- **FAIL:** the margin MAE point difference is not below zero, or the interval in condition 2, 3 or 4 is wholly on
  the failing side.
- **INSUFFICIENT:** the read requirements are not met.
- **NOT ESTABLISHED:** anything else, including fewer than 100 FBS-FCS games while condition 4 is in force.

## Consequences

| Verdict | v5.2 serving at the read | v7.2 already serving (promoted earlier) |
|---|---|---|
| PASS | v7.2 becomes eligible; the operator decides; all three markets | stays, recorded as confirmed |
| FAIL | v5.2 stays | operator rolls all three markets back to v5.2 |
| NOT ESTABLISHED or INSUFFICIENT | v5.2 stays | no automatic change; recorded as unconfirmed, and the operator records keep or roll back |

No second read of 2027 games. A further test needs a new id and new games. If v7.2 is promoted before the read,
v5.2 keeps being recorded for the log.

## Reported, not deciding

Weeks 1-4 and 5+, FBS-FBS and FBS-FCS, margin and total bias (predicted minus actual), winner-correct, log loss;
A7 games only under the A7 approval. The research ridge and any stack are descriptive, and only if their weights and
code are frozen before week 0.

## Power

The 2025 and 2026 week intervals for v7.1 minus v5.2 imply a season margin standard error of about 0.17 to 0.32
points: power about 99% to 63% for the pooled 0.73-point gain and 65% to 25% for 0.4. The pooled figure leans on
FBS-FCS. On 2026 FBS-FBS games alone the gain was 0.21 [-0.25, 0.60], for which power is only about 25% to 10%.
Dropping A7 games lowers it.
