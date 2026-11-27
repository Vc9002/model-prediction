# NCAAB Polymarket ask vs empirical ESPN fair price (quick-261127-2zu T3)

Rule `ncaab-pm-gap-rule-1`, sha256 `b7946dc8243bd1acd7fc4ae47178d08d479151eb45f53f453f1d51b7963bb1b5`, committed before any outcome join. Generated 2026-11-27T08:17:30+00:00.

## Seal note

- OUTCOME_JOIN_2027 = **no**. Operator rule (2026-11-27): no test reads, joins, prints or scores any 2026-27 result. espn_extend.py and pm_gap.py read no 2026-27 score, margin, total, settled status or grade from the ledger, the ESPN archive or anywhere else, and never filter or split 2026-27 rows by settlement. (maker_premise parses each auto-buyer row and keeps only fee and fill fields; nothing else is retained or printed.)
- Outcomes used: season years 2019-2025 (fair-map fit) and 2026 (out-of-sample calibration) only.
- Realised ROI: **not run: operator rule, no tests on settled 2026-27 games**. GO is unreachable; the best reachable verdict is PROMISING-UNDERPOWERED.
- Decision line: the ESPN OPENING line is assumed known at every Polymarket quote time. **UNVERIFIED** (no timestamp exists). The close is a benchmark only.

## Verdicts (K_A = 6, one-sided Bonferroni alpha 0.05/6, day-clustered bootstrap 4000, seed 17)

| Market | Verdict | t=0c rule | t=2c rule | Reason |
|---|---|---|---|---|
| spread | **NO-GO** | NO-GO | NO-GO | CLV point estimate net of fee at or below 0 for every rule |
| total | **NO-GO** | NO-GO | NO-GO | CLV point estimate net of fee at or below 0 for every rule |
| moneyline | **NO-GO** | NO-GO | NO-GO | CLV point estimate net of fee at or below 0 for every rule |

| Rule | Trades | Days | Mean ask | Mean gap vs open-fair | Mean CLV vs close-fair | Bonferroni LB | Plain 95% CI | p (one-sided) | MDE hit-rate | Realised ROI |
|---|---|---|---|---|---|---|---|---|---|---|
| spread t=0c | 480 | 23 | 47.2% | +4.02c | -2.21c | -2.62c | -2.54c to -1.88c | 1.000 | 7.4 pts | not run: operator rule, no tests on settled 2026-27 games |
| spread t=2c | 289 | 23 | 46.7% | +6.14c | -2.27c | -2.81c | -2.71c to -1.81c | 1.000 | 9.5 pts | not run: operator rule, no tests on settled 2026-27 games |
| total t=0c | 472 | 22 | 46.6% | +3.92c | -2.14c | -2.56c | -2.48c to -1.79c | 1.000 | 7.4 pts | not run: operator rule, no tests on settled 2026-27 games |
| total t=2c | 322 | 22 | 45.9% | +5.28c | -2.05c | -2.55c | -2.46c to -1.64c | 1.000 | 9.0 pts | not run: operator rule, no tests on settled 2026-27 games |
| moneyline t=0c | 331 | 22 | 60.3% | +3.87c | -1.43c | -2.01c | -1.90c to -1.02c | 1.000 | 8.7 pts | not run: operator rule, no tests on settled 2026-27 games |
| moneyline t=2c | 132 | 21 | 53.8% | +8.43c | -2.29c | -3.38c | -3.11c to -1.43c | 1.000 | 14.0 pts | not run: operator rule, no tests on settled 2026-27 games |

### Descriptive segments (t=0c trades; no verdict)

- spread: tier: high-major n=67 -2.12c, low-major n=274 -2.19c, mixed n=139 -2.30c; width: <=2c n=376 -2.19c, >2c n=104 -2.30c; abs_offset_points: 0.0 n=93 -1.62c, 1.0 n=157 -1.98c, 2.0 n=122 -2.58c, 3.0 n=108 -2.65c
- total: tier: high-major n=63 -1.74c, low-major n=277 -2.11c, mixed n=132 -2.39c; width: <=2c n=339 -2.21c, >2c n=133 -1.96c; abs_offset_points: 0.0 n=63 -0.94c, 1.0 n=122 -2.04c, 2.0 n=168 -2.11c, 3.0 n=119 -2.92c
- moneyline: tier: high-major n=48 -3.30c, low-major n=214 -1.32c, mixed n=69 -0.49c; width: <=2c n=317 -1.35c, >2c n=14 -3.32c

### Shared-error check (CLV by offset vs 2026 calibration error at the same offset)

| Market | abs offset (pts) | t=0 trades | Mean CLV | 2026 calibration n at this abs offset | 2026 ECE |
|---|---|---|---|---|---|
| spread | 0.0 | 93 | -1.62c | 5677 | 0.84% |
| spread | 1.0 | 157 | -1.98c | 11354 | 0.79% |
| spread | 2.0 | 122 | -2.58c | 11354 | 0.48% |
| spread | 3.0 | 108 | -2.65c | 11354 | 1.03% |
| total | 0.0 | 63 | -0.94c | 5659 | 0.84% |
| total | 1.0 | 122 | -2.04c | 11318 | 0.74% |
| total | 2.0 | 168 | -2.11c | 11318 | 0.45% |
| total | 3.0 | 119 | -2.92c | 11318 | 0.27% |

Selecting sides on fair minus ask also selects on fair-map error, and open-fair and close-fair share the map. Positive CLV that sits only on off-line rungs whose calibration error is of similar size is not evidence of a price gap. The calibration pools +d and -d rungs, so its mean error nets out by symmetry; the ECE is the comparable size. CLV is negative at every offset here, so the check is moot for the verdict.

## Fair-map calibration (out of sample, season year 2026 = 2025-26)

Joined events with a rule-1 line record and final scores, by season year (2019-2025 fit the map, 2026 is the test season only): {2019: 6049, 2020: 5767, 2022: 5976, 2023: 6228, 2024: 6243, 2025: 6292, 2026: 6300}. Spread bucket n: {'0': 10314, '1': 12253, '2': 6763, '3': 4493}; total bucket n: {'0': 10490, '1': 11918, '2': 11468}.

| Map | Market | Band (abs offset) | n | Mean pred | Mean realised | Brier | Brier (normal comparator) | ECE |
|---|---|---|---|---|---|---|---|---|
| primary 2019-2025 | spread | 0 | 5677 | 50.02% | 49.18% | 0.2500 | 0.2501 | 0.84% |
| primary 2019-2025 | spread | 1-2 | 22708 | 50.01% | 49.37% | 0.2469 | 0.2470 | 0.64% |
| primary 2019-2025 | spread | 3-4 | 22708 | 50.04% | 49.77% | 0.2350 | 0.2352 | 0.65% |
| primary 2019-2025 | spread | 6 | 11354 | 49.86% | 49.37% | 0.2080 | 0.2081 | 0.55% |
| primary 2019-2025 | spread | pooled | 62447 | 49.99% | 49.50% | 0.2358 | 0.2359 | 0.50% |
| primary 2019-2025 | total | 0 | 5659 | 50.03% | 49.20% | 0.2501 | 0.2505 | 0.84% |
| primary 2019-2025 | total | 1-2 | 22636 | 50.08% | 49.49% | 0.2487 | 0.2490 | 0.59% |
| primary 2019-2025 | total | 3-4 | 22636 | 50.04% | 49.75% | 0.2433 | 0.2435 | 0.29% |
| primary 2019-2025 | total | 6 | 11318 | 50.21% | 49.90% | 0.2307 | 0.2309 | 0.31% |
| primary 2019-2025 | total | pooled | 62249 | 50.09% | 49.63% | 0.2436 | 0.2439 | 0.46% |
| primary 2019-2025 | moneyline (home win) | all | 5744 | 64.12% | 63.67% | 0.1741 | n/a | 1.79% |
| sensitivity 2023-2025 | spread | 0 | 5677 | 50.49% | 49.18% | 0.2501 | 0.2502 | 1.31% |
| sensitivity 2023-2025 | spread | 1-2 | 22708 | 50.44% | 49.37% | 0.2470 | 0.2471 | 1.06% |
| sensitivity 2023-2025 | spread | 3-4 | 22708 | 50.29% | 49.77% | 0.2350 | 0.2352 | 0.89% |
| sensitivity 2023-2025 | spread | 6 | 11354 | 50.01% | 49.37% | 0.2080 | 0.2081 | 0.68% |
| sensitivity 2023-2025 | spread | pooled | 62447 | 50.31% | 49.50% | 0.2358 | 0.2360 | 0.81% |
| sensitivity 2023-2025 | total | 0 | 5659 | 50.87% | 49.20% | 0.2503 | 0.2509 | 1.68% |
| sensitivity 2023-2025 | total | 1-2 | 22636 | 50.87% | 49.49% | 0.2489 | 0.2494 | 1.38% |
| sensitivity 2023-2025 | total | 3-4 | 22636 | 50.84% | 49.75% | 0.2434 | 0.2438 | 1.09% |
| sensitivity 2023-2025 | total | 6 | 11318 | 51.13% | 49.90% | 0.2309 | 0.2312 | 1.22% |
| sensitivity 2023-2025 | total | pooled | 62249 | 50.91% | 49.63% | 0.2438 | 0.2442 | 1.27% |
| sensitivity 2023-2025 | moneyline (home win) | all | 5744 | 64.30% | 63.67% | 0.1741 | n/a | 1.97% |

## Gap distribution (every matched near-line contract side, first tight pre-start quote)

| Market | Sides | Gap vs open-fair p5 / p25 / p50 / p75 / p95 | Mean gap | CLV vs close-fair p50 | Mean CLV | Whole-number-line sides |
|---|---|---|---|---|---|---|
| spread | 4680 | -10.7 / -5.8 / -3.1 / -0.3 / +5.2c | -3.02c | -2.86c | -3.02c | 0 |
| total | 5370 | -11.3 / -6.3 / -3.2 / -0.0 / +5.2c | -3.11c | -3.03c | -3.11c | 0 |
| moneyline | 1304 | -8.4 / -4.0 / -1.5 / +0.1 / +3.8c | -1.91c | -1.40c | -1.91c | 0 |

Both sides of every contract are in this table, and the two sides' fair values sum to one, so the mean gap and the mean CLV over all sides do not depend on the fair map at all: each equals minus half the bid-ask width minus the average fee. The rule rows above, one selected side per event and market, are what is tested.

Sensitivity (fair map fit on main-archive 2023-2025 only, descriptive): spread t0 n=465 -2.18c NO-GO, t2 n=285 -2.31c NO-GO; total t0 n=497 -2.00c NO-GO, t2 n=345 -2.00c NO-GO; moneyline t0 n=343 -1.21c NO-GO, t2 n=136 -2.08c NO-GO.

## Matching and first-sighting keys

- Snapshots: {'rows': 214344, 'drop_provider_or_timestamp': 2245, 'pre_start_rows': 212099, 'contracts': 33189, 'events': 954}.
- Event matching (TeamCrosswalk, start within 36 h): {'crosswalk_unresolved': 180, 'matched': 732, 'no_espn_event_within_36h': 42}.
- Contract filter: {'event_unmatched': 4778, 'no_tight_quote': 6846, 'near_line_total': 2685, 'near_line_moneyline': 652, 'near_line_spread': 2340, 'not_near_line': 15575, 'team_unresolved': 279, 'no_espn_open': 34}.
- ESPN 2026-27 extension (outcome-free, rule-1 unchanged): {'records': 1451, 'spread_close': 1134, 'total_close': 1134, 'spread_open': 1134, 'total_open': 1134}.
- Orientation check: the spread rung nearest a 50c mid agrees in sign with the ESPN open line on 528 of 544 events (97.1%); moneyline long mid vs the ESPN de-vigged decimal probability: n=646, mean abs diff 2.20%, share over 25 pts 0.000.

| Model | BBO first-sighting keys (ungraded denominator) | Matched ESPN event | With ESPN close line | With ESPN open line | Key gap vs open-fair p50 | Key CLV vs close-fair (mean, n, Bonferroni LB) |
|---|---|---|---|---|---|---|
| ncaab-spread-v7, pinned | 269 | 222 | 155 | 155 | -3.34c | -2.90c, n=155, LB -3.35c |
| ncaab-total-v6, pinned | 221 | 197 | 150 | 150 | -1.02c | -2.92c, n=150, LB -3.62c |
| ncaab-moneyline-v7m, pinned | 116 | 109 | 65 | 65 | -1.02c | -1.54c, n=65, LB -2.97c |
| ncaab-spread-v7, re-oriented (descriptive) | 269 | 222 | 220 | 222 | -2.99c | -3.41c, n=220, LB -3.73c |
| ncaab-total-v6, re-oriented (descriptive) | 221 | 197 | 193 | 196 | -1.06c | -2.89c, n=193, LB -3.56c |
| ncaab-moneyline-v7m, re-oriented (descriptive) | 116 | 109 | 108 | 109 | -0.35c | -1.76c, n=108, LB -2.38c |

The pinned pass excludes a key whose ledger home team is not ESPN's home team. Keys with the ledger's home and away exactly reversed against ESPN, and how many of those are ESPN neutral-site games, per model: {'ncaab-spread-v7': (67, 67), 'ncaab-total-v6': (46, 46), 'ncaab-moneyline-v7m': (44, 44)} (outcome-free check; at a neutral site the home designation is arbitrary). The re-oriented rows map those keys by team identity instead; that pass is post-hoc and descriptive.

Keys are counted over every BBO first sighting regardless of settlement (no settled status is read), so they differ from the graded counts of the 261126-uwm T4 report. Keys dated after the last fetched ESPN date (2026-11-26) have no ESPN event yet. Key CLV is descriptive and carries no verdict.

## Execution and coherence appendix (descriptive, no verdict tests)

**(i) Maker-fee premise: UNVERIFIED.** auto_buyer_ledger.py: 'A post-only resting remainder is a maker fill and is not charged here'. NCAAB auto-buyer rows 24, fallback rows 1, filled resting remainders with an exchange position cost 0. Fallback rows (fee and fill fields only): [{'fallback_resting_shares': 0.27, 'fallback_filled_shares': None, 'fee_usd': None, 'primary_fee_usd': None, 'fee_source': None, 'fallback_reconciled': True, 'order_state': 'ORDER_STATE_PARTIALLY_FILLED'}].

**(ii) Resting-bid fill feasibility: UNRESOLVABLE AT THIS CADENCE** (pre-registered: UNRESOLVABLE when the median inter-observation gap is over 30 min). Snapshot cadence: {'contracts': 29013, 'median_gap_min_pooled': 118.92154194999999, 'median_of_contract_median_gap_min': 134.94201110833333, 'p90_gap_min': 323.39817123333336}. market_quotes.db dense days 2026-11-15..18: {'available': True, 'rows': 274176, 'series': 9171, 'median_gap_min_pooled': 149.85968981666667, 'median_of_series_median_gap_min': 164.846340825, 'note': 'market_quotes rows carry no event start, so these gaps include post-start rows if any'}.

| Population | n | Filled (trade-through) | Fill rate | Mean fill CLV vs last pre-start mid (maker, no fee) | Mean taker CLV vs last mid, same filled keys | Mean taker CLV vs last mid, all |
|---|---|---|---|---|---|---|
| first-sighting keys, all models | 369 | 134 | 36.3% | -1.36c | -5.43c | -3.03c |
| first-sighting keys, ncaab-spread-v7 | 154 | 59 | 38.3% | -1.05c | -5.44c | -2.93c |
| first-sighting keys, ncaab-total-v6 | 150 | 45 | 30.0% | -2.16c | -6.55c | -3.41c |
| first-sighting keys, ncaab-moneyline-v7m | 65 | 30 | 46.2% | -0.77c | -3.72c | -2.36c |
| near-line t=0c trades | 1283 | 277 | 21.6% | -1.79c | -5.10c | -2.31c |

At this cadence a trade-through is seen only when a later snapshot happens to land on it, so the fill rate is a lower bound on true fills and fill CLV is not resolvable; the next step is the design (not the build) of a paper resting-order cohort (below).

**(iii) Ladder coherence** over 13259 pre-start snapshot instants of matched events: spread instants 3528, monotonicity violations 2988 (over 2c: 1561); total instants 3595, violations 2345 (over 2c: 1217); moneyline with a -1.5/+1.5 spread rung 2819, outside the spread bounds 132. Executable arbitrage (both asks plus both taker fees under 100c): 0 instants, 0 pairs (spread 0, total 0, ML vs -1.5 0, ML vs +1.5 0); persisting to the event's next instant 0 of 0 (n/a). Depth is null on most rows, so executable size is unknown.

Most mid violations come from far ladder rungs quoted one-sided (a 1c bid against a 99c ask has a meaningless 50c mid). Restricted to pairs where both legs are at most 5c wide: spread instants with such a pair 3078, violating 499 (over 2c: 5); total 3108, violating 125 (over 2c: 2). Crossed books before fees (a dominated leg's bid above the dominating leg's ask): spread 2 instants, total 0. The tight-pair and crossed counts were added after the pinned mid count was seen; they are descriptive.

## (iv) Capture-job designs for candidates without point-in-time history (designs only, nothing built)

- **Line-move lag.** Held: rule-1 ESPN open and close medians with no quote timestamp; one 2026-27 probe of the core odds movement endpoint returned 0 items (planning note). Point in time: none: no timestamped external line exists in the repo. Design: a paced single-worker job every 10 min from 18 h before tip to tip that fetches ESPN current odds per scheduled event and stores the line with fetched_at_utc (append-only, outcome-free), joined to Polymarket snapshots through the crosswalk; a paid feed (The Odds API or similar) is an alternative whose terms and cost are UNVERIFIED.
- **Late news and lineups.** Held: post-game player boxes only (starter flags, minutes). Point in time: not point in time: boxes are published after the game. Design: capture ESPN game-summary injury and roster blocks with fetched_at_utc at T-6 h, T-2 h and T-30 min, and score Polymarket ladder moves in the following window.
- **Referees.** Held: ESPN summary officials, available post-game only. Point in time: not point in time. Design: a pre-tip capture of officials where a source lists them before tip; otherwise DATA-GAP.
- **Public betting splits.** Held: nothing held. Point in time: none. Design: a licensed splits feed captured with fetched_at_utc; source, terms and cost UNVERIFIED.
- **Live in-play.** Held: pre-start snapshots only (this rule drops every post-start row). Point in time: none in-play. Design: a separate in-play snapshot job at about 30 s cadence for a pilot slate, kept out of every pre-game statistic.
- **Polymarket resolution rules.** Held: the fee comment in auto_buyer_ledger.py only. Probe: one GET of https://docs.polymarket.us/fees returned HTTP 200 (328008 chars), keyword counts {'overtime': 0, 'postpone': 0, 'void': 8, 'cancel': 12, 'taker': 211, 'maker': 116, 'fee': 353, 'rebate': 161}; the page banner reads "Polymarket US** · 70% API taker rebate through Dec 31 · [Lea..." and the page lists maker and taker rebate tiers, so the modeled 0.07 x p x (1 - p) taker fee may overstate the net cost of API orders (applicability UNVERIFIED). Overtime, postponement and void handling stay UNVERIFIED unless quoted in the probe snippets in pm_gap_card.json. Design: one rules-page snapshot per season stored with its fetch time, plus the market's resolution-source field captured with every snapshot.
- **Paper resting-order cohort.** Held: the 15-min auto-buyer cycle and one live fallback row. Design: for each first-sighting key post a paper bid at the best bid, poll that market's book every 60 s until tip, mark filled on the first trade at or through the bid, cancel at start, and record fill time, fill price and the last pre-start mid; nothing is submitted to the exchange.

## Caveats

- About 25 Eastern game dates of 2026-27: the day-clustered bootstrap has few clusters, so intervals are wide.
- 2019-2024 rule-1 medians include projection providers (1m8 caveat 0); the sensitivity map is reported beside the primary.
- Whole-number lines: ties at the threshold count one half (push split evenly); Polymarket's push handling is UNVERIFIED.
- ESPN close lines count only when the event start was at least 4 h before the odds fetch; later events are excluded from CLV.
- The fair map was calibrated at 2026 CLOSE lines only; how well the same map prices off the OPENING line (open-fair, the decision input) is untested.
- Prices are shown in cents or percent only.
