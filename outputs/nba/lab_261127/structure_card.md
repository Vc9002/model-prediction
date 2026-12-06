# NBA lab Stream S: structure card (quick-261127-3kr T3)

Rule `nba-structure-rule-1` sha256 `a46f84a644abbc02fc1797be9b0132330acc608d45195a6b41b44f7c63d53599` (commit `349939c15a8bea38d9a98f52aa1a20183e74bf6b`). K_S = 3, verdict on the one-sided K_S-adjusted bound (alpha 0.05/3); the plain 95% bound is shown beside it. Bootstrap: 4000 draws, clustered by ET date, seed 17. Prices in percent or cents only.

Operator hard rule 2026-11-27: no 2026-27 outcome reaches any number here. Every outcome came through `lab_common.join_outcomes`: 19670 rows joined, seasons [2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026], max ET date 2026-04-12. Current-season outcome joins: 0.

## Verdicts (prior seasons only)

| Test | n | Statistic | Point | Plain 95% CI | K_S-adjusted lower bound | Bar | MDE at this n | One-sided p (normal approx.) | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| S1 ML vs spread coherence | 1155 | fee-netted ROI | -4.8% | [-9.2%, -0.3%] | -9.5% | > 0.0% | 6.8% ROI | 0.98 | **NO-GO** |
| S2 stale line, spread | 4590 | hit rate | 53.3% | [51.8%, 54.7%] | 51.7% | > 52.25% | 2.2% pts | 0.083 | **NO-GO** |
| S2 stale line, total | 7371 | hit rate | 54.4% | [53.3%, 55.5%] | 53.2% | > 52.25% | 1.6% pts | 4.4e-05 | **VALUE-CONFIRMED** |

MDE = (z at 0.05/3 one-sided + z at 80% power) x the date-clustered standard error at the realised n.
The one-sided p is a normal approximation from the point and the clustered SE, added after the run for the synthesis's Holm table; it decides nothing here. The descriptive splits and section 3 carry no test and so no MDE.

Reading: S1 NO-GO (the plain 95% interval lies entirely below zero); S2_spread NO-GO (point 53.3%, but the K_S-adjusted bound is below 52.25%); S2_total VALUE-CONFIRMED: value per lag confirmed on teamrankings history only; the Polymarket premise is untested and this is not an execution GO.

Placebo: the same S2 code path on fabricated random scores (dry run before the pin) gave 50.8% (spread) and 50.1% (total), so the S2 grading has no built-in tilt toward the moved-toward side.

### S1 detail

- Map: isotonic P(home win) on the ESPN book-median close home line, fit on 6401 train games (before 2023-01-05). P(home win) at home line 0.0 = 48.2%, at home favoured by 5.0 = 68.2%.
- Test window 2023-01-05 .. 2026-04-12: 4348 cohort games, 1155 bets (gap of 3 pp or more), sources {'archive': 20, 'espn_book_median': 1135}, skipped {'no_paired_line_or_ml': 1}. Hit rate 65.9%, mean cost 68.0% per $1 payout.
- Descriptive (no verdict): maker reference ROI -1.1%; 0.06 fee sensitivity -4.5%; validation -10.5% (n 476); holdout -0.9% (n 679); buy home -5.8% (n 779); buy away -2.8% (n 376).
- PROXY: the close has no capture time; even a positive S1 would be GO-PROVISIONAL only.

### S2 detail

- Universe: 8289 regular-season games 2016-17 .. 2022-23 with teamrankings movement. A move is the event's first change of 1 pt or more between consecutive movement items whose later item is at least 30 min before tip; the moved-toward side is graded at the PRE-move line, pushes excluded.
- S2_spread: 4663 first moves (median size 1.0 pts), 73 pushes; median 1135 min before tip. Descriptive split: opening jump 53.3% (n 2627), later move 53.3% (n 1963). Per season: 2017 50.4% (n 746), 2018 51.1% (n 751), 2019 56.5% (n 536), 2020 52.3% (n 493), 2021 54.7% (n 552), 2022 54.8% (n 705), 2023 54.1% (n 807).
- S2_total: 7451 first moves (median size 1.0 pts), 80 pushes; median 702 min before tip. Descriptive split: opening jump 53.9% (n 4066), later move 55.0% (n 3305). Per season: 2017 54.3% (n 1177), 2018 52.6% (n 1183), 2019 52.9% (n 1052), 2020 54.3% (n 868), 2021 57.4% (n 901), 2022 54.1% (n 1078), 2023 55.9% (n 1112).
- **Untested premise:** that Polymarket still offers the pre-move price after a book has moved. No prior-season data can test this. The best possible verdict is VALUE-CONFIRMED (value per lag confirmed); it is never an execution GO without a forward synchronized capture.

## Current season (2026-27): outcome-free, current season, descriptive

No verdicts. No score, result, pnl or settled-status field was loaded or filtered on; no outcome join ran. **Price-only descriptives are this task's reading of the operator rule; the orchestrator can veto them.**

Inputs: 101108 pre-start Polymarket US snapshot rows, 300 events, 2026-10-04 .. 2026-11-27; market_quotes.db rows moneyline 3941, spread 51398, total 48080.

### (i) Maker vs taker (per qualifying first-sighting key)

| Model | Keys now (at inventory time / inventory.json) | Taker minus maker, median (p25-p75) | Resting bid trade-through | Median minutes to fill |
|---|---|---|---|---|
| nba-spread-margin-v9 | 167 (167 / 167) | 2.7 c (2.7 c - 2.7 c) | 91 of 167 (54.5%) | 501 min |
| nba-total-margin-v9 | 142 (142 / 142) | 2.7 c (2.7 c - 3.7 c) | 75 of 142 (52.8%) | 384 min |
| nba-total-margin-v9.2 | 36 (36 / 36) | 2.7 c (2.7 c - 2.7 c) | 17 of 36 (47.2%) | 380 min |
| nba-elo-trend-lr-v5 | 107 (107 / 107) | 2.5 c (2.2 c - 2.7 c) | 62 of 107 (57.9%) | 501 min |
| nba-anchor-v10 | 150 (150 / 150) | 2.7 c (2.7 c - 2.7 c) | 77 of 150 (51.3%) | 384 min |

Maker-fee premise: **UNVERIFIED**. portfolio/auto_buyer_ledger.py: 'A post-only resting remainder is a maker fill and is not charged here' (a modelling assumption of the code, not an exchange record). NBA paper rows: 2, with a maker fill: 0. snapshot cadence median about 61 min, so the trade-through count is a lower-resolution estimate; an ask touching the bid also does not prove queue priority.

### (ii) Ladder coherence

| Market | Instants | Tier | Instants with | Pairs | Persisted / gone at the event's next instant |
|---|---|---|---|---|---|
| spread | 951 | adjacent mid violation (all rungs) | 385 | 493 | 31 / 20 |
| spread | 951 | adjacent mid violation (both mids 10-90%) | 10 | 22 | 0 / 2 |
| spread | 951 | crossed: higher-x YES bid above lower-x YES ask (pre-fee) | 3 | 3 | 0 / 0 |
| spread | 951 | executable arbitrage after both taker fees | 0 | 0 | 0 / 0 |
| spread | | crossed edge median (pre-fee) / arbitrage edge median (after fees) | | | 1.00 c / n/a |
| total | 947 | adjacent mid violation (all rungs) | 108 | 158 | 0 / 5 |
| total | 947 | adjacent mid violation (both mids 10-90%) | 46 | 78 | 0 / 5 |
| total | 947 | crossed: higher-x YES bid above lower-x YES ask (pre-fee) | 12 | 16 | 0 / 0 |
| total | 947 | executable arbitrage after both taker fees | 2 | 2 | 0 / 0 |
| total | | crossed edge median (pre-fee) / arbitrage edge median (after fees) | | | 1.00 c / 0.36 c |

ML vs the spread ladder's implied ML (S1 map at the ladder median): 777 instants; |gap| median 1.7 c, p90 3.8 c; gap of 3 pp or more at 161 instants; gap above the cost to take at 339.

### (iii) Polymarket lag vs DraftKings (2026-11-21 .. 25)

DraftKings events 35, matched to Polymarket 35; 1719 pre-tip DK rows.

| Market | DK moves checked | Not reflected at next PM observation | Median PM delay | Stale gap median (net of fee) | Net-of-fee positive | Median persistence | No-move base rate |
|---|---|---|---|---|---|---|---|
| spread | 81 | 38 (46.9%) | 38 min | 0.7 c (-1.0 c) | 6 | 85 min | 917 of 3072 (29.8%) |
| total | 96 | 27 (28.1%) | 30 min | 1.0 c (-0.7 c) | 6 | 84 min | 927 of 3034 (30.6%) |
| moneyline | 14 | 4 (28.6%) | 23 min | 1.9 c (0.1 c) | 2 | 86 min | 900 of 3072 (29.3%) |

### Polymarket US vs intl (moneyline)

91 events, 461 US instants with an intl price within 15 min: US mid minus intl median 0.0 c, |gap| median 0.0 c, p90 1.0 c; a side takeable against the intl price after the fee at 3 instants. Intl moves of 3 pp or more between US instants: 11, US ask still below the moved intl price at 3. moneyline only; intl price = last traded/marked history point, not a two-sided book.

## Capture-job designs (proposals only, nothing built or scheduled)

**Synchronized 5-min pre-tip DraftKings + Polymarket ladder capture (makes S2 actionable).** Data held: DraftKings via the ESPN scoreboard capture (5 dates, 2026-11-21..25, about 10-min cadence) and Polymarket US snapshots (median gap 61 min), never on a shared clock. PIT: both are live captures with observed_at_utc, so a joint capture is point-in-time by construction. Cadence: every 5 min from T-6 h to tip, one pass that reads both sources inside the same 30 s window and stamps one capture_id. Storage: runtime odds/nba/<date>/sync_ladder.jsonl (one row per contract per pass, prices as probabilities). Cost/terms: Polymarket US gateway is the existing authenticated client (no new cost); ESPN (Disney) terms forbid automated extraction per SOURCE_REGISTER.md, so a licensed odds feed (The Odds API, terms/pricing UNVERIFIED in the register beyond its public pricing page) is the compliant source. Proposal only.

**Pregame referee-assignment capture with fetched_at.** Data held: officials' names per game from ESPN summaries (post-game, PIT_UNVERIFIED). The register read official.nba.com stating assignments post at about 9:00 am ET on game day. Cadence: one GET per game day at 10:00 am ET plus a 4:00 pm ET re-check, storing fetched_at_utc and the page sha256. Storage: runtime referees/nba/<date>.json. Cost: free page; NBA.com terms per the register (automated use UNVERIFIED), so operator sign-off first. Proposal only.

**Paper resting-order cohort (maker fills).** Data held: none; every NBA paper row is an immediate fill and the maker-fee premise is UNVERIFIED. Design: for each first-sighting key the buyer would take, also post a PAPER post-only bid at the first-sighting bid, cancelled at event_start_utc; a fill is recorded only when a later snapshot shows the side's ask at or below the bid (the trade-through rule here), with the time and the queue caveat. Storage: runtime paper_auto_buyer/resting_cohort.jsonl. Cost: none (paper). Needs a faster snapshot cadence (5-10 min) to be informative. A real maker-fee check needs one operator-approved live post-only order. Proposal only.

**Official injury-report capture.** Data held: the runtime already holds injury_reports/nba/ for 7 current-only dates (2026-11-21..27) and the research tree holds monthly official-report files from 2021-22. Cadence: every official release (about every 30-60 min on game days, plus the T-60 min pass), storing the PDF sha256, release time and fetched_at_utc so the T-60 min availability feature is point-in-time. Storage: runtime injury_reports/nba/<date>/. Cost: free public PDFs; terms per the register. Proposal only.

**Pre-tip book-close capture (replaces the uncaptured close).** Data held: archive and ESPN closes have no capture time, so every close-based number here is a PROXY. Design: one capture at T-5 min and one at tip for every NBA game (spread, total, ML, devigged), from a licensed feed, stamped observed_at_utc. Storage: runtime odds/nba/<date>/close_capture.jsonl. Cost/terms: UNVERIFIED (licensed feed); ESPN extraction is not compliant per the register. Proposal only.

## Caveats

- The close (archive and ESPN book median) has no capture time: S1 is a proxy test.
- teamrankings movement items are irregular; a pre-move line was available at the book that posted it, not necessarily anywhere a bet could be placed.
- The S1 test window overlaps windows read before by other work (see the plan's prior reads); the result is unscored for this rule, not unread.
