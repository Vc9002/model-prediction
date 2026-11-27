# NCAAF maker vs taker: resting orders vs taking the ask, simulated on archived quotes (investigation D)

Written 2026-11-27 for quick-261127-inv-ncaaf-maker. **Simulation only.** No order was placed. No authenticated
Polymarket call was made, and no ledger, buyer-state, config, calibrator or src file was written. Prices are in
percent or cents.

- Addendum: `scripts/ncaaf_research/inv_maker_261127/rule_maker_261127.json`, sha256
  `9da20fb1ffe79dec7af2b6239b751b07dff8f1f2b9a429bb82b38141487b4ec9`.
- The addendum was committed in `9c6d8eca` before any outcome join, together with the frozen per-key fill flags
  (`key_fills.jsonl`), the fill model and the outcome-free coverage and MDE.
- There was one logged read (`outputs/ncaaf/inv_maker_261127/read_log.jsonl`, 2026-11-27T23:19:10Z). The machine
  output is `outputs/ncaaf/inv_maker_261127/result.json`.

## Result table (settled 2026 games; primary rule: join the best bid at first sighting, cancel at kickoff, fill level V)

Each bet is 1 unit. Taker = buy the first-sighting ask plus the taker fee. Maker = the resting bid fills at the
bid with a maker fee of 0. Hybrid = rest at the bid; if the order is still unfilled at kickoff, take the last
observed pre-start ask plus the fee.

Fee premises:
- **P0** = 0.07 x p x (1 - p): the fee this repo models, and the period-correct premise for this cohort.
- **P1** = the API's 0.0695 with the 70% rebate, which is 0.02085 x p x (1 - p) net. It applies from 2026-11-21
  to 2026-12-31, so it is a forward-looking counterfactual for these games.

| Set, market | Graded keys | Fill % L / V / U | Hit %: taker all / V-filled / V-unfilled | Taker ROI % P0 / P1 | Maker ROI % on V fills [95% CI, game] | Hybrid minus taker, units per 100 keys, P0 [CI] / P1 [CI] (DESCRIPTIVE) | Break-even adverse selection A*, pts, P0 / P1 (b) | Adverse price drift on V fills, c (c) | Hybrid break-even fill rate f*, P0 / P1 (d) |
|---|---|---|---|---|---|---|---|---|---|
| **served v5/v5.2, spread** | 107 | 33.6 / 35.5 / 45.8 | 56.1 / 57.9 / 55.1 | +8.0 / +10.6 | +16.4 [-15.0, +46.3] | +1.02 [+0.17, +1.89] / +0.03 [-0.62, +0.61] | 2.5 / 1.2 | 1.3 | 28% / 45% |
| **V6 candidate (v7.1 + V6), spread** | 17 | 17.6 / 17.6 / 41.2 | 47.1 / 66.7 / 42.9 | -4.0 / -1.6 | +41.1 (3 fills) | +0.62 [-1.02, +2.34] / -0.01 [-1.21, +1.05] | 2.1 / 1.0 | 1.5 (3 fills) | 32% / 51% |
| **control (all keys), spread** | 95 | 25.3 / 25.3 / 61.1 | 47.4 / 62.5 / 42.3 | -9.2 / -7.0 | +23.5 [-17.1, +58.8] | +0.69 [-0.17, +1.50] / -0.05 [-0.72, +0.51] | 2.0 / 1.0 | 1.5 | 22% / 38% |
| served v5/v5.2, total | 108 | 24.1 / 25.9 / 39.8 | 47.2 / 39.3 / 50.0 | -9.3 / -7.2 | -20.0 [-56.4, +17.1] | +0.61 [-0.09, +1.33] / +0.11 [-0.41, +0.60] | 2.5 / 1.4 | 1.7 | 18% / 29% |
| control (all keys), total | 90 | 23.3 / 25.6 / 63.3 | 37.8 / 30.4 / 40.3 | -27.8 / -26.0 | -37.5 [-73.2, -1.1] | +0.36 [-0.39, +1.13] / -0.04 [-0.64, +0.51] | 2.0 / 1.2 | 1.9 | 14% / 23% |
| V6 candidate, total | 8 | 12.5 / 12.5 / 50.0 | 12.5 / 0.0 / 14.3 | -75.4 / -74.8 | 1 fill | 0.00 / 0.00 | n/a (1 fill) | n/a | n/a |
| served v5/v5.2, moneyline | 99 | 35.4 / 35.4 / 40.4 | 71.7 / 77.1 / 68.8 | +2.5 / +4.0 | +21.2 [-5.0, +45.1] | +0.70 [-0.04, +1.44] / -0.05 [-0.61, +0.44] | 2.0 / 1.0 | 1.6 | 32% / 49% |
| control (all keys), moneyline | 101 | 23.8 / 23.8 / 53.5 | 59.4 / 58.3 / 59.7 | -11.1 / -9.6 | -0.6 [-36.5, +35.6] | +0.44 [-0.17, +1.08] / -0.04 [-0.51, +0.38] | 1.8 / 0.9 | 1.3 | 20% / 36% |
| V6 candidate, moneyline | 49 | 18.4 / 18.4 / 51.0 | 57.1 / 44.4 / 60.0 | -9.8 / -8.1 | -20.1 (9 fills) | -0.17 [-1.16, +0.86] / -0.51 [-1.40, +0.25] | 1.8 / 0.9 | 1.9 | 27% / 45% |

Notes on the last three columns. They were computed after the read from the frozen, outcome-free
`key_fills.jsonl` prices, plus the taker-all hit rate already in `result.json`; no second outcome read was made.
They cover every key of the cell, including the 45 ungraded keys, because prices need no outcome.
- (b) **A\*** = h x (1 - b / (ask + fee)), with b and ask + fee averaged over the same V-filled keys. It is the
  adverse selection at which a maker fill's ROI equals a taker bet's ROI.
  - `result.json` holds the pinned version, `break_even_adverse_selection_pts`. That version averaged ask + fee over
    all keys of the cell and is SUPERSEDED: the price mix between filled and all keys inflated the moneyline cells
    to 4 to 5 points and deflated control spreads to 0.3.
  - The corrected value is about 2 points under P0 and about 1 point under P1 in every market. This is the saved
    spread plus fee, converted to hit rate.
- (c) **Drift** = mean (last pre-start mid minus placement mid) on all keys, minus the same mean on V-filled keys.
  It is the price move against a filled resting order, relative to an average key.
- (d) **f\*** = d / (s + d), where s is the price saved per filled key (ask + fee minus the bid) and d is the mean
  rise in ask + fee from placement to the last pre-start quote on unfilled keys. The hybrid beats the taker per key
  when the fill rate exceeds f\*.
  - Adverse selection does not enter. Both arms hold every key, so on a filled key the hybrid can only gain
    (won x (1/b - 1/(ask + fee))).

**Confirmatory family (K = 3, spreads).** The test is maker per-bet ROI on V fills minus taker ROI on all keys,
under P0, one-sided, with Holm correction.

| Member | V fills | Difference (pts) | 95% CI | p (raw) | p (Holm) | Verdict |
|---|---|---|---|---|---|---|
| served v5/v5.2, spread | 38 | +8.3 | [-17.8, +33.6] | 0.260 | 0.424 | **NOT-CONFIRMED** |
| V6 candidate, spread | 3 | +45.2 | [-85.1, +143.2] | 0.212 | 0.424 | **INSUFFICIENT-N** |
| control, spread | 24 | +32.7 | [-2.9, +67.3] | 0.036 | 0.108 | **INSUFFICIENT-N** |

The shuffled-outcome check passed: the adverse-selection test passed in 2.0% to 6.0% of 200 shuffles, against a
stop threshold of 10%. Deviation from the addendum wording: the addendum says the test compares "hit filled vs
taker all", with shuffles within market. The code compares hit(filled) against hit(unfilled) with a
two-proportion test, shuffled within each (group, market) cell. That is the cleaner null; the deviation is
disclosed here.

## What this says

1. **The per-bet ROI difference is outcome noise.** The pre-registered outcome-free MDE is 26 to 33 points on the
   hit-rate difference and 42 to 57 points on filled-bet ROI. No cell can detect a 2-point adverse selection.
   - The hit rate on filled minus all keys swings from -15 points (control spreads: fills won 62.5% vs 47.4% for
     all keys) to +14 points (control totals) with no pattern. Read it as noise, in both directions.
2. **The paired hybrid comparison (DESCRIPTIVE, one of 27 or more uncorrected cells) shows the fee premise decides
   the answer.**
   - The hybrid and the taker bet the same key with the same outcome; only the price differs. Most of the outcome
     noise cancels.
   - **Under P0 (0.07)**: about +0.4 to +1.0 units per 100 keys at level V, and +1.4 to +2.1 at U. At V it is
     positive in 7 of 9 cells (V6 moneyline -0.17, V6 total 0). The served-spread interval excludes 0 at V but
     not at L.
   - **Under P1 (rebated API fee)**: about 0 everywhere (-0.5 to +0.1 per 100 keys at V).
   - The mechanism is fill rate x price saved, minus the non-fill rate x the higher later ask paid on unfilled keys.
     - First-sighting books are tight: the mean width is 0.53c on spreads and moneylines and 1.03c on totals.
     - So a fill saves about 2.3c under P0 but only about 1.0c under P1 (half the spread plus the fee).
     - The ask on unfilled keys rises 0.5 to 0.9c by the last pre-start quote. Unfilled keys are the ones the
       market moved away from.
     - Hence the hybrid break-even fill rate f\*: 14 to 32% under P0, which observed V fill rates (18 to 36%) mostly
       clear, but 23 to 51% under P1, which they mostly do not.
3. **The outcome-free mark-out says a maker fill is adversely selected by about 1.3 to 1.9c.**
   - On V-filled keys the mid moved 1.2 to 2.0c against the order, by the last pre-start quote. On all keys it
     moved +0.1 to +0.2c.
   - In hit-rate terms that is about 1.3 to 1.9 points.
   - Under P1 that clearly exceeds A\* (0.9 to 1.4): **a maker fill is worth less than a taker bet.**
   - Under P0 it sits just under A\* (1.8 to 2.5): **a thin margin for the maker.**
   - Caveat: at a 5.5 h cadence an observed cross is a move that persisted. The drift overstates adverse selection
     for transient fills. The sign and size are suggestive, not measured fills.
4. **Maker-only (never take) loses volume.** It fills only 13 to 36% of keys at V, so its units per key sit at a
   fraction of the taker's.
   - It "beats" the taker per key only where the taker loses money, and that is trivial.
   - On the one set with positive taker ROI (served spreads, +8.0%), maker-only made 5.8 units per 100 keys against
     the taker's 8.0.
5. **Resting deeper rarely fills.** Fill at V on served spread keys falls with distance under the ask:
   - at the bid 37%, ask minus 1c 22%, ask minus 2c 9%, ask minus 3c 7%, ask minus 5c 3%;
   - "fair minus 1c" (the Polymarket mid minus 1c) 15%.
   - So phase-1's 49% maker break-even (fair minus 1c) fills about one key in seven at this cadence.

**Recommendation.** Do not switch NCAAF execution to maker for ROI. Under the fee this account sees through
2026-12-31 (if P1 applies), resting at the bid is worth about 0 against taking.
- Under the 0.07 / 0.0695 no-rebate premise, a rest-then-take hybrid is worth about +1 unit per 100 keys. That is
  small and descriptive, and it rests on fill premises this archive cannot verify.
- Execution does not fix NCAAF's problem: the models' picks have no edge on the close (phase 1, forward reads).
- The one piece of evidence worth buying is fill rate and fill mark-out from live resting orders (proposal at the
  end).

## Step 1: the fee premise from public documentation

Sources:
- Fetched 2026-11-27T22:43:06Z to 22:46:51Z by unauthenticated GET with a generic User-Agent, at least 1 s apart.
  Cached, gitignored, under `data/research/ncaaf_inv_261127/polymarket_docs/`.
- Extracted with sha256 in `outputs/ncaaf/inv_maker_261127/fee_premises.json`. All 14 quotes below were found
  verbatim (whitespace-normalised).
- Terms flag: this is automated extraction of public documentation pages.

| Page | sha256 (cached copy) |
|---|---|
| https://docs.polymarket.us/fees.md | `2bfa973b9d6b2896abc181f25fe6935d3a160f0b38e7fcc573dc2cff0ecf5438` |
| https://docs.polymarket.us/fees | `352fb6108a0c7bfe3cf75921c345608f3ae0a366508a4c300a651ca9135e2fe8` |
| https://docs.polymarket.us/getting-started/quickstart.md | `85965e33a6d55fc60bd38a4c1fd62641906641aa07b3e9a0d988b0c62db1de80` |
| https://docs.polymarket.us/learn/trading/basics/order-types.md | `05d4e17c6ce2f29a6cbf61066f258bbd36ba66e4e50e046f1f13ed7991936bb4` |
| https://docs.polymarket.us/concepts/orders.md | `5b14ddc46f49241d2aee6c5e4fec14f8b7c26ebcf5449970706754c841008bad` |
| https://docs.polymarket.us/incentives/liquidity.md | `0b240e5379d281931267a4201b5751a8cac9814e65cb6f0f2aaca9d52953a6b1` |
| https://docs.polymarket.us/llms.txt | `052457dcf08357dbc82c800b831ed33cd56b5e9614b63f8bf3fddfccdce77963` |

Verbatim (fees.md unless noted):

- "Starting at 12:01 AM ET on Saturday, November 21, 2026, all taker trades placed through the Polymarket US API will
  be charged a standard taker fee coefficient of **0.0695** and receive a **70% rebate on those fees**. The program
  will run through December 31, 2026."
- "**Tiered maker rebates will continue to be based on gross fee paid, not as a percentage of the post-rebate
  fee.**"
- "**API traders:** A flat taker fee coefficient of 0.0695 applies to all API taker trades, with no minimum volume
  requirement."
- "Effective exchange-wide from 09:45 PM ET, Wednesday, November 25, 2026."
- App and web taker tier 1: "| Tier 1 | Below \$10,000 | 0.11 |".
- Maker rebate tier 1: "| Tier 1 | Below \$10,000,000 | No maker rebate | 0% |".
- Taker rebate tier 1: "| Tier 1 | Below \$250,000 | No taker rebate |".
- "Standard taker fees and maker rebates are computed using a symmetric formula that scales with price uncertainty:"
- "Taker rebates are a percentage of the taker fees you paid, including combo taker fees, and are paid weekly."
- "All fees and rebates are rounded to the nearest \$0.01 using banker's rounding (round half to even)."
- "No. Fees are only charged when a trade executes. If your order is canceled, expires, or is rejected, no fee is
  charged."
- order-types.md: "You choose the expiry when you place the order: Good 'til canceled, 12am PT, Start of game (for
  games that haven't started), or Immediate or cancel".
- order-types.md: "Execution is always based on available liquidity and standard time-and-price priority within the
  central limit order book (CLOB)."
- incentives/liquidity.md: "This program rewards traders for placing resting limit orders. The closer your orders are
  to the best price and the larger they are, the more you earn."

What is verified and what is not:

- **Taker, API:** 0.0695 x C x p x (1 - p), with 70% of it rebated weekly from 2026-11-21 through 2026-12-31. The
  net is 0.02085 x p x (1 - p), about 0.52c a contract at 50c. VERIFIED as published.
  - The rebate lands weekly, so it never appears in the fill-time position cost.
  - The API coefficient before 2026-11-21 is UNVERIFIED. The settled cohort, 2026-10-20 to 2026-11-21, is priced
    at P0 (0.07) as phase 1 did.
- **Maker fee 0: IMPLIED, not stated verbatim.**
  - The standard schedule names a taker fee and a maker rebate only. Tier 1 makers (below $10,000,000 maker volume)
    get "No maker rebate", and no standard maker fee is named.
  - Combo trades carry a 0.03 x p x (1 - p) maker fee. That does not apply to the straight trades here.
- **Applicability to this account: UNVERIFIED.**
  - The auto-buyer sends signed API orders, so the API row is the one that applies.
  - Whether this account actually got the rebate, and its tiers, needs an authenticated read: GET account tiers or
    incentive earnings. That is an operator check; it was not done here.
  - The "Effective exchange-wide from 09:45 PM ET, Wednesday, November 25, 2026" note is ambiguous in scope, and
    all 25 live NCAAB fills predate it.
- **The repo's 0.07 calibration does not distinguish 0.07 from 0.0695.**
  - The three position costs quoted in `portfolio/auto_buyer_ledger.py` ($0.29 on 16.69 sh at 49c, $0.35 on 20.02
    sh at 49c, $0.20 on 11.62 sh at 56c) round to the same cent under 0.0695.
  - Two of the 25 live fills would differ at the cent: 11.2 sh at 51c ($0.19 vs $0.20) and 19.78 sh at 49c ($0.34
    vs $0.35). Their exchange position cost (authenticated) settles it.
- **Liquidity rewards for resting orders exist but are unquantified.** They are excluded, as an upside for a maker.

Break-even hit rate (%) by price, under each premise. The maker resting at the price pays no fee; a maker resting
one cent under the ask breaks even 1 point lower.

| Price | Maker at price | Maker at ask minus 1c | Taker P0 (0.07) | Taker P1 (0.0695, 70% rebate) | Taker P2 (0.0695) | Taker P3 (app tier 1, 0.11) |
|---|---|---|---|---|---|---|
| 30c | 30.00 | 29.00 | 31.47 | 30.44 | 31.46 | 32.31 |
| 40c | 40.00 | 39.00 | 41.68 | 40.50 | 41.67 | 42.64 |
| 45c | 45.00 | 44.00 | 46.73 | 45.52 | 46.72 | 47.72 |
| 48c | 48.00 | 47.00 | 49.75 | 48.52 | 49.74 | 50.75 |
| 50c | 50.00 | 49.00 | 51.75 | 50.52 | 51.74 | 52.75 |
| 52c | 52.00 | 51.00 | 53.75 | 52.52 | 53.74 | 54.75 |
| 55c | 55.00 | 54.00 | 56.73 | 55.52 | 56.72 | 57.72 |
| 60c | 60.00 | 59.00 | 61.68 | 60.50 | 61.67 | 62.64 |
| 70c | 70.00 | 69.00 | 71.47 | 70.44 | 71.46 | 72.31 |

**Correction to the phase-1 framing (49% vs 52.75%).**
- Phase 1 assumed a 2c-wide book around fair: taker at fair plus 1c plus fee, maker at fair minus 1c.
- The archived first-sighting books are about 0.5c wide. The real gap at 50c is 50.0% (join the bid) vs 52.25%
  (take at 50.5c, P0), or 51.0% (P1).
- So the maker's edge is 2.25c under P0 and 1.0c under P1, not 3.75c.

## Step 2: the fill model on archived two-sided quotes (outcome-free)

**Source.**
- All `odds/<sport>/*/polymarket_snapshots.jsonl` in the runtime root: 175,057 NCAAF rows over 62,978 market slugs.
- `market_quotes.db` adds no new observation instants: 298,680 of 298,693 NCAAF rows land on a snapshot minute.
  Bid and ask agree exactly on 184,860 of those; the rest presumably differ within the minute. So it adds no
  observations. (`fill_model.json` calls this a mirror; read that as no new instants.)
- No snapshot row carries a last-trade price, so "crossed by the last trade" cannot be observed.
- `transact_time_utc` changes between 95% of consecutive observations and cannot separate a trade from a quote
  update.

**Cadence: UNRESOLVABLE AT THIS CADENCE.** This is pm_gap's pre-registered rule: a median gap over 30 min.

| Sport | Contract sides | Median pre-start obs per side | Median gap | p90 gap | First tight placements with any later obs |
|---|---|---|---|---|---|
| NCAAF | 125,956 | 2 | 330 min | 1,269 min | 56.9% |
| NCAAB | 68,676 | 7 | 117 min | 324 min | 88.9% |

**Fill levels.**
- **L:** a later ask at or under our price was observed.
- **V:** L, or the best bid was observed to fall under ours or vanish. Either the level was consumed, and we would
  have filled, or it was cancelled.
- **U:** V, or no later observation at all (unknown counted as filled).

None of these is a true bound. A touch between two samples that reverted is invisible, so L and V can miss true
fills. V can also count a level that was only cancelled, and U counts every unknown as a fill.

**Universe.** This is every contract side's first pre-start quote that is two-sided, at most 5c wide, with a mid
between 20 and 80c. Fill % for a resting buy, cancelled at kickoff:

| Sport | Price rule | n | L | V | U | V among placements with a later obs |
|---|---|---|---|---|---|---|
| NCAAF | join bid | 43,028 | 12.3 | 20.1 | 63.3 | 35.4 |
| NCAAF | mid minus 1c | 43,028 | 8.8 | 18.8 | 61.9 | 33.0 |
| NCAAF | ask minus 1c | 43,028 | 21.8 | 26.4 | 69.5 | 46.4 |
| NCAAF | ask minus 2c | 43,028 | 11.9 | 17.6 | 60.8 | 31.0 |
| NCAAF | ask minus 3c | 43,028 | 6.5 | 12.6 | 55.7 | 22.1 |
| NCAAF | ask minus 5c | 43,028 | 2.1 | 6.7 | 49.9 | 11.9 |
| NCAAB | join bid | 32,566 | 20.7 | 38.1 | 49.2 | 42.8 |
| NCAAB | ask minus 1c | 32,566 | 50.5 | 56.4 | 67.5 | 63.5 |
| NCAAB | ask minus 2c | 32,566 | 32.6 | 43.0 | 54.1 | 48.3 |
| NCAAB | ask minus 5c | 32,566 | 9.8 | 19.7 | 30.8 | 22.1 |

On wide universe books, "ask minus 1c" sits inside the spread, above the bid, so it fills more often than joining
the bid. On the 0.5c-wide key books it sits under the bid.

NCAAF, joining the bid, by time to kickoff at placement:

| Time to kickoff | n | L | V | U |
|---|---|---|---|---|
| over 24 h | 4,462 | 27.5 | 46.1 | 47.0 |
| 6 to 24 h | 23,498 | 16.0 | 26.0 | 50.0 |
| 1 to 6 h | 11,604 | 2.8 | 4.3 | 85.8 |
| under 1 h | 3,464 | 0.2 | 0.4 | 98.8 |

The 1 h to 6 h and under-1 h rows are a cadence artefact. Most such placements have no later snapshot (U is 86 to
99%), so their fill rate there is not measured.

Pair-level, NCAAF: the probability that the NEXT observation crosses a resting bid, by gap to that observation:
- under 30 min: 4.4% (cross or vacated 6.0%; ask minus 1c 3.1%);
- 30 min to 2 h: 10.4% (13.5%);
- 2 h to 6 h: 11.4% (21.1%);
- over 6 h: 15.7% (27.7%).

The fill probability grows with elapsed time, so a sparse sample understates fills.

**The first-sighting keys themselves** (frozen in `key_fills.jsonl`, sha256 pinned in the addendum):

| Set, market | Keys | Later obs 0 / 1 / 2 / 3+ | Median time to kickoff | Mean ask | Mean width | V fill %: bid / mid-1c / ask-1c / ask-2c / ask-3c / ask-5c |
|---|---|---|---|---|---|---|
| served v5/v5.2, spread | 121 | 11 / 18 / 22 / 70 | 5.8 h | 50.1c | 0.53c | 37.2 / 14.9 / 21.5 / 9.1 / 6.6 / 2.5 |
| V6 candidate, spread | 17 | 4 / 4 / 3 / 6 | 6.4 h | 47.8c | 0.53c | 17.6 / 0.0 / 5.9 / 0.0 / 0.0 / 0.0 |
| control, spread | 95 | 34 / 15 / 16 / 30 | 6.5 h | 50.5c | 0.53c | 25.3 / 10.5 / 13.7 / 6.3 / 5.3 / 2.1 |
| served v5/v5.2, total | 126 | 15 / 19 / 23 / 69 | 5.9 h | 50.2c | 1.03c | 24.6 / 24.6 / 26.2 / 10.3 / 6.3 / 2.4 |
| control, total | 90 | 34 / 14 / 14 / 28 | 6.5 h | 50.5c | 1.03c | 25.6 / 25.6 / 25.6 / 14.4 / 12.2 / 4.4 |
| served v5/v5.2, moneyline | 112 | 5 / 0 / 19 / 88 | 14.3 h | 70.6c | 0.53c | 33.0 / 17.0 / 17.9 / 11.6 / 8.0 / 0.0 |
| control, moneyline | 101 | 30 / 20 / 20 / 31 | 6.7 h | 66.3c | 0.50c | 23.8 / 9.9 / 10.9 / 6.9 / 4.0 / 0.0 |

**Mark-out against the last pre-start mid** (cents; outcome-free; primary rule; keys before grading):

| Set, market | Maker on V fills | Taker on the same fills, P0 | Taker on all keys, P0 / P1 |
|---|---|---|---|
| served v5/v5.2, spread | -0.90 (45 fills) | -3.17 | -1.89 / -0.67 |
| control, spread | -1.08 (24) | -3.37 | -1.86 / -0.63 |
| served v5/v5.2, total | -1.08 (31) | -3.83 | -2.18 / -0.95 |
| control, total | -1.50 (23) | -4.29 | -2.43 / -1.20 |
| served v5/v5.2, moneyline | -1.14 (37) | -3.01 | -1.38 / -0.49 |
| control, moneyline | -0.85 (24) | -2.85 | -1.47 / -0.52 |

**Reference: the NCAAB pm_gap maker finding** (`outputs/ncaab/pm_gap_261127/pm_gap_card.md`, cited, not re-run).
- 369 first-sighting keys; 36.3% filled by a later trade-through (the L level here).
- Maker fill CLV vs the last pre-start mid was -1.36c, against -5.43c for taking on the same keys and -3.03c for
  taking on all keys. Its cadence was a median gap of 119 min.
- NCAAF agrees in shape: fills cost about 1c of drift, and taking on the same keys costs about 3c.
- The NCAAF difference is smaller. Its books are tighter, and the pm_gap taker CLV is dominated by wider NCAAB
  spreads.

## Step 3: adverse selection on settled 2026 games (the one read)

- **Outcomes.** 674 of 719 keys were graded. Sources: the pinned v5 replay rows (764 cohort games) plus the local
  finals (1,213 completed 2026 games). The other 45 keys are games not yet final.
- **Grading.** Each key is graded on the contract its ask pays on (`fc.grade_contract`). Pushes return the stake
  and are excluded from hit rates.

The pick sets are outcome-free and one row per (event, market, contract selection), at the earliest sighting:
- **served v5/v5.2:** the ledger first sightings of cfb-structural-v5 (302) and v5.2 (57), any tier.
- **V6 candidate:** v7.1 plus the V6 calibrator, arm A, frozen through 2025, at the taker hurdle (`pnl.decide`,
  unchanged). The picks are those the taker rule would make; only the execution is re-priced.
- **control:** every cohort first-sighting key, with no model filter. This control is defined here. The sibling
  line-correction control bets nothing on near-line contracts at a taker hurdle, so it cannot test execution.

Adverse selection, measured as hit(taker, all keys) minus hit(V fills), in points:
- spreads: served -1.8, V6 -19.6 (3 fills), control -15.1;
- totals: served +7.9, control +7.3;
- moneylines: served -5.4, control +1.1, V6 +12.7 (9 fills).

At level U every cell shrinks toward 0 (-4.4 to +2.0), as expected when unknowns count as fills. None of these is
distinguishable from 0. The direction flips between markets, which is what noise looks like at these n.

## Step 4: sensitivity. When does maker beat taker?

- **Per bet.** A maker fill beats a taker bet on the same set when the adverse selection A (in points of hit rate)
  is under A* = h x (1 - b / (ask + fee)).
  - Near 50c with a 0.5c book: A* is about 2.2 points under P0 or P2, and about 1.0 point under P1.
  - Measured A\* per cell (corrected, on the filled keys' own prices) is in the result table: 1.8 to 2.5 under P0
    and 0.9 to 1.4 under P1. Against it, the outcome-free adverse drift on fills is 1.3 to 1.9c.
- **Per key, maker only.** Units per key = fill rate x maker per-fill ROI. It beats the taker only where the taker
  loses money, or where fill rate x maker ROI exceeds the taker ROI.
  - Served spreads at A = 0: maker per fill +12.7% vs taker +8.1% (P0) or +10.8% (P1). Maker-only needs a fill rate
    of at least 64% (P0) or 85% (P1) to match the taker per key; the observed fill rate is 34 to 46%.
  - At A = 2: per-fill ROI +8.6%, about equal to the P0 taker.
  - At A = 6: about 0%.
- **Per key, hybrid.** Rest then take does not give up volume. Its edge is the price saved on filled keys
  (spread/2 + fee, about 2.25c under P0 and 1.0c under P1, on 13 to 46% of keys), minus the adverse drift on fills
  and the later-ask penalty on unfilled keys.
  - Observed: about +1 unit per 100 keys under P0, and 0 under P1.
  - Break-even fill rate f\* = d / (s + d): 14 to 32% under P0 and 23 to 51% under P1. Spreads: served 28% / 45%,
    control 22% / 38%. Observed V fill: served 35.5%, control 25.3%.

Sensitivity grid, served v5/v5.2 spreads (h = 56.1%, mean resting price 49.8c, mean ask 50.1c). Columns are maker
units per key at each fill rate. The taker gets +0.081 units per key (P0) and +0.108 (P1) at every A.

| A (pts) | Maker ROI per fill % | Fill 10% | Fill 20% | Fill 30% | Fill 40% | Fill 60% | Fill 100% |
|---|---|---|---|---|---|---|---|
| 0 | +12.65 | 0.013 | 0.025 | 0.038 | 0.051 | 0.076 | 0.127 |
| 2 | +8.64 | 0.009 | 0.017 | 0.026 | 0.035 | 0.052 | 0.086 |
| 4 | +4.62 | 0.005 | 0.009 | 0.014 | 0.019 | 0.028 | 0.046 |
| 6 | +0.60 | 0.001 | 0.001 | 0.002 | 0.002 | 0.004 | 0.006 |
| 8 | -3.42 | -0.003 | -0.007 | -0.010 | -0.014 | -0.021 | -0.034 |
| 10 | -7.44 | -0.007 | -0.015 | -0.022 | -0.030 | -0.045 | -0.074 |
| 15 | -17.48 | -0.017 | -0.035 | -0.052 | -0.070 | -0.105 | -0.175 |

The grids for the control and V6 spread sets are in `result.json` (`sensitivity`).

## What cannot be verified without live resting-order tests

- **True fill rate.** The archive samples each contract about twice before kickoff, about 5.5 h apart. Transient
  touches are invisible, and nothing is observed in the last 1 to 6 h, where most first sightings sit (median time
  to kickoff 5.8 to 6.7 h).
- **Queue position and time priority.**
  - Joining the bid puts us behind the resting size. A cross of only part of that size does not reach us.
  - V treats a vacated level as a fill, but it may have been cancellations.
- **Market impact.** Our resting order changes the book, the quote others see and possibly who trades against us.
- **True adverse selection.** An observed cross at this cadence is a move that went against us and stayed. That
  overstates adverse selection for transient fills and says nothing about informed flow arriving in seconds.
- **Fees on maker fills.** The maker fee is implied to be 0 (tier 1, no rebate) but not stated. Whether the 70%
  API taker rebate is credited to this account, and the pre-2026-11-21 API coefficient, are also unverified.
- **Order-type mechanics.**
  - Post-only acceptance and rejection when the book moves.
  - The "Start of game" expiry: whether it cancels at the real kickoff or the listed start.
  - Partial-fill accounting.
  - Rate limits on order placement and cancellation.
- **Liquidity-reward income** on resting orders (polymarket.us/rewards pools per market): unquantified.

## Proposed live experiment (PROPOSAL ONLY: not built, not run; needs explicit operator approval)

- **Step 0, zero risk, recommended first: a paper resting-order poller.**
  - For each new NCAAF first-sighting key, record a virtual bid at the best bid.
  - Poll that market's public book every 60 s until kickoff.
  - Mark filled on the first observed ask at or under the bid. Record fill time, fill price and the mid at 5, 30
    and 120 min and at the last pre-start quote.
  - This replaces the 5.5 h cadence with 1 min and needs no orders.
  - It still cannot see queue position.
- **Step 1, real money, tiny.** Only if step 0 shows fills on at least 30% of keys with mark-out drift under 1c.
  - **Cohort.** A new auto-buyer cohort `ncaaf-maker-exp`, `mode: live` set by the operator in
    `auto_buyer_state.json`. It is off by default.
  - **Markets.** NCAAF spreads and totals on near-line rungs (mid 40 to 60c, width at most 1c), first-sighting keys
    of the served champion only.
  - **Design.** Randomise each key to MAKER or TAKER by a pre-registered hash of the key. This is the only design
    that identifies adverse selection, because both arms see the same picks.
    - MAKER: one post-only limit buy at the best bid, expiry "Start of game", never re-priced, no fallback take.
    - TAKER: the current IOC at the ask.
  - **Size.** 1 contract-dollar unit = $5 per order. At most 8 orders a day, $40 a day notional, $20 a day loss
    stop, $250 total notional. Stop after 60 maker-arm orders or on 2026-12-31 (rebate end), whichever comes first.
  - **Kill switches.**
    - `enabled: false` in the state file stops everything.
    - The cohort `mode: paper` stops real orders.
    - Every resting order expires at start of game, and a cancel-all runs at the experiment stop.
    - The existing per-game cap and drawdown breaker stay on.
  - **Records** (append-only, audit first):
    - order id, placement book, fill time, fill quantity and price;
    - exchange `commission_notional_collected` from execution reports, which verifies the maker fee of 0 and the
      taker coefficient;
    - the weekly taker rebate credit;
    - account tiers (one authenticated GET);
    - the mark-out at 5, 30 and 120 min and at the last pre-start quote.
  - **Readout.**
    - Fill rate and time to fill by time to kickoff.
    - Mark-out of maker fills vs taker fills.
    - The fee actually charged.
    - Hit rate only descriptively: 60 fills cannot detect a 2-point adverse selection, since the MDE is about 25
      points.
- **Decision rule, pre-registered.** Keep taking unless:
  - (a) maker fills reach at least 40% of keys;
  - (b) the maker mark-out minus the taker mark-out, net of the fee actually charged, is positive with a lower 80%
    bound above 0;
  - (c) the fee premise is confirmed from execution reports.

## Caveats

- The settled cohort predates the P1 rebate window, so the P1 columns are a forward-looking counterfactual on
  past quotes.
- Served keys include fresh games after 2026-11-21 (graded on local finals). The V6 and control sets are the
  cohort keys through 2026-11-21.
- The V6 sets are tiny: 17 spread keys, 8 total keys.
- Banker's rounding to the cent is ignored. A 1U order is a few dollars, so per-order rounding could move a single
  fill's fee by up to half a cent per order.
- Line endings: the key_fills sha256 is of the LF working copy. A CRLF checkout would change the hash, though not
  the content.
- Nothing served, promoted, configured, calibrated or in the buyer state was changed.
