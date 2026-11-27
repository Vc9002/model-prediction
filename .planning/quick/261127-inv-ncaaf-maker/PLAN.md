# quick-261127-inv-ncaaf-maker: (D) maker vs taker execution for NCAAF

Brief: `.planning/quick/261127-fwd-forward-read-2026-27/BRIEF-NCAAF-SPREAD.md` (D) and `BRIEF.md` (protocol).
SIMULATION ONLY on archived quotes and cached public docs: no order, no authenticated Polymarket call, no ledger,
buyer-state, config, calibrator or src write.

Code `scripts/ncaaf_research/inv_maker_261127/maker.py`; outputs `outputs/ncaaf/inv_maker_261127/`; doc
`outputs/ncaaf/ncaaf_inv_maker_261127.md`; tests `tests/research/test_ncaaf_inv_maker_261127.py`.

## Blocking order

1. `fees`: verify the fee premise from docs.polymarket.us (unauthenticated GETs cached under the gitignored
   `data/research/ncaaf_inv_261127/polymarket_docs/`, verbatim quotes + sha256 in `fee_premises.json`), break-even
   hit rate per price level for taker (P0 0.07, P1 0.0695 with 70% rebate, P2 0.0695, P3 0.11) and maker (fee 0).
2. `fills` (outcome-free): fill model on every NCAAF and NCAAB contract side's first tight pre-start quote (by
   distance from the ask, time to kickoff, quote gap) and per-key fill flags for the NCAAF first-sighting keys,
   frozen to `key_fills.jsonl`; mark-outs vs the last pre-start mid; coverage + MDE (`coverage.json`).
3. `rule`: addendum `rule_maker_261127.json` + sha stamp pins key_fills and fill_model sha256, pick sets (served
   v5/v5.2, V6 candidate at the taker hurdle, model-free control = all cohort keys), fill levels L/V/U, primary
   price rule = join the bid at first sighting, cancel at kickoff, fee premises, statistics, K = 3 (spread cells),
   Holm. Committed BEFORE any outcome join.
4. Tests (pin, opt-in guard, one-read guard; guard tests proven to fail with the guards removed).
5. `run --opt-in`: ONE logged read (own `read_log.jsonl`), shuffled-outcome check (stop if > 10% pass).
6. Doc with the table on top, what is unverifiable without live resting-order tests, and a PROPOSED (not run)
   tiny real-money maker experiment for the operator.
