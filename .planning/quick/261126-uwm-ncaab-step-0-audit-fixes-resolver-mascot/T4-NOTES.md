# T4 notes: first-sighting fee-netted NCAAB edge-bucket report

- 2026-11-27: oriented. Real DB E:/model-prediction-runtime/ledgers/ledgers.db (1,711,128,576 bytes), opened mode=ro only.
- Schema: ledger_records(pick_id, ledger_tier, sport lowercase 'ncaab', model_id, market_type, selection, line,
  market_probability, edge, status, created_at_utc, event_id, decision_payload_json...). Index
  (ledger_tier, sport, created_at_utc) narrows the flat query.
- Flat NCAAB 14,745 rows, main 4,624. Scope rows: spread-v7 1,957 (64 of them moneyline, excluded), total-v6 2,664,
  ML v7m 765. Provenance: BBO 3,246, indicative_slate 1,933, '' 207.
- Archived NCAAB rows: 30 over 14 (event, model, tier) groups, 7 events (202698, 202804, 202992, 203008, 203058,
  203282, 209160).
- Negative edges exist (spread-v7 156 rows, total-v6 345). Plan buckets start at 0; negative first sightings are
  counted on a separate "below 0%" line, not bucketed.
- Scores are stored as text in the payload; normalised to int.
- Known rows 53c03c58cbaa4a05 / a807e0fd33d1421a are ncaab-spread-v6 indicative_slate: outside the regrade set,
  they can only show up through event-score conflicts (events 228984, 216898).
- 5 BBO rows have edge != model_probability - market_probability (reported as a count).
- Pre-commit hook (ruff, ruff-format) runs normally on commit; T1-T3 let it stash/restore and verified hashes.
- Trailer: task text says Sonnet 5.5; session attribution says Opus 5.5 (T2/T3 used Opus). Using Opus, flagged.
- Built module + 14 tests; ruff check/format clean; 14 passed without MODEL_PREDICTION_* env.
- Revert-to-prove: `first = bbo[-1]` -> 3 failed (first-sighting, pending/conflict, main); restored -> 14 passed.
- Real run (mode=ro, ~12 s): rows 5,386; regrade 440/440. Conflicting events ledger-wide: 216898 only (a807e0fd
  synthetic 0-20 vs 46-79), whose in-scope key is indicative-only, so no bucketed key is touched. 228984
  (53c03c58 wrong game) has a single score pair and no in-scope rows. Excluded collision keys: 2 total-v6 keys
  (events 203282, 209160). Added a ledger-wide conflict line so a conflict on an unbucketed key is visible.
- Committed 11c5fcbf (two files only; pre-commit ruff/format stashed+restored unstaged files; all 32 dirty-file
  sha256 unchanged, the 10 src/tests ones included).
- Report: scratchpad first_sighting_report.md (+ .json).
- Caveat check (read-only): events with both selections bucketed: spread-v7 6 of 222, total-v6 1 of 195, ML 0 of
  116. Earliest key per event W-L: spread 95-90 (vs 98-93), total 95-88 (same), ML 63-51 (same). First-sighting
  rows created at/after event_start_utc: 0 for all three.
