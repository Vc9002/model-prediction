# 261127-fwd-ncaab SUMMARY: forward read of the pinned NCAAB phase-1 rules on settled 2026-27 games

Date: 2026-11-27. Research only. No served, promoted, config, calibrator, ledger or buyer-state change.
Operator go-ahead (dated 2026-11-27): "NO IM TELLING U TO TEST ON 26-27 SETTLED GAMES". Phase 1 had misread the
earlier message as a ban.

## Result
All four phase-1 passers are INSUFFICIENT-N (K=5 with Holm, 95% CIs clustered by game date). Confirming the
phase-1 effects needs 1,347-6,141 rows; 202-228 first-sighting rows exist.

| Member | Rows / dates | Improvement [95% CI] | Verdict |
|---|---|---|---|
| a:spread V10 cover Brier | 228 / 5 | +0.0017 [-0.0112, +0.0085] | INSUFFICIENT-N |
| a:total V10 over Brier | 203 / 12 | +0.00002 [-0.0106, +0.0082] | INSUFFICIENT-N |
| a:spread J1 margin MAE | 0 | NO_CALL (2026-27 point-in-time N7/N8 features do not exist) | INSUFFICIENT-N |
| a:total N3 over Brier | 202 / 12 | +0.0003 [-0.0028, +0.0028] | INSUFFICIENT-N |
| ARM B (walk-forward refit) vs ARM A, total V10 | 203 / 12 | +0.0012 [-0.0004, +0.0026], Holm 0.64 | NO-DIFFERENCE |

## Commits
b25719ae (forward.py, addendum-1 pin, frozen ARM A fits), 010373ee (outcome-free coverage/MDE), 47ec295a
(amendment A2, before the join), b5d22351 (16 tests), af9d3de7 (the one logged read), 9771c3b3 and b951553d
(verdict doc and post-read join check).

## Descriptive
- Live calibrators are `identity` (champion_method), so V10 does not duplicate an existing shrink. The frozen
  V10 map (coefficients about 0.06) pulls everything to about 50%, i.e. "trust the line"; it cannot pick bets.
- First-sighting ROI net of fee: spread v7 -6.2% [-16.1, +3.1] (115-113); total v6 -3.4% [-17.3, +15.3] (104-99);
  v7m -12.5% (5 date clusters, CI too narrow).
- CLV vs archived Polymarket quotes (stale closes excluded): spread -1.65c gross / -3.39c net (n 208);
  total -2.12c / -3.86c (n 158); v7m -1.25c / -2.79c (n 111).
- Totals lean over: served over probability 53.6% mean vs 44.3% hit rate.

## Deviations and disclosures
A2 counts only ARM A members toward the leak check (ARM B's contrast tracked base rate, not leakage); J1 data
gap (CBBD scraping is an operator decision); N3 history steps back one day for 00:30 ET decisions; one schema
probe printed an 11-27 settled row payload (scores redacted, outside the read window); commit trailer is Opus 5.5,
not Sonnet 5.5; no `card` stage (verdict doc written by hand from forward_result.json); pinned
`frozen_fits.json` sha matches the CRLF working file, not the LF blob (fresh checkouts need core.autocrlf=false).

## Verification
16 forward tests pass; removing the opt-in guard fails 2, removing the ARM B cutoff fails 2; phase-1 71 tests and
verify-pin pass; shuffled-outcome check 0 of 15 (NO_LEAK); 546 joined rows match ledger scores and
`pricing.grade_pick`; ruff clean.

## Next
A second read needs a new addendum (this sha is spent). Spread rows needed accumulate around late December,
totals around April (lower bounds).
