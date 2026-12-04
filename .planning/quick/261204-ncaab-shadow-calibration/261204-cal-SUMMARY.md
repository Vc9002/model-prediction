---
status: incomplete
---

# NCAAB spread calibration recorded beside the pick (quick 261204-cal, operator choice B)

The operator chose on 2026-12-04: switch the calibration on, keep choosing paper buys and main picks as
before. Replaces branch `ncaab-spread-calib-261203`, which applied the map to decisions.

**Built.** The tournament fallback for `ncaab` / `spread` / `ncaab-spread-v7` (best out-of-fold candidate when
no method, identity included, passes the slope check). `serving_guard_reason` then refuses that (model,
market) as `shadow_only_decisions_use_raw`, so the forecast and the buyer keep the engine's probability, and
no buyer code changes. The forecast records `shadow_calibrated_probability` in the pick's input snapshot and
rationale; the best-pick audit prints it.

**Unchanged:** `model_probability`, `serving_probability`, `calibration_method`, edge, units, decision, gates,
the buyer, and both running tests (the 11-27 reads and the afternoon-tip test), so neither needs an amendment.

**Replay** (12-03 backup, full pipeline): one of 108 calibrator files differs (`ncaab-spread-v7` spread,
identity to beta); the calibration health report is identical apart from its timestamp. The map sends raw 45%
to 70% into 48.2% to 49.4%.

**Not fixed:** the model's predictions, and the undefined-slope defect outside the fallback.
