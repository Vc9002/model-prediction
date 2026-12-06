# Notes added after the NBA-3 read (2026-12-04, after an independent review)

`PIN.md`, `dev.json` and `final.json` are left as written (the read log records the pin's hash). Nothing
was rerun and 2025-26 was not looked at again.

## Disclosure: 2026-27 results (one pick and one 82-game aggregate) were seen before the pin

The pin says no 2026-27 data is opened and that only outcome-free checks ran before it. That is not
complete. While looking for the source of the 12.24 / 15.58 phase figures, a search printed:

- one pick row dated 2026-11-09, with its result (`outputs/nba/ladder_vs_ml_picks.csv`);
- an accuracy block over 82 games from `outputs/nba/daily_261127/dev_results.json` (the 11-27 daily run
  folder; its dates were not re-checked).

Neither was used in the pin, the candidates, a fit or a verdict. Both are older than the 12-04 test
cohorts in `docs/research/sealed_tests.md`. Whether either overlaps the "sealed 2026-27 NBA check" listed
there as unlocated (gap 3) cannot be ruled out. Nor can overlap with the dropped, never-read NBA tests in
section B of that file, which start 11-21 and 11-22.

## Corrections to how the result should be quoted

- **No tie (NT, margin).** Log loss against C1 improved on both windows: -0.0281 [-0.0282, -0.0280]
  development and -0.0254 [-0.0257, -0.0250] on 2025-26. CRPS was +0.0005 [-0.0017, +0.0026] and -0.0040
  [-0.0125, +0.0046]. It is not supported only because the development CRPS difference is positive; the
  code's "development only" label means no more than that here. The pin calls this gain largely
  mechanical (an NBA game cannot end level). "No candidate supported" stands.
- **Phase.** The pinned phase test is late against early season, not February against November:
  development margin 0.998 [0.966, 1.030] raw, total 0.990 [0.959, 1.019] season-standardised (raw 0.989
  [0.958, 1.018]). The February/November ratio on
  2025-26 is 1.19 [0.98, 1.40], above every development season, so "does not recur" rests on the earlier
  seasons.
- **Postseason.** Margin width is "development only" (log loss -0.0104 [-0.0172, -0.0043] on 1,120
  games); the held season (ratio 1.15 [0.96, 1.34]) cannot confirm it, which is not a null result.
  Totals show no widening (1.00 development, 0.93 held).
- **Shapes** differ by market. Total Student-t is worse than C1 on point estimate in 2024, 2025 and the
  held season (+0.0011, +0.0020, +0.0020). Margin Student-t on the held season is -0.0033 [-0.0080,
  +0.0012] with CRPS +0.0014.
- "Early-season total bias does not predict the rest of a season" rests on 18 season points and has no
  interval.

## Smaller limits

- In the stamped tip-minus-60 secondary runs, the total-line width uses the closing total (a point-in-time
  slip in that table only).
- The margin table also drops games without a total line, which the pin's data rule does not say.
- 2025-26 has more flagged line disagreements (31 margin, 22 total) than all development seasons (20, 5);
  dropping them changes no conclusion.

## Code changed after the read

Only the dry-run guard in `study.py`: it now compares resolved paths, so a relative `--out` naming this
folder is refused. The code hashes in `read_log.jsonl` are those of the run, before this change.
