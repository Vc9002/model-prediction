# A4 (W3) read path: choices where addendum-4 is silent (2026-12-04)

Addendum-4 and its stamp are unchanged. Code: `challenger.py` (`w3-coverage`, `read --window W3`). The W1 and W2
paths are untouched. Only synthetic data was used.

| Point | Addendum-4 says | Choice made |
|---|---|---|
| Window | game days >= 2026-11-27 | Followed as pinned. Whether to start at 11-28 (11-27 totals were shown elsewhere) is open for the operator and needs an amendment before the read. |
| Which days the read takes | silent | Every complete Eastern game day (before the read date). No cap at 700. |
| "games settled locally" | >= 700 | Served events with no NO_CALL and a local final. |
| Missing finals | "local finals only" | A box marked final with a side at 0 points is not a final. Events without one are left out. A whole day with served events and no final refuses (the daily step fetches the previous day only), unless `--accept-missing-days`. |
| Features | silent (the pinned key features cover keys through 11-26) | Built at read time per decision day, history stopping at that day, as `focus_261127/frame.features`. ESPN identity from the local box files, conference flag false (as that module does after 11-26). The pinned parquet is still hash-checked by the guard; do not rerun the `features` stage, which overwrites it. |
| Arms and outputs | primary total MAE against served v6; secondary over Brier; label | Candidate against served v6 only, with the pinned `accuracy_metrics`. No shift-only (S0) arm, no spread arm, no PnL (the addendum names PnL rules but no PnL under W3). Adding any of them later is a second look. |
| Label | two-sided 5%, date-clustered bootstrap | From the 95% interval of served minus candidate absolute error (4,000 resamples, seed 17): wholly above zero IMPROVES-ACCURACY, wholly below WORSE, else NO-DIFFERENCE. |
| Opt-ins | W2 needs `--allow-2027-outcomes` | W3 needs that and `--allow-2027-history`. |
| Coverage file | `w3_coverage.json` is hashed into the addendum | `w3-coverage` now prints only. It no longer rewrites that 11-27 snapshot. |

`focus_261127/daily_report.py` now withholds the research total accuracy until a W3 line for this addendum sha is in
`read_log.jsonl`. Days it scored while withheld stay withheld in `daily_report.jsonl`. It still prints the research
total model's bet records (W-L, units) for those days, as before.

Run the read from the live checkout (box files and the read log belong to it) and commit `read_log.jsonl` and
`result_W3.json` afterwards; reverting the log would re-open the window only if the result file also went.
