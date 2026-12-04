# A4 (W3) read path: choices where addendum-4 is silent (2026-12-04)

Addendum-4 and its stamp are unchanged. Code: `challenger.py` (`w3-coverage`, `read --window W3`) and
`../sealed_guard.py`. The W1 and W2 paths are untouched. Only synthetic data was used.

| Point | Addendum-4 says | Choice made |
|---|---|---|
| Window | game days >= 2026-11-27 | Followed as pinned. Whether to start at 11-28 (11-27 totals were shown elsewhere) is open for the operator and needs an amendment before the read. |
| Which days the read takes | silent | Every complete Eastern game day (before the read date). No cap at 700. |
| "games settled locally" | >= 700 | Served events with no NO_CALL and a local final. |
| Missing finals | "local finals only" | A score source with a side at 0 points is dropped. Served events with no ESPN match (or an ambiguous one) and matched events with no local final each refuse the read before it is logged (the daily step fetches the previous day only) unless `--accept-unmatched-events N` / `--accept-events-without-final N`. |
| Served rows that cannot be rebuilt | silent | Events whose served probability is not reproduced, or that lack a served number, each refuse unless `--accept-served-not-reproduced N` / `--accept-missing-served N`. Any other no-call reason refuses with no override. |
| Player boxes and rated rows | silent | A game of the season with a completed team box, or an empty "Final" player summary, and no played player box (a field-goal attempt on both sides) refuses unless `--accept-player-box-holes N`. Scored games without a feature row refuse unless `--accept-unrated-rows N`. Empty summaries are also kept out of the feature history (the shared loader reads them as 0-0 games). |
| Overrides | silent | Each N must equal the count `w3-coverage` prints at the time of the read (`unrated_rows` needs `--allow-2027-history`); any other number refuses, also for a gap that is absent. The accepted counts go into the result as `accepted_gaps`. |
| Same game twice | "served total v6 events" | Two ledger event ids on one ESPN game count once: the earliest usable pre-tip row, else the earliest, before anything is counted. |
| Committed code | guard names the addendum and stamp | For W3 also: everything under `scripts/ncaab_research` and `src/model_prediction` must be committed clean. |
| Reading twice | read once | The read refuses in a linked worktree; creates an exclusive marker `<git common dir>/sealed_reads/ncaab_w3_total_challenger.json` immediately before the read log (shared by every worktree and branch of the repository) and refuses if it exists; and refuses if `result_W3.json`, or a W3 line in the read log, is committed on any ref (`git log --all --full-history`). A separate clone would not share the marker. |
| Features | silent (the pinned key features cover keys through 11-26) | Built at read time per decision day, history stopping at that day, as `focus_261127/frame.features`. ESPN identity from the local box files, conference flag false (as that module does after 11-26). The pinned parquet is still hash-checked by the guard; do not rerun the `features` stage, which overwrites it. |
| Arms and outputs | primary total MAE against served v6; secondary over Brier; label | Candidate against served v6 only, with the pinned `accuracy_metrics`. No shift-only (S0) arm, no spread arm, no PnL (the addendum names PnL rules but no PnL under W3). Adding any of them later is a second look. |
| Label | two-sided 5%, date-clustered bootstrap | From the 95% interval of served minus candidate absolute error (4,000 resamples, seed 17): wholly above zero IMPROVES-ACCURACY, wholly below WORSE, else NO-DIFFERENCE. |
| Opt-ins | W2 needs `--allow-2027-outcomes` | W3 needs that and `--allow-2027-history`. |
| Coverage file | `w3_coverage.json` is hashed into the addendum | `w3-coverage` now prints only. It no longer rewrites that 11-27 snapshot. |

## Other places that showed the candidate

`focus_261127/fullcohort.py read` (already spent) blanks every research-total column for total rows from 11-27 until
the W3 line is logged.

Decided 2026-12-04 the conservative way (by the coordinating session after review, not pinned anywhere): until a W3
line for this addendum sha is in `read_log.jsonl`,

- `focus_261127/daily_report.py` withholds, for game days from 11-27, the research total accuracy, the research total
  bet records (W-L, units) and every shadow-log total bet record, whatever its source; rows an earlier run stored are
  left out of the cumulative tables. Game counts stay. Bet records withheld on a day are not stored: after the read,
  `--day` adds them. A day's withheld accuracy row is not recomputed.
- `focus_261127/compare.py read` (already spent under its rule pin) withholds the clean-window total accuracy, research
  bet records and the per-game total rows. Its pinned `w3_blinding` text names the older date-and-700 gate and is
  left as pinned.

The daily report seals the research SPREAD the same way for 11-28 .. 12-07 until the read log of the registered
re-read (`docs/research/ncaab_spread_v7_clean_reread_261204.md`) exists here or on any branch. No flag opens it; if
the operator declines that re-read, lifting the seal is a dated change to `daily_report.py`.

Still shown: the daily scoreboard's `dev_pick:total` and `prior_pick:total` rules (shift-only and V10 sources, not
the research total), and served and control total bets in `research_vs_served`.

Run the read from the live (main) checkout (box files and the read log belong to it) and commit `read_log.jsonl` and
`result_W3.json` afterwards.
