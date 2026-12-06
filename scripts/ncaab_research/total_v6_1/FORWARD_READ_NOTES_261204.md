# A5 (total v6.1 forward) read: choices where section 9 is silent (2026-12-04)

Spec: section 9 of `outputs/ncaab/total_v6_1_challenger/REPORT.md` and `holdout_result.json: forward_test`
(n_min 1,263, first game day 2026-12-03, not before 2027-01-14). Neither was edited. Code: `forward_read.py`, a
sibling of `challenger.py`, which stays unchanged. Only synthetic data was used.

| Point | Section 9 says | Choice made |
|---|---|---|
| "replayed read-only" | | As the settled read did: v6 rebuilt from the stored projection fields (identity parameters) against the frozen v6.1 artifact, ledger opened read-only. |
| Rows | final pre-tip v6 Flat rows | Settled, superseded and open rows compete for "final pre-tip". A voided pick is stored as `settled` / `push`: an event whose final pre-tip row is voided is left out, and a voided row never supplies a total. |
| Actual total | | The pinned `resolve_actual` order (own scores, another settled row, graded push, local history file). Row scores with a side at 0 (settlement from the contract resolution stores made-up scores) are ignored, and a total of 0 counts as missing. The pinned settled read of 12-02 did not do this. |
| "paired games" | read once at 1,263 | Games with a total that is not the line, the set n_min was sized on. |
| Which games at n_min | | The whole Eastern date on which the running paired count first reached 1,263. Later dates are never scored. Secondary MAE uses every game with a total in that window, pushes included. |
| Games without a total | | Any in the window blocks the read (`--accept-unresolved` overrides and the count is recorded). |
| Before the read | silent | Counts only. Pushes and games without a total are reported as one number. |
| Output | primary, secondary, pass rule | Those only: no calibration table, win record or slice. |
| Frozen code | | The module and artifact must be unchanged since the holdout read's commit; this script, `sealed_guard.py`, `challenger.py`, the module and the artifact must be committed clean. |
| Reading twice | read once | The read refuses in a linked worktree; creates an exclusive marker `<git common dir>/sealed_reads/ncaab_total_v6_1_forward.json` immediately before the read log (shared by every worktree and branch of the repository) and refuses if it exists; and refuses if `forward_result.json`, or a `forward` line in the read log, is committed on any ref (`git log --all --full-history`). A separate clone would not share the marker. |
| History file | | The read refuses when the local history file is absent (the pinned loader would silently return no totals). The result and the counts say how many totals came from it. |
| v6 serving changes | | Not blocked. Counts mode prints the served v6 artifact hashes in the cohort. |

The log line, git head included, is built before the shared marker is created.

2026-12-04, before any read (replaces the override wording in the "Games without a total" row): `--accept-unresolved N` now takes a count and
the read refuses unless N equals the games without a total through the cutoff, which counts mode prints as
`games_without_a_total_through_the_cutoff` (no flag accepts zero; a nonzero N with no gap also refuses). The accepted
count is written to the read log line and the result as `accepted_gaps`. The script's git calls, the logged head
included, ignore inherited git location variables, and the rehearsal on made-up totals now includes pushes.

The read appends a `forward` line to `read_log.jsonl` and writes `forward_result.json`. Run it from the live checkout
(it uses that checkout's `data/historical/ncaab_games_all.jsonl` and read log) and commit both files.
