# Deviations from PLAN.md, nba-joint-v1

`PLAN.md` is left exactly as it was at the final read, so its hash in `read_log.jsonl` still matches.

## 1. Wrong reference figure in the champion reproduction check (total)

Written 2026-12-21, after `final_rows.csv.gz` was written and committed (`a92e1e3f`), before any candidate
figure on the final window had been computed or seen. The first run of `score` stopped at the check, as
designed.

- **What stopped it.** Amendment 19 expects a champion total MAE of 15.100 on 759 games. The rows give 15.1607
  on the same 759 games. The first window's margin and moneyline checks, which run before it, passed.
- **Cause.** `outputs/nba/total_v14/REPORT.md` lists two models. `v14_blend` has MAE 15.100 (15.161 for
  `base_4layer`). The plan copied the first. Production serves the second: `models/nba_total_v14.py` computes
  0.20 iso90 + 0.35 iso180 + 0.30 v10 + 0.15 high/low blend, and amendment 20 names that "own four-part
  total" as the champion's point forecast. `v14_blend` was never served.
- **Evidence.** The four-part formula on the original study's cache (`total_v14/dataset_cache.json`) equals
  `champion.total_point` in the final rows on all 759 games (largest gap 6e-14), with identical results.
- **Change.** The expected value in `run_final.py` is now 15.161. Tolerance and game count are unchanged. No
  forecast, parameter, rule or candidate changed, and the final window was not loaded again.
- **Effect on the verdict.** None from the constant: it only gates the run. But PLAN section 3's comparison
  "total 14.458 vs 15.100" understates the served champion's error by 0.06 points. `v14_blend` is 0.06 points
  better than the served champion on these 759 games, so a total gain over the champion of that size or less
  would not show a gain over the best earlier research variant.
- **Code hash.** `run_final.py` differs from the hash logged at the read by this constant and its comment.
