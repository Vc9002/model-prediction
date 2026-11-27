# T3 execution notes (quick-261127-3kr Task 3) — uncommitted

Operator asleep; conservative defaults, each logged here.

## Decisions

- E1 Split dates from base_manifest.json: validation 2023-01-05, holdout 2024-12-03. Supersede the plan's
  hardcoded "2023-01-11 on" for S1 (same as T1 D18).
- E2 S1 source pairing (outcome-free check of cohort.parquet): the S1 test window (>= 2023-01-05) has
  4,258 ESPN book-median ML closes and only 89 archive ML closes; espn_line_margin differs from the archive
  line_margin on 1,452 of 4,347 test rows. A cross-source 0.5-pt line gap could fake a 3 pp gap, so the map
  is read at the line from the SAME source as the ML close: espn_book_median ML -> espn_line_margin,
  archive ML -> line_margin. The isotonic map is fit on train games at espn_line_margin (present for all
  6,401 train rows). Rows with no paired line or no ML are skipped and counted.
- E3 S1 direction pinned: buy the side the map says the ML underprices (map - ML_home >= 3 pp -> home;
  ML_home - map >= 3 pp -> away). One pooled statistic. Cost = side devig + 0.5 c + taker_fee_per_share on
  that ask (0.07 coefficient); maker reference (devig - 0.5 c, no fee) and 0.06 sensitivity descriptive.
- E4 Bounds: lab_common.cluster_bootstrap alphas are two-sided. Plain 95% = alpha 0.05 (as baseline.py);
  K_S-adjusted one-sided = two-sided alpha 2 * 0.05 / 3 = 0.0333, lower bound decides the verdict.
- E5 S2 exactly per plan: consecutive teamrankings movement items, the LATER item at least 30 min before tip,
  |move| >= 1 pt, first qualifying move per event, graded at the pre-move line, pushes excluded. Universe:
  espn_lines season_year 2017-2023 (2016-17..2022-23) filtered FIRST (the file holds 226 season-2027 rows),
  scoreboard season_type regular-season, both team ids <= 30. A descriptive-only split (pre-move item is the
  series' first item = opening jump, vs later) is pinned in the rule; it carries no verdict.
- E6 tr sign check (outcome-free, before the pin): last pre-tip tr spread line vs cohort line_margin
  (harness): equal within 1.5 pts on 6,113 events, negated-match 229, other 664 -> tr line is already in the
  harness convention (home_spread = -tr); lab_common.to_home_margin_line('tr_away_signed') is used.
  Qualifying-move counts (outcome-free): spread 4,663, total 7,451 events over 2017-2023.
- E7 Paper buyer read: an ad-hoc orientation read of the 2 NBA paper rows printed `closing_price` (a
  current-season close price, not an outcome). Not used anywhere. structure.py reads those rows through a
  strict key allowlist only (no score/result/pnl/close/clv keys).
- E8 Current-season loaders: snapshot rows, ESPN pre-tip capture rows, intl event JSON and paper rows are
  read through key allowlists; ledger rows come from inventory.load_ledger (Task 1's tested outcome-free SQL)
  with `status` dropped; market_quotes.db is read with explicit outcome-free columns (no american_odds).
- E9 Intl event JSON carries score / ended / closed / finishedTimestamp keys and resolved prices: allowlist
  (slug, markets[].slug / sportsMarketType / outcomes / clobTokenIds / gameStartTime), history clipped to
  strictly before gameStartTime.

- E10 Ladder tiers (decided outcome-free from the dry run, before the pin): adjacent mid violations fire on
  385 of 951 spread instants, almost all in 1-99 c tail rungs with 4-7 c books. The rule therefore reports
  four tiers (all-rung mid violation, 10-90% core mid violation, crossed pre-fee, executable after fees).
- E11 Intl history files carry only the first 40 digits of the token id: matched on that prefix.
- E12 Orientation sanity check (outcome-free): Polymarket ladder median vs DraftKings consensus at the nearest
  prior instant, 188 pairs: spread median |diff| 0.375 pt, total 0.5 pt, ML home mid 0.65 pp. Orientation OK.
- E13 Key reconciliation: qualifying first-sighting keys per model equal inventory.json exactly
  (167 / 142 / 36 / 107 / 150).

## Real-outcome runs (log every one)

- Dry runs 1 and 2 (before the pin): `--fabricated-scores` (random scores, seed 5) written to the scratchpad
  only; no real score was read. Its "GO-PROVISIONAL" S1 is an artefact of random outcomes (a flat map).

- REAL run 1, 2026-11-27T09:30:15Z, after commit 1 349939c1 (verify_pin passed): S1 NO-GO (ROI -4.8%,
  n 1,155), S2_spread NO-GO (53.3%, K bound 51.7%), S2_total VALUE-CONFIRMED (54.4%, K bound 53.2%, n 7,371).
  Audit: 19,670 joins, seasons 2017-2026, max ET date 2026-04-12.
- REAL run 2, 2026-11-27T09:33:46Z: same pin, after a reporting-only code edit (E14). prior_season, verdicts
  and audit byte-identical to run 1 apart from the two added keys; current-season block identical too (the
  ledger and snapshots are live, so later re-runs may drift there).

- E14 (deviation, after outcomes, reporting only): added `p_one_sided_normal_approx` per verdict test (normal
  approximation from the pinned point and clustered SE; Task 4's Holm table needs a p and may not recompute),
  `median_abs_move_pts` for S2 (outcome-free), a plain-words reading line and the placebo line (fabricated-score
  dry run 50.8% / 50.1%). No statistic or verdict changed. Visible as a diff in commit 2.
- E15 No post-hoc outcome diagnostic of the S2_total result was run (e.g. the same side at the close): it would
  be an unpinned test.

## Progress / resume point

- COMPLETE. Commit 1 349939c1 (rule + sha a46f84a6 + structure.py + tests). Commit 2 71164ece: card md/json + structure.py
  reporting edit + test file. Then handback.
