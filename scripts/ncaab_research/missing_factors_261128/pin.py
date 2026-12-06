"""Pin the definition of a 'big miss' and every factor test (addendum + LF-normalised sha256) BEFORE any 2026-27 outcome
is joined (quick 261128-ncaab-missing-factors).

    python pin.py            # writes addendum_missing_factors_261128.json + .sha256 (commit both before ``read.py read``)
    python pin.py verify     # recompute the content sha and compare with the stamp
"""

from __future__ import annotations

import sys
from typing import Any

import factors as fc
import mf_common as lc

DISCLOSURES = [
    (
        "Outcomes seen before this pin: the orientation of this task printed ledger sum(pnl_units) by model and tier and "
        "one settled total-v6 row (result, scores); earlier phase documents report the served total v6 bias (-2.01 "
        "pts), accuracy gaps and ledger results. No outcome was joined to this study's frame, and no slice, threshold "
        "or factor was chosen from any of that. Two earlier scope versions (loss accounting; box-score post-mortem) "
        "were withdrawn by the operator before any read; their code was deleted."
    ),
    (
        "Outcome-free prevalence of each flag in the frame was looked at (share of games flagged) while fixing "
        "thresholds. That uses no outcome. Thresholds are round numbers fixed from the library's own distributions, "
        "not tuned."
    ),
    (
        "The 'big miss' cut is a quantile of the market's own cohort, so its point value is only known after the read; "
        "the RULE is pinned here."
    ),
    (
        "2026-27 player-availability proxies (player_out) are missing for games before about 11-12 (no earlier games "
        "to compare) and for some 11-27 games; those games are not flagged and not counted as available."
    ),
]


def build_addendum() -> dict[str, Any]:
    cov = lc.read_json(lc.COVERAGE)
    return {
        "id": "ncaab-missing-factors-261128",
        "scope": "Reasons, not numbers: which pre-game facts did the served NCAAB total v6 and spread v7 not know on "
        "their big misses. No PnL, win rate, ROI, price, line or market comparison; no in-game box-score statistic.",
        "cohort": {
            "rule": "per (served model, ledger game): the LAST pre-tip flat-tier row (the prediction as served at the "
            "latest decision before the tip). Games 2026-11-02..2026-11-27 with a local ESPN final. Archived "
            "collision games dropped; no D1 filter; no quote or edge filter; games with no final or conflicting "
            "finals stay in the frame and are excluded from the read (their count is reported).",
            "total": "ncaab-total-v6",
            "spread": "ncaab-spread-v7 (rows from 2026-11-21)",
            "frame_sha256_lf": lc.lf_sha_file(lc.FRAME),
            "coverage": {k: v for k, v in cov["cohorts"].items() if k.endswith(("total-v6", "spread-v7"))},
        },
        "error": "err = actual - served mean; total: actual total points minus served expected_total; spread: actual "
        "home margin minus served expected_margin",
        "big_miss": {
            "rule": f"|err| at or above the {int(fc.BIG_MISS_QUANTILE * 100)}th percentile (numpy linear quantile) of "
            "|err| over the market's own cohort with an outcome, computed separately for total and spread",
            "direction": "higher_than_predicted (err > 0) / lower_than_predicted (err < 0), reported per factor",
        },
        "factors": [{k: v for k, v in f.items() if k != "fn"} for f in fc.FACTORS],
        "factor_flag_rule": "each factor is a deterministic yes/no flag from the frame columns named in pit_source; a game "
        "whose inputs are missing is not available for that factor (excluded from that factor's test, counted)",
        "data_gaps_not_tested": fc.DATA_GAPS,
        "test": {
            "statistic": "enrichment = share of big misses carrying the flag minus share of the other games carrying it, "
            "among games where the factor is available",
            "K": fc.K,
            "K_definition": f"{len(fc.FACTORS)} factors x 2 markets; every one is tested and reported",
            "inference": "game-date cluster bootstrap, 4000 resamples, seed 17, two-sided; Holm over K",
            "verdicts": {
                "EXPLAINS MORE THAN CHANCE": "Holm p < 0.05 and the 95% CI above 0, at least 10 flagged big misses and "
                "at least 10 game dates",
                "PROTECTIVE (fewer big misses)": "Holm p < 0.05 and the CI below 0, same minimums",
                "INSUFFICIENT-N": "fewer than 10 flagged big misses or fewer than 10 game dates (spread v7 has 7 dates, so "
                "every spread verdict is INSUFFICIENT-N by this rule; its counts are still reported)",
                "NOT DISTINGUISHABLE": "otherwise",
            },
            "counts_reported": "for every factor: flagged big misses, big misses total, how many of the other games carry "
            "the flag, the direction split of the flagged big misses; plus, per market, the number of big misses with NO "
            "flag ('no knowable reason' = none of the 12 pinned flags fired and the data gaps cannot be checked)",
        },
        "ranking": "by flagged big misses (count), then fixability: DATA EXISTS NOW > PROXY ONLY (needs a better source) > "
        "NEEDS NEW DATA > UNKNOWABLE. A factor is labelled a confirmed missing factor only if its verdict is EXPLAINS "
        "MORE THAN CHANCE; otherwise it is listed as CANDIDATE with its counts, and so labelled.",
        "primary_reason": "for case notes, each big miss is assigned the flagged factor with the largest enrichment point "
        "estimate in its market; all fired flags are listed",
        "case_notes": "up to 3 named example games per factor: the largest |err| big misses carrying the flag (ties: "
        "pick_id order); the 10 largest misses of each market with all fired flags and a plain reason; up to 6 big "
        "misses with no flag per market, largest first, labelled UNKNOWABLE with the data gaps that could not be checked",
        "plumbing": "20 seeded null worlds (actual = served mean + stated-SD noise, t8 for spread and normal for "
        "total, centred on the model so no factor can matter): at most 3 seeds may show any EXPLAINS verdict (raw "
        "criteria, ignoring the INSUFFICIENT-N date minimum for spread); positive control: the noise of flagged "
        "games is multiplied by 2.5 for one factor per market and that factor must reach Holm p < 0.05 with CI above 0",
        "disclosures": DISCLOSURES,
    }


def main(argv: list[str]) -> int:
    if argv and argv[0] == "verify":
        ok = lc.lf_sha_file(lc.ADDENDUM) == lc.ADDENDUM_STAMP.read_text(encoding="utf-8").split()[0]
        print("OK" if ok else "MISMATCH")
        return 0 if ok else 1
    lc.write_json(lc.ADDENDUM, build_addendum())
    sha = lc.lf_sha_file(lc.ADDENDUM)
    lc.ADDENDUM_STAMP.write_text(f"{sha}  {lc.ADDENDUM.name}\n", encoding="utf-8", newline="\n")
    print(sha, "K =", fc.K)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
