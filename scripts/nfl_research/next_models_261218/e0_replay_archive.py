"""E0: per-game replay archive of the served NFL v7.2 spread and v7.1 total probabilities, 2021-2024.

Research only. Reuses scripts/fit_nfl_v71_shrink.py::price_cohort() (the point-in-time v7 engine
cohort loop of scripts/replay_nfl_v7_all_settled.py) with R.load_games wrapped so every game whose
season_year is missing or after 2024 is dropped BEFORE pricing: 2025-2026 games are neither priced
nor have their outcomes read here.

Served forms follow the engines exactly (nfl_spread_v7.py / nfl_total_v7.py): the [min, max] clamp
is applied first, then sigmoid(slope * logit(p)) as the very last step. The raw v7 probabilities
returned by price_game are already clamped (the v7 artifacts carry the same clamp bounds), so the
clamp is re-applied here only to mirror the engine order; the slope and bounds are read from the
served artifacts, never hardcoded.

p_over_b uses recorded game-time weather (a known leak for a pregame decision); v7.1 was fitted on
it, so the served total column uses it. p_over_a (no weather term) gets the same transform.

Writes outputs/nfl_research/next_models_261218/e0_v7x_replay_2021_2024.{parquet,csv,md}.
Never writes under data/ or config/.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))

import fit_nfl_v71_shrink as F
import polars as pl

from model_prediction.calibration import calibration_metrics

R = F.R
MAX_SEASON = 2024
SPREAD_ARTIFACT = REPO / "config" / "models" / "nfl-spread-structural-v7.2.json"
TOTAL_ARTIFACT = REPO / "config" / "models" / "nfl-total-structural-v7.1.json"
REPLAY_JSON = REPO / "outputs" / "nfl" / "nfl_v7_replay.json"
OUT_DIR = REPO / "outputs" / "nfl_research" / "next_models_261218"
OUT_STEM = OUT_DIR / "e0_v7x_replay_2021_2024"
BRIER_TOL = 1e-9

_KEPT_GAMES: dict[str, dict[str, Any]] = {}


def _season_ok(g: dict[str, Any]) -> bool:
    try:
        return int(g.get("season_year")) <= MAX_SEASON
    except (TypeError, ValueError):
        return False


def _install_season_filter() -> None:
    original = R.load_games

    def load_games_to_2024() -> list[dict[str, Any]]:
        kept = [g for g in original() if _season_ok(g)]
        _KEPT_GAMES.clear()
        _KEPT_GAMES.update({str(g["event_id"]): g for g in kept})
        return kept

    R.load_games = load_games_to_2024


def _served(p: float, lo: float, hi: float, slope: float) -> float:
    """Engine order: clamp, then sigmoid(slope * logit(p)) (nfl_spread_v7.py:283-287)."""
    p = max(lo, min(hi, p))
    if slope == 1.0:
        return p
    if slope == 0.0:
        return 0.5
    return 1.0 / (1.0 + math.exp(-slope * math.log(p / (1.0 - p))))


def _artifact_params(path: Path, lo_key: str, hi_key: str) -> tuple[float, float, float]:
    art = json.loads(path.read_text(encoding="utf-8"))
    return float(art[lo_key]), float(art[hi_key]), float(art["probability_logit_slope"])


def _season_brier(df: pl.DataFrame, p_col: str, y_col: str) -> dict[int, tuple[int, float]]:
    out: dict[int, tuple[int, float]] = {}
    for season in sorted(df["season"].unique().to_list()):
        sub = df.filter((pl.col("season") == season) & pl.col(y_col).is_not_null())
        brier = calibration_metrics(sub[p_col].to_list(), sub[y_col].to_list()).get("brier_score")
        out[season] = (sub.height, float(brier))
    return out


def main() -> None:
    t0 = time.monotonic()
    sp_lo, sp_hi, sp_slope = _artifact_params(SPREAD_ARTIFACT, "min_cover_prob", "max_cover_prob")
    to_lo, to_hi, to_slope = _artifact_params(TOTAL_ARTIFACT, "min_total_prob", "max_total_prob")

    _install_season_filter()
    rows, failures = F.price_cohort()
    seasons = {r["season"] for r in rows}
    assert rows and max(seasons) == MAX_SEASON, f"unexpected seasons {sorted(seasons)}"

    out_rows = []
    for r in rows:
        g = _KEPT_GAMES[r["event_id"]]
        out_rows.append(
            {
                "event_id": r["event_id"],
                "start": r["start"],
                "date": r["date"],
                "season": r["season"],
                "home_team": g.get("home_team"),
                "away_team": g.get("away_team"),
                "spread_home_line": r["spread_home_line"],
                "total_line": r["total_line"],
                "home_cover": r["home_cover"],
                "over": r["over"],
                "p_home_cover_raw": r["p_home_cover"],
                "p_home_cover_v72": _served(r["p_home_cover"], sp_lo, sp_hi, sp_slope),
                "p_over_a_raw": r["p_over_a"],
                "p_over_b_raw": r["p_over_b"],
                "p_over_v71_b": _served(r["p_over_b"], to_lo, to_hi, to_slope),
                "p_over_v71_a": _served(r["p_over_a"], to_lo, to_hi, to_slope),
            }
        )
    df = pl.DataFrame(out_rows, infer_schema_length=None).sort(["start", "event_id"])
    assert int(df["season"].max()) == MAX_SEASON

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.write_parquet(OUT_STEM.with_suffix(".parquet"))
    df.write_csv(OUT_STEM.with_suffix(".csv"))

    replay = json.loads(REPLAY_JSON.read_text(encoding="utf-8"))
    checks = [
        ("spread", "p_home_cover_raw", "home_cover", replay["spread"]["by_season"]),
        ("total (variant B)", "p_over_b_raw", "over", replay["total"]["by_season_variant_b"]),
    ]
    lines = [
        "# E0: NFL v7.2 spread / v7.1 total per-game replay archive, 2021-2024",
        "",
        (
            "Built by `scripts/nfl_research/next_models_261218/e0_replay_archive.py` "
            "(cohort loop: `scripts/fit_nfl_v71_shrink.py::price_cohort`). Games with season_year "
            f"missing or > {MAX_SEASON} are dropped before pricing."
        ),
        "",
        (
            f"Served transform (engine order: clamp, then slope): spread clamp [{sp_lo}, {sp_hi}], "
            f"slope {sp_slope}; total clamp [{to_lo}, {to_hi}], slope {to_slope} (read from the artifacts). "
            "`p_over_b_raw` / `p_over_v71_b` use recorded game-time weather (known leak; v7.1 was fitted "
            "on it). `p_over_a_raw` / `p_over_v71_a` have no weather term."
        ),
        "",
        "## Rows per season",
        "",
        "| Season | Rows |",
        "|---|---|",
    ]
    for season, n in sorted(df.group_by("season").len().iter_rows()):
        lines.append(f"| {season} | {n} |")
    lines += ["", f"Total rows {df.height}; pricing failures {len(failures)}.", ""]
    if failures:
        lines += [f"- {f['event_id']}: {f['error']}" for f in failures[:20]] + [""]
    lines += [
        "## Reproduction check vs `outputs/nfl/nfl_v7_replay.json`",
        "",
        "| Market | Season | n here | n replay | Brier here | Brier replay | Match |",
        "|---|---|---|---|---|---|---|",
    ]
    all_match = True
    for market, p_col, y_col, ref in checks:
        for season, (n, brier) in _season_brier(df, p_col, y_col).items():
            ref_season = ref.get(str(season), {})
            ref_n, ref_b = ref_season.get("n"), ref_season.get("brier")
            ok = ref_n == n and ref_b is not None and abs(brier - ref_b) <= BRIER_TOL
            all_match &= ok
            ref_b_txt = "n/a" if ref_b is None else f"{ref_b:.6f}"
            lines.append(
                f"| {market} | {season} | {n} | {ref_n} | {brier:.6f} | {ref_b_txt} | {'yes' if ok else 'NO'} |"
            )
    lines += [
        "",
        f"Overall: {'all seasons match' if all_match else 'MISMATCH'} (n equal and |dBrier| <= {BRIER_TOL}).",
        "",
    ]
    OUT_STEM.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print("\n".join(lines))
    print(f"runtime {time.monotonic() - t0:.1f}s; wrote {OUT_STEM}.{{parquet,csv,md}}")


if __name__ == "__main__":
    main()
