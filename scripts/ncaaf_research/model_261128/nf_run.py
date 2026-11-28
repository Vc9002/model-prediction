"""Command line for the NCAAF research model build (quick 261128-64i).

    python nf_run.py snapshot   write-once inputs snapshot + frame_manifest.json (or re-verify an existing one)
    python nf_run.py tracer     Elo baseline end to end on 2016-2024 (fit 2017-2023, score 2024), sealed-guard check

Research only: nothing here touches config, registry, ledgers or runtime state.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from nf_common import OUT, REPO, SealedError, file_sha256, read_json, write_json
from nf_elo import GRID_HOME, GRID_K, GRID_REGRESS, EloParams, fit_scale, walk
from nf_eval import SUBSET_DEFINITIONS, score_rows
from nf_frame import MANIFEST, Game, load_frame, snapshot_command

ESPN_LINES = REPO / "data" / "research" / "ncaaf_lab_261127" / "inputs" / "espn_lines.jsonl"
FIT_SEASONS = tuple(range(2017, 2024))  # 2016 is the rating burn-in
VALIDATION_SEASON = 2024


def lined_event_ids() -> tuple[set[str], str]:
    """Events with an ESPN consensus close, seasons <= 2024 only (rows of later seasons are dropped at parse)."""
    ids: set[str] = set()
    with ESPN_LINES.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if int(r.get("season_year") or 9999) > VALIDATION_SEASON:
                continue
            sel = r.get("selected") or {}
            if sel.get("home_spread_line") is not None:
                ids.add(str(r["event_id"]))
    return ids, file_sha256(ESPN_LINES)


def _rows(
    games: list[Game], preds: dict[str, dict[str, Any]], scale: float, lined: set[str]
) -> list[dict[str, Any]]:
    rows = []
    for g in games:
        p = preds[g.event_id]
        assert g.home_score is not None and g.away_score is not None
        rows.append(
            {
                "event_id": g.event_id,
                "season": g.season,
                "game_class": g.game_class,
                "min_gp": p["min_gp"],
                "week": g.week,
                "postseason": g.postseason,
                "lined": g.event_id in lined,
                "margin": g.home_score - g.away_score,
                "total": g.total,
                "proj_margin": scale * p["diff"],
                "proj_total": p["total_base"],
                "p_home": p["p_home"],
            }
        )
    return rows


def tracer() -> int:
    frame = load_frame()
    lined, lines_sha = lined_event_ids()
    scored = [g for g in frame.games if g.final and g.in_universe and 2017 <= g.season <= VALIDATION_SEASON]
    grid: list[dict[str, Any]] = []
    best: tuple[float, EloParams, float] | None = None
    for k in GRID_K:
        for home in GRID_HOME:
            for reg in GRID_REGRESS:
                params = EloParams(k, home, reg)
                preds = walk(frame, params, scored)
                fit = [g for g in scored if g.season in FIT_SEASONS]
                diffs = [preds[g.event_id]["diff"] for g in fit]
                margins = [g.home_score - g.away_score for g in fit]  # type: ignore[operator]
                scale = fit_scale(diffs, margins)
                mae = sum(abs(m - scale * d) for d, m in zip(diffs, margins, strict=True)) / len(fit)
                grid.append(
                    {
                        "k": k,
                        "home": home,
                        "regress": reg,
                        "scale_points_per_elo": scale,
                        "mae_2017_2023": mae,
                    }
                )
                if best is None or mae < best[0]:
                    best = (mae, params, scale)
    assert best is not None
    _, params, scale = best
    preds = walk(frame, params, scored)
    val_games = [g for g in scored if g.season == VALIDATION_SEASON]
    metrics_2024 = score_rows(_rows(val_games, preds, scale, lined))
    # The 2025 metric path must refuse without a token. A stub row (season only, no outcome values) is enough
    # because the guard reads the season key before anything else.
    refused = 0
    for stub_season in (2025, 2026, None):
        try:
            score_rows([{"season": stub_season, "event_id": "stub"}])
        except SealedError:
            refused += 1
    if refused != 3:
        print("FAIL: the sealed guard did not refuse a 2025/2026/missing-season call")
        return 1
    manifest = read_json(MANIFEST)
    result = {
        "model": "plain margin Elo baseline (tracer)",
        "snapshot_sha256": manifest["snapshot_sha256"],
        "espn_lines_sha256": lines_sha,
        "splits": {
            "burn_in": [2016],
            "fit_and_grid_selection": [FIT_SEASONS[0], FIT_SEASONS[-1]],
            "validation": VALIDATION_SEASON,
            "sealed_not_scored": [2025, 2026],
        },
        "chosen": {
            "k": params.k,
            "home_elo_points": params.home,
            "regress_toward_class_mean": params.regress,
            "scale_points_per_elo": scale,
        },
        "grid": grid,
        "baseline_total": "mean total of every admitted game in the trailing 365 days",
        "win_probability": "logistic Elo curve, 400-point scale, home edge zeroed on neutral sites",
        "n_scored_2024": len(val_games),
        "metrics_2024": metrics_2024,
        "subset_definitions": SUBSET_DEFINITIONS,
        "sealed_guard_refusals": {"2025": True, "2026": True, "missing_season": True},
        "convention": "margin and bias are actual minus projected, home perspective",
    }
    write_json(OUT / "tracer_elo_2024.json", result)
    print(f"tracer written; chosen {params}, scale {scale:.5f}, 2024 all: {metrics_2024['all']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["snapshot", "tracer"])
    args = ap.parse_args(argv)
    if args.command == "snapshot":
        return snapshot_command()
    return tracer()


if __name__ == "__main__":
    sys.exit(main())
