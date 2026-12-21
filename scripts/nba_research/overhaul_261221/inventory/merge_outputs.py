"""Merge section parts into data_inventory.json and DATA_INVENTORY.md.

Reads only the scratchpad parts written by s_*.py and writes two files under
E:/MP/outputs/nba/overhaul_261221/inventory. No model work, no DB writes.

Run from E:\\MP:
  PYTHONPATH="src;." OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/Scripts/python.exe \
      scripts/nba_research/overhaul_261221/inventory/merge_outputs.py
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import OUT_DIR, read_part


def table(headers: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for r in rows:
        out.append("| " + " | ".join("-" if v is None else str(v) for v in r) + " |")
    return "\n".join(out)


def per_season_table(title: str, ps: dict) -> str:
    """Generic table from a {season: {field: value}} mapping (fields taken as found)."""
    if not ps:
        return f"_{title}: no per-season data in part file_\n"
    seasons = sorted(ps)
    fields: list[str] = []
    for s in seasons:
        for k in ps[s] if isinstance(ps[s], dict) else {}:
            if k not in fields:
                fields.append(k)
    rows = [[s] + [ps[s].get(f) if isinstance(ps[s], dict) else ps[s] for f in fields] for s in seasons]
    return f"**{title}**\n\n" + table(["season"] + fields, rows) + "\n"


def main() -> None:
    A = read_part("A_games_all")
    B = read_part("B_closing")
    CD = read_part("C_D_espn_lines")
    E = read_part("E_games_dir")
    F = read_part("F_player")
    H = read_part("H_market")
    G = {
        n: read_part(f"G_{n}")
        for n in (
            "ml_v13_dataset",
            "ml_v13_stage3",
            "spread_v13_dataset",
            "total_v14_dataset",
            "pure_v14_unified",
        )
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {
        "A_games_all": A,
        "B_closing": B,
        "C_D_espn_lines": CD,
        "E_games_dir": E,
        "F_player": F,
        "G_caches": G,
        "H_market": H,
        "scope": {"season": "start year, Oct 1 boundary", "sealed": "tips >= 2026-12-04T00:00Z: counts only"},
    }
    (OUT_DIR / "data_inventory.json").write_text(json.dumps(bundle, indent=1, default=str), encoding="utf-8")

    parts: list[str] = []
    parts.append("# NBA data inventory (overhaul_261221)\n")
    parts.append(
        "Read-only inventory. No model trained, fitted, scored or evaluated. Sealed rule: tips on or after 2026-12-04T00:00Z appear as counts only.\n"
    )
    parts.append(
        "Season = start year (Oct 1 boundary). Scripts: `scripts/nba_research/overhaul_261221/inventory/s_*.py`.\n"
    )

    parts.append("## A. data/historical/nba_games_all.jsonl (s_games.py)\n")
    parts.append(
        f"Rows {A['n_rows']}; unique event_ids {A['unique_event_ids']}; duplicates {A['duplicate_event_ids']}. "
        f"Tip range {A['first_tip_utc']} to {A['last_tip_utc']}.\n"
    )
    parts.append("Keys (presence counts): " + json.dumps(A["keys"]) + "\n")
    parts.append(
        "status: "
        + json.dumps(A["status_counts"])
        + "; league: "
        + json.dumps(A["league_counts"])
        + "; competition_type: "
        + json.dumps(A["competition_type_counts"])
        + "\n"
    )
    parts.append(per_season_table("season_type by season", A["season_type_by_season"]))

    parts.append("## B. Closing-line files (s_games.py)\n")
    cl = B["closing_lines_2007_2026"]
    parts.append(f"nba_closing_lines_2007_2026.jsonl: {cl['rows']} rows. Keys: {', '.join(cl['keys'])}.\n")
    parts.append("Other B sections: " + ", ".join(k for k in B if k != "closing_lines_2007_2026") + "\n")

    parts.append("## C. ESPN line archive, espn_lines.jsonl (s_espn.py)\n")
    parts.append(
        f"Rows {CD['rows']}; tip range {CD['tip_range_utc']}; fetched {CD['fetched_range_utc']}. "
        f"Season types {json.dumps(CD['season_type_counts'])}. Unverified-clock items: {len(CD['unverified_clock_items'])}.\n"
    )
    parts.append("Keys: " + ", ".join(CD["keys"]) + "\n")
    parts.append("Providers (all records): " + json.dumps(CD["provider_name_counts_all_records"]) + "\n")
    parts.append(per_season_table("per season (unsealed)", CD["per_season"]["unsealed"]))
    parts.append(per_season_table("sealed rows (count only)", CD["per_season"]["sealed_rows"]))

    parts.append("## D. Teamrankings T-60 stamps (s_espn.py)\n")
    parts.append(per_season_table("spread T-60 stamps", CD["t60_by_season"]["spread"]))
    parts.append(per_season_table("total T-60 stamps", CD["t60_by_season"]["total"]))

    parts.append("## E. data/research/nba_v10/games (s_games.py)\n")
    sb = E["scoreboard_index"]
    parts.append(
        "scoreboard_index keys: "
        + ", ".join(sb["keys"])
        + "; season types: "
        + json.dumps(sb["season_types"])
        + "\n"
    )
    parts.append(per_season_table("scoreboard_index per season", sb["per_season"]))
    parts.append(
        per_season_table(
            "team_box distinct events (unsealed)",
            {s: {"events": v} for s, v in E["team_box"]["distinct_events_unsealed_per_season"].items()},
        )
    )
    parts.append(
        per_season_table(
            "player_box distinct events (unsealed)",
            {s: {"events": v} for s, v in E["player_box"]["distinct_events_unsealed_per_season"].items()},
        )
    )
    parts.append("espn_boxscores: " + json.dumps(E["espn_boxscores"]) + "\n")
    parts.append("espn_plays: " + json.dumps(E["espn_plays"]) + "\n")

    parts.append("## F. data/research/nba_v10/player (s_player.py)\n")
    parts.append(
        "injury_index: "
        + json.dumps({k: F["injury_index"][k] for k in F["injury_index"] if k != "keys"})
        + "\n"
    )
    parts.append(per_season_table("injury index season cover", F["injury_index_season_cover"]))
    bg = F["box_games"]
    parts.append(
        "box_games: rows "
        + str(bg["rows"])
        + "; unsealed "
        + str(bg["first_date_unsealed"])
        + " to "
        + str(bg["last_date_unsealed"])
        + "; sources "
        + json.dumps(bg["box_source_counts"])
        + "\n"
    )
    parts.append(
        per_season_table("injury PIT coverage (unsealed)", bg["injury_pit_coverage_unsealed_per_season"])
    )
    ft = F["features"]
    parts.append(
        "features: rows "
        + str(ft["rows"])
        + "; variants "
        + json.dumps(ft["variant_keys"])
        + "; meta "
        + json.dumps(F["features_meta"])
        + "\n"
    )

    parts.append("## G. Model caches (s_caches.py)\n")
    for name, g in G.items():
        parts.append(f"- {name}: " + json.dumps(g, default=str)[:600] + " ...\n")

    parts.append("## H. market_quotes.db, read-only (s_market.py)\n")
    parts.append("Columns: " + ", ".join(H["market_quotes_columns"]) + "\n")
    parts.append(
        table(
            ["month", "market", "rows", "distinct event_ids", "min observed", "max observed"],
            [
                [
                    r["month"],
                    r["market"],
                    r["rows"],
                    r["distinct_event_ids"],
                    r["min_observed"],
                    r["max_observed"],
                ]
                for r in H["nba_rows_by_month_market"]
            ],
        )
        + "\n"
    )
    parts.append(
        "Distinct NBA market event_ids: "
        + str(H["nba_distinct_event_ids_total"])
        + "; matching ESPN archive ids: "
        + str(H["market_event_ids_matching_espn_archive"])
        + "\n"
    )
    parts.append(
        "ESPN tip games in archive: "
        + str(H["espn_tip_games_in_archive"])
        + " (2026-27: "
        + str(H["espn_tip_games_2026_27"])
        + ")\n"
    )
    parts.append(
        "Captures 60-90 min pre-tip by tip month: "
        + json.dumps(H["games_with_capture_T60_T90_by_tip_month"])
        + "\n"
    )
    parts.append("Consensus capture folders: " + json.dumps(H["espn_consensus_capture_folders"]) + "\n")

    parts.append("## Not read / limits\n")
    parts.append(
        "- outputs/nba/ML_VS_LADDER_FORWARD.md and research/nba_dec26_accuracy*: not opened (excluded).\n"
        "- espn_boxscores and espn_plays: sampled by name only, not walked.\n"
        "- injury_reports/pdfs and injury_reports/reports: not inspected.\n"
        "- boxscore_progress.json, scoreboard_progress.json, data/research/nba_v10/player/fits: not opened.\n"
    )

    (OUT_DIR / "DATA_INVENTORY.md").write_text("\n".join(parts), encoding="utf-8")
    print("wrote", OUT_DIR / "data_inventory.json")
    print("wrote", OUT_DIR / "DATA_INVENTORY.md")


if __name__ == "__main__":
    main()
