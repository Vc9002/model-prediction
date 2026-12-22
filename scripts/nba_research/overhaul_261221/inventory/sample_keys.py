"""Print top-level and nested keys of the first N JSONL records of each NBA data file (read-only sampler)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path("E:/MP")
FILES = {
    "espn_lines": "data/research/nba_v10/espn_odds/espn_lines.jsonl",
    "closing": "data/research/nba_v10/closing_lines/nba_closing_lines_2007_2026.jsonl",
    "open_close": "data/research/nba_v10/closing_lines/nba_open_close_2025_26.jsonl",
    "games_all": "data/historical/nba_games_all.jsonl",
    "scoreboard": "data/research/nba_v10/games/scoreboard_index.jsonl",
    "team_box": "data/research/nba_v10/games/team_box.jsonl",
    "player_box": "data/research/nba_v10/games/player_box.jsonl",
    "box_games": "data/research/nba_v10/player/box_games.jsonl",
    "injury_index": "data/research/nba_v10/player/injury_index.jsonl",
    "features": "data/research/nba_v10/player/features.jsonl",
}


def shape(v, depth=0):
    if isinstance(v, dict):
        if depth >= 2:
            return f"{{...{len(v)} keys}}"
        return {k: shape(x, depth + 1) for k, x in list(v.items())[:40]}
    if isinstance(v, list):
        if not v:
            return "[]"
        return [f"list[{len(v)}]", shape(v[0], depth + 1)]
    if isinstance(v, str):
        return "str:" + v[:60]
    return repr(v)[:60]


def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    which = sys.argv[2:] or list(FILES)
    for name in which:
        p = ROOT / FILES[name]
        print("=====", name, p.stat().st_size, "bytes")
        with p.open("r", encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                if i >= n:
                    break
                rec = json.loads(line)
                print(json.dumps(shape(rec), indent=1)[:3000])


if __name__ == "__main__":
    main()
