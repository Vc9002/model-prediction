import json
import os

from model_prediction.dashboard.backtests import _load_snapshot_file


def test_rows_appended_under_a_held_mtime_are_read_again(tmp_path) -> None:
    path = tmp_path / "polymarket_snapshots.jsonl"
    path.write_text(json.dumps({"market_slug": "a"}) + "\n", encoding="utf-8")
    held = path.stat().st_mtime_ns
    assert [r["market_slug"] for r in _load_snapshot_file(path)] == ["a"]

    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"market_slug": "b"}) + "\n")
    os.utime(path, ns=(held, held))

    assert [r["market_slug"] for r in _load_snapshot_file(path)] == ["a", "b"]
