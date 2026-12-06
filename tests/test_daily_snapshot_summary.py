"""The Daily's quote-archive read-back survives the unreadable line a killed capture leaves behind."""

import json
import logging

from model_prediction.cli.daily import _snapshot_archive_summary


def _row(market_type: str, ask: float | None = 0.55) -> str:
    return json.dumps({"market_type": market_type, "long": {"ask": ask}, "short": {"ask": 0.47}})


def test_unreadable_lines_are_skipped_counted_and_logged(tmp_path, caplog) -> None:
    path = tmp_path / "polymarket_snapshots.jsonl"
    path.write_bytes(
        "\n".join(
            [
                _row("moneyline"),
                '{"market_type":"spread","long":{"as',  # killed mid-write
                _row("spread", ask=None),
                "",
                "7",
                _row("total"),
            ]
        ).encode("utf-8")
        + b"\n\x00\x00\xff\n"  # zero fill or a flipped bit, not even UTF-8
        + b'{"market_type":"tot'  # torn last line
    )

    with caplog.at_level(logging.WARNING, logger="model_prediction.cli"):
        summary = _snapshot_archive_summary(path)

    assert summary == {
        "snapshots": 3,
        "moneyline_snapshots": 1,
        "spread_snapshots": 1,
        "total_snapshots": 1,
        "with_executable_bbo": 2,
        "unreadable_lines": 4,
    }
    assert "skipped 4 unreadable line(s)" in caplog.text


def test_clean_archive_keeps_the_report_shape(tmp_path, caplog) -> None:
    path = tmp_path / "polymarket_snapshots.jsonl"
    path.write_text(f"{_row('moneyline')}\n", encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger="model_prediction.cli"):
        summary = _snapshot_archive_summary(path)

    assert summary == {
        "snapshots": 1,
        "moneyline_snapshots": 1,
        "spread_snapshots": 0,
        "total_snapshots": 0,
        "with_executable_bbo": 1,
    }
    assert caplog.text == ""
