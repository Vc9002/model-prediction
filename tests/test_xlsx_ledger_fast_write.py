"""``write_xlsx_rows_atomic`` writes rows 3.. as XML text; the workbook must be the all-openpyxl one.

Daily-run speed-up (2026-12-13). The unzipped parts are compared, not the zip bytes (the archive and
``docProps/core.xml`` carry timestamps). A value the text cannot reproduce exactly must send the whole write
down the openpyxl path, which also keeps its errors.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest
from openpyxl.cell.cell import IllegalCharacterError

from model_prediction import xlsx_ledger
from model_prediction.ledger import FIELDNAMES
from model_prediction.xlsx_ledger import read_xlsx_rows, write_xlsx_rows_atomic

_TEXTS = [
    "spread",
    "  padded  ",
    "café & <b>bold</b>",
    "line\nbreak",
    "cr\rhere",
    "=not a formula",
    "emoji \U0001f600",
    "'quoted' \"double\"",
]


def _row(index: int) -> dict[str, str]:
    row = dict.fromkeys(FIELDNAMES, "")
    row.update(
        pick_id=f"p{index}",
        created_at_utc="2026-12-13T01:00:00Z",
        league="NCAAB",
        away_team=_TEXTS[index % len(_TEXTS)],
        home_team="Home State",
        market_type="spread",
        selection="away",
        line="-3.5",
        american_odds="-110" if index % 2 else "",
        decimal_odds="1.909091",
        model_probability="0.5512" if index % 3 else "",
        edge="0.0211",
        units="1.00",
        status="open" if index % 2 else "settled",
        result="win" if index % 4 == 0 else "",
        pnl_units="0.9091" if index % 4 == 0 else "",
        confidence_score="62",
        ledger_schema_version="4",
    )
    if index % 3 == 0:
        row["rationale"] = (
            f"Rationale {index}: " + _TEXTS[index % len(_TEXTS)]
        )  # narrative column: row height 36
    return row


def _parts(path: Path) -> dict[str, bytes]:
    with zipfile.ZipFile(path) as archive:
        return {name: archive.read(name) for name in archive.namelist() if name != "docProps/core.xml"}


def _slow_write(monkeypatch, path: Path, rows: list[dict[str, str]]) -> None:
    with monkeypatch.context() as patch:
        # The fast path must not even be consulted: this is the all-openpyxl write.
        patch.setattr(xlsx_ledger, "_fast_workbook_bytes", _must_not_run)
        write_xlsx_rows_atomic(path, FIELDNAMES, rows)


def _must_not_run(*_args, **_kwargs):
    raise AssertionError("the fast writer ran without fast=True")


def test_fast_write_has_the_parts_of_the_openpyxl_write(tmp_path: Path, monkeypatch) -> None:
    rows = [_row(index) for index in range(40)]
    assert xlsx_ledger._fast_workbook_bytes(FIELDNAMES, rows) is not None  # the fast path really ran
    fast, slow = tmp_path / "fast.xlsx", tmp_path / "slow.xlsx"
    write_xlsx_rows_atomic(fast, FIELDNAMES, rows, fast=True)
    _slow_write(monkeypatch, slow, rows)
    assert _parts(fast) == _parts(slow)
    assert read_xlsx_rows(fast) == read_xlsx_rows(slow)


def test_few_rows_use_the_openpyxl_write(tmp_path: Path) -> None:
    assert xlsx_ledger._fast_workbook_bytes(FIELDNAMES, [_row(0), _row(1)]) is None
    assert xlsx_ledger._fast_workbook_bytes(FIELDNAMES, []) is None


@pytest.mark.parametrize(
    ("field", "value"),
    [
        pytest.param("away_team", "#N/A", id="error-code"),  # typed as an error value by openpyxl
        pytest.param("away_team", "x" * 40000, id="over-32767-characters"),  # truncated by openpyxl
        pytest.param("line", "nan", id="nan"),  # written as an empty <v>
        pytest.param("line", "inf", id="inf"),
    ],
)
def test_values_the_text_cannot_reproduce_fall_back_to_openpyxl(
    tmp_path: Path, monkeypatch, field: str, value: str
) -> None:
    rows = [_row(index) for index in range(12)]
    rows[9][field] = value
    assert xlsx_ledger._fast_workbook_bytes(FIELDNAMES, rows) is None
    fast, slow = tmp_path / "fast.xlsx", tmp_path / "slow.xlsx"
    write_xlsx_rows_atomic(fast, FIELDNAMES, rows, fast=True)
    _slow_write(monkeypatch, slow, rows)
    assert _parts(fast) == _parts(slow)


def test_errors_are_the_ones_the_openpyxl_write_raises(tmp_path: Path) -> None:
    rows = [_row(index) for index in range(12)]
    rows[7]["away_team"] = "bad\x01text"
    with pytest.raises(IllegalCharacterError):
        write_xlsx_rows_atomic(tmp_path / "a.xlsx", FIELDNAMES, rows, fast=True)
    rows = [_row(index) for index in range(12)]
    rows[7]["line"] = "not-a-number"
    with pytest.raises(ValueError, match="could not convert"):
        write_xlsx_rows_atomic(tmp_path / "b.xlsx", FIELDNAMES, rows, fast=True)
    assert list(tmp_path.iterdir()) == []  # nothing left behind, nothing replaced


def test_a_first_row_the_fast_path_cannot_style_is_not_guessed(tmp_path: Path, monkeypatch) -> None:
    # An empty first row still styles every column in row 2, so the style ids come from it either way.
    rows = [dict.fromkeys(FIELDNAMES, "")] + [_row(index) for index in range(1, 12)]
    fast, slow = tmp_path / "fast.xlsx", tmp_path / "slow.xlsx"
    write_xlsx_rows_atomic(fast, FIELDNAMES, rows, fast=True)
    _slow_write(monkeypatch, slow, rows)
    assert _parts(fast) == _parts(slow)


def test_the_fast_write_is_opt_in(tmp_path: Path, monkeypatch) -> None:
    rows = [_row(index) for index in range(12)]
    monkeypatch.setattr(xlsx_ledger, "_fast_workbook_bytes", _must_not_run)
    write_xlsx_rows_atomic(tmp_path / "default.xlsx", FIELDNAMES, rows)
    assert len(read_xlsx_rows(tmp_path / "default.xlsx")[1]) == 12
