"""The fast model-ledger workbook reader and writer are the openpyxl ones, only cheaper.

``model_ledger._write_predictions_atomic`` writes the body rows as XML text and ``_read_predictions`` parses that
text back (daily-run speed-up, 2026-12-13). Both must agree with the openpyxl code they replace on every value
they accept, and hand anything else to it. The unzipped parts of the workbook are compared (not the zip bytes:
the archive and ``docProps/core.xml`` carry timestamps).
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest
from openpyxl import Workbook
from openpyxl.cell.cell import IllegalCharacterError

from model_prediction import model_ledger as ml

_NASTY = [
    "",
    " ",
    "  leading",
    "trailing  ",
    "a&b",
    "<tag>",
    "a>b",
    "tab\there",
    "line\nbreak",
    "cr\rhere",
    "crlf\r\nx",
    "café",
    "中文",
    "emoji \U0001f600",
    "&amp;",
    "&#13;",
    "_x000D_",
    "'single'",
    '"double"',
    "0.5",
    "00123",
    " nbsp",
    " separator",
    "\x85nel",
    "\x7fdel",
    " ",
]


def _rows(count: int = 40) -> list[dict[str, str]]:
    rows = []
    for index in range(count):
        row = {}
        for position, field in enumerate(ml.FIELDNAMES):
            row[field] = (
                _NASTY[(index * 7 + position * 3) % len(_NASTY)] if (index + position) % 3 else f"v{index}"
            )
        rows.append(row)
    rows.append(dict.fromkeys(ml.FIELDNAMES, ""))  # a blank row: skipped on read, written all the same
    return rows


def _parts(path: Path) -> dict[str, bytes]:
    with zipfile.ZipFile(path) as archive:
        return {name: archive.read(name) for name in archive.namelist() if name != "docProps/core.xml"}


def test_fast_writer_produces_the_openpyxl_workbook_parts(tmp_path: Path) -> None:
    rows = _rows()
    fast, reference = tmp_path / "fast.xlsx", tmp_path / "reference.xlsx"
    ml._write_predictions_atomic(fast, rows)
    ml._write_predictions_atomic(reference, rows, fast=False)
    assert _parts(fast) == _parts(reference)


def test_fast_writer_matches_for_a_header_only_workbook(tmp_path: Path) -> None:
    fast, reference = tmp_path / "fast.xlsx", tmp_path / "reference.xlsx"
    ml._write_predictions_atomic(fast, [])
    ml._write_predictions_atomic(reference, [], fast=False)
    assert _parts(fast) == _parts(reference)
    assert ml._read_predictions(fast) == []


def test_fast_reader_returns_what_the_openpyxl_reader_does(tmp_path: Path) -> None:
    path = tmp_path / "rows.xlsx"
    ml._write_predictions_atomic(path, _rows())
    fast = ml._read_predictions_fast(path)
    assert fast is not None
    reference = ml._read_predictions_openpyxl(path)
    assert fast == reference
    assert [list(row) for row in fast] == [list(row) for row in reference]
    assert len(reference) == len(_rows()) - 1  # the blank row is dropped by both


def test_fast_reader_also_reads_a_workbook_written_by_the_openpyxl_path(tmp_path: Path) -> None:
    path = tmp_path / "slow.xlsx"
    ml._write_predictions_atomic(path, _rows(), fast=False)
    assert ml._read_predictions_fast(path) == ml._read_predictions_openpyxl(path)


@pytest.mark.parametrize(
    "value",
    ["=SUM(A1:A2)", "#N/A", "#DIV/0!", pytest.param("x" * 40000, id="over-32767-characters")],
)
def test_values_openpyxl_types_specially_go_down_the_openpyxl_path(tmp_path: Path, value: str) -> None:
    rows = _rows(3)
    rows[1][ml.FIELDNAMES[3]] = value
    fast, reference = tmp_path / "fast.xlsx", tmp_path / "reference.xlsx"
    ml._write_predictions_atomic(fast, rows)
    ml._write_predictions_atomic(reference, rows, fast=False)
    assert _parts(fast) == _parts(reference)


def test_a_control_character_still_fails_as_it_did(tmp_path: Path) -> None:
    rows = _rows(2)
    rows[0][ml.FIELDNAMES[3]] = "bad\x01value"
    with pytest.raises(IllegalCharacterError):
        ml._write_predictions_atomic(tmp_path / "x.xlsx", rows)
    assert not (tmp_path / "x.xlsx").exists()
    assert [p for p in tmp_path.iterdir()] == []  # the temporary file is cleaned up


def _write_other_workbook(path: Path, build) -> None:
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = ml.SHEET_NAME
    build(sheet)
    workbook.save(path)


def test_reader_declines_workbooks_with_number_or_formula_cells(tmp_path: Path) -> None:
    def build(sheet) -> None:
        sheet.append(["prediction_id", "line"])
        sheet.append(["p1", 3.5])
        sheet.append(["p2", "=1+1"])

    path = tmp_path / "numbers.xlsx"
    _write_other_workbook(path, build)
    assert ml._read_predictions_fast(path) is None
    assert ml._read_predictions(path) == ml._read_predictions_openpyxl(path)


def test_reader_declines_a_second_sheet_and_a_renamed_sheet(tmp_path: Path) -> None:
    two = tmp_path / "two.xlsx"
    ml._write_predictions_atomic(two, _rows(2))
    workbook = __import__("openpyxl").load_workbook(two)
    workbook.create_sheet("Other")
    workbook.save(two)
    assert ml._read_predictions_fast(two) is None
    assert ml._read_predictions(two) == ml._read_predictions_openpyxl(two)

    renamed = tmp_path / "renamed.xlsx"

    def build(sheet) -> None:
        sheet.title = "Elsewhere"
        sheet.append(["prediction_id"])

    workbook = Workbook()
    workbook.active.title = "Elsewhere"
    workbook.active.append(["prediction_id"])
    workbook.save(renamed)
    assert ml._read_predictions_fast(renamed) is None
    with pytest.raises(ValueError, match="missing required worksheet"):
        ml._read_predictions(renamed)


def test_reader_leaves_an_unreadable_file_to_openpyxl(tmp_path: Path) -> None:
    path = tmp_path / "broken.xlsx"
    path.write_bytes(b"not a zip")
    assert ml._read_predictions_fast(path) is None
