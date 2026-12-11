"""Model-workbook settlements are journaled under ``defer_model_ledger_writes`` and folded once.

``ModelLedger.settle_event`` read and rewrote a whole per-model workbook for every graded pick (2.5 s to read and
3 to 11 s to write for the 7,900-row NCAAB spread workbook; 5 to 16 s a pick in the 2026-12-06 settlement logs).
Under the deferral it now appends the changed fields of each settled row to an fsync'd journal, readers merge it,
and the workbook is written once when the outermost deferral exits. These tests pin that nothing a caller or a
reader can observe changes, and that a crash between the journal and the fold loses nothing.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import zipfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from model_prediction import model_ledger as ml
from model_prediction.model_ledger import (
    SETTLE_JOURNAL_SUFFIX,
    SPOOL_SUFFIX,
    ModelLedger,
    defer_model_ledger_writes,
    flush_pending_model_ledgers,
)

_T0 = datetime(2026, 12, 6, 15, 0, tzinfo=UTC)


@pytest.fixture(autouse=True)
def _no_leaked_deferral():
    yield
    assert not ml._model_ledger_writes_deferred()


def _record(event_id: str, selection: str = "home", line: float = -3.5, **extra) -> dict:
    return {
        "model_id": "m1",
        "model_version": "v1",
        "event_id": event_id,
        "market_type": "spread",
        "selection": selection,
        "line": line,
        "model_probability": 0.6,
        "observed_at_utc": "2026-12-06T12:00:00Z",
        "status": "open",
        **extra,
    }


def _key(event_id: str, selection: str = "home", line: float = -3.5):
    return ml._event_settlement_key(_record(event_id, selection, line))


def _workbook_rows(path: Path) -> list[dict[str, str]]:
    return ml._read_predictions(path)


# ---------------------------------------------------------------------------- differential, old path vs deferral


def _ops(seed: int) -> list[tuple]:
    """A random but replayable sequence of appends and settlements over a handful of contracts."""
    rng = random.Random(seed)
    contracts = [(f"e{i}", sel, line) for i in range(4) for sel, line in (("home", -3.5), ("away", 3.5))]
    ops: list[tuple] = []
    counter = 0
    for _ in range(34):
        event, selection, line = rng.choice(contracts)
        if rng.random() < 0.5:
            counter += 1
            status = rng.choice(["open", "open", "open", "failed"])
            ops.append(("append", f"p{counter:03d}", _record(event, selection, line, status=status)))
        else:
            ops.append(
                (
                    "settle",
                    (event, selection, line),
                    {
                        "result": rng.choice(["win", "loss", "push"]),
                        "closing_price": rng.choice([None, 0.52, 0.4875]),
                        "pnl_units": rng.choice([None, 0.9, -1.0]),
                        "probability_clv": rng.choice([None, 0.013, -0.02]),
                    },
                )
            )
    return ops


def _run(path: Path, ops: list[tuple], *, deferred: bool):
    """Apply ops; returns (per-op return values, per-op reader snapshots, final workbook rows)."""
    ledger = ModelLedger(path)
    returns: list = []
    snapshots: list = []
    clock = iter(_T0 + timedelta(seconds=i) for i in range(1000))

    def apply() -> None:
        for op in ops:
            if op[0] == "append":
                returns.append(ledger.append_prediction(op[2], prediction_id=op[1]))
            else:
                event, selection, line = op[1]
                returns.append(
                    ledger.settle_event(_key(event, selection, line), settled_at=next(clock), **op[2])
                )
            snapshots.append(ledger.rows())

    if deferred:
        with defer_model_ledger_writes():
            apply()
    else:
        apply()
    return returns, snapshots, (_workbook_rows(path) if path.exists() else [])


@pytest.mark.parametrize("seed", range(8))
def test_deferred_settlements_are_indistinguishable_from_immediate_ones(tmp_path, seed) -> None:
    ops = _ops(seed)
    old = _run(tmp_path / "old" / "m1.xlsx", ops, deferred=False)
    new = _run(tmp_path / "new" / "m1.xlsx", ops, deferred=True)
    assert new[0] == old[0], "return value of every append and settle_event"
    assert new[1] == old[1], "what a reader sees after every operation"
    assert new[2] == old[2], "the workbook once the deferral exits"
    assert any(op[0] == "settle" for op in ops) and any(row["status"] == "settled" for row in old[2])
    new_ledger = ModelLedger(tmp_path / "new" / "m1.xlsx")
    assert not new_ledger.spool_path.exists() and not new_ledger.settle_journal_path.exists()


# ---------------------------------------------------------------------------------------------- batching


def test_many_settlements_cost_one_workbook_read_and_one_write(tmp_path, monkeypatch) -> None:
    ledger = ModelLedger(tmp_path / "m1.xlsx")
    for i in range(6):
        ledger.append_prediction(_record(f"e{i}"), prediction_id=f"p{i}")
    reads, writes = [], []
    real_read, real_write = ml._read_predictions, ml._write_predictions_atomic
    monkeypatch.setattr(ml, "_read_predictions", lambda path: (reads.append(1), real_read(path))[1])
    monkeypatch.setattr(
        ml, "_write_predictions_atomic", lambda path, rows: (writes.append(1), real_write(path, rows))[1]
    )
    with defer_model_ledger_writes():
        for i in range(6):
            settled = ledger.settle_event(_key(f"e{i}"), result="win", pnl_units=0.9, settled_at=_T0)
            assert [row["prediction_id"] for row in settled] == [f"p{i}"]
        assert writes == [], "no workbook rewrite while the deferral is open"
        assert ledger.settle_journal_path.exists()
    assert len(writes) == 1 and len(reads) <= 2
    assert {row["status"] for row in _workbook_rows(ledger.path)} == {"settled"}
    assert not ledger.settle_journal_path.exists()


def test_without_a_deferral_the_settlement_is_written_at_once(tmp_path) -> None:
    ledger = ModelLedger(tmp_path / "m1.xlsx")
    ledger.append_prediction(_record("e1"), prediction_id="p1")
    ledger.settle_event(_key("e1"), result="win", settled_at=_T0)
    assert [row["status"] for row in _workbook_rows(ledger.path)] == ["settled"]
    assert not ledger.settle_journal_path.exists()


def test_a_row_appended_after_a_journaled_settlement_stays_open(tmp_path) -> None:
    """The journal names rows, not contracts: a later re-forecast of the same contract is not graded by it."""
    for deferred in (False, True):
        path = tmp_path / str(deferred) / "m1.xlsx"
        ops = [
            ("append", "p1", _record("e1")),
            (
                "settle",
                ("e1", "home", -3.5),
                {"result": "win", "closing_price": None, "pnl_units": 1.0, "probability_clv": None},
            ),
            ("append", "p2", _record("e1")),
        ]
        _, _, rows = _run(path, ops, deferred=deferred)
        assert {row["prediction_id"]: row["status"] for row in rows} == {"p1": "settled", "p2": "open"}


# ------------------------------------------------------------------------------------- crash and replay


_CRASH_SCRIPT = """
import sys
from datetime import UTC, datetime
from pathlib import Path
from model_prediction import model_ledger as ml
path = Path(sys.argv[1])
ledger = ml.ModelLedger(path)
with ml.defer_model_ledger_writes():
    key = ml._event_settlement_key({"event_id": "e1", "market_type": "spread", "line": -3.5,
                                    "model_version": "v1", "selection": "home"})
    ledger.settle_event(key, result="win", pnl_units=0.9, closing_price=0.5,
                        settled_at=datetime(2026, 12, 6, 15, 0, tzinfo=UTC))
    sys.stdout.write("journaled\\n")
    sys.stdout.flush()
    import os
    os._exit(7)  # no exit handler, no flush: a killed process
"""


def test_a_process_killed_after_the_journal_loses_nothing(tmp_path) -> None:
    ledger = ModelLedger(tmp_path / "m1.xlsx")
    ledger.append_prediction(_record("e1"), prediction_id="p1")
    reference = ModelLedger(tmp_path / "ref" / "m1.xlsx")
    reference.append_prediction(_record("e1"), prediction_id="p1")
    reference.settle_event(_key("e1"), result="win", pnl_units=0.9, closing_price=0.5, settled_at=_T0)

    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(p for p in sys.path if p),
        "MODEL_PREDICTION_SKIP_DOTENV": "1",
    }
    done = subprocess.run(
        [sys.executable, "-c", _CRASH_SCRIPT, str(ledger.path)],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 7 and "journaled" in done.stdout, done.stderr
    assert [row["status"] for row in _workbook_rows(ledger.path)] == ["open"], (
        "the workbook was never rewritten"
    )
    assert ledger.settle_journal_path.exists()

    assert ModelLedger(ledger.path).rows() == reference.rows(), "the next reader sees the settlement"
    assert flush_pending_model_ledgers(tmp_path) == 0
    assert _workbook_rows(ledger.path) == _workbook_rows(reference.path)
    assert not ledger.settle_journal_path.exists()


def test_a_journal_replayed_after_its_fold_changes_nothing(tmp_path) -> None:
    ledger = ModelLedger(tmp_path / "m1.xlsx")
    ledger.append_prediction(_record("e1"), prediction_id="p1")
    with defer_model_ledger_writes():
        ledger.settle_event(_key("e1"), result="win", pnl_units=0.9, settled_at=_T0)
        journal = ledger.settle_journal_path.read_text(encoding="utf-8")
    folded = _workbook_rows(ledger.path)
    assert folded[0]["status"] == "settled" and not ledger.settle_journal_path.exists()

    ledger.settle_journal_path.write_text(journal, encoding="utf-8")  # the unlink after the replace never ran
    assert ledger.rows() == folded
    # ...and it cannot undo a later correction of the same row either.
    ledger.repair_events_from_canonical(
        {_key("e1"): {"result": "loss", "pnl_units": -1.0}}, correction_reason="test correction"
    )
    ledger.settle_journal_path.write_text(journal, encoding="utf-8")
    assert [(row["status"], row["result"]) for row in ledger.rows()] == [("settled", "loss")]


def test_a_torn_journal_line_is_ignored_and_later_entries_survive(tmp_path) -> None:
    ledger = ModelLedger(tmp_path / "m1.xlsx")
    for i in (1, 2):
        ledger.append_prediction(_record(f"e{i}"), prediction_id=f"p{i}")
    with defer_model_ledger_writes():
        ledger.settle_event(_key("e1"), result="win", settled_at=_T0)
        with ledger.settle_journal_path.open("a", encoding="utf-8") as handle:
            handle.write('{"id": "p2", "bef')  # killed mid-append: no trailing newline
        ledger.settle_event(_key("e2"), result="loss", settled_at=_T0)
        assert {row["prediction_id"]: row["status"] for row in ledger.rows()} == {
            "p1": "settled",
            "p2": "settled",
        }
    assert {row["prediction_id"]: row["result"] for row in _workbook_rows(ledger.path)} == {
        "p1": "win",
        "p2": "loss",
    }


def test_a_leftover_journal_is_folded_by_the_recovery_sweep(tmp_path) -> None:
    ledger = ModelLedger(tmp_path / "m1.xlsx")
    ledger.append_prediction(_record("e1"), prediction_id="p1")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ModelLedger, "flush_pending", lambda self: (_ for _ in ()).throw(OSError("crash")))
        with defer_model_ledger_writes():
            ledger.settle_event(_key("e1"), result="win", settled_at=_T0)
    assert ledger.settle_journal_path.exists()
    assert [row["status"] for row in _workbook_rows(ledger.path)] == ["open"]
    flush_pending_model_ledgers(tmp_path)
    assert [row["status"] for row in _workbook_rows(ledger.path)] == ["settled"]
    assert not ledger.settle_journal_path.exists()


def test_the_journal_is_never_mistaken_for_a_workbook(tmp_path) -> None:
    assert not SETTLE_JOURNAL_SUFFIX.endswith(".xlsx") and SETTLE_JOURNAL_SUFFIX != SPOOL_SUFFIX
    ledger = ModelLedger(tmp_path / "m1.xlsx")
    ledger.append_prediction(_record("e1"), prediction_id="p1")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ModelLedger, "flush_pending", lambda self: (_ for _ in ()).throw(OSError("crash")))
        with defer_model_ledger_writes():
            ledger.settle_event(_key("e1"), result="win", settled_at=_T0)
    assert [p.name for p in tmp_path.glob("*.xlsx")] == ["m1.xlsx"]


def test_settling_an_already_settled_row_journals_only_the_fields_it_fills(tmp_path) -> None:
    ledger = ModelLedger(tmp_path / "m1.xlsx")
    ledger.append_prediction(_record("e1"), prediction_id="p1")
    ledger.settle_event(_key("e1"), result="win", pnl_units=0.9, settled_at=_T0)
    with defer_model_ledger_writes():
        again = ledger.settle_event(
            _key("e1"), result="win", closing_price=0.55, probability_clv=0.01, settled_at=_T0
        )
        assert [row["closing_price"] for row in again] == ["0.550000"]
        entry = json.loads(ledger.settle_journal_path.read_text(encoding="utf-8").splitlines()[0])
        assert set(entry["after"]) == {"closing_price", "probability_clv"}
    row = _workbook_rows(ledger.path)[0]
    assert (row["closing_price"], row["probability_clv"], row["pnl_units"]) == (
        "0.550000",
        "0.010000",
        "0.9000",
    )


# ------------------------------------------------------------------------------------------ the writer


def _reference_write_predictions(path: Path, rows: list[dict[str, str]]) -> None:
    """``_write_predictions_atomic`` before the body style was registered once (per-cell font), verbatim."""
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill
    from openpyxl.utils import get_column_letter

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = ml.SHEET_NAME
    sheet.freeze_panes = "A2"
    header_fill = PatternFill("solid", fgColor="1F4E78")
    header_font = Font(name="Aptos", size=10, bold=True, color="FFFFFF")
    body_font = Font(name="Aptos", size=10, color="1F2937")
    for column_index, field in enumerate(ml.FIELDNAMES, start=1):
        cell = sheet.cell(row=1, column=column_index, value=field)
        cell.fill = header_fill
        cell.font = header_font
        sheet.column_dimensions[get_column_letter(column_index)].width = max(14, min(40, len(field) + 2))
    for row_index, row in enumerate(rows, start=2):
        for column_index, field in enumerate(ml.FIELDNAMES, start=1):
            cell = sheet.cell(row=row_index, column=column_index, value=row.get(field, "") or "")
            cell.font = body_font
    sheet.auto_filter.ref = f"A1:{get_column_letter(len(ml.FIELDNAMES))}{max(1, len(rows) + 1)}"
    workbook.save(path)


def test_the_workbook_bytes_are_unchanged_by_registering_the_body_style_once(tmp_path) -> None:
    ledger = ModelLedger(tmp_path / "src.xlsx")
    for i in range(5):
        ledger.append_prediction(_record(f"e{i}", model_probability=0.5 + i / 100), prediction_id=f"p{i}")
    ledger.settle_event(_key("e1"), result="win", pnl_units=0.9, closing_price=0.5, settled_at=_T0)
    rows = ledger.rows() + [dict.fromkeys(ml.FIELDNAMES, "")]  # a blank-valued row exercises the `or ""` path
    new_path, old_path = tmp_path / "new.xlsx", tmp_path / "old.xlsx"
    ml._write_predictions_atomic(new_path, rows)
    _reference_write_predictions(old_path, rows)
    with zipfile.ZipFile(new_path) as new, zipfile.ZipFile(old_path) as old:
        assert sorted(new.namelist()) == sorted(old.namelist())
        differing = [n for n in old.namelist() if n != "docProps/core.xml" and new.read(n) != old.read(n)]
    assert differing == []
