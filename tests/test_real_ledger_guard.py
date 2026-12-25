"""The conftest guard that keeps every test off the ledgers in this checkout's own data folder."""

from pathlib import Path

import pytest

from model_prediction.ledger import PickLedger
from model_prediction.model_ledger import ModelLedger

REAL_DATA = Path(__file__).resolve().parents[1] / "data"
# A folder that exists nowhere, so a guard that let the lock through would leave visible proof.
GUARD_ROOT = REAL_DATA / "real-ledger-guard-test"


@pytest.mark.parametrize("ledger_class", [PickLedger, ModelLedger])
def test_locking_a_real_ledger_is_refused(ledger_class, request, _real_ledger_locks_refused):
    ledger = ledger_class(GUARD_ROOT / "ncaab.xlsx")
    with pytest.raises(AssertionError) as refusal, ledger._lock():
        pass
    assert request.node.nodeid in str(refusal.value)
    assert str(ledger.lock_path) in str(refusal.value)
    assert not GUARD_ROOT.exists()
    # The refusal is also kept for teardown, which fails a test whose code swallowed it. Expected here.
    assert _real_ledger_locks_refused == [str(refusal.value)]
    _real_ledger_locks_refused.clear()


@pytest.mark.parametrize("ledger_class", [PickLedger, ModelLedger])
def test_a_ledger_in_a_temporary_folder_still_locks(ledger_class, tmp_path):
    ledger = ledger_class(tmp_path / "ncaab.xlsx")
    with ledger._lock():
        assert ledger.lock_path.is_file()


def test_a_retired_ledger_in_the_real_folder_is_left_alone():
    with PickLedger(GUARD_ROOT / "ncaab.xlsx", retired=True)._lock():
        pass
    assert not GUARD_ROOT.exists()
