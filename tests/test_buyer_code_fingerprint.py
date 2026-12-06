"""buyer_capture._code_sha1 must fingerprint the modules split out of auto_executor / auto_buyer_ledger.

Generated together with the module split: the original file alone no longer holds the logic a replay re-runs.
"""

from __future__ import annotations

import hashlib
from importlib import import_module
from pathlib import Path

import pytest

from model_prediction.portfolio import buyer_capture

SPLIT = {
    "model_prediction.portfolio.auto_buyer_ledger": (
        "model_prediction.portfolio.auto_buyer_ledger_exchange",
        "model_prediction.portfolio.auto_buyer_ledger_fees",
        "model_prediction.portfolio.auto_buyer_ledger_resting",
        "model_prediction.portfolio.auto_buyer_ledger_results",
        "model_prediction.portfolio.auto_buyer_ledger_rows",
    ),
    "model_prediction.portfolio.auto_executor": (
        "model_prediction.portfolio.auto_executor_cohorts",
        "model_prediction.portfolio.auto_executor_config",
        "model_prediction.portfolio.auto_executor_constants",
        "model_prediction.portfolio.auto_executor_guards",
        "model_prediction.portfolio.auto_executor_state_io",
    ),
}


def _files(module_name: str) -> list[Path]:
    return [Path(str(import_module(module_name).__file__))] + [
        Path(str(import_module(p).__file__)) for p in sorted(SPLIT[module_name])
    ]


@pytest.fixture(autouse=True)
def _fresh_cache():
    buyer_capture._code_sha1.cache_clear()
    yield
    buyer_capture._code_sha1.cache_clear()


@pytest.mark.parametrize("module_name", sorted(SPLIT))
def test_fingerprint_covers_the_original_and_every_split_module(module_name: str) -> None:
    files = _files(module_name)
    digest = hashlib.sha1()
    for f in files:
        digest.update(f.read_bytes())
    assert buyer_capture._code_sha1(module_name) == digest.hexdigest()[:12]
    assert buyer_capture._code_sha1(module_name) != hashlib.sha1(files[0].read_bytes()).hexdigest()[:12]
    assert dict(buyer_capture._SPLIT_PARTS)[module_name] == tuple(sorted(SPLIT[module_name]))


@pytest.mark.parametrize("module_name", sorted(SPLIT))
def test_every_sibling_split_file_is_listed(module_name: str) -> None:
    """A new `<module>_*.py` next to the original must be added to _SPLIT_PARTS (and to SPLIT here)."""
    package, stem = module_name.rsplit(".", 1)
    original = Path(str(import_module(module_name).__file__))
    on_disk = {f"{package}.{p.stem}" for p in original.parent.glob(f"{stem}_*.py")}
    assert on_disk == set(buyer_capture._SPLIT_PARTS[module_name])


@pytest.mark.parametrize("module_name", sorted(SPLIT))
def test_changing_a_split_module_changes_the_fingerprint(module_name: str, monkeypatch) -> None:
    base = buyer_capture._code_sha1(module_name)
    target = Path(str(import_module(min(SPLIT[module_name])).__file__))
    real = Path.read_bytes

    def fake(self: Path) -> bytes:
        data = real(self)
        return data + b"# changed" if self == target else data

    monkeypatch.setattr(Path, "read_bytes", fake)
    buyer_capture._code_sha1.cache_clear()
    assert buyer_capture._code_sha1(module_name) != base
