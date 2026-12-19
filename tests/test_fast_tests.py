from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "fast_tests.py"
_SPEC = importlib.util.spec_from_file_location("fast_tests_script", _SCRIPT)
assert _SPEC and _SPEC.loader
fast_tests = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = fast_tests
_SPEC.loader.exec_module(fast_tests)


def _write(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_maps_source_imports_scripts_and_literal_paths(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "src/model_prediction/foo/bar.py",
        "VALUE = 1\n",
    )
    _write(
        tmp_path,
        "scripts/research/one_off.py",
        "print('x')\n",
    )
    _write(
        tmp_path,
        "outputs/research/report.json",
        "{}\n",
    )
    _write(
        tmp_path,
        "tests/test_direct.py",
        "from model_prediction.foo import bar\n\n\ndef test_ok():\n    assert bar.VALUE\n",
    )
    _write(
        tmp_path,
        "tests/test_research_runner.py",
        'SCRIPT = "scripts/research/one_off.py"\n',
    )
    _write(
        tmp_path,
        "tests/research/test_report.py",
        'REPORT = "outputs/research/report.json"\n',
    )
    _write(
        tmp_path,
        "tests/test_unrelated.py",
        "from model_prediction.foo import other\n\n\ndef test_no():\n    assert other\n",
    )

    index = fast_tests.build_test_index(tmp_path)
    selected = fast_tests.map_changed_files(
        index,
        ["src/model_prediction/foo/bar.py"],
        tmp_path,
    )
    assert selected == ["tests/test_direct.py"]

    selected = fast_tests.map_changed_files(
        index,
        ["scripts/research/one_off.py"],
        tmp_path,
    )
    assert "tests/test_research_runner.py" in selected
    assert "tests/test_unrelated.py" not in selected

    selected = fast_tests.map_changed_files(
        index,
        ["outputs/research/report.json"],
        tmp_path,
    )
    assert "tests/research/test_report.py" in selected


def test_unmapped_code_change_falls_back_to_core_contract(tmp_path: Path) -> None:
    _write(tmp_path, "tests/test_ci_contracts.py", "def test_ok():\n    assert True\n")
    _write(tmp_path, "tests/test_other.py", "def test_no():\n    assert True\n")
    _write(tmp_path, "src/model_prediction/lonely.py", "X = 1\n")
    index = fast_tests.build_test_index(tmp_path)

    selected = fast_tests.map_changed_files(
        index,
        ["src/model_prediction/lonely.py"],
        tmp_path,
    )
    assert selected == ["tests/test_ci_contracts.py"]

    selected = fast_tests.map_changed_files(
        index,
        ["docs/notes.md"],
        tmp_path,
    )
    assert selected == []


def test_changed_test_file_runs_itself_and_research_paths_are_explicit(tmp_path: Path) -> None:
    _write(tmp_path, "tests/research/test_new.py", "def test_ok():\n    assert True\n")
    index = fast_tests.build_test_index(tmp_path)
    selected = fast_tests.map_changed_files(
        index,
        ["tests/research/test_new.py"],
        tmp_path,
    )
    assert selected == ["tests/research/test_new.py"]
