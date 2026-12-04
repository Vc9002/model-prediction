"""The shared one-read guard fails closed when git cannot answer. Synthetic repositories only."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import sealed_repo_261204 as sr

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "ncaab_research" / "sealed_guard.py"
_spec = importlib.util.spec_from_file_location("ncaab_sealed_guard_under_test", SCRIPT)
sg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sg)


@pytest.fixture
def no_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    folder = tmp_path / "plain"
    folder.mkdir()
    return folder


def test_a_directory_git_cannot_answer_for_refuses_the_read(no_repo: Path) -> None:
    assert sg.read_once_refusals(no_repo, "t", ()) == ["git could not be asked about this checkout"]


def test_an_unreadable_status_counts_as_unclean(no_repo: Path) -> None:
    assert "git status could not be read" in sg.unclean(no_repo, (), ("code",))


def test_no_marker_directory_means_no_claim(no_repo: Path) -> None:
    with pytest.raises(SystemExit) as stop:
        sg.claim(no_repo, "t", {})
    assert stop.value.code == 2


def test_a_history_search_that_fails_refuses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = sr.make_repo(tmp_path / "repo", ())
    real = sg.git_out
    monkeypatch.setattr(sg, "git_out", lambda r, args: None if args[0] == "log" else real(r, args))
    assert sg.read_once_refusals(repo, "t", (("out/read_log.jsonl", None),)) == [
        "git could not search the history of out/read_log.jsonl"
    ]


def test_a_second_claim_is_refused_and_keeps_the_first_record(tmp_path: Path) -> None:
    repo = sr.make_repo(tmp_path / "repo", ())
    marker = sg.claim(repo, "t", {"read": 1})
    with pytest.raises(SystemExit) as stop:
        sg.claim(repo, "t", {"read": 2})
    assert stop.value.code == 2
    assert marker.read_text(encoding="utf-8") == '{"read": 1}\n'
