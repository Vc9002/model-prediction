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


@pytest.mark.parametrize("var", ["GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"])
def test_inherited_location_variables_do_not_move_the_guard_or_the_helper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, var: str
) -> None:
    repo = sr.make_repo(tmp_path / "repo", ())
    other = sr.make_repo(tmp_path / "other", ())  # only ever a second temp repository
    sr.commit(other, "README", "elsewhere\n")  # its tree and index must not pass for the first one's
    before = sr.git(other, "rev-parse", "HEAD")
    value = {"GIT_DIR": other / ".git", "GIT_WORK_TREE": other, "GIT_INDEX_FILE": other / ".git" / "index"}[var]
    monkeypatch.setenv(var, str(value))
    assert sg.marker_path(repo, "t") == (repo / ".git" / sg.MARKER_DIR / "t.json").resolve()
    assert sg.unclean(repo, ("README",), ("README",)) == []
    sr.commit(repo, "code/new.txt", "x\n")
    assert sg.git_out(repo, ["ls-files", "--", "code"]) == "code/new.txt"
    monkeypatch.delenv(var)
    assert sr.git(other, "rev-parse", "HEAD") == before
    assert sr.git(other, "status", "--porcelain") == ""
    assert sr.git(repo, "status", "--porcelain") == ""


def test_a_read_log_merged_away_from_a_deleted_branch_still_refuses(tmp_path: Path) -> None:
    repo = sr.make_repo(tmp_path / "repo", ())
    sr.commit_on_side_branch(repo, "out/read_log.jsonl", "{}\n")
    sr.git(repo, "merge", "-q", "--no-ff", "-s", "ours", "--no-verify", "-m", "drop it", "side")
    sr.git(repo, "branch", "-q", "-D", "side")
    reasons = sg.read_once_refusals(repo, "t", (("out/read_log.jsonl", None),))
    assert len(reasons) == 1 and "already committed" in reasons[0]
