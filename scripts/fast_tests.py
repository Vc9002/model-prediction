#!/usr/bin/env python3
"""Run the test files affected by local/branch changes.

Usage:
    python scripts/fast_tests.py                  # origin/main...HEAD + worktree + untracked
    python scripts/fast_tests.py --base HEAD      # only working-tree changes vs HEAD
    python scripts/fast_tests.py --list           # show the selected test files only
    python scripts/fast_tests.py --full           # run pytest's default full suite
    python scripts/fast_tests.py -- -x -k foo     # extra args are passed to pytest

The mapping uses test imports (AST), literal path references, and script
basenames. Explicit test paths work for tests/research and tests/rebuild even
though pyproject.toml keeps them out of default recursive collection.
"""

from __future__ import annotations

import argparse
import ast
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CORE_FALLBACK = "tests/test_ci_contracts.py"
PATH_TOKEN_RE = re.compile(r"[A-Za-z0-9_./\\-]+\.(?:py|json|jsonl|yaml|yml|toml|csv|tsv|parquet|md|ps1|sh)")
SKIP_BASENAMES = {"__init__.py", "conftest.py"}


@dataclass
class TestIndex:
    tests: list[str] = field(default_factory=list)
    module_to_tests: dict[str, set[str]] = field(default_factory=dict)
    module_subtree_to_tests: dict[str, set[str]] = field(default_factory=dict)
    literal_to_tests: dict[str, set[str]] = field(default_factory=dict)
    basename_to_tests: dict[str, set[str]] = field(default_factory=dict)


def _run_git(root: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", *args], cwd=root, stderr=subprocess.DEVNULL, text=True, encoding="utf-8"
    )


def _ref_exists(root: Path, ref: str) -> bool:
    result = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", ref],
        cwd=root,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return result.returncode == 0


def resolve_base(root: Path, base: str | None) -> str:
    if base:
        return base
    return "origin/main" if _ref_exists(root, "origin/main") else "HEAD"


def changed_files(
    root: Path,
    base: str,
    include_worktree: bool = True,
    include_untracked: bool = True,
) -> list[str]:
    changed: set[str] = set()
    if base != "HEAD":
        output = _run_git(root, "diff", "--name-only", "--no-renames", f"{base}...HEAD")
        changed.update(line.strip() for line in output.splitlines() if line.strip())
    if include_worktree:
        output = _run_git(root, "diff", "--name-only", "--no-renames", "HEAD")
        changed.update(line.strip() for line in output.splitlines() if line.strip())
    if include_untracked:
        output = _run_git(root, "ls-files", "--others", "--exclude-standard")
        changed.update(line.strip() for line in output.splitlines() if line.strip())
    return sorted(Path(path).as_posix() for path in changed)


def _module_to_tests_add(mapping: dict[str, set[str]], module: str, test: str) -> None:
    if not module:
        return
    mapping.setdefault(module, set()).add(test)


def _index_literal(index: TestIndex, raw: str, test: str) -> None:
    if not isinstance(raw, str) or not raw or len(raw) > 1000:
        return
    normalized = raw.replace("\\", "/").strip()
    if not normalized:
        return
    tokens: set[str] = set()
    if "/" in normalized:
        tokens.add(normalized.rstrip("/"))
    for match in PATH_TOKEN_RE.finditer(normalized):
        token = match.group(0).replace("\\", "/").strip().lstrip("./")
        if token:
            tokens.add(token)
    for token in tokens:
        token = token.lstrip("./")
        if not token or token in {"src", "tests"}:
            continue
        index.literal_to_tests.setdefault(token, set()).add(test)
        basename = Path(token).name
        if basename and basename not in SKIP_BASENAMES:
            index.basename_to_tests.setdefault(basename, set()).add(test)


def build_test_index(root: Path) -> TestIndex:
    index = TestIndex()
    tests_root = root / "tests"
    if not tests_root.is_dir():
        return index
    for path in sorted(tests_root.rglob("test_*.py")):
        if "__pycache__" in path.parts:
            continue
        rel = path.relative_to(root).as_posix()
        index.tests.append(rel)
        try:
            source = path.read_text(encoding="utf-8", errors="ignore")
            tree = ast.parse(source, filename=str(path))
        except (OSError, SyntaxError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    name = alias.name
                    _module_to_tests_add(index.module_to_tests, name, rel)
                    parts = name.split(".")
                    for end in range(2, len(parts) + 1):
                        _module_to_tests_add(index.module_subtree_to_tests, ".".join(parts[:end]), rel)
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    continue
                module = node.module or ""
                _module_to_tests_add(index.module_to_tests, module, rel)
                parts = module.split(".") if module else []
                for end in range(2, len(parts) + 1):
                    _module_to_tests_add(index.module_subtree_to_tests, ".".join(parts[:end]), rel)
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    candidate = f"{module}.{alias.name}" if module else alias.name
                    _module_to_tests_add(index.module_to_tests, candidate, rel)
                    cand_parts = candidate.split(".")
                    for end in range(2, len(cand_parts) + 1):
                        _module_to_tests_add(index.module_subtree_to_tests, ".".join(cand_parts[:end]), rel)
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                _index_literal(index, node.value, rel)
    return index


def _tests_for_literal_path(index: TestIndex, rel: str) -> set[str]:
    matched: set[str] = set()
    normalized = Path(rel).as_posix().lstrip("./")
    matched.update(index.literal_to_tests.get(normalized, set()))
    parts = normalized.split("/")
    for end in range(2, len(parts)):
        ancestor = "/".join(parts[:end])
        matched.update(index.literal_to_tests.get(ancestor, set()))
    basename = Path(normalized).name
    if basename and basename not in SKIP_BASENAMES:
        matched.update(index.basename_to_tests.get(basename, set()))
    return matched


def _tests_for_source_module(index: TestIndex, rel: str) -> set[str]:
    if not rel.startswith("src/model_prediction/") or not rel.endswith(".py"):
        return set()
    module = rel[len("src/") : -len(".py")].replace("/", ".").removesuffix(".__init__")
    # subtree_map holds tests that import this module, a child module, or a
    # name from this package. Exact map adds parent-package aliases without
    # falsely matching every sibling module under a large package.
    return set(index.module_subtree_to_tests.get(module, set())) | set(
        index.module_to_tests.get(module, set())
    )


def _tests_for_python_stem(index: TestIndex, rel: str) -> set[str]:
    if not rel.endswith(".py"):
        return set()
    stem = Path(rel).stem
    if stem in {"__init__", "conftest"}:
        return set()
    return set(index.module_to_tests.get(stem, set())) | set(index.module_subtree_to_tests.get(stem, set()))


def map_changed_files(
    index: TestIndex,
    changed: list[str],
    root: Path,
    *,
    fallback_core: bool = True,
) -> list[str]:
    matched: set[str] = set()
    known_tests = set(index.tests)
    code_changed = False
    for rel in changed:
        normalized = Path(rel).as_posix()
        if normalized.startswith("tests/") and Path(normalized).name.startswith("test_"):
            if normalized in known_tests:
                matched.add(normalized)
            continue
        if normalized.endswith(".py") or normalized == "pyproject.toml":
            code_changed = True
        matched.update(_tests_for_literal_path(index, normalized))
        matched.update(_tests_for_source_module(index, normalized))
        if not normalized.startswith("src/"):
            matched.update(_tests_for_python_stem(index, normalized))
    matched = {test for test in matched if (root / test).is_file()}
    if not matched and fallback_core and code_changed:
        fallback = root / DEFAULT_CORE_FALLBACK
        if fallback.is_file():
            matched.add(DEFAULT_CORE_FALLBACK)
    return sorted(matched)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run pytest only for tests affected by changed files.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--base",
        help="git ref to compare committed changes against (default: origin/main, else HEAD)",
    )
    parser.add_argument(
        "--no-worktree",
        action="store_true",
        help="ignore staged/unstaged working-tree changes",
    )
    parser.add_argument(
        "--no-untracked",
        action="store_true",
        help="ignore untracked files",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="print selected test files without running pytest",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="run pytest's default full suite instead of affected tests",
    )
    parser.add_argument(
        "--no-fallback",
        action="store_true",
        help="do not run the core contract fallback when code changes map to no tests",
    )
    parser.add_argument("pytest_args", nargs=argparse.REMAINDER)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None, *, root: Path | None = None) -> int:
    args = _parse_args(argv)
    repo_root = (root or REPO_ROOT).resolve()
    passthrough = list(args.pytest_args)
    if passthrough and passthrough[0] == "--":
        passthrough = passthrough[1:]
    if args.full:
        command = [sys.executable, "-m", "pytest", *passthrough]
        print("Running full default pytest suite:", " ".join(command))
        return subprocess.call(command, cwd=repo_root)
    try:
        base = resolve_base(repo_root, args.base)
        if base != "HEAD" and not _ref_exists(repo_root, base):
            print(f"error: git ref not found: {base}", file=sys.stderr)
            return 2
        changed = changed_files(
            repo_root,
            base,
            include_worktree=not args.no_worktree,
            include_untracked=not args.no_untracked,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"error: unable to inspect git changes: {exc}", file=sys.stderr)
        return 2
    if not changed:
        print(f"No changed files against {base}.")
        return 0
    index = build_test_index(repo_root)
    selected = map_changed_files(index, changed, repo_root, fallback_core=not args.no_fallback)
    print(f"Changed files: {len(changed)} (base: {base})")
    if not selected:
        print("No affected test files matched; skipping pytest.")
        return 0
    print(f"Selected {len(selected)} test file(s):")
    for test in selected:
        print(f"  {test}")
    if args.list:
        return 0
    command = [sys.executable, "-m", "pytest", *passthrough, *selected]
    print("Running:", " ".join(command))
    return subprocess.call(command, cwd=repo_root)


if __name__ == "__main__":
    raise SystemExit(main())
