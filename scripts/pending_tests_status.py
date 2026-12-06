"""Progress of the waiting pre-registered tests, in counts only (``docs/research/sealed_tests.md``).

Run from the live checkout:  .venv/Scripts/python.exe scripts/pending_tests_status.py

Each entry below is a script's own counts mode, run unchanged; this file adds no reading of its own. The list
is fixed on purpose. The two NBA reports for A1 and A2 are NOT run: at or after their trigger, running either one
is the read. Their captures are watched by ``capture_health.py`` instead, so this command shows no cohort count
for them.

Exit 0 when every command exited 0, else 1 (``capture_health.py`` exits 1 when it wants a look); 2 outside a
checkout with data. Exit 0 does not mean all is well: most counts modes report refusals and gaps in their output
and still exit 0.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_RUNTIME = "E:/model-prediction-runtime"
TIMEOUT_SECONDS = 600


@dataclass(frozen=True)
class Check:
    key: str
    title: str
    script: str
    args: tuple[str, ...] = ()


CHECKS = (
    Check("captures", "A1, A2: NBA captures", "scripts/nba_research/capture_health.py"),
    Check("a3", "A3: NCAAB spread, afternoon tips", "scripts/ncaab_research/spread_v7_afternoon/afternoon.py",
          ("counts",)),
    Check("a4", "A4: NCAAB totals (W3)", "scripts/ncaab_research/challenger_261127/challenger.py",
          ("w3-coverage",)),
    Check("a5", "A5: NCAAB total v6.1", "scripts/ncaab_research/total_v6_1/forward_read.py", ("counts",)),
    Check("spread", "NCAAB spread re-read (not approved)",
          "scripts/ncaab_research/focus_261127/spread_reread.py", ("status",)),
    Check("rule85", "NBA moneyline shadows (rule 8.5)", "scripts/nba_research/ml_rule85/report.py", ("status",)),
    Check("line", "NBA line moneyline (not approved)", "scripts/nba_research/ml_line_fwd/report.py", ("counts",)),
)  # fmt: skip

NOT_RUN = (
    "Not run here: the A1 and A2 reports (running one at or after its trigger is the read), A6 and A8 (no read "
    "command), A7 (its evaluate step needs the network)."
)


def command(check: Check) -> list[str]:
    return [sys.executable, str(REPO / check.script), *check.args]


def has_data(repo: Path) -> bool:
    """A checkout without the untracked data trees prints zero counts and exits 0."""
    return (repo / "data" / "features" / "ncaab" / "boxscores").is_dir()


def environment() -> dict[str, str]:
    env = dict(os.environ)
    # set, not defaulted: some of these scripts hard-code this root, so another one would mix two runtimes
    env["MODEL_PREDICTION_RUNTIME_ROOT"] = DEFAULT_RUNTIME
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env["PYTHONPATH"] = str(REPO / "src")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def run(check: Check, env: dict[str, str]) -> tuple[int, str]:
    try:
        done = subprocess.run(
            command(check), cwd=REPO, env=env, capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=TIMEOUT_SECONDS, check=False,
        )  # fmt: skip
    except subprocess.TimeoutExpired:
        return 1, f"timed out after {TIMEOUT_SECONDS} s"
    return done.returncode, f"{done.stdout.rstrip()}\n{done.stderr[-2000:]}".strip()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", action="append", choices=[c.key for c in CHECKS], help="repeatable")
    args = parser.parse_args(argv)
    if not has_data(REPO):
        print(f"no data under {REPO}: run this from the live checkout", file=sys.stderr)
        return 2
    env = environment()
    failed = []
    for check in CHECKS:
        if args.only and check.key not in args.only:
            continue
        code, output = run(check, env)
        print(f"=== {check.title} [{check.key}] exit {code}", flush=True)
        print(output, flush=True)
        if code != 0:
            failed.append(check.key)
    print(NOT_RUN)
    summary = f"needs a look: {', '.join(failed)}" if failed else "all commands exited 0"
    print(f"{summary}; read each block for refusals and gaps")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
