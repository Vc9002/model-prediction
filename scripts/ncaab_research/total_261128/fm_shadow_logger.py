"""Read-only ncaab-atlas shadow logger (separate from focus_261127's logger). Logs predictions, never scores them.

    .venv\\Scripts\\python scripts\\ncaab_research\\total_261128\\fm_shadow_logger.py --allow-2027-history
    .venv\\Scripts\\python scripts\\ncaab_research\\total_261128\\fm_shadow_logger.py --allow-2027-history \\
        --replay-at 2026-11-28T22:00:00Z --log <scratch path>         # PIT dry run

Each run captures ONE decision time T first, then: served NCAAB ledger rows created <= T (read-only) for games that
start after T, team identity, 2026-27 box history before the PIT cut (``forward.pit_cut``), the pinned spec. It
appends one row per (event, market) to ``outputs/ncaab/total_261128/shadow_log.jsonl``: atlas mean / point / sd /
probability / NO_CALL, the input line, the history cut and the served row it keyed on. Predictions only: no ask, bet,
edge or PnL column (CLAUDE.md research objective 2026-11-28). First row per (event, market) wins; no row is ever
written for a game that has started; NO_CALLs are logged too. Not scheduled, not part of cli/daily.py. Scoring is
deliberately absent (operator 2026-11-28: build only).
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import fm_common as c
import fm_engine_freeze as fez
import fm_model as fmm
import predict_slate as ps


def engine(df, games, t):
    import fm_engine_live as fel

    return fel.engine_rows(df, games, t)


fw = c.fw
LOG = c.OUT / "shadow_log.jsonl"


def logged_keys(path: Path) -> set[tuple[str, str]]:
    """Keys already logged WITH a probability. A key logged only as NO_CALL_NO_LINE (no line yet) stays open, so the
    first later run that sees a line logs the line-anchored probability (otherwise 42 of 58 replayed totals would have
    been locked without a probability forever)."""
    return {
        (str(r["event_id"]), str(r["market"]))
        for r in c.read_jsonl(path)
        if r.get("no_call") != "NO_CALL_NO_LINE"
    }


def nolines_logged(path: Path) -> set[tuple[str, str]]:
    return {
        (str(r["event_id"]), str(r["market"]))
        for r in c.read_jsonl(path)
        if r.get("no_call") == "NO_CALL_NO_LINE"
    }


def run(t: datetime, log: Path, ledger: Path, opt_in: bool) -> int:
    games = ps.slate_games(t, None, ledger)
    if not games:
        print("no upcoming games at", t.isoformat())
        return 0
    df = ps.predict_games(games, t, opt_in)
    df = engine(df, games, t)
    done, nol = logged_keys(log), nolines_logged(log)
    spec_sha = c.json_sha(fmm.SPEC_PATH)
    spec2_sha = c.json_sha(fez.SPEC2) if fez.SPEC2.exists() else None
    logged_at = c.utc_now().isoformat(timespec="seconds")
    out = []
    for r in df.to_dict("records"):
        key = (str(r["event_id"]), r["market"])
        if key in done or fw.parse_utc(r["start_utc"]) <= t:
            continue
        if key in nol and r.get("no_call") == "NO_CALL_NO_LINE":
            continue  # still no line: one NO_LINE row per key is enough
        row = r.get("rows") or {}
        out.append({"model_id": c.MODEL_ID, "spec_sha256": spec_sha, "decision_utc": t.isoformat(),
                    "logged_at_utc": logged_at, **{k: r[k] for k in ("event_id", "home_team", "away_team", "start_utc",
                                                                       "market", "line", "mean", "point", "sd", "prob",
                                                                       "basis", "no_call", "history_cut_day", "n_min")},
                    "served_row": {k: row.get(k) for k in ("pick_id", "model_id", "created_at_utc")},
                    "engine_spec_sha256": spec2_sha,
                    **{k: r.get(k) for k in ("engine_mean", "engine_sd", "engine_prob")}})  # fmt: skip
    c.append_jsonl(log, out)
    print(f"logged {len(out)} rows at {t.isoformat(timespec='seconds')} -> {log}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--replay-at", help="decision time UTC ISO (dry-run replay; use with --log)")
    p.add_argument("--log", default=str(LOG))
    p.add_argument("--ledger", default=str(fw.DEFAULT_LEDGER))
    p.add_argument("--allow-2027-history", action="store_true")
    a = p.parse_args(argv)
    t = c.utc_now() if not a.replay_at else fw.parse_utc(a.replay_at)  # T is captured before any slow read
    return run(t, Path(a.log), Path(a.ledger), a.allow_2027_history)


if __name__ == "__main__":
    raise SystemExit(main())
