"""NCAAB-5 and NCAAB-6 research runner (prior seasons only; nothing is registered or served).

    check    outcome-free input hashes, counts and reproduction gates -> check.json
    select   seasons through 2024-25: pick one level variant and one probability map -> select.json
    final    2025-26, once, after PIN.md, the code and select.json are committed -> final.json

Run from the worktree root with OPENBLAS_NUM_THREADS=1 and PYTHONPATH=src.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "src"))

import lm_data as data
import lm_level as level
import lm_ml as ml

OUT = data.REPO / "outputs" / "ncaab" / "level_ml_261204"
PIN = OUT / "PIN.md"
CHECK = OUT / "check.json"
SELECT = OUT / "select.json"
FINAL = OUT / "final.json"
READ_LOG = OUT / "read_log.jsonl"
CODE = ("lm_data.py", "lm_stats.py", "lm_level.py", "lm_ml.py", "run.py")
DATA_SHA256 = {
    "total_v6_1/history_rows.jsonl": "466cbca93c7331be91a936376ce9f0483572adf84ec1608e73be9031e1f084a8",
    "scoreboard.jsonl": "ee5394da02380ae9ca4780813ba9cfa851f450d87d94206031c7be81a5d8d1a7",
    "v7ms_components.jsonl": "cf1b90760618bd90869a121c5fca12ef24a0327670c0016200dce3b13175fe94",
    "backfill_261120/scoreboard.jsonl": "5eeeb8fc64d02ba400dec5ed525376b0267fdbd7bb8a8fbb7d49ef64b9ddb43a",
}
# Tracked prediction files, hashed with LF line endings (a Windows checkout may add CR).
PREDS_SHA256 = {
    data.DEV_PREDS: "4d0282d93951a7ed43a7dfabb60209108f0e1478b70e29f744dd98f6575cae5c",
    data.BACK_PREDS: "d1c0f45a15ad6249300e0d28871a54d3c4814f5aaeb10433a385479e76c2d930",
}


def pinned_paths() -> list[Path]:
    return [PIN, *(HERE / name for name in CODE)]


def lf_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def hashes(data_root: Path) -> dict[str, str]:
    got = {rel: data.sha256_file(data_root / rel) for rel in DATA_SHA256}
    got.update({path.name: lf_sha256(path) for path in PREDS_SHA256})
    want = {**DATA_SHA256, **{path.name: sha for path, sha in PREDS_SHA256.items()}}
    bad = sorted(k for k in want if got[k] != want[k])
    if bad:
        raise SystemExit(f"input sha256 mismatch: {bad}")
    return got


def write(path: Path, payload: dict[str, Any]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


def cmd_check(args: argparse.Namespace) -> None:
    """No outcome is loaded here."""
    from scipy import stats

    from model_prediction.models.ncaab_v7_serving import V7_VARIANT, combine_f1

    inputs = hashes(args.data_root)
    rows = data.load_total_rows(args.data_root, max_season=level.FINAL_SEASON, outcomes=False)
    a = level.season_arrays(rows)
    lined = ~np.isnan(a["C"])
    over, _under = level.challenger().vec_over_under(a["C"][lined], a["E"][lined], a["S"][lined])
    stored = np.array([r["p_over"] for r in rows])[lined]
    rebuilt_e = np.where(lined, a["z"] * a["R"] + (1.0 - a["z"]) * np.nan_to_num(a["C"]), a["R"])
    preds = data.load_ml_predictions(max_season=ml.FINAL_SEASON)
    mu = np.array([p["mu_margin"] for p in preds])
    scale = np.array([p["scale_margin"] for p in preds])
    p_stored = np.array([p["p_home_ml"] for p in preds])
    p_rebuilt = np.clip(1.0 - stats.t.cdf((0.5 - mu) / scale, df=8), 0.0001, 0.9999)
    comps = data.load_d1_ids(args.data_root / "v7ms_components.jsonl", max_season=ml.FINAL_SEASON)
    served = [p for p in preds if int(p["season"]) >= 2025]
    mu_gap = [
        abs(
            combine_f1(
                comps[p["event_id"]][V7_VARIANT],
                comps[p["event_id"]]["v6_mean"],
                comps[p["event_id"]]["sample"],
            )[0]
            - p["mu_margin"]
        )
        for p in served
    ]
    gates = {
        "v6_p_over_from_stored_mean_sd_max_abs_diff": float(np.abs(over - stored).max()),
        "v6_served_mean_from_raw_and_line_max_abs_diff": float(np.abs(rebuilt_e - a["E"]).max()),
        "v7m_p_from_margin_max_abs_diff": float(np.abs(p_rebuilt - p_stored).max()),
        "v7m_seasons_2025_2026_margin_from_served_constants_max_abs_diff": float(max(mu_gap)),
        "v7m_seasons_2023_2026_d1_games_without_prediction": len(
            {k for k, v in comps.items() if v["season_year"] >= 2023} - {p["event_id"] for p in preds}
        ),
    }
    limits = (0.001, 0.011, 1e-6, 1e-4, 0)
    passed = all(v <= lim for v, lim in zip(gates.values(), limits, strict=True))
    write(
        CHECK,
        {
            "passed": passed,
            "gates": gates,
            "inputs_sha256": inputs,
            "total_rows_by_season": dict(sorted(Counter(str(r["season_year"]) for r in rows).items())),
            "total_lined_by_season": dict(
                sorted(Counter(str(r["season_year"]) for r in rows if r.get("close") is not None).items())
            ),
            "total_d1_by_season": dict(
                sorted(Counter(str(r["season_year"]) for r in rows if r["d1"]).items())
            ),
            "ml_games_by_season": dict(sorted(Counter(str(p["season"]) for p in preds).items())),
        },
    )
    print(json.dumps({"passed": passed, "gates": gates}, indent=1))
    if not passed:
        raise SystemExit("a reproduction gate failed")


def cmd_select(args: argparse.Namespace) -> None:
    inputs = hashes(args.data_root)
    total = data.load_total_rows(args.data_root, max_season=max(level.SELECT_SEASONS))
    games = data.load_ml_rows(args.data_root, max_season=max(ml.SELECT_SEASONS))
    payload = {
        "pin_sha256": data.sha256_file(PIN),
        "code_sha256": {name: data.sha256_file(HERE / name) for name in CODE},
        "inputs_sha256": inputs,
        "ncaab5": level.select(total),
        "ncaab6": ml.select(games),
    }
    write(SELECT, payload)
    print(
        "NCAAB-5 selected",
        payload["ncaab5"]["selected"],
        "| NCAAB-6 selected",
        payload["ncaab6"]["selected"],
        "read map",
        payload["ncaab6"]["read_map"],
    )


def refusals() -> list[str]:
    """Why ``final`` may not run: an unread, committed and unchanged pin is required."""
    out = []
    if FINAL.exists():
        out.append("final.json exists: 2025-26 has been read")
    paths = [str(p) for p in (*pinned_paths(), SELECT)]
    tracked = subprocess.run(
        ["git", "ls-files", "--error-unmatch", *paths],
        cwd=data.REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    if tracked.returncode != 0:
        out.append("PIN.md, the code and select.json must all be committed")
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--", *paths],
        cwd=data.REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    if dirty.returncode != 0 or dirty.stdout.strip():
        out.append("PIN.md, the code or select.json differ from HEAD")
    if SELECT.exists():
        sel = json.loads(SELECT.read_text(encoding="utf-8"))
        if sel["pin_sha256"] != data.sha256_file(PIN):
            out.append("PIN.md changed after the selection")
        if sel["code_sha256"] != {name: data.sha256_file(HERE / name) for name in CODE}:
            out.append("the code changed after the selection")
    else:
        out.append("select.json is missing")
    return out


def cmd_final(args: argparse.Namespace) -> None:
    why = refusals()
    if why:
        raise SystemExit("refusing the final read: " + "; ".join(why))
    inputs = hashes(args.data_root)
    sel = json.loads(SELECT.read_text(encoding="utf-8"))
    if sel["inputs_sha256"] != inputs:
        raise SystemExit("inputs changed after the selection")
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=data.REPO, capture_output=True, text=True, check=True
    ).stdout.strip()
    with READ_LOG.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(
            json.dumps({"read": "season 2025-26", "at_utc": datetime.now(UTC).isoformat(), "head": head})
            + "\n"
        )
    total = data.load_total_rows(args.data_root, max_season=level.FINAL_SEASON)
    games = data.load_ml_rows(args.data_root, max_season=ml.FINAL_SEASON)
    write(
        FINAL,
        {
            "head": head,
            "pin_sha256": sel["pin_sha256"],
            "inputs_sha256": inputs,
            "ncaab5": level.final(total, sel["ncaab5"]["selected"]),
            "ncaab6": ml.final(games, sel["ncaab6"]["read_map"]),
        },
    )
    print("final.json written")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=("check", "select", "final"))
    parser.add_argument("--data-root", type=Path, default=data.DEFAULT_DATA_ROOT)
    args = parser.parse_args(argv)
    {"check": cmd_check, "select": cmd_select, "final": cmd_final}[args.command](args)


if __name__ == "__main__":
    main()
