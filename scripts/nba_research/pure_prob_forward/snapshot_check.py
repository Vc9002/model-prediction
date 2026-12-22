"""v1's forecasts of a few 2024-25 games, to compare the frozen copy of the code with the working tree.

  python -m scripts.nba_research.pure_prob_forward.snapshot_check --out tree.json          # in the repo
  python -m scripts.nba_research.pure_prob_forward.snapshot_check --out copy.json \
      --against tree.json --live E:/MP                                                    # in the snapshot

With --live, any file opened under that folder other than its data/ fails the run: the copy reached back
into the working tree. No forecast is compared with a result.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

CUT = "2025-02-01"  # ratings hold everything before this day; the next GAMES are forecast
GAMES = 5


def _norm(path: str) -> str:
    return os.path.normcase(os.path.abspath(path))


def forecasts() -> dict[str, object]:
    from scripts.nba_research.pure_prob_forward import candidates as cd
    from scripts.nba_research.pure_prob_v1 import fit, shot_form

    frozen = json.loads(fit.FROZEN.read_text(encoding="utf-8"))
    rows = fit.load_rows(cd.THROUGH)
    rows = rows[rows["season"] <= cd.LAST_PAST_SEASON].reset_index(drop=True)
    games = [g for g in shot_form.load_games() if g.season <= cd.LAST_PAST_SEASON]
    form = cd.form_for(shot_form.select_form(games, shot_form.load_tuning(games)), rows)
    before = rows["date_et"].astype(str) < CUT
    pure = cd.learn(
        {"spec": frozen["spec"], "shapes": {"v1": frozen["shape"]}},
        "v1",
        rows[before],
        form[before].reset_index(drop=True),
    )
    out: dict[str, object] = {}
    for i in rows.index[~before][:GAMES]:
        row = rows.loc[[i]].reset_index(drop=True)
        centres, _, distribution = cd.predict(pure, row, form.loc[[i]].reset_index(drop=True))
        out[str(row["event_id"].iloc[0])] = {
            "centres": centres.mean[0].tolist(),
            "variances": centres.variance[0].tolist(),
            "p_home": float(distribution.p_home[0]),
            "joint_sha256": __import__("hashlib").sha256(distribution.table(0).tobytes()).hexdigest(),
        }
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--against", type=Path)
    parser.add_argument("--live", help="the working tree the run must not read, except its data/")
    args = parser.parse_args(argv)
    leaked: set[str] = set()
    if args.live:
        live, data = _norm(args.live) + os.sep, _norm(os.path.join(args.live, "data")) + os.sep

        def watch(event: str, values: tuple[object, ...]) -> None:
            if event == "open" and isinstance(values[0], str):
                path = _norm(values[0])
                if path.startswith(live) and not path.startswith(data):
                    leaked.add(path)

        sys.addaudithook(watch)
    made = forecasts()
    args.out.write_text(json.dumps(made, indent=1), encoding="utf-8")
    print(f"{len(made)} games of 2024-25 forecast by v1", flush=True)
    if args.against:
        other = json.loads(args.against.read_text(encoding="utf-8"))
        same = made == other
        print(f"against {args.against}: {'identical' if same else 'DIFFERENT'}", flush=True)
        if not same:
            raise SystemExit(1)
    if leaked:
        raise SystemExit(f"read from the working tree: {sorted(leaked)}")


if __name__ == "__main__":
    main()
