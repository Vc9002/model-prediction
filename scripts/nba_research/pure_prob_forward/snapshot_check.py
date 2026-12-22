"""Forecasts of games kept out of the test, to compare the frozen copy of the code with the working tree.

  python -m scripts.nba_research.pure_prob_forward.snapshot_check --freeze F --out tree.json   # in the repo
  python -m scripts.nba_research.pure_prob_forward.snapshot_check --freeze F --out copy.json \
      --against tree.json --live E:/MP                                                         # in the snapshot

Two parts: v1 on a few 2024-25 games, then the whole route of a test day for all three models (morning
build, saved history read back, one forecast a game) on DAY, a date of 2025-26. Only hashes of the forecasts
are written, and none is compared with a result.

With --live, a file opened or a module loaded under that folder, other than its data/, fails the run: the
copy reached back into the working tree. Nothing is written then.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import hashlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path

CUT = "2025-02-01"  # ratings hold everything before this day; the next GAMES are forecast
GAMES = 5
DAY = "2026-03-10"  # after the research injury index ends, as every test day is
TEST_STARTS = "2026-12-04"  # nothing from here on is ever forecast by a check


def _norm(path: str) -> str:
    return os.path.normcase(os.path.abspath(path))


def v1_forecasts() -> dict[str, object]:
    from scripts.nba_research.pure_prob_forward import candidates as cd
    from scripts.nba_research.pure_prob_v1 import fit, shot_form

    frozen = json.loads(fit.FROZEN.read_text(encoding="utf-8"))
    with cd.guarded():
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
        _, _, distribution = cd.predict(pure, row, form.loc[[i]].reset_index(drop=True))
        out[str(row["event_id"].iloc[0])] = hashlib.sha256(distribution.table(0).tobytes()).hexdigest()
    return out


def slate_forecasts(day: str, freeze: Path | None) -> dict[str, object]:
    from scripts.nba_research.pure_prob_forward import candidates as cd

    cd.build_history(day, freeze=freeze, rebuild=True)
    history = cd.build_history(day, freeze=freeze)  # read back, as a tip pass reads it
    out: dict[str, object] = {}
    for game_id in history.game_ids():
        one = cd.forecast_game(game_id, history)
        out[game_id] = {
            name: hashlib.sha256(made.joint.tobytes()).hexdigest() for name, made in one.models.items()
        }
    if not out:
        raise SystemExit(f"no games on {day}: nothing was checked")
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--freeze", type=Path, help="freeze file (default: the final one)")
    parser.add_argument("--day", default=DAY)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--against", type=Path)
    parser.add_argument("--live", help="the working tree the run must not read, except its data/")
    args = parser.parse_args(argv)
    if args.day >= TEST_STARTS:
        raise SystemExit(f"--day must be before {TEST_STARTS}: the test's games are never checked")
    leaked: set[str] = set()
    under = None
    if args.live:
        live, data = _norm(args.live) + os.sep, _norm(os.path.join(args.live, "data")) + os.sep

        def under(path: str) -> None:
            path = _norm(path)
            if path.startswith(live) and not path.startswith(data):
                leaked.add(path)

        def watch(event: str, values: tuple[object, ...]) -> None:
            if event == "open" and isinstance(values[0], str):
                under(values[0])

        sys.addaudithook(watch)
    made = {"v1_2024_25": v1_forecasts(), args.day: slate_forecasts(args.day, args.freeze)}
    if under:
        for module in list(sys.modules.values()):  # also what was imported before the hook was set
            if getattr(module, "__file__", None):
                under(module.__file__)
    if leaked:
        raise SystemExit(f"read from the working tree: {sorted(leaked)}")
    args.out.write_text(json.dumps(made, indent=1), encoding="utf-8")
    print(
        f"{len(made['v1_2024_25'])} games of 2024-25 by v1, {len(made[args.day])} of {args.day} by all three"
    )
    if args.against:
        other = json.loads(args.against.read_text(encoding="utf-8"))
        same = made == other
        print(f"against {args.against}: {'identical' if same else 'DIFFERENT'}", flush=True)
        if not same:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
