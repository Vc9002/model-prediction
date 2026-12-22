"""nba-pure-v1 next-version idea 2: learn from regulation only, so overtime is not read as pace or points.

Three score roles are kept apart, which is what adds overtime to a forecast once and not twice:

* **learning** (regulation): the player layer, the season fits and the filters read scores at the end of
  the fourth quarter (margin 0 in an overtime game) and possessions scaled by 48 / (48 + 5 n);
* **shape**: fitted on *final* scores, so ``total_shift`` and the overtime mixture put overtime back;
* **grading**: final scores.

A game without overtime is returned untouched, so the change cannot move it. Player minutes and box
totals are left as they are: the ratings use per-48 rates and minute shares.

v1 is imported and never edited. Its caches are not written; the refit is cached under ``nba_pure_v2``.

  python -m scripts.nba_research.pure_prob_v2.regulation --counts   # linescore check, no model, no fold
  python -m scripts.nba_research.pure_prob_v2.regulation --rows     # build and check the rows, fit nothing
  python -m scripts.nba_research.pure_prob_v2.regulation --run      # the one run, after v1 is locked
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from model_prediction.features.nba_player_ratings import GameBox, load_box_games
from scripts.nba_research.pure_prob_v1 import centres as ce
from scripts.nba_research.pure_prob_v1 import fit, inputs, player_refit, shot_form
from scripts.nba_research.pure_prob_v1 import model as md
from scripts.nba_research.pure_prob_v2 import common

THROUGH = "2025-06-30"  # the last day of 2024-25; no later outcome is read
LAST_SEASON = 2025
REGULATION, EXTRA = 48.0, 5.0  # minutes in a game and in one overtime
CACHE_DIR = inputs.RUNTIME / "research" / "nba_pure_v2" / "regulation_refit"
TEAM_BOX = inputs.PLAYER.parent / "games" / "team_box.jsonl"

Lines = tuple[list[float], list[float]]  # home and away points by period


@dataclass(frozen=True)
class RegulationGame(GameBox):
    """An overtime game cut back to 48 minutes. ``overtimes`` is a field so that cache keys see it."""

    overtimes: int = 0

    def possessions(self) -> float | None:
        full = super().possessions()
        return None if full is None else full * _share(self.overtimes)


def _share(overtimes: int) -> float:
    """The part of the minutes played that was regulation."""
    return REGULATION / (REGULATION + EXTRA * overtimes)


# ---- one game --------------------------------------------------------------------------------------------


def minute_overtimes(game: GameBox) -> int:
    """Overtimes read from the box minutes, snapped so that rounding (238..243) is none."""
    if not game.players:
        return 0
    team = 0.5 * (game.team_minutes(True) + game.team_minutes(False))
    return max(0, round((team - 5 * REGULATION) / (5 * EXTRA)))


def usable_lines(game: GameBox, lines: Lines | None) -> bool:
    """Four or more periods on both sides, adding up to the final score, level after four if longer."""
    if lines is None:
        return False
    home, away = lines
    return (
        len(home) == len(away) >= 4
        and sum(home) == game.home_score
        and sum(away) == game.away_score
        and (len(home) == 4 or sum(home[:4]) == sum(away[:4]))
    )


def regulate(game: GameBox, lines: Lines | None) -> GameBox:
    """``game`` at the end of regulation. Without overtime this is ``game`` itself.

    Without a usable linescore the overtime count comes from the minutes: the margin is still 0 (that is
    why there was overtime) and only the total is estimated, by scaling the final total by minutes.
    """
    scored = usable_lines(game, lines)
    overtimes = len(lines[0]) - 4 if scored else minute_overtimes(game)
    if overtimes == 0:
        return game
    if scored:
        home, away = sum(lines[0][:4]), sum(lines[1][:4])
    else:
        home = away = 0.5 * (game.home_score + game.away_score) * _share(overtimes)
    values = {f.name: getattr(game, f.name) for f in fields(GameBox)}
    values.update(home_score=home, away_score=away)
    return RegulationGame(**values, overtimes=overtimes)


def regulate_all(games: Iterable[GameBox], lines: Mapping[str, Lines]) -> list[GameBox]:
    return [regulate(g, lines.get(g.event_id)) for g in games]


# ---- linescores ------------------------------------------------------------------------------------------


def team_box_lines(path: Path, wanted: set[str]) -> dict[str, Lines]:
    sides: dict[str, dict[str, list[float]]] = {}
    for row in inputs._jsonl(path):
        event_id = str(row.get("event_id"))
        if event_id in wanted and row.get("linescores"):
            sides.setdefault(event_id, {})[row["home_away"]] = [float(x) for x in row["linescores"]]
    return {e: (s["home"], s["away"]) for e, s in sides.items() if len(s) == 2}


def capture_lines(path: Path) -> Lines | None:
    """Points by period from an ESPN summary capture.

    The files also hold betting blocks: only the header competitors' ``homeAway`` and ``linescores``
    are read.
    """
    try:
        raw = json.loads(path.read_bytes())
        header = (raw.get("payload") or raw)["header"]
        sides = {
            c["homeAway"]: [float(p["displayValue"]) for p in c["linescores"]]
            for c in header["competitions"][0]["competitors"]
        }
        return sides["home"], sides["away"]
    except (OSError, ValueError, AttributeError, KeyError, TypeError, IndexError):
        return None


def load_linescores(games: Sequence[GameBox]) -> dict[str, Lines]:
    """``team_box`` first (to 2023-24), then for each game it lacks the capture, or else the summary
    ``shot_form`` fetched (the 2024-25 playoffs, which have no box). Only ``games`` are read.
    """
    out = team_box_lines(TEAM_BOX, {g.event_id for g in games})
    for game in games:
        if game.event_id not in out and not player_refit.unplayed(game):
            name = f"{game.event_id}.json"
            found = capture_lines(inputs.BOX_CAPTURES / name) or capture_lines(shot_form.FETCHED / name)
            if found is not None:
                out[game.event_id] = found
    return out


def counts(games: Sequence[GameBox], lines: Mapping[str, Lines]) -> dict[str, dict[str, float]]:
    """Per season: what the linescores cover, what falls back, and how the two sources agree."""
    out: dict[int, dict[str, float]] = {}
    errors: dict[int, list[float]] = {}
    for game in games:
        if player_refit.unplayed(game):
            continue
        season = out.setdefault(
            game.season_year,
            dict.fromkeys(
                ("games", "fallback", "fallback_ot", "rejected", "ot", "ot_checked", "n_differs"), 0
            ),
        )
        line, by_minutes = lines.get(game.event_id), minute_overtimes(game)
        season["games"] += 1
        season["ot"] += isinstance(regulate(game, line), RegulationGame)
        if not usable_lines(game, line):
            season["fallback"] += 1
            season["fallback_ot"] += by_minutes > 0
            season["rejected"] += line is not None
            continue
        overtimes = len(line[0]) - 4
        season["n_differs"] += bool(game.players) and overtimes != by_minutes
        if overtimes:
            season["ot_checked"] += 1
            true = sum(line[0][:4]) + sum(line[1][:4])
            errors.setdefault(game.season_year, []).append(
                (game.home_score + game.away_score) * _share(overtimes) - true
            )
    for year, found in errors.items():
        out[year]["scaled_total_bias"] = round(float(np.mean(found)), 2)
        out[year]["scaled_total_mae"] = round(float(np.mean(np.abs(found))), 2)
    return {str(year): out[year] for year in sorted(out)}


# ---- rows ------------------------------------------------------------------------------------------------


def learning_frame(frame: pd.DataFrame, games: Sequence[GameBox]) -> pd.DataFrame:
    """``frame`` with the scores of overtime games cut back to regulation. For the filters only."""
    ends = {g.event_id: (g.home_score, g.away_score) for g in games if isinstance(g, RegulationGame)}
    ids = frame["event_id"].astype(str)
    out = frame.copy()
    for side, column in enumerate(("home_score", "away_score")):
        cut = ids.map({event_id: score[side] for event_id, score in ends.items()})
        out[column] = cut.where(cut.notna(), frame[column]).astype(float)
    return out


def refit_dir() -> Path:
    """One refit cache per version of this file: v1's cache key covers v1's code and the games, not this."""
    return CACHE_DIR / f"refit_{hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]}"


def regulation_rows(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(final-score rows with regulation-learned strengths, the same rows with regulation scores).

    ``frame`` is v1's ``fit.load_rows``; only seasons through 2024-25 are kept.
    """
    kept = frame[frame["season"] <= LAST_SEASON].reset_index(drop=True)
    games = inputs.load_games(THROUGH)
    source = load_box_games(player_refit.pf.BOX, end_date=THROUGH)
    lines = load_linescores([*games, *source])
    games = regulate_all(games, lines)
    refit = player_refit.build_refit(
        THROUGH,
        games=games,
        injuries=inputs.injury_reports(),
        fit_source=regulate_all(source, lines),
        cache_dir=refit_dir(),
        workers=1,
    )
    final = fit.swap_strengths(kept, refit)
    return final, learning_frame(final, games)


# ---- folds -----------------------------------------------------------------------------------------------


_PREPARED: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]] = {}


def _prepared(locked: common.Locked) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(final rows, learning rows, derived), built once per process."""
    if locked.candidate not in _PREPARED:
        common.guard()
        final, learning = regulation_rows(locked.frame)
        form = fit.load_form(fit.LAST_DATE, locked.columns)
        if form is not None:
            lookup = form.set_index(form["event_id"].astype(str))
            form = lookup.loc[final["event_id"].astype(str)].reset_index(drop=True)
        common.guard()
        _PREPARED[locked.candidate] = final, learning, common.derived(final, form, locked.columns)
    return _PREPARED[locked.candidate]


def fold(locked: common.Locked, target: int, off: bool) -> tuple[pd.DataFrame, dict[str, Any]]:
    """One target season with v1's tuned settings: on regulation rows, or (off) on v1's own."""
    if off:
        final, learning, d = locked.frame, locked.frame, locked.d
    else:
        final, learning, d = _prepared(locked)
    keep = final["season"].to_numpy() <= target
    final, learning, d = final[keep], learning[keep], d[keep]
    parts = {}
    for name in md.system_names(locked.candidate):
        common.guard()
        parts[name] = common.walk(name, locked.settings[target][name], learning, d, locked.columns)
    common.guard()
    # `final`, not `learning`: the shape and the grading see final scores.
    done = fit._finish(common.fold_job(locked.candidate, target, parts, final, d, locked.columns))
    facts = d[list(ce.WIDTH_COLUMNS)].to_numpy(dtype=float)
    return common.game_rows(final, done, facts, target), {"shape": done["shape"].to_dict()}


# ---- rows only: build and check, fit and score nothing -----------------------------------------------------


def _not_finite(frame: pd.DataFrame) -> pd.DataFrame:
    return ~np.isfinite(frame.select_dtypes(["number", "bool"]).astype(float))


def check_rows(
    frame: pd.DataFrame,
    final: pd.DataFrame,
    learning: pd.DataFrame,
    d: pd.DataFrame,
    chosen: pd.DataFrame,
    overtime_ids: set[str],
) -> dict[str, Any]:
    """Counts only. ``frame`` is v1's rows, ``chosen`` its choose rows (ids and seasons)."""
    v1 = frame[frame["season"] <= LAST_SEASON].reset_index(drop=True)
    ids = final["event_id"].astype(str)
    old = v1["event_id"].astype(str)
    player = [c for c in player_refit.COLUMNS[1:] if c in final.columns]
    overtime = ids.isin(overtime_ids).to_numpy()
    scores = ["home_score", "away_score"]

    def differing(a: pd.DataFrame, b: pd.DataFrame) -> np.ndarray:
        return (~((a == b) | (a.isna() & b.isna()))).any(axis=1).to_numpy()

    rest = [c for c in v1.columns if c not in player]
    targets = chosen["season"].unique()
    ours = final[final["season"].isin(targets)]
    return {
        "rows_per_season": {int(k): int(v) for k, v in final.groupby("season").size().items()},
        "choose_rows_per_season": {int(k): int(v) for k, v in chosen.groupby("season").size().items()},
        "ids_match_choose_rows": sorted(ours["event_id"].astype(str))
        == sorted(chosen["event_id"].astype(str)),
        "ids_match_v1_in_order": ids.tolist() == old.tolist(),
        "duplicate_ids": int(ids.duplicated().sum()),
        "missing_ids": len(set(old) - set(ids)),
        "not_finite": {
            "final": int(_not_finite(final).to_numpy().sum()),
            "v1": int(_not_finite(v1).to_numpy().sum()),
            "final_new_cells": int((_not_finite(final) & ~_not_finite(v1)).to_numpy().sum()),
            "derived": int(_not_finite(d).to_numpy().sum()),
        },
        "rows_differing_outside_player_columns": int(differing(final[rest], v1[rest]).sum()),
        "rows_differing_in_player_columns": int(differing(final[player], v1[player]).sum()),
        "no_overtime_rows_with_changed_scores": int(
            differing(learning.loc[~overtime, scores], v1.loc[~overtime, scores]).sum()
        ),
        "learning_differs_from_final_outside_scores": int(
            differing(learning.drop(columns=scores), final.drop(columns=scores)).sum()
        ),
        "overtime_rows_not_level": int(
            (learning.loc[overtime, "home_score"] != learning.loc[overtime, "away_score"]).sum()
        ),
        "overtime_per_season": {int(k): int(v) for k, v in final[overtime].groupby("season").size().items()},
    }


def rows_only() -> None:
    """The real path of ``--run`` up to the first fit (``_prepared``, with C4's form), saved and checked."""
    started = time.monotonic()
    sys.dont_write_bytecode = True
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with common.writes_only_under(CACHE_DIR) as written:
        frame = fit.load_rows(fit.LAST_DATE)
        locked = common.Locked("C4", frame, frame, md.FORM_MEASURES, {}, frame)
        final, learning, d = _prepared(locked)
        built = time.monotonic() - started
        final.to_csv(CACHE_DIR / "rows_final.csv.gz", index=False)
        learning.to_csv(CACHE_DIR / "rows_learning.csv.gz", index=False)
        games = inputs.load_games(THROUGH)
        lines = load_linescores(games)
        overtime = {
            g.event_id for g in games if isinstance(regulate(g, lines.get(g.event_id)), RegulationGame)
        }
        chosen = pd.read_csv(
            fit.OUT / "choose_rows_C4.csv.gz", usecols=["event_id", "season"], dtype={"event_id": str}
        )
        for key, value in check_rows(frame, final, learning, d, chosen, overtime).items():
            print(key, json.dumps(value))
        linescore_ot = {s: int(c["ot"]) for s, c in counts(games, lines).items()}
        print("overtime_games_per_season_by_counts", json.dumps(linescore_ot))
        print(f"files_written {len(written)}, all under {CACHE_DIR}")
    print(f"build_seconds {built:.0f}, total_seconds {time.monotonic() - started:.0f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--counts", action="store_true", help="linescore check and fallback counts")
    action.add_argument("--rows", action="store_true", help="build and check the rows, fit and score nothing")
    action.add_argument("--run", action="store_true", help="idea 2's one run over the three folds")
    args = parser.parse_args()
    common.guard()
    common.be_polite()
    if args.rows:
        rows_only()
        return
    if args.run:
        sys.dont_write_bytecode = True
        with common.writes_only_under(CACHE_DIR, common.OUT):
            common.run_idea(2, fold)
        return
    games = inputs.load_games(THROUGH)
    for season, found in counts(games, load_linescores(games)).items():
        print(season, json.dumps(found))


if __name__ == "__main__":
    main()
