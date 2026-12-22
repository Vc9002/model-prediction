"""nba-pure-v1 next-version idea 8: the shot-form grid extended toward less shrinkage and shorter half-lives.

Grid and rules: outputs/nba/pure_prob_v2/RULES_V2_SHOTGRID.md. v1 is imported, never edited, and its grid
constants are left alone: they are part of the key of v1's stored tuning. "Off" is v1's own grid, and it
goes through the same builder as the wide one.

  python -m scripts.nba_research.pure_prob_v2.shot_grid --run      # the one run over the three folds
  python -m scripts.nba_research.pure_prob_v2.shot_grid --compare  # the pass rule on that run's rows
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd

from scripts.nba_research.pure_prob_v1 import centres as ce
from scripts.nba_research.pure_prob_v1 import evaluate, fit, inputs, shot_form
from scripts.nba_research.pure_prob_v1 import model as md
from scripts.nba_research.pure_prob_v2 import common, compare

IDEA = 8
LAST_SEASON = 2025  # 2024-25; no later season enters the tuning, the form table or the folds
NEW_SHRINKS = ((50.0, 10.0), (25.0, 5.0))  # pseudo-attempts (three, free throw)
NEW_HALF_LIVES = (30.0, 20.0)  # days
CACHE_DIR = inputs.RUNTIME / "research" / "nba_pure_v2" / "shot_grid"
STARTED = "started_idea8"  # in common.OUT; written before the first computation with the wide grid
ADJ = tuple(c for c in shot_form.COLUMNS if c.startswith("adj_"))


def v1_grid() -> list[shot_form.Settings]:
    return shot_form.grid()


def wide_grid() -> list[shot_form.Settings]:
    """v1's settings first, in v1's order, so that an equal score stays with v1."""
    old = v1_grid()
    every = [
        shot_form.Settings(k3, kft, half_life, ridge)
        for k3, kft in (*shot_form.SHRINKS, *NEW_SHRINKS)
        for half_life in (*shot_form.HALF_LIVES, *NEW_HALF_LIVES)
        for ridge in shot_form.RIDGES
    ]
    return old + [s for s in every if s not in old]


# ---- form ------------------------------------------------------------------------------------------------


class Builder:
    """The form table of `shot_form.build_form` for any grid, each setting scored once.

    ``games`` are cut to seasons through 2024-25 here, so nothing later can reach a choice or a row.
    """

    def __init__(self, games: Sequence[shot_form.Game]) -> None:
        self.games = [g for g in games if g.season <= LAST_SEASON]
        self._scores: dict[shot_form.Settings, dict[str, Any]] = {}
        self._forms: dict[shot_form.Settings, pd.DataFrame] = {}

    def score(self, settings: shot_form.Settings) -> dict[str, Any]:
        """One ``adj`` row of `shot_form.tune`: squared next-game points-per-100 error by season."""
        if settings not in self._scores:
            form = shot_form.scored_form(self.games, settings)
            pred = shot_form.expected(form, "adj")
            sq = (form["y_ppp_home"] - pred["ppp_home"]) ** 2 + (form["y_ppp_away"] - pred["ppp_away"]) ** 2
            by = sq.groupby(form["season"]).agg(["sum", "count"])
            self._scores[settings] = {
                "variant": "adj",
                "settings": [settings.shrink_three, settings.shrink_ft, settings.half_life, settings.ridge],
                "seasons": {int(k): [float(v["sum"]), int(2 * v["count"])] for k, v in by.iterrows()},
            }
        return self._scores[settings]

    def tuning(self, grid: Sequence[shot_form.Settings]) -> dict[str, Any]:
        # as stored by v1: season keys are strings
        return json.loads(json.dumps({"grid": [self.score(s) for s in grid]}))

    def build(self, grid: Sequence[shot_form.Settings]) -> tuple[pd.DataFrame, dict[int, list[float]]]:
        """(form table, setting of each season). ``raw_`` columns come with the setting of the ``adj_``
        ones, which is not v1's choice for them; the model reads none.
        """
        tuning = self.tuning(grid)
        parts, picked = [], {}
        for season in sorted({g.season for g in self.games}):
            s = shot_form.chosen(tuning, "adj", season)
            if s not in self._forms:
                self._forms[s] = shot_form.compute_form(self.games, s)
            full = self._forms[s]
            parts.append(full[full["season"] == season])
            picked[season] = [s.shrink_three, s.shrink_ft, s.half_life, s.ridge]
        form = pd.concat(parts).sort_values(["date_et", "event_id"]).reset_index(drop=True)
        return form, picked


def require_v1_form(mine: pd.DataFrame, theirs: pd.DataFrame) -> None:
    """With v1's grid the builder must give v1's ``adj_`` columns, game for game and bit for bit."""
    theirs = theirs[theirs["season"] <= LAST_SEASON]
    a, b = (t.sort_values("event_id", ignore_index=True) for t in (mine, theirs))
    if a["event_id"].tolist() != b["event_id"].tolist():
        raise ValueError("with v1's grid the form table does not hold v1's games")
    for column in ("season", *ADJ):
        if not np.array_equal(a[column].to_numpy(float), b[column].to_numpy(float), equal_nan=True):
            raise ValueError(f"with v1's grid the form table does not reproduce v1 ({column})")


# ---- folds -----------------------------------------------------------------------------------------------


_PREPARED: dict[str, Any] = {}


def _builder(locked: common.Locked) -> Builder:
    """Built once per process, after checking that v1's grid gives v1's form and derived rows."""
    if "builder" not in _PREPARED:
        builder = Builder(shot_form.load_games())
        form, _ = builder.build(v1_grid())
        require_v1_form(form, fit.load_form(fit.LAST_DATE, locked.columns))
        keep = (locked.frame["season"] <= LAST_SEASON).to_numpy()
        d = common.derived(locked.frame[keep], form, locked.columns)
        pd.testing.assert_frame_equal(
            d.reset_index(drop=True), locked.d[keep].reset_index(drop=True), check_exact=True
        )
        _PREPARED["builder"] = builder
    return _PREPARED["builder"]


def claim() -> None:
    """Spend the one run before the wide grid is scored: a crash must not allow a second."""
    if _PREPARED.get("claimed"):
        return
    path = common.OUT / STARTED
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8") as handle:
            handle.write(f"{datetime.now(UTC).isoformat()}\n")
    except FileExistsError:
        raise SystemExit(f"{path} exists: idea {IDEA} has started its one run") from None
    _PREPARED["claimed"] = True


def fold(locked: common.Locked, target: int, off: bool) -> tuple[pd.DataFrame, dict[str, Any]]:
    """One target season with v1's tuned filter settings on the form of v1's grid (off) or the wide one."""
    if locked.columns != md.FORM_MEASURES:
        raise ValueError("idea 8 needs v1's winner to use the form table (C4)")
    builder = _builder(locked)
    if not off:
        claim()
    form, picked = builder.build(v1_grid() if off else wide_grid())
    keep = (locked.frame["season"] <= target).to_numpy()
    frame = locked.frame[keep]
    form = form[form["season"] <= target]
    d = common.derived(frame, form, locked.columns)
    parts = {}
    for name in md.system_names(locked.candidate):
        common.guard()
        parts[name] = common.walk(name, locked.settings[target][name], frame, d, locked.columns)
    common.guard()
    done = fit._finish(common.fold_job(locked.candidate, target, parts, frame, d, locked.columns))
    facts = d[list(ce.WIDTH_COLUMNS)].to_numpy(dtype=float)
    chosen = {
        "settings_by_season": {str(s): v for s, v in picked.items() if s <= target},
        "shape": done["shape"].to_dict(),
    }
    return common.game_rows(frame, done, facts, target), chosen


# ---- the pass rule ---------------------------------------------------------------------------------------


def gain_interval(gain: np.ndarray, days: np.ndarray, level: float) -> tuple[float, float]:
    """`evaluate._day_bootstrap` (same seed and draws) at another level."""
    _, at = np.unique(days, return_inverse=True)
    sums, counts = np.bincount(at, weights=gain), np.bincount(at)
    rng = np.random.default_rng(20261221)
    drawn = rng.integers(0, len(sums), size=(evaluate.DRAWS, len(sums)))
    means = sums[drawn].sum(axis=1) / counts[drawn].sum(axis=1)
    low, high = np.quantile(means, [(1 - level) / 2, (1 + level) / 2])
    return float(low), float(high)


def judge(new: pd.DataFrame, v1: pd.DataFrame) -> dict[str, Any]:
    """`compare.compare` without an extra bar, plus the 99% interval as information."""
    new, v1 = compare.check(new, "new", IDEA), compare.check(v1, "v1", IDEA)
    if len(new) != len(v1) or (new["event_id"] != v1["event_id"]).any():
        raise ValueError("the two files hold different games")
    for name in ("date_et", "season", "margin", "total"):
        if (new[name] != v1[name]).any():
            raise ValueError(f"the two files disagree on {name}")
    difference = evaluate.difference(new, v1)
    gain = difference["log_likelihood"]
    per_game = evaluate.losses(new)["log_likelihood"] - evaluate.losses(v1)["log_likelihood"]
    seasons = per_game.groupby(new["season"]).mean()
    checks = {
        "log_likelihood_gain": gain["difference"] >= compare.MIN_LOG_LIKELIHOOD_GAIN,
        "lower_bound_above_zero": gain["low"] > 0,
        "seasons_up": int((seasons > 0).sum()) >= compare.MIN_SEASONS_UP,
        **{f"{k}_not_worse": difference[k]["difference"] <= limit for k, limit in compare.MAX_WORSE.items()},
    }
    checks = {k: bool(v) for k, v in checks.items()}
    ok = np.isfinite(per_game.to_numpy())
    low, high = gain_interval(per_game.to_numpy()[ok], new["date_et"].to_numpy()[ok], 0.99)
    return {
        "idea": IDEA,
        "verdict": "PASS (candidate only)" if all(checks.values()) else "not adopted",
        "checks": checks,
        "games": len(new),
        "difference": difference,
        "log_likelihood_gain_by_season": {str(k): float(v) for k, v in seasons.items()},
        "log_likelihood_gain_99": {"low": low, "high": high},
    }


def run_compare() -> None:
    v1 = fit.OUT / "choose_rows_C4.csv.gz"
    out = common.OUT / f"compare_idea{IDEA}.json"
    if reason := compare.refuse_paths(v1, out):
        raise SystemExit(reason)
    rows = common.OUT / f"rows_idea{IDEA}.csv.gz"
    new, old = (pd.read_csv(p, dtype={"event_id": str}) for p in (rows, v1))
    result = judge(new, old)
    result["rows_sha256"] = hashlib.sha256(rows.read_bytes()).hexdigest()
    text = json.dumps(result, indent=1)
    out.write_text(text + "\n", encoding="utf-8")
    print(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--run", action="store_true", help="idea 8's one run over the folds")
    action.add_argument("--compare", action="store_true", help="the pass rule on that run's rows")
    args = parser.parse_args()
    if args.compare:
        run_compare()
        return
    for path in (common.OUT / STARTED, common.OUT / f"rows_idea{IDEA}.csv.gz"):
        if path.exists():
            raise SystemExit(f"{path} exists: idea {IDEA} has started its one run")
    common.guard()
    common.be_polite()
    sys.dont_write_bytecode = True
    with common.writes_only_under(CACHE_DIR, common.OUT):
        common.run_idea(IDEA, fold)


if __name__ == "__main__":
    main()
