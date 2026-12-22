"""nba-pure-v1: final scores, player strengths and the schedule in, one score distribution per game out.

`update` replays the whole history, so the state never depends on how often it was called. `forecast`
refuses a game whose date is not after every date the state has seen: a rating may only use earlier days.
No quote can reach this file; `inputs.check` raises on any column outside the allow-list.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scripts.nba_research.pure_prob_v1 import centres as ce
from scripts.nba_research.pure_prob_v1 import inputs
from scripts.nba_research.pure_prob_v1.shape import ScoreDistribution, Shape

VERSION = "nba-pure-v1"
CANDIDATES = ("C1", "C2", "C3", "C4")  # simplest first; ties go to the earlier one
FORM_MEASURES = ("shots", "pace")  # what C4 adds, see `with_form`
FORM_FROM = 2019  # first season that is scored in tuning: from here every game needs its form
_FORM_GAME = ("lg_off", "lg_pace", "hca")
_FORM_SIDE = tuple(f"{c}_{s}" for c in ("off", "def", "pace") for s in ("home", "away"))
# Written out here, not read from shot_form.py, so that a column added there is refused until listed.
FORM_ALLOWED = ("event_id", "date_et", "season") + tuple(
    f"{p}_{c}" for p in ("adj", "raw") for c in (*_FORM_SIDE, *_FORM_GAME)
)


@dataclass(frozen=True)
class Spec:
    """A candidate with its fitted settings: everything except what the games themselves teach."""

    candidate: str
    settings: dict[str, dict[str, float]]  # system name -> settings
    c1_share: tuple[float, float] = (1.0, 1.0)  # C3 only: weight of C1 in the margin and in the total
    form: tuple[str, ...] = ()  # C4 only

    def systems(self) -> list[ce.System]:
        known = {s.name: s for s in (ce.C1_MARGIN, ce.C1_TOTAL, ce.C2, ce.with_form(self.form))}
        return [known[name] for name in system_names(self.candidate)]

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate": self.candidate,
            "settings": self.settings,
            "c1_share": list(self.c1_share),
            "form": list(self.form),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Spec:
        share = d["c1_share"]
        return cls(d["candidate"], d["settings"], (float(share[0]), float(share[1])), tuple(d["form"]))


def system_names(candidate: str) -> tuple[str, ...]:
    return {
        "C1": ("C1_margin", "C1_total"),
        "C2": ("C2",),
        "C3": ("C1_margin", "C1_total", "C2"),
        "C4": ("C4",),
    }[candidate]


@dataclass
class Centres:
    """Forecast mean and centre variance, (games, [margin, total])."""

    mean: np.ndarray
    variance: np.ndarray


def combine(spec: Spec, parts: dict[str, tuple[np.ndarray, np.ndarray]]) -> Centres:
    """One centre per market from the systems' (games, markets) means and variances."""

    def c1() -> tuple[np.ndarray, np.ndarray]:
        pair = (parts["C1_margin"], parts["C1_total"])
        return np.hstack([p[0] for p in pair]), np.hstack([p[1] for p in pair])

    if spec.candidate == "C1":
        return Centres(*c1())
    if spec.candidate in ("C2", "C4"):
        return Centres(*parts[spec.candidate])
    w = np.array(spec.c1_share)
    (m1, v1), (m2, v2) = c1(), parts["C2"]
    # Both read the same scores, so their errors are taken as fully correlated: the standard deviations add.
    return Centres(w * m1 + (1 - w) * m2, (w * np.sqrt(v1) + (1 - w) * np.sqrt(v2)) ** 2)


@dataclass(frozen=True)
class Forecast:
    """One row per game in `table`, in the order asked for, and the distribution behind it."""

    table: pd.DataFrame
    distribution: ScoreDistribution


@dataclass
class _Learned:
    teams: dict[str, int] = field(default_factory=dict)
    memory: ce.Memory = field(default_factory=ce.Memory)
    states: dict[str, ce.State] = field(default_factory=dict)
    through: str = ""  # last ET date whose scores are inside


def with_form(
    d: pd.DataFrame, frame: pd.DataFrame, form: pd.DataFrame | None, columns: Sequence[str]
) -> pd.DataFrame:
    """`d` plus the edge and sum of each measure in `columns`, from shot_form.build_form's table.

    shots: expected points per 100 possessions from the luck-adjusted ratings, home court left out.
    pace: the points that the pace ratings add to an average game.
    """
    if form is not None:
        banned = [c for c in form.columns if c not in FORM_ALLOWED]
        if banned:
            raise ValueError(f"form columns outside the nba-pure-v1 allow-list: {banned}")
    unknown = [c for c in columns if c not in FORM_MEASURES]
    if unknown:
        raise ValueError(f"form measures outside the nba-pure-v1 allow-list: {unknown}")
    if not columns:
        return d
    if form is None:
        raise ValueError("this candidate needs the form table")
    ids = frame["event_id"].astype(str)
    lookup = form.set_index(form["event_id"].astype(str)).drop(columns=["event_id", "date_et", "season"])
    if missing := sorted(set(ids) - set(lookup.index)):
        raise ValueError(f"{len(missing)} games have no form row, first {missing[0]}")
    f = lookup.loc[ids].reset_index(drop=True)
    home, away = f["adj_off_home"] + f["adj_def_away"], f["adj_off_away"] + f["adj_def_home"]
    fast = f["adj_pace_home"] + f["adj_pace_away"] - 2 * f["adj_lg_pace"]
    terms = {
        "shots_edge": home - away,
        "shots_sum": home + away - 4 * f["adj_lg_off"],
        "pace_edge": 0.0 * fast,
        "pace_sum": fast * 2 * f["adj_lg_off"] / 100.0,
    }
    # The very first games of the data have no form yet; they only warm the ratings up.
    warm = (frame["season"] < FORM_FROM).to_numpy()
    out = {}
    for name in (f"{c}_{k}" for c in columns for k in ("edge", "sum")):
        value = terms[name].to_numpy(dtype=float)
        if not np.isfinite(value[~warm]).all():
            raise ValueError(f"a game has an empty form row ({name})")
        out[name] = np.where(np.isfinite(value), value, 0.0)
    return d.assign(**out)


class PureModel:
    def __init__(self, spec: Spec, shape: Shape, learned: _Learned | None = None) -> None:
        self.spec, self.shape = spec, shape
        self._learned = learned or _Learned()

    @property
    def through(self) -> str:
        return self._learned.through

    def _run(
        self, frame: pd.DataFrame, learned: _Learned, form: pd.DataFrame | None, *, learn: bool
    ) -> tuple[Centres, pd.DataFrame]:
        d = with_form(ce.derive(frame, learned.memory), frame, form, self.spec.form)
        parts = {}
        for system in self.spec.systems():
            mean, variance, state = ce.run_filter(
                system,
                [self.spec.settings[system.name]],
                ce.build_rows(system, d, frame, learned.teams),
                frame,
                d["usable"].to_numpy(),
                ce.score_matrix(system, frame) if learn else None,
                learned.states.get(system.name),
            )
            learned.states[system.name] = state
            parts[system.name] = (mean[0], variance[0])
        return combine(self.spec, parts), d

    def _distribution(self, centres: Centres, d: pd.DataFrame) -> ScoreDistribution:
        return ScoreDistribution(
            self.shape,
            centres.mean[:, 0],
            centres.mean[:, 1],
            centres.variance[:, 0],
            centres.variance[:, 1],
            d[list(ce.WIDTH_COLUMNS)].to_numpy(dtype=float),
        )

    @staticmethod
    def _played(history: pd.DataFrame) -> pd.DataFrame:
        done = history["home_score"].notna() & history["away_score"].notna()
        level = done & (history["home_score"] == history["away_score"])
        if level.any():
            # 0-0 is how a game that has not started looks in some feeds.
            raise ValueError(f"game {history.loc[level, 'event_id'].iloc[0]} has a level score: not a result")
        return history[done & (history["season"] >= ce.FIRST_SEASON)].reset_index(drop=True)

    def walk(self, history: pd.DataFrame, form: pd.DataFrame | None = None) -> tuple[pd.DataFrame, Forecast]:
        """Each played game forecast from earlier dates only. Leaves this model's own state alone."""
        inputs.check(history)
        frame = self._played(history)
        centres, d = self._run(frame, _Learned(), form, learn=True)
        ok = d["usable"].to_numpy()
        frame, d = frame[ok].reset_index(drop=True), d[ok].reset_index(drop=True)
        distribution = self._distribution(Centres(centres.mean[ok], centres.variance[ok]), d)
        return frame, Forecast(summary(frame, distribution), distribution)

    def update(self, history: pd.DataFrame, form: pd.DataFrame | None = None) -> PureModel:
        """Learn from every played game of `history`, starting again from the first one."""
        inputs.check(history)
        frame = self._played(history)
        learned = _Learned()
        self._run(frame, learned, form, learn=True)
        learned.through = str(frame["date_et"].astype(str).max()) if len(frame) else ""
        self._learned = learned
        return self

    def forecast(self, rows: pd.DataFrame, form: pd.DataFrame | None = None) -> Forecast:
        inputs.check(rows)
        if not self.through:
            raise ValueError("the model has no history yet: call update first")
        frame = rows.reset_index(drop=True)
        if (frame["date_et"].astype(str) <= self.through).any():
            raise ValueError(
                f"the ratings already hold scores through {self.through}: too late for these games"
            )
        # Work on a copy: a forecast must not move the ratings.
        centres, d = self._run(frame, _thaw(_freeze(self._learned)), form, learn=False)
        distribution = self._distribution(centres, d)
        return Forecast(summary(frame, distribution), distribution)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": VERSION,
            "spec": self.spec.to_dict(),
            "shape": self.shape.to_dict(),
            "learned": _freeze(self._learned),
        }

    def save(self, path: Path | str) -> None:
        Path(path).write_text(json.dumps(self.to_dict()) + "\n", encoding="utf-8")


def _freeze(learned: _Learned) -> dict[str, Any]:
    return {
        "teams": dict(learned.teams),
        "memory": learned.memory.to_dict(),
        "states": {k: s.to_dict() for k, s in learned.states.items()},
        "through": learned.through,
    }


def _thaw(d: dict[str, Any]) -> _Learned:
    return _Learned(
        {k: int(v) for k, v in d["teams"].items()},
        ce.Memory.from_dict(d["memory"]),
        {k: ce.State.from_dict(s) for k, s in d["states"].items()},
        d["through"],
    )


def summary(frame: pd.DataFrame, distribution: ScoreDistribution) -> pd.DataFrame:
    margin_mean, margin_sd = distribution.margin_moments()
    total_mean, total_sd = distribution.total_moments()
    return pd.DataFrame(
        {
            "event_id": frame["event_id"].astype(str).to_numpy(),
            "p_home": distribution.p_home,
            "margin_mean": margin_mean,
            "total_mean": total_mean,
            "margin_sd": margin_sd,
            "total_sd": total_sd,
        }
    )


def load(path: Path | str) -> PureModel:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if d["version"] != VERSION:
        raise ValueError(f"{path} holds {d['version']!r}, not {VERSION}")
    return PureModel(Spec.from_dict(d["spec"]), Shape.from_dict(d["shape"]), _thaw(d["learned"]))
