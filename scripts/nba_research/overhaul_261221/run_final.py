"""Freeze, forecast once, then score the persisted rows without reloading games."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from scripts.nba_research.overhaul_261221 import correction as corr
from scripts.nba_research.overhaul_261221 import data, ratings
from scripts.nba_research.overhaul_261221 import evaluate as ev
from scripts.nba_research.overhaul_261221 import run_choose as rc
from scripts.nba_research.overhaul_261221.assemble import MARKETS, Frozen, main_forecast, own_forecast
from scripts.nba_research.overhaul_261221.common import heavy_slot
from scripts.nba_research.overhaul_261221.fit_shape import load_shapes
from scripts.nba_research.overhaul_261221.joint import shape_from_dict
from scripts.nba_research.overhaul_261221.lines import scoring_lines


@dataclass(frozen=True)
class Run:
    season: int | None = None

    def __post_init__(self) -> None:
        if self.season is not None and self.season not in range(2021, 2026):
            raise ValueError("rehearsal requires 2021 through 2025")

    def path(self, file: str) -> Path:
        if self.season is None:
            return data.OUT / file
        return data.SCRATCH / f"rehearsal_{self.season}_{file}"

    def choice(self) -> dict:
        if self.season is not None:
            # Exercise both optional branches without using a later selection.
            return dict(main="W3", shape="W2", own="O3", blend=True, **rc.identity())
        choice = json.loads(self.path("choice.json").read_text(encoding="utf8"))
        if any(choice[k] != v for k, v in rc.identity().items()):
            raise ValueError("choice plan or code changed")
        return choice

    def history(self) -> tuple[pd.DataFrame, dict]:
        games, inputs = data.load_training()
        if self.season is not None:
            games = games[games.season <= self.season]
        return games[games.season >= 2018].reset_index(drop=True), inputs


def digest(payload: dict) -> str:
    return hashlib.sha256(rc.encode(payload).encode()).hexdigest()


def pack(model: corr.Correction) -> dict:
    if not isinstance(model.model, Ridge):
        raise TypeError("expected the registered ridge correction")
    return {
        "names": model.names,
        "median": model.median.tolist(),
        "mean": model.mean.tolist(),
        "scale": model.scale.tolist(),
        "coef": model.model.coef_.tolist(),
        "intercept": model.model.intercept_,
    }


def unpack(m: str, row: dict) -> corr.Correction:
    model = Ridge()
    model.coef_ = np.array(row["coef"])
    model.intercept_ = row["intercept"]
    model.n_features_in_ = len(model.coef_)
    return corr.Correction(
        m, tuple(row["names"]), np.array(row["median"]), np.array(row["mean"]), np.array(row["scale"]), model
    )


def freeze(run: Run) -> None:
    choice = run.choice()
    if run.path("final_rows.csv.gz").exists():
        raise FileExistsError("window already forecast")
    anchor = None
    if run.season is None:
        decisions = json.loads(run.path("choose.json").read_text(encoding="utf8"))
        if decisions["choice"] != choice:
            raise ValueError("inconsistent choice")
        anchor = decisions["verdict_2"]
    games, inputs = run.history()
    if run.season is not None:
        games = games[games.season < run.season]
    label = str(run.season or "final")
    version = choice["shape"]
    shape = load_shapes(version)[label]
    history = rc.prepare_history(
        games, data.load_polymarket_quotes(), dict.fromkeys(games.season.unique(), shape)
    )
    settings = json.loads(ratings.SETTINGS_PATH.read_text(encoding="utf8"))[
        "final" if run.season is None else "tuned_2019_2021"
    ]
    plan = corr.load_plan()
    views = corr.own_view(history, inputs, ratings.settings_from_dict(settings), plan)
    selected = choice["own"]
    models = {}
    if selected == "O3":
        for m, (kind, strength) in plan.choice.items():
            base = views["O2"].rename(columns={"own_" + m: "forecast"})
            models[m] = pack(
                corr.fit_correction(
                    history, inputs, base, m, before_season=None, kind=kind, strength=strength
                )
            )
    fixed = rc.parameters(label, {version: shape}, history, {k: views[k] for k in {"O1", selected}}, {})
    if not choice["blend"]:
        for weights in fixed.blend_weight.values():
            weights.update(margin=0.0, total=0.0)
    payload = {
        "choice": choice,
        "settings": settings,
        "corrections": models,
        "fixed": asdict(fixed),
        "anchor": anchor,
    }
    payload["sha256"] = digest(payload)
    run.path("frozen_final.json").write_text(rc.encode(payload), encoding="utf8")


def apply_views(games: pd.DataFrame, inputs: dict, payload: dict) -> dict:
    settings = ratings.settings_from_dict(payload["settings"])
    selected = payload["choice"]["own"]
    views = {}
    for name in sorted({"O1", selected}):
        view = games[["event_id"]].copy()
        for m in MARKETS:
            base = ratings.run_filter(
                games, m, settings["O1" if name == "O1" else "O2"][m], use_lines=name != "O1"
            )
            if name == "O3":
                model = unpack(m, payload["corrections"][m])
                view["own_" + m] = corr.apply_correction(model, games, inputs, base).to_numpy()
            else:
                view["own_" + m] = base.forecast.to_numpy()
        view.attrs["name"] = name
        views[name] = view
    return views


def check_quotes(pm: dict) -> None:
    """Reject missing, empty or stale input before spending the single final read."""
    dates = []
    for row in pm.values():
        if not any(row.get(k) for k in ("spread", "total", "ml")):
            continue
        day = row.get("date_et") or row.get("date")
        stamp = row.get("decision_utc") or row.get("tip")
        if not day and stamp:
            day = data.parse(stamp).astimezone(data.ET).date().isoformat()
        dates.append(day)
    if not dates:
        raise ValueError("Polymarket quote table missing or empty")
    if any(dates) and not any(day and day >= data.FINAL_FROM_ET for day in dates):
        raise ValueError("Polymarket quotes end before the final window")


def forecast(run: Run, reason: str = "") -> dict:
    path = run.path("final_rows.csv.gz")
    if path.exists():
        raise FileExistsError(path)
    choice = run.choice()
    payload = json.loads(run.path("frozen_final.json").read_text(encoding="utf8"))
    checksum = payload.pop("sha256")
    row = payload["fixed"]
    if (
        digest(payload) != checksum
        or choice != payload["choice"]
        or row["label"] != str(run.season or "final")
    ):
        raise ValueError("frozen file mismatch")
    version = choice["shape"]
    shape = shape_from_dict(row["shapes"][version])
    fixed = Frozen(row["label"], {version: shape}, row["own_extra_sd"], row["blend_weight"])
    pm = data.load_polymarket_quotes()
    if run.season is None:
        if not reason.strip():
            raise ValueError("final forecast requires --reason")
        check_quotes(pm)
        # Reserve the path before opening the window. A failed read must not be silently retried.
        path.touch(exist_ok=False)
        games, inputs = data.load_games(final=True, reason=reason)
        games = games[games.season >= 2018].reset_index(drop=True)
        keep = games.date_et >= data.FINAL_FROM_ET
    else:
        games, inputs = run.history()
        keep = games.season == run.season
    history = rc.prepare_history(games, pm, dict.fromkeys(games.season.unique(), shape))
    views = apply_views(history, inputs, payload)
    window = history[keep]
    mapping = dict.fromkeys(window.season.unique(), fixed)
    s = scoring_lines(window, pm)
    rows = rc.scored(window, s).set_index("event_id")
    rows["frozen_sha256"] = checksum
    rows["choose_anchor"] = json.dumps(payload["anchor"])
    rows["selection"] = json.dumps(choice)
    frames = rc.baselines(window, inputs, s)
    own = views[choice["own"]]
    frames.extend(
        [
            main_forecast(
                "main", mapping, version, window, pm, s, own, blend=choice["blend"], allow_opener=False
            ),
            own_forecast("own", mapping, version, window, s, own),
            own_forecast("O1", mapping, version, window, s, views["O1"]),
        ]
    )
    counts = {"rows": len(rows), "missing": {}}
    for frame in frames:
        name = frame.name.iloc[0]
        counts["missing"][name] = frame[["p_home", "margin_point", "total_point"]].isna().sum().to_dict()
        rows = rows.join(
            frame.drop(columns="name").set_index("event_id").add_prefix(name + "."), validate="1:1"
        )
    rows.to_csv(path, compression="gzip", mode="w" if run.season is None else "x")
    return counts


def reproduce(rows: pd.DataFrame) -> list[dict]:
    checks = []
    for start, end, n, margin, brier in (
        ("2025-11-03", "2026-02-22", 762, 11.019, 0.2159),
        ("2026-02-23", "2026-06-30", 466, 11.356, 0.1787),
    ):
        part = rows[rows.date_et.between(start, end)]
        losses = {
            "margin": ((part.margin - part["champion.margin_point"]).abs(), n, margin, 0.002),
            "home": ((part["champion.p_home"] - (part.margin > 0).astype(float)) ** 2, n, brier, 0.0002),
        }
        if start == data.FINAL_FROM_ET:
            # 15.161 is `base_4layer`, the four-part total production serves. PLAN amendment 19 quotes 15.100,
            # which is `v14_blend`, a research variant never served (DEVIATIONS.md, deviation 1).
            losses["total"] = ((part.total - part["champion.total_point"]).abs(), 759, 15.161, 0.002)
        for m, (values, size, target, tol) in losses.items():
            check = {
                "start": start,
                "end": end,
                "market": m,
                "n": int(values.count()),
                "actual": float(values.mean()),
                "expected_n": size,
                "expected": target,
                "tolerance": tol,
            }
            if check["n"] != size or not abs(check["actual"] - target) <= tol + 1e-12:
                raise ValueError(f"champion reproduction failed {check}")
            checks.append(check)
    return checks


def score(run: Run) -> dict:
    rows = pd.read_csv(run.path("final_rows.csv.gz"), dtype={"event_id": str}, float_precision="round_trip")
    checks = reproduce(rows) if run.season is None else []
    frames = []
    for name in ("champion", "champion_own_centre", "anchor", "line", "close", "main", "own", "O1"):
        part = rows.filter(regex=rf"^{name}\.")
        part.columns = part.columns.str.removeprefix(name + ".")
        frames.append(part.assign(name=name, event_id=rows.event_id))
    f = pd.concat(frames, ignore_index=True)
    verdicts = {k: ev.verdict_1(rows, f, k, kind=k) for k in ("main", "own")}
    anchor = ev.verdict_2(rows, f, "main")
    prior = json.loads(rows.choose_anchor.iloc[0]) if run.season is None else None
    adds = ev.verdict_2_adds(prior, anchor) if prior else {}
    report = {
        "reproduction": checks,
        "verdict_1": verdicts,
        "verdict_2": anchor,
        "choose_anchor": prior,
        "adds": adds,
        "choice": json.loads(rows.selection.iloc[0]),
        "frozen_sha256": rows.frozen_sha256.iloc[0],
    }
    md = f"# {'Rehearsal ' + str(run.season) if run.season else 'Final window'}\n\n"
    md += rc.CAVEATS
    for name, v in verdicts.items():
        md += f"## {name}\n\n" + ev.verdict_markdown(v) + "\n"
    md += "## Against the anchor\n\n" + ev.to_markdown(
        pd.DataFrame(
            [
                dict(
                    market=m,
                    **r,
                    verdict=("adds" if adds[m] else "equal to the anchor") if adds else "rehearsal",
                )
                for m, r in anchor.items()
            ]
        )
    )
    md += rc.render(report, rc.tables(rows, f, in_sample=run.season is not None))
    run.path("final.json").write_text(rc.encode(report), encoding="utf8")
    run.path("final_tables.md").write_text(md, encoding="utf8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("freeze", "forecast", "score"))
    parser.add_argument("--rehearse", type=int)
    parser.add_argument("--reason", default="")
    args = parser.parse_args()
    run = Run(args.rehearse)
    with heavy_slot("final " + args.step):
        if args.step == "freeze":
            freeze(run)
        elif args.step == "forecast":
            print(rc.encode(forecast(run, args.reason)))
        else:
            score(run)


if __name__ == "__main__":
    main()
