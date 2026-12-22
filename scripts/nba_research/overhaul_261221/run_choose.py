"""Mechanical selection followed by descriptive tables. Only the lead runs this module."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import ndtr

from scripts.nba_research.overhaul_261221 import baselines as b
from scripts.nba_research.overhaul_261221 import correction, data, ratings
from scripts.nba_research.overhaul_261221 import evaluate as ev
from scripts.nba_research.overhaul_261221.assemble import (
    MARKETS,
    Frozen,
    aligned,
    blend_weight,
    main_forecast,
    own_forecast,
    own_gap,
)
from scripts.nba_research.overhaul_261221.common import heavy_slot
from scripts.nba_research.overhaul_261221.fit_shape import load_shapes
from scripts.nba_research.overhaul_261221.joint import JointShape, JointTable
from scripts.nba_research.overhaul_261221.lines import SIGMA_MONEYLINE, line_centres, scoring_lines

YEARS = (2022, 2023)
OWN = ("O1", "O2", "O3")
VERSIONS = ("W1", "W2")


def identity() -> dict:
    return {
        "plan_sha256": hashlib.sha256(data.PLAN.read_bytes()).hexdigest(),
        "code_sha256": data.code_hash(),
    }


def clean(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.generic):
        return clean(x.item())
    return None if isinstance(x, float) and not np.isfinite(x) else x


def encode(x: dict) -> str:
    return json.dumps(clean(x), allow_nan=False, sort_keys=True, indent=2)


def scored(g: pd.DataFrame, s: pd.DataFrame) -> pd.DataFrame:
    return g.assign(b2b_any=g[["b2b_home", "b2b_away"]].max(axis=1)).merge(s, on="event_id", validate="1:1")


def baselines(g: pd.DataFrame, inputs: dict, s: pd.DataFrame) -> list[pd.DataFrame]:
    return [
        b.champion_forecasts(g, inputs, s),
        b.champion_forecasts(g, inputs, s, total_centre="own"),
        b.anchor_forecasts(s),
        b.line_forecasts(s),
        b.close_forecasts(g, s),
    ]


def prepare_history(g: pd.DataFrame, pm: dict, shapes: dict[int, JointShape]) -> pd.DataFrame:
    ready = g[g.season.isin(shapes)]
    lines = line_centres(ready, pm, {k: JointTable(v) for k, v in shapes.items()}, allow_opener=False)
    out = g.copy()
    for m in MARKETS:
        out["L_" + m] = lines["L_" + m].reindex(g.index).where(g.season.isin(shapes), g["book_" + m])
        out["past_" + m] = g["close_" + m].fillna(out["L_" + m])
    return out


def parameters(
    label: str,
    shapes: dict[str, JointShape],
    history: pd.DataFrame,
    views: dict[str, pd.DataFrame],
    details: dict,
) -> Frozen:
    """History is already truncated, including the midseason cutoff of the final fit."""
    h = history[history.season >= 2019]
    gaps = {}
    weights = {}
    for key, view in views.items():
        gaps[key] = own_gap(view, h, None)
        weights[key] = {}
        details[key] = {}
        for m in MARKETS:
            x = aligned(view, h)["own_" + m]
            line = h["L_" + m]
            w, se = blend_weight(x, line, h[m])
            weights[key][m] = w
            details[key][m] = {"weight": w, "se": se, "n": (x.notna() & line.notna() & h[m].notna()).sum()}
    return Frozen(label, shapes, gaps, weights)


def distances(g: pd.DataFrame, views: dict) -> dict:
    pooled = {}
    cells = {}
    for m in MARKETS:
        errors = pd.DataFrame(
            {k: (aligned(views[k], g)["own_" + m] - g["L_" + m]) ** 2 for k in OWN}
        ).dropna()
        for y in YEARS:
            part = errors.loc[g.loc[errors.index, "season"] == y]
            if part.empty:
                raise ValueError("no common stamped lines")
            cells[f"{y}_{m}"] = dict(n=len(part), **part.mean().to_dict())
        if m == "margin":
            pooled = np.sqrt(errors.mean()).to_dict()
    path = ["O1"]
    decisions = {}
    for k in OWN[1:]:
        winner = path[-1]
        better = {cell: v[k] < v[winner] for cell, v in cells.items()}
        decisions[k] = {"reference": winner, "better": better, "take": all(better.values())}
        if all(better.values()):
            path.append(k)
    return {"mse": cells, "comparisons": decisions, "path": path, "margin_rms": pooled}


def compare(g: pd.DataFrame, f: pd.DataFrame, a: str, b: str) -> dict:
    loss = ev.losses(g, f[f.name.isin([a, b])])
    first, second = (loss[loss.name == key].set_index("event_id").sort_index() for key in (a, b))
    result = {}
    for y in (None, *YEARS):
        keep = first.season.isin(YEARS if y is None else [y])
        rows = {}
        for m, col in (ev.PRIMARY | {"joint": "log_pmf"}).items():
            sign = -1 if m == "joint" else 1
            x, z = sign * first.loc[keep, col], sign * second.loc[keep, col]
            ok = np.isfinite(x) & np.isfinite(z)
            pair = ev.paired(x, z, first.loc[keep, "date_et"])
            rows[m] = dict(candidate=x[ok].mean(), reference=z[ok].mean(), **asdict(pair))
        result[str(y or "both")] = rows
    return {"candidate": a, "reference": b, "loss": result}


def decide(g: pd.DataFrame, views: dict, by_shape: dict, pm: dict, s: pd.DataFrame) -> dict:
    distance = distances(g, views)
    stamped = g.L_margin.notna() & g.L_total.notna()
    paired = g[stamped]

    def main_row(k: str, v: str, key: str) -> pd.DataFrame:
        return main_forecast(
            k, by_shape[v], v, paired, pm, s, views[key], blend=k == "W3", allow_opener=False
        )

    path = distance["path"]
    w = pd.concat([main_row(v, v, path[-1]) for v in VERSIONS])
    shape = compare(paired, w, "W2", "W1")
    loss = shape["loss"]
    checks = {
        "clear": loss["both"]["joint"]["high"] < 0,
        **{str(y): loss[str(y)]["joint"]["diff"] < 0 for y in YEARS},
        **{
            m: loss["both"][m]["diff"] <= limit
            for m, limit in {"home": 0.0005, "margin": 0.02, "total": 0.02}.items()
        },
    }
    version = "W2" if all(checks.values()) else "W1"
    fixed = by_shape[version]
    shape.update(checks=checks, take=version)
    own_rows = pd.concat([own_forecast(k, fixed, version, g, s, views[k]) for k in path])
    tests = {}
    selected = "O1"
    for k in reversed(path[1:]):
        trial = compare(g, own_rows, k, "O1")
        metrics = [trial["loss"]["both"][m] for m in ev.MARKETS]
        trial.update(
            no_clear_harm=all(r["low"] <= 0 for r in metrics), higher=sum(r["diff"] > 0 for r in metrics)
        )
        trial["passed"] = trial["no_clear_harm"] and trial["higher"] <= 1
        tests[k] = trial
        if trial["passed"]:
            selected = k
            break
    forecasts = pd.concat([w, main_row("W3", version, selected), b.anchor_forecasts(s)])
    blend = compare(paired, forecasts, "W3", version)
    metrics = [blend["loss"]["both"][m] for m in ev.MARKETS]
    blend.update(clear=any(r["high"] < 0 for r in metrics), no_harm=all(r["diff"] <= 0 for r in metrics))
    take = blend["clear"] and blend["no_harm"]
    main = "W3" if take else version
    anchor = ev.verdict_2(paired, forecasts, main)
    return {
        "distance": distance,
        "shape": shape,
        "own_checks": tests,
        "blend_test": blend,
        "verdict_2": anchor,
        "o4_trigger": all(distance["margin_rms"][k] > 2 for k in OWN[1:]),
        "o4_built": False,
        "choice": {"main": main, "shape": version, "own": selected, "blend": take},
    }


CAVEATS = """## Caveats

- Injury inputs remain unchanged. They correlate with later line movement, but their timestamps match
  report creation times. Older sportsbook quotes may favour the own view and W3 during choosing.
- Cached player inputs use ESPN tip minus 60 minutes. The venue start was earlier in 10 final-window
  games and 11 earlier games. Injury inputs may be too recent for both the own view and champions.
  Prices already use the earlier start.
- The minimum trade size depends on lifetime contract volume, including later trading. Retained trades
  occurred before the cutoff. The one-minute midpoint comparison bounds the observed pricing noise.
- The 2021 rehearsal checks the pipeline. Settings were tuned through 2021, so it provides no independent
  validation.

Pooled tables require stamped scoring lines and forecast centres in both markets. Source tables retain
other games separately. Verdicts use the comparison games specified in the plan.

"""


def tables(g: pd.DataFrame, f: pd.DataFrame, *, in_sample: bool) -> dict[str, pd.DataFrame]:
    """Summary on available rows, differences always on the intersection for that reference."""
    main = f[f.name == ("main" if "main" in set(f.name) else "W1")]
    centres = aligned(main, g)
    stamped = g[["x_src_margin", "x_src_total"]].isin(["books", "pm"]).all(axis=1)
    stamped &= centres.centre_src_margin.isin(["books", "pm", "pm_ml"])
    stamped &= centres.centre_src_total.isin(["books", "pm"])
    pooled = g[stamped]
    agreement = []
    for name, part in f[f.event_id.isin(pooled.event_id)].groupby("name"):
        have = part.dropna(subset=["p_home", "margin_point"])
        agreement.append(
            {
                "name": name,
                "n": len(have),
                "favourite_differs": ((have.p_home > 0.5) != (have.margin_point > 0)).mean(),
                "mean_abs_gap": (have.p_home - ndtr(have.margin_point / SIGMA_MONEYLINE)).abs().mean(),
            }
        )
    summaries = []
    pairs = []
    ladders = []
    loss = ev.losses(g, f)
    matrices = {m: loss.pivot(index="event_id", columns="name", values=col) for m, col in ev.PRIMARY.items()}
    subsets = [("all", "all", pooled)]
    for group, labels in ev.groups(g).items():
        subsets.extend(
            (group, str(value), g.loc[idx]) for value, idx in labels.groupby(labels).groups.items()
        )
    for season, year in g.groupby("season"):
        for sources, part in year.groupby(["x_src_margin", "x_src_total"]):
            subsets.append(("season_sources", f"{season} / {' / '.join(sources)}", part))
    # An opener used for scoring can coexist with a stamped moneyline-only forecast.
    for season, year in g.groupby("season"):
        for sources, idx in (
            centres.loc[year.index].groupby(["centre_src_margin", "centre_src_total"]).groups.items()
        ):
            subsets.append(("season_centres", f"{season} / {' / '.join(sources)}", g.loc[idx]))
    # A single-source label can hide an opener in the other market.
    split = []
    for group, value, part in subsets:
        if group in {"source_margin", "source_total", "season_sources", "season_centres"}:
            for flags, idx in part.groupby(
                [
                    part.x_src_margin.eq("opener")
                    | centres.loc[part.index, "centre_src_margin"].eq("opener"),
                    part.x_src_total.eq("opener") | centres.loc[part.index, "centre_src_total"].eq("opener"),
                ]
            ).groups.items():
                suffix = "".join(f" / {m} opener" for m, flag in zip(MARKETS, flags, strict=True) if flag)
                split.append((group, value + suffix, g.loc[idx]))
        else:
            part = part[stamped.loc[part.index]]
            if not part.empty:
                split.append((group, value, part))
    for group, value, part in split:
        subset = f[f.event_id.isin(part.event_id)]
        summary = ev.summary(part, subset)
        summary["in_sample_champion"] = summary.name.str.startswith("champion") & in_sample
        summaries.append(summary.assign(group=group, value=value))
        if group in (
            "all",
            "season_part",
            "season_sources",
            "season_centres",
            "source_margin",
            "source_total",
        ):
            ladders.append(ev.ladder(part, subset).assign(group=group, value=value))
        for market, matrix in matrices.items():
            scores = matrix.loc[part.event_id]
            for ref in ("champion", "line"):
                for name in scores:
                    if name == ref:
                        continue
                    x, z = scores[name].to_numpy(), scores[ref].to_numpy()
                    ok = np.isfinite(x) & np.isfinite(z)
                    pair = ev.paired(x, z, part.date_et)
                    pairs.append(
                        dict(
                            group=group,
                            value=value,
                            market=market,
                            name=name,
                            reference=ref,
                            candidate_mean=x[ok].mean() if ok.any() else np.nan,
                            reference_mean=z[ok].mean() if ok.any() else np.nan,
                            **asdict(pair),
                        )
                    )
    return {
        "Summary": pd.concat(summaries),
        "Paired differences": pd.DataFrame(pairs),
        "Ladder": pd.concat(ladders),
        "Agreement": pd.DataFrame(agreement),
    }


def render(report: dict, frames: dict[str, pd.DataFrame]) -> str:
    sections = []
    for title, frame in frames.items():
        report[title] = frame.to_dict("records")
        pretty = frame.copy()
        for col in ("favourite_differs", "mean_abs_gap"):
            if col in pretty:
                pretty[col] = pretty[col].map(lambda x: f"{x:.1%}" if np.isfinite(x) else "-")
        sections.append("## " + title + "\n\n" + ev.to_markdown(pretty))
    return "\n".join(sections)


def run() -> dict:
    games, inputs = data.load_training()
    pm = data.load_polymarket_quotes()
    shapes = {v: load_shapes(v) for v in VERSIONS}
    games = games[games.season >= 2018].reset_index(drop=True)

    def shape_map(v: str) -> dict:
        # No shape exists for burn-in. Use the prepared sportsbook centres there.
        return {int(y): shapes[v][str(y)] for y in games.season.unique() if y >= 2019}

    history = prepare_history(games, pm, shape_map("W1"))
    views = correction.own_view(history, inputs, ratings.load_settings(), correction.load_plan())
    for k, view in views.items():
        view.attrs["name"] = k
    display = games[games.season >= 2022]

    def freeze_all(h: pd.DataFrame, details: dict) -> dict:
        return {
            int(y): parameters(
                str(y),
                {v: shapes[v][str(y)] for v in VERSIONS},
                h[h.season < y],
                views,
                details.setdefault(str(y), {}),
            )
            for y in display.season.unique()
        }

    all_details = {v: {} for v in VERSIONS}
    by_shape = {
        "W1": freeze_all(history, all_details["W1"]),
        "W2": freeze_all(prepare_history(games, pm, shape_map("W2")), all_details["W2"]),
    }
    choose = history[history.season.isin(YEARS)]
    s = scoring_lines(choose, pm)
    report = decide(scored(choose, s), views, by_shape, pm, s)
    choice = report["choice"]
    version = choice["shape"]
    fixed, details = by_shape[version], all_details[version]
    choice.update(identity(), decided_utc=datetime.now(UTC).isoformat())
    report.update(weights=details, widths={str(y): v.own_extra_sd for y, v in fixed.items()})
    s = scoring_lines(display, pm)
    rows = baselines(display, inputs, s)
    for k in OWN:
        rows.append(own_forecast(k, fixed, version, display, s, views[k]))
    for y, g in display.groupby("season"):
        for k in (*VERSIONS, "W3"):
            rows.append(
                main_forecast(
                    k,
                    fixed,
                    version if k == "W3" else k,
                    g,
                    pm,
                    s,
                    views[choice["own"]],
                    blend=k == "W3",
                    allow_opener=y in (2024, 2025),
                )
            )
    f = pd.concat(rows, ignore_index=True)
    g = scored(display, s)
    f.merge(g, on="event_id", validate="m:1").to_pickle(data.SCRATCH / "choose_rows.pkl")
    md = (
        f"# Choosing {choice['main']} and {choice['own']}\n\nChampions are in sample. "
        "Joint comparisons use negative log probability.\n\n"
    )
    md += CAVEATS
    md += "## Choosing comparisons\n\n"
    comparisons = []
    for trial in [report["shape"], *report["own_checks"].values(), report["blend_test"]]:
        for window, values in trial["loss"].items():
            for market, metrics in values.items():
                comparisons.append(
                    {
                        "name": trial["candidate"],
                        "against": trial["reference"],
                        "season": window,
                        "market": market,
                        **metrics,
                    }
                )
    md += ev.to_markdown(pd.DataFrame(comparisons))
    md += "\n## Own mean squared distance to W1\n\n"
    md += ev.to_markdown(pd.DataFrame([{"cell": k, **v} for k, v in report["distance"]["mse"].items()]))
    md += "\n## Against the anchor\n\n"
    md += ev.to_markdown(pd.DataFrame([{"market": m, **v} for m, v in report["verdict_2"].items()]))
    md += render(report, tables(g, f, in_sample=True))
    (data.OUT / "choose_tables.md").write_text(md, encoding="utf8")
    for name, payload in (("choose", report), ("choice", choice)):
        (data.OUT / f"{name}.json").write_text(encode(payload), encoding="utf8")
    return choice


def main() -> None:
    with heavy_slot("choose"):
        print(encode(run()))


if __name__ == "__main__":
    main()
