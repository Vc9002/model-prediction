"""Baseline forecasts for `nba-joint-v1`: the three current champions, the anchor, the 60-minute line and
the close (PLAN.md section 6, SPEC.md section 6).

The champions are scored by their own serving functions on the cached 60-minute inputs. Every number is
oriented as in the rest of the study: margins are home minus away, `p_cover` is P(margin > x_margin) and
`p_over` is P(total > x_total).

The champion total's over chance is the SERVED one (PLAN.md amendment 20):
`cli/forecast_nba_anchor_v10.py` (around line 904) passes the 60-minute market anchor to
`price_v14_total_decision`, so 80% is the quote and 20% the classifier, and it exists only with a stamped
total line. `champion_own_centre` puts the champion's own four-part total in the normal term instead; it
is shown only. The point forecast is the four-part total in both.

Champion rows before 2025-11-03 are in-sample for the champions.
"""

from __future__ import annotations

import json
import math
import pickle
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.special import ndtr

from model_prediction.features.nba_player_ratings import POSTSEASON_TYPES
from model_prediction.models import nba_ml_v13, nba_spread_v13, nba_total_v14
from scripts.nba_research.overhaul_261221.common import heavy_slot
from scripts.nba_research.overhaul_261221.data import (
    ANCHOR_SIGMA_SPREAD,
    ANCHOR_SIGMA_TOTAL,
    OUT,
    REPO,
    SCRATCH,
    STUDY_CHAMPION_TOTAL,
    load_polymarket_quotes,
    load_training,
)
from scripts.nba_research.overhaul_261221.lines import SIGMA_MONEYLINE, anchor_lines, scoring_lines

MARGIN_STEPS = {"p_m_m8": -8.0, "p_m_m4": -4.0, "p_cover": 0.0, "p_m_p4": 4.0, "p_m_p8": 8.0}
TOTAL_STEPS = {"p_t_m12": -12.0, "p_t_m6": -6.0, "p_over": 0.0, "p_t_p6": 6.0, "p_t_p12": 12.0}
COLUMNS = (
    ["event_id", "name", "p_home", "margin_point", "total_point", "p_cover", "p_over"]
    + [c for c in MARGIN_STEPS if c != "p_cover"]
    + [c for c in TOTAL_STEPS if c != "p_over"]
    + ["log_pmf"]
)
TOTAL_COMPONENTS = ("v9_1", "v9_1_hl_blend", "v10_avail", "iso180_avail", "iso90_avail")
LINE_DIFFS = {
    "iso90_minus_line": "iso90_avail",
    "iso180_minus_line": "iso180_avail",
    "v10_minus_line": "v10_avail",
    "hl_blend_minus_line": "v9_1_hl_blend",
    "v91_minus_line": "v9_1",
}
CACHE_PATH = SCRATCH / "baselines_training.pkl"
CHECK_PATH = OUT / "baselines_check.json"

TotalCentre = Literal["anchor", "own"]


@dataclass(frozen=True)
class Champions:
    """The served artifacts. `ml` is the production file (it holds the weights the moneyline scorer
    reads); spread and total score from their engine files."""

    ml: Mapping[str, Any]
    spread_engine: Mapping[str, Any]
    total_engine: Mapping[str, Any]
    total_sigma: float
    logit_weight: float
    live_override_drift: float
    fallback_override_drift: float


def load_champions() -> Champions:
    ml, _ = nba_ml_v13.load_v13_artifacts(REPO)
    _, spread_engine = nba_spread_v13.load_spread_v13_artifacts(REPO)
    total = json.loads((REPO / "config/models/nba-total-v14.json").read_text(encoding="utf-8"))
    uid = total["underlying_model"]["total"]
    engine = nba_ml_v13._load_verified_json(
        REPO / f"config/models/research/{uid}.json", "nba-total-v14-engine"
    )
    if engine["artifact_hash"] != total["underlying_artifact_hash"]["total"]:
        raise ValueError("nba-total-v14 engine hash mismatch")
    block = total["markets"]["total"]
    return Champions(
        ml=ml,
        spread_engine=spread_engine,
        total_engine=engine,
        total_sigma=float(block["sigma"]),
        logit_weight=float(block["logit_weight"]),
        live_override_drift=float(block["live_override_drift"]),
        fallback_override_drift=float(block["fallback_override_drift"]),
    )


def _finite(value: Any) -> bool:
    return isinstance(value, int | float | np.number) and math.isfinite(value)


def _spread_features(engine: Mapping[str, Any]) -> tuple[str, ...]:
    """Every input the spread scorer reads. Its trees send a NaN down one branch without complaint, so
    missing inputs have to be caught here."""
    names = set(engine["pure_margin_6"]["features"]) | set(engine["pure_margin_full"]["features"])
    names |= set(engine["ats_models"]["features"][11:])
    names |= {"m_v10", "m_c9", "m_c10", "m_90", "m_exavail", "warm_elo_mid_logit"}
    names |= {"pace_mean_f", "u_sum", "b2b_h", "b2b_a", "repl_sum"}
    return tuple(sorted(names))


def moneyline_home(champions: Champions, pure: Mapping[str, float] | None) -> float:
    if not pure or not all(_finite(pure.get(n)) for n in champions.ml["features"]):
        return math.nan
    return nba_ml_v13.score_v13_ml_home(champions.ml, pure)


def total_components(tot_pure: Mapping[str, Any] | None) -> tuple[float, dict[str, float] | None]:
    """(total forecast, the ratings the classifier compares with the line). Without ratings both are
    missing; with ratings the classifier cannot use, serving falls back to the high/low blend."""
    if not tot_pure or not _finite(tot_pure.get("v9_1_hl_blend")):
        return math.nan, None
    if not all(_finite(tot_pure.get(n)) for n in TOTAL_COMPONENTS):
        return float(tot_pure["v9_1_hl_blend"]), None
    ratings = {n: float(tot_pure[n]) for n in TOTAL_COMPONENTS}
    mean = (
        0.20 * ratings["iso90_avail"]
        + 0.35 * ratings["iso180_avail"]
        + 0.30 * ratings["v10_avail"]
        + 0.15 * ratings["v9_1_hl_blend"]
    )
    return mean, ratings


def classifier_over(
    champions: Champions, tot_pure: Mapping[str, Any] | None, line: float
) -> tuple[float, float]:
    """(total forecast, P_cls(over `line`)) as serving computes them, stand-in included."""
    mean, ratings = total_components(tot_pure)
    if not math.isfinite(mean):
        return mean, math.nan
    feats = (tot_pure or {}).get("feats") or {}
    names = [n for n in champions.total_engine["classifier"]["feature_names"] if n not in LINE_DIFFS]
    if ratings is not None and all(_finite(feats.get(n)) for n in names):
        if not math.isfinite(line):
            return mean, math.nan
        diffs = {name: ratings[source] - line for name, source in LINE_DIFFS.items()}
        return mean, nba_total_v14.score_v14_cls_over(champions.total_engine, feats, diffs)
    # Serving's structural fallback also replaces the forecast by the blend.
    blend = float((tot_pure or {})["v9_1_hl_blend"])
    if not math.isfinite(line):
        return blend, math.nan
    return blend, 1.0 - NormalDist().cdf((line - blend) / champions.total_sigma)


def champion_over(champions: Champions, *, line: float, centre: float, p_cls: float, mean: float) -> float:
    """Served P(over) with no price move: `price_v14_total_decision` with `pm_drift=0`."""
    if not (math.isfinite(line) and math.isfinite(centre) and math.isfinite(p_cls)):
        return math.nan
    return nba_total_v14.price_v14_total_decision(
        contract_line=line,
        anchor_line=centre,
        anchor_source="polymarket_mid",
        sigma=champions.total_sigma,
        logit_weight=champions.logit_weight,
        live_override_drift=champions.live_override_drift,
        fallback_override_drift=champions.fallback_override_drift,
        p_cls_over=p_cls,
        pm_drift=0.0,
        model_mean=mean,
    )["p_over"]


def _frame(name: str, event_id: np.ndarray, values: Mapping[str, Any]) -> pd.DataFrame:
    out = pd.DataFrame({"event_id": event_id, "name": name})
    for column in COLUMNS[2:]:
        out[column] = np.asarray(values[column], dtype=float) if column in values else np.nan
    return out


def champion_forecasts(
    games: pd.DataFrame,
    inputs: Mapping[str, Mapping[str, Any]],
    scoring: pd.DataFrame,
    *,
    total_centre: TotalCentre = "anchor",
) -> pd.DataFrame:
    """One row per game of `games`, named `champion`, with the served total probability (NaN without a
    stamped total line). `total_centre="own"` names the rows `champion_own_centre`."""
    champions = load_champions()
    needed = _spread_features(champions.spread_engine)
    lines = scoring.set_index("event_id").loc[games["event_id"]]
    # The served anchor turns the quote into a centre with the artifact's own width, not the anchor's.
    anchor = anchor_lines(lines.reset_index(), ANCHOR_SIGMA_SPREAD, champions.total_sigma)["anchor_total"]
    x_margin = lines["x_margin"].to_numpy(dtype=float)
    x_total = lines["x_total"].to_numpy(dtype=float)
    centres = anchor.to_numpy(dtype=float)
    size = len(games)
    values = {c: np.full(size, np.nan) for c in COLUMNS[2:]}
    rows = zip(games["event_id"], games["season_type"], strict=True)
    for i, (event_id, season_type) in enumerate(rows):
        cached = inputs.get(event_id) or {}
        pure = cached.get("pure")
        values["p_home"][i] = moneyline_home(champions, pure)
        if pure and all(_finite(pure.get(n)) for n in needed):
            playoff = season_type in POSTSEASON_TYPES
            x = x_margin[i] if math.isfinite(x_margin[i]) else 0.0
            for column, step in MARGIN_STEPS.items():
                scored = nba_spread_v13.score_spread_v13_home(
                    champions.spread_engine, pure, x + step, is_playoff=playoff
                )
                if math.isfinite(x_margin[i]):
                    values[column][i] = scored["p_home"]
            # The point forecast does not depend on the number asked about.
            values["margin_point"][i] = scored["p_blend_margin"]
        tot_pure = cached.get("tot_pure")
        for column, step in TOTAL_STEPS.items():
            line = x_total[i] + step
            mean, p_cls = classifier_over(champions, tot_pure, line)
            if column == "p_over":
                values["total_point"][i] = mean
            centre = centres[i] if total_centre == "anchor" else mean
            values[column][i] = champion_over(champions, line=line, centre=centre, p_cls=p_cls, mean=mean)
    name = "champion" if total_centre == "anchor" else "champion_own_centre"
    return _frame(name, games["event_id"].to_numpy(), values)


def _normal_values(
    scoring: pd.DataFrame, margin: np.ndarray, total: np.ndarray, p_home: np.ndarray
) -> dict[str, np.ndarray]:
    """Point forecasts and normal chances at the scored numbers with the anchor widths."""
    x_margin = scoring["x_margin"].to_numpy(dtype=float)
    x_total = scoring["x_total"].to_numpy(dtype=float)
    values = {"p_home": p_home, "margin_point": margin, "total_point": total}
    for column, step in MARGIN_STEPS.items():
        values[column] = ndtr((margin - (x_margin + step)) / ANCHOR_SIGMA_SPREAD)
    for column, step in TOTAL_STEPS.items():
        values[column] = ndtr((total - (x_total + step)) / ANCHOR_SIGMA_TOTAL)
    return values


def anchor_forecasts(scoring: pd.DataFrame) -> pd.DataFrame:
    """The existing anchor on the same 60-minute quotes."""
    centres = anchor_lines(scoring, ANCHOR_SIGMA_SPREAD, ANCHOR_SIGMA_TOTAL)
    margin = centres["anchor_margin"].to_numpy(dtype=float)
    total = centres["anchor_total"].to_numpy(dtype=float)
    values = _normal_values(scoring, margin, total, ndtr(margin / SIGMA_MONEYLINE))
    return _frame("anchor", scoring["event_id"].to_numpy(), values)


def line_forecasts(scoring: pd.DataFrame) -> pd.DataFrame:
    """The 60-minute line itself. An opener is not one, so it gives nothing here."""
    margin_ok = scoring["x_src_margin"].isin(["books", "pm"])
    total_ok = scoring["x_src_total"].isin(["books", "pm"])
    values = {
        "p_home": scoring["p_ml"].to_numpy(dtype=float),
        "margin_point": scoring["x_margin"].where(margin_ok).to_numpy(dtype=float),
        "total_point": scoring["x_total"].where(total_ok).to_numpy(dtype=float),
        "p_cover": scoring["p_margin"].where(margin_ok).to_numpy(dtype=float),
        "p_over": scoring["p_total"].where(total_ok).to_numpy(dtype=float),
    }
    return _frame("line", scoring["event_id"].to_numpy(), values)


def close_forecasts(games: pd.DataFrame, scoring: pd.DataFrame) -> pd.DataFrame:
    """Closing line, reference only."""
    ordered = games.set_index("event_id").loc[scoring["event_id"]]
    values = _normal_values(
        scoring,
        ordered["close_margin"].to_numpy(dtype=float),
        ordered["close_total"].to_numpy(dtype=float),
        ordered["close_p_home"].to_numpy(dtype=float),
    )
    return _frame("close", scoring["event_id"].to_numpy(), values)


# --- checks: forecasts against forecasts and lines only, never against results ---


def _gap(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    both = np.isfinite(a) & np.isfinite(b)
    if not both.any():
        return {"n": 0}
    diff = np.abs(a[both] - b[both])
    return {"n": int(both.sum()), "mean_abs": float(diff.mean()), "max_abs": float(diff.max())}


def _against_line(forecast: np.ndarray, line: np.ndarray) -> dict[str, float]:
    both = np.isfinite(forecast) & np.isfinite(line)
    f, x = forecast[both], line[both]
    return {
        "n": int(both.sum()),
        "correlation": float(np.corrcoef(f, x)[0, 1]),
        "slope_on_line": float(np.polyfit(x, f, 1)[0]),
        "mean_abs_gap": float(np.abs(f - x).mean()),
        "mean_gap": float((f - x).mean()),
    }


def _ladder_check(frame: pd.DataFrame, columns: list[str]) -> dict[str, float]:
    """The chance of being above a number must fall as the number rises."""
    ladder = frame[columns].dropna().to_numpy()
    steps = np.diff(ladder, axis=1)
    return {
        "n": len(ladder),
        "share_games_never_rising": float((steps <= 1e-12).all(axis=1).mean()),
        "share_games_lowest_above_highest": float((ladder[:, 0] > ladder[:, -1]).mean()),
        "largest_rise": float(max(steps.max(), 0.0)),
    }


def _orientation(champion: pd.DataFrame, games: pd.DataFrame, scoring: pd.DataFrame) -> dict[str, Any]:
    g = games.reset_index(drop=True)
    s = scoring.reset_index(drop=True)
    c = champion.reset_index(drop=True)
    margin = c["margin_point"].to_numpy()
    cover = c["p_cover"].to_numpy()
    edge = margin - s["x_margin"].to_numpy()
    both = np.isfinite(cover) & np.isfinite(edge)
    return {
        "margin_vs_close": _against_line(margin, g["close_margin"].to_numpy(dtype=float)),
        "total_vs_close": _against_line(c["total_point"].to_numpy(), g["close_total"].to_numpy(dtype=float)),
        "margin_ladder": _ladder_check(c, list(MARGIN_STEPS)),
        "total_ladder": _ladder_check(c, list(TOTAL_STEPS)),
        "p_cover_mean": float(np.nanmean(cover)),
        "p_cover_sd": float(np.nanstd(cover)),
        "p_cover_corr_with_margin_minus_x": float(np.corrcoef(cover[both], edge[both])[0, 1]),
        "p_over_mean": float(c["p_over"].mean()),
        "p_over_sd": float(c["p_over"].std()),
    }


def _disagreement(champion: pd.DataFrame, season: np.ndarray) -> dict[str, Any]:
    p = champion["p_home"].to_numpy()
    m = champion["margin_point"].to_numpy()
    have = np.isfinite(p) & np.isfinite(m)

    def cell(mask: np.ndarray) -> dict[str, float]:
        return {
            "n": int(mask.sum()),
            "share_favourite_differs": float(((p[mask] > 0.5) != (m[mask] > 0)).mean()),
            "mean_abs_p_home_gap": float(np.abs(p[mask] - ndtr(m[mask] / SIGMA_MONEYLINE)).mean()),
        }

    return {"all": cell(have)} | {
        str(y): cell(have & (season == y)) for y in sorted(set(season[have].tolist()))
    }


def _missing(champion: pd.DataFrame, scoring: pd.DataFrame, season: np.ndarray) -> dict[str, Any]:
    columns = ["p_home", "margin_point", "p_cover", "total_point", "p_over"]
    flags = champion[columns].isna().reset_index(drop=True)
    flags["season"] = season
    flags["games"] = True
    for name, source in (("no_margin_number", "x_src_margin"), ("no_total_number", "x_src_total")):
        flags[name] = (scoring[source] == "none").to_numpy()
    flags["opener_total"] = (scoring["x_src_total"] == "opener").to_numpy()
    table = flags.groupby("season").sum()
    return {str(y): {k: int(v) for k, v in row.items()} for y, row in table.iterrows()}


def _stored_comparison(
    champions: Champions,
    champion: pd.DataFrame,
    games: pd.DataFrame,
    inputs: Mapping[str, Mapping[str, Any]],
    scoring: pd.DataFrame,
) -> dict[str, Any]:
    """The original studies stored inputs, not predictions: score theirs and compare with ours. Rows are
    restricted to training games before anything else is read from them."""
    order = {e: i for i, e in enumerate(games["event_id"])}
    x_margin = scoring["x_margin"].to_numpy(dtype=float)
    out: dict[str, Any] = {
        "note": (
            "No study file holds champion predictions. The input cache was built from the spread_v13 cache, "
            "so zero gaps on moneyline and spread are identity, not independent agreement. The total_v14 "
            "cache is an independent build."
        )
    }

    def training_rows(path: str, keys: tuple[str, ...]) -> list[dict[str, Any]]:
        full = REPO / path
        if full.suffix == ".json":
            payload = json.loads(full.read_text(encoding="utf-8"))
        else:
            with full.open("rb") as handle:
                payload = pickle.load(handle)
        rows = [r for k in keys for r in payload[k] if str(r["event_id"]) in order]
        if keys == ("tr_rows",):
            names = payload["feat_names"]
            rows = [r | {"feats": dict(zip(names, r["feat"], strict=True))} for r in rows]
        return rows

    rows = training_rows("outputs/nba/ml_v13/dataset_cache.pkl", ("rows",))
    index = np.array([order[str(r["event_id"])] for r in rows])
    stored = np.array([moneyline_home(champions, r["pure"]) for r in rows])
    out["moneyline"] = {"p_home": _gap(stored, champion["p_home"].to_numpy()[index])}
    out["moneyline"]["features"] = {
        name: _gap(
            np.array([float(r["pure"].get(name, math.nan)) for r in rows]),
            np.array([float(inputs[str(r["event_id"])]["pure"][name]) for r in rows]),
        )
        for name in champions.ml["features"]
    }

    rows = training_rows("outputs/nba/spread_v13/dataset_cache.pkl", ("rows",))
    index = np.array([order[str(r["event_id"])] for r in rows])
    needed = _spread_features(champions.spread_engine)
    stored_margin = np.full(len(rows), np.nan)
    stored_cover = np.full(len(rows), np.nan)
    for k, (r, i) in enumerate(zip(rows, index, strict=True)):
        if not all(_finite(r["pure"].get(n)) for n in needed):
            continue
        x = x_margin[i] if math.isfinite(x_margin[i]) else 0.0
        scored = nba_spread_v13.score_spread_v13_home(
            champions.spread_engine, r["pure"], x, is_playoff=bool(r["is_playoff"])
        )
        stored_margin[k] = scored["p_blend_margin"]
        stored_cover[k] = scored["p_home"] if math.isfinite(x_margin[i]) else math.nan
    out["spread"] = {
        "margin_point": _gap(stored_margin, champion["margin_point"].to_numpy()[index]),
        "p_cover": _gap(stored_cover, champion["p_cover"].to_numpy()[index]),
    }

    rows = training_rows("outputs/nba/total_v14/dataset_cache.json", ("tr_rows",))
    index = np.array([order[str(r["event_id"])] for r in rows])
    x_total = scoring["x_total"].to_numpy(dtype=float)
    stored = np.array([classifier_over(champions, r, x_total[i]) for r, i in zip(rows, index, strict=True)])
    ours = np.array(
        [
            classifier_over(champions, inputs[str(r["event_id"])]["tot_pure"], x_total[i])
            for r, i in zip(rows, index, strict=True)
        ]
    )
    out["total"] = {
        "total_point": _gap(stored[:, 0], ours[:, 0]),
        "p_cls_over": _gap(stored[:, 1], ours[:, 1]),
    }
    differing = {}
    for name in champions.total_engine["classifier"]["feature_names"]:
        if name in LINE_DIFFS:
            continue
        theirs = np.array([float(r["feats"][name]) for r in rows])
        mine = np.array([float(inputs[str(r["event_id"])]["tot_pure"]["feats"][name]) for r in rows])
        changed = np.abs(theirs - mine) > 1e-9
        if changed.any():
            differing[name] = _gap(theirs, mine) | {
                "games_differing": int(changed.sum()),
                "share_stored_larger": float((theirs > mine)[changed].mean()),
            }
    out["total"]["features_differing"] = differing
    return out


def build_checks(
    games: pd.DataFrame,
    inputs: Mapping[str, Mapping[str, Any]],
    scoring: pd.DataFrame,
    champion: pd.DataFrame,
    own_centre: pd.DataFrame,
) -> dict[str, Any]:
    champions = load_champions()
    season = games["season"].to_numpy()
    p_over = champion["p_over"].to_numpy()
    return {
        "games": len(games),
        "champion_rows_are_in_sample": True,
        "orientation": _orientation(champion, games, scoring),
        "champion_total_mean_vs_games_column": _gap(
            champion["total_point"].to_numpy(), games["champion_total_mean"].to_numpy(dtype=float)
        ),
        "study_total_weights": STUDY_CHAMPION_TOTAL,
        "total_over_served_vs_own_centre": _gap(p_over, own_centre["p_over"].to_numpy()),
        "total_over_missing": {
            "champion": int(np.isnan(p_over).sum()),
            "champion_own_centre": int(own_centre["p_over"].isna().sum()),
        },
        "moneyline_vs_spread_champion": _disagreement(champion, season),
        "champion_missing_by_season": _missing(champion, scoring, season),
        "stored_inputs_comparison": _stored_comparison(champions, champion, games, inputs, scoring),
    }


def main() -> None:
    started = time.monotonic()
    with heavy_slot("baselines"):
        games, inputs = load_training()
        scoring = scoring_lines(games, load_polymarket_quotes())
        champion = champion_forecasts(games, inputs, scoring)
        own_centre = champion_forecasts(games, inputs, scoring, total_centre="own")
        frames = [champion, own_centre, anchor_forecasts(scoring), line_forecasts(scoring)]
        frames.append(close_forecasts(games, scoring))
        SCRATCH.mkdir(parents=True, exist_ok=True)
        partial = Path(f"{CACHE_PATH}.tmp")
        pd.concat(frames, ignore_index=True).to_pickle(partial)
        partial.replace(CACHE_PATH)
        checks = build_checks(games, inputs, scoring, champion, own_centre)
    checks["run_seconds"] = round(time.monotonic() - started, 1)
    CHECK_PATH.write_text(json.dumps(checks, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(checks, indent=1))
    print(CACHE_PATH)


if __name__ == "__main__":
    main()
