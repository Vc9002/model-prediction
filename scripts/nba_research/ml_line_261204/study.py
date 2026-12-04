"""NBA-2: score a moneyline priced from the anchor spread line against v5. Rules in
``outputs/nba/ml_line_261204/PIN.md``.

    PYTHONPATH=src python scripts/nba_research/ml_line_261204/study.py validate
    PYTHONPATH=src python scripts/nba_research/ml_line_261204/study.py final --dry-run
    PYTHONPATH=src python scripts/nba_research/ml_line_261204/study.py final        # once
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import common_paths  # noqa: F401  first: puts this checkout's src on the import path

# isort: split
import core
import numpy as np
from common_paths import DEFAULT_WORK, OUT, REPO, load_prior_common

PIN = OUT / "PIN.md"
FROZEN = OUT / "frozen.json"
TRAIN_SEASONS = (2017, 2018, 2019)
VALIDATION_SEASONS = (2020, 2021)
TEST_SEASONS = (2022, 2023)
TIER_A_ALL = TRAIN_SEASONS + VALIDATION_SEASONS + TEST_SEASONS
V5_TRAIN_END = "2025-06-22"
V5_VALIDATION_END = "2026-02-22"
ARCHIVE_END = "2026-11-20"
CAPTURE_START = "2026-11-21"
DECISION = f"tr{core.DECISION_LEAD}"
DRY_RUN_SEED = 261204

Games = list[dict[str, Any]]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_games(work: Path, keep: Callable[[dict[str, Any]], bool] | None = None) -> Games:
    prior = load_prior_common()
    meta = json.loads((OUT / "build_meta.json").read_text(encoding="utf-8"))
    table = work / "games.jsonl"
    if sha256(table) != meta["table"]["sha256"]:
        raise SystemExit("games.jsonl does not match build_meta.json: rerun build.py")
    return [g for g in prior.load_jsonl(table) if keep is None or keep(g)]


def column(games: Games, key: str) -> np.ndarray:
    return np.array([g[key] for g in games])


def means(games: Games, line_key: str, mean_kind: str) -> np.ndarray:
    return np.array([g["lines"][line_key][mean_kind] for g in games], dtype=float)


def with_line(games: Games, *keys: str) -> Games:
    return [g for g in games if all(k in g["lines"] for k in keys)]


def fit_line(name: str, train: Games, line_key: str = DECISION) -> dict[str, Any]:
    mean_kind, form = name.split("/")
    rows = with_line(train, line_key)
    params = core.fit_form(
        form, means(rows, line_key, mean_kind), column(rows, "y").astype(float), column(rows, "phase")
    )
    return {
        **params,
        "mean": mean_kind,
        "fit_games": len(rows),
        "fit_last_date": max(g["date"] for g in rows),
    }


def line_p(params: dict[str, Any], games: Games, line_key: str) -> np.ndarray:
    return core.apply_form(params, means(games, line_key, params["mean"]), column(games, "phase"))


def fit_combo(params: dict[str, Any], train: Games, line_key: str) -> list[float]:
    rows = with_line(train, line_key)
    features = core.combo_features(line_p(params, rows, line_key), column(rows, "p_v5"))
    return core.fit_logistic(features, column(rows, "y").astype(float))


def combo_p(weights: Sequence[float], params: dict[str, Any], games: Games, line_key: str) -> np.ndarray:
    features = core.combo_features(line_p(params, games, line_key), column(games, "p_v5"))
    return core.logistic_probability(features, weights)


def artifact_p(sigma: float, games: Games, line_key: str) -> np.ndarray:
    return core.normal_probability(means(games, line_key, "anchor"), sigma)


# --------------------------------------------------------------------------- scoring
def score(games: Games, p: np.ndarray) -> dict[str, Any]:
    prior = load_prior_common()
    y = column(games, "y").tolist()
    out = prior.metrics(p.tolist(), y)
    out["calibration"] = prior.calibration_line(p.tolist(), y)
    out["ece"] = prior.ece(p.tolist(), y)
    out["dates"] = len({g["date"] for g in games})
    return out


def paired(games: Games, candidate: np.ndarray, reference: np.ndarray) -> dict[str, Any]:
    prior = load_prior_common()
    return prior.paired_block_bootstrap(
        [g["date"] for g in games],
        column(games, "y").tolist(),
        candidate.tolist(),
        reference.tolist(),
        alphas=(0.01, 0.05),
    )


def block(games: Games, models: dict[str, np.ndarray], pairs: Sequence[tuple[str, str]]) -> dict[str, Any]:
    return {
        "n": len(games),
        "first": min(g["date"] for g in games),
        "last": max(g["date"] for g in games),
        "models": {name: score(games, p) for name, p in models.items()},
        "paired": {f"{a} - {b}": paired(games, models[a], models[b]) for a, b in pairs},
    }


def reliability_tables(games: Games, models: dict[str, np.ndarray]) -> dict[str, Any]:
    prior = load_prior_common()
    y = column(games, "y").tolist()
    return {
        name: {
            "home_deciles": prior.reliability(p.tolist(), y),
            "favourite_bands": prior.favorite_reliability(p.tolist(), y),
        }
        for name, p in models.items()
    }


def phase_table(games: Games, models: dict[str, np.ndarray], reference: str = "v5") -> dict[str, Any]:
    out = {}
    for phase in core.PHASES:
        mask = np.array([g["phase"] == phase for g in games])
        if mask.sum() < 20:
            out[phase] = {"n": int(mask.sum())}
            continue
        part = [g for g, keep in zip(games, mask, strict=True) if keep]
        cut = {name: p[mask] for name, p in models.items()}
        out[phase] = block(part, cut, [(name, reference) for name in cut if name != reference])
    return out


# --------------------------------------------------------------------------- validation
def validate(work: Path) -> None:
    games = load_games(
        work, lambda g: g["tier"] == "A" and g["season_year"] in TRAIN_SEASONS + VALIDATION_SEASONS
    )
    anchor_sigma = json.loads((OUT / "build_meta.json").read_text(encoding="utf-8"))["anchor_sigma_spread"]
    scored: Games = []
    predictions: dict[str, list[np.ndarray]] = {}
    fits: dict[str, Any] = {}
    for season in VALIDATION_SEASONS:
        train = [g for g in games if g["season_year"] < season]
        part = with_line([g for g in games if g["season_year"] == season], DECISION)
        scored += part
        season_models = {
            "v5": column(part, "p_v5"),
            "anchor_sigma": artifact_p(anchor_sigma, part, DECISION),
            "home_only": np.full(len(part), np.mean([g["y"] for g in train])),
        }
        for name in core.CANDIDATES:
            params = fit_line(name, train)
            fits.setdefault(name, {})[str(season)] = params
            season_models[name] = line_p(params, part, DECISION)
        base = fits[core.BASELINE][str(season)]
        weights = fit_combo(base, train, DECISION)
        fits.setdefault("combo_on_baseline", {})[str(season)] = weights
        season_models["combo_on_baseline"] = combo_p(weights, base, part, DECISION)
        for name, p in season_models.items():
            predictions.setdefault(name, []).append(p)
    models = {name: np.concatenate(parts) for name, parts in predictions.items()}
    result = block(
        scored,
        models,
        [(name, core.BASELINE) for name in core.CANDIDATES if name != core.BASELINE]
        + [(core.BASELINE, "v5"), ("combo_on_baseline", core.BASELINE)],
    )
    choice_inputs = {}
    for name in core.CANDIDATES:
        if name == core.BASELINE:
            continue
        entry = result["paired"][f"{name} - {core.BASELINE}"]["log_loss"]
        choice_inputs[name] = {"delta": entry["delta"], "upper": entry["ci95"][1]}
    chosen = core.choose_candidate(choice_inputs)
    result["fits"] = fits
    result["chosen"] = chosen
    (OUT / "validation.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    frozen = {
        "chosen": chosen,
        "choice_inputs": choice_inputs,
        "pin_sha256": sha256(PIN),
        "core_sha256": sha256(Path(core.__file__)),
        "latest_outcome_date_read": max(g["date"] for g in games),
    }
    FROZEN.write_text(json.dumps(frozen, indent=1) + "\n", encoding="utf-8")
    print_block("validation", result)
    print("chosen:", chosen)


# --------------------------------------------------------------------------- final
def tier_a_walk_forward(
    games: Games, chosen: str, seasons: Sequence[int], anchor_sigma: float
) -> tuple[Games, dict[str, np.ndarray], dict[str, Any]]:
    scored: Games = []
    predictions: dict[str, list[np.ndarray]] = {}
    fits: dict[str, Any] = {}
    names = dict.fromkeys((core.BASELINE, chosen))
    for season in seasons:
        train = [g for g in games if g["tier"] == "A" and g["season_year"] < season]
        part = with_line(
            [g for g in games if g["tier"] == "A" and g["season_year"] == season], DECISION, "tr0"
        )
        scored += part
        season_models = {
            "v5": column(part, "p_v5"),
            "home_only": np.full(len(part), np.mean([g["y"] for g in train])),
            "anchor_sigma": artifact_p(anchor_sigma, part, DECISION),
        }
        params = {name: fit_line(name, train) for name in names}
        for name, fitted in params.items():
            season_models[name] = line_p(fitted, part, DECISION)
        season_models["line"] = season_models[chosen]
        weights = fit_combo(params[chosen], train, DECISION)
        season_models["combo"] = combo_p(weights, params[chosen], part, DECISION)
        season_models["line_last_pretip"] = line_p(params[chosen], part, "tr0")
        frozen_train = fit_line(chosen, [g for g in games if g["season_year"] in TRAIN_SEASONS])
        season_models["line_frozen_train_fit"] = line_p(frozen_train, part, DECISION)
        fits[str(season)] = {**params, "combo_weights": weights, "frozen_train": frozen_train}
        for name, p in season_models.items():
            predictions.setdefault(name, []).append(p)
    return scored, {name: np.concatenate(parts) for name, parts in predictions.items()}, fits


def lead_table(games: Games, chosen: str) -> dict[str, Any]:
    """Same games at every lead; parameters are the tip-minus-60 fits, so only information changes."""
    keys = [f"tr{lead}" for lead in core.LEAD_MINUTES]
    predictions: dict[str, list[np.ndarray]] = {}
    scored: Games = []
    for season in TEST_SEASONS:
        train = [g for g in games if g["tier"] == "A" and g["season_year"] < season]
        part = with_line([g for g in games if g["tier"] == "A" and g["season_year"] == season], *keys)
        params = fit_line(chosen, train)
        scored += part
        predictions.setdefault("v5", []).append(column(part, "p_v5"))
        for key in keys:
            predictions.setdefault(key, []).append(line_p(params, part, key))
    models = {name: np.concatenate(parts) for name, parts in predictions.items()}
    pairs = [(key, "v5") for key in keys] + [(key, DECISION) for key in keys if key != DECISION]
    return block(scored, models, pairs)


def tier_b(games: Games, chosen: str, anchor_sigma: float) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    train = [g for g in games if g["tier"] == "A"]
    params = fit_line(chosen, train)
    serving = with_line([g for g in games if g["tier"] == "S" and g["date"] <= ARCHIVE_END], "open", "close")
    windows = {
        "v5_in_sample_2024_01_to_2025_06": [g for g in serving if g["date"] <= V5_TRAIN_END],
        "headline_v5_out_of_fit": [g for g in serving if g["date"] > V5_TRAIN_END],
        "v5_validation_window": [g for g in serving if V5_TRAIN_END < g["date"] <= V5_VALIDATION_END],
        "from_2026_02_23": [g for g in serving if g["date"] > V5_VALIDATION_END],
        "season_2026_27_to_11_20": [g for g in serving if g["season_year"] == 2027],
    }
    home_rate = float(np.mean([g["y"] for g in train]))

    def line_models(part: Games) -> dict[str, np.ndarray]:
        return {
            "v5": column(part, "p_v5"),
            "home_only": np.full(len(part), home_rate),
            "line_open": line_p(params, part, "open"),
            "line_close_upper_bound": line_p(params, part, "close"),
            "anchor_sigma_open": artifact_p(anchor_sigma, part, "open"),
            "anchor_sigma_close": artifact_p(anchor_sigma, part, "close"),
        }

    pairs = [
        ("line_open", "v5"),
        ("line_close_upper_bound", "v5"),
        ("anchor_sigma_open", "v5"),
        ("line_close_upper_bound", "line_open"),
    ]
    out: dict[str, Any] = {"params": params}
    for name, part in windows.items():
        out[name] = block(part, line_models(part), pairs) if part else {"n": 0}

    fit_window = windows["v5_validation_window"]
    scored = windows["from_2026_02_23"]
    for key in ("open", "close"):
        weights = fit_combo(params, fit_window, key)
        models = {
            "v5": column(scored, "p_v5"),
            "line": line_p(params, scored, key),
            "combo": combo_p(weights, params, scored, key),
        }
        out[f"combo_{key}"] = {
            "weights_intercept_line_v5": weights,
            **block(scored, models, [("combo", "line"), ("combo", "v5")]),
        }

    headline = windows["headline_v5_out_of_fit"]
    models = line_models(headline)
    shown = {k: models[k] for k in ("v5", "line_open", "line_close_upper_bound")}
    out["reliability_headline"] = reliability_tables(headline, shown)
    out["phases_headline"] = phase_table(headline, shown)
    everything = {k: v for k, v in line_models(serving).items() if k in shown}
    out["phases_all_b_including_v5_in_sample"] = phase_table(serving, everything)

    rows = [
        {
            "tier": "B",
            "event_id": g["event_id"],
            "date": g["date"],
            "phase": g["phase"],
            "y": g["y"],
            "p_v5": g["p_v5"],
            "p_line_decision": "",
            "p_line_open": float(po),
            "p_line_close": float(pc),
        }
        for g, po, pc in zip(
            serving, line_p(params, serving, "open"), line_p(params, serving, "close"), strict=True
        )
    ]
    return out, rows


def tier_c(games: Games, chosen: str, anchor_sigma: float) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    train = [g for g in games if g["tier"] == "A"]
    params = fit_line(chosen, train)
    window = [
        g
        for g in games
        if g["tier"] == "S" and V5_TRAIN_END < g["date"] <= V5_VALIDATION_END and "close" in g["lines"]
    ]
    weights = fit_combo(params, window, "close")
    key = f"cap{core.DECISION_LEAD}"
    eligible = [g for g in games if g["tier"] == "S" and g["date"] >= CAPTURE_START]
    part = with_line(eligible, key)
    models = {
        "v5": column(part, "p_v5"),
        "line": line_p(params, part, key),
        "anchor_sigma": artifact_p(anchor_sigma, part, key),
        "combo": combo_p(weights, params, part, key),
    }
    out = {
        "params": params,
        "combo_weights_intercept_line_v5": weights,
        "eligible_games": len(eligible),
        "without_decision_capture": len(eligible) - len(part),
        "games_with_served_v5_row": sum("p_v5_served" in g for g in part),
        "decision": block(part, models, [("line", "v5"), ("combo", "line"), ("anchor_sigma", "v5")]),
        "phases": phase_table(part, {k: models[k] for k in ("v5", "line")}),
        "reliability": reliability_tables(part, {k: models[k] for k in ("v5", "line")}),
    }
    keys = [f"cap{lead}" for lead in (360, 60, 10)]
    same = with_line(eligible, *keys)
    lead_models = {"v5": column(same, "p_v5"), **{k: line_p(params, same, k) for k in keys}}
    out["leads"] = block(same, lead_models, [(k, "v5") for k in keys])
    rows = [
        {
            "tier": "C",
            "event_id": g["event_id"],
            "date": g["date"],
            "phase": g["phase"],
            "y": g["y"],
            "p_v5": g["p_v5"],
            "p_line_decision": float(p),
            "p_line_open": "",
            "p_line_close": "",
        }
        for g, p in zip(part, models["line"], strict=True)
    ]
    return out, rows


def decide(result: dict[str, Any]) -> dict[str, Any]:
    def below_zero(entry: dict[str, Any], metrics: Sequence[str]) -> bool:
        return all(entry[m]["ci95"][1] < 0.0 for m in metrics)

    p1 = result["a_test"]["paired"]["line - v5"]
    p2 = result["tier_b"]["headline_v5_out_of_fit"]["paired"]["line_open - v5"]
    both = ("brier", "log_loss")
    return {
        "P1_pass": below_zero(p1, both),
        "P2_pass": below_zero(p2, both),
        "line_more_accurate": below_zero(p1, both) and below_zero(p2, both),
        "v5_adds_information": below_zero(result["a_test"]["paired"]["combo - line"], ("brier",))
        and below_zero(result["tier_b"]["combo_open"]["paired"]["combo - line"], ("brier",)),
    }


def final(work: Path, dry_run: bool) -> None:
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    if frozen["pin_sha256"] != sha256(PIN) or frozen["core_sha256"] != sha256(Path(core.__file__)):
        raise SystemExit("PIN.md or core.py changed since validate: refuse")
    out_dir = work / "dry_run" if dry_run else OUT
    out_dir.mkdir(parents=True, exist_ok=True)
    log = OUT / "read_log.jsonl"
    if not dry_run:
        if (OUT / "final.json").exists() or log.exists():
            raise SystemExit("the final windows have already been read: refuse")
        head = subprocess.run(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        entry = {"read_at_utc": datetime.now(UTC).isoformat(), "head": head, **frozen}
        entry.pop("choice_inputs")
        log.write_text(json.dumps(entry) + "\n", encoding="utf-8")
    games = load_games(work)
    if dry_run:
        flips = np.random.default_rng(DRY_RUN_SEED).integers(0, 2, size=len(games))
        for game, flip in zip(games, flips, strict=True):
            game["y"] = int(flip)
    meta = json.loads((OUT / "build_meta.json").read_text(encoding="utf-8"))
    anchor_sigma = meta["anchor_sigma_spread"]
    chosen = frozen["chosen"]

    scored, models, fits = tier_a_walk_forward(games, chosen, TEST_SEASONS, anchor_sigma)
    a_test = block(
        scored,
        models,
        [
            ("line", "v5"),
            ("anchor_sigma", "v5"),
            ("combo", "line"),
            ("combo", "v5"),
            ("line", "anchor_sigma"),
            ("line_last_pretip", "line"),
            ("line_frozen_train_fit", "line"),
        ],
    )
    shown = {k: models[k] for k in ("v5", "line", "combo")}
    long_games, long_models, _ = tier_a_walk_forward(
        games, chosen, (2019, 2020, 2021, 2022, 2023), anchor_sigma
    )
    result: dict[str, Any] = {
        "dry_run": dry_run,
        "chosen": chosen,
        "a_test": a_test,
        "a_test_fits": fits,
        "a_test_by_season": {
            str(season): block(
                [g for g in scored if g["season_year"] == season],
                {k: p[np.array([g["season_year"] == season for g in scored])] for k, p in shown.items()},
                [("line", "v5"), ("combo", "line")],
            )
            for season in TEST_SEASONS
        },
        "a_test_reliability": reliability_tables(scored, shown),
        "a_test_phases": phase_table(scored, shown),
        "a_pooled_2018_19_to_2022_23_descriptive_phases": phase_table(
            long_games, {k: long_models[k] for k in ("v5", "line", "combo")}
        ),
        "a_test_leads": lead_table(games, chosen),
    }
    result["tier_b"], rows_b = tier_b(games, chosen, anchor_sigma)
    result["tier_c"], rows_c = tier_c(games, chosen, anchor_sigma)
    result["decision"] = decide(result)
    (out_dir / "final.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    rows_a = [
        {
            "tier": "A",
            "event_id": g["event_id"],
            "date": g["date"],
            "phase": g["phase"],
            "y": g["y"],
            "p_v5": g["p_v5"],
            "p_line_decision": float(p),
            "p_line_open": "",
            "p_line_close": "",
        }
        for g, p in zip(scored, models["line"], strict=True)
    ]
    with (out_dir / "final_rows.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows_a[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows_a + rows_b + rows_c)
    if dry_run:
        print("dry run complete (coin-flip outcomes; numbers carry no information):", out_dir)
        return
    print_block("A-test", result["a_test"])
    for name in ("headline_v5_out_of_fit", "v5_validation_window", "from_2026_02_23"):
        print_block("B " + name, result["tier_b"][name])
    print_block("C decision", result["tier_c"]["decision"])
    print(json.dumps(result["decision"]))


def print_block(title: str, result: dict[str, Any]) -> None:
    print(f"== {title}: n={result['n']} {result['first']}..{result['last']}")
    for name, m in result["models"].items():
        print(
            f"  {name:28s} win {m['winner_correct']:.4f} brier {m['brier']:.5f} ll {m['log_loss']:.5f} "
            f"slope {m['calibration']['slope']:.3f} ece {m['ece']:.4f}"
        )
    for name, d in result["paired"].items():
        b, ll, w = d["brier"], d["log_loss"], d["winner_correct"]
        print(
            f"  {name:44s} brier {b['delta']:+.5f} [{b['ci95'][0]:+.5f},{b['ci95'][1]:+.5f}] "
            f"ll {ll['delta']:+.5f} [{ll['ci95'][0]:+.5f},{ll['ci95'][1]:+.5f}] "
            f"win {w['delta']:+.4f} [{w['ci95'][0]:+.4f},{w['ci95'][1]:+.4f}]"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("validate", "final"))
    parser.add_argument("--work", type=Path, default=DEFAULT_WORK)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.command == "validate":
        validate(args.work)
    else:
        final(args.work, args.dry_run)


if __name__ == "__main__":
    main()
