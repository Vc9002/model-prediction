"""NFL moneyline accuracy replay (roadmap F2 and F3). Plan: outputs/nfl_research/ml_accuracy_261203/PLAN.md.

Usage, from the repo root:
    python scripts/nfl_research/ml_accuracy_261203/study.py [--data-root e:/MP/data]

Reads the data root only. The game store is copied to a temporary directory first because
FeatureStore may write a metadata cache beside the data it loads. Writes results.json and
tables.md next to the plan; nothing under config/, src/ or the data root is written.
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
from collections import defaultdict
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

# A live trading job shares this host, and no run here may resolve to the live runtime root.
for _name in [k for k in os.environ if k.startswith("MODEL_PREDICTION_")]:
    del os.environ[_name]
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "POLARS_MAX_THREADS"):
    os.environ[_name] = "1"

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import numpy as np
import polars as pl
import replay_nfl_v7_all_settled as replay
from sklearn.linear_model import LogisticRegression

from model_prediction import validation
from model_prediction.calibration import calibration_metrics
from model_prediction.domain import EASTERN, parse_utc
from model_prediction.features.base import FeatureStore
from model_prediction.features.nfl_efficiency import normalize_nfl_team_code
from model_prediction.features.nfl_qb_oline import check_nfl_qb_injury_status
from model_prediction.learned_forward import LearnedMarketArtifact
from model_prediction.models.nfl_spread_v7 import NFLSpreadModelV7

OUT = REPO / "outputs" / "nfl_research" / "ml_accuracy_261203"
SEASONS = tuple(range(2019, 2027))
EFFICIENCY_FIRST_SEASON = 2021
W2_START = "2025-09-12"
W3_AFTER = "2026-10-08"
DRAWS = 10_000
SEED = 261203
LOGISTIC_SCALE = 13.5
F3 = {
    "R_ELO_TREND": ("elo_probability", "trend_gap"),
    "R_LOGIT_TREND": ("elo_logit_probability", "trend_gap"),
    "R_LOGIT": ("elo_logit_probability",),
}
CANDIDATES = (*F3, "M_V7", "L_FIXED", "L_FIT")


def below_normal_priority() -> None:
    if os.name == "nt":
        import ctypes

        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        if not kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x4000):
            raise SystemExit("could not lower process priority")


# ----------------------------------------------------------------------------- inputs
def walk_forward(data_root: Path) -> list[validation.ValidationRow]:
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "processed" / "nfl"
        target.mkdir(parents=True)
        shutil.copyfile(data_root / "processed" / "nfl" / "games.jsonl", target / "games.jsonl")
        return validation.build_walk_forward_rows(FeatureStore(Path(tmp)), "nfl")


def logit_line(home_line: float) -> float:
    p = 1.0 / (1.0 + 10.0 ** (home_line / LOGISTIC_SCALE))
    return min(0.95, max(0.05, p))


def build_games(
    data_root: Path,
) -> tuple[list[dict[str, Any]], list[validation.ValidationRow], dict[str, Any]]:
    """One record per scoreable game: walk-forward row joined to the nflverse schedule."""
    rows = walk_forward(data_root)
    replay.DATA = data_root
    snapshot = replay.latest_snapshot_dir()
    schedule = pl.read_parquet(snapshot / "schedule.parquet")
    by_espn = {str(r["espn"]): r for r in schedule.iter_rows(named=True) if r["espn"] is not None}
    openers = json.loads(
        (data_root / "research" / "nfl_openers" / "openers_parsed.json").read_text(encoding="utf-8")
    )
    games, missing, date_mismatch = [], 0, 0
    for row in rows:
        s = by_espn.get(str(row.event_id))
        if s is None or s["spread_line"] is None or s["home_score"] is None:
            missing += 1
            continue
        if int(s["home_score"] > s["away_score"]) != row.outcome:
            raise SystemExit(f"outcome disagrees with schedule for {row.event_id}")
        date_mismatch += int(str(s["gameday"]) != row.date)
        kickoff = datetime.fromisoformat(f"{s['gameday']}T{s['gametime'] or '13:00'}:00").replace(
            tzinfo=EASTERN
        )
        opener = openers.get(str(row.event_id), {}).get("spread_open")
        games.append(
            {
                "event_id": str(row.event_id),
                "row": row,
                "season": int(s["season"]),
                "week": int(s["week"]),
                "game_type": s["game_type"],
                "date": str(s["gameday"]),
                "kickoff": kickoff.astimezone(UTC),
                "home": s["home_team"],
                "away": s["away_team"],
                "home_rest": int(s["home_rest"]),
                "away_rest": int(s["away_rest"]),
                "neutral": s["location"] == "Neutral",
                # nflverse spread_line is positive when the home side is favoured.
                "home_line": -float(s["spread_line"]),
                "home_ml": s["home_moneyline"],
                "away_ml": s["away_moneyline"],
                "open_line": None if opener is None else float(opener),
                "y": row.outcome,
            }
        )
    priced = [
        g for g in games if g["home_ml"] is not None and g["away_ml"] is not None and g["home_line"] != 0
    ]
    # American odds are used only to order the two sides: the smaller number is the favourite.
    agree = sum((g["home_line"] < 0) == (g["home_ml"] < g["away_ml"]) for g in priced)
    opened = [g for g in games if g["open_line"] is not None]
    info = {
        "walk_forward_rows": len(rows),
        "joined": len(games),
        "unjoined": missing,
        "date_mismatch": date_mismatch,
        "line_sign_agrees_with_moneyline": [agree, len(priced)],
        "openers": len(opened),
        "opener_close_correlation": float(
            np.corrcoef([g["open_line"] for g in opened], [g["home_line"] for g in opened])[0, 1]
        ),
        "neutral_games": sum(g["neutral"] for g in games),
        "efficiency_snapshot": snapshot.name,
    }
    if agree / len(priced) < 0.97 or info["opener_close_correlation"] < 0.8:
        raise SystemExit(f"line sign convention check failed: {info}")
    return games, rows, info


def injury_history(data_root: Path) -> tuple[list[datetime], list[list[dict[str, Any]]]]:
    """Every hash-verified injury snapshot, read once, oldest first.

    Same acceptance rule as forecast_nfl_support._load_nfl_injuries_known_at, which re-parses all
    snapshots on every call; over a six-season replay that is far too much disk reading for a host
    that is also trading.
    """
    found = []
    for path in (data_root / "availability" / "nfl" / "espn_injury_snapshots").glob("*/*.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            expected = payload.pop("snapshot_sha256", None)
            canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
            if not expected or hashlib.sha256(canonical).hexdigest() != expected:
                continue
            found.append((parse_utc(payload.get("observed_at_utc", "")), payload.get("entries", [])))
        except (json.JSONDecodeError, KeyError, ValueError, OSError):
            continue
    found.sort(key=lambda item: item[0])
    return [item[0] for item in found], [item[1] for item in found]


def add_margin_model(games: list[dict[str, Any]], data_root: Path) -> dict[str, Any]:
    snapshot = replay.latest_snapshot_dir()
    store, manifest = replay.build_store(snapshot)
    configs = REPO / "config" / "models"
    parent = json.loads((configs / "nfl-spread-structural-v7.json").read_text(encoding="utf-8"))
    challenger = json.loads((configs / "nfl-moneyline-margin-v1.json").read_text(encoding="utf-8"))
    if parent["artifact_hash"] != challenger["parent_artifact_hash"]:
        raise SystemExit("margin-v1 parent artifact hash mismatch")
    model = NFLSpreadModelV7.from_artifact(parent)
    qbs = replay.QBResolver(snapshot)
    seen_at, seen_entries = injury_history(data_root)
    no_priors = penalised = depth_chart = 0
    for index, g in enumerate(games):
        if g["season"] < EFFICIENCY_FIRST_SEASON:
            continue
        if index % 200 == 0:
            print(f"efficiency replay at game {index} of {len(games)}", flush=True)
        decision = g["kickoff"] - timedelta(hours=6)
        home_qb = qbs.projected(normalize_nfl_team_code(g["home"]), decision)
        away_qb = qbs.projected(normalize_nfl_team_code(g["away"]), decision)
        # The game's own Eastern date, so the engine's "gameday < date" cut cannot admit this game.
        eff = store.get_matchup_efficiency(
            g["home"], g["away"], as_of_date=g["date"], home_qb=home_qb, away_qb=away_qb
        )
        known = bisect.bisect_right(seen_at, decision)
        entries = seen_entries[known - 1] if known else []
        _, _, h_pen = check_nfl_qb_injury_status(g["home"], eff.home_qb or "", entries)
        _, _, a_pen = check_nfl_qb_injury_status(g["away"], eff.away_qb or "", entries)
        if h_pen or a_pen:
            eff = replace(
                eff,
                home_qb_tier_adj=eff.home_qb_tier_adj - h_pen,
                away_qb_tier_adj=eff.away_qb_tier_adj - a_pen,
            )
        no_priors += int(eff.home_prior_games == 0 or eff.away_prior_games == 0)
        penalised += int(bool(h_pen or a_pen))
        depth_chart += int(bool(home_qb and away_qb))

        def price(line: float, weight: float | None = None, *, _eff: Any = eff, _g: dict = g) -> float:
            return model.forecast_from_efficiency(
                _eff,
                spread_home_line=line,
                is_neutral_site=_g["neutral"],
                home_rest_days=_g["home_rest"],
                away_rest_days=_g["away_rest"],
                market_weight=weight,
            ).prob_home_win

        g["M_V7"] = price(g["home_line"])
        g["STRUCTURAL_ONLY"] = price(g["home_line"], 0.0)
        g["V7_LINE_WEIGHT_ONE"] = price(g["home_line"], 1.0)
        if g["open_line"] is not None:
            g["M_V7@open"] = price(g["open_line"])
    return {
        "efficiency_rows": manifest["team_rows"],
        "efficiency_gameday_range": manifest["gameday_range"],
        "games_with_a_side_lacking_prior_games": no_priors,
        "games_with_qb_injury_penalty": penalised,
        "games_with_depth_chart_qbs": depth_chart,
        "injury_snapshots": len(seen_at),
        "first_injury_snapshot": seen_at[0].isoformat() if seen_at else None,
    }


def add_regressions(games: list[dict[str, Any]], all_rows: list[validation.ValidationRow]) -> dict[str, Any]:
    champion = LearnedMarketArtifact.load(REPO / "config" / "models" / "nfl-elo-trend-lr-v4.json")
    season_of = {g["event_id"]: g["season"] for g in games}
    coefficients: dict[str, Any] = defaultdict(dict)

    def served(g: dict[str, Any]) -> validation.ValidationRow:
        row = g["row"]
        if not g["neutral"]:
            return row
        p = row.elo_neutral_probability
        return replace(row, elo_probability=p, elo_logit_probability=validation.elo_logit(p))

    for g in games:
        row = served(g)
        g["CHAMP"] = champion.probability(
            "moneyline", {"elo_probability": row.elo_probability, "trend_gap": row.trend_gap}
        )
        g["RAW_ELO"] = row.elo_probability
        g["CHAMP_NO_NEUTRAL_RULE"] = champion.probability(
            "moneyline", {"elo_probability": g["row"].elo_probability, "trend_gap": g["row"].trend_gap}
        )
        g["L_FIXED"] = logit_line(g["home_line"])
        if g["open_line"] is not None:
            g["L_FIXED@open"] = logit_line(g["open_line"])
    for season in SEASONS:
        train = [r for r in all_rows if season_of.get(str(r.event_id), season) < season]
        train_games = [g for g in games if g["season"] < season]
        test = [g for g in games if g["season"] == season]
        if max(g["date"] for g in train_games) >= min(g["date"] for g in test):
            raise SystemExit(f"season-forward split overlaps at {season}")
        home_rate = sum(r.outcome for r in train) / len(train)
        for g in test:
            g["HOME_ONLY"] = home_rate
        for name, features in F3.items():
            model = validation._fit(train, features)
            probs = model.predict_proba(validation._matrix([served(g) for g in test], features))[:, 1]
            for g, p in zip(test, probs, strict=True):
                g[name] = float(p)
            coefficients[name][season] = {
                "train_rows": len(train),
                "intercept": float(model.intercept_[0]),
                **{f: float(c) for f, c in zip(features, model.coef_[0], strict=True)},
            }
        line_model = LogisticRegression(max_iter=2_000, solver="lbfgs")
        line_model.fit([[-g["home_line"]] for g in train_games], [g["y"] for g in train_games])
        for key, column in (("L_FIT", "home_line"), ("L_FIT@open", "open_line")):
            have = [g for g in test if g[column] is not None]
            if have:
                probs = line_model.predict_proba([[-g[column]] for g in have])[:, 1]
                for g, p in zip(have, probs, strict=True):
                    g[key] = float(p)
        coefficients["L_FIT"][season] = {
            "train_rows": len(train_games),
            "intercept": float(line_model.intercept_[0]),
            "points_of_home_favouritism": float(line_model.coef_[0][0]),
        }
    return coefficients


# ----------------------------------------------------------------------------- scoring
def per_game(games: list[dict[str, Any]], key: str) -> dict[str, np.ndarray]:
    p = np.clip(np.array([g[key] for g in games], dtype=float), 1e-12, 1 - 1e-12)
    y = np.array([g["y"] for g in games], dtype=float)
    return {
        "brier": (p - y) ** 2,
        "log_loss": -(y * np.log(p) + (1 - y) * np.log(1 - p)),
        "winner": ((p >= 0.5) == (y == 1)).astype(float),
    }


def summary(games: list[dict[str, Any]], key: str) -> dict[str, Any]:
    m = calibration_metrics([g[key] for g in games], [g["y"] for g in games])
    return {
        "n": len(games),
        "winner": float(per_game(games, key)["winner"].mean()),
        "brier": m.get("brier_score"),
        "log_loss": m.get("log_loss"),
        "slope": m.get("calibration_slope"),
        "intercept": m.get("calibration_intercept"),
        "ece": m.get("expected_calibration_error"),
    }


def paired(games: list[dict[str, Any]], key: str, base: str) -> dict[str, Any]:
    """Candidate minus base, resampling whole (season, week) blocks."""
    ids: dict[tuple[int, int], int] = {}
    block = np.array([ids.setdefault((g["season"], g["week"]), len(ids)) for g in games])
    counts = np.bincount(block).astype(float)
    draws = np.random.default_rng(SEED).integers(0, len(ids), (DRAWS, len(ids)))
    a, b = per_game(games, key), per_game(games, base)
    out: dict[str, Any] = {"n": len(games), "weeks": len(ids)}
    for metric in ("log_loss", "brier", "winner"):
        diff = a[metric] - b[metric]
        sums = np.bincount(block, weights=diff)
        boot = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
        se = float(boot.std(ddof=1))
        low, high = np.percentile(boot, [2.5, 97.5])
        mean = float(diff.mean())
        out[metric] = {
            "diff": mean,
            "ci95": [float(low), float(high)],
            "se": se,
            "p": math.erfc(abs(mean) / se / math.sqrt(2)) if se > 0 else 1.0,
        }
    return out


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    running, out = 0.0, {}
    for rank, (name, p) in enumerate(sorted(pvalues.items(), key=lambda item: item[1])):
        running = max(running, min(1.0, (len(pvalues) - rank) * p))
        out[name] = running
    return out


def windows(games: list[dict[str, Any]], key: str) -> dict[str, list[dict[str, Any]]]:
    w1 = [g for g in games if g["season"] in SEASONS and key in g]
    return {
        "W1": w1,
        "W2": [g for g in w1 if g["date"] >= W2_START],
        "W3": [g for g in w1 if g["date"] > W3_AFTER],
        "W1_regular": [g for g in w1 if g["game_type"] == "REG"],
        "W1_2021on": [g for g in w1 if g["season"] >= EFFICIENCY_FIRST_SEASON],
    }


def evaluate(games: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name in (*CANDIDATES, "RAW_ELO", "HOME_ONLY", "STRUCTURAL_ONLY"):
        entry: dict[str, Any] = {}
        for label, subset in windows(games, name).items():
            if len(subset) >= 30:
                entry[label] = {
                    "candidate": summary(subset, name),
                    "champion": summary(subset, "CHAMP"),
                    "diff": paired(subset, name, "CHAMP"),
                }
        w1 = windows(games, name)["W1"]
        entry["seasons"] = {}
        for season in sorted({g["season"] for g in w1}):
            subset = [g for g in w1 if g["season"] == season]
            entry["seasons"][season] = {
                "candidate": summary(subset, name),
                "champion": summary(subset, "CHAMP"),
                "diff": paired(subset, name, "CHAMP"),
            }
        result[name] = entry
    adjusted = holm({n: result[n]["W1"]["diff"]["log_loss"]["p"] for n in CANDIDATES})
    for name in CANDIDATES:
        entry = result[name]
        main, late = entry["W1"]["diff"], entry["W2"]["diff"]
        better = sum(s["diff"]["log_loss"]["diff"] < 0 for s in entry["seasons"].values())
        total = len(entry["seasons"])
        slope = entry["W1"]["candidate"]["slope"]
        checks = {
            "1_w1_log_loss": main["log_loss"]["diff"] < 0
            and main["log_loss"]["ci95"][1] < 0
            and adjusted[name] < 0.05,
            "2_w1_brier": main["brier"]["diff"] < 0,
            "3_seasons": better >= math.ceil(2 * total / 3),
            "4_w2_sign": late["log_loss"]["diff"] < 0 and late["brier"]["diff"] < 0,
            "5_slope": 0.8 <= slope <= 1.2,
        }
        if main["log_loss"]["diff"] >= 0:
            verdict = "REJECTED"
        elif all(checks.values()):
            verdict = "SUPPORTED ON REPLAY"
        else:
            verdict = "INCONCLUSIVE"
        entry.update(holm_p=adjusted[name], seasons_better=[better, total], checks=checks, verdict=verdict)
    return result


def secondary(games: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [g for g in games if g["season"] in SEASONS]
    out: dict[str, Any] = {}
    for key, base in (("M_V7", "L_FIXED"), ("M_V7", "L_FIT"), ("L_FIT", "L_FIXED")):
        subset = [g for g in scored if key in g]
        out[f"{key} minus {base}"] = paired(subset, key, base)
    opened = [g for g in scored if "M_V7@open" in g and "L_FIXED@open" in g]
    out["opener_games"] = {
        "n": len(opened),
        "first": min(g["date"] for g in opened),
        "last": max(g["date"] for g in opened),
        "champion": summary(opened, "CHAMP"),
    }
    for name in ("M_V7", "L_FIXED", "L_FIT"):
        out["opener_games"][name] = {
            "open": summary(opened, f"{name}@open"),
            "close": summary(opened, name),
            "open_minus_champion": paired(opened, f"{name}@open", "CHAMP"),
            "close_minus_champion": paired(opened, name, "CHAMP"),
            "open_minus_close": paired(opened, f"{name}@open", name),
        }
        late = [g for g in opened if g["date"] >= W2_START]
        out["opener_games"][name]["W2_open_minus_champion"] = paired(late, f"{name}@open", "CHAMP")
    return out


def gate(games: list[dict[str, Any]]) -> dict[str, Any]:
    """The 594 rows of commit 3c6c6aca: the last 594 of the 2021..2026-10-08 replay rows (40% of 1,485).

    A date filter on the recorded window takes 601 because the cut falls inside a Sunday, so the rows
    are taken by count. The recorded run scored the champion without the neutral-site rule.
    """
    upto = [g for g in games if "M_V7" in g and g["date"] <= "2026-10-08"]
    subset = upto[-594:]
    keys = ("M_V7", "CHAMP_NO_NEUTRAL_RULE", "L_FIXED", "V7_LINE_WEIGHT_ONE", "STRUCTURAL_ONLY")
    return {
        "replay_rows_to_2026-10-08": len(upto),
        "games": len(subset),
        "first_date": subset[0]["date"],
        "recorded": {
            "M_V7_brier_winner": [0.2071, 0.673],
            "champion_brier_winner": [0.2198, 0.660],
            "line_alone_brier": 0.2068,
            "structural_only_brier": 0.2277,
        },
        **{k: summary(subset, k) for k in keys},
    }


def served_packet(games: list[dict[str, Any]]) -> dict[str, Any]:
    """Replay against one stored forecast packet made by the serving path on 2026-10-29."""
    payload = json.loads((REPO / "outputs" / "analysis" / "nfl_20261029_preview.json").read_text("utf-8"))
    candidate = payload["nfl"]["candidates"][0]
    g = next(g for g in games if g["event_id"] == str(candidate["event_id"]))
    served = candidate["model_probability"]
    return {
        "event_id": g["event_id"],
        "served_elo": candidate["feature_basis"]["elo_probability"],
        "replay_elo": g["row"].elo_probability,
        "served_home_probability": served if candidate["selection"] == "home" else 1 - served,
        "replay_home_probability": g["CHAMP"],
    }


def reliability(games: list[dict[str, Any]]) -> dict[str, list[list[float]]]:
    """Favoured side, on the games every candidate scores: [games, mean predicted, share won] per band."""
    shared = [g for g in games if g["season"] in SEASONS and "M_V7" in g]
    out: dict[str, list[list[float]]] = {}
    for name in ("CHAMP", *CANDIDATES):
        bands = []
        for low, high in ((0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 1.01)):
            members = [
                (max(g[name], 1 - g[name]), g["y"] if g[name] >= 0.5 else 1 - g["y"])
                for g in shared
                if low <= max(g[name], 1 - g[name]) < high
            ]
            if members:
                p, y = np.array(members, dtype=float).T
                bands.append([len(members), float(p.mean()), float(y.mean())])
            else:
                bands.append([0, 0.0, 0.0])
        out[name] = bands
    return out


def parity(games: list[dict[str, Any]], data_root: Path) -> dict[str, Any]:
    """Replayed champion probability against stored v4 rows in the local ledger copies (no results read)."""
    import openpyxl

    wanted = (
        "event_id",
        "market_type",
        "selection",
        "model_version",
        "model_probability",
        "elo_probability",
        "trend_gap",
    )
    by_id = {g["event_id"]: g for g in games}
    seen: dict[tuple[str, str], dict[str, Any]] = {}
    for path in (
        data_root / "model_ledgers" / "nfl-moneyline-elo-trend-lr.xlsx",
        data_root / "flat" / "nfl.xlsx",
    ):
        if not path.exists():
            continue
        book = openpyxl.load_workbook(path, read_only=True, data_only=True)
        for sheet in book:
            iterator = sheet.iter_rows(values_only=True)
            header = list(next(iterator, ()) or ())
            if not set(wanted) <= set(header):
                continue
            for values in iterator:
                record = {k: values[header.index(k)] for k in wanted}
                if record["model_version"] == "nfl-elo-trend-lr-v4" and record["market_type"] == "moneyline":
                    seen[(str(record["event_id"]), str(record["selection"]))] = record
        book.close()
    gaps, elo_gaps = [], []
    for (event_id, selection), record in seen.items():
        g = by_id.get(event_id)
        if g is None or record["model_probability"] in (None, ""):
            continue
        replayed = g["CHAMP"] if selection == "home" else 1 - g["CHAMP"]
        gaps.append(abs(replayed - float(record["model_probability"])))
        if record["elo_probability"] not in (None, ""):
            elo_gaps.append(abs(g["RAW_ELO"] - float(record["elo_probability"])))
    return {
        "stored_rows": len(seen),
        "matched": len(gaps),
        "max_gap": max(gaps, default=None),
        "mean_gap": float(np.mean(gaps)) if gaps else None,
        "within_0.005": sum(x <= 0.005 for x in gaps),
        "elo_compared": len(elo_gaps),
        "elo_max_gap": max(elo_gaps, default=None),
    }


# ----------------------------------------------------------------------------- report
def pct(value: float) -> str:
    return f"{100 * value:.1f}%"


def delta(block: dict[str, Any]) -> str:
    return f"{block['diff']:+.4f} [{block['ci95'][0]:+.4f}, {block['ci95'][1]:+.4f}]"


def table(result: dict[str, Any], window: str, names: tuple[str, ...]) -> list[str]:
    lines = [
        f"### {window}",
        "",
        (
            "| Model | Games | Winner | Brier | Log loss | Slope | ECE | Log-loss diff [95%] | Brier diff [95%] "
            "| Winner diff, points [95%] |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name in names:
        entry = result[name].get(window)
        if entry is None:
            continue
        # The champion row is repeated whenever the game set changes (M_V7 starts in 2021).
        champ = entry["champion"]
        row = (
            f"| CHAMP (same games as below) | {champ['n']} | {pct(champ['winner'])} | {champ['brier']:.4f} | "
            f"{champ['log_loss']:.4f} | {champ['slope']:.2f} | {pct(champ['ece'])} | | | |"
        )
        if not any(line.startswith(f"| CHAMP (same games as below) | {champ['n']} |") for line in lines):
            lines.append(row)
        c, d = entry["candidate"], entry["diff"]
        slope = "n/a" if c["slope"] is None or name == "HOME_ONLY" else f"{c['slope']:.2f}"
        w = d["winner"]
        lines.append(
            f"| {name} | {c['n']} | {pct(c['winner'])} | {c['brier']:.4f} | {c['log_loss']:.4f} | {slope} | "
            f"{pct(c['ece'])} | {delta(d['log_loss'])} | {delta(d['brier'])} | "
            f"{100 * w['diff']:+.1f} [{100 * w['ci95'][0]:+.1f}, {100 * w['ci95'][1]:+.1f}] |"
        )
    return [*lines, ""]


def markdown(result: dict[str, Any], extra: dict[str, Any]) -> str:
    names = (*CANDIDATES, "RAW_ELO", "HOME_ONLY", "STRUCTURAL_ONLY")
    ordered = (
        "R_ELO_TREND",
        "R_LOGIT_TREND",
        "R_LOGIT",
        "L_FIXED",
        "L_FIT",
        "RAW_ELO",
        "HOME_ONLY",
        "M_V7",
        "STRUCTURAL_ONLY",
    )
    lines = ["# Generated tables", ""]
    for window in ("W1", "W2", "W3", "W1_regular", "W1_2021on"):
        lines += table(result, window, ordered)
    lines += [
        "### Verdicts",
        "",
        "| Candidate | Holm p | Seasons better | 1 | 2 | 3 | 4 | 5 | Verdict |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name in CANDIDATES:
        e = result[name]
        marks = " | ".join("yes" if v else "no" for v in e["checks"].values())
        lines.append(
            f"| {name} | {e['holm_p']:.4f} | {e['seasons_better'][0]} of {e['seasons_better'][1]} | {marks} | {e['verdict']} |"
        )
    lines += [
        "",
        "### Log-loss difference against CHAMP by season",
        "",
        "| Season | Games | CHAMP log loss | " + " | ".join(CANDIDATES) + " |",
        "|---|---|---|" + "---|" * len(CANDIDATES),
    ]
    for season in SEASONS:
        base = result["L_FIT"]["seasons"][season]
        cells = []
        for name in CANDIDATES:
            s = result[name]["seasons"].get(season)
            cells.append("n/a" if s is None else f"{s['diff']['log_loss']['diff']:+.4f}")
        lines.append(
            f"| {season} | {base['champion']['n']} | {base['champion']['log_loss']:.4f} | "
            + " | ".join(cells)
            + " |"
        )
    lines += [
        "",
        "### Secondary: line-model decomposition (first minus second)",
        "",
        "| Pair | Games | Log loss [95%] | Brier [95%] |",
        "|---|---|---|---|",
    ]
    for key, d in extra["secondary"].items():
        if key != "opener_games":
            lines.append(f"| {key} | {d['n']} | {delta(d['log_loss'])} | {delta(d['brier'])} |")
    o = extra["secondary"]["opener_games"]
    c = o["champion"]
    lines += [
        "",
        f"### Opener sensitivity ({o['n']} games, {o['first']} to {o['last']})",
        "",
        "| Model | Winner | Brier | Log loss | Slope | Log loss vs CHAMP [95%] | Brier vs CHAMP [95%] |",
        "|---|---|---|---|---|---|---|",
        f"| CHAMP | {pct(c['winner'])} | {c['brier']:.4f} | {c['log_loss']:.4f} | {c['slope']:.2f} | | |",
    ]
    for name in ("M_V7", "L_FIXED", "L_FIT"):
        for kind in ("open", "close"):
            s, d = o[name][kind], o[name][f"{kind}_minus_champion"]
            lines.append(
                f"| {name} at {kind} | {pct(s['winner'])} | {s['brier']:.4f} | {s['log_loss']:.4f} | {s['slope']:.2f} | {delta(d['log_loss'])} | {delta(d['brier'])} |"
            )
    lines += ["", "| Same model, open minus close | Log loss [95%] | Brier [95%] |", "|---|---|---|"]
    for name in ("M_V7", "L_FIXED", "L_FIT"):
        d = o[name]["open_minus_close"]
        lines.append(f"| {name} | {delta(d['log_loss'])} | {delta(d['brier'])} |")
    lines += [
        "",
        "| At the open, champion-out-of-fit games only | Games | Log loss vs CHAMP [95%] | Brier vs CHAMP [95%] |",
        "|---|---|---|---|",
    ]
    for name in ("M_V7", "L_FIXED", "L_FIT"):
        d = o[name]["W2_open_minus_champion"]
        lines.append(f"| {name} | {d['n']} | {delta(d['log_loss'])} | {delta(d['brier'])} |")
    lines += [
        "",
        "### Favoured side, 2021-2026 shared games (games, mean predicted, share won)",
        "",
        "| Model | 50-60% | 60-70% | 70-80% | 80%+ |",
        "|---|---|---|---|---|",
    ]
    for name, bands in extra["reliability"].items():
        cells = " | ".join(f"{n:.0f}, {pct(p)}, {pct(y)}" if n else "0" for n, p, y in bands)
        lines.append(f"| {name} | {cells} |")
    lines += ["", "### Smallest log-loss difference detectable on W1 at 80% power (2.8 x bootstrap SE)", ""]
    lines += [
        f"- {n}: {2.8 * result[n]['W1']['diff']['log_loss']['se']:.4f}" for n in names if n in CANDIDATES
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("e:/MP/data"))
    args = parser.parse_args()
    below_normal_priority()
    games, all_rows, info = build_games(args.data_root)
    print("data", json.dumps(info), flush=True)
    coefficients = add_regressions(games, all_rows)
    info.update(add_margin_model(games, args.data_root))
    result = evaluate(games)
    extra = {
        "data": info,
        "gate": gate(games),
        "parity": parity(games, args.data_root),
        "served_packet": served_packet(games),
        "reliability": reliability(games),
        "secondary": secondary(games),
        "coefficients": coefficients,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(
        json.dumps(
            {"generated_at_utc": datetime.now(UTC).isoformat(), "candidates": result, **extra}, indent=1
        ),
        encoding="utf-8",
    )
    text = markdown(result, extra)
    (OUT / "tables.md").write_text(text, encoding="utf-8")
    print(text)
    print("gate", json.dumps(extra["gate"], indent=1))
    print("parity", json.dumps(extra["parity"]))
    print("served_packet", json.dumps(extra["served_packet"]))
    print("info", json.dumps(info))
    print("coefficients 2026", json.dumps({k: v[2026] for k, v in coefficients.items()}, indent=1))


if __name__ == "__main__":
    main()
