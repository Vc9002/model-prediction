"""NCAAF-3 (champion comparison on identical games) and NCAAF-4 (games-played stack). Research only.

Pin: ``outputs/ncaaf/champions_261204/PIN.md``. Reads replay files from the live checkout by absolute path and
writes only under this worktree's ``outputs/ncaaf/champions_261204/``. Every row is filtered on its kickoff
timestamp (sealed test A7) before anything else is kept from it.

    python run.py coverage   outcome fields never kept
    python run.py check      pinned load checks (reproduces already-published 2025 figures)
    python run.py compare    NCAAF-3
    python run.py combine    NCAAF-4
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path[:0] = [str(HERE), str(REPO / "scripts"), str(REPO / "src")]

import lib

LIVE = Path("E:/MP")
RES = LIVE / "data" / "research"
REPLAY = RES / "ncaaf_v7_work" / "v5_replay_rows.jsonl"
PARQUET = RES / "ncaaf_lab_261127" / "baseline" / "baseline_predictions.parquet"
V5_2026 = RES / "ncaaf_lab_261127" / "forward" / "v5_2026_close.jsonl"
WALK = RES / "ncaaf_v71_work" / "walk_cfbd_portal_m0.5_hl45.holdout.jsonl"
V51 = LIVE / "outputs" / "ncaaf" / "cfb_v51_work" / "holdout_predictions.jsonl"
RIDGE = LIVE / "outputs" / "ncaaf" / "model_261128" / "predictions_2025_2026.jsonl"
RIDGE_OOS = LIVE / "outputs" / "ncaaf" / "model_261128" / "fable_261129" / "oos_2018_2024.jsonl"
V71_SPEC = REPO / "outputs" / "ncaaf" / "cfb_v71_spec.json"
OUT = REPO / "outputs" / "ncaaf" / "champions_261204"

OUTCOME_KEYS = ("margin", "total")
MODELS = ("v52", "v51", "v71", "ridge")
PRIMARY_SEASONS = (2025, 2026)
SELECTION_SEASONS = (2023, 2024)
METRICS = ("margin_mae", "total_mae", "brier", "log_loss", "winner")


def below_normal() -> None:
    if os.name == "nt":
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        k.SetPriorityClass(k.GetCurrentProcess(), 0x00004000)


def jsonl(path: Path):
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(name: str, obj: Any) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


# ---------------------------------------------------------------------------------------------- loaders
def load_meta(outcomes: bool) -> dict[str, dict]:
    out = {}
    for r in jsonl(REPLAY):
        if not lib.allowed(r.get("start_utc")) or r.get("season") not in (2023, 2024, 2025, 2026):
            continue
        rec = {k: r[k] for k in ("season", "week", "start_utc", "date")}
        if outcomes:
            rec.update({k: float(r[k]) for k in OUTCOME_KEYS})
        out[str(r["event_id"])] = rec
    return out


def v71_rows(meta: dict) -> dict[str, dict]:
    """2025 and 2026 walk rows, outcome fields dropped at parse time."""
    out = {}
    for r in jsonl(WALK):
        eid = str(r.get("event_id"))
        if eid not in meta or r.get("season") not in PRIMARY_SEASONS or "no_call" in r:
            continue
        out[eid] = {k: v for k, v in r.items() if k not in OUTCOME_KEYS}
    return out


def v71_predict(rows: list[dict]) -> dict[str, tuple[float, float, float]]:
    import cfb_v7_fit as v7
    import cfb_v71_fit as v71

    if v7.project is not v71.project:
        raise RuntimeError("v7.project is not v7.1's project")
    spec = json.loads(V71_SPEC.read_text(encoding="utf-8"))
    pr = v7.v7_probabilities(rows, spec["stage2"], spec["margin_pmf"], spec["total_sds"])
    return {
        str(r["event_id"]): (float(pr["mu"][i]), float(pr["tot"][i]), float(pr["p_home"][i]))
        for i, r in enumerate(rows)
    }


def parquet_rows(meta: dict) -> dict[str, dict]:
    import pyarrow.parquet as pq

    cols = ["event_id", "home_id", "away_id", "game_class", "start_utc", "v5_mu", "v5_tot", "v5_p_home_win"]
    cols += ["v71_mu", "v71_tot", "v71_p_home_win"]
    out = {}
    for r in pq.read_table(PARQUET, columns=cols).to_pylist():
        eid = str(r["event_id"])
        if eid in meta and lib.allowed(r["start_utc"]):
            out[eid] = r
    return out


def finite(*xs: Any) -> bool:
    return all(x is not None and np.isfinite(float(x)) for x in xs)


def build(meta: dict) -> tuple[dict[str, dict], dict]:
    """event_id -> {home_id, away_id, game_class, min_gp, preds{model: (mu, tot, p_home)}}, plus load audit."""
    pq_rows = parquet_rows(meta)
    walk = v71_rows(meta)
    w71 = v71_predict([walk[e] for e in sorted(walk)])
    v5_26 = {str(r["event_id"]): r for r in jsonl(V5_2026) if str(r["event_id"]) in meta}

    games: dict[str, dict] = {}
    for eid, m in meta.items():
        s = m["season"]
        g: dict[str, Any] = {"preds": {}}
        if s <= 2025:
            r = pq_rows.get(eid)
            if r is None:
                continue
            g["home_id"], g["away_id"] = str(r["home_id"]), str(r["away_id"])
            g["parquet_class"] = r["game_class"]
            if finite(r["v5_mu"], r["v5_tot"], r["v5_p_home_win"]):
                g["preds"]["v52"] = (r["v5_mu"], r["v5_tot"], r["v5_p_home_win"])
            if finite(r["v71_mu"], r["v71_tot"], r["v71_p_home_win"]):
                g["preds"]["v71"] = (r["v71_mu"], r["v71_tot"], r["v71_p_home_win"])
        else:
            w = walk.get(eid)
            if w is None:
                continue
            g["home_id"], g["away_id"] = str(w["home_id"]), str(w["away_id"])
            g["preds"]["v71"] = w71[eid]
            r = v5_26.get(eid)
            if r and finite(r["v5_mu"], r["v5_tot"], r["v5_p_home_win"]):
                g["preds"]["v52"] = (r["v5_mu"], r["v5_tot"], r["v5_p_home_win"])
        games[eid] = g

    parity = {"v51_file_v5_block": {"n": 0, "max_mu": 0.0, "max_tot": 0.0, "max_p": 0.0, "means_differ": 0}}
    for r in jsonl(V51):
        row = r["row"]
        eid = str(row.get("event_id"))
        if (
            not lib.allowed(row.get("start_utc"))
            or eid not in games
            or meta[eid]["season"] not in PRIMARY_SEASONS
        ):
            continue
        g = games[eid]
        for key, name in (("v5.1", "v51"), ("v5", None)):
            b = r[key]
            if not finite(b.get("mu"), b.get("tmu"), b.get("p_home")):
                continue
            mu, p = lib.orient(str(row["home_id"]), g["home_id"], g["away_id"], b["mu"], b["p_home"])
            if name:
                g["preds"][name] = (mu, b["tmu"], p)
            elif "v52" in g["preds"]:
                a = parity["v51_file_v5_block"]
                a["n"] += 1
                ref = g["preds"]["v52"]
                for k, x, y in zip(("max_mu", "max_tot", "max_p"), (mu, b["tmu"], p), ref, strict=True):
                    a[k] = max(a[k], abs(float(x) - float(y)))
                a["means_differ"] += int(
                    abs(mu - float(ref[0])) > 0.01 or abs(b["tmu"] - float(ref[1])) > 0.01
                )

    for path, seasons, kmu, ktot, kp in (
        (RIDGE, PRIMARY_SEASONS, "mu_margin", "mu_total", "p_home_win"),
        (RIDGE_OOS, SELECTION_SEASONS, "mu_m", "mu_t", "p_home"),
    ):
        for r in jsonl(path):
            eid = str(r.get("event_id"))
            if (
                not lib.allowed(r.get("kickoff_utc"))
                or eid not in games
                or meta[eid]["season"] not in seasons
            ):
                continue
            if r.get("no_call") or not finite(r.get(kmu), r.get(ktot), r.get(kp)):
                continue
            g = games[eid]
            mu, p = lib.orient(str(r["home_id"]), g["home_id"], g["away_id"], r[kmu], r[kp])
            g["preds"]["ridge"] = (mu, r[ktot], p)
            g["game_class"], g["min_gp"] = r["game_class"], r["min_gp"]

    # Parity of the 2025 walk rows pushed through the pinned v7.1 spec against the stored lab predictions.
    a = {"n": 0, "max_mu": 0.0, "max_tot": 0.0, "max_p": 0.0}
    for eid, pred in w71.items():
        if meta[eid]["season"] != 2025 or "v71" not in games.get(eid, {}).get("preds", {}):
            continue
        a["n"] += 1
        mu, p = lib.orient(
            str(walk[eid]["home_id"]), games[eid]["home_id"], games[eid]["away_id"], pred[0], pred[2]
        )
        for k, x, y in zip(
            ("max_mu", "max_tot", "max_p"), (mu, pred[1], p), games[eid]["preds"]["v71"], strict=True
        ):
            a[k] = max(a[k], abs(float(x) - float(y)))
    parity["v71_walk_vs_parquet_2025"] = a
    return games, parity


def population(meta: dict, games: dict, seasons: tuple, models: tuple) -> list[str]:
    ids = [
        e for e, g in games.items() if meta[e]["season"] in seasons and all(m in g["preds"] for m in models)
    ]
    return sorted(ids, key=lambda e: (meta[e]["start_utc"], e))


# ---------------------------------------------------------------------------------------------- coverage
def cmd_coverage(_: argparse.Namespace) -> None:
    meta = load_meta(outcomes=False)
    games, parity = build(meta)
    prim = population(meta, games, PRIMARY_SEASONS, MODELS)
    sel = population(meta, games, SELECTION_SEASONS, ("v52", "v71", "ridge"))
    out: dict[str, Any] = {"cutoff": lib.CUTOFF.isoformat(), "parity": parity}
    out["max_kickoff_retained"] = max(meta[e]["start_utc"] for e in prim)
    for s in (2023, 2024, 2025, 2026):
        ids = [e for e, g in games.items() if meta[e]["season"] == s]
        common = sel if s in SELECTION_SEASONS else prim
        mine = [e for e in common if meta[e]["season"] == s]
        out[str(s)] = {
            "replay_games_before_cutoff": sum(m["season"] == s for m in meta.values()),
            "with_prediction": {m: sum(m in games[e]["preds"] for e in ids) for m in MODELS},
            "identical": len(mine),
            "identical_by_class": dict(Counter(games[e]["game_class"] for e in mine)),
            "ridge_games_not_identical": sum("ridge" in games[e]["preds"] for e in ids) - len(mine),
            "identical_weeks_1_to_4": sum(
                lib.season_week(meta[e]["week"], meta[e]["start_utc"]) <= 4 for e in mine
            ),
            "december_january_games_coded_week_1_to_4": sum(
                meta[e]["week"] <= 4 and lib.season_week(meta[e]["week"], meta[e]["start_utc"]) > 4
                for e in mine
            ),
            "week_by_month": {
                k: [min(v), max(v), len(v)]
                for k, v in _group((meta[e]["start_utc"][5:7], meta[e]["week"]) for e in mine).items()
            },
        }
    out["class_disagreements"] = sum(
        g.get("parquet_class") not in (None, g.get("game_class"))
        for e, g in games.items()
        if e in set(prim + sel)
    )
    out["inputs_sha256"] = {p.name: sha(p) for p in (REPLAY, PARQUET, V5_2026, WALK, V51, RIDGE, RIDGE_OOS)}
    write("coverage.json", out)
    print(json.dumps(out, indent=1))


def _group(pairs) -> dict:
    out: dict = {}
    for k, v in pairs:
        out.setdefault(k, []).append(v)
    return dict(sorted(out.items()))


# ---------------------------------------------------------------------------------------------- scoring
def arrays(meta: dict, games: dict, ids: list[str], models: tuple) -> dict:
    ym = np.array([meta[e]["margin"] for e in ids])
    yt = np.array([meta[e]["total"] for e in ids])
    losses = {}
    for m in models:
        mu, tot, p = (np.array([float(games[e]["preds"][m][i]) for e in ids]) for i in range(3))
        losses[m] = lib.game_losses(mu, tot, p, ym, yt)
    season = np.array([meta[e]["season"] for e in ids])
    week = np.array([lib.season_week(meta[e]["week"], meta[e]["start_utc"]) for e in ids])
    return {
        "ids": ids,
        "losses": losses,
        "season": season,
        "week": week,
        "cls": np.array([games[e]["game_class"] for e in ids]),
        "cluster": np.array([f"{s}-{w:02d}" for s, w in zip(season, week, strict=True)]),
    }


def slices(a: dict) -> dict[str, np.ndarray]:
    s, w, c = a["season"], a["week"], a["cls"]
    out = {"pooled": np.ones(len(s), bool)}
    for y in sorted(set(s.tolist())):
        out[f"season {y}"] = s == y
    out["weeks 1-4"] = w <= 4
    out["weeks 5+"] = w >= 5
    out["FBS-FBS"] = c == "FBS-FBS"
    out["FBS-FCS"] = c == "FBS-FCS"
    for y in sorted(set(s.tolist())):
        out[f"{y} weeks 1-4"] = (s == y) & (w <= 4)
        out[f"{y} weeks 5+"] = (s == y) & (w >= 5)
        out[f"{y} FBS-FBS"] = (s == y) & (c == "FBS-FBS")
        out[f"{y} FBS-FCS"] = (s == y) & (c == "FBS-FCS")
    return out


def table(a: dict, models: tuple) -> dict:
    out = {}
    for name, mask in slices(a).items():
        out[name] = {
            "n": int(mask.sum()),
            **{m: {k: round(lib.mean(v[mask]), 5) for k, v in a["losses"][m].items()} for m in models},
        }
    return out


def paired(a: dict, x: str, y: str, metric: str, mask: np.ndarray) -> dict:
    d = a["losses"][x][metric] - a["losses"][y][metric]
    return lib.cluster_boot(d[mask], a["cluster"][mask])


def all_pairs(a: dict, models: tuple) -> dict:
    out: dict = {}
    for x, y in combinations(models[::-1], 2):
        key = f"{x} - {y}"
        out[key] = {
            name: {k: paired(a, x, y, k, mask) for k in (*METRICS, "margin_bias", "total_bias")}
            for name, mask in slices(a).items()
        }
    return out


def cmd_compare(_: argparse.Namespace) -> None:
    meta = load_meta(outcomes=True)
    games, _p = build(meta)
    ids = population(meta, games, PRIMARY_SEASONS, MODELS)
    a = arrays(meta, games, ids, MODELS)
    pairs = all_pairs(a, MODELS)
    challengers = ("v51", "v71", "ridge")
    raw = {m: paired(a, m, "v52", "margin_mae", a["season"] > 0) for m in challengers}
    adj = lib.holm([raw[m]["p"] for m in challengers])
    decision = {}
    for m, p in zip(challengers, adj, strict=True):
        per = [paired(a, m, "v52", "margin_mae", a["season"] == s)["estimate"] for s in PRIMARY_SEASONS]
        decision[f"{m} vs v52"] = {
            **raw[m],
            "holm_p": p,
            "season_estimates": per,
            "verdict": lib.verdict(raw[m]["estimate"], p, per).replace("A ", f"{m} ").replace("B ", "v52 "),
        }
    new = paired(a, "v71", "ridge", "margin_mae", a["season"] > 0)
    per = [paired(a, "v71", "ridge", "margin_mae", a["season"] == s)["estimate"] for s in PRIMARY_SEASONS]
    decision["v71 vs ridge"] = {
        **new,
        "season_estimates": per,
        "verdict": lib.verdict(new["estimate"], new["p"], per).replace("A ", "v71 ").replace("B ", "ridge "),
    }
    sel_models = ("v52", "v71", "ridge")
    s = arrays(meta, games, population(meta, games, SELECTION_SEASONS, sel_models), sel_models)
    write(
        "compare.json",
        {
            "primary": {
                "n": len(ids),
                "table": table(a, MODELS),
                "pairs": all_pairs(a, MODELS),
                "decision": decision,
            },
            "selection_2023_2024": {
                "n": len(s["ids"]),
                "table": table(s, sel_models),
                "pairs": all_pairs(s, sel_models),
            },
        },
    )
    for name, row in table(a, MODELS).items():
        print(f"\n== {name} n={row['n']}")
        for m in MODELS:
            print(f"  {m:6s} " + " ".join(f"{k}={v:.4f}" for k, v in row[m].items()))
    print("\n== decision")
    print(json.dumps(decision, indent=1))
    for pair, by in pairs.items():
        print(f"\n## {pair}")
        for name in ("pooled", "season 2025", "season 2026", "weeks 1-4", "weeks 5+", "FBS-FBS", "FBS-FCS"):
            print(
                f"  {name:12s} "
                + " | ".join(
                    f"{k} {by[name][k]['estimate']:+.4f} [{by[name][k]['lo']:+.4f},{by[name][k]['hi']:+.4f}]"
                    f"{'' if by[name][k]['usable'] else ' (few weeks)'}"
                    for k in METRICS
                )
            )
    print("\n== selection 2023-2024")
    for name, row in table(s, sel_models).items():
        if name.startswith(("pooled", "season", "weeks", "FBS")):
            print(
                name,
                row["n"],
                {m: (row[m]["margin_mae"], row[m]["total_mae"], row[m]["brier"]) for m in sel_models},
            )


# ---------------------------------------------------------------------------------------------- stack
STACK_BASE = ("ridge", "v71", "v52")
STACK_SCORED = (2024, 2025, 2026)


def cmd_combine(_: argparse.Namespace) -> None:
    meta = load_meta(outcomes=True)
    games, _p = build(meta)
    ids = population(meta, games, (2023, 2024, 2025, 2026), STACK_BASE)
    a = arrays(meta, games, ids, STACK_BASE)
    bucket = np.array([lib.gp_bucket(games[e]["min_gp"]) for e in ids])
    out: dict = {"n_by_season": {str(k): int(v) for k, v in Counter(a["season"].tolist()).items()}}
    for target, idx, key in (("margin", 0, "margin_mae"), ("total", 1, "total_mae")):
        y = np.array([meta[e][target] for e in ids])
        x = np.column_stack([[float(games[e]["preds"][m][idx]) for e in ids] for m in STACK_BASE])
        preds = {"equal": x.mean(axis=1)}
        weights = {}
        preds["global"], weights["global"] = lib.walk_forward_stack(
            x, y, a["season"], bucket, STACK_SCORED, by_bucket=False
        )
        preds["by_games_played"], weights["by_games_played"] = lib.walk_forward_stack(
            x, y, a["season"], bucket, STACK_SCORED, by_bucket=True
        )
        loss = {k: np.abs(v - y) for k, v in preds.items()}
        loss.update({m: a["losses"][m][key] for m in STACK_BASE})
        bias = {k: v - y for k, v in preds.items()}
        masks = {"primary 2025+2026": np.isin(a["season"], PRIMARY_SEASONS)}
        masks.update({f"season {s}": a["season"] == s for s in STACK_SCORED})
        prim = masks["primary 2025+2026"]
        masks["weeks 1-4"] = prim & (a["week"] <= 4)
        masks["weeks 5+"] = prim & (a["week"] >= 5)
        masks["FBS-FBS"] = prim & (a["cls"] == "FBS-FBS")
        masks["FBS-FCS"] = prim & (a["cls"] == "FBS-FCS")
        res: dict = {
            "weights [intercept, ridge, v71, v52, n_train]": weights,
            "mae": {},
            "bias": {},
            "paired": {},
        }
        for name, mask in masks.items():
            res["mae"][name] = {
                "n": int(mask.sum()),
                **{k: round(lib.mean(v[mask]), 5) for k, v in loss.items()},
            }
            res["bias"][name] = {k: round(lib.mean(v[mask]), 5) for k, v in bias.items()}
        for arm in preds:
            others = [m for m in STACK_BASE] + (["global", "equal"] if arm == "by_games_played" else [])
            for ref in others:
                res["paired"][f"{arm} - {ref}"] = {
                    name: lib.cluster_boot((loss[arm] - loss[ref])[mask], a["cluster"][mask])
                    for name, mask in masks.items()
                }
        out[target] = res
    write("combine.json", out)
    for target in ("margin", "total"):
        res = out[target]
        print(f"\n######## {target}")
        print(json.dumps(res["weights [intercept, ridge, v71, v52, n_train]"]))
        for name, row in res["mae"].items():
            print(name, row, "bias", res["bias"][name])
        for pair, by in res["paired"].items():
            print(
                f"{pair:28s} "
                + " | ".join(
                    f"{n}: {r['estimate']:+.4f} [{r['lo']:+.4f},{r['hi']:+.4f}]"
                    for n, r in by.items()
                    if n in ("primary 2025+2026", "season 2024", "season 2025", "season 2026")
                )
            )


# ---------------------------------------------------------------------------------------------- checks
def cmd_check(_: argparse.Namespace) -> None:
    meta = load_meta(outcomes=True)
    games, parity = build(meta)
    fails = []
    v5_file, walk_pq = parity["v51_file_v5_block"], parity["v71_walk_vs_parquet_2025"]
    if v5_file["n"] == 0 or v5_file["means_differ"] > 0.01 * v5_file["n"]:
        fails.append(f"champion means in the v5.1 file: {v5_file}")
    if walk_pq["n"] == 0 or max(walk_pq["max_mu"], walk_pq["max_tot"], walk_pq["max_p"]) > 0.001:
        fails.append(f"v7.1 walk against parquet: {walk_pq}")
    # Orientation and outcome agreement: the walk and v5.1 files carry their own results for the same games.
    agree = Counter()
    for r in jsonl(WALK):
        eid = str(r.get("event_id"))
        if eid in games and r.get("season") in PRIMARY_SEASONS and lib.allowed(meta[eid]["start_utc"]):
            m, _ = lib.orient(
                str(r["home_id"]), games[eid]["home_id"], games[eid]["away_id"], float(r["margin"]), 0.5
            )
            agree["walk_n"] += 1
            agree["walk_bad"] += int(
                abs(m - meta[eid]["margin"]) > 1e-9 or abs(r["total"] - meta[eid]["total"]) > 1e-9
            )
    for r in jsonl(V51):
        row = r["row"]
        eid = str(row.get("event_id"))
        if lib.allowed(row.get("start_utc")) and eid in games and meta[eid]["season"] in PRIMARY_SEASONS:
            g = games[eid]
            m, _ = lib.orient(str(row["home_id"]), g["home_id"], g["away_id"], float(row["margin"]), 0.5)
            agree["v51_n"] += 1
            agree["v51_bad"] += int(abs(m - meta[eid]["margin"]) > 1e-9)
    for r in jsonl(RIDGE_OOS):
        eid = str(r.get("event_id"))
        if lib.allowed(r.get("kickoff_utc")) and eid in games and meta[eid]["season"] in SELECTION_SEASONS:
            g = games[eid]
            m, _ = lib.orient(str(r["home_id"]), g["home_id"], g["away_id"], float(r["margin"]), 0.5)
            agree["oos_n"] += 1
            agree["oos_bad"] += int(abs(m - meta[eid]["margin"]) > 1e-9)
    fails += [f"outcome disagreement {k}={v}" for k, v in agree.items() if k.endswith("_bad") and v]
    # Published 2025 figures. Ridge: model_261128/report_261128.md section 3 (934 games). Served champion: the
    # ``season_2025 | v5`` row of cfb_v7_report.md (941 games), per PIN amendment 1.
    repro = {}
    for name, model, idx, key, models, n, published in (
        ("ridge margin", "ridge", 0, "margin", ("ridge", "v52"), 934, 12.438),
        ("v52 margin", "v52", 0, "margin", ("v52",), 941, 12.951),
        ("v52 total", "v52", 1, "total", ("v52",), 941, 12.873),
    ):
        ids = population(meta, games, (2025,), models)
        mae = float(np.mean([abs(games[e]["preds"][model][idx] - meta[e][key]) for e in ids]))
        repro[name] = {"n": len(ids), "mae": round(mae, 4), "published": published}
        if len(ids) != n or abs(mae - published) > 0.0015:
            fails.append(f"reproduction {name}: {repro[name]}")
    # Explanation of the first failure: the 12.889 in the ridge report is a linear map of the raw v5 projection
    # refitted on seasons before 2025, not the served artifact.
    raw = {}
    for r in jsonl(REPLAY):
        eid = str(r.get("event_id"))
        if lib.allowed(r.get("start_utc")) and r.get("season", 9999) <= 2025:
            raw[eid] = (r["season"], float(r["raw_margin"]), float(r["margin"]))
    fit = np.array([(m, y) for s, m, y in raw.values() if s < 2025])
    slope = np.polyfit(fit[:, 0], fit[:, 1], 1)
    ids = population(meta, games, (2025,), ("ridge", "v52"))
    mae = float(np.mean([abs(np.polyval(slope, raw[e][1]) - raw[e][2]) for e in ids]))
    repro["raw v5 refit before 2025 (explanation only)"] = {
        "n": len(ids),
        "mae": round(mae, 4),
        "published": 12.889,
    }
    out = {"parity": parity, "outcomes": dict(agree), "reproduction_2025": repro, "failures": fails}
    write("check.json", out)
    print(json.dumps(out, indent=1))
    if fails:
        raise SystemExit(1)


def main() -> None:
    below_normal()
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("coverage", "check", "compare", "combine"))
    args = ap.parse_args()
    {"coverage": cmd_coverage, "check": cmd_check, "compare": cmd_compare, "combine": cmd_combine}[
        args.command
    ](args)


if __name__ == "__main__":
    main()
