"""NCAAB-3 re-judge (pin ``outputs/ncaab/candidates_261204/PIN.md``): P2, P1 and J1 against served v7.

Prior seasons only. Data is read from ``--data-root`` (the live checkout, read only); the only files written
are ``results.json`` and ``j1_frozen.json`` inside this checkout. No study script that logs a read is called.

    PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 \
        python scripts/ncaab_research/candidates_261204/rejudge.py --data-root E:/MP
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
REPO = HERE.parents[2]
for _p in (HERE, RESEARCH, RESEARCH / "feature_lab_261127"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import evaluate as ev
import grader
import lab_common as lc
import metrics as m

nr = grader.nr
OUT = REPO / "outputs" / "ncaab" / "candidates_261204"
FROZEN = HERE / "j1_frozen.json"
CONFIRM_SHA = "70c6248e69ae31ebdf0c3e490c59c171c3e23ab7b5c7e66642b0ca740f376173"
J1_ID, J1_ALPHA = "a:spread:J1", 10.0
# candidate forward start days, as 2025-26 holdout strata (sizing added after the results were seen)
FORWARD_STARTS = ("2025-12-08", "2025-12-22", "2025-12-31")
EARLY_GAMES = 10


class GateError(RuntimeError):
    pass


def below_normal_priority() -> None:
    if os.name == "nt":
        import ctypes

        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x4000)


def rebase(root: Path) -> None:
    """Point the loaders' data paths at ``root``: the research data is untracked and absent from a worktree."""
    market = root / "data" / "research" / "ncaab_market"
    nr.SCOREBOARD = root / nr.SCOREBOARD.relative_to(nr_repo())
    nr.LINES = root / nr.LINES.relative_to(nr_repo())
    grader.REPO = root
    grader.DATA = market
    grader.COMPONENTS = market / "v7ms_components.jsonl"
    grader.LOSO_V7 = market / "v7ms_loso_fit_preds.jsonl"
    grader.LINE_SOURCES["espn_archive"]["path"] = nr.LINES


def nr_repo() -> Path:
    return Path(nr.__file__).resolve().parents[1]


def sha_lf(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def gate(name: str, got: float, want: float, tol: float, log: dict[str, Any]) -> None:
    log[name] = {"got": got, "published": want, "tolerance": tol, "ok": abs(got - want) <= tol}
    if not log[name]["ok"]:
        raise GateError(f"{name}: got {got}, published {want}")


def read_preds(path: Path) -> pd.DataFrame:
    df = pd.read_json(path, lines=True, dtype={"event_id": str})
    if df["event_id"].duplicated().any():
        raise GateError(f"duplicate events in {path.name}")
    bad = (df["season"] >= lc.LOCK_SEASON_MIN) | (df["game_date"].astype(str) >= grader.LOCK_DATE_MIN)
    if bad.any():
        raise GateError(f"{path.name} holds locked rows")
    df["game_date"] = df["game_date"].astype(str).str[:10]
    return df


def p_margin(mu: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return grader.p_home_from_margin(mu, scale, np.full(len(mu), "t8"))


# ------------------------------------------------------------------------------------------------ frames
# Every comparison frame carries: event_id season game_date gp margin mu_v mu_c p_v p_c [pb_v pb_c] lined
def compare(f: pd.DataFrame) -> dict[str, Any]:
    def run(g: pd.DataFrame, pv: str = "p_v", pc: str = "p_c") -> dict[str, Any]:
        cols = (g[c].to_numpy() for c in ("game_date", "margin", "mu_v", "mu_c", pv, pc))
        return m.paired(*cols)

    arms = {
        arm: m.level(f["margin"].to_numpy(float), f[f"mu_{s}"].to_numpy(float), f[f"p_{s}"].to_numpy(float))
        for arm, s in (("comparator", "v"), ("candidate", "c"))
    }
    out: dict[str, Any] = {
        "pooled": run(f),
        "levels": arms,
        "share_changed": float((np.abs(f["mu_c"] - f["mu_v"]) > 1e-9).mean()),
        "by_season": {int(s): run(g) for s, g in f.groupby("season")},
        "early_lt10_games": run(f[f["gp"] < EARLY_GAMES]),
        "from_10_games": run(f[f["gp"] >= EARLY_GAMES]),
        "n_lined": int(f["lined"].sum()),
        "n_unlined": int((~f["lined"]).sum()),
    }
    if "pb_v" in f:
        out["pooled_elo_blend"] = run(f, "pb_v", "pb_c")
    return out


def dev_frames(root: Path, gates: dict[str, Any]) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    archive = grader.load_archive(grader.DEV_SEASONS)  # verifies the protocol's pinned inputs
    v7 = grader.baseline_predictions(archive)["v7_served"]
    d1 = archive.loc[archive["d1"], ["event_id", "margin", "line"]]
    base = v7.merge(d1, on="event_id", how="inner")
    base["lined"] = base["line"].notna()
    base["game_date"] = base["game_date"].astype(str).str[:10]
    base = base.rename(columns={"games_played_min": "gp", "mu_margin": "mu_v", "p_home_ml": "pb_v"})
    keep = ["event_id", "season", "game_date", "gp", "margin", "mu_v", "scale_margin", "pb_v", "lined"]
    base = base[keep]
    frames = {}
    for short, grid in (("P1", "P1_player_availability"), ("P2", "P2_returning_production_early")):
        d = root / "outputs" / "ncaab" / "research_261120" / grid
        meta = json.loads((d / f"{grid}.meta.json").read_text(encoding="utf-8"))
        if sha_lf(d / f"{grid}.jsonl") != meta["predictions_file_sha256"]:
            raise GateError(f"{grid} predictions differ from their meta sha256")
        pred = read_preds(d / f"{grid}.jsonl")
        f = base.merge(
            pred[["event_id", "mu_margin", "scale_margin", "p_home_ml"]],
            on="event_id",
            how="left",
            suffixes=("", "_c"),
        )
        if f["mu_margin"].isna().any() or len(pred) != len(base):
            raise GateError(f"{grid} does not cover the D1 games one to one")
        if not np.allclose(f["scale_margin"], f["scale_margin_c"], atol=1e-6):
            raise GateError(f"{grid} changed the margin scale")
        f = f.rename(columns={"mu_margin": "mu_c", "p_home_ml": "pb_c"})
        scale = f["scale_margin"].to_numpy(float)
        f["p_v"] = p_margin(f["mu_v"].to_numpy(float), scale)
        f["p_c"] = p_margin(f["mu_c"].to_numpy(float), scale)
        frames[short] = f
    lined = frames["P2"][frames["P2"]["lined"]]
    cols = [lined[c].to_numpy() for c in ("game_date", "margin", "mu_v", "mu_c", "pb_v", "pb_c")]
    r = m.paired(*cols, n_boot=50)
    gate("p2_lined_n", float(r["n"]), 22947, 0, gates)
    gate("p2_rmse_delta", r["rmse"]["delta"], -0.02522, 1e-5, gates)
    gate("p2_blend_logloss_delta", r["logloss"]["delta"], -0.00104, 1e-5, gates)
    return frames, archive


def home_ids(paths: list[Path], wanted: set[str]) -> dict[str, str]:
    """Event id -> home team id, reading identity fields only; locked days are skipped on their date."""
    out: dict[str, str] = {}
    for path in paths:
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("date") is None or lc.is_locked(None, ev._iso(rec["date"])):
                    continue
                for e in rec.get("events") or []:
                    eid = str(e.get("event_id"))
                    if eid in wanted:
                        out.setdefault(eid, str(e.get("home_team_id")))
    return out


def confirmation_frame(root: Path, boards: list[Path], gates: dict[str, Any]) -> pd.DataFrame:
    path = root / "outputs/ncaab/research_261120/P1_player_availability/confirmation_v5_preds.jsonl"
    if lc.sha256_file(path) != CONFIRM_SHA:
        raise GateError("confirmation predictions differ from the pinned sha256")
    pred = read_preds(path)
    ids = set(pred["event_id"])
    scores, stats = ev.load_outcomes(home_ids(boards, ids), paths=boards)
    f = pred[pred["event_id"].isin(scores)].copy()
    f["margin"] = [scores[e][0] - scores[e][1] for e in f["event_id"]]
    lines = root / "data/research/ncaab_market/backfill_261120/espn_lines.jsonl"
    lined = set()
    for rec in grader._iter_jsonl(lines):
        eid = str(rec["event_id"])
        if eid in ids and (rec.get("selected") or {}).get("home_spread_line") is not None:
            lined.add(eid)
    f["lined"] = f["event_id"].isin(lined)
    f = f.rename(
        columns={
            "games_played_min": "gp",
            "mu_v7": "mu_v",
            "mu_margin": "mu_c",
            "p_home_ml_v7_served": "pb_v",
            "p_home_ml": "pb_c",
        }
    ).reset_index(drop=True)
    scale = f["scale_margin"].to_numpy(float)
    f["p_v"] = p_margin(f["mu_v"].to_numpy(float), scale)
    f["p_c"] = p_margin(f["mu_c"].to_numpy(float), scale)
    g = f[f["lined"]]
    r = m.paired(*[g[c].to_numpy() for c in ("game_date", "margin", "mu_v", "mu_c", "p_v", "p_c")], n_boot=50)
    gate("p1_confirmation_lined_n", float(r["n"]), 20826, 0, gates)
    gate("p1_confirmation_rmse_delta", r["rmse"]["delta"], -0.010280, 1e-5, gates)
    gates["p1_confirmation_games"] = {"predicted": len(pred), "with_final": len(f), "join": stats}
    return f


def j1_frames(
    root: Path, boards: list[Path], archive: pd.DataFrame, gates: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    rule = json.loads(ev.RULE_PATH.read_text(encoding="utf-8"))
    sha = lc.canonical_sha256(rule)
    if sha != ev.STAMP_PATH.read_text(encoding="utf-8").split()[0]:
        raise GateError("feature lab rule differs from its stamp")
    lib_path = root / rule["library"]["path"]
    if lc.sha256_file(lib_path) != rule["library"]["sha256"]:
        raise GateError("feature library differs from the pinned sha256")
    lib = ev.load_library(lib_path)
    wanted = dict(zip(lib["event_id"], lib["home_team_id"], strict=True))
    scores, _ = ev.load_outcomes(wanted, paths=boards)
    df = ev.add_window(ev.attach_outcomes(lib, scores), rule)
    cand = next(c for c in ev.build_candidates(rule) if c.cid == J1_ID)
    cols = cand.grids["single"]
    train = ev.window_rows(df, cand, cols, "train")
    fit = ev.fit_ridge(train.x, train.y, J1_ALPHA)
    k0 = ev.train_const(df, cand)

    hold = df[df["window"] == "holdout"]
    hold = hold[hold[["served_mu_margin", "served_scale_margin", "served_dist"]].notna().all(axis=1)].copy()
    if (hold["served_dist"] != "t8").any():
        raise GateError("a served margin distribution is not t8")
    x, names = ev.design(hold, cols, cand, "spread")
    adj = fit.predict(x)
    mu = hold["served_mu_margin"].to_numpy(float)
    f = pd.DataFrame(
        {
            "event_id": hold["event_id"].to_numpy(),
            "season": hold["season"].to_numpy(int),
            "game_date": hold["game_date"].astype(str).to_numpy(),
            "margin": mu + hold["y_a_spread"].to_numpy(float),
            "mu_v": mu,
            "mu_c": mu + adj,
            "scale_margin": hold["served_scale_margin"].to_numpy(float),
            "lined": hold["line_spread_home"].notna().to_numpy(),
        }
    )
    ref = archive[["event_id", "sample"]]
    served = grader.baseline_predictions(archive)["v7_served"][["event_id", "mu_margin"]]
    f = f.merge(ref, on="event_id", how="left").merge(served, on="event_id", how="left")
    if f["sample"].isna().any() or f["mu_margin"].isna().any():
        raise GateError("a J1 holdout game is missing from the served v7 archive")
    gates["j1_comparator_max_abs_diff_vs_served_v7"] = float(np.abs(f["mu_v"] - f["mu_margin"]).max())
    if gates["j1_comparator_max_abs_diff_vs_served_v7"] > 1e-6:
        raise GateError("the library's served margin is not served v7")
    f = f.rename(columns={"sample": "gp"}).drop(columns="mu_margin")
    scale = f["scale_margin"].to_numpy(float)
    f["p_v"] = p_margin(f["mu_v"].to_numpy(float), scale)
    f["p_c"] = p_margin(f["mu_c"].to_numpy(float), scale)
    shifted = f.copy()
    shifted["mu_v"] = f["mu_v"] + k0
    shifted["p_v"] = p_margin(shifted["mu_v"].to_numpy(float), scale)

    g = shifted[shifted["lined"]]
    r = m.paired(*[g[c].to_numpy() for c in ("game_date", "margin", "mu_v", "mu_c", "p_v", "p_c")], n_boot=50)
    lv = m.level(g["margin"].to_numpy(float), g["mu_v"].to_numpy(float), g["p_v"].to_numpy(float))
    gate("j1_holdout_spread_n", float(r["n"]), 7407, 0, gates)
    gate("j1_mae_delta_vs_v7_plus_intercept", r["mae"]["delta"], -0.066, 5e-4, gates)
    gate("j1_rmse_v7_plus_intercept", lv["rmse"], 11.453, 5e-4, gates)
    gate("j1_rmse_candidate", lv["rmse"] + r["rmse"]["delta"], 11.353, 5e-4, gates)

    d1 = archive[archive["d1"] & (archive["game_date"].astype(str) >= rule["split"]["holdout_start"])]
    gates["j1_holdout_d1_games_not_in_library"] = int((~d1["event_id"].isin(set(lib["event_id"]))).sum())
    frozen = {
        "candidate": J1_ID,
        "definition": "served v7 margin mean + ridge adjustment: ymean + z . beta, z = (x - mu) / sd, "
        "a null x gives z = 0; paired columns enter as home minus away",
        "alpha": J1_ALPHA,
        "train": rule["split"]["train"],
        "n_train": len(train.y),
        "rule_sha256": sha,
        "library_sha256": rule["library"]["sha256"],
        "library_columns": cols,
        "design_names": names,
        "mu": [float(v) for v in fit.scaler.mu],
        "sd": [float(v) for v in fit.scaler.sd],
        "ymean": float(fit.ymean),
        "beta": [float(v) for v in fit.beta],
        "train_intercept_of_v7_residual": float(k0),
    }
    copy = json.loads(json.dumps(frozen))  # what a forward scorer would load
    x_copy, names_copy = ev.design(hold, copy["library_columns"], cand, "spread")
    if names_copy != copy["design_names"]:
        raise GateError("the serialised columns do not rebuild the design")
    gate(
        "j1_frozen_constants_max_abs_diff",
        float(np.abs(m.frozen_adjustment(x_copy, copy) - adj).max()),
        0.0,
        1e-9,
        gates,
    )
    return f, shifted, frozen


def like_for_like(frames: dict[str, pd.DataFrame]) -> dict[str, Any]:
    j1 = frames["J1"].set_index("event_id")
    out: dict[str, Any] = {}
    aligned = {}
    for k in ("P1", "P2"):
        f = frames[k].set_index("event_id").loc[j1.index].reset_index()
        if not np.allclose(f["margin"], j1["margin"].to_numpy()):
            raise GateError("outcomes differ between the J1 and development frames")
        aligned[k] = f
        out[f"{k}_vs_v7"] = compare(f)["pooled"]
    out["J1_vs_v7"] = compare(frames["J1"])["pooled"]
    for k, f in aligned.items():
        cols = [j1.reset_index()[c].to_numpy() for c in ("game_date", "margin")]
        out[f"J1_vs_{k}"] = m.paired(
            *cols, f["mu_c"].to_numpy(), j1["mu_c"].to_numpy(), f["p_c"].to_numpy(), j1["p_c"].to_numpy()
        )
    return out


def forward_stratum(j1: pd.DataFrame) -> dict[str, Any]:
    """J1 on the 2025-26 games after each start day: the part of a season a forward test could still see.

    Not in the pin. Sizing takes the effect and standard error of the first (longest) stratum.
    """
    cards = {}
    for after in FORWARD_STARTS:
        g = j1[(j1["season"] == 2026) & (j1["game_date"] > after)]
        cols = (g[c].to_numpy() for c in ("game_date", "margin", "mu_v", "mu_c", "p_v", "p_c"))
        cards[after] = m.paired(*cols)
        cards[after]["share_early_lt10_games"] = float((g["gp"] < EARLY_GAMES).mean())
    ref = cards[FORWARD_STARTS[0]]
    for card in cards.values():
        card["power_at_this_n"] = {
            k: m.power(card["n"], ref["n"], ref[k]["se"], ref[k]["delta"]) for k in ("rmse", "mae", "logloss")
        }
    sizing = {k: m.games_needed(ref["n"], ref[k]["se"], ref[k]["delta"]) for k in ("rmse", "mae", "logloss")}
    return {"strata": cards, "games_needed_from_first_stratum": sizing}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True, type=Path)
    root = ap.parse_args(argv).data_root.resolve()
    below_normal_priority()
    rebase(root)
    market = root / "data" / "research" / "ncaab_market"
    boards = [market / "scoreboard.jsonl", market / "backfill_261120" / "scoreboard.jsonl"]
    gates: dict[str, Any] = {}

    dev, archive = dev_frames(root, gates)
    confirm = confirmation_frame(root, boards, gates)
    j1, j1_shifted, frozen = j1_frames(root, boards, archive, gates)

    windows = {
        "P1": {"development_2023_2026": dev["P1"], "confirmation_2018_20_22": confirm},
        "P2": {"development_2023_2026": dev["P2"]},
        "J1": {"holdout_vs_v7": j1, "holdout_vs_v7_plus_intercept": j1_shifted},
    }
    results: dict[str, Any] = {"gates": gates, "candidates": {}}
    for cid, wins in windows.items():
        cards = {name: compare(f) for name, f in wins.items()}
        checks = {n: m.window_checks(c["pooled"], c["by_season"]) for n, c in cards.items()}
        # sample size for a forward test: pooled primary games, raw served v7 comparator only
        pool = j1 if cid == "J1" else pd.concat(list(wins.values()), ignore_index=True)
        pooled = compare(pool)["pooled"]
        results["candidates"][cid] = {
            "windows": cards,
            "checks": checks,
            "verdict": m.verdict(list(checks.values())),
            "pooled_primary": pooled,
            "games_needed_mae": m.games_needed(pooled["n"], pooled["mae"]["se"], pooled["mae"]["delta"]),
            # not in the pin: added after the results were seen, to size the draft's squared-error primary
            "games_needed_rmse_after_the_fact": m.games_needed(
                pooled["n"], pooled["rmse"]["se"], pooled["rmse"]["delta"]
            ),
        }
    results["like_for_like_j1_holdout"] = like_for_like({"P1": dev["P1"], "P2": dev["P2"], "J1": j1})
    results["j1_forward_stratum_after_the_fact"] = forward_stratum(j1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    FROZEN.write_text(json.dumps(frozen, indent=1) + "\n", encoding="utf-8")
    for cid, r in results["candidates"].items():
        print(cid, r["verdict"], "games_needed_mae", r["games_needed_mae"])
        for name, card in r["windows"].items():
            p = card["pooled"]
            line = " ".join(
                f"{k} {p[k]['delta']:+.5f} [{p[k]['ci95'][0]:+.5f},{p[k]['ci95'][1]:+.5f}]"
                for k in m.DELTA_KEYS
            )
            print(f"  {name} n={p['n']} dates={p['n_dates']} {line}")
    fs = results["j1_forward_stratum_after_the_fact"]
    print("forward stratum games needed", fs["games_needed_from_first_stratum"])
    for after, card in fs["strata"].items():
        deltas = " ".join(
            f"{k} {card[k]['delta']:+.5f} [{card[k]['ci95'][0]:+.5f},{card[k]['ci95'][1]:+.5f}]"
            for k in ("rmse", "mae", "logloss")
        )
        print(f"  after {after} n={card['n']} {deltas} power {card['power_at_this_n']}")
    print(json.dumps(gates, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
