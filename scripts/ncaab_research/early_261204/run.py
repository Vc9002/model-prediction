"""NCAAB-7 runner (pin ``outputs/ncaab/early_261204/PIN.md``). Research only, prior seasons only.

Data is read from ``--data-root`` (the live checkout, read only). Written: the engine table under ``--work``
and ``dev.json``, ``frozen.json``, ``held.json`` under this checkout's ``outputs/ncaab/early_261204``.

    PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 \
        python scripts/ncaab_research/early_261204/run.py engine|dev|held|curve --work DIR
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
REPO = HERE.parents[2]
for _p in (HERE, RESEARCH, RESEARCH / "level_ml_261204", REPO / "scripts", REPO / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import early_core as core
import early_engine
import lm_data
from confirmation import replay_261120 as replay

from model_prediction.models.ncaab_v7_serving import combine_f1

OUT = REPO / "outputs" / "ncaab" / "early_261204"
CONFIRM_HISTORY_SEASONS = (2016, 2017, 2018, 2019, 2020, 2022)
CURRENT_HISTORY_SEASONS = (2023, 2024, 2025, 2026)
LINE_FIRST_SEASON = 2018
V7_SETTINGS = "c010_l02_off"  # carry 0.1, prior strength 2, tier prior
_EVENT_ID = re.compile(r'"event_id"\s*:\s*"(\d+)"')


class GateError(RuntimeError):
    pass


class Paths:
    def __init__(self, root: Path) -> None:
        market = root / "data" / "research" / "ncaab_market"
        research = root / "outputs" / "ncaab" / "research_261120"
        external = root / "data" / "research" / "ncaab_external"
        self.scoreboard = market / "scoreboard.jsonl"
        self.backfill = market / "backfill_261120" / "scoreboard.jsonl"
        self.lines = market / "espn_lines.jsonl"
        self.backfill_lines = market / "backfill_261120" / "espn_lines.jsonl"
        self.components = market / "v7ms_components.jsonl"
        self.confirm_components = research / "confirmation" / "components"
        self.preds = research / "A_ml_w0" / "A_ml_w0.jsonl"
        self.confirm_preds = research / "confirmation" / "A_ml_w0_confirmation_preds.jsonl"
        self.d1_components = research / "D1_prior_regression" / "d1_components.jsonl"
        self.continuity = external / "player_features" / "pit_player_features.jsonl"
        self.continuity_early = external / "player_features_v5" / "pit_player_features.jsonl"
        self.cbbd = external / "cbbd"

    def hashed(self) -> dict[str, str]:
        files = [v for k, v in vars(self).items() if k not in ("confirm_components", "cbbd")]
        files += [self.confirm_components / f"components_{s}.jsonl" for s in CONFIRM_HISTORY_SEASONS]
        return {f"{p.parent.name}/{p.name}": lm_data.sha256_file(p) for p in files}


def below_normal_priority() -> None:
    if os.name == "nt":
        import ctypes

        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x4000)


# ----------------------------------------------------------------------------------------------- history
def current_history(paths: Paths) -> list[dict[str, Any]]:
    """Main scoreboard events before the seal (2021-22 on), first completed occurrence per id."""
    seen: dict[str, dict[str, Any]] = {}
    for rec in lm_data.iter_open_records(paths.scoreboard, "date"):
        if rec.get("http_status") != 200:
            continue
        for ev in rec["events"]:
            if int(ev["season_year"]) >= lm_data.SEAL_SEASON:
                continue
            if not ev["completed"] or ev["home_score"] is None or ev["away_score"] is None:
                continue
            lm_data.assert_unsealed(lm_data.et_day(ev["start_utc"]), ev["season_year"])
            seen.setdefault(str(ev["event_id"]), {**ev, "sb_date": rec["date"]})
    return list(seen.values())


def confirmation_history(paths: Paths) -> list[dict[str, Any]]:
    replay.BACKFILL_SCOREBOARD = paths.backfill
    replay.CBBD_DIR = paths.cbbd
    events, _ = replay.load_confirmation_history()
    if max(int(e["season_year"]) for e in events) > 2022:
        raise GateError("confirmation history reaches past 2021-22")
    return events


def stored_components(paths: Paths) -> pd.DataFrame:
    rows = []
    sources = [(paths.confirm_components / f"components_{s}.jsonl", (s,)) for s in CONFIRM_HISTORY_SEASONS]
    sources.append((paths.components, CURRENT_HISTORY_SEASONS))
    for path, seasons in sources:
        for rec in lm_data.iter_open_records(path, "day"):
            if int(rec["season_year"]) in seasons and rec["d1_home"] and rec["d1_away"]:
                rows.append(
                    {
                        "event_id": str(rec["event_id"]),
                        "season": int(rec["season_year"]),
                        "date": rec["day"],
                        "g": int(rec["sample"]),
                        "R": float(rec["rg_c010_l02_k14"]),
                        "v6": float(rec["v6_mean"]),
                    }
                )
    df = pd.DataFrame(rows)
    if df["event_id"].duplicated().any():
        raise GateError("duplicate component rows")
    v6 = df["v6"].to_numpy(float)
    df["T"] = core.hinge(v6, core.KNOT)
    return df


def served_predictions(paths: Paths) -> pd.DataFrame:
    rows = []
    for path, seasons in ((paths.confirm_preds, CONFIRM_HISTORY_SEASONS), (paths.preds, CURRENT_HISTORY_SEASONS)):
        for rec in lm_data.iter_open_records(path, "game_date"):
            if int(rec["season"]) in seasons:
                rows.append(
                    {
                        "event_id": str(rec["event_id"]),
                        "mu_v7": float(rec["mu_margin"]),
                        "scale": float(rec["scale_margin"]),
                    }
                )
    return pd.DataFrame(rows)


def gate_g2(df: pd.DataFrame) -> dict[str, Any]:
    check = df[~df["season"].isin((2023, 2024))]
    mine = np.array([combine_f1(r, v, g)[0] for r, v, g in zip(check["R"], check["v6"], check["g"], strict=True)])
    worst = float(np.max(np.abs(mine - check["mu_v7"].to_numpy(float))))
    if worst > 1e-6:
        raise GateError(f"G2: served mean differs from the combiner by {worst}")
    return {"n": len(check), "max_abs_diff": worst}


def cmd_engine(args: argparse.Namespace) -> int:
    paths = Paths(args.data_root)
    t0 = time.time()
    parts = []
    for name, loader, seasons in (
        ("confirmation", confirmation_history, CONFIRM_HISTORY_SEASONS),
        ("current", current_history, CURRENT_HISTORY_SEASONS),
    ):
        engine = early_engine.CarryEngine(loader(paths))
        rows = engine.components(seasons, limit_days=args.limit_days)
        parts.append(pd.DataFrame(rows))
        print(f"{name}: {len(rows)} rows, {engine.n} teams, {time.time() - t0:.0f}s", flush=True)
        del engine
    table = pd.concat(parts, ignore_index=True)
    if table["event_id"].duplicated().any():
        raise GateError("duplicate engine rows")
    args.work.mkdir(parents=True, exist_ok=True)
    name = "engine_probe.pkl" if args.limit_days else "engine.pkl"
    table.to_pickle(args.work / name)
    print(f"wrote {args.work / name} ({time.time() - t0:.0f}s)", flush=True)
    return 0


def engine_table(paths: Paths, work: Path, base: pd.DataFrame, gates: dict[str, Any]) -> pd.DataFrame:
    table = pd.read_pickle(work / "engine.pkl")
    j = base[["event_id", "R"]].merge(table, on="event_id", how="left", validate="one_to_one")
    served = core.variant(early_engine.SERVED_CARRY, early_engine.SERVED_LAMBDA, None)
    diff = np.abs(j[served].to_numpy(float) - j["R"].to_numpy(float))
    if not np.isfinite(diff).all() or diff.max() > 1e-3:
        raise GateError(f"G3: {int((~(diff <= 1e-3)).sum())} games differ from the stored v7 ridge")
    gates["G3"] = {"n": len(j), "max_abs_diff": float(diff.max())}
    stored = pd.DataFrame(list(lm_data.iter_open_records(paths.d1_components, "day")))
    stored["event_id"] = stored["event_id"].astype(str)
    k = stored.merge(table, on="event_id", how="inner", validate="one_to_one")
    worst = 0.0
    for r in core.R_GRID[1:]:
        col = core.variant(early_engine.SERVED_CARRY, early_engine.SERVED_LAMBDA, r)
        worst = max(worst, float(np.max(np.abs(k[col] - k[f"d1_r{round(r * 100):03d}"]))))
    for mine, theirs in (("D_h", "prev_minus_cm_home"), ("D_a", "prev_minus_cm_away")):
        a, b = k[mine].to_numpy(float), k[theirs].to_numpy(float)
        if (np.isfinite(a) != np.isfinite(b)).any():
            raise GateError(f"G4: {mine} is missing on different games than the stored column")
        worst = max(worst, float(np.nanmax(np.abs(a - b))))
    expected = int(base["season"].isin(CURRENT_HISTORY_SEASONS).sum())
    if worst > 1e-3 or len(k) < expected:
        raise GateError(f"G4: max diff {worst}, joined {len(k)} of {expected}")
    gates["G4"] = {"n": len(k), "max_abs_diff": worst}
    return table.drop(columns=["season", "date"])


def attach_continuity(paths: Paths, df: pd.DataFrame) -> pd.DataFrame:
    values: dict[tuple[str, str], float] = {}
    for path, seasons in ((paths.continuity_early, (2019, 2020)), (paths.continuity, CURRENT_HISTORY_SEASONS)):
        for rec in lm_data.iter_open_records(path, "game_date"):
            if int(rec["season"]) in seasons and rec["continuity_same_team"] is not None:
                values[str(rec["event_id"]), rec["side"]] = float(rec["continuity_same_team"])
    for col, side in (("cont_h", "home"), ("cont_a", "away")):
        df[col] = [values.get((e, side), np.nan) for e in df["event_id"]]
    return df


def attach_outcomes(paths: Paths, df: pd.DataFrame, max_season: int) -> pd.DataFrame:
    """Margins and closing lines for seasons up to ``max_season`` only; later rows are dropped first."""
    df = df[df["season"] <= max_season].copy()
    scores = lm_data.load_scores(paths.backfill, max_season=min(max_season, 2022))
    scores.update(
        {
            k: v
            for k, v in lm_data.load_scores(paths.scoreboard, max_season=max_season).items()
            if v["season"] >= CURRENT_HISTORY_SEASONS[0]
        }
    )
    df["margin"] = [
        scores[e]["home_score"] - scores[e]["away_score"] if e in scores else np.nan for e in df["event_id"]
    ]
    if df["margin"].isna().any():
        raise GateError(f"{int(df['margin'].isna().sum())} games without a final")
    wanted = set(df.loc[df["season"] >= LINE_FIRST_SEASON, "event_id"])
    current = set(df.loc[df["season"] >= CURRENT_HISTORY_SEASONS[0], "event_id"])
    lines: dict[str, float] = {}
    for path, ids in ((paths.backfill_lines, wanted - current), (paths.lines, current)):
        with path.open(encoding="utf-8") as fh:
            for raw in fh:
                found = _EVENT_ID.search(raw)
                if found is None or found.group(1) not in ids:
                    continue  # a game outside the open set is never parsed
                rec = json.loads(raw)
                spread = (rec.get("selected") or {}).get("home_spread_line")
                if spread is not None:
                    lines[str(rec["event_id"])] = -float(spread)
    df["line"] = df["event_id"].map(lines).astype(float)
    return df


def build_frame(paths: Paths, work: Path, max_season: int, gates: dict[str, Any]) -> pd.DataFrame:
    base = stored_components(paths)
    preds = served_predictions(paths)
    df = base.merge(preds, on="event_id", how="left", validate="one_to_one")
    if df["mu_v7"].isna().any():
        raise GateError(f"{int(df['mu_v7'].isna().sum())} D1 games without a served v7 mean")
    gates["G2"] = gate_g2(df)
    table = engine_table(paths, work, base, gates)
    df = df.merge(table, on="event_id", how="left", validate="one_to_one")
    df = attach_continuity(paths, df)
    return attach_outcomes(paths, df, max_season)


def gate_published(
    df: pd.DataFrame, name: str, checks: list[tuple[str, np.ndarray, int, float, float | None]]
) -> dict[str, Any]:
    """Served v7 must reproduce published counts, RMSE and (where given) bias."""
    out = {}
    err = (df["margin"] - df["mu_v7"]).to_numpy(float)
    for label, mask, n, rmse, bias in checks:
        got = {
            "n": int(mask.sum()),
            "rmse": float(np.sqrt(np.mean(err[mask] ** 2))),
            "bias": float(err[mask].mean()),
        }
        ok = got["n"] == n and abs(got["rmse"] - rmse) <= 0.005
        ok = ok and (bias is None or abs(got["bias"] - bias) <= 0.005)
        out[label] = {**got, "published": {"n": n, "rmse": rmse, "bias": bias}, "ok": bool(ok)}
        if not ok:
            raise GateError(f"{name} {label}: got {got}")
    return out


def walk_forward(df: pd.DataFrame, seasons: tuple[int, ...], specs: dict[int, dict[str, dict]]) -> pd.DataFrame:
    parts = []
    for s in seasons:
        test = df[df["season"] == s].copy()
        for arm, spec in specs[s].items():
            test[f"mu_{arm}"] = core.predict(test, spec)
        parts.append(test)
    return pd.concat(parts, ignore_index=True)


def arms_for(season: int) -> list[str]:
    roster = season in core.ROSTER_SEASONS and season != core.ROSTER_SEASONS[0]
    return [a for a in core.ALL_ARMS if roster or a not in ("R0", "R")]


def arm_seasons(arm: str) -> tuple[int, ...]:
    return core.ROSTER_DEV_SEASONS if arm in ("R0", "R") else core.DEV_SEASONS


def cmd_dev(args: argparse.Namespace) -> int:
    paths = Paths(args.data_root)
    gates: dict[str, Any] = {}
    df = build_frame(paths, args.work, core.HELD_SEASON - 1, gates)
    absent = [s for s in range(core.FIRST_FIT_SEASON, core.HELD_SEASON) if s not in set(df["season"])]
    if absent != list(core.SKIPPED_SEASONS):
        raise GateError(f"unexpected seasons absent: {absent}")
    s25 = df["season"] == 2025
    gates["G1d"] = gate_published(
        df,
        "G1d",
        [
            ("2025_all", s25.to_numpy(), 5764, 11.50, 0.31),
            ("2025_openers", (s25 & (df["g"] == 0)).to_numpy(), 147, 13.95, None),
        ],
    )
    specs = {s: {a: core.fit(df, a, s) for a in arms_for(s)} for s in core.DEV_SEASONS}
    scored = walk_forward(df, core.DEV_SEASONS, specs)
    results = {}
    for arm in core.ALL_ARMS:
        seasons = arm_seasons(arm)
        part = scored[scored["season"].isin(seasons)]
        results[arm] = {
            "seasons": list(seasons),
            "groups": core.compare(part, arm),
            "by_season": core.season_deltas(part, arm, seasons),
        }
        print(f"dev {arm} done", flush=True)
    frozen_specs = {a: core.fit(df, a, core.HELD_SEASON) for a in core.ALL_ARMS}
    OUT.mkdir(parents=True, exist_ok=True)
    frozen = {
        "held_season": core.HELD_SEASON,
        "specs": frozen_specs,
        "inputs_sha256": paths.hashed(),
        "engine_sha256": lm_data.sha256_file(args.work / "engine.pkl"),
    }
    write_json(OUT / "frozen.json", frozen)
    write_json(
        OUT / "dev.json",
        {
            "gates": gates,
            "n_games_by_season": {int(k): int(v) for k, v in df.groupby("season").size().items()},
            "n_lined_by_season": {int(k): int(v) for k, v in df.groupby("season")["line"].count().items()},
            "fits": specs,
            "arms": results,
            "calibration": core.calibration(df[df["season"].isin(core.DEV_SEASONS)]),
        },
    )
    return 0


def cmd_held(args: argparse.Namespace) -> int:
    target = OUT / "held.json"
    if target.exists():
        raise GateError("the held season has already been scored (held.json exists)")
    paths = Paths(args.data_root)
    frozen = json.loads((OUT / "frozen.json").read_text(encoding="utf-8"))
    if frozen["inputs_sha256"] != paths.hashed():
        raise GateError("an input changed since the specification was frozen")
    if frozen["engine_sha256"] != lm_data.sha256_file(args.work / "engine.pkl"):
        raise GateError("the engine table changed since the specification was frozen")
    gates: dict[str, Any] = {}
    df = build_frame(paths, args.work, core.HELD_SEASON, gates)
    cur = (df["season"].isin(CURRENT_HISTORY_SEASONS) & df["line"].notna()).to_numpy()
    if int(cur.sum()) != 22947:
        raise GateError(f"G1: lined cohort is {int(cur.sum())}")
    g = df["g"].to_numpy()
    big = np.abs(np.nan_to_num(df["line"].to_numpy(float))) >= 20
    gates["G1"] = gate_published(
        df,
        "G1",
        [
            ("openers", cur & (g == 0), 589, 13.34, None),
            ("games_8plus", cur & (g >= 8), 17462, 11.18, None),
            ("line_20plus", cur & big, 1513, 12.87, 1.98),
        ],
    )
    held = df[df["season"] == core.HELD_SEASON].copy()
    for arm, spec in frozen["specs"].items():
        held[f"mu_{arm}"] = core.predict(held, spec)
    dev = json.loads((OUT / "dev.json").read_text(encoding="utf-8"))
    results, verdicts = {}, {}
    for arm in core.ALL_ARMS:
        results[arm] = {"groups": core.compare(held, arm)}
    for arm in core.CANDIDATES:
        verdicts[arm] = core.verdict(arm, dev["arms"][arm]["groups"], results[arm]["groups"])
    choices = [f["C"]["ridge_col"] for f in dev["fits"].values()] + [frozen["specs"]["C"]["ridge_col"]]
    if set(choices) == {V7_SETTINGS}:
        # C then differs from F only by the 4-decimal rounding of the stored ridge: no sign to label.
        verdicts["C"]["verdict"] = "not supported (every walk-forward choice was v7's own settings)"
    write_json(
        target,
        {
            "read_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "gates": gates,
            "n_games": len(held),
            "n_lined": int(held["line"].notna().sum()),
            "arms": results,
            "verdicts": verdicts,
            "calibration": core.calibration(held),
        },
    )
    for arm, v in verdicts.items():
        print(arm, v["verdict"], flush=True)
    return 0


def cmd_curve(args: argparse.Namespace) -> int:
    """Added after the held read, descriptive only: C's whole grid on seasons up to 2024-25 (no 2025-26 row).

    One least-squares fit of a and c per variant over 2015-16..2024-25; RMSE on all games and under 8 games.
    """
    paths = Paths(args.data_root)
    gates: dict[str, Any] = {}
    df = build_frame(paths, args.work, core.HELD_SEASON - 1, gates)
    y = df["margin"].to_numpy(float)
    early = (df["g"] < core.EARLY_SPAN).to_numpy()
    curve = {}
    for col in core.carry_grid():
        x = core.design(df, "C", {"ridge_col": col})
        err = y - x @ core.ols(x, y)
        curve[col] = {
            "rmse_all": float(np.sqrt(np.mean(err**2))),
            "rmse_lt8": float(np.sqrt(np.mean(err[early] ** 2))),
        }
    write_json(OUT / "carry_curve_posthoc.json", {"n": len(df), "n_lt8": int(early.sum()), "curve": curve})
    return 0


def write_json(path: Path, payload: dict[str, Any]) -> None:
    def rounded(v: Any) -> Any:
        if isinstance(v, float):
            return round(v, 8)
        if isinstance(v, dict):
            return {k: rounded(x) for k, x in v.items()}
        if isinstance(v, list | tuple):
            return [rounded(x) for x in v]
        return v

    with path.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(rounded(payload), fh, indent=1, sort_keys=True)
        fh.write("\n")
    print(f"wrote {path}", flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("engine", "dev", "held", "curve"))
    ap.add_argument("--data-root", type=Path, default=Path("E:/MP"))
    ap.add_argument("--work", type=Path, required=True, help="scratch directory for the engine table")
    ap.add_argument("--limit-days", type=int, default=None, help="engine timing probe")
    args = ap.parse_args(argv)
    below_normal_priority()
    stages = {"engine": cmd_engine, "dev": cmd_dev, "held": cmd_held, "curve": cmd_curve}
    return stages[args.stage](args)


if __name__ == "__main__":
    raise SystemExit(main())
