"""Historical baseline of served v5.2 and best-existing v7.1 vs the ESPN close (quick-261127-3kq Task 1).

Prior seasons only (operator hard rule 2026-11-27): see ``ncaaf_common_261127.PRIOR_SEASON_RULE``. Every input is a
guard-filtered copy under ``data/research/ncaaf_lab_261127/inputs/``; target-game outcomes come only from
``join_outcomes`` and only in ``report``, which refuses to run unless the pinned rule is committed and unmodified.
Task 1 scores the train and validation windows only; the holdout is never scored here.

Subcommands (repo root, OPENBLAS_NUM_THREADS=1):
  copies      write the guarded input copies and their audits
  v5          served v5 arithmetic on sentinel-margin row copies + a second engine call at the ESPN close
  export      outcome-free baseline_predictions.parquet + baseline_manifest.json
  rule        write rule_baseline_261127.json and its .sha256 (stamped into the manifest)
  verify-pin  recompute the canonical rule sha256 and compare to the stamp and the manifest
  report      reproduction checks, then train/validation scores -> baseline_card.{json,md}
Prices are percent or cents only.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))

import ncaaf_common_261127 as nc

LAB = nc.LAB_DIR
INPUTS = nc.INPUTS_DIR
DATA = LAB / "baseline"
V5_CACHE = DATA / "v5_cache"
PARQUET = DATA / "baseline_predictions.parquet"
COPIES_AUDIT = DATA / "copies_audit.json"
OUT = REPO / "outputs" / "ncaaf" / "baseline_261127"
MANIFEST = OUT / "baseline_manifest.json"
CARD_JSON = OUT / "baseline_card.json"
CARD_MD = OUT / "baseline_card.md"
RULE_PATH = HERE / "rule_baseline_261127.json"
RULE_SHA_PATH = HERE / "rule_baseline_261127.sha256"
V71_SPEC = REPO / "outputs" / "ncaaf" / "cfb_v71_spec.json"
V52_ARTIFACT = REPO / "config" / "models" / "cfb-structural-v5.2.json"
V71_COMBO = "cfbd_portal_m0.5_hl45"

RES = REPO / "data" / "research"
SOURCES: dict[str, dict[str, Any]] = {
    # name -> source, season key, kickoff key, event key, crosswalk ("v5" | "v5+snapshot" | None)
    "v5_replay_rows": {
        "src": RES / "ncaaf_v7_work" / "v5_replay_rows.jsonl",
        "season": "season",
        "kick": "start_utc",
    },
    "history_snapshot": {
        "src": RES / "ncaaf_v6" / "history_snapshot.jsonl",
        "season": None,
        "kick": "start_utc",
    },
    "team_game_pbp": {
        "src": RES / "ncaaf_v7" / "team_game_pbp.jsonl",
        "season": "season",
        "kick": "kickoff_utc",
    },
    "cfbd_lines": {
        "src": RES / "ncaaf_v7" / "cfbd" / "lines.jsonl",
        "season": "season",
        "kick": "start_utc",
        "event": "cfbd_game_id",
    },
    "cfbd_priors": {
        "src": RES / "ncaaf_v7" / "cfbd" / "team_season_priors.jsonl",
        "season": "season",
        "kick": "observed_at_utc",
        "event": None,
    },
    "espn_lines": {
        "src": RES / "ncaaf_v6" / "espn_lines.jsonl",
        "season": "season_year",
        "kick": None,
        "crosswalk": "v5+snapshot",
    },
    "v71_walk": {
        "src": RES / "ncaaf_v71_work" / f"walk_{V71_COMBO}.jsonl",
        "season": "season",
        "kick": None,
        "crosswalk": "v5",
    },
    "v71_walk_holdout": {
        "src": RES / "ncaaf_v71_work" / f"walk_{V71_COMBO}.holdout.jsonl",
        "season": "season",
        "kick": None,
        "crosswalk": "v5",
    },
}
V5_REPRO = REPO / "outputs" / "ncaaf" / "cfb_v7_v5_repro.json"
CURRENT_SEASON_SOURCES = (
    "v5_replay_rows",
    "v71_walk_holdout",
    "team_game_pbp",
    "history_snapshot",
    "espn_lines",
    "cfbd_lines",
    "cfbd_priors",
)
OUTCOME_COLUMNS = frozenset({"margin", "total", "home_score", "away_score", "points_for", "points_against"})
N_BOOT, BOOT_SEED = 4000, 17
EDGE_THRESHOLDS = (3.0, 7.0)


def copy_path(name: str) -> Path:
    return INPUTS / f"{name}.jsonl"


# ================================================================================================ copies
def cmd_copies(_: argparse.Namespace) -> int:
    t0 = time.time()
    v5_index = nc.kickoff_index(SOURCES["v5_replay_rows"]["src"], "season", "start_utc")
    snap_index = nc.kickoff_index(SOURCES["history_snapshot"]["src"], None, "start_utc")
    both = {**snap_index, **v5_index}  # v5's football season wins where they overlap
    audits: dict[str, Any] = {}
    for name, s in SOURCES.items():
        cw = {"v5": v5_index, "v5+snapshot": both}.get(s.get("crosswalk") or "")
        audits[name] = nc.write_prior_season_copy(
            s["src"],
            copy_path(name),
            s["season"],
            s["kick"],
            event_key=s.get("event", "event_id"),
            crosswalk=cw,
        )
        print(name, {k: audits[name][k] for k in ("rows_read", "rows_kept", "rows_dropped_current_season")})
    repro = json.loads(V5_REPRO.read_text(encoding="utf-8"))["per_event"]
    records = ({"event_id": str(k), **v} for k, v in repro.items())
    audits["v5_repro_per_event"] = nc.write_prior_season_records_copy(
        records,
        f"{V5_REPRO}#per_event",
        nc.file_sha256(V5_REPRO),
        copy_path("v5_repro_per_event"),
        None,
        None,
        crosswalk=v5_index,
    )
    # season-of cross-check where ids overlap: history_snapshot season_of vs the v5 replay season
    mism = sum(1 for e, (s, _) in v5_index.items() if e in snap_index and snap_index[e][0] != s)
    nc.assert_prior_season_audit(nc.prior_season_audit(audits))
    nc.write_json(COPIES_AUDIT, {"files": audits, "season_of_vs_v5_mismatches": mism})
    print(f"copies done in {time.time() - t0:.0f}s; season_of vs v5 mismatches {mism}")
    return 0


def load_copy(name: str) -> list[dict[str, Any]]:
    """Re-read a guarded copy through the guarded loader (a copy holds prior-season rows only)."""
    s = SOURCES.get(name, {"season": None, "kick": None})
    if name.startswith("v71_walk") or name in ("espn_lines", "v5_repro_per_event"):
        idx = nc.kickoff_index(copy_path("v5_replay_rows"), "season", "start_utc")
        if name == "espn_lines":
            idx = {**nc.kickoff_index(copy_path("history_snapshot"), None, "start_utc"), **idx}
        rows, audit = nc.load_prior_season_jsonl(
            copy_path(name), s["season"] if name != "v5_repro_per_event" else None, None, crosswalk=idx
        )
    else:
        rows, audit = nc.load_prior_season_jsonl(
            copy_path(name), s["season"], s["kick"], event_key=s.get("event", "event_id")
        )
    if audit.rows_dropped_current_season or audit.rows_refused_unverifiable:
        raise nc.PriorSeasonGuardError(f"guarded copy {name} holds rows the guard drops")
    return rows


# ================================================================================================ v5 / v5.2
def espn_close() -> dict[str, dict[str, float | None]]:
    out: dict[str, dict[str, float | None]] = {}
    for rec in load_copy("espn_lines"):
        sel = rec.get("selected") or {}
        sp, tt = sel.get("home_spread_line"), sel.get("total_line")
        out[str(rec["event_id"])] = {
            "hsl": None if sp is None else float(sp),
            "total": None if tt is None else float(tt),
        }
    return out


def _v5_worker(args: tuple[int, list[dict[str, Any]], dict[str, dict[str, Any]]]) -> tuple[int, list[dict]]:
    """Served v5 (``cfb_v7_fit.v5_arm`` unchanged) on sentinel-margin row copies, then a second engine call with
    the same SDs and the same per-event seed at the ESPN close lines. Its p_home_win must equal v5_arm's p."""
    season, rows, closes = args
    sys.path.insert(0, str(REPO / "scripts"))
    sys.path.insert(0, str(REPO / "src"))
    import cfb_v7_fit as v7

    from model_prediction.models.cfb_distribution import CFBDistributionType, CFBJointDistributionEngine
    from model_prediction.models.cfb_structural_v4 import (
        CFB_BLOWOUT_MARGIN_SCALE,
        CFB_BLOWOUT_SPREAD_THRESHOLD,
    )
    from model_prediction.models.cfb_structural_v5 import (
        cfb_structural_v5_model,
        load_cfb_structural_v5_artifact,
    )

    sentinel = [{**r, "margin": 1.0} for r in rows]  # v5_arm skips p when margin == 0; never the actual
    base = v7.v5_arm(sentinel, {})
    art = load_cfb_structural_v5_artifact()
    model = cfb_structural_v5_model()
    mc, tc, table = art["margin_calibration"], art["total_calibration"], art["margin_sd_table"]
    k_min, conf_scale = int(art["established_min_sample"]), float(art["conference_margin_scale"])
    eng = CFBJointDistributionEngine(
        distribution_type=CFBDistributionType.NEGATIVE_BINOMIAL, n_simulations=v7.N_SIM, random_seed=42
    )
    out = []
    for r, b in zip(sentinel, base, strict=True):
        mu = mc["intercept"] + mc["slope"] * r["raw_margin"]
        pricing_line = round(-r["raw_margin"] * 2.0) / 2.0
        cal_total = max(24.0, tc["intercept"] + tc["slope"] * r["raw_total"])
        slc = (
            "fbs_vs_fcs" if r["is_fcs"] else ("established" if r["sample_games"] >= k_min else "thin_sample")
        )
        mult = conf_scale if (r["is_conf"] and slc == "established") else 1.0
        if abs(pricing_line) > CFB_BLOWOUT_SPREAD_THRESHOLD:
            mult *= 1.0 + CFB_BLOWOUT_MARGIN_SCALE * min(
                15.0, abs(pricing_line) - CFB_BLOWOUT_SPREAD_THRESHOLD
            )
        sd = round(table[slc] * mult, 3)
        tsd = model.compute_total_sd(projected_total=cal_total, total_line=r["raw_total"])
        rec: dict[str, Any] = {
            "event_id": r["event_id"],
            "v5_mu": b["mu"],
            "v5_tot": b["tot"],
            "v5_p_home_win": b["p"],
            "v5_margin_sd": sd,
            "v5_total_sd": tsd,
        }
        c = closes.get(r["event_id"]) or {}
        if c.get("hsl") is not None or c.get("total") is not None:
            eng.margin_sd = sd
            eng.total_sd = tsd
            eng.rng = np.random.default_rng(int(r["event_id"]) % (2**32))
            pr = eng.compute_market_probabilities(
                mu_home=max(3.0, (cal_total + mu) / 2.0),
                mu_away=max(3.0, (cal_total - mu) / 2.0),
                spread_home_line=c.get("hsl"),
                total_line=c.get("total"),
            )
            if pr.p_home_win != b["p"]:
                raise RuntimeError(
                    f"second engine call diverged on {r['event_id']}: {pr.p_home_win} vs {b['p']}"
                )
            if c.get("hsl") is not None:
                rec.update(
                    v5_p_home_cover=pr.p_home_cover,
                    v5_p_away_cover=pr.p_away_cover,
                    v5_p_push_spread=pr.p_push_spread,
                )
            if c.get("total") is not None:
                rec.update(v5_p_over=pr.p_over, v5_p_under=pr.p_under, v5_p_push_total=pr.p_push_total)
        out.append(rec)
    return season, out


def cmd_v5(args: argparse.Namespace) -> int:
    rows = load_copy("v5_replay_rows")
    seasons = sorted({int(r["season"]) for r in rows})
    if args.seasons:
        seasons = [int(s) for s in args.seasons.split(",")]
    closes = espn_close()
    V5_CACHE.mkdir(parents=True, exist_ok=True)
    todo = []
    for s in seasons:
        if (V5_CACHE / f"season_{s}.jsonl").exists():
            continue
        srows = [{k: v for k, v in r.items() if k != "total"} for r in rows if int(r["season"]) == s]
        n = len(srows)
        for i in range(args.chunks):  # chunked so the pool stays busy; one cache file per season
            todo.append((s * 100 + i, srows[i * n // args.chunks : (i + 1) * n // args.chunks], closes))
    t0 = time.time()
    parts: dict[int, list[dict]] = defaultdict(list)
    done_chunks: dict[int, int] = defaultdict(int)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for key, out in pool.map(_v5_worker, todo):
            s = key // 100
            parts[s].extend(out)
            done_chunks[s] += 1
            if done_chunks[s] == args.chunks:
                parts[s].sort(key=lambda x: x["event_id"])
                nc.write_jsonl(V5_CACHE / f"season_{s}.jsonl", parts[s])
                print(f"season {s}: {len(parts[s])} rows, {time.time() - t0:.0f}s", flush=True)
    return 0


def shrink_over(p_over: float, p_under: float, slope: float) -> float:
    """v5.2 total shrink on the push-excluded over probability: sigmoid(s * logit(q))."""
    q = min(1 - 1e-12, max(1e-12, p_over / (p_over + p_under)))
    z = slope * math.log(q / (1 - q))
    return 1.0 / (1.0 + math.exp(-z))


# ================================================================================================ v7.1
def v71_modules() -> tuple[Any, Any]:
    import cfb_v7_fit as v7
    import cfb_v71_fit as v71

    if v7.project is not v71.project:
        raise RuntimeError("v7.project is not v7.1's project (neutral intercept would be dropped)")
    return v7, v71


def v71_predictions(rows: list[dict[str, Any]], closes: dict[str, dict]) -> dict[str, dict[str, Any]]:
    """v7.1 mu, total, P(home win), P(home cover) and P(over) at the ESPN close (push-excluded) for called rows.

    ``rows`` must carry no margin/total; they are stripped by the caller."""
    v7, _ = v71_modules()
    spec = json.loads(V71_SPEC.read_text(encoding="utf-8"))
    called = [r for r in rows if "no_call" not in r]
    if not called:
        return {}
    pr = v7.v7_probabilities(called, spec["stage2"], spec["margin_pmf"], spec["total_sds"])
    tp = v7.total_pmf(pr["tot"], pr["tsd"])
    out = {}
    for i, r in enumerate(called):
        c = closes.get(r["event_id"]) or {}
        rec: dict[str, Any] = {
            "v71_mu": float(pr["mu"][i]),
            "v71_tot": float(pr["tot"][i]),
            "v71_p_home_win": float(pr["p_home"][i]),
            "v71_margin_sd": float(pr["sd"][i]),
            "v71_total_sd": float(pr["tsd"][i]),
        }
        if c.get("hsl") is not None:
            lm = -c["hsl"]
            up, dn = float(pr["pmf"][i, v7.M_GRID > lm].sum()), float(pr["pmf"][i, v7.M_GRID < lm].sum())
            rec["v71_p_home_cover"] = up / (up + dn)
        if c.get("total") is not None:
            up, dn = float(tp[i, v7.T_GRID > c["total"]].sum()), float(tp[i, v7.T_GRID < c["total"]].sum())
            rec["v71_p_over"] = up / (up + dn)
        out[r["event_id"]] = rec
    return out


# ================================================================================================ export
def cfbd_consensus() -> dict[str, dict[str, Any]]:
    v7, _ = v71_modules()
    v7.CFBD_LINES = copy_path("cfbd_lines")  # reused loader reads the guarded copy only
    lines = v7.load_cfbd_lines()
    ml: dict[str, list[float]] = defaultdict(list)
    for r in load_copy("cfbd_lines"):
        eid, p = r.get("espn_event_id"), r.get("home_ml_novig_prob_close")
        if not eid or p is None or str(r.get("espn_match_status", "")).startswith("NO_CALL"):
            continue
        if r.get("ml_spread_sign_conflict"):
            continue
        ml[str(eid)].append(
            1.0 - float(p) if r.get("espn_match_status") == "MATCHED_HOME_AWAY_SWAPPED" else float(p)
        )
    for eid, v in ml.items():
        lines.setdefault(eid, {})["ml_novig_home"] = statistics.median(v)
    return lines


def walk_hashes() -> dict[str, str]:
    out = {}
    for d in ("ncaaf_v7_work", "ncaaf_v71_work"):
        for p in sorted((RES / d).rglob("*")):
            if p.is_file():
                out[f"{d}/{p.relative_to(RES / d).as_posix()}"] = nc.file_sha256(p)
    return out


def assert_outcome_free(columns: Any) -> None:
    """The export may hold no actual margin, total or score column (predictions are prefixed v5_/v71_/close_)."""
    bad = sorted(c for c in columns if c in OUTCOME_COLUMNS or c.startswith(("actual", "y_")) or "score" in c)
    if bad:
        raise nc.PriorSeasonGuardError(f"outcome column(s) in the export: {bad}")


def build_export(seasons: list[int] | None = None) -> tuple[Any, dict[str, Any]]:
    import pandas as pd

    v5rows = load_copy("v5_replay_rows")
    if seasons:
        v5rows = [r for r in v5rows if int(r["season"]) in seasons]
    closes = espn_close()
    snap = {str(r["event_id"]): r for r in load_copy("history_snapshot")}
    walk = [
        {k: v for k, v in r.items() if k not in OUTCOME_COLUMNS}  # actuals dropped at load
        for name in ("v71_walk", "v71_walk_holdout")
        for r in load_copy(name)
    ]
    wby = {r["event_id"]: r for r in walk}
    v71 = v71_predictions(walk, closes)
    cons = cfbd_consensus()
    v52 = json.loads(V52_ARTIFACT.read_text(encoding="utf-8"))
    slope = float(v52["total_probability_logit_slope"])
    v5: dict[str, dict] = {}
    for p in sorted(V5_CACHE.glob("season_*.jsonl")):
        for x in p.read_text(encoding="utf-8").splitlines():
            if x.strip():
                rec = json.loads(x)
                v5[rec["event_id"]] = rec
    recs = []
    for r in v5rows:
        eid = str(r["event_id"])
        w = wby.get(eid) or {}
        c = closes.get(eid) or {}
        cb = cons.get(eid) or {}
        rec: dict[str, Any] = {
            "event_id": eid,
            "season": int(r["season"]),
            "week": int(r["week"]),
            "date": r["date"],
            "start_utc": r["start_utc"],
            "eastern_date": nc.eastern_date(r["start_utc"]),
            "neutral": bool(r["neutral"]),
            "is_fcs": bool(r["is_fcs"]),
            "is_conf": bool(r["is_conf"]),
            "game_class": (snap.get(eid) or {}).get("game_class"),
            "home_id": w.get("home_id") or (snap.get(eid) or {}).get("home_id"),
            "away_id": w.get("away_id") or (snap.get(eid) or {}).get("away_id"),
            "v71_in_walk": bool(w),
            "v71_no_call": w.get("no_call") if w else "NOT_IN_WALK",
            "v71_home_games": w.get("home_games"),
            "v71_away_games": w.get("away_games"),
            "close_home_spread": c.get("hsl"),
            "close_home_margin": None if c.get("hsl") is None else -c["hsl"],
            "close_total": c.get("total"),
            "cfbd_close_margin": cb.get("margin"),
            "cfbd_close_total": cb.get("total"),
            "cfbd_open_margin": cb.get("open_margin"),
            "cfbd_open_total": cb.get("open_total"),
            "cfbd_n_books": cb.get("n_books"),
            "cfbd_ml_novig_home": cb.get("ml_novig_home"),
        }
        rec.update(v71.get(eid, {}))
        x = v5.get(eid)
        if x is not None:
            rec.update({k: v for k, v in x.items() if k != "event_id"})
            if x.get("v5_p_over") is not None:
                rec["v52_p_over"] = shrink_over(x["v5_p_over"], x["v5_p_under"], slope)
                rec["v5_p_over_cond"] = x["v5_p_over"] / (x["v5_p_over"] + x["v5_p_under"])
            if x.get("v5_p_home_cover") is not None:
                rec["v5_p_home_cover_cond"] = x["v5_p_home_cover"] / (
                    x["v5_p_home_cover"] + x["v5_p_away_cover"]
                )
        recs.append(rec)
    df = pd.DataFrame.from_records(recs)
    assert_outcome_free(df.columns)
    info = {"v5_rows_with_engine": int(sum(1 for r in recs if "v5_mu" in r)), "v52_total_logit_slope": slope}
    return df, info


def cmd_export(args: argparse.Namespace) -> int:
    t0 = time.time()
    before = walk_hashes()
    seasons = [int(s) for s in args.seasons.split(",")] if args.seasons else None
    df, info = build_export(seasons)
    DATA.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PARQUET, index=False)
    after = walk_hashes()
    copies = json.loads(COPIES_AUDIT.read_text(encoding="utf-8"))
    files = {k: {kk: vv for kk, vv in v.items() if kk != "copy_path"} for k, v in copies["files"].items()}
    bounds = nc.split_boundaries(sorted(df["eastern_date"].tolist())) if not seasons else None
    if bounds:
        df["window"] = [nc.window_of(d, bounds) for d in df["eastern_date"]]
    per_season = {}
    for s, g in df.groupby("season"):
        blk: dict[str, Any] = {"rows": len(g), "v71_called": int(g["v71_mu"].notna().sum())}
        if bounds:
            blk["by_window"] = {str(w): int(n) for w, n in g["window"].value_counts().items()}
        per_season[str(s)] = blk
    manifest = {
        "id": "ncaaf-baseline-export-261127",
        "as_of_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "head": _git("rev-parse", "HEAD"),
        "seasons_filter": seasons,
        "parquet": str(PARQUET.relative_to(REPO).as_posix()),
        "parquet_sha256": nc.file_sha256(PARQUET),
        "rows": len(df),
        "columns": sorted(df.columns),
        "outcome_columns_present": sorted(OUTCOME_COLUMNS & set(df.columns)),
        "rows_per_season": per_season,
        "split_boundaries": bounds,
        "rows_per_window": None
        if not bounds
        else {str(k): int(v) for k, v in df["window"].value_counts().items()},
        "v71_no_call_counts": {
            str(k): int(v) for k, v in df["v71_no_call"].fillna("CALLED").value_counts().items()
        },
        "lined": {
            "espn_spread": int(df["close_home_spread"].notna().sum()),
            "espn_total": int(df["close_total"].notna().sum()),
            "cfbd_open_margin": int(df["cfbd_open_margin"].notna().sum()),
            "cfbd_ml_novig": int(df["cfbd_ml_novig_home"].notna().sum()),
        },
        "v5_engine": info,
        "code_sha256": {
            p.name: nc.file_sha256(p)
            for p in (Path(__file__), HERE / "inventory.py", HERE.parent / "ncaaf_common_261127.py")
            if p.exists()
        },
        "inputs": {
            k: {"source_sha256": v["source_sha256"], "copy_sha256": v["copy_sha256"]}
            for k, v in files.items()
        },
        "v71_spec_sha256": nc.file_sha256(V71_SPEC),
        "v52_artifact_sha256": nc.file_sha256(V52_ARTIFACT),
        "walk_cache_hashes": {"before": before, "after": after, "unchanged": before == after},
        "season_of_vs_v5_mismatches": copies.get("season_of_vs_v5_mismatches"),
        "prior_season_audit": nc.prior_season_audit(files),
        "rule_sha256": None,
        "note": "outcome-free: no actual margin, total or score column; v5 p uses sentinel margin 1 (v5_arm skips "
        "p when the actual margin is 0; the sentinel never reads it)",
    }
    nc.write_result_json(MANIFEST, manifest)
    print(json.dumps({k: manifest[k] for k in ("rows", "rows_per_window", "lined", "v5_engine")}, indent=1))
    print(f"export done in {time.time() - t0:.0f}s")
    return 0


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=REPO, capture_output=True, text=True, check=False
    ).stdout.strip()


# ================================================================================================ rule
def build_rule(manifest: dict[str, Any]) -> dict[str, Any]:
    vp = nc.verdict_price()
    b = manifest["split_boundaries"]
    return {
        "id": "ncaaf-baseline-rule-1",
        "plan": "quick-261127-3kq Task 1",
        "prior_season_rule": nc.PRIOR_SEASON_RULE,
        "cohort": {
            "definition": "v5 replay rows 2016-2025 (every completed FBS-involved game, guarded copy) intersected "
            "with v7.1 calls (walk cfbd_portal_m0.5_hl45); v7.1 no-calls are counted and never scored",
            "rows": manifest["rows"],
            "v71_no_call_counts": manifest["v71_no_call_counts"],
            "parquet_sha256": manifest["parquet_sha256"],
        },
        "split": {
            **b,
            "helper": "validation.chronological_split(train_end_date, validation_end_date) semantics",
        },
        "windows_scored_by_task1": ["train", "validation"],
        "holdout": "never scored in Task 1; the holdout baseline appears only inside the Task 2 and Task 3 "
        "one-shot reads",
        "arms": {
            "v71": "cfb-structural-v7.1 (outputs/ncaaf/cfb_v71_spec.json selected stage-2, calibration, keyed margin "
            "pmf, total bucket SDs) on the guarded walk copy; best existing implementation; verdict comparator",
            "v52": "cfb-structural-v5.2 served (v5 arithmetic via cfb_v7_fit.v5_arm on sentinel-margin copies; "
            "cover/over at the close from a second engine call, same SDs and seed; total probability "
            "logit-shrunk with total_probability_logit_slope); descriptive",
            "close": "ESPN close (espn-lines-rule-1 selected home_spread_line, total_line)",
            "cfbd_open": "CFBD multi-book median opener (2021 on), MAE reference only",
            "cfbd_ml_novig": "CFBD median no-vig moneyline close, ML reference only",
        },
        "metrics": [
            "margin MAE, RMSE, bias (actual - model); total MAE and bias",
            "cover Brier and log loss at the ESPN close (push excluded); over Brier; ML Brier and log loss",
            (
                "corr(model - close, actual - close); orthogonalised slope: OLS of (actual - close) on "
                "[1, close, model - close], coefficient on model - close; spreads and totals"
            ),
            (
                "side record at |model - close| >= 3 and >= 7 (pushes excluded), fee-netted ROI at each grid price, "
                "gross ROI at each grid price, maker reference at fair - 1 cent with zero fee"
            ),
            "MAE vs the CFBD opener, 2021 on",
            "per-season and per-window splits",
        ],
        "price_grid_premium_cents": [round(100 * p) for p in nc.PRICE_GRID],
        "verdict_price": {
            "fair_cents": 50,
            "premium_cents": 1,
            "price_cents": round(100 * vp["price"], 3),
            "fee_cents": round(100 * vp["fee"], 4),
            "all_in_cents": round(100 * vp["all_in"], 4),
            "break_even_pct": round(100 * vp["all_in"], 3),
            "fee_formula": "0.07 x p x (1 - p) (portfolio/auto_buyer_ledger.taker_fee_per_share)",
        },
        "maker_reference": "fill at fair - 1 cent, zero fee, fill not assured",
        "bootstrap": {"clustering": "eastern date", "resamples": N_BOOT, "seed": BOOT_SEED},
        "reproduction_anchors": {
            "v71_train_scores": {
                "source": "outputs/ncaaf/cfb_v71_spec.json train_scores",
                "window": "walk window == train (date <= 2022-11-11)",
                "n": 5578,
                "margin_mae": 13.0741,
                "total_mae": 13.341,
                "ml_brier": 0.16665,
                "ml_log_loss": 0.49792,
                "tolerance": "abs 1e-4 (MAE), 1e-5 (Brier, log loss), n exact",
                "on_fail": "REPRODUCTION_FAILED, stop",
            },
            "v5_per_event": {
                "source": "outputs/ncaaf/cfb_v7_v5_repro.json per_event (guarded copy; 2026 events dropped)",
                "check": "mu and tot within 1e-6; p exact (same seed per event, N_SIM 200000); outcome-free",
                "on_fail": "OK_V5_UNVERIFIED (v5.2 numbers flagged unverified; descriptive only)",
            },
            "forbidden": "published holdout anchors n 1,948 / 1,949 include 2026 rows and are not used",
        },
        "edge_thresholds_points": list(EDGE_THRESHOLDS),
        "verdict_tests": {"K": 0, "statement": "descriptive baseline: this rule has no verdict tests"},
        "caveats": [
            "CFBD values are current-revised (as_published_verified false)",
            "ESPN lines are closes with no timestamp; 2024 on is a single book",
            "every lined window 2016-2025 has been read before (v5 recheck, v6, v6.1, v6.2, v7, v7.1)",
            (
                "v7.1 stage-2 was fit on <= 2022-11-11 and selected on 2022-11-12..2024-11-14: in-sample on part of "
                "the new validation window"
            ),
        ],
    }


def chronological_split_check(bounds: dict[str, Any]) -> dict[str, Any]:
    """Reuse validation.chronological_split's complete-date semantics on the export's Eastern dates (no outcome)."""
    import pandas as pd

    from model_prediction.validation import chronological_split

    class _Row:
        def __init__(self, d: str) -> None:
            self.date = d

    dates = pd.read_parquet(PARQUET, columns=["eastern_date"])["eastern_date"].tolist()
    tr, va, ho, _ = chronological_split(
        [_Row(d) for d in dates],
        train_end_date=bounds["train_end_date"],
        validation_end_date=bounds["validation_end_date"],
    )
    counts = {"train": len(tr), "validation": len(va), "holdout": len(ho)}
    same = counts == {
        "train": bounds["n_train"],
        "validation": bounds["n_validation"],
        "holdout": bounds["n_holdout"],
    }
    if not same:
        raise SystemExit(f"chronological_split disagrees with split_boundaries: {counts}")
    return {**counts, "agrees_with_split_boundaries": same}


def cmd_rule(_: argparse.Namespace) -> int:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if manifest.get("seasons_filter"):
        raise SystemExit("manifest is a tracer export; run the full export first")
    rule = build_rule(manifest)
    rule["split"]["chronological_split_check"] = chronological_split_check(rule["split"])
    sha = nc.canonical_sha256(rule)
    RULE_PATH.write_text(json.dumps(rule, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    RULE_SHA_PATH.write_text(f"{sha}  rule_baseline_261127.json\n", encoding="utf-8", newline="\n")
    manifest["rule_sha256"] = sha
    nc.write_result_json(MANIFEST, manifest)
    print(sha)
    return 0


def rule_sha_ok() -> tuple[bool, str, str, str | None]:
    rule = json.loads(RULE_PATH.read_text(encoding="utf-8"))
    sha = nc.canonical_sha256(rule)
    stamp = RULE_SHA_PATH.read_text(encoding="utf-8").split()[0]
    man = json.loads(MANIFEST.read_text(encoding="utf-8")).get("rule_sha256")
    return sha == stamp == man, sha, stamp, man


def cmd_verify_pin(_: argparse.Namespace) -> int:
    ok, sha, stamp, man = rule_sha_ok()
    print(json.dumps({"ok": ok, "recomputed": sha, "stamp": stamp, "manifest": man}))
    return 0 if ok else 2


def pin_guard() -> str:
    ok, sha, _, _ = rule_sha_ok()
    if not ok:
        raise SystemExit(2)
    rel = RULE_PATH.relative_to(REPO).as_posix()
    commit = _git("log", "-1", "--format=%H", "--", rel)
    anc = subprocess.run(["git", "merge-base", "--is-ancestor", commit, "HEAD"], cwd=REPO, check=False)
    dirty = _git("status", "--porcelain", "--", rel, RULE_SHA_PATH.relative_to(REPO).as_posix())
    if not commit or anc.returncode != 0 or dirty:
        print("rule not committed, not an ancestor of HEAD, or modified", file=sys.stderr)
        raise SystemExit(2)
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if nc.file_sha256(PARQUET) != man["parquet_sha256"]:
        print("baseline parquet differs from the manifest", file=sys.stderr)
        raise SystemExit(2)
    return sha


# ================================================================================================ scoring (pure)
def _cluster(dates: np.ndarray) -> tuple[np.ndarray, int]:
    _, inv = np.unique(dates, return_inverse=True)
    return inv, int(inv.max()) + 1


def boot_weights(
    dates: np.ndarray, n_boot: int = N_BOOT, seed: int = BOOT_SEED
) -> tuple[np.ndarray, np.ndarray]:
    """(per-row cluster index, resample count matrix B x D) for a date-clustered bootstrap."""
    inv, d = _cluster(dates)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, d, size=(n_boot, d))
    w = np.zeros((n_boot, d))
    np.add.at(w, (np.repeat(np.arange(n_boot), d), draws.ravel()), 1.0)
    return inv, w


def _per_date(inv: np.ndarray, d: int, values: np.ndarray) -> np.ndarray:
    return np.bincount(inv, weights=values, minlength=d)


def ci_mean(
    dates: np.ndarray, values: np.ndarray, weights: tuple[np.ndarray, np.ndarray] | None = None
) -> list[float]:
    inv, w = weights if weights is not None else boot_weights(dates)
    d = w.shape[1]
    s = w @ _per_date(inv, d, values)
    n = w @ _per_date(inv, d, np.ones_like(values))
    est = s / np.maximum(n, 1)
    return [float(np.quantile(est, 0.025)), float(np.quantile(est, 0.975))]


def ortho_slope(y: np.ndarray, close: np.ndarray, model: np.ndarray, dates: np.ndarray) -> dict[str, Any]:
    """OLS of (actual - close) on [1, close, model - close]; slope on model - close with a clustered CI."""
    x = np.column_stack([np.ones_like(close), close, model - close])
    r = y - close
    beta = np.linalg.lstsq(x, r, rcond=None)[0]
    inv, w = boot_weights(dates)
    d = w.shape[1]
    xtx = np.zeros((d, 3, 3))
    xty = np.zeros((d, 3))
    np.add.at(xtx, inv, x[:, :, None] * x[:, None, :])
    np.add.at(xty, inv, x * r[:, None])
    bx = np.einsum("bd,dij->bij", w, xtx)
    by = np.einsum("bd,di->bi", w, xty)
    slopes = np.linalg.solve(bx + 1e-9 * np.eye(3), by[:, :, None])[:, 2, 0]
    dm, dr = model - close, r
    corr = float(np.corrcoef(dm, dr)[0, 1]) if len(y) > 2 and dm.std() > 0 else None
    return {
        "n": len(y),
        "slope": float(beta[2]),
        "slope_ci95": [float(np.quantile(slopes, 0.025)), float(np.quantile(slopes, 0.975))],
        "corr_model_minus_close_vs_actual_minus_close": corr,
    }


def side_record(
    y: np.ndarray, close: np.ndarray, model: np.ndarray, dates: np.ndarray, threshold: float
) -> dict[str, Any]:
    """Bet the side the model favours vs the close when |model - close| >= threshold; pushes excluded."""
    edge = model - close
    pick = np.abs(edge) >= threshold
    res = y - close
    graded = pick & (res != 0)
    won = np.where(edge > 0, res > 0, res < 0)[graded]
    dts = dates[graded]
    n = int(graded.sum())
    out: dict[str, Any] = {"threshold": threshold, "n": n, "pushes": int((pick & (res == 0)).sum())}
    if n == 0:
        return out
    wins = int(won.sum())
    out.update(wins=wins, losses=n - wins, hit_rate_pct=round(100 * wins / n, 2))
    grid = {}
    for prem in nc.PRICE_GRID:
        price = 0.5 + prem
        grid[f"{round(100 * price)}c"] = {
            "all_in_cents": round(100 * (price + nc.taker_fee(price)), 3),
            "roi_net_pct": round(100 * nc.roi_at(list(won), price), 2),
            "roi_gross_pct": round(100 * nc.roi_at(list(won), price, fee=False), 2),
        }
    out["by_price"] = grid
    maker = 0.5 - nc.MAKER_DISCOUNT
    out["maker_reference_49c_roi_pct"] = round(100 * nc.roi_at(list(won), maker, fee=False), 2)
    vp = nc.verdict_price()
    ret = np.where(won, 1.0 / vp["all_in"], 0.0) - 1.0
    lo, hi = ci_mean(dts, ret)
    out["verdict_roi_net_pct"] = round(100 * float(ret.mean()), 2)
    out["verdict_roi_net_ci95_pct"] = [round(100 * lo, 2), round(100 * hi, 2)]
    out["break_even_pct"] = round(100 * vp["all_in"], 3)
    return out


def _brier_ll(p: np.ndarray, y: np.ndarray) -> dict[str, float]:
    q = np.clip(p, 1e-9, 1 - 1e-9)
    return {
        "n": len(p),
        "brier": round(float(((q - y) ** 2).mean()), 5),
        "log_loss": round(float(-(y * np.log(q) + (1 - y) * np.log(1 - q)).mean()), 5),
    }


def score_rows(df: Any, outcomes: dict[str, dict[str, float]]) -> dict[str, Any]:
    """Train/validation metrics for v7.1 and v5.2 on identical rows (v7.1-called, v5 engine present)."""
    import pandas as pd

    d = df[df["v71_mu"].notna() & df["v5_mu"].notna()].copy()
    d["y_m"] = [outcomes[e]["margin"] for e in d["event_id"]]
    d["y_t"] = [outcomes[e]["total"] for e in d["event_id"]]
    dates = d["eastern_date"].to_numpy()
    w = boot_weights(dates)
    out: dict[str, Any] = {"n": len(d), "arms": {}}
    for arm, mu, tot in (("v71", "v71_mu", "v71_tot"), ("v52", "v5_mu", "v5_tot")):
        em = d["y_m"].to_numpy() - d[mu].to_numpy()
        et = d["y_t"].to_numpy() - d[tot].to_numpy()
        out["arms"][arm] = {
            "margin_mae": round(float(np.abs(em).mean()), 4),
            "margin_rmse": round(float(np.sqrt((em**2).mean())), 4),
            "margin_bias": round(float(em.mean()), 4),
            "total_mae": round(float(np.abs(et).mean()), 4),
            "total_bias": round(float(et.mean()), 4),
        }
    dm = np.abs(d["y_m"] - d["v5_mu"]).to_numpy() - np.abs(d["y_m"] - d["v71_mu"]).to_numpy()
    dt = np.abs(d["y_t"] - d["v5_tot"]).to_numpy() - np.abs(d["y_t"] - d["v71_tot"]).to_numpy()
    out["v52_minus_v71"] = {
        "margin_mae": round(float(dm.mean()), 4),
        "margin_mae_ci95": [round(x, 4) for x in ci_mean(dates, dm, w)],
        "total_mae": round(float(dt.mean()), 4),
        "total_mae_ci95": [round(x, 4) for x in ci_mean(dates, dt, w)],
    }
    win = (d["y_m"] > 0).astype(float).to_numpy()
    ml = {
        "v71": _brier_ll(d["v71_p_home_win"].to_numpy(), win),
        "v52": _brier_ll(d["v5_p_home_win"].to_numpy(), win),
    }
    mlc = d[d["cfbd_ml_novig_home"].notna()]
    if len(mlc):
        w2 = (mlc["y_m"] > 0).astype(float).to_numpy()
        ml["on_cfbd_ml_rows"] = {
            "n": len(mlc),
            "v71": _brier_ll(mlc["v71_p_home_win"].to_numpy(), w2),
            "v52": _brier_ll(mlc["v5_p_home_win"].to_numpy(), w2),
            "cfbd_novig_close": _brier_ll(mlc["cfbd_ml_novig_home"].to_numpy(), w2),
        }
    out["moneyline"] = ml
    market: dict[str, Any] = {}
    for mk, yk, ck, arms in (
        (
            "spread",
            "y_m",
            "close_home_margin",
            (("v71", "v71_mu", "v71_p_home_cover"), ("v52", "v5_mu", "v5_p_home_cover_cond")),
        ),
        ("total", "y_t", "close_total", (("v71", "v71_tot", "v71_p_over"), ("v52", "v5_tot", "v52_p_over"))),
    ):
        g = d[d[ck].notna()]
        y, c, gd = g[yk].to_numpy(), g[ck].to_numpy(), g["eastern_date"].to_numpy()
        blk: dict[str, Any] = {
            "n_lined": len(g),
            "close_mae": round(float(np.abs(y - c).mean()), 4),
            "close_bias": round(float((y - c).mean()), 4),
        }
        nonpush = y != c
        for arm, mcol, pcol in arms:
            m = g[mcol].to_numpy()
            a: dict[str, Any] = {
                "mae": round(float(np.abs(y - m).mean()), 4),
                "mae_minus_close": round(float(np.abs(y - m).mean() - np.abs(y - c).mean()), 4),
                "mae_minus_close_ci95": [round(x, 4) for x in ci_mean(gd, np.abs(y - m) - np.abs(y - c))],
                "ortho": ortho_slope(y, c, m, gd),
                "sides": [side_record(y, c, m, gd, t) for t in EDGE_THRESHOLDS],
            }
            if pcol in g:
                p = g[pcol].to_numpy()
                ok = nonpush & ~np.isnan(p.astype(float))
                a["prob_at_close"] = _brier_ll(p[ok].astype(float), (y[ok] > c[ok]).astype(float))
            blk[arm] = a
        if mk == "spread":
            o = g[g["cfbd_open_margin"].notna() & (g["season"] >= 2021)]
            oc = "cfbd_open_margin"
        else:
            o = g[g["cfbd_open_total"].notna() & (g["season"] >= 2021)]
            oc = "cfbd_open_total"
        if len(o):
            yo = o[yk].to_numpy()
            blk["vs_cfbd_opener_2021_on"] = {
                "n": len(o),
                "opener_mae": round(float(np.abs(yo - o[oc].to_numpy()).mean()), 4),
                "close_mae": round(float(np.abs(yo - o[ck].to_numpy()).mean()), 4),
                "v71_mae": round(float(np.abs(yo - o[arms[0][1]].to_numpy()).mean()), 4),
                "v52_mae": round(float(np.abs(yo - o[arms[1][1]].to_numpy()).mean()), 4),
            }
        market[mk] = blk
    out["market"] = market
    _ = pd
    return out


def per_season_table(df: Any, outcomes: dict[str, dict[str, float]]) -> list[dict[str, Any]]:
    d = df[df["v71_mu"].notna() & df["v5_mu"].notna()]
    rows = []
    for (s, win), g in d.groupby(["season", "window"]):
        ym = np.array([outcomes[e]["margin"] for e in g["event_id"]])
        yt = np.array([outcomes[e]["total"] for e in g["event_id"]])
        lined = g["close_home_margin"].notna().to_numpy()
        lt = g["close_total"].notna().to_numpy()
        rows.append(
            {
                "season": int(s),
                "window": str(win),
                "n": len(g),
                "v71_margin_mae": round(float(np.abs(ym - g["v71_mu"]).mean()), 3),
                "v52_margin_mae": round(float(np.abs(ym - g["v5_mu"]).mean()), 3),
                "close_margin_mae": round(float(np.abs(ym[lined] - g["close_home_margin"][lined]).mean()), 3)
                if lined.any()
                else None,
                "v71_margin_mae_lined": round(float(np.abs(ym[lined] - g["v71_mu"][lined]).mean()), 3)
                if lined.any()
                else None,
                "v71_total_mae": round(float(np.abs(yt - g["v71_tot"]).mean()), 3),
                "v52_total_mae": round(float(np.abs(yt - g["v5_tot"]).mean()), 3),
                "close_total_mae": round(float(np.abs(yt[lt] - g["close_total"][lt]).mean()), 3)
                if lt.any()
                else None,
                "n_lined_spread": int(lined.sum()),
            }
        )
    return rows


# ================================================================================================ reproduction
def v5_repro_check(df: Any) -> dict[str, Any]:
    """Outcome-free: exported v5 mu/tot/p vs cfb_v7_v5_repro per_event on prior-season events (guarded copy)."""
    ref = {r["event_id"]: r for r in load_copy("v5_repro_per_event")}
    by = df.set_index("event_id")
    n = mism = missing = 0
    worst = {"mu": 0.0, "tot": 0.0}
    p_mism = 0
    for eid, r in ref.items():
        if eid not in by.index or not np.isfinite(by.at[eid, "v5_mu"]):
            missing += 1
            continue
        n += 1
        dmu, dtot = abs(by.at[eid, "v5_mu"] - r["mu"]), abs(by.at[eid, "v5_tot"] - r["tot"])
        worst["mu"], worst["tot"] = max(worst["mu"], dmu), max(worst["tot"], dtot)
        if dmu > 1e-6 or dtot > 1e-6:
            mism += 1
        if r.get("p") is not None and by.at[eid, "v5_p_home_win"] != r["p"]:
            p_mism += 1
    passed = n > 0 and mism == 0 and p_mism == 0 and missing == 0
    return {
        "n_checked": n,
        "missing": missing,
        "mu_tot_mismatches": mism,
        "p_mismatches": p_mism,
        "worst_abs_diff": worst,
        "passed": passed,
    }


def v71_repro_check() -> tuple[dict[str, Any], dict[str, Any]]:
    """v7.1 train_scores on its own window (walk window == train, <= 2022-11-11) through join_outcomes."""
    v7, _ = v71_modules()
    spec = json.loads(V71_SPEC.read_text(encoding="utf-8"))
    rows = [
        {k: v for k, v in r.items() if k not in OUTCOME_COLUMNS}
        for r in load_copy("v71_walk")
        if r["window"] == "train" and "no_call" not in r
    ]
    outcomes, audit = nc.join_outcomes([r["event_id"] for r in rows])
    for r in rows:
        r.update(outcomes[r["event_id"]])
    got = v7.score_v7(rows, spec["stage2"], spec["margin_pmf"], spec["total_sds"])
    want = spec["train_scores"]
    tol = {
        "margin_mae": 1e-4,
        "total_mae": 1e-4,
        "ml_brier": 1e-5,
        "ml_log_loss": 1e-5,
        "margin_log_score": 1e-4,
    }
    diffs = {k: abs(got[k] - want[k]) for k in tol}
    passed = got["n"] == want["n"] and all(diffs[k] <= tol[k] for k in tol)
    return {"got": got, "want": want, "abs_diff": diffs, "passed": passed}, audit


def merge_join_audits(*audits: dict[str, Any]) -> dict[str, Any]:
    a = [x for x in audits if x]
    return {
        "source": a[0]["source"],
        "source_sha256": a[0]["source_sha256"],
        "n_joined": sum(x["n_joined"] for x in a),
        "max_season": max(x["max_season"] for x in a),
        "max_kickoff_utc": max(x["max_kickoff_utc"] for x in a),
        "n_current_season": sum(x["n_current_season"] for x in a),
    }


# ================================================================================================ report
def _f(x: Any, nd: int = 2) -> str:
    return "n/a" if x is None else f"{x:.{nd}f}"


def render_card(card: dict[str, Any]) -> str:
    lines = [
        "# NCAAF historical baseline: served v5.2 and best-existing v7.1 vs the ESPN close",
        "",
        (
            f"Rule `ncaaf-baseline-rule-1` sha256 `{card['rule_sha256']}`. Status **{card['status']}**. Prior seasons "
            "only (season <= 2025 and kickoff before 2026-08-01); train and validation windows only; no verdict tests "
            "(K = 0, descriptive). Prices in cents; the verdict price is 51 cents plus a 1.75-cent taker fee, 52.75 "
            "cents all-in (break-even 52.75%)."
        ),
        "",
    ]
    if card["status"] == "REPRODUCTION_FAILED":
        lines += [
            "The v7.1 reproduction check failed; nothing was scored.",
            "",
            "```",
            json.dumps(card["reproduction"], indent=1),
            "```",
        ]
        return "\n".join(lines) + "\n"
    lines += ["## Baseline in one paragraph", "", card["paragraph"], ""]
    for win in card["windows_scored"]:
        s = card["scores"][win]
        lines += [f"## {win.capitalize()} window ({s['n']} games scored by both arms)", ""]
        lines += ["| Metric | v7.1 | v5.2 |", "|---|---|---|"]
        for k in ("margin_mae", "margin_rmse", "margin_bias", "total_mae", "total_bias"):
            lines.append(f"| {k} | {s['arms']['v71'][k]} | {s['arms']['v52'][k]} |")
        ml = s["moneyline"]
        lines.append(f"| ML Brier | {ml['v71']['brier']} | {ml['v52']['brier']} |")
        lines.append(f"| ML log loss | {ml['v71']['log_loss']} | {ml['v52']['log_loss']} |")
        dd = s["v52_minus_v71"]
        lines += [
            "",
            (
                f"v5.2 minus v7.1 (positive = v7.1 better): margin MAE {dd['margin_mae']} {dd['margin_mae_ci95']}, "
                f"total MAE {dd['total_mae']} {dd['total_mae_ci95']}."
            ),
            "",
        ]
        for mk in ("spread", "total"):
            m = s["market"][mk]
            lines += [
                f"**{mk.capitalize()} vs the ESPN close** (n lined {m['n_lined']}; close MAE {m['close_mae']})",
                "",
                "| Arm | MAE | MAE minus close [95% CI] | slope on close residual [95% CI] | corr | prob Brier at close |",
                "|---|---|---|---|---|---|",
            ]
            for arm in ("v71", "v52"):
                a = m[arm]
                o = a["ortho"]
                pb = a.get("prob_at_close", {}).get("brier")
                lines.append(
                    f"| {arm} | {a['mae']} | {a['mae_minus_close']} {a['mae_minus_close_ci95']} | "
                    f"{_f(o['slope'], 3)} [{_f(o['slope_ci95'][0], 3)}, {_f(o['slope_ci95'][1], 3)}] | "
                    f"{_f(o['corr_model_minus_close_vs_actual_minus_close'], 3)} | {pb} |"
                )
            lines += [
                "",
                (
                    "| Arm | edge >= | n | hit % | ROI net 50c | ROI net 51c (verdict) [95% CI] | ROI net 52c | "
                    "ROI gross 51c | maker 49c |"
                ),
                "|---|---|---|---|---|---|---|---|---|",
            ]
            for arm in ("v71", "v52"):
                for sd in m[arm]["sides"]:
                    if not sd.get("n"):
                        lines.append(f"| {arm} | {sd['threshold']:g} | 0 | | | | | | |")
                        continue
                    bp = sd["by_price"]
                    lines.append(
                        f"| {arm} | {sd['threshold']:g} pts | {sd['n']} | {sd['hit_rate_pct']} | "
                        f"{bp['50c']['roi_net_pct']}% | {sd['verdict_roi_net_pct']}% {sd['verdict_roi_net_ci95_pct']} | "
                        f"{bp['52c']['roi_net_pct']}% | {bp['51c']['roi_gross_pct']}% | "
                        f"{sd['maker_reference_49c_roi_pct']}% |"
                    )
            op = m.get("vs_cfbd_opener_2021_on")
            if op:
                lines += [
                    "",
                    (
                        f"CFBD opener, 2021 on (n {op['n']}): opener MAE {op['opener_mae']}, close MAE "
                        f"{op['close_mae']}, v7.1 MAE {op['v71_mae']}, v5.2 MAE {op['v52_mae']}."
                    ),
                ]
            lines.append("")
    lines += [
        "## Per season (train and validation rows only)",
        "",
        (
            "| Season | Window | n | v7.1 margin MAE | v5.2 margin MAE | close margin MAE (lined) | v7.1 margin MAE (lined) | "
            "v7.1 total MAE | v5.2 total MAE | close total MAE |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in card["per_season"]:
        lines.append(
            f"| {r['season']} | {r['window']} | {r['n']} | {r['v71_margin_mae']} | {r['v52_margin_mae']} | "
            f"{r['close_margin_mae']} | {r['v71_margin_mae_lined']} | {r['v71_total_mae']} | {r['v52_total_mae']} | "
            f"{r['close_total_mae']} |"
        )
    rp = card["reproduction"]
    lines += [
        "",
        "## Reproduction checks",
        "",
        (
            f"- v7.1 train_scores (n {rp['v71']['got']['n']}): passed {rp['v71']['passed']}; abs diffs "
            f"{ {k: round(v, 6) for k, v in rp['v71']['abs_diff'].items()} }."
        ),
        (
            f"- v5 per-event (outcome-free, {rp['v5']['n_checked']} prior-season events): passed {rp['v5']['passed']}; "
            f"mu/tot mismatches {rp['v5']['mu_tot_mismatches']}, p mismatches {rp['v5']['p_mismatches']}, missing "
            f"{rp['v5']['missing']}."
        ),
        "",
        "## Caveats",
        "",
    ]
    lines += [f"- {c}" for c in card["caveats"]]
    oj = card["prior_season_audit"]["outcome_join"]
    lines += [
        "",
        (
            f"Outcome join audit: n_joined {oj['n_joined']}, max season {oj['max_season']}, max kickoff "
            f"{oj['max_kickoff_utc']}, current-season rows {oj['n_current_season']}."
        ),
        "",
    ]
    text = "\n".join(lines)
    nc.assert_no_american_odds(text)
    return text


def baseline_paragraph(s: dict[str, Any]) -> str:
    sp, tt = s["market"]["spread"], s["market"]["total"]
    v = sp["v71"]
    side = next((x for x in v["sides"] if x["threshold"] == 3.0), {})
    return (
        f"On the validation window, v7.1 trails the ESPN close by {v['mae_minus_close']} margin-MAE points "
        f"{v['mae_minus_close_ci95']} (close {sp['close_mae']}, v7.1 {v['mae']}) and by {tt['v71']['mae_minus_close']} "
        f"total-MAE points {tt['v71']['mae_minus_close_ci95']}. Its slope on the close residual is "
        f"{_f(v['ortho']['slope'], 3)} [{_f(v['ortho']['slope_ci95'][0], 3)}, {_f(v['ortho']['slope_ci95'][1], 3)}] "
        f"for spreads and {_f(tt['v71']['ortho']['slope'], 3)} [{_f(tt['v71']['ortho']['slope_ci95'][0], 3)}, "
        f"{_f(tt['v71']['ortho']['slope_ci95'][1], 3)}] for totals. Betting its side at 3+ points off the close "
        f"({side.get('n', 0)} bets, hit {side.get('hit_rate_pct')}%) returns {side.get('verdict_roi_net_pct')}% "
        f"{side.get('verdict_roi_net_ci95_pct')} fee-netted at 52.75 cents all-in. v5.2 minus v7.1 margin MAE is "
        f"{s['v52_minus_v71']['margin_mae']} {s['v52_minus_v71']['margin_mae_ci95']} (descriptive)."
    )


def cmd_report(_: argparse.Namespace) -> int:
    import pandas as pd

    t0 = time.time()
    sha = pin_guard()
    rule = json.loads(RULE_PATH.read_text(encoding="utf-8"))
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    files = man["prior_season_audit"]["files"]
    df = pd.read_parquet(PARQUET)
    bounds = rule["split"]
    df["window"] = [nc.window_of(d, bounds) for d in df["eastern_date"]]
    v71chk, audit1 = v71_repro_check()
    v5chk = v5_repro_check(df)
    card: dict[str, Any] = {
        "id": "ncaaf-baseline-card-261127",
        "rule_id": rule["id"],
        "rule_sha256": sha,
        "as_of_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "reproduction": {"v71": v71chk, "v5": v5chk},
        "caveats": rule["caveats"],
        "split": bounds,
    }
    if not v71chk["passed"]:
        card.update(
            status="REPRODUCTION_FAILED",
            windows_scored=[],
            prior_season_audit=nc.prior_season_audit(files, audit1),
        )
        nc.write_result_json(CARD_JSON, card)
        CARD_MD.write_text(render_card(card), encoding="utf-8", newline="\n")
        print("REPRODUCTION_FAILED")
        return 0
    status = "OK" if v5chk["passed"] else "OK_V5_UNVERIFIED"
    tv = df[df["window"].isin(["train", "validation"])]
    scored_ids = tv.loc[tv["v71_mu"].notna() & tv["v5_mu"].notna(), "event_id"].tolist()
    outcomes, audit2 = nc.join_outcomes(scored_ids)
    scores = {w: score_rows(tv[tv["window"] == w], outcomes) for w in ("train", "validation")}
    card.update(
        status=status,
        windows_scored=["train", "validation"],
        scores=scores,
        per_season=per_season_table(tv, outcomes),
        paragraph=baseline_paragraph(scores["validation"]),
        v52_flag="unverified (v5 per-event check failed)" if status == "OK_V5_UNVERIFIED" else "verified",
        prior_season_audit=nc.prior_season_audit(files, merge_join_audits(audit1, audit2)),
        seconds=round(time.time() - t0, 1),
    )
    nc.write_result_json(CARD_JSON, card)
    CARD_MD.write_text(render_card(card), encoding="utf-8", newline="\n")
    print(status, card["paragraph"])
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("copies").set_defaults(fn=cmd_copies)
    p = sub.add_parser("v5")
    p.add_argument("--seasons", default="")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--chunks", type=int, default=4)
    p.set_defaults(fn=cmd_v5)
    p = sub.add_parser("export")
    p.add_argument("--seasons", default="")
    p.set_defaults(fn=cmd_export)
    sub.add_parser("rule").set_defaults(fn=cmd_rule)
    sub.add_parser("verify-pin").set_defaults(fn=cmd_verify_pin)
    sub.add_parser("report").set_defaults(fn=cmd_report)
    args = ap.parse_args()
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
