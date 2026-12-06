"""ONE pre-registered ACCURACY comparison on the same settled 2026-27 NCAAB games: served production models
(ncaab-total-v6, ncaab-spread-v7, ncaab-moneyline-v7m, the earliest pre-tip flat ledger row per game) vs ncaab-atlas
as pinned. Accuracy only (CLAUDE.md research objective): no PnL, no bet results, no market-relative framing.

    python fm_compare.py build --allow-2027-history   # outcome-free: atlas on every served row + coverage + MDE
    python fm_compare.py pin                          # addendum + LF content sha (commit before the read)
    python fm_compare.py read --allow-2027-outcomes   # the ONE logged read (also the shuffled-outcome null check)

Cohort = the full-cohort frame ``focus_261127/full/full_frame.parquet`` (outcome-free, content sha pinned), cohorts
total / spread (v7 rows from 2026-11-21) / moneyline, rows mapped to a completed D1-vs-D1 2026-27 game. Scored on
games where BOTH models made a prediction; every skip is counted by model and reason.
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path
from typing import Any

import fm_common as c
import fm_features as ff
import fm_model as fmm
import numpy as np
import pandas as pd

fw = c.fw
for _p in (
    c.RES / "focus_261127",
    c.RES / "daily_261127",
):  # fullcohort.settled_d1_games, core.holm (unchanged)
    if str(_p) not in sys.path:
        sys.path.append(str(_p))
FRAME = c.REPO / "data" / "research" / "ncaab_market" / "focus_261127" / "full" / "full_frame.parquet"
ATLAS = c.DATA / "compare_atlas_frame.parquet"
COVERAGE = c.OUT / "compare_coverage.json"
ADD = c.HERE / "addendum_compare_261128.json"
ADD_STAMP = c.HERE / "addendum_compare_261128.sha256"
ADD_REL = "scripts/ncaab_research/total_261128/addendum_compare_261128.json"
STAMP_REL = "scripts/ncaab_research/total_261128/addendum_compare_261128.sha256"
COV_REL = "outputs/ncaab/total_261128/compare_coverage.json"
READ_LOG = c.OUT / "compare_read_log.jsonl"
RESULT = c.OUT / "compare_result.json"
COHORTS = {"total": "ncaab-total-v6", "spread": "ncaab-spread-v7", "moneyline": "ncaab-moneyline-v7m"}
PRIMARY = {"total": "total MAE (served - atlas)", "spread": "margin MAE (served - atlas)",
           "moneyline": "win log-loss (served - atlas)"}  # fmt: skip
N_MIN_DATES = 10
SHUFFLE_SEEDS = (1, 2, 3, 4, 5)  # join-alignment check (outcomes shuffled within date)
SWAP_SEEDS = tuple(range(1, 21))  # false-positive check (models' predictions swapped at random per game)


def frame_sha(df: pd.DataFrame) -> str:
    h = pd.util.hash_pandas_object(df.reset_index(drop=True), index=True).to_numpy()
    return hashlib.sha256(h.tobytes() + ",".join(df.columns).encode()).hexdigest()


# ============================================================================================ outcome-free build
def atlas_rows(df: pd.DataFrame, opt_in: bool) -> pd.DataFrame:
    """Atlas prediction per served row; ledger orientation; history cut at the row's decision time."""
    rev = df["espn_reversed"].astype("boolean").fillna(False).astype(bool).to_numpy()
    neu = df["espn_neutral"].astype("boolean").fillna(False).astype(bool).to_numpy()
    home = np.where(rev, df["espn_away_team_id"].astype(str), df["espn_home_team_id"].astype(str))
    away = np.where(rev, df["espn_home_team_id"].astype(str), df["espn_away_team_id"].astype(str))
    pts = [{"key": r.pick_id, "decision_utc": r.created_at_utc, "game_day": r.game_day, "home_id": h, "away_id": w,
            "neutral": bool(n)} for r, h, w, n in zip(df.itertuples(), home, away, neu, strict=True)]  # fmt: skip
    spec = fmm.load_spec()
    f = ff.build_points(pts, spec, opt_in, parity=True).set_index("key")
    x = df.drop(columns=[k for k in f.columns if k in df.columns]).join(f, on="pick_id")
    x["L"] = np.where(x["market_type"] == "moneyline", x["L"], x["line_home"]).astype(float)
    pr = fmm.predict_frame(x, spec).add_prefix("atlas_")
    x = pd.concat([x, pr], axis=1)
    bad = rev & ~neu  # ledger home label differs from ESPN's on a home floor: venue unknown -> fail closed
    for k in ("atlas_mean", "atlas_point", "atlas_sd", "atlas_prob"):
        x.loc[bad, k] = np.nan
    x.loc[bad, "atlas_no_call"] = "NO_CALL_REVERSED_HOME_FLOOR"
    x.attrs["parity"] = f.attrs.get("parity_max_abs_diff")
    return x


def prior_mde() -> dict[str, Any]:
    """Outcome-free for 2026-27: daily SD of the per-game primary difference on 2025-26 (served reconstruction vs
    the line, the atlas location), MDE at 80% power for the 2026-27 date counts."""
    import fm_prior as fpr

    p = fpr.prior_frame()
    p = p[p["season"] == 2026]
    out = {}
    for m, (mu, L, act) in {"total": ("served_mu_total", "line_total", "actual_total"),
                            "spread": ("served_mu_margin", "line_spread_home", "actual_margin")}.items():  # fmt: skip
        d = p[np.isfinite(p[mu]) & np.isfinite(p[L])]
        x = np.abs(d[act] - d[mu]) - np.abs(d[act] - d[L])
        per_day = x.groupby(d["date"]).mean()
        out[m] = {
            "daily_sd": float(per_day.std(ddof=1)),
            "games_per_day": float(d.groupby("date").size().mean()),
        }
    return out


def _corr(a: pd.Series, b: pd.Series) -> float | None:
    k = a.notna() & b.notna()
    return float(np.corrcoef(a[k].astype(float), b[k].astype(float))[0, 1]) if k.sum() > 2 else None


def cmd_build(a: argparse.Namespace) -> int:
    import fullcohort as fc

    df = pd.read_parquet(FRAME)
    src_sha = frame_sha(df)
    df = df[df["cohort"].isin(list(COHORTS))].reset_index(drop=True)
    last = df["game_day"].max()
    games = fc.settled_d1_games(last)
    d1 = {e for e, g in games.items() if g["d1"]}
    df["in_cohort"] = df["no_call"].isna() & df["espn_event_id"].astype(str).isin(d1)
    x = atlas_rows(df[df["in_cohort"]].reset_index(drop=True), a.allow_2027_history)
    keep = ["pick_id", "cohort", "market_type", "model_id", "game_day", "espn_event_id", "home_team", "away_team",
            "created_at_utc", "event_start_utc", "line_home", "L", "mu", "scale", "dist", "p_served",
            "atlas_mean", "atlas_point", "atlas_sd", "atlas_prob", "atlas_basis", "atlas_no_call", "history_cut_day",
            "n_min"]  # fmt: skip
    x = x[keep].copy()
    x["served_ok"] = np.where(x["market_type"] == "moneyline", x["p_served"].notna(),
                              x["mu"].notna() & x["scale"].notna() & x["p_served"].notna())  # fmt: skip
    x["atlas_ok"] = x["atlas_prob"].notna() & x["atlas_point"].notna()
    c.DATA.mkdir(parents=True, exist_ok=True)
    x.to_parquet(ATLAS, index=False)
    ml = x[x["market_type"] == "moneyline"]
    cov: dict[str, Any] = {"outcome_free": True, "source_frame_content_sha": src_sha,
                           "atlas_frame_content_sha": frame_sha(pd.read_parquet(ATLAS)), "last_game_day": last,
                           "engine_parity_max_abs_diff": x.attrs.get("parity"),
                           "settled_d1_games_in_window": len(d1), "markets": {},
                           "moneyline_line_orientation_corr_L_vs_served_margin": _corr(ml["L"], ml["mu"]),
        "prior_mde_inputs_2025_26": prior_mde()}  # fmt: skip
    rows_all = df[df["cohort"].isin(list(COHORTS))]
    for m in COHORTS:
        y = x[x["market_type"] == m]
        both = y["served_ok"] & y["atlas_ok"]
        dates = int(y.loc[both, "game_day"].nunique())
        rec = {"served_rows": int((rows_all["cohort"] == m).sum()),
               "unmatched_or_not_settled_d1": int(((rows_all["cohort"] == m) & ~rows_all["in_cohort"]).sum()),
               "in_cohort_games": len(y), "served_predicted": int(y["served_ok"].sum()),
               "atlas_predicted": int(y["atlas_ok"].sum()), "both": int(both.sum()), "dates": dates,
               "atlas_no_call": {str(k): int(v) for k, v in y.loc[~y["atlas_ok"], "atlas_no_call"].fillna("NO_CALL_OTHER").value_counts().items()},
               "served_skipped": int((~y["served_ok"]).sum()), "day_range": [y["game_day"].min(), y["game_day"].max()]}  # fmt: skip
        pm = cov["prior_mde_inputs_2025_26"].get(m)
        if pm and dates > 1:
            rec["mde_80pct_mae_points"] = 2.8 * pm["daily_sd"] / np.sqrt(dates)
        cov["markets"][m] = rec
    c.write_json(COVERAGE, cov)
    for m, v in cov["markets"].items():
        print(m, v)
    return 0


# ============================================================================================ pin
def build_addendum() -> dict[str, Any]:
    cov = c.read_json(COVERAGE)
    return {
        "id": "ncaab-atlas-vs-production-261128",
        "objective": "accuracy of result prediction only: no PnL, no bet results, no market-relative framing",
        "atlas_spec_sha256": c.json_sha(fmm.SPEC_PATH),
        "atlas_frame_content_sha": cov["atlas_frame_content_sha"],
        "source_frame_content_sha": cov["source_frame_content_sha"],
        "coverage_sha256": c.json_sha(COVERAGE),
        "factor_search": "no pre-game factor adopted (factors_confirmation.json): atlas with and without the new "
                         "factors is the same model, so arm (c) equals arm (b)",
        "cohort": "earliest pre-tip flat served row per game (total v6; spread v7 from 2026-11-21; moneyline v7m), any "
                  "quote provenance, game = completed D1-vs-D1 2026-27 box game, scored where BOTH models predicted",
        "models": {"served": COHORTS, "atlas": "served row's line at the decision (total / spread), PIT spread line "
                   "(moneyline); history cut at the decision"},
        "primary_family": {"K": 3, "members": PRIMARY, "correction": "Holm, two-sided",
                           "ci": "game-date clustered bootstrap, 2000 resamples, seed 17",
                           "labels": {"INSUFFICIENT-N": f"fewer than {N_MIN_DATES} game dates",
                                      "IMPROVES-ACCURACY": "Holm p < 0.05 and atlas better",
                                      "WORSE": "Holm p < 0.05 and atlas worse", "NO-DIFFERENCE": "otherwise"}},
        "descriptive": ["RMSE", "bias (actual - prediction)", "winner-correct (spread margin sign; moneyline p > 50%)",
                        "Brier / log-loss of P(over the posted total) and P(home covers the posted line)",
                        "moneyline Brier and calibration bins",
                        ("SD calibration: share inside the model's own central 68% / 95% interval and mean predictive "
                         "negative log density"), "by day",
                        "3-5 example games per market (largest absolute-error differences either way)"],
        "null_check": {"alignment": "outcomes shuffled within game date (seeds 1-5): served and atlas MAE must both rise",
                       "false_positive": "per game, the two models' predictions swapped with probability 1/2 (seeds "
                       "1-20), same scoring and Holm; under this null the models are equally accurate",
                       "stop_if": "MAE does not rise under shuffle, or > 10% of swap seed x member Holm p < 0.05",
                       "amended_before_read": "the first pin (5d9783b82210) used the within-date shuffle as the "
                       "false-positive check; a synthetic-outcome dry run showed it flags 53% because the two "
                       "models' predictions differ in spread; replaced before any 2026-27 outcome was read"},
        "days": "all game days through the frame's last day; every one was read by an earlier phase for the served "
                "models (PROVISIONAL); atlas itself has never been scored",
        "read_log": "outputs/ncaab/total_261128/compare_read_log.jsonl (one line per addendum sha)",
        "coverage": cov["markets"],
    }  # fmt: skip


def cmd_pin(_a: argparse.Namespace) -> int:
    c.write_json(ADD, build_addendum())
    sha = c.json_sha(ADD)
    ADD_STAMP.write_text(f"{sha}  addendum_compare_261128.json\n", encoding="utf-8", newline="\n")
    print(sha)
    return 0


def _git(args: list[str]) -> bool:
    return subprocess.run(["git", *args], cwd=c.REPO, capture_output=True, check=False).returncode == 0


def guard(git: Any = _git) -> str:
    sha = c.json_sha(ADD)
    if sha != ADD_STAMP.read_text(encoding="utf-8").split()[0]:
        c.refuse("comparison addendum differs from its stamp")
    a = c.read_json(ADD)
    if a["atlas_spec_sha256"] != c.json_sha(fmm.SPEC_PATH):
        c.refuse("atlas spec changed after the pin")
    if a["coverage_sha256"] != c.json_sha(COVERAGE) or a["atlas_frame_content_sha"] != frame_sha(
        pd.read_parquet(ATLAS)
    ):
        c.refuse("atlas frame or coverage changed after the pin")
    if git is not None:
        for rel in (ADD_REL, STAMP_REL, COV_REL):
            if not git(["ls-files", "--error-unmatch", rel]) or not git(
                ["diff", "--quiet", "HEAD", "--", rel]
            ):
                c.refuse(f"{rel} is not committed clean")
    return sha


def read_logged(sha: str, path: Path | None = None) -> bool:
    return any(r.get("addendum_sha256") == sha for r in c.read_jsonl(path or READ_LOG))


def append_read_line(sha: str, path: Path | None = None) -> None:
    p = path or READ_LOG
    if read_logged(sha, p):
        c.refuse("the one comparison read for this addendum is already logged")
    c.append_jsonl(p, [{"addendum_sha256": sha, "read_at_utc": c.utc_now().isoformat(timespec="seconds"),
                        "fm_compare_py_sha256": fw.sha_file(Path(__file__))}])  # fmt: skip


# ============================================================================================ scoring
def interval_stats(a: np.ndarray, mu: np.ndarray, sd: np.ndarray, dist: np.ndarray) -> dict[str, Any]:
    from scipy import stats

    t8 = np.asarray(dist).astype(str) == "t8"
    z = (a - mu) / sd
    u = np.where(t8, stats.t.cdf(z, 8), stats.norm.cdf(z))
    nll = np.where(t8, -stats.t.logpdf(z, 8), -stats.norm.logpdf(z)) + np.log(sd)
    return {"inside_68": float(((u > 0.16) & (u < 0.84)).mean()), "inside_95": float(((u > 0.025) & (u < 0.975)).mean()),
            "mean_neg_log_density": float(nll.mean()), "mean_sd": float(sd.mean())}  # fmt: skip


def score_market(y: pd.DataFrame, m: str) -> dict[str, Any]:
    days = y["game_day"].to_numpy()
    out: dict[str, Any] = {"games": len(y), "dates": len(set(days))}
    if m == "moneyline":
        act = y["actual_margin"].to_numpy(float)
        o = np.where(act > 0, 1.0, np.where(act < 0, 0.0, np.nan))
        k = ~np.isnan(o)
        ps, pa = y["p_served"].to_numpy(float)[k], y["atlas_prob"].to_numpy(float)[k]
        ok, dk = o[k], days[k]
        for name, p in (("served", ps), ("atlas", pa)):
            bins = np.clip((p * 10).astype(int), 0, 9)
            out[name] = {"log_loss": float(c.logloss(p, ok).mean()), "brier": float(((p - ok) ** 2).mean()),
                         "winner_correct_pct": float(100 * ((p > 0.5) == (ok == 1)).mean()),
                         "calibration_bins": [{"bin": f"{b * 10}-{b * 10 + 10}%", "n": int((bins == b).sum()),
                                               "mean_p": float(p[bins == b].mean()), "observed": float(ok[bins == b].mean())}
                                              for b in range(10) if (bins == b).sum() >= 5]}  # fmt: skip
        out["primary"] = c.boot_day(dk, c.logloss(ps, ok) - c.logloss(pa, ok))
        out["brier_diff"] = c.boot_day(dk, (ps - ok) ** 2 - (pa - ok) ** 2)
        return out
    act = y["actual_total" if m == "total" else "actual_margin"].to_numpy(float)
    L = y["line_home"].to_numpy(float)
    for name, mu, sd, dist, p in (
        ("served", y["mu"], y["scale"], y["dist"].fillna("normal"), y["p_served"]),
        ("atlas", y["atlas_point"], y["atlas_sd"], pd.Series(["normal"] * len(y)), y["atlas_prob"]),
    ):
        mu, sd, p = mu.to_numpy(float), sd.to_numpy(float), p.to_numpy(float)
        e = act - mu
        o = np.where(act > L, 1.0, np.where(act < L, 0.0, np.nan))
        k = ~np.isnan(o)
        rec = {"mae": float(np.abs(e).mean()), "rmse": float(np.sqrt((e**2).mean())), "bias": float(e.mean()),
               "line_event_brier": float(((p[k] - o[k]) ** 2).mean()), "line_event_log_loss": float(c.logloss(p[k], o[k]).mean()),
               "sd_calibration": interval_stats(act, mu, sd, dist.to_numpy())}  # fmt: skip
        if m == "spread":
            w = (act != 0) & (mu != 0)
            rec["winner_correct_pct"] = float(100 * ((act[w] > 0) == (mu[w] > 0)).mean())
            rec["winner_correct_n"] = int(w.sum())
        out[name] = rec
    out["primary"] = c.boot_day(
        days, np.abs(act - y["mu"].to_numpy(float)) - np.abs(act - y["atlas_point"].to_numpy(float))
    )
    return out


def examples(y: pd.DataFrame, m: str, n: int = 4) -> dict[str, list[dict[str, Any]]]:
    if m == "moneyline":
        act = y["actual_margin"].to_numpy(float)
        o = (act > 0).astype(float)
        d = c.logloss(y["p_served"].to_numpy(float), o) - c.logloss(y["atlas_prob"].to_numpy(float), o)
    else:
        act = y["actual_total" if m == "total" else "actual_margin"].to_numpy(float)
        d = np.abs(act - y["mu"].to_numpy(float)) - np.abs(act - y["atlas_point"].to_numpy(float))
    z = y.assign(diff=d, actual=act)
    cols = [
        "game_day",
        "away_team",
        "home_team",
        "line_home",
        "L",
        "mu",
        "p_served",
        "atlas_point",
        "atlas_prob",
        "actual",
        "diff",
    ]
    return {"atlas_better": z.nlargest(n, "diff")[cols].to_dict("records"),
            "atlas_worse": z.nsmallest(n, "diff")[cols].to_dict("records")}  # fmt: skip


def family(res: dict[str, Any]) -> list[dict[str, Any]]:
    import core

    rows = [{"market": m, "member": PRIMARY[m], **{k: res[m]["primary"].get(k) for k in ("point", "ci95", "p_two_sided", "n_days")}}
            for m in COHORTS]  # fmt: skip
    for r, h in zip(rows, core.holm([r["p_two_sided"] for r in rows]), strict=True):
        r["holm_p"] = h
        if (r["n_days"] or 0) < N_MIN_DATES:
            r["label"] = "INSUFFICIENT-N"
        elif h is not None and h < 0.05:
            r["label"] = "IMPROVES-ACCURACY" if r["point"] > 0 else "WORSE"
        else:
            r["label"] = "NO-DIFFERENCE"
    return rows


def joined(opt_in: bool) -> pd.DataFrame:
    x = pd.read_parquet(ATLAS)
    finals = fw.index_final_scores(x["game_day"].max())
    j, _st = fw.join_outcomes(x, finals, opt_in)
    return j


def _scored(j: pd.DataFrame, m: str) -> pd.DataFrame:
    act_col = "actual_total" if m == "total" else "actual_margin"
    return j[(j["market_type"] == m) & j["served_ok"] & j["atlas_ok"] & j[act_col].notna()].reset_index(
        drop=True
    )


def swap_models(y: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Swap served and atlas predictions on a random half of the games (the paired null)."""
    y = y.copy()
    k = rng.random(len(y)) < 0.5
    pairs = (("mu", "atlas_point"), ("scale", "atlas_sd"), ("p_served", "atlas_prob"))
    for a, b in pairs:
        va, vb = y[a].to_numpy(float).copy(), y[b].to_numpy(float).copy()
        y[a], y[b] = np.where(k, vb, va), np.where(k, va, vb)
    y["dist"] = np.where(
        k, "normal", y["dist"].fillna("normal")
    )  # atlas is normal; a swapped-in served t8 is
    return y  # scored as normal on the atlas side (the SD metrics are descriptive, not in the family)


def null_checks(j: pd.DataFrame, res: dict[str, Any]) -> dict[str, Any]:
    align = []
    for seed in SHUFFLE_SEEDS:
        rng = np.random.default_rng(seed)
        s = j.copy()
        for col in ("actual_total", "actual_margin"):
            s[col] = s.groupby(["market_type", "game_day"])[col].transform(
                lambda v, r=rng: v.sample(frac=1, random_state=int(r.integers(1 << 31))).to_numpy())  # fmt: skip
        rose = True
        for m in ("total", "spread"):
            sm = score_market(_scored(s, m), m)
            rose &= sm["served"]["mae"] > res["markets"][m]["served"]["mae"]
            rose &= sm["atlas"]["mae"] > res["markets"][m]["atlas"]["mae"]
        align.append({"seed": seed, "both_mae_rose": bool(rose)})
    swaps = []
    for seed in SWAP_SEEDS:
        rng = np.random.default_rng(1000 + seed)
        sm = {m: score_market(swap_models(_scored(j, m), rng), m) for m in COHORTS}
        fam = family(sm)
        swaps.append(
            {
                "seed": seed,
                "holm_sig": [r["market"] for r in fam if r["holm_p"] is not None and r["holm_p"] < 0.05],
            }
        )
    share = sum(len(x["holm_sig"]) for x in swaps) / (len(swaps) * len(COHORTS))
    rose_all = all(a["both_mae_rose"] for a in align)
    return {"alignment": align, "swap": swaps, "alignment_ok": rose_all, "swap_share_holm_sig": share,
            "stop": (not rose_all) or share > 0.10}  # fmt: skip


def cmd_read(a: argparse.Namespace) -> int:
    fw.require_opt_in(a.allow_2027_outcomes, "2026-27 target-game outcomes (atlas vs production comparison)")
    sha = guard()
    append_read_line(sha)
    j = joined(True)
    res: dict[str, Any] = {"addendum_sha256": sha, "markets": {}, "skips": {}, "examples": {}, "by_day": {}}
    for m in COHORTS:
        y = j[j["market_type"] == m]
        act_col = "actual_total" if m == "total" else "actual_margin"
        has = y[act_col].notna()
        both = y["served_ok"] & y["atlas_ok"] & has
        res["skips"][m] = {"in_cohort": len(y), "no_local_final": int((~has).sum()),
                           "served_skipped": int((has & ~y["served_ok"]).sum()),
                           "atlas_skipped": int((has & ~y["atlas_ok"]).sum()), "scored_both": int(both.sum())}  # fmt: skip
        z = y[both].reset_index(drop=True)
        res["markets"][m] = score_market(z, m)
        res["examples"][m] = examples(z, m)
        if m != "moneyline":
            e = z.assign(se=(z[act_col] - z["mu"]).abs(), ae=(z[act_col] - z["atlas_point"]).abs())
            res["by_day"][m] = e.groupby("game_day").agg(n=("se", "size"), served_mae=("se", "mean"),
                                                         atlas_mae=("ae", "mean")).reset_index().to_dict("records")  # fmt: skip
    res["family"] = family(res["markets"])
    res["null_check"] = null_checks(j, res)
    c.write_json(RESULT, res)
    print("read logged", sha[:12], "null STOP" if res["null_check"]["stop"] else "null ok")
    for r in res["family"]:
        print(r)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build").add_argument("--allow-2027-history", action="store_true")
    sub.add_parser("pin")
    sub.add_parser("read").add_argument("--allow-2027-outcomes", action="store_true")
    a = p.parse_args(argv)
    return {"build": cmd_build, "pin": cmd_pin, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
