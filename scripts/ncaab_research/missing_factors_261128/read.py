"""Null plumbing check and the ONE logged read for the NCAAB missing-factors study (quick 261128-ncaab-missing-factors).

python read.py plumbing      # seeded null worlds through the exact read path (no real outcome); writes plumbing.json
python read.py read          # refuses unless the addendum is committed clean and plumbing passed; ONE logged read
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import factors as fc
import mf_common as lc
import numpy as np
import pandas as pd

fw = lc.fw
PLUMBING_SEEDS = 20
NOISE_GAIN = 2.5  # positive control: flagged games get this multiple of the stated noise
COHORT_MODELS = {"total": "ncaab-total-v6", "spread": "ncaab-spread-v7"}
N_CASES, N_TOP, N_NOFLAG = 3, 10, 6


def cohort(frame: pd.DataFrame) -> pd.DataFrame:
    d = frame[frame["is_last_row"] & frame["no_call"].isna() & frame["mu"].notna()]
    keep = [d["market_type"].eq(mk) & d["model_id"].eq(m) for mk, m in COHORT_MODELS.items()]
    return d[keep[0] | keep[1]].reset_index(drop=True)


# -------------------------------------------------------------------------------------------------- outcomes
def join_outcomes(d: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    finals = fw.index_final_scores(lc.LAST_DAY)
    x = d.assign(espn_event_id=d["espn_event_id"].where(d["no_call"].isna(), ""))
    j, st = fw.join_outcomes(x, finals, True)
    tot = j["market_type"].eq("total")
    j["actual"] = np.where(tot, j["actual_total"], j["actual_margin"])
    j["err"] = j["actual"] - j["mu"]
    return j, dict(st)


# -------------------------------------------------------------------------------------------------- analysis
def analyse(j: pd.DataFrame) -> dict[str, Any]:
    d = fc.mark_big_miss(j)
    flags = fc.compute_flags(d)
    d = pd.concat([d, flags], axis=1)
    ev = fc.evaluate_factors(d)
    res: dict[str, Any] = {"factor_tests": ev, "markets": {}}
    for mk in fc.MARKETS:
        x = d[d["market_type"].eq(mk) & d["err"].notna()]
        big = x[x["big_miss"]]
        fl = [f"flag_{f['id']}" for f in fc.FACTORS]
        by_f = {r["factor"]: r for r in ev if r["market"] == mk}
        nofl = big[~big[fl].any(axis=1)]
        # primary reason: flagged factor with the largest enrichment point estimate in this market
        order = sorted(
            fc.FACTOR_IDS, key=lambda i: -(by_f[i]["point"] if by_f[i]["point"] is not None else -9)
        )
        prim = {}
        for _, r in big.iterrows():
            p = next((i for i in order if r[f"flag_{i}"]), None)
            prim[r["pick_id"]] = p
        mres: dict[str, Any] = {
            "games_scored": len(x),
            "games_no_outcome": int((d["market_type"].eq(mk) & d["err"].isna()).sum()),
            "game_days": int(x["game_day"].nunique()),
            "big_cut_points": float(big["abs_err"].min()),
            "big_misses": len(big),
            "big_misses_no_flag": len(nofl),
            "big_higher": int((big["err"] > 0).sum()),
            "big_lower": int((big["err"] < 0).sum()),
            "primary_counts": {i: int(sum(1 for v in prim.values() if v == i)) for i in fc.FACTOR_IDS},
            "factors": {},
            "cases": {},
        }
        for f in fc.FACTORS:
            i = f["id"]
            fb = big[big[f"flag_{i}"]].sort_values(["abs_err", "pick_id"], ascending=[False, True])
            t = by_f[i]
            mres["factors"][i] = {
                **{k: t[k] for k in ("n_available", "n_big", "n_big_flagged", "n_other_flagged", "n_other", "point", "ci95", "holm_p", "verdict")},
                "flagged_big_higher": int((fb["err"] > 0).sum()),
                "flagged_big_lower": int((fb["err"] < 0).sum()),
                "primary": mres["primary_counts"][i],
            }  # fmt: skip
            mres["cases"][i] = [case(r, [i], mk) for _, r in fb.head(N_CASES).iterrows()]
        top = big.sort_values(["abs_err", "pick_id"], ascending=[False, True]).head(N_TOP)
        mres["top10"] = [case(r, [i for i in fc.FACTOR_IDS if r[f"flag_{i}"]], mk) for _, r in top.iterrows()]
        nf = nofl.sort_values(["abs_err", "pick_id"], ascending=[False, True]).head(N_NOFLAG)
        mres["no_flag_cases"] = [case(r, [], mk) for _, r in nf.iterrows()]
        res["markets"][mk] = mres
    res["data_gaps"] = fc.DATA_GAPS
    return res


def case(r: pd.Series, fids: list[str], mk: str) -> dict[str, Any]:
    return {
        "game_day": r["game_day"],
        "away": r["away_team"],
        "home": r["home_team"],
        "model_centre": float(r["mu"]),
        "actual": float(r["actual"]),
        "final_home_away": [float(r["pts_home"]), float(r["pts_away"])],
        "error": float(r["err"]),
        "factors": fids,
        "reasons": [fc.describe(r, i) for i in fids],
        "neutral": bool(r["neutral"]),
    }


# -------------------------------------------------------------------------------------------------- null plumbing
def fabricate(j0: pd.DataFrame, seed: int, boost: dict[str, str] | None = None) -> pd.DataFrame:
    """OUTCOME-FREE null world: actual = served mean + stated-SD noise (centred on the model). ``boost`` maps market ->
    factor id whose flagged games get NOISE_GAIN x the noise (positive control)."""
    rng = np.random.default_rng(seed)
    d = j0.copy()
    n = len(d)
    noise = np.where(d["market_type"].eq("total"), rng.standard_normal(n), rng.standard_t(8, size=n)) * d[
        "scale"
    ].to_numpy(float)
    if boost:
        fl = fc.compute_flags(d)
        for mk, fid in boost.items():
            m = (d["market_type"].eq(mk) & fl[f"flag_{fid}"]).to_numpy()
            noise = np.where(m, noise * NOISE_GAIN, noise)
    act = np.round(d["mu"].to_numpy(float) + noise)
    d["actual"], d["err"] = act, act - d["mu"].to_numpy(float)
    d["pts_home"], d["pts_away"] = np.nan, np.nan
    return d


def plumbing(frame: pd.DataFrame) -> dict[str, Any]:
    j0 = cohort(frame)
    j0 = j0[j0["scale"].notna()].reset_index(drop=True)
    hits = []
    for s in range(PLUMBING_SEEDS):
        ev = fc.evaluate_factors(fc.mark_big_miss(fabricate(j0, 9000 + s)))
        hits.append(sum(1 for r in ev if _raw_explains(r)))
    ctrl = {}
    boost = {"total": "early_rating", "spread": "neutral"}
    ev = fc.evaluate_factors(fc.mark_big_miss(fabricate(j0, 4242, boost)))
    for mk, fid in boost.items():
        r = next(x for x in ev if x["market"] == mk and x["factor"] == fid)
        ctrl[f"{mk}:{fid}"] = {
            "enrichment": r["point"],
            "holm_p": r["holm_p"],
            "ci95": r["ci95"],
            "recovered": bool(_raw_explains(r)),
        }
    out = {"seeds": PLUMBING_SEEDS, "any_false_explains_per_seed": hits,
           "seeds_with_any_false_explains": int(sum(1 for h in hits if h)), "positive_control": ctrl}  # fmt: skip
    out["passed"] = bool(
        out["seeds_with_any_false_explains"] <= 3 and all(c["recovered"] for c in ctrl.values())
    )
    return out


def _raw_explains(r: dict[str, Any]) -> bool:
    """The verdict criteria without the 10-game-date minimum (spread v7 has 7 dates)."""
    lo = (r.get("ci95") or [None])[0]
    return bool(
        r.get("n_big_flagged", 0) >= 10
        and r.get("holm_p") is not None
        and r["holm_p"] < 0.05
        and lo is not None
        and lo > 0
    )


# -------------------------------------------------------------------------------------------------- read
def _git(args: list[str]) -> bool:
    return subprocess.run(["git", *args], cwd=lc.REPO, capture_output=True, check=False).returncode == 0


def guard(git=_git) -> str:
    sha = lc.lf_sha_file(lc.ADDENDUM)
    if sha != lc.ADDENDUM_STAMP.read_text(encoding="utf-8").split()[0]:
        lc.fcm.refuse("addendum sha differs from its stamp")
    add = lc.read_json(lc.ADDENDUM)
    if add["cohort"]["frame_sha256_lf"] != lc.lf_sha_file(lc.FRAME):
        lc.fcm.refuse("frame differs from the pinned sha")
    if not lc.PLUMBING.exists() or not lc.read_json(lc.PLUMBING).get("passed"):
        lc.fcm.refuse("null plumbing has not passed")
    if git is not None:
        for rel in (lc.ADDENDUM_REL, lc.STAMP_REL):
            if not git(["ls-files", "--error-unmatch", rel]) or not git(
                ["diff", "--quiet", "HEAD", "--", rel]
            ):
                lc.fcm.refuse(f"{rel} is not committed clean (pin before the read)")
    return sha


def read_logged(sha: str) -> bool:
    return any(r.get("addendum_sha256") == sha for r in lc.fcm.read_jsonl(lc.READ_LOG))


def append_read_line(sha: str) -> None:
    if read_logged(sha):
        lc.fcm.refuse("the one read for this addendum is already logged")
    here = Path(__file__).resolve().parent
    lc.fcm.append_jsonl(
        lc.READ_LOG,
        [{"addendum_sha256": sha, "read_at_utc": lc.fcm.utc_now().isoformat(timespec="seconds"),
          "read_py_sha256": lc.lf_sha_file(here / "read.py"), "factors_py_sha256": lc.lf_sha_file(here / "factors.py")}],
    )  # fmt: skip


def cmd_plumbing() -> int:
    out = plumbing(pd.read_parquet(lc.FRAME))
    lc.write_json(lc.PLUMBING, out)
    print(out)
    return 0 if out["passed"] else 1


def cmd_read() -> int:
    sha = guard()
    append_read_line(sha)
    j, st = join_outcomes(cohort(pd.read_parquet(lc.FRAME)))
    res = analyse(j)
    res.update(addendum_sha256=sha, join_stats=st)
    lc.write_json(lc.RESULT, res)
    keep = [
        "pick_id",
        "model_id",
        "market_type",
        "game_day",
        "home_team",
        "away_team",
        "mu",
        "scale",
        "actual",
        "err",
        "neutral",
    ]
    fl = fc.compute_flags(j)
    out = pd.concat(
        [fc.mark_big_miss(j)[[*keep, "big_miss"]], fl[[c for c in fl if c.startswith("flag_")]]], axis=1
    )
    out.to_csv(lc.OUT / "per_game.csv", index=False, lineterminator="\n")
    print("read done:", lc.RESULT)
    return 0


def main(argv: list[str]) -> int:
    cmd = argv[0] if argv else ""
    if cmd == "plumbing":
        return cmd_plumbing()
    if cmd == "read":
        return cmd_read()
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
