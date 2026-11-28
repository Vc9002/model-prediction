"""ONE pre-registered PnL / WIN-RATE comparison (operator request 2026-11-28, overriding the accuracy-only default for
this study): production NCAAB models vs ncaab-atlas on the SAME settled 2026-27 games as the accuracy comparison
(``compare_atlas_frame.parquet`` keys). Research only: no ledger write, nothing served changes.

    python fm_pnl.py build --allow-2027-history   # outcome-free: sides, prices, coverage, opposite-side shares
    python fm_pnl.py pin                          # addendum + LF content sha (commit before the read)
    python fm_pnl.py read --allow-2027-outcomes   # the ONE logged read (own log), with null / plumbing checks

Arms (one bet per game and market, flat 1U of cost at ask + fee):
    A  production as served: the served ledger row's own selection (earliest pre-tip flat row = the cohort key)
    B  production bet-every-game: total over iff served mean > line; spread home iff served margin > line;
       moneyline home iff served P(home) > 50%
    C  atlas as pinned: moneyline home iff atlas P(home) > 50%; total / spread NO BET (centre = line, P = 50%)
    D  atlas engine-only (pinned spec f8e672e28ce1, no new fit): total mean = q0 + q1 x engine total, spread mean =
       q0 + q1 x engine margin, SD = exp(Z g) with the engine value as the size covariate; P(over / home covers) =
       Phi((mean - line) / SD); P(home win) = Phi((a + mean) / SD); side = the side with P > 50%
Price: the real two-sided Polymarket ask (latest snapshot <= the served row's decision time) when both sides exist,
else the pinned proxy (ESPN close consensus fair + 1c at the ESPN close line; fallback the row line at 51c). The line
the side is chosen at is the priced line. Taker fee 0.07 x p x (1 - p). Graded with pricing.grade_pick on the local
ESPN final scores (the same finals the ledger settles on).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Any

import fm_common as c
import fm_compare as fcmp
import fm_features as ff
import fm_model as fmm
import numpy as np
import pandas as pd

fw = c.fw
SRC = c.REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

FRAME = c.DATA / "pnl_frame.parquet"
COVERAGE = c.OUT / "pnl_coverage.json"
ADD = c.HERE / "addendum_pnl_261128.json"
ADD_STAMP = c.HERE / "addendum_pnl_261128.sha256"
ADD_REL = "scripts/ncaab_research/total_261128/addendum_pnl_261128.json"
STAMP_REL = "scripts/ncaab_research/total_261128/addendum_pnl_261128.sha256"
COV_REL = "outputs/ncaab/total_261128/pnl_coverage.json"
READ_LOG = c.OUT / "pnl_read_log.jsonl"
RESULT = c.OUT / "pnl_result.json"
ARMS = ("A", "B", "C", "D")
MARKETS = ("total", "spread", "moneyline")
FEE = 0.07
FAMILY = (("total", "D", "B"), ("spread", "D", "B"), ("moneyline", "D", "B"), ("moneyline", "C", "B"))
N_MIN_DATES = 10
SWAP_SEEDS = tuple(range(1, 21))
SHUFFLE_SEEDS = (1, 2, 3, 4, 5)


def fee(p: np.ndarray) -> np.ndarray:
    return FEE * p * (1 - p)


def pnl_per_unit(won: np.ndarray, ask: np.ndarray) -> np.ndarray:
    """Per 1U of cost at ask + fee: win 1 / (ask + fee) - 1, loss -1, push 0 (daily_261127.core convention)."""
    won, ask = np.asarray(won, float), np.asarray(ask, float)
    price = ask + fee(ask)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(won == 1.0, 1.0 / price - 1.0, np.where(won == 0.0, -1.0, 0.0))


# ============================================================================================ outcome-free build
def engine_only_probs(x: pd.DataFrame, spec: dict[str, Any]) -> pd.DataFrame:
    """Arm D: P(home / over) at the priced line from the pinned engine-only components."""
    comp = spec["components"]
    out = pd.DataFrame(index=x.index, data={"d_mean": np.nan, "d_sd": np.nan, "d_p": np.nan})
    for m in MARKETS:
        k = (x["market_type"] == m) & x["E_total"].notna() & x["E_margin"].notna()
        if not k.any():
            continue
        g = x[k].copy()
        g["E"] = g["E_total" if m == "total" else "E_margin"].astype(float)
        fit = (
            comp["total" if m == "total" else "spread"]["engine_only"]
            if m != "moneyline"
            else comp["moneyline"]["engine_only"]
        )
        mean, s = fmm.engine_only(fit, g, "total" if m == "total" else "spread")
        if m == "moneyline":
            p = c.ncdf((fit["a"] + mean) / s)
        else:
            p = c.ncdf((mean - g["price_line"].to_numpy(float)) / s)
        out.loc[k, "d_mean"], out.loc[k, "d_sd"], out.loc[k, "d_p"] = mean, s, p
    return out


def side_from(p_home: np.ndarray) -> np.ndarray:
    """+1 home / over, -1 away / under, 0 no bet (exactly 50% or missing)."""
    p = np.asarray(p_home, float)
    return np.where(~np.isfinite(p), 0.0, np.where(p > 0.5, 1.0, np.where(p < 0.5, -1.0, 0.0)))


def cmd_build(a: argparse.Namespace) -> int:
    base = pd.read_parquet(fcmp.ATLAS)  # the accuracy comparison's exact game keys + atlas predictions
    full = pd.read_parquet(fcmp.FRAME)
    cols = ["pick_id", "selection", "line", "ask_home_over", "ask_away_under", "quote_age_min", "proxy_basis",
            "proxy_line_home", "proxy_ask_home_over", "proxy_ask_away_under", "market_quote_provenance",
            "espn_reversed", "espn_neutral", "espn_home_team_id", "espn_away_team_id"]  # fmt: skip
    x = base.merge(full[cols].drop_duplicates("pick_id"), on="pick_id", how="left")
    real = x["ask_home_over"].notna() & x["ask_away_under"].notna()
    x["price_basis"] = np.where(real, "real_ask", np.where(x["proxy_ask_home_over"].notna(), "proxy", "none"))
    x["price_line"] = np.where(x["market_type"] == "moneyline", np.nan,
                               np.where(real, x["line_home"], x["proxy_line_home"])).astype(float)  # fmt: skip
    x["ask_h"] = np.where(real, x["ask_home_over"], x["proxy_ask_home_over"]).astype(float)
    x["ask_a"] = np.where(real, x["ask_away_under"], x["proxy_ask_away_under"]).astype(float)
    # engine values (history cut at each row's decision time; same pinned engines as atlas)
    rev = x["espn_reversed"].astype("boolean").fillna(False).astype(bool).to_numpy()
    neu = x["espn_neutral"].astype("boolean").fillna(False).astype(bool).to_numpy()
    home = np.where(rev, x["espn_away_team_id"].astype(str), x["espn_home_team_id"].astype(str))
    away = np.where(rev, x["espn_home_team_id"].astype(str), x["espn_away_team_id"].astype(str))
    pts = [{"key": r.pick_id, "decision_utc": r.created_at_utc, "game_day": r.game_day, "home_id": h, "away_id": w,
            "neutral": bool(n)} for r, h, w, n in zip(x.itertuples(), home, away, neu, strict=True)]  # fmt: skip
    spec = fmm.load_spec()
    f = ff.build_points(pts, spec, a.allow_2027_history, parity=True).set_index("key")
    x = x.drop(columns=[k for k in f.columns if k in x.columns]).join(f, on="pick_id")
    x = pd.concat([x, engine_only_probs(x, spec)], axis=1)
    x.loc[rev & ~neu, ["d_mean", "d_sd", "d_p"]] = np.nan
    # sides (+1 home / over)
    mk = x["market_type"].to_numpy()
    sel = x["selection"].str.lower().to_numpy()
    x["side_A"] = np.where(
        np.isin(sel, ["home", "over"]), 1.0, np.where(np.isin(sel, ["away", "under"]), -1.0, 0.0)
    )
    mu, pl = x["mu"].to_numpy(float), x["price_line"].to_numpy(float)
    x["side_B"] = np.where(mk == "moneyline", side_from(x["p_served"].to_numpy(float)),
                           np.where(~np.isfinite(mu) | ~np.isfinite(pl), 0.0, np.sign(mu - pl)))  # fmt: skip
    x["side_C"] = np.where(mk == "moneyline", side_from(x["atlas_prob"].to_numpy(float)), 0.0)
    x["side_D"] = side_from(x["d_p"].to_numpy(float))
    for arm in ARMS:
        ask = np.where(
            x[f"side_{arm}"] > 0, x["ask_h"], np.where(x[f"side_{arm}"] < 0, x["ask_a"], np.nan)
        ).astype(float)
        x[f"ask_{arm}"] = ask
        x.loc[~np.isfinite(ask), f"side_{arm}"] = 0.0  # no price on the chosen side -> no bet (counted)
    c.DATA.mkdir(parents=True, exist_ok=True)
    x.to_parquet(FRAME, index=False)
    cov: dict[str, Any] = {"outcome_free": True, "frame_content_sha": fcmp.frame_sha(pd.read_parquet(FRAME)),
                           "accuracy_frame_content_sha": fcmp.frame_sha(base), "parity": f.attrs.get("parity_max_abs_diff"),
                           "markets": {}}  # fmt: skip
    for m in MARKETS:
        y = x[x["market_type"] == m]
        rec: dict[str, Any] = {"games": len(y), "price_basis": y["price_basis"].value_counts().to_dict(),
                               "real_ask_older_than_30min": int((pd.to_numeric(y["quote_age_min"], errors="coerce") > 30).sum())}  # fmt: skip
        for arm in ARMS:
            s = y[f"side_{arm}"]
            rec[f"bets_{arm}"] = int((s != 0).sum())
            rec[f"no_bet_{arm}"] = int((s == 0).sum())
        both = (y["side_D"] != 0) & (y["side_B"] != 0)
        rec["opposite_D_vs_B"] = {
            "games_both_sided": int(both.sum()),
            "opposite_share": float((y.loc[both, "side_D"] != y.loc[both, "side_B"]).mean())
            if both.any()
            else None,
        }
        both = (y["side_D"] != 0) & (y["side_A"] != 0)
        rec["opposite_D_vs_A"] = {
            "games_both_sided": int(both.sum()),
            "opposite_share": float((y.loc[both, "side_D"] != y.loc[both, "side_A"]).mean())
            if both.any()
            else None,
        }
        both = (y["side_A"] != 0) & (y["side_B"] != 0)
        rec["A_differs_from_B_share"] = (
            float((y.loc[both, "side_A"] != y.loc[both, "side_B"]).mean()) if both.any() else None
        )
        rec["d_p_quantiles_1_50_99"] = (
            [float(np.nanquantile(y["d_p"], q)) for q in (0.01, 0.5, 0.99)]
            if y["d_p"].notna().any()
            else None
        )
        cov["markets"][m] = rec
    c.write_json(COVERAGE, cov)
    for m, v in cov["markets"].items():
        print(m, v)
    return 0


# ============================================================================================ pin / guard
def build_addendum() -> dict[str, Any]:
    cov = c.read_json(COVERAGE)
    return {
        "id": "ncaab-atlas-vs-production-pnl-261128",
        "operator_request": "PnL and win rate on the same games (explicit override of the accuracy-only default for this study)",
        "atlas_spec_sha256": c.json_sha(fmm.SPEC_PATH),
        "frame_content_sha": cov["frame_content_sha"],
        "accuracy_frame_content_sha": cov["accuracy_frame_content_sha"],
        "coverage_sha256": c.json_sha(COVERAGE),
        "cohort": "the accuracy comparison's game keys (addendum e29e6632c705): earliest pre-tip flat served row per "
                  "game, total v6 / spread v7 (from 11-21) / moneyline v7m, completed D1-vs-D1 2026-27 games; every "
                  "game, no quote filter, no dev/test split; every drop reported",
        "arms": {"A": "served row's own selection", "B": "served model's own side on every game (mean vs line; P > 50%)",
                 "C": "atlas as pinned: moneyline P > 50%; total / spread NO BET by construction",
                 "D": "atlas engine-only (pinned spec): Phi((mean - line) / SD), moneyline Phi((a + mean) / SD); "
                      "side P > 50%; no new fitting"},
        "price": "real two-sided Polymarket ask when both sides exist, else ESPN close consensus fair + 1c (row line "
                 "51c fallback); taker fee 0.07 p (1 - p); flat 1U of cost; real / proxy / combined reported",
        "grading": "model_prediction.pricing.grade_pick on local ESPN final scores (ledger orientation)",
        "metrics": ["bets, W, L, P", "win rate W / (W + L) with date-clustered 95% CI",
                    "flat 1U net units and ROI with date-clustered 95% CI", "break-even hit rate = mean(ask + fee)",
                    "opposite-side shares", "intersection of games where every betting arm has a bet"],
        "family": {"K": len(FAMILY), "members": [f"{m}: {a} - {b} per-game PnL (no bet = 0)" for m, a, b in FAMILY],
                   "correction": "Holm, two-sided; date-clustered bootstrap 2000, seed 17",
                   "labels": {"INSUFFICIENT-N": f"fewer than {N_MIN_DATES} game dates",
                              "BETTER / WORSE": "Holm p < 0.05 by sign", "NO-DIFFERENCE": "otherwise"}},
        "null_check": {"plumbing": "every graded bet's grade_pick result equals the sign of (actual - line) x side",
                       "alignment": "join orientation: corr(actual, priced line) > 0.3 for total and for spread margin "
                                    "on the real join, and lower under a within-date shuffle of the score pair (seeds "
                                    "1-5). (A shuffle is not a 50% win-rate null for line-relative bets: a dry run on "
                                    "synthetic scores showed a compressed model wins 56-64% under it.)",
                       "false_positive": "per game, the two arms' PnL swapped with probability 1/2 (seeds 1-20); stop "
                                         "if > 10% of seed x member Holm p < 0.05"},
        "days": "every game day in the frame; all PROVISIONAL (read by earlier phases)",
        "read_log": "outputs/ncaab/total_261128/pnl_read_log.jsonl",
        "coverage": cov["markets"],
    }  # fmt: skip


def cmd_pin(_a: argparse.Namespace) -> int:
    c.write_json(ADD, build_addendum())
    sha = c.json_sha(ADD)
    ADD_STAMP.write_text(f"{sha}  addendum_pnl_261128.json\n", encoding="utf-8", newline="\n")
    print(sha)
    return 0


def _git(args: list[str]) -> bool:
    return subprocess.run(["git", *args], cwd=c.REPO, capture_output=True, check=False).returncode == 0


def guard(git: Any = _git) -> str:
    sha = c.json_sha(ADD)
    if sha != ADD_STAMP.read_text(encoding="utf-8").split()[0]:
        c.refuse("PnL addendum differs from its stamp")
    a = c.read_json(ADD)
    if a["atlas_spec_sha256"] != c.json_sha(fmm.SPEC_PATH):
        c.refuse("atlas spec changed after the pin")
    if a["coverage_sha256"] != c.json_sha(COVERAGE) or a["frame_content_sha"] != fcmp.frame_sha(
        pd.read_parquet(FRAME)
    ):
        c.refuse("frame or coverage changed after the pin")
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
        c.refuse("the one PnL read for this addendum is already logged")
    c.append_jsonl(p, [{"addendum_sha256": sha, "read_at_utc": c.utc_now().isoformat(timespec="seconds"),
                        "fm_pnl_py_sha256": fw.sha_file(Path(__file__))}])  # fmt: skip


# ============================================================================================ grading / stats
def grade(x: pd.DataFrame, arm: str) -> pd.DataFrame:
    """One graded row per bet of ``arm``: won 1 / 0 / NaN (push), pnl per unit of cost."""
    from model_prediction.domain import MarketType
    from model_prediction.pricing import grade_pick

    mt = {"total": MarketType.TOTAL, "spread": MarketType.SPREAD, "moneyline": MarketType.MONEYLINE}
    b = x[(x[f"side_{arm}"] != 0) & x["pts_home"].notna()].copy()
    res = []
    for r in b.itertuples():
        side, m = getattr(r, f"side_{arm}"), r.market_type
        if m == "total":
            sel, line = ("over" if side > 0 else "under"), float(r.price_line)
        elif m == "spread":
            sel = "home" if side > 0 else "away"
            line = -float(r.price_line) if side > 0 else float(r.price_line)  # selection-oriented handicap
        else:
            sel, line = ("home" if side > 0 else "away"), None
        g = grade_pick(mt[m], sel, line, int(r.pts_away), int(r.pts_home), league="NCAAB").value
        res.append(1.0 if g == "win" else (0.0 if g == "loss" else np.nan))
    b["won"] = res
    ask = b[f"ask_{arm}"].to_numpy(float)
    b["cost"] = ask + fee(ask)
    b["pnl"] = pnl_per_unit(b["won"].to_numpy(float), ask)
    return b


def stats(b: pd.DataFrame) -> dict[str, Any]:
    if not len(b):
        return {"bets": 0}
    w = b["won"].to_numpy(float)
    dec = ~np.isnan(w)
    days = b["game_day"].to_numpy()
    wr = c.boot_day(days[dec], w[dec]) if dec.any() else {"n": 0}
    roi = c.boot_day(days, b["pnl"].to_numpy(float))
    per = b.groupby("game_day")["pnl"].sum()
    return {"bets": len(b), "wins": int((w == 1).sum()), "losses": int((w == 0).sum()), "pushes": int(np.isnan(w).sum()),
            "dates": int(b["game_day"].nunique()),
            "win_rate_pct": 100 * wr.get("point", np.nan) if dec.any() else None,
            "win_rate_ci95_pct": [100 * v for v in wr["ci95"]] if dec.any() else None,
            "break_even_pct": 100 * float(b["cost"].mean()), "units_net": float(b["pnl"].sum()),
            "roi_pct": 100 * roi["point"], "roi_ci95_pct": [100 * v for v in roi["ci95"]],
            "positive_days": int((per > 0).sum()), "worst_day_u": float(per.min())}  # fmt: skip


def per_game(x: pd.DataFrame, g: pd.DataFrame) -> pd.Series:
    return x["pick_id"].map(dict(zip(g["pick_id"], g["pnl"], strict=True))).fillna(0.0)


def family(
    x: pd.DataFrame, graded: dict[tuple[str, str], pd.DataFrame], swap_rng: np.random.Generator | None = None
) -> list:
    import core

    rows = []
    for m, a, b in FAMILY:
        y = x[(x["market_type"] == m) & x["pts_home"].notna()].reset_index(drop=True)
        pa, pb = per_game(y, graded[(m, a)]).to_numpy(), per_game(y, graded[(m, b)]).to_numpy()
        if swap_rng is not None:
            k = swap_rng.random(len(y)) < 0.5
            pa, pb = np.where(k, pb, pa), np.where(k, pa, pb)
        bt = c.boot_day(y["game_day"].to_numpy(), pa - pb)
        rows.append({"member": f"{m}: {a} - {b}", "per_game_u": bt["point"], "ci95": bt["ci95"],
                     "p_two_sided": bt["p_two_sided"], "n_days": bt["n_days"], "games": len(y)})  # fmt: skip
    for r, h in zip(rows, core.holm([r["p_two_sided"] for r in rows]), strict=True):
        r["holm_p"] = h
        r["label"] = ("INSUFFICIENT-N" if r["n_days"] < N_MIN_DATES else
                      ("BETTER" if r["per_game_u"] > 0 else "WORSE") if h < 0.05 else "NO-DIFFERENCE")  # fmt: skip
    return rows


def cmd_read(a: argparse.Namespace) -> int:
    fw.require_opt_in(a.allow_2027_outcomes, "2026-27 target-game outcomes (atlas vs production PnL)")
    sha = guard()
    append_read_line(sha)
    x = pd.read_parquet(FRAME)
    j, jst = fw.join_outcomes(x, fw.index_final_scores(x["game_day"].max()), True)
    res: dict[str, Any] = {"addendum_sha256": sha, "join": dict(jst), "markets": {}}
    graded = {(m, arm): grade(j[j["market_type"] == m], arm) for m in MARKETS for arm in ARMS}
    plumb = 0
    for (m, arm), g in graded.items():
        if not len(g):
            continue
        act = g["actual_total" if m == "total" else "actual_margin"].to_numpy(float)
        line = np.zeros(len(g)) if m == "moneyline" else g["price_line"].to_numpy(float)
        v = (act - line) * g[f"side_{arm}"].to_numpy(float)
        exp = np.where(v > 0, 1.0, np.where(v < 0, 0.0, np.nan))
        plumb += int((~((exp == g["won"]) | (np.isnan(exp) & np.isnan(g["won"])))).sum())
    for m in MARKETS:
        y = j[j["market_type"] == m]
        rec: dict[str, Any] = {
            "cohort_games": len(y),
            "no_final": int(y["pts_home"].isna().sum()),
            "arms": {},
        }
        for arm in ARMS:
            g = graded[(m, arm)]
            rec["arms"][arm] = {basis: stats(g if basis == "combined" else g[g["price_basis"] == basis])
                                for basis in ("combined", "real_ask", "proxy")}  # fmt: skip
            rec["arms"][arm]["no_bet"] = int(((y[f"side_{arm}"] == 0) & y["pts_home"].notna()).sum())
        betting = [arm for arm in ARMS if len(graded[(m, arm)])]
        common = (
            set.intersection(*[set(graded[(m, arm)]["pick_id"]) for arm in betting]) if betting else set()
        )
        rec["intersection"] = {"arms": betting, "games": len(common),
                               **{arm: stats(graded[(m, arm)][graded[(m, arm)]["pick_id"].isin(common)]) for arm in betting}}  # fmt: skip
        res["markets"][m] = rec
    res["family"] = family(j, graded)

    # null / plumbing
    def corr(d: pd.DataFrame, m: str) -> float:
        y = d[(d["market_type"] == m) & d["pts_home"].notna()]
        act = y["actual_total" if m == "total" else "actual_margin"].to_numpy(float)
        return float(np.corrcoef(act, y["price_line"].to_numpy(float))[0, 1])

    real_corr = {m: corr(j, m) for m in ("total", "spread")}
    align = []
    for seed in SHUFFLE_SEEDS:
        rng = np.random.default_rng(seed)
        s = j.copy()
        groups = s.groupby(["market_type", "game_day"]).groups
        for idx in groups.values():  # shuffle the score PAIR within date
            perm = rng.permutation(len(idx))
            for col in ("pts_home", "pts_away", "actual_total", "actual_margin"):
                s.loc[idx, col] = s.loc[idx, col].to_numpy()[perm]
        align.append({"seed": seed, "corr": {m: corr(s, m) for m in ("total", "spread")}})
    align_ok = all(real_corr[m] > 0.3 for m in real_corr) and all(
        a["corr"][m] < real_corr[m] for a in align for m in real_corr
    )
    swaps = [
        [r["member"] for r in family(j, graded, np.random.default_rng(2000 + sd)) if r["holm_p"] < 0.05]
        for sd in SWAP_SEEDS
    ]
    share = sum(len(s) for s in swaps) / (len(SWAP_SEEDS) * len(FAMILY))
    res["null_check"] = {"plumbing_mismatches": plumb, "real_corr": real_corr, "alignment": align, "alignment_ok": align_ok,
                         "swap_share_holm_sig": share, "stop": plumb > 0 or not align_ok or share > 0.10}  # fmt: skip
    c.write_json(RESULT, res)
    print(
        "read logged",
        sha[:12],
        "null STOP" if res["null_check"]["stop"] else "null ok",
        res["null_check"]["swap_share_holm_sig"],
    )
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
