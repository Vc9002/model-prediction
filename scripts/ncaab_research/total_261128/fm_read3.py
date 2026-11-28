"""ONE pre-registered read of the FIXED ncaab-atlas (spec 10c1cfd8fb70: improved engine-only component) on the same
settled 2026-27 games and cohort as the earlier reads: ACCURACY and PnL / win rate (operator request) for arms A, B, C,
D (as before) plus D2 = the improved atlas engine-only. Research only: no ledger write, nothing served changes.

    python fm_read3.py build --allow-2027-history   # outcome-free: D2 predictions, sides, prices, coverage
    python fm_read3.py pin                          # addendum + LF content sha (commit before the read)
    python fm_read3.py read --allow-2027-outcomes   # the ONE logged read (own log); writes the per-game export
    python fm_read3.py recheck                      # DESCRIPTIVE: plumbing comparison at the CSVs' 4-dp precision
    python fm_read3.py render                       # DESCRIPTIVE: per-game doc from read3_per_game.csv (no re-join)

Final scores (fix for the 0-0 player-box "finals" the missing-factors study found): a game's result is the ledger's
own settled score (read-only) and / or the ESPN box final; a source counts only if BOTH teams' points are > 0; two
valid sources that disagree -> excluded; no valid source -> excluded. Every exclusion and correction is reported.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

import fm_common as c
import fm_compare as fcmp
import fm_engine_freeze as fez
import fm_features as ff
import fm_model as fmm
import fm_pnl as fp
import numpy as np
import pandas as pd

fw = c.fw
LIBF = c.DATA / "cohort_library_features.parquet"
FRAME = c.DATA / "read3_frame.parquet"
COVERAGE = c.OUT / "read3_coverage.json"
ADD = c.HERE / "addendum_read3_261128.json"
ADD_STAMP = c.HERE / "addendum_read3_261128.sha256"
ADD_REL = "scripts/ncaab_research/total_261128/addendum_read3_261128.json"
STAMP_REL = "scripts/ncaab_research/total_261128/addendum_read3_261128.sha256"
COV_REL = "outputs/ncaab/total_261128/read3_coverage.json"
READ_LOG = c.OUT / "read3_log.jsonl"
RESULT = c.OUT / "read3_result.json"
PER_GAME = c.OUT / "read3_per_game.csv"
LOGGED_PER_GAME = c.OUT / "pnl_per_game.csv"
ARMS = ("A", "B", "C", "D", "D2")
MARKETS = ("total", "spread", "moneyline")
FAMILY = (
    ("total", "acc"),
    ("spread", "acc"),
    ("moneyline", "acc"),
    ("total", "pnl"),
    ("spread", "pnl"),
    ("moneyline", "pnl"),
)
N_MIN_DATES = 10
SWAP_SEEDS = tuple(range(1, 21))


# ============================================================================================ outcome-free build
def d2_predict(x: pd.DataFrame, s2: dict[str, Any]) -> pd.DataFrame:
    er = s2["engine_only_ridge"]
    g = x.copy()
    g["t_pt_l5_r0.8_h30"], g["m_kf_p16_q0.02"], g["n_min_e"] = g["E_total"], g["E_margin"], g["n_min_atlas"]
    out = pd.DataFrame(index=x.index, data={"d2_mean": np.nan, "d2_sd": np.nan, "d2_p": np.nan})
    for m in MARKETS:
        k = (g["market_type"] == m) & g["E_total"].notna() & g["E_margin"].notna()
        if not k.any():
            continue
        h = g[k]
        comp = er["total" if m == "total" else "spread"]
        mean = fez.ridge_predict(comp["ridge"], h)
        s = np.exp(
            np.clip(
                fez.sd_Z(h, mean, "total" if m == "total" else "spread") @ np.asarray(comp["sd_gamma"]), -5, 5
            )
        )
        if m == "moneyline":
            ml = er["moneyline"]
            p = c.ncdf((ml["a"] + mean) / (ml["kappa"] * s))
        else:
            p = c.ncdf((mean - h["price_line"].to_numpy(float)) / s)
        out.loc[k, "d2_mean"], out.loc[k, "d2_sd"], out.loc[k, "d2_p"] = mean, s, p
    return out


def cmd_build(a: argparse.Namespace) -> int:
    s2 = fez.load_spec2()
    x = pd.read_parquet(fp.FRAME)
    lib = pd.read_parquet(LIBF)
    inputs = s2["engine_only_ridge"]["inputs"]
    atlas_built = {"n_h", "n_a", "n_min_e", "neutral", "rest_h", "rest_a", "dso", "month",
                   "t_pt_l5_r0.8_h30", "m_kf_p16_q0.02"}  # fmt: skip
    lib_cols = [k for k in inputs if k not in atlas_built]
    missing = [k for k in lib_cols if k not in lib.columns]
    lib = lib[["pick_id", *[k for k in lib_cols if k in lib.columns]]]
    rev = x["espn_reversed"].astype("boolean").fillna(False).astype(bool).to_numpy()
    neu = x["espn_neutral"].astype("boolean").fillna(False).astype(bool).to_numpy()
    home = np.where(rev, x["espn_away_team_id"].astype(str), x["espn_home_team_id"].astype(str))
    away = np.where(rev, x["espn_home_team_id"].astype(str), x["espn_away_team_id"].astype(str))
    pts = [{"key": r.pick_id, "decision_utc": r.created_at_utc, "game_day": r.game_day, "home_id": h, "away_id": w,
            "neutral": bool(n)} for r, h, w, n in zip(x.itertuples(), home, away, neu, strict=True)]  # fmt: skip
    f = ff.build_points(pts, fmm.load_spec(), a.allow_2027_history, parity=True).set_index("key")
    f = f[["n_h", "n_a", "n_min"]].rename(columns={"n_min": "n_min_atlas"})
    y = x.drop(columns=[k for k in lib_cols if k in x.columns], errors="ignore").merge(
        lib, on="pick_id", how="left"
    )
    y = y.join(f[["n_h", "n_a", "n_min_atlas"]], on="pick_id")
    for k in missing:
        y[k] = np.nan  # imputed with the fit-window median, exactly as validated
    y = pd.concat([y, d2_predict(y, s2)], axis=1)
    y.loc[rev & ~neu, ["d2_mean", "d2_sd", "d2_p"]] = np.nan
    y["side_D2"] = fp.side_from(y["d2_p"].to_numpy(float))
    ask = np.where(y["side_D2"] > 0, y["ask_h"], np.where(y["side_D2"] < 0, y["ask_a"], np.nan)).astype(float)
    y["ask_D2"] = ask
    y.loc[~np.isfinite(ask), "side_D2"] = 0.0
    keep_cols = [k for k in y.columns if not k.startswith(("n1_", "n2_", "n3_", "n4_", "n5_", "n6_", "n9_", "n10_", "n11_",
                                                           "v1_", "v2_", "v3_", "v4_", "v5_", "v6t", "v7r", "v8_"))]  # fmt: skip
    y = y[keep_cols]
    y.to_parquet(FRAME, index=False)
    cov: dict[str, Any] = {"outcome_free": True, "frame_content_sha": fcmp.frame_sha(pd.read_parquet(FRAME)),
                           "library_features_content_sha": fcmp.frame_sha(pd.read_parquet(LIBF)),
                           "pnl_frame_content_sha": fcmp.frame_sha(x), "spec2_sha256": c.json_sha(fez.SPEC2),
                           "inputs_missing_in_2027_build": missing, "parity": f.attrs.get("parity_max_abs_diff"),
                           "markets": {}}  # fmt: skip
    for m in MARKETS:
        z = y[y["market_type"] == m]
        both = (z["side_D2"] != 0) & (z["side_B"] != 0)
        cov["markets"][m] = {"games": len(z), "d2_called": int(z["d2_p"].notna().sum()), "bets_D2": int((z["side_D2"] != 0).sum()),
                             "opposite_D2_vs_B": float((z.loc[both, "side_D2"] != z.loc[both, "side_B"]).mean()) if both.any() else None,
                             "opposite_D2_vs_D": float((z["side_D2"] != z["side_D"]).mean()),
                             "d2_p_quantiles_1_50_99": [float(np.nanquantile(z["d2_p"], q)) for q in (0.01, 0.5, 0.99)]}  # fmt: skip
    c.write_json(COVERAGE, cov)
    for m, v in cov["markets"].items():
        print(m, v)
    print("missing inputs", missing)
    return 0


# ============================================================================================ pin / guard
def build_addendum() -> dict[str, Any]:
    cov = c.read_json(COVERAGE)
    return {
        "id": "ncaab-atlas-fixed-read-261128",
        "spec2_sha256": c.json_sha(fez.SPEC2), "spec1_sha256": c.json_sha(fmm.SPEC_PATH),
        "frame_content_sha": cov["frame_content_sha"], "coverage_sha256": c.json_sha(COVERAGE),
        "cohort": "the same game keys as addenda e29e6632c705 (accuracy) and d1c62d41f4c1 (PnL)",
        "arms": {"A": "served selection", "B": "served side every game", "C": "atlas as pinned (moneyline only)",
                 "D": "atlas engine-only, spec f8e672e28ce1", "D2": "atlas engine-only, spec 10c1cfd8fb70 (improved engine)"},
        "pricing_grading": "as fm_pnl.py (real two-sided ask else ESPN close fair + 1c; fee 0.07 p (1 - p); grade_pick)",
        "finals": "ledger settled score and / or ESPN box final, each valid only if both teams scored > 0; disagreeing "
                  "valid sources or no valid source -> excluded and reported (the 0-0 player-box defect)",
        "accuracy_metrics": ["MAE / RMSE / bias of the margin or total point", "winner-correct", "Brier / log-loss",
                             "SD calibration (inside own 68% / 95%)"],
        "pnl_metrics": ["bets, W-L-P, win rate with date-clustered CI", "break-even", "net U, ROI with date-clustered CI"],
        "family": {"K": len(FAMILY), "members": ["total MAE: D2 vs served", "margin MAE: D2 vs served",
                                                 "win log-loss: D2 vs served", "total PnL per game: D2 - B",
                                                 "spread PnL per game: D2 - B", "moneyline PnL per game: D2 - B"],
                   "correction": "Holm, two-sided; date-clustered bootstrap",
                   "labels": {"INSUFFICIENT-N": f"fewer than {N_MIN_DATES} dates",
                              "accuracy": "IMPROVES-ACCURACY / WORSE (Holm p < 0.05) / NO-DIFFERENCE",
                              "pnl": "BETTER / WORSE (Holm p < 0.05) / NO-DIFFERENCE"}},
        "null_check": {"plumbing": "A-D graded results equal the logged per-game export on every game whose final is "
                                   "unchanged; grade_pick agrees with sign((actual - line) x side)",
                       "orientation": "corr(actual, priced line) > 0.3 for total and spread",
                       "false_positive": "per game swap of D2 and the served prediction / PnL (seeds 1-20); stop if > 10% "
                                         "of seed x member Holm p < 0.05"},
        "days": "all PROVISIONAL (read before by earlier phases); the holdout has been used as a gate several times "
                "this session and is a selection set, not a clean test",
        "read_log": "outputs/ncaab/total_261128/read3_log.jsonl",
        "amendment": {"previous_addendum": "7c5c2ea4fa490738a6a752b480d8b3f18d3c97b849bf38e73e96492edb1a9ee7",
                      "what_happened": "its logged read crashed (KeyError: the frame has no ledger event_id column) "
                                       "after the read line was appended and before any score was printed, scored "
                                       "or written; nothing was seen. Fix: the ledger event id is taken from the "
                                       "pinned full-cohort frame by pick_id. No other change."},
        "coverage": cov["markets"],
    }  # fmt: skip


def cmd_pin(_a: argparse.Namespace) -> int:
    c.write_json(ADD, build_addendum())
    sha = c.json_sha(ADD)
    ADD_STAMP.write_text(f"{sha}  addendum_read3_261128.json\n", encoding="utf-8", newline="\n")
    print(sha)
    return 0


def _git(args: list[str]) -> bool:
    return subprocess.run(["git", *args], cwd=c.REPO, capture_output=True, check=False).returncode == 0


def guard(git: Any = _git) -> str:
    sha = c.json_sha(ADD)
    if sha != ADD_STAMP.read_text(encoding="utf-8").split()[0]:
        c.refuse("read-3 addendum differs from its stamp")
    a = c.read_json(ADD)
    if a["spec2_sha256"] != c.json_sha(fez.SPEC2) or a["spec1_sha256"] != c.json_sha(fmm.SPEC_PATH):
        c.refuse("a spec changed after the pin")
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
        c.refuse("the one read-3 for this addendum is already logged")
    c.append_jsonl(p, [{"addendum_sha256": sha, "read_at_utc": c.utc_now().isoformat(timespec="seconds"),
                        "fm_read3_py_sha256": fw.sha_file(Path(__file__))}])  # fmt: skip


# ============================================================================================ finals
def ledger_scores(event_ids: list[str]) -> dict[str, tuple[float, float]]:
    """(home, away) points from the ledger's own settled NCAAB rows (read-only; ledger orientation)."""
    conn = fw._connect_ro(fw.DEFAULT_LEDGER)
    out: dict[str, set[tuple[float, float]]] = {}
    try:
        q = ("SELECT event_id, json_extract(decision_payload_json, '$.home_score'), json_extract(decision_payload_json, "
             "'$.away_score') FROM ledger_records WHERE sport = 'ncaab' AND status = 'settled' AND event_id IN "
             f"({', '.join('?' for _ in event_ids)})")  # fmt: skip
        for e, h, a in conn.execute(q, event_ids).fetchall():
            hh, aa = fw._float(h), fw._float(a)
            if hh is not None and aa is not None:
                out.setdefault(str(e), set()).add((hh, aa))
    finally:
        conn.close()
    return {e: next(iter(v)) for e, v in out.items() if len(v) == 1}


def validated_join(x: pd.DataFrame, opt_in: bool) -> tuple[pd.DataFrame, dict[str, Any]]:
    full = pd.read_parquet(fcmp.FRAME)[["pick_id", "event_id"]].drop_duplicates("pick_id")
    x = x.merge(full.rename(columns={"event_id": "ledger_event_id"}), on="pick_id", how="left")
    j, _st = fw.join_outcomes(x, fw.index_final_scores(x["game_day"].max()), opt_in)
    led = ledger_scores(sorted({str(e) for e in x["ledger_event_id"].dropna()}))
    src, rep = [], {"espn_zero_or_empty": [], "conflict": [], "no_valid_final": [], "from_ledger_only": 0, "both_agree": 0,
                    "espn_only": 0}  # fmt: skip
    hp, ap = [], []
    for r in j.itertuples():
        e_ok = np.isfinite(r.pts_home) and np.isfinite(r.pts_away) and r.pts_home > 0 and r.pts_away > 0
        lv = led.get(str(r.ledger_event_id))
        l_ok = lv is not None and lv[0] > 0 and lv[1] > 0
        tag = f"{r.game_day} {r.away_team} @ {r.home_team} ({r.market_type})"
        if np.isfinite(r.pts_home) and not e_ok:
            rep["espn_zero_or_empty"].append(tag)
        if e_ok and l_ok and (r.pts_home, r.pts_away) != (lv[0], lv[1]):
            rep["conflict"].append(tag)
            hp.append(np.nan), ap.append(np.nan), src.append("conflict")
        elif e_ok:
            hp.append(r.pts_home), ap.append(r.pts_away)
            src.append("espn+ledger" if l_ok else "espn")
            rep["both_agree" if l_ok else "espn_only"] += 1
        elif l_ok:
            hp.append(lv[0]), ap.append(lv[1]), src.append("ledger")
            rep["from_ledger_only"] += 1
        else:
            hp.append(np.nan), ap.append(np.nan), src.append("none")
            rep["no_valid_final"].append(tag)
    j = j.copy()
    j["pts_home"], j["pts_away"], j["final_source"] = hp, ap, src
    j["actual_margin"], j["actual_total"] = j["pts_home"] - j["pts_away"], j["pts_home"] + j["pts_away"]
    return j, rep


# ============================================================================================ scoring
def acc_block(y: pd.DataFrame, m: str) -> dict[str, Any]:
    from scipy import stats

    out: dict[str, Any] = {"games": len(y), "dates": int(y["game_day"].nunique())}
    if m == "moneyline":
        o = np.where(y["actual_margin"] > 0, 1.0, np.where(y["actual_margin"] < 0, 0.0, np.nan))
        k = ~np.isnan(o)
        for name, col in (("served", "p_served"), ("atlas_line", "atlas_prob"), ("D", "d_p"), ("D2", "d2_p")):
            p = y[col].to_numpy(float)[k]
            out[name] = {"log_loss": float(c.logloss(p, o[k]).mean()), "brier": float(((p - o[k]) ** 2).mean()),
                         "winner_correct_pct": float(100 * ((p > 0.5) == (o[k] == 1)).mean())}  # fmt: skip
        return out
    act = y["actual_total" if m == "total" else "actual_margin"].to_numpy(float)
    for name, mu, sd, t8 in (("served", "mu", "scale", m == "spread"), ("atlas_line", "atlas_point", "atlas_sd", False),
                             ("D", "d_mean", "d_sd", False), ("D2", "d2_mean", "d2_sd", False)):  # fmt: skip
        mm, ss = y[mu].to_numpy(float), y[sd].to_numpy(float)
        e = act - mm
        z = e / ss
        u = stats.t.cdf(z, 8) if t8 else stats.norm.cdf(z)
        rec = {"mae": float(np.abs(e).mean()), "rmse": float(np.sqrt((e**2).mean())), "bias": float(e.mean()),
               "inside_68": float(((u > 0.16) & (u < 0.84)).mean()), "inside_95": float(((u > 0.025) & (u < 0.975)).mean())}  # fmt: skip
        if m == "spread":
            w = (act != 0) & (mm != 0)
            rec["winner_correct_pct"] = float(100 * ((act[w] > 0) == (mm[w] > 0)).mean())
        out[name] = rec
    return out


def acc_diff(y: pd.DataFrame, m: str, swap: np.random.Generator | None = None) -> dict[str, Any]:
    if m == "moneyline":
        o = np.where(y["actual_margin"] > 0, 1.0, np.where(y["actual_margin"] < 0, 0.0, np.nan))
        k = ~np.isnan(o)
        a, b = (
            c.logloss(y["p_served"].to_numpy(float)[k], o[k]),
            c.logloss(y["d2_p"].to_numpy(float)[k], o[k]),
        )
        days = y["game_day"].to_numpy()[k]
    else:
        act = y["actual_total" if m == "total" else "actual_margin"].to_numpy(float)
        a, b = np.abs(act - y["mu"].to_numpy(float)), np.abs(act - y["d2_mean"].to_numpy(float))
        days = y["game_day"].to_numpy()
    if swap is not None:
        k2 = swap.random(len(a)) < 0.5
        a, b = np.where(k2, b, a), np.where(k2, a, b)
    return c.boot_day(days, a - b)


def pnl_diff(
    y: pd.DataFrame, gd2: pd.DataFrame, gb: pd.DataFrame, swap: np.random.Generator | None = None
) -> dict:
    pa, pb = fp.per_game(y, gd2).to_numpy(), fp.per_game(y, gb).to_numpy()
    if swap is not None:
        k = swap.random(len(pa)) < 0.5
        pa, pb = np.where(k, pb, pa), np.where(k, pa, pb)
    return c.boot_day(y["game_day"].to_numpy(), pa - pb)


def family(j: pd.DataFrame, graded: dict, swap: np.random.Generator | None = None) -> list[dict[str, Any]]:
    import core

    rows = []
    for m, kind in FAMILY:
        y = j[(j["market_type"] == m) & j["pts_home"].notna() & j["d2_mean"].notna()].reset_index(drop=True)
        b = acc_diff(y, m, swap) if kind == "acc" else pnl_diff(y, graded[(m, "D2")], graded[(m, "B")], swap)
        rows.append({"market": m, "kind": kind, "point": b["point"], "ci95": b["ci95"], "p_two_sided": b["p_two_sided"],
                     "n_days": b["n_days"], "n": b["n"]})  # fmt: skip
    for r, h in zip(rows, core.holm([r["p_two_sided"] for r in rows]), strict=True):
        r["holm_p"] = h
        if r["n_days"] < N_MIN_DATES:
            r["label"] = "INSUFFICIENT-N"
        elif h < 0.05:
            r["label"] = (
                ("IMPROVES-ACCURACY" if r["point"] > 0 else "WORSE")
                if r["kind"] == "acc"
                else ("BETTER" if r["point"] > 0 else "WORSE")
            )
        else:
            r["label"] = "NO-DIFFERENCE"
    return rows


def per_game_rows(j: pd.DataFrame, graded: dict) -> pd.DataFrame:
    import fm_pnl_export as fx

    names = fx.short_names()
    rows = []
    for r in j.itertuples():
        m = r.market_type
        rec: dict[str, Any] = {"market": m, "date": r.game_day,
                               "game": f"{names.get(fw.norm_name(r.away_team), r.away_team)} @ {names.get(fw.norm_name(r.home_team), r.home_team)}",
                               "line": None if m == "moneyline" else r.price_line, "price_basis": r.price_basis,
                               "final": None if pd.isna(r.pts_home) else f"{int(r.pts_away)}-{int(r.pts_home)}",
                               "final_source": r.final_source,
                               "actual": None if pd.isna(r.pts_home) else (r.actual_total if m == "total" else r.actual_margin),
                               "served_mean": r.mu if m != "moneyline" else None, "D2_mean": r.d2_mean}  # fmt: skip
        p_home = {
            "A": r.p_served,
            "B": r.p_served,
            "C": r.atlas_prob if m == "moneyline" else np.nan,
            "D": r.d_p,
            "D2": r.d2_p,
        }
        for arm in ARMS:
            s = getattr(r, f"side_{arm}")
            g = graded[(m, arm)]
            hit = g[g["pick_id"] == r.pick_id]
            ph = p_home[arm]
            rec[f"{arm}_side"] = fx.side_label(m, s)
            rec[f"{arm}_p_side_pct"] = None if s == 0 or pd.isna(ph) else 100 * (ph if s > 0 else 1 - ph)
            rec[f"{arm}_price_pct"] = None if s == 0 else 100 * getattr(r, f"ask_{arm}")
            if len(hit):
                w = hit["won"].iloc[0]
                rec[f"{arm}_result"] = "P" if pd.isna(w) else ("W" if w == 1 else "L")
                rec[f"{arm}_net_u"] = float(hit["pnl"].iloc[0])
            else:
                rec[f"{arm}_result"] = "no bet" if s == 0 else "excluded"
                rec[f"{arm}_net_u"] = None
        rows.append(rec)
    return pd.DataFrame(rows).sort_values(["market", "date", "game"]).reset_index(drop=True)


def plumbing(pg: pd.DataFrame) -> dict[str, Any]:
    old = pd.read_csv(LOGGED_PER_GAME)
    key = ["market", "date", "game"]
    mrg = pg.merge(old, on=key, suffixes=("", "_old"))
    same = mrg["final"].astype(str) == mrg["final_old"].astype(str)
    bad = 0
    for arm in ("A", "B", "C", "D"):
        a = mrg.loc[same, f"{arm}_result"].astype(str).str.replace("ungraded", "excluded")
        b = mrg.loc[same, f"{arm}_result_old"].astype(str).str.replace("ungraded", "excluded")
        bad += int((a != b).sum())
        u1, u2 = mrg.loc[same, f"{arm}_net_u"].fillna(0.0), mrg.loc[same, f"{arm}_net_u_old"].fillna(0.0)
        bad += int((np.abs(u1 - u2) > 1e-6).sum())
    return {"rows_compared": int(same.sum()), "rows_final_changed": int((~same).sum()), "mismatches": bad,
            "changed": mrg.loc[~same, [*key, "final_old", "final"]].to_dict("records")}  # fmt: skip


def cmd_read(a: argparse.Namespace) -> int:
    fw.require_opt_in(a.allow_2027_outcomes, "2026-27 target-game outcomes (fixed atlas read)")
    sha = guard()
    append_read_line(sha)
    x = pd.read_parquet(FRAME)
    j, rep = validated_join(x, True)
    graded = {(m, arm): fp.grade(j[j["market_type"] == m], arm) for m in MARKETS for arm in ARMS}
    res: dict[str, Any] = {"addendum_sha256": sha, "finals": rep, "accuracy": {}, "pnl": {}}
    for m in MARKETS:
        y = j[(j["market_type"] == m) & j["pts_home"].notna()].reset_index(drop=True)
        res["accuracy"][m] = acc_block(y[y["d2_mean"].notna()], m)
        res["pnl"][m] = {arm: {b: fp.stats(graded[(m, arm)] if b == "combined" else graded[(m, arm)][graded[(m, arm)]["price_basis"] == b])
                               for b in ("combined", "real_ask", "proxy")} for arm in ARMS}  # fmt: skip
    res["family"] = family(j, graded)
    pg = per_game_rows(j, graded)
    pg.to_csv(PER_GAME, index=False, lineterminator="\n", float_format="%.4f")
    pl = plumbing(pg)
    corr = {}
    for m in ("total", "spread"):
        y = j[(j["market_type"] == m) & j["pts_home"].notna()]
        corr[m] = float(
            np.corrcoef(y["actual_total" if m == "total" else "actual_margin"], y["price_line"])[0, 1]
        )
    swaps = [[f"{r['market']}:{r['kind']}" for r in family(j, graded, np.random.default_rng(3000 + s)) if r["holm_p"] < 0.05]
             for s in SWAP_SEEDS]  # fmt: skip
    share = sum(len(s) for s in swaps) / (len(SWAP_SEEDS) * len(FAMILY))
    res["null_check"] = {"plumbing": pl, "orientation_corr": corr, "swap_share_holm_sig": share,
                         "stop": pl["mismatches"] > 0 or min(corr.values()) <= 0.3 or share > 0.10}  # fmt: skip
    c.write_json(RESULT, res)
    print(
        "read logged",
        sha[:12],
        "null STOP" if res["null_check"]["stop"] else "null ok",
        json.dumps(rep)[:400],
    )
    for r in res["family"]:
        print(r)
    return 0


RECHECK = c.OUT / "read3_plumbing_recheck.json"
GAMES_DOC = c.REPO / "outputs" / "ncaab" / "ncaab_atlas_fixed_games_261128.md"
ARM_NAME = {
    "A": "A served",
    "B": "B prod every game",
    "C": "C atlas pinned",
    "D": "D old engine",
    "D2": "D2 fixed engine",
}


def cmd_recheck(_a: argparse.Namespace) -> int:
    """The in-read plumbing check compared full-precision net U with the logged CSV's 4-decimal values, so every
    non-round PnL counted as a mismatch and the null check flagged STOP. Recompute it from the two saved per-game CSVs
    at their common precision (no outcome is re-joined)."""
    new, old = pd.read_csv(PER_GAME), pd.read_csv(LOGGED_PER_GAME)
    m = new.merge(old, on=["market", "date", "game"], suffixes=("", "_old"))
    same = m["final"].astype(str) == m["final_old"].astype(str)
    out: dict[str, Any] = {
        "rows_compared": int(same.sum()),
        "rows_final_changed": int((~same).sum()),
        "arms": {},
    }
    for arm in ("A", "B", "C", "D"):
        r1 = m.loc[same, f"{arm}_result"].astype(str).replace({"ungraded": "excluded"})
        r2 = m.loc[same, f"{arm}_result_old"].astype(str).replace({"ungraded": "excluded"})
        du = (m.loc[same, f"{arm}_net_u"].fillna(0) - m.loc[same, f"{arm}_net_u_old"].fillna(0)).abs()
        out["arms"][arm] = {
            "result_mismatches": int((r1 != r2).sum()),
            "net_u_mismatches_gt_1e-4": int((du > 1e-4).sum()),
        }
    out["clean"] = all(
        v["result_mismatches"] == 0 and v["net_u_mismatches_gt_1e-4"] == 0 for v in out["arms"].values()
    )
    c.write_json(RECHECK, out)
    print(out)
    return 0


def _u(x: Any) -> str:
    return "" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:+.2f}"


def _f(x: Any, nd: int = 1) -> str:
    return "" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def _cell(r: pd.Series, arm: str) -> str:
    if r[f"{arm}_side"] == "-":
        return "no bet"
    return (f"{r[f'{arm}_side']} {_f(r[f'{arm}_p_side_pct'], 0)}% @{_f(r[f'{arm}_price_pct'], 0)}c "
            f"{r[f'{arm}_result']} {_u(r[f'{arm}_net_u'])}")  # fmt: skip


def cmd_render(_a: argparse.Namespace) -> int:
    pg = pd.read_csv(PER_GAME)
    arms = ARMS
    L = ["# ncaab-atlas (fixed engine) vs production: every game, side by side, 2026-11-28", "",
         ("Written for Vincent. DESCRIPTIVE: the games behind the one logged read under addendum `54da960d140e` "
         "(`ncaab_atlas_fixed_261128.md`), from `outputs/ncaab/total_261128/read3_per_game.csv`. Arm cells: side, the "
         "model's probability for that side, price paid in cents, W/L/P, net U (flat 1U of cost at ask + fee). "
         "Spread line = home margin to beat; final = away-home. Finals: ledger settled score and / or ESPN box, both "
         "teams > 0 (three 0-0 player-box 'finals' replaced by the ledger score). Every day PROVISIONAL."), ""]  # fmt: skip
    for m in MARKETS:
        x = pg[pg["market"] == m]
        L += [f"## {m.capitalize()}", ""]
        opp = x[(x["B_side"] != "-") & (x["D2_side"] != "-") & (x["B_side"] != x["D2_side"])]
        g = opp[opp["B_result"].isin(["W", "L", "P"])]
        L += [f"### Fixed atlas engine (D2) and production (B) on opposite sides: {len(opp)} games", "",
              (f"Production right on **{int((g['B_result'] == 'W').sum())}**, fixed atlas on "
              f"**{int((g['D2_result'] == 'W').sum())}**, pushes {int((g['B_result'] == 'P').sum())}. Net U here: production "
              f"{_u(g['B_net_u'].sum())}, fixed atlas {_u(g['D2_net_u'].sum())}."), "",
              "| Date | Game | Line | Price | Final | Actual | Production mean | Atlas D2 mean | Production (B) | Atlas D2 | Right |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for _i, r in opp.iterrows():
            right = {"W": "production", "L": "atlas", "P": "push"}.get(r["B_result"], "excluded")
            L.append(f"| {r['date'][5:]} | {r['game']} | {_f(r['line'])} | {r['price_basis']} | {r['final'] if isinstance(r['final'], str) else ''} | "
                     f"{_f(r['actual'], 0)} | {_f(r['served_mean'])} | {_f(r['D2_mean'])} | {_cell(r, 'B')} | {_cell(r, 'D2')} | {right} |")  # fmt: skip
        L += ["", "### Cumulative net U by date (flat 1U)", "", "| Date | Games | " + " | ".join(ARM_NAME[a] for a in arms) + " |",
              "|---|---|" + "---|" * len(arms)]  # fmt: skip
        cum = dict.fromkeys(arms, 0.0)
        for d, gg in x.groupby("date"):
            for a in arms:
                cum[a] += float(gg[f"{a}_net_u"].fillna(0).sum())
            L.append(
                f"| {d[5:]} | {len(gg)} | "
                + " | ".join("no bets" if (x[f"{a}_side"] == "-").all() else _u(cum[a]) for a in arms)
                + " |"
            )
        L += ["", f"### Every game ({len(x)})", "",
              "| Date | Game | Line | Price | Final | Actual | " + " | ".join(ARM_NAME[a] for a in arms) + " |",
              "|---|---|---|---|---|---|" + "---|" * len(arms)]  # fmt: skip
        for _i, r in x.iterrows():
            L.append(f"| {r['date'][5:]} | {r['game']} | {_f(r['line'])} | {r['price_basis']} | "
                     f"{r['final'] if isinstance(r['final'], str) else 'no final'} | {_f(r['actual'], 0)} | "
                     + " | ".join(_cell(r, a) for a in arms) + " |")  # fmt: skip
        L.append("")
    GAMES_DOC.write_text("\n".join(L), encoding="utf-8", newline="\n")
    print(GAMES_DOC, len(pg))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build").add_argument("--allow-2027-history", action="store_true")
    sub.add_parser("pin")
    sub.add_parser("read").add_argument("--allow-2027-outcomes", action="store_true")
    sub.add_parser("recheck")
    sub.add_parser("render")
    a = p.parse_args(argv)
    return {
        "build": cmd_build,
        "pin": cmd_pin,
        "read": cmd_read,
        "recheck": cmd_recheck,
        "render": cmd_render,
    }[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
