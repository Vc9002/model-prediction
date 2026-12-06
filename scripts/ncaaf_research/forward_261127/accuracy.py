"""quick-261127-fwd-ncaaf-forward-read, addendum-3: an ACCURACY-ONLY read of settled 2026 games.

Operator (2026-11-27, verbatim): "we are not trying to beat the market, we are trying to be more accurate with
predicting result". No PnL, no market quote, no ask, no fee.

``proxy``       prior-season only: per-row SD and week / date design effects of every family paired difference on
                the phase-1 holdout window (2024-09-08..2026-01-20, read before), to size the outcome-free MDE.
``rule``        addendum-3 rule_forward_accuracy_261127.json + sha256 stamp (before the read).
``verify-pin``  recompute the addendum-3 sha256.
``coverage``    OUTCOME-FREE: n per metric on the 2026 cohort and the MDE of each family member.
``dryrun``      the whole pipeline on synthetic outcomes into a scratch dir (no read log).
``run``         --opt-in <token>: ONE logged read under addendum-3 (its own read_log entry).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import itertools

import pnl

fw = pnl.fw
fc = fw.fc
nc = fc.nc
REPO = fw.REPO
OUT = fw.OUT
PROXY = OUT / "acc_proxy.json"
ACC_COVERAGE = OUT / "acc_coverage.json"
ACC_RESULT = OUT / "acc_result.json"
ACC_CARD = OUT / "acc_card.md"
V5_CLOSE_CACHE = fw.DATA / "v5_2026_close.jsonl"
RULE_PATH = HERE / "rule_forward_accuracy_261127.json"
RULE_SHA_PATH = HERE / "rule_forward_accuracy_261127.sha256"
K = 5
ALPHA = 0.05
POWER_Z = 0.8416212335729143
MIN_N = 100
SMALLEST = {"mae": 0.25, "brier": 0.0043}
FAMILY = {
    "K1_v71_vs_v52_margin_mae": ("margin_abs", "v52", "A", "mae"),
    "K2_v71_vs_v52_total_mae": ("total_abs", "v52", "A", "mae"),
    "K3_v6_vs_v71_cover_brier": ("cover_brier", "A", "V6", "brier"),
    "K4_v5_vs_v71_margin_mae": ("margin_abs", "A", "V5", "mae"),
    "K5_v7_vs_v71_total_mae": ("total_abs", "A", "V7", "mae"),
}  # name -> (loss, comparator, candidate, effect kind); paired diff = loss(comparator) - loss(candidate)


def zq(q: float) -> float:
    return fc.z(q)


def mde(n: int, sd: float, deff: float) -> float:
    if n <= 0:
        return math.inf
    return (zq(1 - ALPHA / (2 * K)) + POWER_Z) * sd * deff / math.sqrt(n)


# ================================================================================================ predictions
def apply_v6_vec(v6: Mapping[str, Any], market: str, p: np.ndarray) -> np.ndarray:
    c = v6[market]
    q = np.nan_to_num(np.asarray(p, float), nan=0.5)
    return fc.apply_beta(c["beta"], q) if "beta" in c else pnl.iso_apply(c["isotonic"], q)


def ml_metrics(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    q = np.clip(p, 1e-9, 1 - 1e-9)
    return -(y * np.log(q) + (1 - y) * np.log(1 - q))


def predict_block(
    rows: Sequence[Mapping[str, Any]],
    pr: Mapping[str, Any],
    v6: Mapping[str, Any],
    heads: Mapping[str, Any],
    closes: Mapping[str, Mapping],
) -> dict[str, np.ndarray]:
    """Every candidate's predictions for ``rows`` from one arm's v7.1 probabilities, V6 calibrators and heads."""
    n = len(rows)
    hsl = np.array([(closes.get(str(r["event_id"])) or {}).get("hsl") for r in rows], dtype=float)
    tcl = np.array([(closes.get(str(r["event_id"])) or {}).get("total") for r in rows], dtype=float)
    mu, tot, ph = np.asarray(pr["mu"], float), np.asarray(pr["tot"], float), np.asarray(pr["p_home"], float)
    pc = np.array([fc.cover_prob(pr["pmf"][i], -hsl[i]) if np.isfinite(hsl[i]) else np.nan for i in range(n)])
    po = np.array([fc.over_prob(pr["tpmf"][i], tcl[i]) if np.isfinite(tcl[i]) else np.nan for i in range(n)])
    out: dict[str, np.ndarray] = {
        "mu": mu,
        "tot": tot,
        "p_home": ph,
        "p_cover": pc,
        "p_over": po,
    }
    out["V6_p_cover"] = np.where(np.isfinite(pc), apply_v6_vec(v6, "spread", pc), np.nan)
    out["V6_p_over"] = np.where(np.isfinite(po), apply_v6_vec(v6, "total", po), np.nan)
    out["V6_p_home"] = apply_v6_vec(v6, "moneyline", ph)
    x5 = pnl.feature_matrix("V5", rows, mu, heads["a_spread"]["cols"])
    out["V5_mu"] = mu + pnl.head_predict(heads["a_spread"], x5)
    x5m = pnl.feature_matrix("V5", rows, mu, heads["a_moneyline"]["cols"])
    adj_m = pnl.head_predict(heads["a_moneyline"], x5m)
    out["V5_p_home"] = np.array(
        [pnl.shift(float(ph[i]), float(adj_m[i]), float(pr["sd"][i])) for i in range(n)]
    )
    x7 = pnl.feature_matrix("V7", rows, mu, heads["a_total"]["cols"])
    out["V7_tot"] = tot + pnl.head_predict(heads["a_total"], x7)
    cm = -hsl
    xb = np.column_stack([mu - cm, pnl.feature_matrix("V5", rows, mu, heads["b_spread"]["cols"])])
    out["V5b_mu"] = np.where(
        np.isfinite(cm), cm + pnl.head_predict(heads["b_spread"], np.nan_to_num(xb)), np.nan
    )
    xt = np.column_stack([tot - tcl, pnl.feature_matrix("V7", rows, mu, heads["b_total"]["cols"])])
    out["V7b_tot"] = np.where(
        np.isfinite(tcl), tcl + pnl.head_predict(heads["b_total"], np.nan_to_num(xt)), np.nan
    )
    out["close_mu"], out["close_tot"] = cm, tcl
    return out


def v52_block(
    rows: Sequence[Mapping[str, Any]], v5: Mapping[str, Mapping[str, Any]]
) -> dict[str, np.ndarray]:
    """Served v5.2 (v5 engine mean / P(home win) / cover at the close; v5.2's total-probability shrink on over)."""
    import baseline as b

    slope = float(json.loads(b.V52_ARTIFACT.read_text(encoding="utf-8"))["total_probability_logit_slope"])

    def g(r: Mapping[str, Any], k: str) -> float:
        v = (v5.get(str(r["event_id"])) or {}).get(k)
        return math.nan if v is None else float(v)

    out = {
        "mu": np.array([g(r, "v5_mu") for r in rows]),
        "tot": np.array([g(r, "v5_tot") for r in rows]),
        "p_home": np.array([g(r, "v5_p_home_win") for r in rows]),
    }
    pc, po = [], []
    for r in rows:
        x = v5.get(str(r["event_id"])) or {}
        hc, ac = x.get("v5_p_home_cover"), x.get("v5_p_away_cover")
        pc.append(hc / (hc + ac) if hc is not None and (hc + ac) > 0 else math.nan)
        ov, un = x.get("v5_p_over"), x.get("v5_p_under")
        po.append(b.shrink_over(ov, un, slope) if ov is not None and (ov + un) > 0 else math.nan)
    out["p_cover"], out["p_over"] = np.array(pc), np.array(po)
    return out


def v5_close_cache(prep: fw.Prep, workers: int = 2) -> dict[str, dict[str, Any]]:
    """v5 engine on the 2026 cohort WITH the ESPN closes (cover / over probabilities); outcome-free, cached."""
    from concurrent.futures import ProcessPoolExecutor

    if V5_CLOSE_CACHE.exists():
        return {r["event_id"]: r for r in fc._jsonl(V5_CLOSE_CACHE)}
    rows = [dict(r) for r in prep.meta.values()]
    for r in rows:
        if set(r) & fc.OUTCOME_KEYS:
            raise nc.PriorSeasonGuardError("outcome field in a 2026 v5 input row")
    closes = {e: {"hsl": c.get("hsl"), "total": c.get("total")} for e, c in prep.closes.items()}
    chunks = [rows[i::workers] for i in range(workers)]
    out: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for _, part in pool.map(
            fw._b()._v5_worker, [(2026 * 100 + i, c, closes) for i, c in enumerate(chunks)]
        ):
            out.extend(part)
    out.sort(key=lambda x: x["event_id"])
    nc.write_jsonl(V5_CLOSE_CACHE, out)
    return {r["event_id"]: r for r in out}


# ================================================================================================ losses
def losses(
    pred: Mapping[str, np.ndarray],
    ym: np.ndarray,
    yt: np.ndarray,
    hsl: np.ndarray,
    tcl: np.ndarray,
    *,
    mu: str = "mu",
    tot: str = "tot",
    ph: str = "p_home",
    pc: str = "p_cover",
    po: str = "p_over",
) -> dict[str, np.ndarray]:
    """Per-game losses (NaN = not in the metric): margin / total absolute and squared error; ML Brier, log-loss,
    accuracy (no ties in CFB); cover and over Brier / log-loss / accuracy at the ESPN close, pushes excluded."""
    out: dict[str, np.ndarray] = {}
    if mu in pred:
        e = ym - pred[mu]
        out["margin_abs"], out["margin_sq"], out["margin_err"] = np.abs(e), e * e, e
    if tot in pred:
        e = yt - pred[tot]
        out["total_abs"], out["total_sq"], out["total_err"] = np.abs(e), e * e, e
    yw = (ym > 0).astype(float)
    if ph in pred:
        p = pred[ph]
        ok = np.isfinite(p) & (ym != 0)
        out["ml_brier"] = np.where(ok, (p - yw) ** 2, np.nan)
        out["ml_logloss"] = np.where(ok, ml_metrics(np.nan_to_num(p, nan=0.5), yw), np.nan)
        out["ml_wrong"] = np.where(ok, ((p > 0.5) != (yw > 0.5)).astype(float), np.nan)
    res = ym + hsl
    yc = (res > 0).astype(float)
    if pc in pred:
        p = pred[pc]
        ok = np.isfinite(p) & np.isfinite(res) & (res != 0)
        out["cover_brier"] = np.where(ok, (p - yc) ** 2, np.nan)
        out["cover_logloss"] = np.where(ok, ml_metrics(np.nan_to_num(p, nan=0.5), yc), np.nan)
        out["cover_wrong"] = np.where(ok, ((p > 0.5) != (yc > 0.5)).astype(float), np.nan)
    rt = yt - tcl
    yo = (rt > 0).astype(float)
    if po in pred:
        p = pred[po]
        ok = np.isfinite(p) & np.isfinite(rt) & (rt != 0)
        out["over_brier"] = np.where(ok, (p - yo) ** 2, np.nan)
        out["over_logloss"] = np.where(ok, ml_metrics(np.nan_to_num(p, nan=0.5), yo), np.nan)
    return out


CANDIDATES = {
    # label -> (source, field remap) ; source: "A" / "B" / "v52" arm predictions
    "v52": ("v52", {}),
    "A": ("A", {}),
    "B": ("B", {}),
    "V6": ("A", {"pc": "V6_p_cover", "po": "V6_p_over", "ph": "V6_p_home"}),
    "V6_B": ("B", {"pc": "V6_p_cover", "po": "V6_p_over", "ph": "V6_p_home"}),
    "V5": ("A", {"mu": "V5_mu", "ph": "V5_p_home"}),
    "V5_B": ("B", {"mu": "V5_mu", "ph": "V5_p_home"}),
    "V7": ("A", {"tot": "V7_tot"}),
    "V7_B": ("B", {"tot": "V7_tot"}),
    "V5b": ("A", {"mu": "V5b_mu"}),
    "V7b": ("A", {"tot": "V7b_tot"}),
    "close": ("A", {"mu": "close_mu", "tot": "close_tot"}),
}


def candidate_losses(preds: Mapping[str, Mapping[str, np.ndarray]], ym, yt, hsl, tcl) -> dict[str, dict]:
    out = {}
    for lab, (src, remap) in CANDIDATES.items():
        p = dict(preds[src])
        kw = {k: v for k, v in remap.items()}
        if lab == "close":
            p = {"mu": preds["A"]["close_mu"], "tot": preds["A"]["close_tot"]}
            out[lab] = losses(p, ym, yt, hsl, tcl)
            continue
        if lab in ("V5b", "V7b"):
            key = "mu" if lab == "V5b" else "tot"
            out[lab] = losses({key: preds[src][remap[key]]}, ym, yt, hsl, tcl)
            continue
        if lab in ("V7", "V7_B"):
            out[lab] = losses({"tot": preds[src]["V7_tot"]}, ym, yt, hsl, tcl)
            continue
        out[lab] = losses(p, ym, yt, hsl, tcl, **kw)
    # a candidate keeps only the metrics it changes (V6: probabilities; V5: margin and moneyline)
    keep = {
        "V6": ("ml_", "cover_", "over_"),
        "V6_B": ("ml_", "cover_", "over_"),
        "V5": ("margin_", "ml_"),
        "V5_B": ("margin_", "ml_"),
    }
    for lab, pre in keep.items():
        out[lab] = {k: v for k, v in out[lab].items() if k.startswith(pre)}
    return out


# ================================================================================================ statistics
def paired_stats(d: np.ndarray, weeks: np.ndarray, dates: np.ndarray, games: np.ndarray) -> dict[str, Any]:
    ok = np.isfinite(d)
    d, weeks, dates, games = d[ok], weeks[ok], dates[ok], games[ok]
    if len(d) < 2:
        return {"n": len(d)}
    s = fc.summarise(d, weeks, two_sided=True, alpha=0.05)
    s["ci95_date"] = fc.summarise(d, dates, two_sided=True, alpha=0.05)["ci95"]
    s["ci95_game"] = fc.summarise(d, games, two_sided=True, alpha=0.05)["ci95"]
    return s


def label(est: float, p_adj: float, n: int, mde_v: float, smallest: float) -> str:
    if n >= MIN_N and p_adj < ALPHA:
        return "IMPROVES-ACCURACY" if est > 0 else "WORSE"
    if n < MIN_N or mde_v > smallest:
        return "INSUFFICIENT-N"
    return "NO-DIFFERENCE"


def calib_bins(
    p: np.ndarray, y: np.ndarray, edges: Sequence[float] = tuple(np.linspace(0, 1, 11))
) -> list[dict]:
    ok = np.isfinite(p) & np.isfinite(y)
    p, y = p[ok], y[ok]
    out = []
    for lo, hi in itertools.pairwise(edges):
        m = (p >= lo) & ((p < hi) if hi < 1 else (p <= hi))
        if m.sum():
            out.append(
                {
                    "bin": f"{lo:.1f}-{hi:.1f}",
                    "n": int(m.sum()),
                    "mean_pred_pct": 100 * float(p[m].mean()),
                    "realised_pct": 100 * float(y[m].mean()),
                }
            )
    return out


# ================================================================================================ proxy (prior)
def cmd_proxy(_: argparse.Namespace) -> int:
    """Per-row SD and design effects of each family paired difference on the phase-1 holdout (prior seasons)."""
    ev = pnl._ev()
    fr = ev.load_frame()
    outcomes, join_audit = nc.join_outcomes(fr.event_id.tolist())
    ym = np.array([outcomes[e]["margin"] for e in fr.event_id], dtype=float)
    yt = np.array([outcomes[e]["total"] for e in fr.event_id], dtype=float)
    base = fr.base
    ho = fr.window == "holdout"
    frozen = json.loads(pnl.HEADS.read_text(encoding="utf-8"))["heads"]
    h5, h7 = frozen["a_spread:V5"]["head"], frozen["a_total:V7"]["head"]
    mu, tot = base["v71_mu"].to_numpy(float), base["v71_tot"].to_numpy(float)
    v5mu, v5tot = base["v5_mu"].to_numpy(float), base["v5_tot"].to_numpy(float)
    mu5 = mu + pnl.head_predict(h5, fr.x[h5["cols"]].to_numpy(float))
    tot7 = tot + pnl.head_predict(h7, fr.x[h7["cols"]].to_numpy(float))
    hsl = -base["close_home_margin"].to_numpy(float)
    p0 = base["v71_p_home_cover"].to_numpy(float)
    cal = json.loads(fw.RULE_PATH.read_text(encoding="utf-8"))["frozen_fits"]["v6_beta_calibrator"]
    p1 = fc.apply_beta(
        (cal["coef_log_p"], cal["coef_neg_log_1mp"], cal["intercept"]), np.nan_to_num(p0, nan=0.5)
    )
    res = ym + hsl
    yc = (res > 0).astype(float)
    okc = np.isfinite(p0) & np.isfinite(res) & (res != 0)
    diffs = {
        "K1_v71_vs_v52_margin_mae": np.abs(ym - v5mu) - np.abs(ym - mu),
        "K2_v71_vs_v52_total_mae": np.abs(yt - v5tot) - np.abs(yt - tot),
        "K3_v6_vs_v71_cover_brier": np.where(okc, (p0 - yc) ** 2 - (p1 - yc) ** 2, np.nan),
        "K4_v5_vs_v71_margin_mae": np.abs(ym - mu) - np.abs(ym - mu5),
        "K5_v7_vs_v71_total_mae": np.abs(yt - tot) - np.abs(yt - tot7),
    }
    weeks = np.array([f"{s}-{w:02d}" for s, w in zip(fr.season, fr.week, strict=True)])
    out = {}
    for k, d in diffs.items():
        m = ho & np.isfinite(d)
        v = d[m]
        sd = float(np.std(v, ddof=1))
        se = sd / math.sqrt(len(v))
        out[k] = {
            "n_holdout": int(m.sum()),
            "sd_per_row": sd,
            "deff_week": float(np.std(fc.boot_dist(v, weeks[m]))) / se,
            "deff_date": float(np.std(fc.boot_dist(v, fr.date[m]))) / se,
        }
    payload = {
        "id": "ncaaf-forward-accuracy-proxy-261127",
        "as_of_utc": fw.now_iso(),
        "window": "phase-1 holdout (2024-09-08..2026-01-20), prior seasons, read before",
        "proxy": out,
        "prior_season_audit": nc.prior_season_audit({}, join_audit),
    }
    nc.write_result_json(PROXY, payload)
    print(json.dumps(out, indent=1))
    return 0


# ================================================================================================ addendum-3
def build_rule() -> dict[str, Any]:
    ok_p, sha_p = pnl.rule_sha()
    ok_r1, sha_r1 = pnl.r1_sha()
    if not (fw.rule_sha()[0] and fw.a1_sha()[0] and fw.a2_sha()[0] and ok_p and ok_r1):
        raise SystemExit("an earlier addendum does not verify")
    return {
        "id": "ncaaf-forward-addendum-3-accuracy",
        "operator": "verbatim 2026-11-27: 'we are not trying to beat the market, we are trying to be more accurate "
        "with predicting result'",
        "extends": {
            "addendum_sha256": fw.rule_sha()[1],
            "a1_sha256": fw.a1_sha()[1],
            "a2_sha256": fw.a2_sha()[1],
            "addendum_2_sha256": sha_p,
            "r1_sha256": sha_r1,
        },
        "scope": "accuracy only: no PnL, no Polymarket quote, no ask, no fee",
        "cohort": "every 2026 game in the v7.1 walk (v5 replay cohort, kickoffs 2026-08-29..2026-11-21T01:00Z; 764 "
        "called), one row per game. COHORT END 2026-11-21: the local 2026 play-by-play (team_game_pbp.jsonl) ends at "
        "kickoff 2026-11-21T01:00Z and the v5 replay rows at 2026-11-21T02:00Z, so neither v7.1 nor the served v5 "
        "engine can be produced point-in-time for later games from local data; no new scraping",
        "outcomes": "pinned v5 replay rows (sha prefix 68caa21f); the served-ledger moneyline comparison uses local "
        "finals (games.jsonl, completed, both scores)",
        "close_metrics": "cover and over at the ESPN core-odds close fetched >= kickoff + 5 h (747 games); pushes "
        "excluded",
        "models": {
            "v52": "served champion as a model: the v5 engine replay (baseline._v5_worker, frozen artifact) mean, "
            "P(home win), P(home cover) at the close; v5.2's total-probability logit shrink on P(over)",
            "served_ledger": "descriptive: each served model_id's earliest moneyline row per event (any tier, with or "
            "without a quote), P(home win) from model_probability and selection; only model_probability, selection, "
            "event and model fields are read",
            "A": "v7.1 frozen spec (ARM A)",
            "B": "ARM B weekly refit (stage 2, total SDs, heads, calibrators; the "
            "margin pmf is HELD at ARM A's fit), pool 2 workers",
            "V6": "frozen beta (spread), isotonic (total), beta (moneyline) calibrators of v7.1",
            "V5": "a_spread head: v7.1 mu + week-bucket ridge adjustment; a_moneyline head via the normal shift",
            "V7": "a_total head: v7.1 total + pace x points-per-drive ridge adjustment",
            "V5b_V7b": "b cells: ESPN close + predicted residual (lined games only)",
            "not_built": pnl.NOT_BUILT,
        },
        "family": {
            "K": K,
            "members": {k: {"loss": v[0], "comparator": v[1], "candidate": v[2]} for k, v in FAMILY.items()},
            "paired_difference": "per game loss(comparator) - loss(candidate); positive = the candidate is more accurate",
            "test": "two-sided; bootstrap 4000, seed 17, clustered by ESPN week (primary, operator 'game/week'); date- "
            "and game-clustered intervals alongside; p = 2 min(share <= 0, share >= 0); Holm over K = 5",
            "verdict": "IMPROVES-ACCURACY / WORSE if n >= 100 and Holm p < 0.05 (by sign); else INSUFFICIENT-N if "
            f"n < 100 or the outcome-free MDE exceeds the smallest effect (MAE {SMALLEST['mae']} points, Brier "
            f"{SMALLEST['brier']}); else NO-DIFFERENCE",
            "mde": "(z(1 - 0.05/(2K)) + z(0.8)) x per-game SD x week design effect / sqrt(n_2026); SD and design effect "
            "from the phase-1 holdout (acc_proxy.json)",
            "prior_reads": "K1 / K2 (v7.1 vs v5.2) were read on these games by the 2026-11-22 v7.1 holdout read and "
            "the forward read (D1); K3 is the forward read's F1 on the same games: all PROVISIONAL; K4 / K5 were "
            "never read on 2026",
        },
        "descriptive": "every other candidate x metric (ML accuracy / Brier / log-loss, margin and total MAE / RMSE, "
        "cover Brier / log-loss / accuracy, over Brier / log-loss), ARM A vs ARM B, served ledger moneyline, "
        "calibration bins (10 bins) and bias (mean actual - predicted) of served and candidate models",
        "proxy": {"file": PROXY.relative_to(REPO).as_posix(), "sha256": nc.file_sha256(PROXY)},
        "read": "one logged read per this sha in outputs/ncaaf/forward_261127/read_log.jsonl",
    }


def rule_sha() -> tuple[bool, str]:
    sha = nc.canonical_sha256(json.loads(RULE_PATH.read_text(encoding="utf-8")))
    stamp = RULE_SHA_PATH.read_text(encoding="utf-8").split()[0] if RULE_SHA_PATH.exists() else ""
    return sha == stamp, sha


def cmd_rule(_: argparse.Namespace) -> int:
    r = build_rule()
    nc.write_json(RULE_PATH, r)
    sha = nc.canonical_sha256(r)
    RULE_SHA_PATH.write_text(f"{sha}  {RULE_PATH.name}" + chr(10), encoding="utf-8", newline=chr(10))
    print(sha)
    return 0


def cmd_verify_pin(_: argparse.Namespace) -> int:
    ok, sha = rule_sha()
    ok = ok and nc.file_sha256(PROXY) == json.loads(RULE_PATH.read_text(encoding="utf-8"))["proxy"]["sha256"]
    print(("OK " if ok else "MISMATCH ") + sha)
    return 0 if ok else 2


def pin_guard() -> str:
    ok, sha = rule_sha()
    rel = [p.relative_to(REPO).as_posix() for p in (RULE_PATH, RULE_SHA_PATH, PROXY, ACC_COVERAGE)]
    committed = all(fw._git("log", "-1", "--format=%H", "--", p) for p in rel)
    dirty = fw._git("status", "--porcelain", "--", *rel)
    if not (ok and committed and not dirty):
        print(json.dumps({"sha_ok": ok, "committed": committed, "dirty": dirty}), file=sys.stderr)
        raise SystemExit(2)
    return sha


def claim_read(sha: str, log: Path = fw.READ_LOG) -> dict[str, Any]:
    if fw.read_log_has(sha, log):
        raise SystemExit(
            "the accuracy read for this addendum-3 sha is already logged; a second read is refused"
        )
    entry = {
        "rule_sha256": sha,
        "read_at_utc": fw.now_iso(),
        "head": fw._git("rev-parse", "HEAD"),
        "what": "addendum-3 accuracy-only read: 2026 cohort outcomes and local finals",
    }
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")
    return entry


# ================================================================================================ served ledger (ML)
def served_ml(ledgers_db: Path) -> dict[str, dict[str, float]]:
    """model_id -> event -> P(home win) from the earliest served moneyline row (no outcome field selected)."""
    import sqlite3

    conn = sqlite3.connect(f"{Path(ledgers_db).resolve().as_uri()}?mode=ro", uri=True, timeout=10.0)
    try:
        rows = conn.execute(
            "SELECT model_id, event_id, selection, model_probability, created_at_utc, pick_id FROM ledger_records "
            "WHERE sport = 'ncaaf' AND market_type = 'moneyline' AND event_start_utc >= '2026-08-01'"
        ).fetchall()
    finally:
        conn.close()
    best: dict[tuple, tuple] = {}
    for m, e, sel, p, ts, pid in rows:
        if p is None or str(sel).lower() not in ("home", "away"):
            continue
        k = (m, str(e))
        if k not in best or (str(ts), str(pid)) < best[k][0]:
            ph = float(p) if str(sel).lower() == "home" else 1.0 - float(p)
            best[k] = ((str(ts), str(pid)), ph)
    out: dict[str, dict[str, float]] = defaultdict(dict)
    for (m, e), (_, ph) in best.items():
        out[m][e] = ph
    return dict(out)


# ================================================================================================ pipeline
def build_preds(prep: fw.Prep, cohort_out: Mapping[str, Mapping[str, float]] | None) -> dict[str, Any]:
    """A and v52 predictions are outcome-free; B (and its heads) need ``cohort_out`` (settled games only)."""
    frozen = pnl.frozen_states(prep)
    rows = prep.called
    pr_a = fc.arm_probs(rows, prep.fit_a)
    preds = {
        "A": predict_block(rows, pr_a, frozen["v6"], frozen["heads"], prep.closes),
        "v52": v52_block(rows, v5_close_cache(prep)),
    }
    if cohort_out is None:
        return preds
    cur = [
        {**r, "margin": cohort_out[r["event_id"]]["margin"], "total": cohort_out[r["event_id"]]["total"]}
        for r in rows
    ]
    fits, _ = fw.arm_b(prep, cur, workers=pnl.ARM_B_WORKERS)
    states = pnl.b_week_models(prep, fits, cur, pnl.prior_head_data(), frozen)
    blocks: dict[str, Any] = {}
    idx: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        idx[prep.week(r)].append(i)
    n = len(rows)
    b: dict[str, np.ndarray] = {}
    for wk, ix in idx.items():
        sub = [rows[i] for i in ix]
        st = states[wk]
        blk = predict_block(sub, fc.arm_probs(sub, st.fit), st.v6, st.heads, prep.closes)
        for k, v in blk.items():
            b.setdefault(k, np.full(n, np.nan))[ix] = v
        blocks[wk] = st.fit.info
    preds["B"] = b
    preds["_b_fits"] = blocks
    return preds


def metric_table(cl: Mapping[str, Mapping[str, np.ndarray]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for lab, ls in cl.items():
        row: dict[str, Any] = {}
        for k, v in ls.items():
            m = np.isfinite(v)
            if not m.any():
                continue
            if k.endswith("_sq"):
                row[k.replace("_sq", "_rmse")] = float(np.sqrt(v[m].mean()))
            elif k.endswith("_wrong"):
                row[k.replace("_wrong", "_accuracy_pct")] = 100 * (1 - float(v[m].mean()))
            elif k.endswith("_err"):
                row[k.replace("_err", "_bias")] = float(v[m].mean())
            else:
                row[k] = float(v[m].mean())
            row[f"n_{k.split('_')[0]}"] = int(m.sum())
        out[lab] = row
    return out


def pipeline(
    prep: fw.Prep,
    cohort_out: Mapping[str, Mapping[str, float]],
    scores: Mapping[str, Mapping[str, Any]],
    served: Mapping[str, Mapping[str, float]],
    *,
    synthetic: bool,
) -> dict[str, Any]:
    t0 = time.time()
    rows = prep.called
    preds = build_preds(prep, cohort_out)
    ym = np.array([cohort_out[r["event_id"]]["margin"] for r in rows], dtype=float)
    yt = np.array([cohort_out[r["event_id"]]["total"] for r in rows], dtype=float)
    hsl = np.array([(prep.closes.get(r["event_id"]) or {}).get("hsl") for r in rows], dtype=float)
    tcl = np.array([(prep.closes.get(r["event_id"]) or {}).get("total") for r in rows], dtype=float)
    weeks = np.array([prep.week(r) for r in rows])
    dates = np.array([nc.eastern_date(r["start_utc"]) for r in rows])
    games = np.array([r["event_id"] for r in rows])
    cl = candidate_losses(preds, ym, yt, hsl, tcl)
    proxy = json.loads(PROXY.read_text(encoding="utf-8"))["proxy"]
    fam: dict[str, Any] = {}
    for name, (loss, comp, cand, kind) in FAMILY.items():
        d = cl[comp][loss] - cl[cand][loss]
        s = paired_stats(d, weeks, dates, games)
        s["mde"] = mde(s["n"], proxy[name]["sd_per_row"], proxy[name]["deff_week"])
        fam[name] = s
    adj = fc.holm([fam[k]["p"] for k in FAMILY])
    for k, a in zip(FAMILY, adj, strict=True):
        kind = FAMILY[k][3]
        fam[k]["holm_p"] = a
        fam[k]["verdict"] = label(fam[k]["estimate"], a, fam[k]["n"], fam[k]["mde"], SMALLEST[kind])
        fam[k]["label"] = (
            "PROVISIONAL (read before on these games)"
            if k in ("K1_v71_vs_v52_margin_mae", "K2_v71_vs_v52_total_mae", "K3_v6_vs_v71_cover_brier")
            else "first read"
        )
    res: dict[str, Any] = {"synthetic": synthetic, "family": fam, "metrics": metric_table(cl)}
    # descriptive paired comparisons (week-clustered), same games
    desc = {}
    pairs = [("A", "B", l) for l in ("margin_abs", "total_abs", "ml_brier", "cover_brier", "over_brier")]
    pairs += [
        ("V6", "V6_B", "cover_brier"),
        ("V5", "V5_B", "margin_abs"),
        ("V7", "V7_B", "total_abs"),
        ("A", "V6", "ml_brier"),
        ("A", "V6", "over_brier"),
        ("A", "V5", "ml_brier"),
        ("v52", "A", "ml_brier"),
        ("v52", "A", "cover_brier"),
        ("v52", "A", "over_brier"),
        ("A", "V5b", "margin_abs"),
        ("A", "V7b", "total_abs"),
        ("A", "close", "margin_abs"),
        ("A", "close", "total_abs"),
        ("v52", "V6", "cover_brier"),
    ]
    for comp, cand, loss in pairs:
        if loss in cl[comp] and loss in cl[cand]:
            s = paired_stats(cl[comp][loss] - cl[cand][loss], weeks, dates, games)
            desc[f"{loss}: {comp} - {cand}"] = {
                k: s.get(k) for k in ("n", "estimate", "ci95", "ci95_date", "n_clusters")
            }
    res["descriptive_paired"] = desc
    # calibration bins and bias
    yw = (ym > 0).astype(float)
    res_c = ym + hsl
    yc = np.where(np.isfinite(res_c) & (res_c != 0), (res_c > 0).astype(float), np.nan)
    cal: dict[str, Any] = {}
    for lab, src, key in (
        ("v52", "v52", "p_home"),
        ("A", "A", "p_home"),
        ("V6", "A", "V6_p_home"),
        ("V5", "A", "V5_p_home"),
        ("B", "B", "p_home"),
    ):
        cal[f"ml {lab}"] = calib_bins(preds[src][key], yw)
    for lab, src, key in (("v52", "v52", "p_cover"), ("A", "A", "p_cover"), ("V6", "A", "V6_p_cover")):
        cal[f"cover {lab}"] = calib_bins(preds[src][key], yc)
    res["calibration_bins"] = cal
    # served ledger moneyline (descriptive): per model on its own games, and vs v7.1 A on the shared cohort games
    pos = {r["event_id"]: i for i, r in enumerate(rows)}
    sv = {}
    for m, by in sorted(served.items()):
        ev = [e for e in by if e in scores or e in cohort_out]
        if len(ev) < 10:
            continue
        p = np.array([by[e] for e in ev])
        y = np.array([(cohort_out.get(e) or scores[e])["margin"] for e in ev], dtype=float)
        ok = y != 0
        yy = (y[ok] > 0).astype(float)
        blk = {
            "n_games": int(ok.sum()),
            "brier": float(np.mean((p[ok] - yy) ** 2)),
            "logloss": float(np.mean(ml_metrics(p[ok], yy))),
            "accuracy_pct": 100 * float(np.mean((p[ok] > 0.5) == (yy > 0.5))),
            "bins": calib_bins(p[ok], yy),
        }
        shared = [e for e in ev if e in pos and e in cohort_out and cohort_out[e]["margin"] != 0]
        if len(shared) >= 10:
            ia = np.array([pos[e] for e in shared])
            pm = np.array([by[e] for e in shared])
            ys = (ym[ia] > 0).astype(float)
            d = (pm - ys) ** 2 - (preds["A"]["p_home"][ia] - ys) ** 2
            s = paired_stats(d, weeks[ia], dates[ia], games[ia])
            blk["vs_v71_A_brier_served_minus_v71"] = {
                k: s.get(k) for k in ("n", "estimate", "ci95", "n_clusters")
            }
        sv[m] = blk
    res["served_ledger_ml"] = sv
    res["arm_b_fits"] = preds.get("_b_fits")
    res["n"] = {"games": len(rows), "with_close": int(np.isfinite(hsl).sum())}
    res["status"] = "OK"
    res["seconds"] = round(time.time() - t0, 1)
    return res


# ================================================================================================ coverage / run
def cmd_coverage(_: argparse.Namespace) -> int:
    ok, sha = rule_sha()
    if not ok:
        return 2
    prep = fw.Prep(with_ledger=False)
    preds = build_preds(prep, None)
    proxy = json.loads(PROXY.read_text(encoding="utf-8"))["proxy"]
    A, v = preds["A"], preds["v52"]
    n_avail = {
        "K1_v71_vs_v52_margin_mae": int((np.isfinite(A["mu"]) & np.isfinite(v["mu"])).sum()),
        "K2_v71_vs_v52_total_mae": int((np.isfinite(A["tot"]) & np.isfinite(v["tot"])).sum()),
        "K3_v6_vs_v71_cover_brier": int(np.isfinite(A["p_cover"]).sum()),
        "K4_v5_vs_v71_margin_mae": int(np.isfinite(A["V5_mu"]).sum()),
        "K5_v7_vs_v71_total_mae": int(np.isfinite(A["V7_tot"]).sum()),
    }
    fam = {}
    for k, n in n_avail.items():
        m = mde(n, proxy[k]["sd_per_row"], proxy[k]["deff_week"])
        sm = SMALLEST[FAMILY[k][3]]
        fam[k] = {
            "n_games": n,
            "mde": m,
            "smallest_effect": sm,
            "label_if_not_significant": "INSUFFICIENT-N" if (n < MIN_N or m > sm) else "NO-DIFFERENCE",
        }
    served = served_ml(fc.runtime_paths().ledgers_db)
    out = {
        "id": "ncaaf-forward-accuracy-coverage-261127",
        "as_of_utc": fw.now_iso(),
        "outcome_free": True,
        "rule_sha256": sha,
        "cohort_games": len(prep.called),
        "kickoff_range": [min(r["start_utc"] for r in prep.called), max(r["start_utc"] for r in prep.called)],
        "with_espn_close": len(prep.closes),
        "family": fam,
        "served_ledger_ml_events": {m: len(e) for m, e in sorted(served.items())},
        "served_ledger_ml_events_in_cohort": {
            m: sum(1 for x in e if x in prep.meta) for m, e in sorted(served.items())
        },
    }
    nc.write_json(ACC_COVERAGE, out)
    print(json.dumps(out, indent=1))
    return 0


def write(out_dir: Path, res: Mapping[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    nc.write_json(out_dir / ACC_RESULT.name, res)
    text = render(res)
    nc.assert_no_american_odds(text)
    (out_dir / ACC_CARD.name).write_text(text, encoding="utf-8", newline="\n")


def cmd_dryrun(args: argparse.Namespace) -> int:
    out = Path(args.out).resolve()
    if str(out).lower().startswith(str((REPO / "outputs").resolve()).lower()):
        return 2
    prep = fw.Prep(with_ledger=False)
    oc = fw.synthetic_outcomes(prep, args.seed)
    scores = {e: {**v, "start_utc": prep.meta[e]["start_utc"]} for e, v in oc.items()}
    served = served_ml(fc.runtime_paths().ledgers_db)
    write(out, pipeline(prep, oc, scores, served, synthetic=True))
    print("dryrun ok")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    fc.require_opt_in(args.opt_in)
    sha = pin_guard()
    prep = fw.Prep(with_ledger=False)
    served = served_ml(fc.runtime_paths().ledgers_db)
    entry = claim_read(sha)
    oc, o_audit = fc.forward_outcomes([r["event_id"] for r in prep.walk], opt_in=args.opt_in)
    scores, s_audit = fc.forward_scores(opt_in=args.opt_in)
    res = pipeline(prep, oc, scores, served, synthetic=False)
    res.update(rule_sha256=sha, read=entry, outcome_audit=o_audit, score_audit=s_audit)
    write(OUT, res)
    print(json.dumps({k: v["verdict"] for k, v in res["family"].items()}, indent=1))
    return 0


# ================================================================================================ card
def _f(x: Any, nd: int = 3) -> str:
    return "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{nd}f}"


def _ci(c: Any, nd: int = 3) -> str:
    return "n/a" if not c else f"[{c[0]:.{nd}f}, {c[1]:.{nd}f}]"


def render(r: Mapping[str, Any]) -> str:
    L = [
        "# NCAAF 2026 accuracy (addendum-3, no market)",
        "",
        f"Synthetic: {r['synthetic']}. Games {r['n']['games']}, with an ESPN close {r['n']['with_close']}.",
        "",
        "## Family (K = 5, Holm; positive = candidate more accurate)",
        "",
        "| Member | n | Estimate | 95% CI week | 95% CI date | 95% CI game | Holm p | MDE | Verdict |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for k, s in r["family"].items():
        nd = 4 if "brier" in k else 3
        L.append(
            f"| {k} | {s['n']} | {s['estimate']:+.{nd}f} | {_ci(s['ci95'], nd)} | {_ci(s['ci95_date'], nd)} | "
            f"{_ci(s['ci95_game'], nd)} | {s['holm_p']:.4f} | {s['mde']:.{nd}f} | {s['verdict']} "
            f"({s['label']}) |"
        )
    cols = [
        "margin_abs",
        "margin_rmse",
        "margin_bias",
        "total_abs",
        "total_rmse",
        "total_bias",
        "ml_accuracy_pct",
        "ml_brier",
        "ml_logloss",
        "cover_accuracy_pct",
        "cover_brier",
        "cover_logloss",
        "over_brier",
        "over_logloss",
    ]
    L += [
        "",
        "## All candidates on the same games",
        "",
        "| Model | " + " | ".join(cols) + " |",
        "|---|" + "---|" * len(cols),
    ]
    for lab, m in r["metrics"].items():
        L.append(f"| {lab} | " + " | ".join(_f(m.get(c)) for c in cols) + " |")
    L += ["", "## Descriptive paired differences (comparator - candidate, week-clustered 95% CI)", ""]
    for k, s in r["descriptive_paired"].items():
        if s.get("estimate") is not None:
            L.append(f"- {k}: {s['estimate']:+.4f} {_ci(s['ci95'], 4)} (n {s['n']}, {s['n_clusters']} weeks)")
    L += [
        "",
        "## Served ledger moneyline (descriptive)",
        "",
        "| Model | n games | Accuracy % | Brier | Log-loss | Served - v7.1 Brier on shared games [95% CI] |",
        "|---|---|---|---|---|---|",
    ]
    for m, s in r["served_ledger_ml"].items():
        vs = s.get("vs_v71_A_brier_served_minus_v71") or {}
        L.append(
            f"| {m} | {s['n_games']} | {s['accuracy_pct']:.1f} | {s['brier']:.4f} | {s['logloss']:.4f} | "
            + (
                f"{vs['estimate']:+.4f} {_ci(vs['ci95'], 4)} (n {vs['n']})"
                if vs.get("estimate") is not None
                else "n/a"
            )
            + " |"
        )
    L += ["", "## Calibration bins (predicted vs realised, %)", ""]
    for k, bins in r["calibration_bins"].items():
        L.append(
            f"- {k}: "
            + "; ".join(
                f"{b['bin']} n {b['n']} {b['mean_pred_pct']:.0f}->{b['realised_pct']:.0f}" for b in bins
            )
        )
    return "\n".join(L) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("proxy").set_defaults(fn=cmd_proxy)
    sub.add_parser("rule").set_defaults(fn=cmd_rule)
    sub.add_parser("verify-pin").set_defaults(fn=cmd_verify_pin)
    sub.add_parser("coverage").set_defaults(fn=cmd_coverage)
    d = sub.add_parser("dryrun")
    d.add_argument("--out", required=True)
    d.add_argument("--seed", type=int, default=7)
    d.set_defaults(fn=cmd_dryrun)
    r = sub.add_parser("run")
    r.add_argument("--opt-in", default=None)
    r.set_defaults(fn=cmd_run)
    a = ap.parse_args(argv)
    return int(a.fn(a))


if __name__ == "__main__":
    raise SystemExit(main())
