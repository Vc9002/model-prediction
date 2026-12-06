"""quick-261127-inv-ncaaf-new-features, step 5: addendum pin, outcome-free coverage, the ONE logged 2026 read.

``pin``         refit (prior TRAIN window only, identical discover.py code) every arm x group at its
                validation-chosen config, hash every coefficient, and write the addendum rule
                ``rule_inv_features_261127.json`` + ``.sha256`` (extends ``ncaaf-feature-lab-rule-1``, sha
                ab1c496a81b9...). Fixes the confirmation family, the bars and the PnL rule BEFORE any 2026 outcome.
``verify-pin``  recompute the canonical sha and compare with the stamp (exit 2 on mismatch).
``coverage``    OUTCOME-FREE: 2026 n, date range, per-member MDE (validation proxy), PnL key counts.
``run``         --opt-in <token>: guard (pin verified, rule committed, not already read) -> claim the read ->
                shuffled-outcome plumbing on the forward set (stop if > 10% of candidates pass) -> ONE read of
                settled 2026 games: accuracy vs served v5.2 and vs the close, control per arm, PnL.

Everything on 2026 is out-of-sample for the fits (train window <= 2022-09-17). Prices are in percent or cents.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

import inv_common as ic
import numpy as np

nc = ic.nc
RULE_PATH = ic.HERE / "rule_inv_features_261127.json"
RULE_SHA_PATH = ic.HERE / "rule_inv_features_261127.sha256"
READ_LOG = ic.OUT / "read_log.jsonl"
COVERAGE_JSON = ic.OUT / "coverage.json"
RESULT_JSON = ic.OUT / "result.json"
CARD_MD = ic.OUT / "result_card.md"
PHASE1_RULE_SHA = ic.REPO / "scripts/ncaaf_research/feature_lab_261127/rule_feature_lab_261127.sha256"
V5_CLOSE = nc.LAB_DIR / "forward" / "v5_2026_close.jsonl"
W3_ROWS = ic.REPO / "outputs" / "ncaaf" / "challenger_261127" / "w3_rows.jsonl"
SMALLEST_MAE = (
    0.25  # points: a quarter of the 2026 gap to the close (1.02); below it a miss is INSUFFICIENT-N
)
FAMILY_ALPHA = 0.05
POWER_Z = 0.8416212335729143
N_BOOT, SEED = 4000, 17
SHUFFLE_SEEDS = (201, 202, 203, 204, 205)
LEAK_SHARE = 0.10


def _d():
    import discover as d

    return d


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ic.REPO, capture_output=True, text=True, check=False
    ).stdout.strip()


def now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


# ================================================================================================ 2026 base (no outcome)
def base_2026() -> Any:
    """2026 cohort: v7.1 predictions at the ESPN close (W2) / the last pre-kickoff capture line (W3), served v5.2."""
    import baseline as b
    import forward_core as fc
    import pandas as pd

    meta = fc.forward_meta()
    walk = fc.forward_walk()
    closes, _ = fc.forward_closes(meta)
    preds = b.v71_predictions([dict(r) for r in walk], closes)
    v5 = {r["event_id"]: r for r in ic.jsonl(V5_CLOSE)}
    rows = []
    for e, p in preds.items():
        c = closes.get(e) or {}
        s = v5.get(e) or {}
        hc, ac = s.get("v5_p_home_cover"), s.get("v5_p_away_cover")
        rows.append(
            {
                "event_id": e,
                "v71_mu": p["v71_mu"],
                "v71_p_home_cover": p.get("v71_p_home_cover", math.nan),
                "v71_p_home_win": p["v71_p_home_win"],
                "v71_margin_sd": p["v71_margin_sd"],
                "close_home_margin": -float(c["hsl"]) if c.get("hsl") is not None else math.nan,
                "v5_mu": s.get("v5_mu", math.nan),
                "v5_p_home_win": s.get("v5_p_home_win", math.nan),
                "v5_p_home_cover": hc / (hc + ac) if hc is not None and (hc + ac) > 0 else math.nan,
                "line_kind": "close",
            }
        )
    seen = {r["event_id"] for r in rows}
    for r in ic.jsonl(W3_ROWS):
        e = str(r["event_id"])
        if e in seen or r.get("status") != "ok" or r.get("serving_mu") is None:
            continue
        ln = r.get("line") or {}
        sv = r.get("served") or {}
        rows.append(
            {
                "event_id": e,
                "v71_mu": float(r["serving_mu"]),
                "v71_p_home_cover": math.nan,
                "v71_p_home_win": math.nan,
                "v71_margin_sd": math.nan,
                "close_home_margin": -float(ln["hsl"]) if ln.get("hsl") is not None else math.nan,
                "v5_mu": float(sv["mu"]) if sv.get("mu") is not None else math.nan,
                "v5_p_home_win": float(sv["p_home"]) if sv.get("p_home") is not None else math.nan,
                "v5_p_home_cover": math.nan,
                "line_kind": "capture",
            }
        )
    return pd.DataFrame(rows)


def forward_frame() -> Any:
    import build
    import pandas as pd

    d = _d()
    lib = pd.read_parquet(build.LIBRARY)
    lib = lib[lib["season"] == 2026]
    base = base_2026()
    df = lib.merge(base, on="event_id", how="inner").reset_index(drop=True)
    feats = [c for c in lib.columns if "__" in c]
    cols = (*d.BASE_COLS, "v5_mu", "v5_p_home_win", "v5_p_home_cover")
    fr = d.Frame(
        event_id=df["event_id"].astype(str).to_numpy(),
        date=df["eastern_date"].astype(str).to_numpy(),
        season=df["season"].to_numpy(int),
        window=df["window26"].astype(str).to_numpy(),  # W2 / W3
        week=df["week"].to_numpy(int),
        x=df[feats],
        base={c: df[c].to_numpy(float) for c in cols},
    )
    return fr


def iso_week(date_iso: str) -> str:
    from datetime import date

    y, w, _ = date.fromisoformat(date_iso).isocalendar()
    return f"{y}-W{w:02d}"


# ================================================================================================ pin
def fit_all() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Every arm x group at its validation-chosen config, refit on train (identical discover.py code)."""
    d = _d()
    scr = json.loads(d.SCREEN_JSON.read_text(encoding="utf-8"))
    fr = d.load_frame("prior")
    margin, audit = d.join_train_validation(fr)
    out = []
    for r in scr["screen"]:
        if r["dropped"]:
            continue
        cfgs = d.configs(list(fr.x.columns), r["group"])
        ch = r["chosen"]
        cfg = next(c for c in cfgs if c["alpha"] == ch["alpha"] and c.get("variant") == ch.get("variant"))
        m = d.fit_one(fr, r["arm"], r["group"], cfg, margin, r["restrict_seasons"])
        out.append(
            {
                "arm": r["arm"],
                "group": r["group"],
                "alpha": cfg["alpha"],
                "variant": cfg.get("variant"),
                "cols": cfg["cols"],
                "restrict_seasons": r["restrict_seasons"],
                "coef_sha256": m.coef_hash(),
                "resid_sd": m.resid_sd,
                "control_icpt": m.control_icpt,
                "validation_mae": r["mae"],
                "model": m,
            }
        )
    return out, audit


def mde_proxy(models: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, float]]:
    """Per-member SD and week design effect of the per-game MAE improvement on the VALIDATION window."""
    d = _d()
    fr = d.load_frame("prior")
    margin, _ = d.join_train_validation(fr)
    val = fr.window == "validation"
    weeks = np.array([iso_week(x) for x in fr.date])
    out = {}
    for m in models:
        imp = d.improvements(fr, d.predictions(fr, m["model"]), margin)["mae"]
        ok = val & np.isfinite(imp)
        v = imp[ok]
        import forward_core as fc

        sd = float(np.std(v, ddof=1))
        se = sd / math.sqrt(len(v))
        deff = float(np.std(fc.boot_dist(v, weeks[ok]))) / se
        out[f"{m['arm']}:{m['group']}"] = {"sd": sd, "deff_week": deff, "n_val": int(ok.sum())}
    return out


def build_rule() -> dict[str, Any]:
    d = _d()
    scr = json.loads(d.SCREEN_JSON.read_text(encoding="utf-8"))
    models, audit = fit_all()
    proxy = mde_proxy(models)
    fam = scr["pinned_family"]
    return {
        "id": "ncaaf-inv-features-rule-261127",
        "extends": {
            "rule": "ncaaf-feature-lab-rule-1",
            "sha256": PHASE1_RULE_SHA.read_text(encoding="utf-8").split()[0],
            "note": "phase-1 rule, stamps and guards unedited",
        },
        "library": {
            "manifest_sha256": nc.file_sha256(ic.OUT / "library_manifest.json"),
            "library_sha256": json.loads((ic.OUT / "library_manifest.json").read_text(encoding="utf-8"))[
                "library_sha256"
            ],
            "raw2026_manifest_sha256": nc.file_sha256(ic.RAW2026_MANIFEST),
        },
        "discovery": {
            "screen_sha256": nc.file_sha256(d.SCREEN_JSON),
            "K_screen": scr["K_screen"],
            "outcome_join_train_validation": audit,
            "note": "chosen on the prior validation window only; V/N groups were screened on the same window in "
            "phase 1 (PROVISIONAL); Q and P are new",
        },
        "frozen_fits": [{k: v for k, v in m.items() if k not in ("model", "validation_mae")} for m in models],
        "confirmation_family": {
            "members": fam,
            "K_c": len(fam),
            "metric": "margin MAE improvement over the arm's control (L: close + train mean residual; V: v7.1 + "
            "train mean residual), per game, settled 2026 W2 games with a v7.1 call and an ESPN close",
            "test": "one-sided, week-clustered bootstrap (4000, seed 17), Holm over K_c at alpha 0.05",
            "verdicts": {
                "CONFIRMED-FORWARD": "estimate > 0 and Holm-adjusted p < 0.05",
                "INSUFFICIENT-N": "not confirmed and the MDE (80% power, alpha 0.05/K_c, week design effect from "
                f"validation) exceeds {SMALLEST_MAE} points",
                "NOT-CONFIRMED": "otherwise",
            },
            "mde_proxy": {f"{m['arm']}:{m['group']}": proxy[f"{m['arm']}:{m['group']}"] for m in fam},
        },
        "descriptive": "every other arm x group, W3 fresh games, cover Brier, ML Brier, RMSE, bias, served v5.2 and "
        "the close; all labelled DESCRIPTIVE",
        "pnl": {
            "keys": "forward_261127 pnl.key_rows(per_model=False): earliest first-sighting per (event, market, "
            "contract selection) among verified Polymarket quotes (decision_time_executable_quote, polymarket_us, "
            "timestamp_valid True, reconstructed not True), recovered real snapshot ask; spread market; W2 events",
            "rule": "1 unit when P(selection) - ask - 0.07 ask (1 - ask) >= 0",
            "candidate_prob": "L: P(home covers the key's own line) = Phi(adj / resid_sd) (anchored on the "
            "decision-time contract line, never the close; the correction was fit on close residuals); V: v7.1 "
            "pmf cover at the key line shifted by adj / v7.1 margin SD",
            "control": "the same rule with adj = the train mean residual (correction neutral)",
            "served": "served champion's own as-served probability at that contract (challenger "
            "served_probs_w2), same rule; plus served as served (main and flat tiers, cfb-structural-v5 / v5.2 spread)",
            "fee": "0.07 x p x (1 - p) on the ask",
        },
        "shuffled_outcome_check": {
            "seeds": list(SHUFFLE_SEEDS),
            "definition": "per candidate, the 2026 RESIDUAL against its own arm's anchor (L: margin - close; V: "
            "margin - v7.1) permuted within ISO week and added back to the anchor (permuting raw margins would let "
            "any predictor that shrinks the anchor pass); a candidate passes when its plain week-bootstrap 95% "
            "lower bound on MAE improvement > 0; stop the read if > 10% of candidates pass on any seed",
        },
        "opt_in_token": ic.OPT_IN_TOKEN,
        "one_read": "read_log.jsonl in outputs/ncaaf/inv_features_261127; a second read under this sha is refused",
    }


def rule_sha() -> tuple[bool, str]:
    obj = json.loads(RULE_PATH.read_text(encoding="utf-8"))
    sha = nc.canonical_sha256(obj)
    stamp = RULE_SHA_PATH.read_text(encoding="utf-8").split()[0] if RULE_SHA_PATH.exists() else ""
    return sha == stamp, sha


def cmd_pin(_: argparse.Namespace) -> int:
    if RULE_PATH.exists():
        print("rule already pinned; refused (pin once)", file=sys.stderr)
        return 2
    rule = build_rule()
    nc.write_json(RULE_PATH, rule)
    sha = nc.canonical_sha256(json.loads(RULE_PATH.read_text(encoding="utf-8")))
    RULE_SHA_PATH.write_text(sha + "\n", encoding="utf-8")
    print(sha, json.dumps(rule["confirmation_family"]["members"]))
    return 0


def cmd_verify_pin(_: argparse.Namespace) -> int:
    ok, sha = rule_sha()
    print(("OK " if ok else "MISMATCH ") + sha)
    return 0 if ok else 2


def frozen_models() -> list[dict[str, Any]]:
    """Refit every pinned model and assert its coefficient hash equals the pin."""
    rule = json.loads(RULE_PATH.read_text(encoding="utf-8"))
    models, _ = fit_all()
    pins = {(f["arm"], f["group"]): f for f in rule["frozen_fits"]}
    for m in models:
        p = pins[(m["arm"], m["group"])]
        if m["coef_sha256"] != p["coef_sha256"] or m["cols"] != p["cols"]:
            raise nc.PriorSeasonGuardError(f"refit of {m['arm']}:{m['group']} differs from the pin")
    return models


# ================================================================================================ coverage
def mde(n: int, proxy: Mapping[str, float], k: int) -> float:
    import forward_core as fc

    return (fc.z(1 - FAMILY_ALPHA / k) + POWER_Z) * proxy["sd"] * proxy["deff_week"] / math.sqrt(max(n, 1))


def usable_rows(fr: Any, m: Mapping[str, Any]) -> np.ndarray:
    d = _d()
    return d.usable(fr) & (fr.window == "W2")


def cmd_coverage(_: argparse.Namespace) -> int:
    ok, sha = rule_sha()
    if not ok:
        raise SystemExit("pin mismatch")
    rule = json.loads(RULE_PATH.read_text(encoding="utf-8"))
    fr = forward_frame()
    d = _d()
    u = d.usable(fr)
    w2 = u & (fr.window == "W2")
    w3 = u & (fr.window == "W3")
    k_c = rule["confirmation_family"]["K_c"]
    fam = {}
    for f in rule["confirmation_family"]["members"]:
        key = f"{f['arm']}:{f['group']}"
        cols = next(
            x["cols"] for x in rule["frozen_fits"] if x["arm"] == f["arm"] and x["group"] == f["group"]
        )
        cov = fr.x[cols].notna().mean(axis=1).to_numpy() > 0.5
        n = int(w2.sum())
        m_ = mde(n, rule["confirmation_family"]["mde_proxy"][key], k_c)
        fam[key] = {
            "n_W2": n,
            "group_covered_share_W2": round(float(cov[w2].mean()), 4),
            "mde_points": m_,
            "smallest_effect_points": SMALLEST_MAE,
            "insufficient_n_if_not_confirmed": m_ > SMALLEST_MAE,
        }
    cov_groups = {}
    for f in rule["frozen_fits"]:
        cov = fr.x[f["cols"]].notna().mean(axis=1).to_numpy() > 0.5
        cov_groups[f"{f['arm']}:{f['group']}"] = round(float(cov[w2].mean()), 4)
    dates = sorted(fr.date[w2])
    prep_keys = pnl_key_counts(set(fr.event_id[fr.window == "W2"]))  # the PnL set: no close needed
    res = {
        "id": "ncaaf-inv-features-coverage-261127",
        "rule_sha256": sha,
        "outcome_free": True,
        "W2": {
            "n": int(w2.sum()),
            "dates": [dates[0], dates[-1]],
            "weeks": len({iso_week(x) for x in dates}),
        },
        "W3": {"n": int(w3.sum()), "line": "last pre-kickoff ESPN capture (not a close); descriptive only"},
        "cohort_rows_without_close_or_call": int((~u).sum()),
        "family": fam,
        "group_covered_share_W2": cov_groups,
        "pnl_keys": prep_keys,
    }
    nc.write_json(COVERAGE_JSON, res)
    print(json.dumps(res, indent=1))
    return 0


_PREP = None


def prep_ledger() -> Any:
    global _PREP
    if _PREP is None:
        import forward as fw

        _PREP = fw.Prep(with_ledger=True)
    return _PREP


def pnl_context() -> dict[str, Any]:
    """Outcome-free PnL inputs (ledger keys, served probabilities, v7.1 pmfs); built BEFORE the read is claimed."""
    global _PNL_CTX
    if _PNL_CTX is None:
        import challenger as ch
        import forward_core as fc
        import pnl

        prep = prep_ledger()
        _PNL_CTX = {
            "prep": prep,
            "keys": pnl.key_rows(prep, per_model=False),
            "own_keys": pnl.key_rows(prep, per_model=True),
            "called_pos": {r["event_id"]: i for i, r in enumerate(prep.called)},
            "pr": fc.arm_probs(prep.called, prep.fit_a),
            "served_p": ch.served_probs_w2(prep),
        }
    return _PNL_CTX


_PNL_CTX: dict[str, Any] | None = None


def pnl_key_counts(events: set[str]) -> dict[str, Any]:
    ctx = pnl_context()
    keys = [
        k for k in ctx["keys"] if str(k["event_id"]) in events and str(k["event_id"]) in ctx["called_pos"]
    ]
    return {
        "events": "every W2 event with a v7.1 call (the PnL needs no close)",
        "cohort_keys_by_market": dict(Counter(k["market"] for k in keys)),
        "spread_keys": sum(1 for k in keys if k["market"] == "spread"),
    }


def final_presence(events: Sequence[str]) -> dict[str, Any]:
    """Outcome-free: which events the local finals file marks completed with both scores present (no score read)."""
    import forward_core as fc

    done = set()
    for g in ic.jsonl(fc.SCORES):
        status = str(g.get("status") or g.get("state") or "").lower()
        if status == "completed" and g.get("home_score") is not None and g.get("away_score") is not None:
            done.add(str(g["event_id"]))
    missing = sorted(set(events) - done)
    return {"n": len(set(events)), "final": len(set(events) & done), "missing": missing}


# ================================================================================================ the read
def pin_guard() -> str:
    ok, sha = rule_sha()
    if not ok:
        raise SystemExit("pin mismatch: the rule does not match its sha256 stamp")
    rel = RULE_PATH.relative_to(ic.REPO).as_posix()
    if _git("status", "--porcelain", "--", rel, RULE_SHA_PATH.relative_to(ic.REPO).as_posix()):
        raise SystemExit("the rule or its stamp is not committed")
    committed = _git("show", f"HEAD:{rel}")
    if not committed or nc.canonical_sha256(json.loads(committed)) != sha:
        raise SystemExit("the committed rule differs from the working copy")
    if not (
        COVERAGE_JSON.exists() and json.loads(COVERAGE_JSON.read_text(encoding="utf-8"))["rule_sha256"] == sha
    ):
        raise SystemExit("outcome-free coverage for this sha is missing")
    if _git("status", "--porcelain", "--", COVERAGE_JSON.relative_to(ic.REPO).as_posix()):
        raise SystemExit("coverage.json is not committed")
    return sha


def read_log_has(sha: str) -> bool:
    if not READ_LOG.exists():
        return False
    return any(
        ln.strip() and json.loads(ln).get("rule_sha256") == sha for ln in READ_LOG.read_text().splitlines()
    )


def claim_read(sha: str) -> dict[str, Any]:
    if read_log_has(sha):
        raise SystemExit("the 2026 read for this sha is already logged; a second read is refused")
    entry = {
        "rule_sha256": sha,
        "read_at_utc": now_iso(),
        "head": _git("rev-parse", "HEAD"),
        "what": "the one logged read: settled 2026 NCAAF games, new-feature candidates",
    }
    READ_LOG.parent.mkdir(parents=True, exist_ok=True)
    with READ_LOG.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")
    return entry


def wk_summary(values: np.ndarray, weeks: np.ndarray, dates: np.ndarray, alpha_one: float) -> dict[str, Any]:
    import forward_core as fc

    s = fc.summarise(values, weeks, two_sided=False, alpha=alpha_one)
    s["ci95_date"] = fc.summarise(values, dates, two_sided=False, alpha=alpha_one)["ci95"]
    return s


def metrics(pred: np.ndarray, y: np.ndarray) -> dict[str, float]:
    e = y - pred
    return {
        "mae": float(np.mean(np.abs(e))),
        "rmse": float(np.sqrt(np.mean(e**2))),
        "bias": float(np.mean(e)),
    }


def shuffled_check(
    fr: Any, models: Sequence[Mapping[str, Any]], margin: np.ndarray, rows: np.ndarray
) -> dict:
    d = _d()
    weeks = np.array([iso_week(x) for x in fr.date])
    runs = []
    for seed in SHUFFLE_SEEDS:
        hits = []
        for m in models:
            # residual vs the arm's own anchor permuted within week: the anchor keeps its real accuracy, the
            # features lose any link to what is left (raw-margin permutation rewards shrinking the anchor)
            rng = np.random.default_rng(seed)
            anchor = fr.base["close_home_margin"] if m["arm"] == "L" else fr.base["v71_mu"]
            res = margin - anchor
            mm = margin.copy()
            for w in np.unique(weeks[rows]):
                idx = np.where(rows & (weeks == w))[0]
                mm[idx] = anchor[idx] + res[rng.permutation(idx)]
            imp = d.improvements(fr, d.predictions(fr, m["model"]), mm)["mae"][rows]
            s = wk_summary(imp, weeks[rows], fr.date[rows], 0.025)
            if s["ci95"][0] > 0:
                hits.append(f"{m['arm']}:{m['group']}")
        runs.append({"seed": seed, "n": len(models), "lb_above_0": hits})
    worst = max(len(r["lb_above_0"]) / r["n"] for r in runs)
    return {"runs": runs, "worst_share": worst, "stop": worst > LEAK_SHARE}


def pnl_block(
    fr: Any,
    models: Sequence[Mapping[str, Any]],
    outcomes: Mapping[str, Mapping[str, float]],
    family: set[str],
) -> dict[str, Any]:
    import forward_core as fc
    import pnl
    from scipy.stats import norm

    ev = _d()._ev()
    ctx = pnl_context()
    pos = {e: i for i, e in enumerate(fr.event_id)}
    w2 = set(fr.event_id[fr.window == "W2"])
    called_pos, pr = ctx["called_pos"], ctx["pr"]
    keys = [
        k
        for k in ctx["keys"]
        if k["market"] == "spread"
        and str(k["event_id"]) in w2
        and str(k["event_id"]) in outcomes
        and str(k["event_id"]) in called_pos
    ]
    served_p = ctx["served_p"]
    adjs = {f"{m['arm']}:{m['group']}": m["model"].adj(fr.x[m["cols"]].to_numpy(float)) for m in models}
    out: dict[str, Any] = {"keys": len(keys)}
    bets: dict[str, list] = defaultdict(list)
    for k in keys:
        e = str(k["event_id"])
        g = pnl.graded(k, outcomes)
        if g is None:
            continue
        ask = float(k["ask"])
        hurdle = ask + float(fc.taker_fee(ask))
        sel, line = k["sel"], float(k["cline"])
        home_line = line if sel == "home" else -line  # home spread at this contract
        i, j = pos[e], called_pos[e]
        p_v71_home = fc.cover_prob(pr["pmf"][j], -home_line, "home")
        sd = float(pr["sd"][j])
        for m in models:
            key = f"{m['arm']}:{m['group']}"
            adj = float(adjs[key][i])
            for lab, a in (("candidate", adj), ("control", m["control_icpt"])):
                if lab == "control" and key not in family:
                    continue
                if m["arm"] == "L":
                    ph = float(norm.cdf(a / m["resid_sd"]))
                else:
                    ph = float(ev.shift_prob(np.array([p_v71_home]), np.array([a]), np.array([sd]))[0])
                p = ph if sel == "home" else 1.0 - ph
                if math.isfinite(p) and p >= hurdle:
                    bets[f"{key}|{lab}"].append(g)
        sp = served_p.get(e, {})
        ps = sp.get(("spread", sel, line))
        if ps is None:
            q = sp.get(("spread", {"home": "away", "away": "home"}[sel], -line))
            ps = None if q is None else 1 - q
        if ps is not None and ps >= hurdle:
            bets["served|same_rule"].append(g)
    own = defaultdict(list)
    for k in ctx["own_keys"]:
        if (
            k["market"] == "spread"
            and str(k["event_id"]) in w2
            and k["ledger_tier"] in ("main", "flat")
            and k["model_id"] in ("cfb-structural-v5", "cfb-structural-v5.2")
        ):
            g = pnl.graded(k, outcomes)
            if g is not None:
                own[f"served|as_served_{k['ledger_tier']}"].append(g)
    out["rules"] = {name: pnl.summary(v) for name, v in sorted({**bets, **own}.items())}
    return out


def pipeline(
    fr: Any,
    models: Sequence[Mapping[str, Any]],
    scores: Mapping[str, Mapping[str, float]],
    family: Sequence[Mapping[str, Any]],
    *,
    synthetic: bool,
) -> dict[str, Any]:
    d = _d()
    ev = d._ev()
    from scipy.stats import norm

    margin = np.array([scores.get(e, {}).get("margin", math.nan) for e in fr.event_id], dtype=float)
    u = d.usable(fr) & np.isfinite(margin)
    w2, w3 = u & (fr.window == "W2"), u & (fr.window == "W3")
    weeks = np.array([iso_week(x) for x in fr.date])
    fam_keys = {f"{f['arm']}:{f['group']}" for f in family}
    res: dict[str, Any] = {"synthetic": synthetic, "n_W2": int(w2.sum()), "n_W3": int(w3.sum())}
    shuf = shuffled_check(fr, models, margin, w2)
    res["shuffled_outcome_check"] = shuf
    if shuf["stop"]:
        res["status"] = "STOPPED_SHUFFLE"
        return res
    y = margin
    close, mu, v5 = fr.base["close_home_margin"], fr.base["v71_mu"], fr.base["v5_mu"]
    yb = (y - close > 0).astype(float)
    push = (y - close) == 0
    ref = {}
    for name, rows in (("W2", w2), ("W3", w3)):
        ok5 = rows & np.isfinite(v5)
        ref[name] = {
            "close": metrics(close[rows], y[rows]),
            "v71": metrics(mu[rows], y[rows]),
            "served_v52": metrics(v5[ok5], y[ok5]) | {"n": int(ok5.sum())},
            "n": int(rows.sum()),
        }
    cb = w2 & ~push & np.isfinite(fr.base["v5_p_home_cover"]) & np.isfinite(fr.base["v71_p_home_cover"])
    ref["W2"]["cover_brier"] = {
        "n": int(cb.sum()),
        "served_v52": float(np.mean((fr.base["v5_p_home_cover"][cb] - yb[cb]) ** 2)),
        "v71": float(np.mean((fr.base["v71_p_home_cover"][cb] - yb[cb]) ** 2)),
        "close_50pct": 0.25,
    }
    hw = (y > 0).astype(float)
    mlok = w2 & np.isfinite(fr.base["v5_p_home_win"]) & (y != 0)
    ref["W2"]["ml_brier"] = {
        "n": int(mlok.sum()),
        "served_v52": float(np.mean((fr.base["v5_p_home_win"][mlok] - hw[mlok]) ** 2)),
        "v71": float(np.mean((fr.base["v71_p_home_win"][mlok] - hw[mlok]) ** 2)),
    }
    res["references"] = ref
    cand: dict[str, Any] = {}
    pvals = {}
    for m in models:
        key = f"{m['arm']}:{m['group']}"
        p = d.predictions(fr, m["model"])
        imp = d.improvements(fr, p, y)
        rec: dict[str, Any] = {"label": "FAMILY" if key in fam_keys else "DESCRIPTIVE"}
        rec["W2"] = {
            "candidate": metrics(p["cand"][w2], y[w2]),
            "control": metrics(p["ctrl"][w2], y[w2]),
            "mae_vs_control": wk_summary(imp["mae"][w2], weeks[w2], fr.date[w2], FAMILY_ALPHA),
        }
        ok5 = w2 & np.isfinite(v5)
        rec["W2"]["mae_vs_served"] = wk_summary(
            (np.abs(y - v5) - np.abs(y - p["cand"]))[ok5], weeks[ok5], fr.date[ok5], FAMILY_ALPHA
        )
        rec["W2"]["mae_vs_close"] = wk_summary(
            (np.abs(y - close) - np.abs(y - p["cand"]))[w2], weeks[w2], fr.date[w2], FAMILY_ALPHA
        )
        cbm = w2 & np.isfinite(imp["cover_brier"])
        rec["W2"]["cover_brier"] = {
            "n": int(cbm.sum()),
            "candidate": float(np.mean((p["pc_cand"][cbm] - yb[cbm]) ** 2)),
            "control": float(np.mean((p["pc_ctrl"][cbm] - yb[cbm]) ** 2)),
            "improvement_vs_control": wk_summary(
                imp["cover_brier"][cbm], weeks[cbm], fr.date[cbm], FAMILY_ALPHA
            ),
        }
        if m["arm"] == "V":
            pw = ev.shift_prob(fr.base["v71_p_home_win"], p["adj"], fr.base["v71_margin_sd"])
            pw0 = ev.shift_prob(
                fr.base["v71_p_home_win"], np.full(len(y), m["control_icpt"]), fr.base["v71_margin_sd"]
            )
        else:
            pw = norm.cdf(p["cand"] / m["resid_sd"])
            pw0 = norm.cdf(p["ctrl"] / m["resid_sd"])
        rec["W2"]["ml_brier"] = {
            "n": int(mlok.sum()),
            "candidate": float(np.mean((pw[mlok] - hw[mlok]) ** 2)),
            "control": float(np.mean((pw0[mlok] - hw[mlok]) ** 2)),
        }
        if w3.any():
            rec["W3"] = {
                "candidate": metrics(p["cand"][w3], y[w3]),
                "control": metrics(p["ctrl"][w3], y[w3]),
                "mae_vs_control_mean": float(np.mean(imp["mae"][w3])),
            }
        cand[key] = rec
        if key in fam_keys:
            pvals[key] = rec["W2"]["mae_vs_control"]["p"]
    keys = list(pvals)
    import forward_core as fc

    adj = fc.holm([pvals[k] for k in keys]) if keys else []
    rule = json.loads(RULE_PATH.read_text(encoding="utf-8"))
    for k, h in zip(keys, adj, strict=True):
        s = cand[k]["W2"]["mae_vs_control"]
        m_ = mde(s["n"], rule["confirmation_family"]["mde_proxy"][k], len(keys))
        s["holm_p"], s["mde_points"] = h, m_
        if s["estimate"] > 0 and h < FAMILY_ALPHA:
            v = "CONFIRMED-FORWARD"
        elif m_ > SMALLEST_MAE:
            v = "INSUFFICIENT-N"
        else:
            v = "NOT-CONFIRMED"
        cand[k]["verdict"] = v
    res["candidates"] = cand
    res["pnl"] = pnl_block(fr, models, scores, fam_keys)
    res["status"] = "OK"
    return res


def cmd_run(args: argparse.Namespace) -> int:
    ic.require_opt_in(args.opt_in)
    sha = pin_guard()
    rule = json.loads(RULE_PATH.read_text(encoding="utf-8"))
    models = frozen_models()
    fr = forward_frame()
    pnl_context()  # ledger, served probabilities and pmfs before the claim
    import forward_core as fc

    w2_all = set(fr.event_id[fr.window == "W2"])
    v5_has = {  # outcome-free presence: the pinned v5 replay row carries a margin field (value not used here)
        str(r["event_id"])
        for r in ic.jsonl(fc.V5_REPLAY)
        if str(r["event_id"]) in w2_all and r.get("margin") is not None
    }
    if w2_all - v5_has:
        raise SystemExit(f"{len(w2_all - v5_has)} W2 events have no pinned outcome row; read not claimed")
    w3_ids = [e for e, ok in zip(fr.event_id, _d().usable(fr) & (fr.window == "W3"), strict=True) if ok]
    if final_presence(w3_ids)["missing"]:
        raise SystemExit("usable W3 events without a local final; read not claimed")
    entry = claim_read(sha)
    scores = ic.inv_outcomes_2026(fr.event_id.tolist(), opt_in=args.opt_in)
    res = pipeline(fr, models, scores, rule["confirmation_family"]["members"], synthetic=False)
    res.update({"rule_sha256": sha, "read": entry, "id": "ncaaf-inv-features-result-261127"})
    nc.write_json(RESULT_JSON, res)
    CARD_MD.write_text(render(res, rule), encoding="utf-8")
    print(CARD_MD.read_text(encoding="utf-8"))
    return 0


def cmd_dryrun(_: argparse.Namespace) -> int:
    """Synthetic outcomes (v7.1 + noise) through the whole pipeline; no read is claimed, nothing is written to OUT."""
    rule = json.loads(RULE_PATH.read_text(encoding="utf-8"))
    models = frozen_models()
    fr = forward_frame()
    rng = np.random.default_rng(7)
    syn = {
        e: {"margin": float(round(m + rng.normal(0, 15))), "total": 50.0}
        for e, m in zip(fr.event_id, fr.base["v71_mu"], strict=True)
        if math.isfinite(m)
    }
    res = pipeline(fr, models, syn, rule["confirmation_family"]["members"], synthetic=True)
    print(
        json.dumps(
            {
                "status": res["status"],
                "shuffle": res["shuffled_outcome_check"]["worst_share"],
                "n_W2": res["n_W2"],
                "pnl_keys": res.get("pnl", {}).get("keys"),
            }
        )
    )
    return 0


# ================================================================================================ render
def _f(x: Any, nd: int = 3) -> str:
    return "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{nd}f}"


def _ci(s: Mapping[str, Any], nd: int = 3) -> str:
    return f"[{_f(s['ci95'][0], nd)}, {_f(s['ci95'][1], nd)}]"


def render(r: Mapping[str, Any], rule: Mapping[str, Any]) -> str:
    if r.get("status") != "OK":
        return (
            f"# NCAAF new features: read {r.get('status')}\n\n{json.dumps(r.get('shuffled_outcome_check'))}\n"
        )
    ref = r["references"]["W2"]
    L = [
        "# NCAAF new features on settled 2026 games: the one logged read",
        "",
        (
            f"Rule sha `{r['rule_sha256'][:12]}`, read {r['read']['read_at_utc']}. W2 n = {r['n_W2']} settled games "
            f"(v7.1 call + ESPN close); W3 n = {r['n_W3']} fresh games (capture line, descriptive)."
        ),
        "",
        "## References (W2)",
        "",
        "| Predictor | Margin MAE | RMSE | Bias (actual - pred) |",
        "|---|---|---|---|",
    ]
    for k, lab in (("served_v52", "Served v5.2 (v5 engine)"), ("v71", "v7.1"), ("close", "ESPN close")):
        x = ref[k]
        L.append(f"| {lab} | {_f(x['mae'])} | {_f(x['rmse'])} | {_f(x['bias'])} |")
    L += [
        "",
        "## Confirmation family",
        "",
        (
            "| Member | Label | Candidate MAE | Control MAE | Improvement vs control [95% CI week] | Holm p | MDE | "
            "vs served | vs close | Verdict |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for f in rule["confirmation_family"]["members"]:
        k = f"{f['arm']}:{f['group']}"
        c = r["candidates"][k]["W2"]
        s = c["mae_vs_control"]
        L.append(
            f"| {k} | {f['label']} | {_f(c['candidate']['mae'])} | {_f(c['control']['mae'])} | {_f(s['estimate'])} "
            f"{_ci(s)} | {_f(s.get('holm_p'))} | {_f(s.get('mde_points'))} | {_f(c['mae_vs_served']['estimate'])} "
            f"| {_f(c['mae_vs_close']['estimate'])} | {r['candidates'][k].get('verdict')} |"
        )
    L += [
        "",
        "## All candidates (DESCRIPTIVE except the family)",
        "",
        (
            "| Arm:group | MAE cand | MAE control | Impr. [95% CI week] | Cover Brier cand / control | ML Brier cand / "
            "control | W3 impr. |"
        ),
        "|---|---|---|---|---|---|---|",
    ]
    for k, c in r["candidates"].items():
        w = c["W2"]
        s = w["mae_vs_control"]
        L.append(
            f"| {k} | {_f(w['candidate']['mae'])} | {_f(w['control']['mae'])} | {_f(s['estimate'])} {_ci(s)} | "
            f"{_f(w['cover_brier']['candidate'], 4)} / {_f(w['cover_brier']['control'], 4)} | "
            f"{_f(w['ml_brier']['candidate'], 4)} / {_f(w['ml_brier']['control'], 4)} | "
            f"{_f(c.get('W3', {}).get('mae_vs_control_mean'))} |"
        )
    L += [
        "",
        "## PnL (spread, W2 first-sighting verified-quote keys, 1U, real ask, fee)",
        "",
        (
            "| Rule | Bets | W-L-P | Units net | ROI net % | 95% CI game | 95% CI week | Mean ask (cents) | "
            "iid ROI MDE (pts) |"
        ),
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, s in r["pnl"]["rules"].items():
        if not s.get("n"):
            L.append(f"| {name} | 0 | | | | | | | |")
            continue
        ci, cg = s.get("ci95_week_pct"), s.get("ci95_game_pct")
        L.append(
            f"| {name} | {s['n']} | {'-'.join(map(str, s['w_l_p']))} | {_f(s['units_net'], 2)} | "
            f"{_f(s['roi_net_pct'], 1)} | {'n/a' if cg is None else f'[{cg[0]:.1f}, {cg[1]:.1f}]'} | "
            f"{'n/a' if ci is None else f'[{ci[0]:.1f}, {ci[1]:.1f}]'} | "
            f"{_f(s['mean_ask_cents'], 1)} | {_f(s['iid_roi_mde_pts'], 1)} |"
        )
    sh = r["shuffled_outcome_check"]
    L += ["", f"Shuffled-outcome check: worst share {sh['worst_share']:.3f} (stop above {LEAK_SHARE})."]
    text = "\n".join(L) + "\n"
    nc.assert_no_american_odds(text)
    return text


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("pin", "verify-pin", "coverage", "dryrun"):
        sub.add_parser(c)
    r = sub.add_parser("run")
    r.add_argument("--opt-in", default=None)
    args = ap.parse_args()
    return {
        "pin": cmd_pin,
        "verify-pin": cmd_verify_pin,
        "coverage": cmd_coverage,
        "dryrun": cmd_dryrun,
        "run": cmd_run,
    }[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
