"""quick-261127-daily-ncaaf: NCAAF daily (game-day) profit and accuracy rerun on settled 2026 games.

Operator 2026-11-27: judge (1) accuracy vs actual results and (2) PnL per day, on 1U flat and on the live
edge-scaled units. Brief: ``.planning/quick/261127-fwd-forward-read-2026-27/BRIEF-DAILY-PROFIT.md``.

Protocol (blocking order; every step is committed before the next):
``build``      OUTCOME-FREE. All-model first-sighting keys (earliest per event, market and contract selection) with
               a verified two-sided Polymarket quote and the recovered real ask; per key the probability of every
               model: S = the served champion as served (cfb-structural-v5 for events before 2026-11-23, v5.2
               after; its own ledger row created at or before the quote + 15 min, else NO_CALL), R = v7.1 raw,
               C = the research candidate (v7.1 ML, V6-calibrated spread, V7 total), and the four pinned feature
               candidates (``features.py``). v7.1-based probabilities are NO_CALL when a game became admitted
               between the quote and v7.1's fit. Served-as-served rows with their stored ledger units. Day =
               Eastern game day of the event; the dev / test split is fixed here from the final flag only.
``rule``       the addendum (grid, K, split, criterion, sizing, comparators, frozen feature fits) + sha256.
``verify-pin`` recompute it.
``dev-read``   --opt-in: the one logged DEV read. Joins outcomes of dev-day events ONLY, evaluates the grid on dev
               days, picks one rule per sizing by the pre-fixed criterion and writes ``pinned_rules.json`` + sha.
``test-read``  --opt-in: the one logged TEST read (refused until the pinned rules are committed): the pinned rules
               on test days, the comparators, the day-by-day expanding walk-forward, the feature candidates'
               accuracy and PnL, the rebated-fee sensitivity.
``scoreboard`` read-only forward tracker (see ``scoreboard.py``).

Read-only on the runtime ledger and stores; nothing is served, promoted or written outside this task's dirs.
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
import subprocess
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
for _p in (
    HERE,
    HERE.parent / "inv_features_261127",
    HERE.parent / "forward_261127",
    HERE.parent / "cmp_v71_v62_261127",
    HERE.parent / "challenger_261127",
    HERE.parent,
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import challenger as ch
import cmp
import daily_core as dc
import features as F

pnl = cmp.pnl
fw = cmp.fw
fc = cmp.fc
nc = cmp.nc
REPO = fw.REPO
OUT = REPO / "outputs" / "ncaaf" / "daily_261127"
KEYS = OUT / "keys.jsonl"
SERVED = OUT / "served_rows.jsonl"
GAMES = OUT / "games_2026.jsonl"
MANIFEST = OUT / "manifest.json"
COVERAGE = OUT / "coverage.json"
FAMILY = OUT / "feature_family_frozen.json"
DEV_RESULT = OUT / "dev_result.json"
PINNED = HERE / "pinned_rules_261127.json"
PINNED_SHA = HERE / "pinned_rules_261127.sha256"
RESULT = OUT / "result.json"
CARD = OUT / "card.md"
READ_LOG = OUT / "read_log.jsonl"
RULE_PATH = HERE / "rule_daily_261127.json"
RULE_SHA_PATH = HERE / "rule_daily_261127.sha256"
OPT_IN_TOKEN = "I-ACCEPT-NCAAF-DAILY-2026-READ"
V52_FROM = "2026-11-23T00:00"
CHAMPIONS = ("cfb-structural-v5", "cfb-structural-v5.2")
SERVED_TOL_MIN = 15
DEV_FRACTION = 0.60
FEATURE_MODELS = ("FmV", "FmL", "FtV", "FtL")
FEATURE_LABEL = {
    "FmV": "margin V:E (v7.1 + early-season prior carry-over)",
    "FmL": "margin L:E (line + early-season prior carry-over)",
    "FtV": "total V:N9 (v7.1 total + SP+/poll priors)",
    "FtL": "total L:N6 (line total + EPA)",
}
OTHER = {"home": "away", "away": "home", "over": "under", "under": "over"}


class DailyOptInError(PermissionError):
    """A 2026 outcome was requested without this task's explicit opt-in token."""


def require_opt_in(token: str | None) -> None:
    if token != OPT_IN_TOKEN:
        raise DailyOptInError(
            f"2026 outcomes are read only with the explicit opt-in token ({OPT_IN_TOKEN!r})"
        )


def _t(s: str) -> Any:
    return cmp.t(s)


def champion_for(start: str) -> str:
    return CHAMPIONS[0] if str(start)[:16] < V52_FROM else CHAMPIONS[1]


# ================================================================================================ served (read-only)
def champion_rows(db: Path) -> dict[str, list[dict[str, Any]]]:
    conn = sqlite3.connect(f"{Path(db).resolve().as_uri()}?mode=ro", uri=True, timeout=10.0)
    try:
        rows = conn.execute(
            "SELECT model_id, event_id, market_type, selection, line, model_probability, created_at_utc, pick_id, "
            "ledger_tier, units FROM ledger_records WHERE sport = 'ncaaf' AND model_id IN (?, ?)",
            CHAMPIONS,
        ).fetchall()
    finally:
        conn.close()
    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for m, e, mt, sel, line, p, ts, pid, tier, units in rows:
        if p is None:
            continue
        out[str(e)].append(
            {
                "model": m,
                "market": str(mt).lower(),
                "sel": str(sel).lower(),
                "line": None if line is None or str(mt).lower() == "moneyline" else float(line),
                "p": float(p),
                "created": str(ts),
                "pick_id": pid,
                "tier": tier,
                "units": None if units is None else float(units),
            }
        )
    return out


def served_prob(rows: Sequence[Mapping[str, Any]], k: Mapping[str, Any]) -> tuple[float | None, str]:
    """The champion's probability for the key's contract from its latest row at or before quote + 15 min."""
    from datetime import timedelta

    champ = champion_for(k["start"])
    limit = _t(k["created_at_utc"]) + timedelta(minutes=SERVED_TOL_MIN)
    mk, sel, line = k["market"], k["sel"], k["cline"]
    best: tuple[str, float] | None = None
    for r in rows:
        if r["model"] != champ or r["market"] != mk or _t(r["created"]) > limit:
            continue
        if mk == "moneyline":
            p = r["p"] if r["sel"] == sel else (1 - r["p"] if r["sel"] == OTHER[sel] else None)
        else:
            l2 = -line if mk == "spread" else line
            if r["sel"] == sel and r["line"] == line:
                p = r["p"]
            elif r["sel"] == OTHER[sel] and r["line"] == l2:
                p = 1 - r["p"]
            else:
                p = None
        if p is None:
            continue
        if best is None or r["created"] > best[0]:
            best = (r["created"], p)
    if best is None:
        has_any = any(r["model"] == champ and r["market"] == mk for r in rows)
        return None, "NO_CALL_SERVED_LINE_NOT_PRICED" if has_any else "NO_CALL_SERVED_NO_ROW"
    return best[1], "ok"


# ================================================================================================ feature candidates
class FeatureBook:
    """The four pinned feature candidates on v7.1's 2026 rows (walk + W3), frozen fits only."""

    def __init__(
        self, rows: Sequence[Mapping[str, Any]], book: Any, family: Sequence[Mapping[str, Any]]
    ) -> None:
        x, ids = F.frame_2026(rows)
        self.pos = {e: i for i, e in enumerate(ids)}
        self.book = book
        self.models = {}
        name = {("margin", "V"): "FmV", ("margin", "L"): "FmL", ("total", "V"): "FtV", ("total", "L"): "FtL"}
        for m in family:
            key = name[(m["target"], m["arm"])]
            arr = x[m["cols"]].to_numpy(float)
            self.models[key] = {"spec": m, "adj": F.predict_json(m, arr)}

    def adj(self, name: str, e: str) -> float:
        return float(self.models[name]["adj"][self.pos[e]])

    def prob(self, name: str, e: str, market: str, sel: str, line: float | None) -> float | None:
        from scipy.stats import norm

        target = "margin" if name.startswith("Fm") else "total"
        if (target == "margin" and market == "total") or (target == "total" and market != "total"):
            return None
        if name.endswith("L") and market == "moneyline":
            return None
        m = self.models[name]
        a = float(m["adj"][self.pos[e]])
        if not math.isfinite(a):
            return None
        bi = self.book.pos[e]
        pr = self.book.pr
        if name.endswith("L"):
            ph = float(norm.cdf(a / m["spec"]["resid_sd"]))
            first = sel in ("home", "over")
            return ph if first else 1 - ph
        if market == "moneyline":
            ph = pnl.shift(float(pr["p_home"][bi]), a, float(pr["sd"][bi]))
            return ph if sel == "home" else 1 - ph
        if market == "spread":
            p0 = fc.cover_prob(pr["pmf"][bi], -line if sel == "home" else line)
            if not math.isfinite(p0):
                return None
            ph = pnl.shift(p0, a, float(pr["sd"][bi]))
            return ph if sel == "home" else 1 - ph
        p0 = fc.over_prob(pr["tpmf"][bi], line)
        if not math.isfinite(p0):
            return None
        po = pnl.shift(p0, a, float(pr["tsd"][bi]))
        return po if sel == "over" else 1 - po


# ================================================================================================ build
def cmd_build(_: argparse.Namespace) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rp = fc.runtime_paths()
    db = rp.ledgers_db
    led = fc.first_sightings(db)
    ask_counts = fc.recover_asks(led, Path(rp.runtime_root))
    v6 = cmp.v6_calibrators()
    rows_b = cmp.v71_rows_B()
    book = cmp.V71Book(rows_b, v6)
    spec = ch.candidate_spec()
    cand = ch.candidate_preds(rows_b, spec)
    by_id = {str(r["event_id"]): r for r in rows_b}
    kicks = cmp.schedule_kickoffs()
    done = cmp.completed_ids()
    walk_ids = {e for e, r in by_id.items() if r["src"] == "walk"}
    final = done | walk_ids
    family = F.frozen_family()
    nc.write_json(FAMILY, family)
    fb = FeatureBook(rows_b, book, family)
    champ = champion_rows(db)

    keys_all = pnl.key_rows(cmp._Shim(led), per_model=False)
    keys, nocall = [], Counter()
    funnel = defaultdict(Counter)
    for r in led:
        dte = nc.eastern_date(r["event_start_utc"]) if r.get("event_start_utc") else ""
        funnel[dte]["verified_first_sightings"] += 1
        if "ask" in r:
            funnel[dte]["ask_recovered"] += 1
            if r.get("identity") == "match" and r.get("contract") is not None:
                funnel[dte]["identity_match"] += 1
    for k in keys_all:
        e = str(k["event_id"])
        if k["date"] != nc.eastern_date(k["start"]):
            raise RuntimeError(f"key date is not the Eastern game day: {k['key']}")
        funnel[k["date"]]["keys"] += 1
        if e not in final:
            funnel[k["date"]]["keys_not_final_at_build"] += 1
            continue
        ask = float(k["ask"])
        rec = {
            "key": k["key"],
            "event_id": e,
            "market": k["market"],
            "sel": k["sel"],
            "cline": k["cline"],
            "ask": ask,
            "fee": dc.fee(ask),
            "hurdle": ask + dc.fee(ask),
            "quote_utc": k["created_at_utc"],
            "start": k["start"],
            "date": k["date"],
            "week": k["week"],
            "first_model": k["model_id"],
            "first_tier": k["ledger_tier"],
            "champion": champion_for(k["start"]),
            "p": {},
            "no_call": {},
        }
        ps, why = served_prob(champ.get(e, []), k)
        rec["p"]["S"] = ps
        if ps is None:
            rec["no_call"]["S"] = why
            nocall[f"S:{why}"] += 1
        if e in by_id and cmp.v71_known_at(k["created_at_utc"], by_id[e]["decision"], kicks):
            i = book.pos[e]
            rec["p"]["R"] = book.raw(e, k["market"], k["sel"], k["cline"])
            rec["p"]["C"] = float(ch.cand_contract_prob(cand, i, k["market"], k["sel"], k["cline"]))
            for name in FEATURE_MODELS:
                if e in fb.pos:
                    rec["p"][name] = fb.prob(name, e, k["market"], k["sel"], k["cline"])
        else:
            why = "NO_CALL_V71_NOT_IN_SET" if e not in by_id else "NO_CALL_V71_TIMING"
            for name in ("R", "C", *FEATURE_MODELS):
                rec["p"][name] = None
                rec["no_call"][name] = why
            nocall[f"R:{why}"] += 1
        for name, v in list(rec["p"].items()):
            if v is not None and not math.isfinite(v):
                rec["p"][name] = None
                rec["no_call"][name] = "NO_CALL_NONFINITE"
        keys.append(rec)

    # served as served: each champion's own first sightings, earliest per (tier, model, event, market)
    units_by_pick = {r["pick_id"]: r["units"] for rs in champ.values() for r in rs}
    served = {}
    for k in pnl.key_rows(cmp._Shim(led), per_model=True):
        e = str(k["event_id"])
        if k["model_id"] not in CHAMPIONS or k["model_id"] != champion_for(k["start"]) or e not in final:
            continue
        g = (k["ledger_tier"], k["model_id"], e, k["market"])
        if g in served and str(served[g]["quote_utc"]) <= str(k["created_at_utc"]):
            continue
        ask = float(k["ask"])
        served[g] = {
            "key": k["key"],
            "contract_key": f"{e}|{k['market']}|{k['sel']}",
            "tier": k["ledger_tier"],
            "model": k["model_id"],
            "event_id": e,
            "market": k["market"],
            "sel": k["sel"],
            "cline": k["cline"],
            "ask": ask,
            "hurdle": ask + dc.fee(ask),
            "quote_utc": k["created_at_utc"],
            "start": k["start"],
            "date": k["date"],
            "week": k["week"],
            "ledger_units": units_by_pick.get(k["pick_id"]),
            "ledger_p": k.get("model_probability"),
            "ledger_market_p": k.get("market_probability"),
            "pick_id": k["pick_id"],
        }
    served_rows = sorted(served.values(), key=lambda x: (x["quote_utc"], x["key"]))

    # sizing parity: the reimplemented ledger rule vs stored units on the champion's own rows
    parity = Counter()
    conn = sqlite3.connect(f"{Path(db).resolve().as_uri()}?mode=ro", uri=True, timeout=10.0)
    try:
        prow = conn.execute(
            "SELECT model_probability, market_probability, units FROM ledger_records WHERE sport = 'ncaaf' "
            "AND model_id IN (?, ?) AND created_at_utc >= '2026-11-25' AND model_probability IS NOT NULL "
            "AND market_probability IS NOT NULL AND units IS NOT NULL",
            CHAMPIONS,
        ).fetchall()
    finally:
        conn.close()
    for p, m, u in prow:
        parity["rows"] += 1
        parity["match_0.01"] += abs(dc.ledger_units(float(p), float(m)) - float(u)) <= 0.011

    days = sorted({k["date"] for k in keys})
    n_dev = math.ceil(DEV_FRACTION * len(days))
    split = {"dev_days": days[:n_dev], "test_days": days[n_dev:]}
    games = [
        {
            "event_id": e,
            "src": r["src"],
            "start_utc": r["start_utc"],
            "date": nc.eastern_date(r["start_utc"]),
            "final_at_build": e in final,
        }
        for e, r in sorted(by_id.items())
    ]
    nc.write_jsonl(KEYS, keys)
    nc.write_jsonl(SERVED, served_rows)
    nc.write_jsonl(GAMES, games)
    man = {
        "id": "ncaaf-daily-build-261127",
        "as_of_utc": fw.now_iso(),
        "outcome_free": True,
        "keys": len(keys),
        "keys_by_market": dict(Counter(k["market"] for k in keys)),
        "served_rows": len(served_rows),
        "served_by_tier_model": dict(Counter(f"{r['tier']}|{r['model']}" for r in served_rows)),
        "split": split,
        "days": days,
        "no_call": dict(nocall),
        "prob_available": {
            m: sum(1 for k in keys if k["p"].get(m) is not None) for m in ("S", "R", "C", *FEATURE_MODELS)
        },
        "ask_recovery": ask_counts,
        "funnel_by_day": {d: dict(c) for d, c in sorted(funnel.items()) if d >= "2026-10-15"},
        "sizing_parity_since_2026-11-25": dict(parity),
        "keys_sha256": nc.file_sha256(KEYS),
        "served_sha256": nc.file_sha256(SERVED),
        "games_sha256": nc.file_sha256(GAMES),
        "family_sha256": nc.file_sha256(FAMILY),
        "code_sha256": {
            p.name: nc.file_sha256(p) for p in (Path(__file__), HERE / "daily_core.py", HERE / "features.py")
        },
    }
    nc.write_json(MANIFEST, man)
    print(json.dumps({k: v for k, v in man.items() if k not in ("ask_recovery", "funnel_by_day")}, indent=1))
    return 0


# ================================================================================================ coverage
def load_keys() -> list[dict[str, Any]]:
    return list(fc._jsonl(KEYS))


def cmd_coverage(_: argparse.Namespace) -> int:
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    keys = load_keys()
    dev = set(man["split"]["dev_days"])
    per_day = defaultdict(Counter)
    for k in keys:
        per_day[k["date"]][k["market"]] += 1
    counts = {}
    for sizing in ("flat",):
        for r in dc.grid():
            b = dc.select([k for k in keys if k["date"] in dev], r)
            counts[dc.rule_id(r)] = len(b)
    elig = sum(1 for v in counts.values() if v >= dc.MIN_BETS)
    sat = sorted(d for d in man["days"] if _weekday(d) == 5)
    cov = {
        "id": "ncaaf-daily-coverage-261127",
        "as_of_utc": fw.now_iso(),
        "outcome_free": True,
        "keys_by_day_market": {d: dict(c) for d, c in sorted(per_day.items())},
        "saturdays": sat,
        "share_of_keys_on_saturdays": sum(sum(per_day[d].values()) for d in sat) / max(1, len(keys)),
        "dev_bets_per_rule": counts,
        "rules_with_ge_min_bets_on_dev": elig,
        "K_grid_per_sizing": len(dc.grid()),
        "note": "bet counts use probabilities and asks only; no outcome",
    }
    nc.write_json(COVERAGE, cov)
    print(json.dumps({k: v for k, v in cov.items() if k != "dev_bets_per_rule"}, indent=1))
    return 0


def _weekday(d: str) -> int:
    from datetime import date

    return date.fromisoformat(d).weekday()


# ================================================================================================ rule
def build_rule() -> dict[str, Any]:
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    fam = json.loads(FAMILY.read_text(encoding="utf-8"))
    scr = json.loads(F.SCREEN_JSON.read_text(encoding="utf-8"))
    return {
        "id": "ncaaf-daily-profit-rule-261127",
        "brief": ".planning/quick/261127-fwd-forward-read-2026-27/BRIEF-DAILY-PROFIT.md",
        "extends": {
            "forward_pnl_rule_sha256": nc.file_sha256(fw.RULE_PATH.parent / "rule_forward_pnl_261127.json"),
            "challenger_rule_sha256": nc.file_sha256(ch.RULE_PATH),
            "cmp_rule_sha256": nc.file_sha256(cmp.RULE_PATH),
        },
        "inputs": {
            "keys_sha256": man["keys_sha256"],
            "served_sha256": man["served_sha256"],
            "games_sha256": man["games_sha256"],
            "feature_family_sha256": man["family_sha256"],
            "features_screen_sha256": nc.file_sha256(F.SCREEN_JSON),
        },
        "day": "Eastern game day of the event start (nc.eastern_date)",
        "split": {
            **man["split"],
            "rule": f"earliest ceil({DEV_FRACTION} x n) of the days with a final key, chronological",
        },
        "pnl": "stake x (1 / (ask + 0.07 ask (1 - ask)) - 1) on a win, -stake on a loss, 0 on a push",
        "fee_sensitivity": "rebated 0.0695 x 30% x p (1 - p), reported for the pinned rules only",
        "grid": {
            "models": {
                "S": "served champion as served (v5 before 2026-11-23, v5.2 after), PIT row",
                "R": "v7.1 raw (frozen through 2025)",
                "C": "research candidate: v7.1 ML, V6 beta spread, V7 total head (frozen through 2025)",
                "ENS": "mean of S and C",
                "AGREE": "S and R both clear the hurdle on the contract; S's probability",
            },
            "markets": list(dc.MARKETS),
            "min_net_edge": list(dc.MIN_EDGES),
            "price_bands": list(dc.PRICE_BANDS),
            "dedupe": list(dc.DEDUPES),
            "bet_rule": "p - ask - fee >= min_net_edge; earliest qualifying key per (event, market); 'game' keeps "
            "the highest-edge one per event",
            "K_per_sizing": len(dc.grid()),
            "K_total": len(dc.grid()) * len(dc.SIZINGS),
        },
        "sizing": {
            "flat": "1U per bet",
            "edge": "ledger units (ledger._edge_sized_units), 5U per game shared across markets, 100U per day",
        },
        "selection": {
            "criterion": "on DEV days only: max mean daily PnL over the dev calendar (zero-bet days count 0), "
            f"eligible only with >= {dc.MIN_BETS} bets on >= {dc.MIN_ACTIVE_DAYS} active days; ties: % positive "
            "active days, then fewer bets",
            "per_sizing": True,
            "if_dev_best_not_positive": "pinned anyway and labelled NO PROFITABLE RULE ON DEV; the test read "
            "reports it; the verdict cannot be profitable",
            "test_family": "K_test = 2 (one pinned rule per sizing), Holm on the one-sided day-bootstrap p of mean "
            "daily PnL <= 0",
        },
        "walk_forward": "for each day d from the 5th key day on, the rule chosen by the same criterion on days < d "
        "(none eligible: no bet), applied to day d; same grid; both sizings",
        "comparators": {
            "served_as_served": "champion's own first-sighting rows per tier, earliest per (tier, model, event, "
            "market); flat 1U and stored ledger units",
            "buyer_gate": "the live buyer's NCAAF gate on S: p >= 50%, p - ask(cent) in [2%, 12%], ML ask <= 65c, "
            "|spread| <= 21.5, stake = min(ledger units, game room) x (0.5..1.0 by edge)",
        },
        "features": {
            "screen": "features_screen.json (prior seasons only), K_total "
            f"{scr['K_total']} (38 cited + {scr['K_new']} new), nothing passes",
            "family_K_c": len(fam),
            "frozen": [
                {k: f[k] for k in ("target", "arm", "group", "alpha", "variant", "coef_sha256", "label")}
                for f in fam
            ],
            "accuracy": "per member, MAE improvement vs its control (anchor + train mean residual) on settled "
            "2026 games: W2 at the ESPN close, W3 at the last pre-kickoff capture line; Holm over K_c; bar: "
            "lower 95% bound (date bootstrap) > 0",
            "pnl": "fixed rule, never tuned: p - ask - fee >= 0, earliest per (event, market), both sizings, "
            "all key days; L arms priced at the contract's own line (line + correction); DESCRIPTIVE",
        },
        "reads": "dev-read once (dev-day events only), then pinned rules committed, then test-read once; "
        "read_log.jsonl in outputs/ncaaf/daily_261127",
        "provisional": "all 2026 settled games were read by earlier phases (forward, challenger W2/W3, cmp, inv-*); "
        "the test days (mostly 2026-11-21) are not fresh to this analyst; only the forward scoreboard is "
        "confirmatory",
        "opt_in_token": OPT_IN_TOKEN,
    }


def rule_sha() -> tuple[bool, str]:
    sha = nc.canonical_sha256(json.loads(RULE_PATH.read_text(encoding="utf-8")))
    return RULE_SHA_PATH.read_text(encoding="utf-8").strip() == sha, sha


def cmd_rule(_: argparse.Namespace) -> int:
    rule = build_rule()
    nc.write_json(RULE_PATH, rule)
    sha = nc.canonical_sha256(rule)
    RULE_SHA_PATH.write_text(sha + "\n", encoding="utf-8", newline="\n")
    print(sha)
    return 0


def cmd_verify_pin(_: argparse.Namespace) -> int:
    ok, sha = rule_sha()
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    rule = json.loads(RULE_PATH.read_text(encoding="utf-8"))
    inputs_ok = rule["inputs"]["keys_sha256"] == nc.file_sha256(KEYS) == man["keys_sha256"]
    print(json.dumps({"rule_sha_ok": ok, "sha256": sha, "keys_ok": inputs_ok}))
    return 0 if ok and inputs_ok else 2


# ================================================================================================ reads
def committed(paths: Sequence[Path]) -> bool:
    for p in paths:
        rel = p.relative_to(REPO).as_posix()
        if subprocess.run(
            ["git", "ls-files", "--error-unmatch", rel], cwd=REPO, capture_output=True, check=False
        ).returncode:
            return False
        if subprocess.run(["git", "diff", "--quiet", "HEAD", "--", rel], cwd=REPO, check=False).returncode:
            return False
    return True


def claim(phase: str, sha: str, log: Path = READ_LOG) -> dict[str, Any]:
    """One read per phase: refuse when the log already holds this phase (any sha)."""
    if log.is_file():
        for line in log.read_text(encoding="utf-8").splitlines():
            if line.strip() and json.loads(line).get("phase") == phase:
                raise SystemExit(f"{phase} read already claimed; a second read is refused")
    entry = {"phase": phase, "rule_sha256": sha, "claimed_utc": fw.now_iso()}
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")
    return entry


def outcomes_2026(events: Sequence[str], *, opt_in: str | None) -> tuple[dict[str, dict[str, float]], dict]:
    """Settled 2026 outcomes: walk-cohort games from the sha-pinned v5 replay rows, the rest from local finals."""
    require_opt_in(opt_in)
    want = {str(e) for e in events}
    cohort = want & set(fc.forward_meta())
    out: dict[str, dict[str, float]] = {}
    audit: dict[str, Any] = {"requested": len(want)}
    if cohort:
        o, a = fc.forward_outcomes(sorted(cohort), opt_in=fc.OPT_IN_TOKEN)
        out.update(o)
        audit["walk"] = a
    scores, a2 = fc.forward_scores(opt_in=fc.OPT_IN_TOKEN)
    audit["finals"] = a2
    for e in sorted(want - set(out)):
        if e in scores:
            out[e] = {"margin": scores[e]["margin"], "total": scores[e]["total"]}
    audit["joined"] = len(out)
    audit["missing"] = sorted(want - set(out))
    return out, audit


def won_map(keys: Sequence[Mapping[str, Any]], outcomes: Mapping[str, Mapping[str, float]]) -> dict[str, Any]:
    out = {}
    for k in keys:
        sc = outcomes.get(k["event_id"])
        if sc is not None:
            out[k["key"]] = fc.grade_contract((k["sel"], k["cline"]), k["market"], sc)
    return out


def eval_rule(keys, rule, sizing, won, days, rate=dc.FEE_RATE) -> tuple[list[dict], list[dict]]:
    bets = dc.settle(dc.size(dc.select(keys, rule), sizing), won, rate)
    return bets, dc.daily_series(bets, days)


def served_bets(served: Sequence[Mapping[str, Any]], tier: str, sizing: str, won_c: Mapping[str, Any]):
    out = []
    for r in served:
        if r["tier"] != tier or r["contract_key"] not in won_c:
            continue
        stake = 1.0 if sizing == "flat" else float(r["ledger_units"] or 1.0)
        w = won_c[r["contract_key"]]
        out.append({**r, "stake": stake, "won": w, "pnl": stake * dc.bet_return(w, r["ask"])})
    return out


def served_won(
    served: Sequence[Mapping[str, Any]], outcomes: Mapping[str, Mapping[str, float]]
) -> dict[str, Any]:
    out = {}
    for r in served:
        sc = outcomes.get(r["event_id"])
        if sc is not None:
            out[r["contract_key"]] = fc.grade_contract((r["sel"], r["cline"]), r["market"], sc)
    return out


def dev_scope(
    keys: Sequence[Mapping[str, Any]], served: Sequence[Mapping[str, Any]], dev_days: Sequence[str]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Keys, served rows and the event ids whose outcomes the DEV read may join: dev-day rows only. An event with
    any key on a test day is refused outright (an event has one game day, so this never fires on clean input)."""
    dd = set(dev_days)
    k_dev = [dict(k) for k in keys if k["date"] in dd]
    s_dev = [dict(r) for r in served if r["date"] in dd]
    events = {k["event_id"] for k in k_dev} | {r["event_id"] for r in s_dev}
    leak = {k["event_id"] for k in keys if k["date"] not in dd} & events
    if leak:
        raise RuntimeError(f"dev read would join test-day events: {sorted(leak)[:3]}")
    return k_dev, s_dev, sorted(events)


def synthetic_outcomes(events: Sequence[str], seed: int = 5) -> tuple[dict[str, dict[str, float]], dict]:
    """DRY RUN only: fake finals (no real outcome is read) to exercise the read plumbing end to end."""
    rng = np.random.default_rng(seed)
    out = {str(e): {"margin": float(rng.normal(3, 17)), "total": float(rng.normal(52, 15))} for e in events}
    return out, {"synthetic": True, "joined": len(out), "missing": []}


def _dry_paths(dry: Path) -> None:
    global DEV_RESULT, PINNED, PINNED_SHA, RESULT
    dry.mkdir(parents=True, exist_ok=True)
    DEV_RESULT, PINNED, PINNED_SHA, RESULT = (
        dry / "dev_result.json",
        dry / "pinned_rules.json",
        dry / "pinned_rules.sha256",
        dry / "result.json",
    )


def cmd_dev_read(args: argparse.Namespace) -> int:
    dry = getattr(args, "dry_run", None)
    if dry:
        _dry_paths(Path(dry))
    else:
        require_opt_in(args.opt_in)
    ok, sha = rule_sha()
    if not ok:
        print("MISMATCH: the rule pin does not verify", file=sys.stderr)
        return 2
    inputs = [RULE_PATH, RULE_SHA_PATH, MANIFEST, KEYS, SERVED, GAMES, FAMILY, COVERAGE, Path(__file__)]
    if not dry and not committed([*inputs, HERE / "daily_core.py"]):
        print("rule inputs not committed (or dirty)", file=sys.stderr)
        return 2
    rule = json.loads(RULE_PATH.read_text(encoding="utf-8"))
    dev_days = list(rule["split"]["dev_days"])
    keys, served, events = dev_scope(load_keys(), list(fc._jsonl(SERVED)), dev_days)
    if dry:
        entry = {"phase": "dry-run"}
        outcomes, audit = synthetic_outcomes(events)
    else:
        entry = claim("dev", sha)
        outcomes, audit = outcomes_2026(events, opt_in=args.opt_in)
    won = won_map(keys, outcomes)
    won_c = served_won(served, outcomes)
    res: dict[str, Any] = {
        "id": "ncaaf-daily-dev-result-261127",
        "rule_sha256": sha,
        "read": entry,
        "audit": audit,
    }
    pinned = {}
    for sizing in dc.SIZINGS:
        per = {}
        stats = {}
        for r in dc.grid():
            rid = dc.rule_id(r)
            bets, series = eval_rule(keys, r, sizing, won, dev_days)
            per[rid] = series
            stats[rid] = {k: v for k, v in dc.day_stats(series, bets).items() if k != "weekly_pnl"}
        best, info = dc.choose(per)
        res[f"grid_{sizing}"] = stats
        res[f"choice_{sizing}"] = {"rule": best, **info}
        mean = stats[best]["mean_daily_pnl"] if best else None
        pinned[sizing] = {
            "rule_id": best,
            "rule": next((r for r in dc.grid() if dc.rule_id(r) == best), None),
            "dev_mean_daily_pnl": mean,
            "label": "DEV-BEST" if (mean is not None and mean > 0) else "NO PROFITABLE RULE ON DEV",
        }
    for sizing in dc.SIZINGS:
        for tier in ("main", "flat"):
            b = served_bets(served, tier, sizing, won_c)
            res[f"served_as_served_{tier}_{sizing}"] = dc.day_stats(dc.daily_series(b, dev_days), b)
        bb = dc.settle(dc.size_buyer(dc.buyer_bets(keys), sizing), won)
        res[f"buyer_gate_{sizing}"] = dc.day_stats(dc.daily_series(bb, dev_days), bb)
    nc.write_json(DEV_RESULT, res)
    pin = {
        "id": "ncaaf-daily-pinned-rules-261127",
        "rule_sha256": sha,
        "dev_result_sha256": nc.file_sha256(DEV_RESULT),
        "pinned": pinned,
        "K_selected_from": len(dc.grid()),
        "expected_max_null_daily_sharpe_dev": dc.expected_max_sharpe(len(dc.grid()), len(dev_days)),
    }
    nc.write_json(PINNED, pin)
    PINNED_SHA.write_text(nc.canonical_sha256(pin) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(pinned, indent=1))
    for sizing in dc.SIZINGS:
        print(sizing, json.dumps(res[f"grid_{sizing}"][pinned[sizing]["rule_id"]], indent=0)[:1200])
    return 0


def pinned_sha_ok() -> bool:
    pin = json.loads(PINNED.read_text(encoding="utf-8"))
    return PINNED_SHA.read_text(encoding="utf-8").strip() == nc.canonical_sha256(pin)


# ================================================================================================ test read
def served_history_rows(final: set[str]) -> list[dict[str, Any]]:
    """OUTCOME-FREE. Served as served with the true champion history: per event, the model of its earliest
    Main-tier ledger row (v2 / v3 / v4 / v5 / v5.2 over 2026-10-20..11-26), and that model's own first-sighting
    verified-quote rows on the Main and Flat tiers, earliest per (tier, model, event, market), stored units."""
    rp = fc.runtime_paths()
    db = rp.ledgers_db
    conn = sqlite3.connect(f"{Path(db).resolve().as_uri()}?mode=ro", uri=True, timeout=10.0)
    try:
        main = conn.execute(
            "SELECT event_id, model_id, created_at_utc FROM ledger_records WHERE sport = 'ncaaf' "
            "AND ledger_tier = 'main' ORDER BY created_at_utc"
        ).fetchall()
        units = dict(
            conn.execute("SELECT pick_id, units FROM ledger_records WHERE sport = 'ncaaf'").fetchall()
        )
    finally:
        conn.close()
    champ: dict[str, str] = {}
    for e, m, _ in main:
        champ.setdefault(str(e), m)
    led = fc.first_sightings(db)
    fc.recover_asks(led, Path(rp.runtime_root))
    best: dict[tuple, dict[str, Any]] = {}
    for k in pnl.key_rows(cmp._Shim(led), per_model=True):
        e = str(k["event_id"])
        if e not in final or champ.get(e) != k["model_id"] or k["date"] < "2026-10-20":
            continue
        g = (k["ledger_tier"], k["model_id"], e, k["market"])
        if g in best and str(best[g]["quote_utc"]) <= str(k["created_at_utc"]):
            continue
        ask = float(k["ask"])
        best[g] = {
            "key": k["key"],
            "contract_key": f"{e}|{k['market']}|{k['sel']}",
            "tier": k["ledger_tier"],
            "model": k["model_id"],
            "event_id": e,
            "market": k["market"],
            "sel": k["sel"],
            "cline": k["cline"],
            "ask": ask,
            "quote_utc": k["created_at_utc"],
            "date": k["date"],
            "week": k["week"],
            "ledger_units": units.get(k["pick_id"]),
        }
    return sorted(best.values(), key=lambda x: (x["quote_utc"], x["key"]))


def walk_forward(keys, sizing, won, days, start_index=4) -> dict[str, Any]:
    rules = dc.grid()
    per_rule_bets = {}
    for r in rules:
        rid = dc.rule_id(r)
        per_rule_bets[rid] = dc.settle(dc.size(dc.select(keys, r), sizing), won)
    series, choices, wf_bets = [], [], []
    for i in range(start_index, len(days)):
        prior = days[:i]
        per = {
            rid: dc.daily_series([b for b in bs if b["date"] in set(prior)], prior)
            for rid, bs in per_rule_bets.items()
        }
        best, _ = dc.choose(per)
        day_b = [b for b in per_rule_bets[best] if b["date"] == days[i]] if best else []
        wf_bets += day_b
        s = dc.daily_series(day_b, [days[i]])[0]
        series.append({**s, "rule": best})
        choices.append(best)
    return {
        "series": series,
        "stats_all": dc.day_stats(series, wf_bets),
        "distinct_rules": len({c for c in choices if c}),
        "bets": wf_bets,
    }


def feature_accuracy(rows_b, book, fb, outcomes) -> dict[str, Any]:
    from scipy.stats import norm

    meta = fc.forward_meta()
    closes, _ = fc.forward_closes(meta)
    w3 = {str(r["event_id"]): r for r in cmp.w3_rows()}
    rec = []
    for r in rows_b:
        e = str(r["event_id"])
        if e not in outcomes or e not in fb.pos:
            continue
        if r["src"] == "walk":
            ln = closes.get(e) or {}
            win = "W2"
        else:
            ln = (w3.get(e) or {}).get("line") or {}
            win = "W3"
        hsl, tl = ln.get("hsl"), ln.get("total")
        rec.append({"e": e, "win": win, "date": nc.eastern_date(r["start_utc"]), "hsl": hsl, "tl": tl})
    out: dict[str, Any] = {}
    pvals = []
    for name in FEATURE_MODELS:
        m = fb.models[name]["spec"]
        tgt, arm = m["target"], m["arm"]
        imp, bri, dates, wins = [], [], [], []
        for x in rec:
            e = x["e"]
            y = outcomes[e]["margin" if tgt == "margin" else "total"]
            line = x["hsl"] if tgt == "margin" else x["tl"]
            if line is None:
                continue
            a = fb.adj(name, e)
            if not math.isfinite(a):
                continue
            g = book.game(e, x["hsl"], x["tl"])
            bi = book.pos[e]
            if arm == "L":
                anchor = -float(line) if tgt == "margin" else float(line)
                p_c, p_0 = norm.cdf(a / m["resid_sd"]), norm.cdf(m["control_icpt"] / m["resid_sd"])
            else:
                anchor = g["mu"] if tgt == "margin" else g["tot"]
                p0 = g["p_cover"] if tgt == "margin" else g["p_over"]
                sd = float(book.pr["sd"][bi] if tgt == "margin" else book.pr["tsd"][bi])
                if not math.isfinite(p0):
                    continue
                p_c, p_0 = pnl.shift(p0, a, sd), pnl.shift(p0, m["control_icpt"], sd)
            cand, ctrl = anchor + a, anchor + m["control_icpt"]
            imp.append(abs(y - ctrl) - abs(y - cand))
            res = y - (-float(line) if tgt == "margin" else float(line))
            if res != 0:
                yy = 1.0 if res > 0 else 0.0
                bri.append((p_0 - yy) ** 2 - (p_c - yy) ** 2)
            else:
                bri.append(math.nan)
            dates.append(x["date"])
            wins.append(x["win"])
        imp_a, bri_a = np.array(imp), np.array(bri)
        dates_a, wins_a = np.array(dates), np.array(wins)
        cell = {"label": FEATURE_LABEL[name], "n": len(imp)}
        for wname, mask in (("all", np.ones(len(imp), bool)), ("W2", wins_a == "W2"), ("W3", wins_a == "W3")):
            if mask.sum() < 2:
                continue
            cell[wname] = _date_boot(imp_a[mask], dates_a[mask])
            bm = mask & np.isfinite(bri_a)
            if bm.sum() >= 2:
                cell[f"{wname}_brier_at_line"] = _date_boot(bri_a[bm], dates_a[bm])
        out[name] = cell
        pvals.append(cell["all"]["p_one_sided"] if "all" in cell else 1.0)
    holm = F._ev().holm(pvals)
    for name, h in zip(FEATURE_MODELS, holm, strict=True):
        c = out[name]
        c["holm_p"] = h
        c["verdict"] = (
            "IMPROVES-ACCURACY (PROVISIONAL)"
            if ("all" in c and c["all"]["ci95"][0] > 0 and h < 0.05)
            else "NO-DIFFERENCE / NOT-CONFIRMED"
        )
    return out


def _date_boot(v: np.ndarray, dates: np.ndarray, n_boot: int = 4000, seed: int = 17) -> dict[str, Any]:
    u, inv = np.unique(dates, return_inverse=True)
    s = np.bincount(inv, weights=v, minlength=len(u))
    c = np.bincount(inv, minlength=len(u)).astype(float)
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(u), np.full(len(u), 1 / len(u)), size=n_boot)
    dist = (w @ s) / np.maximum(w @ c, 1)
    return {
        "n": len(v),
        "n_dates": len(u),
        "estimate": float(v.mean()),
        "ci95": [float(np.quantile(dist, 0.025)), float(np.quantile(dist, 0.975))],
        "p_one_sided": float((1 + np.sum(dist <= 0)) / (n_boot + 1)),
    }


def cmd_test_read(args: argparse.Namespace) -> int:
    dry = getattr(args, "dry_run", None)
    if dry:
        _dry_paths(Path(dry))
    else:
        require_opt_in(args.opt_in)
    ok, sha = rule_sha()
    if not ok or not pinned_sha_ok():
        print("MISMATCH: rule or pinned-rule pin does not verify", file=sys.stderr)
        return 2
    if not dry and not committed(
        [RULE_PATH, RULE_SHA_PATH, KEYS, SERVED, PINNED, PINNED_SHA, DEV_RESULT, Path(__file__)]
    ):
        print("pinned rules / inputs not committed (or dirty)", file=sys.stderr)
        return 2
    rule = json.loads(RULE_PATH.read_text(encoding="utf-8"))
    pin = json.loads(PINNED.read_text(encoding="utf-8"))
    dev_days, test_days = rule["split"]["dev_days"], rule["split"]["test_days"]
    days = dev_days + test_days
    keys = load_keys()
    served = list(fc._jsonl(SERVED))
    rows_b = cmp.v71_rows_B()
    feat_events = [str(r["event_id"]) for r in rows_b]
    final = {g["event_id"] for g in fc._jsonl(GAMES) if g["final_at_build"]}
    hist = served_history_rows(final | {k["event_id"] for k in keys})
    events = sorted(
        {k["event_id"] for k in keys}
        | {r["event_id"] for r in served}
        | {r["event_id"] for r in hist}
        | set(feat_events)
    )
    if dry:
        entry = {"phase": "dry-run"}
        outcomes, audit = synthetic_outcomes(events)
    else:
        entry = claim("test", sha)
        outcomes, audit = outcomes_2026(events, opt_in=args.opt_in)
    won = won_map(keys, outcomes)
    won_c = served_won(served, outcomes)
    won_h = served_won(hist, outcomes)
    res: dict[str, Any] = {
        "id": "ncaaf-daily-test-result-261127",
        "rule_sha256": sha,
        "pinned_sha256": nc.canonical_sha256(pin),
        "read": entry,
        "audit": {k: v for k, v in audit.items() if k != "missing"} | {"missing_n": len(audit["missing"])},
    }
    pv = []
    for sizing in dc.SIZINGS:
        p = pin["pinned"][sizing]
        r = p["rule"]
        cell: dict[str, Any] = {"rule_id": p["rule_id"], "label": p["label"]}
        if r is not None:
            for part, dd in (("dev", dev_days), ("test", test_days), ("all", days)):
                kk = [k for k in keys if k["date"] in set(dd)]
                bets, series = eval_rule(kk, r, sizing, won, dd)
                cell[part] = dc.day_stats(series, bets)
                cell[f"{part}_series"] = series
                if part == "test":
                    rb, rs = eval_rule(kk, r, sizing, won, dd, dc.REBATED_FEE_RATE)
                    cell["test_rebated_fee"] = {
                        k: v
                        for k, v in dc.day_stats(rs, rb).items()
                        if k in ("pnl", "roi_pct", "mean_daily_pnl")
                    }
            pv.append(cell["test"].get("p_one_sided_mean_daily_le_0", 1.0))
        res[f"pinned_{sizing}"] = cell
        for tier in ("main", "flat"):
            for part, dd in (("dev", dev_days), ("test", test_days), ("all", days)):
                b = served_bets([x for x in served if x["date"] in set(dd)], tier, sizing, won_c)
                res[f"served_as_served_{tier}_{sizing}_{part}"] = dc.day_stats(dc.daily_series(b, dd), b)
                bh = served_bets([x for x in hist if x["date"] in set(dd)], tier, sizing, won_h)
                res[f"served_hist_{tier}_{sizing}_{part}"] = dc.day_stats(dc.daily_series(bh, dd), bh)
                if part == "all":
                    res[f"served_hist_{tier}_{sizing}_series"] = dc.daily_series(bh, dd)
                    res[f"served_hist_{tier}_{sizing}_by_model"] = {
                        m: round(sum(x["pnl"] for x in bh if x["model"] == m), 4)
                        for m in sorted({x["model"] for x in bh})
                    }
        for part, dd in (("dev", dev_days), ("test", test_days), ("all", days)):
            kk = [k for k in keys if k["date"] in set(dd)]
            bb = dc.settle(dc.size_buyer(dc.buyer_bets(kk), sizing), won)
            res[f"buyer_gate_{sizing}_{part}"] = dc.day_stats(dc.daily_series(bb, dd), bb)
            for m in ("S", "R", "C"):
                base = {"model": m, "market": "all", "min_edge": 0.0, "band": "any", "dedupe": "game-market"}
                b, s = eval_rule(kk, base, sizing, won, dd)
                res[f"model_{m}_any_edge_{sizing}_{part}"] = dc.day_stats(s, b)
        wf = walk_forward(keys, sizing, won, days)
        test_wf = [s for s in wf["series"] if s["date"] in set(test_days)]
        res[f"walk_forward_{sizing}"] = {
            "series": wf["series"],
            "stats_all": wf["stats_all"],
            "stats_test_days": dc.day_stats(test_wf, [b for b in wf["bets"] if b["date"] in set(test_days)]),
            "distinct_rules": wf["distinct_rules"],
        }
        for name in FEATURE_MODELS:
            base = {"model": name, "market": "all", "min_edge": 0.0, "band": "any", "dedupe": "game-market"}
            b, s = eval_rule(keys, base, sizing, won, days)
            res[f"feature_{name}_{sizing}"] = dc.day_stats(s, b)
            for mk in ("moneyline", "spread", "total"):
                bm = [x for x in b if x["market"] == mk]
                if bm:
                    res[f"feature_{name}_{sizing}"][f"by_market_{mk}"] = {
                        "bets": len(bm),
                        "pnl": round(sum(x["pnl"] for x in bm), 4),
                        "staked": round(sum(x["stake"] for x in bm), 4),
                    }
    holm = F._ev().holm(pv) if pv else []
    res["test_family_holm"] = dict(
        zip([s for s in dc.SIZINGS if pin["pinned"][s]["rule"]], holm, strict=False)
    )
    v6 = cmp.v6_calibrators()
    book = cmp.V71Book(rows_b, v6)
    fam = json.loads(FAMILY.read_text(encoding="utf-8"))
    fb = FeatureBook(rows_b, book, fam)
    res["feature_accuracy"] = feature_accuracy(rows_b, book, fb, outcomes)
    nc.write_json(RESULT, res)
    print(json.dumps({k: res[k] for k in ("test_family_holm",)}, indent=1))
    return 0


# ================================================================================================ null simulation
NULL_SIM = OUT / "null_selection_sim.json"
NULL_SEEDS = tuple(range(1001, 1021))


def fair_outcomes(keys: Sequence[Mapping[str, Any]], seed: int) -> dict[str, dict[str, float]]:
    """OUTCOME-FREE: simulated finals centred on the market (spread contract line, total contract line, else the
    moneyline ask), so every contract is roughly a fair coin at its price before the fee: a no-edge world."""
    from scipy.stats import norm

    rng = np.random.default_rng(seed)
    hm: dict[str, float] = {}
    tl: dict[str, float] = {}
    ml: dict[str, float] = {}
    for k in sorted(keys, key=lambda x: x["quote_utc"]):
        e = k["event_id"]
        if k["market"] == "spread" and k["cline"] is not None and e not in hm:
            hm[e] = -float(k["cline"]) if k["sel"] == "home" else float(k["cline"])
        elif k["market"] == "total" and k["cline"] is not None and e not in tl:
            tl[e] = float(k["cline"])
        elif k["market"] == "moneyline" and e not in ml:
            ml[e] = k["ask"] if k["sel"] == "home" else 1 - k["ask"]
    out = {}
    for e in sorted({k["event_id"] for k in keys}):
        mu = hm.get(e, 16.0 * float(norm.ppf(min(0.99, max(0.01, ml.get(e, 0.5))))))
        out[e] = {"margin": float(rng.normal(mu, 16.0)), "total": float(rng.normal(tl.get(e, 52.0), 15.0))}
    return out


def cmd_null_sim(_: argparse.Namespace) -> int:
    rule = json.loads(RULE_PATH.read_text(encoding="utf-8"))
    dev_days, test_days = rule["split"]["dev_days"], rule["split"]["test_days"]
    keys = load_keys()
    runs = []
    for seed in NULL_SEEDS:
        won = won_map(keys, fair_outcomes(keys, seed))
        rec: dict[str, Any] = {"seed": seed}
        for sizing in dc.SIZINGS:
            per = {}
            for r in dc.grid():
                kk = [k for k in keys if k["date"] in set(dev_days)]
                _, series = eval_rule(kk, r, sizing, won, dev_days)
                per[dc.rule_id(r)] = series
            best, _ = dc.choose(per)
            r = next(x for x in dc.grid() if dc.rule_id(x) == best)
            kt = [k for k in keys if k["date"] in set(test_days)]
            _, ts = eval_rule(kt, r, sizing, won, test_days)
            rec[sizing] = {
                "dev_best": best,
                "dev_mean_daily": sum(s["pnl"] for s in per[best]) / len(dev_days),
                "test_mean_daily": sum(s["pnl"] for s in ts) / len(test_days),
            }
        runs.append(rec)
    summ = {}
    for sizing in dc.SIZINGS:
        dv = np.array([r[sizing]["dev_mean_daily"] for r in runs])
        tv = np.array([r[sizing]["test_mean_daily"] for r in runs])
        summ[sizing] = {
            "dev_best_mean_daily_median": float(np.median(dv)),
            "dev_best_mean_daily_q90": float(np.quantile(dv, 0.9)),
            "dev_best_mean_daily_max": float(dv.max()),
            "test_mean_daily_median": float(np.median(tv)),
            "test_mean_daily_q10_q90": [float(np.quantile(tv, 0.1)), float(np.quantile(tv, 0.9))],
        }
    res = {
        "id": "ncaaf-daily-null-selection-sim-261127",
        "outcome_free": True,
        "what": "dev-best selection on simulated no-edge finals (market-centred), same grid, split and criterion",
        "seeds": list(NULL_SEEDS),
        "summary": summ,
        "runs": runs,
    }
    nc.write_json(NULL_SIM, res)
    print(json.dumps(summ, indent=1))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("build", "coverage", "rule", "verify-pin", "null-sim"):
        sub.add_parser(c)
    for c in ("dev-read", "test-read"):
        s = sub.add_parser(c)
        s.add_argument("--opt-in", default=None)
        s.add_argument(
            "--dry-run", default=None, help="scratch dir: synthetic outcomes, no claim, no real read"
        )
    args = ap.parse_args(argv)
    return {
        "build": cmd_build,
        "coverage": cmd_coverage,
        "rule": cmd_rule,
        "verify-pin": cmd_verify_pin,
        "null-sim": cmd_null_sim,
        "dev-read": cmd_dev_read,
        "test-read": cmd_test_read,
    }[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
