"""quick-261127-inv-ncaaf-maker (D): MAKER vs TAKER execution for NCAAF (spread first; totals and moneyline for
comparison; NCAAB as a fill-model reference). SIMULATION ONLY on archived quotes and cached public documentation.

No order is placed, modified or cancelled; no authenticated Polymarket call is made; no ledger, buyer state,
config, calibrator or src file is written. The runtime ledger and snapshot archive are opened read-only.

``fees``        fee premises from the cached public docs (verbatim quotes, URL, fetch time, sha256) and the
                break-even hit rate per price level under each premise (outcome-free).
``fills``       outcome-free fill model: every NCAAF and NCAAB contract side's first tight pre-start quote
                (fill by distance from the ask, time to kickoff, quote gap), the per-key fill flags for the
                NCAAF first-sighting keys (frozen to key_fills.jsonl with a sha256), the pick sets, mark-outs,
                coverage and MDE.
``rule``        the pre-registered addendum (pins key_fills sha, pick sets, fee premises, statistics, K) + stamp.
``verify-pin``  recompute the addendum sha256 and the key_fills sha256.
``run``         --opt-in <token>: ONE logged read of settled 2026 outcomes (own read_log.jsonl); a second is
                refused. Writes result.json (the doc outputs/ncaaf/ncaaf_inv_maker_261127.md is written from it).

Prices are probabilities or cents only.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from bisect import bisect_right
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "forward_261127"))

import pnl  # (phase-1 forward PnL module: key rows, V6 decisions; imported, never edited)

fw = pnl.fw
fc = fw.fc
nc = fc.nc
REPO = fw.REPO
OUT = REPO / "outputs" / "ncaaf" / "inv_maker_261127"
DOC = REPO / "outputs" / "ncaaf" / "ncaaf_inv_maker_261127.md"
DOCS_CACHE = REPO / "data" / "research" / "ncaaf_inv_261127" / "polymarket_docs"
FEES_JSON = OUT / "fee_premises.json"
FILL_JSON = OUT / "fill_model.json"
KEY_FILLS = OUT / "key_fills.jsonl"
COVERAGE_JSON = OUT / "coverage.json"
RESULT_JSON = OUT / "result.json"
READ_LOG = OUT / "read_log.jsonl"
RULE_PATH = HERE / "rule_maker_261127.json"
RULE_SHA_PATH = HERE / "rule_maker_261127.sha256"

OPT_IN_TOKEN = "I-ACCEPT-NCAAF-2026-MAKER-READ"
EPS = 1e-9
TICK = 0.005  # NCAAF/NCAAB books quote in half cents (asks such as 52.5c in the archive)
TIGHT_WIDTH = 0.05  # universe placements: both sides quoted, width <= 5c
MID_BAND = (0.20, 0.80)  # universe placements: near-line rungs only
CADENCE_LIMIT_MIN = (
    30.0  # pm_gap's pre-registered limit: median gap over 30 min = UNRESOLVABLE AT THIS CADENCE
)
N_BOOT, SEED = 4000, 17
N_SHUFFLE = 200
ALPHA = 0.05
Z_MDE = 1.959963984540054 + 0.8416212335729143
SERVED_MODELS = ("cfb-structural-v5", "cfb-structural-v5.2")
MARKETS = ("spread", "total", "moneyline")
GROUPS = ("served_v5_v52", "v6_candidate", "control_all_keys")
LEVELS = ("L_cross", "V_cross_or_vacated", "U_unknown_as_filled")
PRICE_RULES = ("bid", "mid-1c", "ask-1c", "ask-2c", "ask-3c", "ask-5c")
PRIMARY_PRICE_RULE = "bid"
TTK_BUCKETS = ((0, 1, "<1h"), (1, 6, "1-6h"), (6, 24, "6-24h"), (24, 1e9, ">24h"))
GAP_BUCKETS = ((0, 30, "<30m"), (30, 120, "30m-2h"), (120, 360, "2-6h"), (360, 1e9, ">6h"))

# fee premises: taker coefficient theta in theta x p x (1 - p) per contract; maker fee 0 on standard trades
PREMISES: dict[str, dict[str, Any]] = {
    "P0_legacy_0.07": {
        "taker_theta": 0.07,
        "maker_theta": 0.0,
        "applies": "the coefficient this repo models (portfolio.auto_buyer_ledger.TAKER_FEE_COEFFICIENT, "
        "calibrated on 2026-11-25 NCAAB position costs); the period-correct premise for the settled cohort "
        "(2026-10-20 to 2026-11-21), whose API coefficient before 2026-11-21 is UNVERIFIED",
    },
    "P1_api_0.0695_rebate70": {
        "taker_theta": round(0.0695 * 0.30, 6),
        "maker_theta": 0.0,
        "applies": "docs.polymarket.us/fees (fetched 2026-11-27): API taker 0.0695 gross with a 70% rebate, "
        "2026-11-21 through 2026-12-31; rebate paid weekly, so it is invisible in the fill-time position cost. "
        "A forward-looking counterfactual for the settled cohort, which almost entirely predates 2026-11-21",
    },
    "P2_api_0.0695_no_rebate": {
        "taker_theta": 0.0695,
        "maker_theta": 0.0,
        "applies": "API taker 0.0695 with taker rebate tier 1 (below $250,000: no rebate) once the program ends "
        "after 2026-12-31 unless extended",
    },
    "P3_app_tier1_0.11": {
        "taker_theta": 0.11,
        "maker_theta": 0.0,
        "applies": "app/web tier 1 (trailing 30-day taker volume below $10,000); reference only, the auto-buyer "
        "trades through the API",
    },
}
READ_PREMISES = ("P0_legacy_0.07", "P1_api_0.0695_rebate70", "P2_api_0.0695_no_rebate")


def fee(p: float, theta: float) -> float:
    q = min(max(float(p), 0.0), 1.0)
    return theta * q * (1.0 - q)


def floor_tick(x: float) -> float:
    return math.floor(x / TICK + 1e-6) * TICK


# ================================================================================================ fee premises
DOC_PAGES = {
    "fees.md": "https://docs.polymarket.us/fees.md",
    "fees.html": "https://docs.polymarket.us/fees",
    "getting-started_quickstart.md": "https://docs.polymarket.us/getting-started/quickstart.md",
    "learn_trading_basics_order-types.md": "https://docs.polymarket.us/learn/trading/basics/order-types.md",
    "concepts_orders.md": "https://docs.polymarket.us/concepts/orders.md",
    "incentives_liquidity.md": "https://docs.polymarket.us/incentives/liquidity.md",
    "llms.txt": "https://docs.polymarket.us/llms.txt",
}
FETCHED_AT = "2026-11-27T22:43:06Z to 2026-11-27T22:46:51Z"
QUOTES = (
    (
        "fees.md",
        (
            "Starting at 12:01 AM ET on Saturday, November 21, 2026, all taker trades placed through the "
            "Polymarket US API will be charged a standard taker fee coefficient of **0.0695** and receive a **70% rebate "
            "on those fees**. The program will run through December 31, 2026."
        ),
    ),
    (
        "fees.md",
        (
            "**Tiered maker rebates will continue to be based on gross fee paid, not as a percentage of the "
            "post-rebate fee.**"
        ),
    ),
    (
        "fees.md",
        (
            "**API traders:** A flat taker fee coefficient of 0.0695 applies to all API taker trades, with no "
            "minimum volume requirement."
        ),
    ),
    ("fees.md", ("Effective exchange-wide from 09:45 PM ET, Wednesday, November 25, 2026.")),
    ("fees.md", ("| Tier 1 | Below \\$10,000 | 0.11 |")),
    ("fees.md", ("| Tier 1 | Below \\$10,000,000 | No maker rebate | 0% |")),
    ("fees.md", ("| Tier 1 | Below \\$250,000 | No taker rebate |")),
    (
        "fees.md",
        (
            "Standard taker fees and maker rebates are computed using a symmetric formula that scales with "
            "price uncertainty:"
        ),
    ),
    (
        "fees.md",
        (
            "Taker rebates are a percentage of the taker fees you paid, including combo taker fees, and are "
            "paid weekly."
        ),
    ),
    (
        "fees.md",
        (
            "All fees and rebates are rounded to the nearest \\$0.01 using banker's rounding (round half to "
            "even)."
        ),
    ),
    (
        "fees.md",
        (
            "No. Fees are only charged when a trade executes. If your order is canceled, expires, or is "
            "rejected, no fee is charged."
        ),
    ),
    (
        "learn_trading_basics_order-types.md",
        (
            "You choose the expiry when you place the order: Good 'til canceled, "
            "12am PT, Start of game (for games that haven't started), or Immediate or cancel"
        ),
    ),
    (
        "learn_trading_basics_order-types.md",
        (
            "Execution is always based on available liquidity and standard "
            "time-and-price priority within the central limit order book (CLOB)."
        ),
    ),
    (
        "incentives_liquidity.md",
        (
            "This program rewards traders for placing resting limit orders. The closer your "
            "orders are to the best price and the larger they are, the more you earn."
        ),
    ),
)


def _norm(s: str) -> str:
    return " ".join(s.replace("’", "'").split())


def cmd_fees(_: argparse.Namespace) -> int:
    pages = {}
    for name, url in DOC_PAGES.items():
        p = DOCS_CACHE / name
        pages[name] = {
            "url": url,
            "cached": p.relative_to(REPO).as_posix(),
            "present": p.is_file(),
            "sha256": nc.file_sha256(p) if p.is_file() else None,
            "bytes": p.stat().st_size if p.is_file() else None,
        }
    quotes = []
    for name, q in QUOTES:
        text = _norm((DOCS_CACHE / name).read_text(encoding="utf-8")) if (DOCS_CACHE / name).is_file() else ""
        quotes.append({"page": DOC_PAGES[name], "quote": q, "found_verbatim": _norm(q) in text})
    prices = (0.30, 0.40, 0.45, 0.48, 0.50, 0.52, 0.55, 0.60, 0.70)
    table = []
    for p in prices:
        row: dict[str, Any] = {"price_cents": round(100 * p, 1), "maker_at_price_pct": round(100 * p, 2)}
        for k, v in PREMISES.items():
            row[f"taker_{k}_pct"] = round(100 * (p + fee(p, v["taker_theta"])), 3)
        # resting one tick (1c) under the ask at the same quote: the maker break-even is the bid, not the ask
        row["maker_at_ask_minus_1c_pct"] = round(100 * (p - 0.01), 2)
        table.append(row)
    live_fill_check = [
        {
            "shares": s,
            "price": p,
            "fee_0.0695": round(0.0695 * s * p * (1 - p), 4),
            "fee_0.07": round(0.07 * s * p * (1 - p), 4),
            "cents_differ_after_rounding": round(0.0695 * s * p * (1 - p), 2)
            != round(0.07 * s * p * (1 - p), 2),
        }
        for s, p in ((16.69, 0.49), (20.02, 0.49), (11.62, 0.56), (11.2, 0.51), (19.78, 0.49))
    ]
    out = {
        "id": "ncaaf-inv-maker-fee-premises-261127",
        "as_of_utc": fw.now_iso(),
        "fetched_at_utc": FETCHED_AT,
        "fetch_method": "unauthenticated HTTPS GET, generic User-Agent, >= 1 s between requests; cache is gitignored",
        "pages": pages,
        "verbatim_quotes": quotes,
        "premises": PREMISES,
        "maker_fee_statement": (
            "The standard-trade schedule lists a taker fee and a maker REBATE only; tier 1 makers (below "
            "$10,000,000 maker volume) get no rebate. No standard maker fee is named, so maker fee 0 is IMPLIED, "
            "not stated verbatim. Combo trades carry a 0.03 x p x (1 - p) maker fee (not used here)."
        ),
        "applicability": (
            "The auto-buyer submits signed API orders (portfolio/, data_sources/polymarket_execute.py), so the API "
            "row applies to it. Whether this account received the 70% rebate, and its maker/taker tiers, needs "
            "an authenticated read (GET account tiers / incentive earnings) and is UNVERIFIED here. The "
            "'Effective exchange-wide from 09:45 PM ET, Wednesday, November 25, 2026' note is ambiguous in scope "
            "and all 25 live fills (2026-11-25 15:53 to 2026-11-26 00:52 UTC) predate it: UNVERIFIED."
        ),
        "repo_fee_calibration_check": {
            "note": "auto_buyer_ledger.py calibrated 0.07 on three 2026-11-25 position costs ($0.29, $0.35, $0.20); "
            "each rounds to the same cent under 0.0695, so the calibration does not discriminate 0.07 from 0.0695. "
            "Two of the 25 live fills (11.2 sh at 51c, 19.78 sh at 49c) WOULD differ at the cent; checking their "
            "exchange position cost needs an authenticated read (operator check).",
            "fills": live_fill_check,
        },
        "liquidity_rewards": "a resting-order liquidity reward program exists (incentives/liquidity); its pools are "
        "per market and unpublished in the archive, so it is EXCLUDED (unquantified upside for a maker)",
        "break_even_pct_by_price": table,
        "phase1_reference": {"taker_verdict_pct": 52.749, "maker_fair_minus_1c_pct": 49.0},
    }
    nc.write_json(FEES_JSON, out)
    print(json.dumps({"quotes_found": sum(q["found_verbatim"] for q in quotes), "of": len(quotes)}))
    return 0


# ================================================================================================ snapshots
@dataclass
class Obs:
    t: datetime
    start: datetime | None
    open: bool
    lb: float | None
    la: float | None
    sb: float | None
    sa: float | None

    def side(self, sd: str) -> tuple[float | None, float | None]:
        return (self.lb, self.la) if sd == "long" else (self.sb, self.sa)


def _f(x: Any) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _ts(s: Any) -> datetime | None:
    return nc.parse_kickoff(s) if s else None


def load_series(sport: str, runtime_root: Path, *, digests: bool) -> tuple[dict, dict, dict]:
    """Every archived snapshot row per market slug (deduplicated on slug and observation time), sorted by time.
    Optionally the digest -> (slug, observed_at) map used to locate each first-sighting key's own quote."""
    series: dict[str, list[Obs]] = defaultdict(list)
    seen: set[tuple[str, str]] = set()
    by_digest: dict[str, tuple[str, datetime]] = {}
    counts = Counter()
    for f in sorted((runtime_root / "odds" / sport).glob("*/polymarket_snapshots.jsonl")):
        for line in f.open(encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            counts["rows"] += 1
            slug, o = str(r.get("market_slug") or ""), str(r.get("observed_at_utc") or "")
            t = _ts(o)
            if not slug or t is None:
                counts["no_slug_or_time"] += 1
                continue
            if digests:
                by_digest[fc.snapshot_digest(r)] = (slug, t)
            if (slug, o) in seen:
                counts["duplicate"] += 1
                continue
            seen.add((slug, o))
            L, S = r.get("long") or {}, r.get("short") or {}
            series[slug].append(
                Obs(
                    t,
                    _ts(r.get("event_start_utc")),
                    str(r.get("market_state") or "MARKET_STATE_OPEN") == "MARKET_STATE_OPEN",
                    _f(L.get("bid")),
                    _f(L.get("ask")),
                    _f(S.get("bid")),
                    _f(S.get("ask")),
                )
            )
    for v in series.values():
        v.sort(key=lambda o: o.t)
    counts["markets"] = len(series)
    return series, by_digest, dict(counts)


def pre_start(obs: Sequence[Obs]) -> list[Obs]:
    return [o for o in obs if o.open and (o.start is None or o.t < o.start)]


def resting_price(rule: str, bid: float | None, ask: float | None) -> float | None:
    """The resting buy price of a price rule at the placement quote, or None when it cannot rest (no ask, no
    room under the ask, or a non-positive price)."""
    if ask is None:
        return None
    if rule == "bid":
        b = bid
    elif rule == "mid-1c":
        b = None if bid is None else floor_tick((bid + ask) / 2 - 0.01)
    else:
        b = ask - float(rule.split("-")[1].rstrip("c")) / 100
    if b is None or b <= 0 or b > ask - TICK + EPS:
        return None
    return round(b, 4)


def fill_levels(b: float, bid0: float | None, later: Sequence[tuple[float | None, float | None]]) -> dict:
    """Fill flags of a resting buy at ``b`` placed at a quote with best bid ``bid0``, from LATER pre-start
    observations of the same contract side (cancel at kickoff).

    L: an observed later ask at or under b (a seller offered at our price: a small resting bid would have
    matched). V: L, or the observed best bid fell under min(b, bid0) or vanished (the level was consumed or
    cancelled; if consumed we filled). U: V, or no later observation at all (unknown counted as filled).
    None is a true bound: a touch between two samples that reverted is invisible."""
    ref = b if bid0 is None else min(b, bid0)
    cross = any(a is not None and a <= b + EPS for _, a in later)
    vac = cross or any(bd is None or bd < ref - EPS for bd, _ in later)
    return {"L_cross": cross, "V_cross_or_vacated": vac, "U_unknown_as_filled": vac or not later}


def bucket(x: float, buckets: Sequence[tuple[float, float, str]]) -> str:
    for lo, hi, lab in buckets:
        if lo <= x < hi:
            return lab
    return buckets[-1][2]


def universe(series: Mapping[str, Sequence[Obs]]) -> dict[str, Any]:
    """Fill model over every contract side's first tight near-line pre-start quote (outcome-free)."""
    placed = []
    pairs = []
    obs_per_side, gaps = [], []
    for obs in series.values():
        pre = pre_start(obs)
        ts = [o.t for o in pre]
        gaps.extend((b - a).total_seconds() / 60 for a, b in pairwise(ts) if b > a)
        for sd in ("long", "short"):
            q = [(o, *o.side(sd)) for o in pre]
            obs_per_side.append(len(q))
            first = None
            for i, (o, bd, ak) in enumerate(q):
                ok = (
                    bd is not None
                    and ak is not None
                    and ak - bd <= TIGHT_WIDTH + EPS
                    and MID_BAND[0] <= (bd + ak) / 2 <= MID_BAND[1]
                )
                if ok and i + 1 < len(q):
                    gap = (q[i + 1][0].t - o.t).total_seconds() / 60
                    nb, na = q[i + 1][1], q[i + 1][2]
                    pairs.append(
                        {
                            "gap": bucket(gap, GAP_BUCKETS),
                            "bid_next_cross": na is not None and na <= bd + EPS,
                            "ask1_next_cross": na is not None and na <= ak - 0.01 + EPS,
                            "bid_next_vac": (na is not None and na <= bd + EPS)
                            or nb is None
                            or nb < bd - EPS,
                        }
                    )
                if ok and first is None:
                    first = i
            if first is None:
                continue
            o, bd, ak = q[first]
            later = [(x[1], x[2]) for x in q[first + 1 :]]
            ttk = (o.start - o.t).total_seconds() / 3600 if o.start else math.nan
            rec = {
                "ttk": bucket(ttk, TTK_BUCKETS) if math.isfinite(ttk) else "unknown",
                "n_later": len(later),
            }
            for rule in PRICE_RULES:
                b = resting_price(rule, bd, ak)
                rec[rule] = None if b is None else fill_levels(b, bd, later)
            placed.append(rec)

    def rates(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {"n": len(rows)}
        for rule in PRICE_RULES:
            rr = [r[rule] for r in rows if r[rule] is not None]
            out[rule] = {
                "n": len(rr),
                **{lv: round(100 * sum(x[lv] for x in rr) / len(rr), 1) if rr else None for lv in LEVELS},
            }
        return out

    by_ttk = {lab: rates([r for r in placed if r["ttk"] == lab]) for *_, lab in TTK_BUCKETS}
    with_later = [r for r in placed if r["n_later"] > 0]
    pair_tab = {}
    for *_, lab in GAP_BUCKETS:
        pp = [p for p in pairs if p["gap"] == lab]
        pair_tab[lab] = {
            "pairs": len(pp),
            "bid_next_cross_pct": round(100 * sum(p["bid_next_cross"] for p in pp) / len(pp), 2)
            if pp
            else None,
            "bid_next_cross_or_vacated_pct": round(100 * sum(p["bid_next_vac"] for p in pp) / len(pp), 2)
            if pp
            else None,
            "ask_minus_1c_next_cross_pct": round(100 * sum(p["ask1_next_cross"] for p in pp) / len(pp), 2)
            if pp
            else None,
        }
    med_gap = statistics.median(gaps) if gaps else None
    return {
        "cadence": {
            "contract_sides": len(obs_per_side),
            "median_pre_start_obs_per_side": statistics.median(obs_per_side) if obs_per_side else None,
            "median_gap_min_pooled": med_gap,
            "p90_gap_min": float(np.percentile(gaps, 90)) if gaps else None,
            "verdict": "UNRESOLVABLE AT THIS CADENCE"
            if med_gap is None or med_gap > CADENCE_LIMIT_MIN
            else "RESOLVABLE",
            "limit_min": CADENCE_LIMIT_MIN,
        },
        "placements": len(placed),
        "placements_with_a_later_obs_pct": round(100 * len(with_later) / len(placed), 1) if placed else None,
        "all": rates(placed),
        "with_a_later_obs": rates(with_later),
        "by_time_to_kickoff": by_ttk,
        "next_obs_pairs_by_gap": pair_tab,
    }


# ================================================================================================ keys and pick sets
def contract_key(k: Mapping[str, Any]) -> tuple[str, str, str]:
    return (str(k["event_id"]), str(k["market"]), str(k["sel"]))


def pick_sets(prep: Any) -> tuple[dict[str, dict[str, list[dict[str, Any]]]], dict[str, Any]]:
    """Outcome-free pick sets, one row per (event, market, contract selection), earliest sighting:

    served_v5_v52     ledger first sightings of cfb-structural-v5 / -v5.2 (any tier), the served engines.
    v6_candidate      phase-1 V6 rule (v7.1 + V6 calibrator, arm A, frozen through 2025) at the taker hurdle
                      (ask + 0.07 fee) on the cohort keys: pnl.decide, unchanged.
    control_all_keys  every cohort first-sighting key, no model filter (defined here: the model-free control of
                      the execution rule; the line-correction control of the sibling task bets ~nothing at a
                      taker hurdle on near-line contracts)."""
    frozen = pnl.frozen_states(prep)
    a_state = pnl.ArmState(prep.fit_a, frozen["v6"], frozen["heads"])
    pr_a = fc.arm_probs(prep.called, prep.fit_a)
    pos = {str(r["event_id"]): i for i, r in enumerate(prep.called)}
    cohort = [k for k in pnl.key_rows(prep, per_model=False) if str(k["event_id"]) in pos]
    sets: dict[str, dict[str, list[dict[str, Any]]]] = {g: {m: [] for m in MARKETS} for g in GROUPS}
    for k in cohort:
        e = str(k["event_id"])
        sets["control_all_keys"][k["market"]].append(k)
        i = pos[e]
        if pnl.decide(f"V6:{k['market']}", a_state, pr_a, i, prep.called[i], k, prep.closes.get(e) or {}):
            sets["v6_candidate"][k["market"]].append(k)
    best: dict[tuple, dict[str, Any]] = {}
    for k in pnl.key_rows(prep, per_model=True):
        if k["model_id"] not in SERVED_MODELS:
            continue
        ck = contract_key(k)
        if ck not in best or (str(k["created_at_utc"]), str(k["pick_id"])) < (
            str(best[ck]["created_at_utc"]),
            str(best[ck]["pick_id"]),
        ):
            best[ck] = k
    for k in best.values():
        sets["served_v5_v52"][k["market"]].append(k)
    audit = {
        "cohort_keys": len(cohort),
        "served_models": list(SERVED_MODELS),
        "served_keys_by_model": dict(Counter(k["model_id"] for k in best.values())),
        "ask_recovery": prep.ask_counts,
    }
    return sets, audit


def key_fill_rows(
    sets: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]],
    series: Mapping[str, Sequence[Obs]],
    by_digest: Mapping[str, tuple[str, datetime]],
) -> tuple[list[dict[str, Any]], Counter]:
    """Per (group, market, key): placement quote, resting prices, fill flags per price rule and level, the last
    pre-start quote (mark-out and fallback taker price). Outcome-free."""
    rows = []
    miss = Counter()
    for g in GROUPS:
        for m in MARKETS:
            for k in sets[g][m]:
                loc = by_digest.get(str(k.get("record_id")))
                if loc is None:
                    miss["snapshot_not_found"] += 1
                    continue
                slug, t0 = loc
                obs = series.get(slug, [])
                times = [o.t for o in obs]
                i0 = bisect_right(times, t0) - 1
                if i0 < 0 or obs[i0].t != t0:
                    miss["placement_obs_not_in_series"] += 1
                    continue
                sd = str(k["snap_side"])
                o0 = obs[i0]
                bid0, ask0 = o0.side(sd)
                if ask0 is None or abs(ask0 - float(k["ask"])) > 1e-6:
                    miss["ask_mismatch"] += 1
                    continue
                later_obs = [o for o in pre_start(obs[i0 + 1 :]) if o.start is None or o.t < o.start]
                later = [o.side(sd) for o in later_obs]
                last = later_obs[-1] if later_obs else o0
                lb, la = last.side(sd)
                start = o0.start
                rec: dict[str, Any] = {
                    "group": g,
                    "market": m,
                    "key": k["key"],
                    "event_id": str(k["event_id"]),
                    "sel": k["sel"],
                    "cline": k["cline"],
                    "week": k["week"],
                    "model_id": k.get("model_id"),
                    "slug": slug,
                    "t0": nc.iso_utc(t0),
                    "start": nc.iso_utc(start) if start else None,
                    "ttk_h": round((start - t0).total_seconds() / 3600, 3) if start else None,
                    "bid0": bid0,
                    "ask0": ask0,
                    "n_later": len(later),
                    "last_t": nc.iso_utc(last.t),
                    "last_bid": lb,
                    "last_ask": la,
                    "last_mid": None if lb is None or la is None else round((lb + la) / 2, 5),
                    "rules": {},
                }
                for rule in PRICE_RULES:
                    b = resting_price(rule, bid0, ask0)
                    rec["rules"][rule] = None if b is None else {"price": b, **fill_levels(b, bid0, later)}
                rows.append(rec)
    return rows, miss


def markouts(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Outcome-free mark-out against the last pre-start mid (cents): maker at the resting price on filled keys,
    taker at the placement ask + fee on all keys and on the same filled keys, per premise."""
    out: dict[str, Any] = {}
    for g in GROUPS:
        for m in MARKETS:
            rs = [r for r in rows if r["group"] == g and r["market"] == m and r["last_mid"] is not None]
            cell: dict[str, Any] = {"n": len(rs)}
            for lv in LEVELS:
                fl = [r for r in rs if (r["rules"][PRIMARY_PRICE_RULE] or {}).get(lv)]
                cell[lv] = {
                    "filled": len(fl),
                    "maker_markout_cents": round(
                        100
                        * float(
                            np.mean([r["last_mid"] - r["rules"][PRIMARY_PRICE_RULE]["price"] for r in fl])
                        ),
                        2,
                    )
                    if fl
                    else None,
                    **{
                        f"taker_same_keys_{p}_cents": round(
                            100
                            * float(
                                np.mean(
                                    [
                                        r["last_mid"] - r["ask0"] - fee(r["ask0"], PREMISES[p]["taker_theta"])
                                        for r in fl
                                    ]
                                )
                            ),
                            2,
                        )
                        if fl
                        else None
                        for p in ("P0_legacy_0.07", "P1_api_0.0695_rebate70")
                    },
                }
            for p in ("P0_legacy_0.07", "P1_api_0.0695_rebate70"):
                cell[f"taker_all_{p}_cents"] = (
                    round(
                        100
                        * float(
                            np.mean(
                                [
                                    r["last_mid"] - r["ask0"] - fee(r["ask0"], PREMISES[p]["taker_theta"])
                                    for r in rs
                                ]
                            )
                        ),
                        2,
                    )
                    if rs
                    else None
                )
            out[f"{g}|{m}"] = cell
    return out


def mde_cells(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Outcome-free n and MDE per cell: hit-rate difference filled vs unfilled (two-sample, 50% base), and the
    per-bet ROI MDE of the filled set (sd of a 1U bet at ~50c is ~1.0)."""
    out = {}
    for g in GROUPS:
        for m in MARKETS:
            rs = [r for r in rows if r["group"] == g and r["market"] == m]
            cell: dict[str, Any] = {
                "keys": len(rs),
                "with_a_later_obs": sum(1 for r in rs if r["n_later"] > 0),
            }
            for lv in LEVELS:
                nf = sum(1 for r in rs if (r["rules"][PRIMARY_PRICE_RULE] or {}).get(lv))
                nu = len(rs) - nf
                cell[lv] = {
                    "filled": nf,
                    "fill_pct": round(100 * nf / len(rs), 1) if rs else None,
                    "hit_diff_mde_pts": round(100 * Z_MDE * math.sqrt(0.25 / nf + 0.25 / nu), 1)
                    if nf and nu
                    else None,
                    "filled_roi_mde_pts": round(100 * Z_MDE * 1.0 / math.sqrt(nf), 1) if nf else None,
                }
            out[f"{g}|{m}"] = cell
    return out


def key_fill_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    out = {}
    for g in GROUPS:
        for m in MARKETS:
            rs = [r for r in rows if r["group"] == g and r["market"] == m]
            if not rs:
                out[f"{g}|{m}"] = {"keys": 0}
                continue
            cell: dict[str, Any] = {
                "keys": len(rs),
                "later_obs_0_1_2_3plus": [
                    sum(1 for r in rs if r["n_later"] == 0),
                    sum(1 for r in rs if r["n_later"] == 1),
                    sum(1 for r in rs if r["n_later"] == 2),
                    sum(1 for r in rs if r["n_later"] >= 3),
                ],
                "median_ttk_h": statistics.median([r["ttk_h"] for r in rs if r["ttk_h"] is not None]),
                "mean_ask_cents": round(100 * float(np.mean([r["ask0"] for r in rs])), 2),
                "mean_width_cents": round(
                    100 * float(np.mean([r["ask0"] - r["bid0"] for r in rs if r["bid0"] is not None])), 2
                ),
            }
            for rule in PRICE_RULES:
                rr = [r["rules"][rule] for r in rs if r["rules"][rule] is not None]
                cell[rule] = {
                    "can_rest": len(rr),
                    **{lv: round(100 * sum(x[lv] for x in rr) / len(rs), 1) for lv in LEVELS},
                }
            out[f"{g}|{m}"] = cell
    return out


def cmd_fills(_: argparse.Namespace) -> int:
    rp = fc.runtime_paths()
    root = Path(rp.runtime_root)
    s_f, by_digest, c_f = load_series("ncaaf", root, digests=True)
    uni_f = universe(s_f)
    s_b, _, c_b = load_series("ncaab", root, digests=False)
    uni_b = universe(s_b)
    del s_b
    prep = fw.Prep()
    sets, audit = pick_sets(prep)
    rows, miss = key_fill_rows(sets, s_f, by_digest)
    nc.write_jsonl(KEY_FILLS, rows)
    fill = {
        "id": "ncaaf-inv-maker-fill-model-261127",
        "as_of_utc": fw.now_iso(),
        "outcome_free": True,
        "definitions": {
            "placement": "a resting buy on the key's own contract side at the key's first-sighting snapshot quote "
            "(t0); cancelled at kickoff; only later pre-start observations of the same market slug can fill it",
            "levels": fill_levels.__doc__,
            "price_rules": {
                "bid": "join the best bid at t0 (PRIMARY, pinned)",
                "mid-1c": "the mid at t0 minus 1c, floored to the half-cent tick ('fair minus k' with fair = the "
                "Polymarket mid, k = 1c)",
                "ask-Xc": "X cents under the t0 ask",
            },
            "universe": f"every NCAAF / NCAAB contract side's first pre-start quote with both sides quoted, width "
            f"<= {100 * TIGHT_WIDTH:.0f}c and mid in {MID_BAND}",
        },
        "snapshot_counts": {"ncaaf": c_f, "ncaab": c_b},
        "market_quotes_db_note": "market_quotes.db mirrors the snapshot files (298,680 of 298,693 NCAAF rows land "
        "on a snapshot minute, 0 new instants), so it adds no observations",
        "universe_ncaaf": uni_f,
        "universe_ncaab": uni_b,
        "key_fill_rows_written": len(rows),
        "key_misses": dict(miss),
        "key_fill_summary": key_fill_summary(rows),
        "markouts": markouts(rows),
        "pick_set_audit": audit,
        "key_fills_sha256": nc.file_sha256(KEY_FILLS),
        "ncaab_pm_gap_reference": {
            "source": "outputs/ncaab/pm_gap_261127/pm_gap_card.md (execution appendix ii)",
            "first_sighting_keys_all_models": {
                "n": 369,
                "filled": 134,
                "fill_rate_pct": 36.3,
                "maker_fill_clv_cents": -1.36,
                "taker_clv_same_filled_cents": -5.43,
                "taker_clv_all_cents": -3.03,
            },
            "cadence_median_gap_min": 118.9,
        },
    }
    nc.write_json(FILL_JSON, fill)
    cov = {
        "id": "ncaaf-inv-maker-coverage-261127",
        "as_of_utc": fw.now_iso(),
        "outcome_free": True,
        "key_fills_sha256": fill["key_fills_sha256"],
        "cells": mde_cells(rows),
        "note": "no 2026 result, score, margin, settled status or pnl was read to build this file",
    }
    nc.write_json(COVERAGE_JSON, cov)
    print(
        json.dumps(
            {
                "keys": len(rows),
                "miss": dict(miss),
                "ncaaf_cadence": uni_f["cadence"],
                "ncaab_cadence": uni_b["cadence"],
            },
            indent=1,
            default=str,
        )
    )
    return 0


# ================================================================================================ rule / pin
def build_rule() -> dict[str, Any]:
    fills = json.loads(FILL_JSON.read_text(encoding="utf-8"))
    return {
        "id": "ncaaf-inv-maker-addendum-261127",
        "extends": {
            "brief": ".planning/quick/261127-fwd-forward-read-2026-27/BRIEF-NCAAF-SPREAD.md (D)",
            "forward_pnl_addendum_2_sha256": pnl.rule_sha()[1],
        },
        "committed_before_outcome_join": True,
        "key_fills": {"path": KEY_FILLS.relative_to(REPO).as_posix(), "sha256": nc.file_sha256(KEY_FILLS)},
        "fill_model": {"path": FILL_JSON.relative_to(REPO).as_posix(), "sha256": nc.file_sha256(FILL_JSON)},
        "simulation": {
            "placement": fills["definitions"]["placement"],
            "primary_price_rule": PRIMARY_PRICE_RULE,
            "descriptive_price_rules": [r for r in PRICE_RULES if r != PRIMARY_PRICE_RULE],
            "levels": list(LEVELS),
            "primary_level": "V_cross_or_vacated",
            "maker_fill_price": "the resting price, maker fee 0 (tier 1, no rebate)",
            "taker": "buy every key at its t0 ask + taker fee (theta x p x (1 - p)) per premise",
            "hybrid": "rest at the bid; if unfilled at the level, take at the last pre-start observed ask + fee "
            "(t0 ask when no later observation)",
            "cancel": "at kickoff; an unfilled maker order is no bet (0 units)",
        },
        "pick_sets": {"groups": list(GROUPS), "markets": list(MARKETS), "definition": pick_sets.__doc__},
        "fee_premises": {k: PREMISES[k] for k in READ_PREMISES},
        "statistics": {
            "per_bet": "ROI per 1U bet: maker on filled keys at the resting price (win 1/b - 1, loss -1, push 0); "
            "taker on all keys at ask + fee; taker on the same filled keys",
            "per_key": "units per attempted key: maker-only (unfilled = 0), taker, hybrid",
            "adverse_selection": "A = hit(taker, all keys) - hit(maker-filled keys), and hit(unfilled) - hit(filled); "
            "pushes excluded from hit rates",
            "break_even": "A* = h x (1 - b_mean / (ask_mean + fee_mean)): the adverse selection at which maker "
            "per-bet ROI equals taker per-bet ROI; sensitivity grid over fill rate 10-100% x A 0-15 pts",
            "ci": f"game-clustered bootstrap {N_BOOT}, seed {SEED}",
        },
        "confirmatory": {
            "K": 3,
            "members": [f"{g}|spread" for g in GROUPS],
            "test": "per-bet ROI difference maker-filled (primary rule bid, level V) minus taker-all on the same "
            "set, premise P0, one-sided H1 > 0, Holm across K; INSUFFICIENT-N when filled n < 30",
            "everything_else": "DESCRIPTIVE",
        },
        "shuffled_outcome_check": f"{N_SHUFFLE} within-market shuffles of the outcome across keys: the adverse "
        "selection test (hit filled vs taker all, two-sided 5%) must pass in <= 10% of shuffles or the read stops; "
        "the maker-vs-taker ROI difference under shuffled outcomes is reported as the price-only advantage",
        "outcomes": "fc.forward_outcomes (pinned v5 replay rows, cohort) + fc.forward_scores (local finals), as in "
        "forward_261127/pnl.py; graded with fc.grade_contract on the contract the ask pays on",
        "read": f"one logged read per this sha in {READ_LOG.relative_to(REPO).as_posix()}; a second is refused; "
        f"opt-in token {OPT_IN_TOKEN!r}",
    }


def rule_sha() -> tuple[bool, str]:
    sha = nc.canonical_sha256(json.loads(RULE_PATH.read_text(encoding="utf-8")))
    stamp = RULE_SHA_PATH.read_text(encoding="utf-8").split()[0] if RULE_SHA_PATH.exists() else ""
    return sha == stamp, sha


def cmd_rule(_: argparse.Namespace) -> int:
    r = build_rule()
    nc.write_json(RULE_PATH, r)
    sha = nc.canonical_sha256(r)
    RULE_SHA_PATH.write_text(f"{sha}  {RULE_PATH.name}\n", encoding="utf-8", newline="\n")
    print(sha)
    return 0


def pins_ok() -> tuple[bool, str, dict[str, Any]]:
    ok, sha = rule_sha()
    rule = json.loads(RULE_PATH.read_text(encoding="utf-8"))
    kf = nc.file_sha256(KEY_FILLS) == rule["key_fills"]["sha256"]
    fm = nc.file_sha256(FILL_JSON) == rule["fill_model"]["sha256"]
    return ok and kf and fm, sha, {"rule_sha_ok": ok, "key_fills_ok": kf, "fill_model_ok": fm}


def cmd_verify_pin(_: argparse.Namespace) -> int:
    ok, sha, detail = pins_ok()
    print(("OK " if ok else "MISMATCH ") + sha + " " + json.dumps(detail))
    return 0 if ok else 2


def require_opt_in(token: str | None) -> None:
    if token != OPT_IN_TOKEN:
        raise fc.ForwardOptInError(f"the maker read needs the explicit opt-in token {OPT_IN_TOKEN!r}")


def pin_guard() -> str:
    ok, sha, detail = pins_ok()
    rel = [
        p.relative_to(REPO).as_posix()
        for p in (RULE_PATH, RULE_SHA_PATH, KEY_FILLS, FILL_JSON, COVERAGE_JSON)
    ]
    committed = all(fw._git("log", "-1", "--format=%H", "--", p) for p in rel)
    dirty = fw._git("status", "--porcelain", "--", *rel)
    if not (ok and committed and not dirty):
        print(json.dumps({**detail, "committed": committed, "dirty": dirty}), file=sys.stderr)
        raise SystemExit(2)
    return sha


def claim_read(sha: str, log: Path = READ_LOG) -> dict[str, Any]:
    if fw.read_log_has(sha, log):
        raise SystemExit("the maker read for this addendum sha is already logged; a second read is refused")
    entry = {
        "rule_sha256": sha,
        "read_at_utc": fw.now_iso(),
        "head": fw._git("rev-parse", "HEAD"),
        "what": "maker vs taker simulation read: settled 2026 NCAAF outcomes joined to frozen key fill flags",
    }
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")
    return entry


# ================================================================================================ the read
def ret(won: bool | None, cost: float) -> float:
    if won is None:
        return 0.0
    return (1.0 / cost - 1.0) if won else -1.0


def cluster_ci(values: Sequence[float], labels: Sequence[str]) -> list[float] | None:
    v = np.asarray(values, dtype=float)
    lab = np.asarray(labels).astype(str)
    if len(v) < 2 or len(np.unique(lab)) < 2:
        return None
    dist = fc.boot_dist(v, lab, fc.boot(lab, N_BOOT, SEED))
    return [float(np.quantile(dist, 0.025)), float(np.quantile(dist, 0.975))]


def cluster_p_greater(values: Sequence[float], labels: Sequence[str]) -> float | None:
    """One-sided cluster-bootstrap p of mean <= 0 (share of resamples at or under 0)."""
    v = np.asarray(values, dtype=float)
    lab = np.asarray(labels).astype(str)
    if len(v) < 2 or len(np.unique(lab)) < 2:
        return None
    dist = fc.boot_dist(v, lab, fc.boot(lab, N_BOOT, SEED))
    return float(np.mean(dist <= 0))


def hit(xs: Iterable[bool | None]) -> tuple[float | None, int]:
    d = [x for x in xs if x is not None]
    return (100 * sum(d) / len(d) if d else None), len(d)


def evaluate_cell(
    rs: Sequence[Mapping[str, Any]],
    won: Mapping[str, bool | None],
    level: str,
    rule: str = PRIMARY_PRICE_RULE,
) -> dict[str, Any]:
    """Every per-bet, per-key and adverse-selection statistic of one (group, market) cell at one fill level."""
    out: dict[str, Any] = {"keys": len(rs)}
    if not rs:
        return out
    filled = [r for r in rs if (r["rules"][rule] or {}).get(level)]
    unfilled = [r for r in rs if not (r["rules"][rule] or {}).get(level)]
    h_all, n_all = hit(won[r["key"]] for r in rs)
    h_f, n_f = hit(won[r["key"]] for r in filled)
    h_u, n_u = hit(won[r["key"]] for r in unfilled)
    out.update(
        decided_n_all_filled_unfilled=[n_all, n_f, n_u],
        filled=len(filled),
        fill_pct=round(100 * len(filled) / len(rs), 1),
        hit_taker_all_pct=h_all,
        hit_filled_pct=h_f,
        hit_unfilled_pct=h_u,
        adverse_selection_pts=None if h_all is None or h_f is None else h_all - h_f,
        unfilled_minus_filled_pts=None if h_u is None or h_f is None else h_u - h_f,
        mean_ask_cents=100 * float(np.mean([r["ask0"] for r in rs])),
        mean_rest_cents=100 * float(np.mean([r["rules"][rule]["price"] for r in filled])) if filled else None,
    )
    lab_all = [r["event_id"] for r in rs]
    m = maker_returns = [ret(won[r["key"]], r["rules"][rule]["price"]) for r in filled]
    out["maker_filled_roi_pct"] = 100 * float(np.mean(m)) if m else None
    out["maker_filled_roi_ci95_game_pct"] = (
        None if (c := cluster_ci(m, [r["event_id"] for r in filled])) is None else [100 * c[0], 100 * c[1]]
    )
    for p in READ_PREMISES:
        th = PREMISES[p]["taker_theta"]
        t_all = [ret(won[r["key"]], r["ask0"] + fee(r["ask0"], th)) for r in rs]
        t_same = [ret(won[r["key"]], r["ask0"] + fee(r["ask0"], th)) for r in filled]
        hybrid = []
        for r in rs:
            if (r["rules"][rule] or {}).get(level):
                hybrid.append(ret(won[r["key"]], r["rules"][rule]["price"]))
            else:
                a = r["last_ask"] if r["last_ask"] is not None else r["ask0"]
                hybrid.append(ret(won[r["key"]], a + fee(a, th)))
        maker_only_per_key = [
            ret(won[r["key"]], r["rules"][rule]["price"]) if (r["rules"][rule] or {}).get(level) else 0.0
            for r in rs
        ]
        diff_key = [a - b for a, b in zip(maker_only_per_key, t_all, strict=True)]
        diff_hyb = [a - b for a, b in zip(hybrid, t_all, strict=True)]
        cell = {
            "taker_all_roi_pct": 100 * float(np.mean(t_all)),
            "taker_all_roi_ci95_game_pct": None
            if (c := cluster_ci(t_all, lab_all)) is None
            else [100 * c[0], 100 * c[1]],
            "taker_same_filled_roi_pct": 100 * float(np.mean(t_same)) if t_same else None,
            "maker_only_units_per_key": float(np.mean(maker_only_per_key)),
            "taker_units_per_key": float(np.mean(t_all)),
            "hybrid_units_per_key": float(np.mean(hybrid)),
            "maker_only_minus_taker_per_key_ci95": cluster_ci(diff_key, lab_all),
            "hybrid_minus_taker_per_key_ci95": cluster_ci(diff_hyb, lab_all),
            "units_total": {
                "maker_only": float(np.sum(maker_only_per_key)),
                "taker": float(np.sum(t_all)),
                "hybrid": float(np.sum(hybrid)),
            },
        }
        if filled:
            # per-bet difference: maker ROI on filled minus taker ROI on all; bootstrap by resampling events and
            # recomputing both means on the resample (ratio of cluster sums)
            cell["maker_filled_minus_taker_all_roi_pts"] = (
                out["maker_filled_roi_pct"] - cell["taker_all_roi_pct"]
            )
            cell["per_bet_diff_ci95_pts"], cell["per_bet_diff_p_one_sided"] = per_bet_diff_boot(
                rs, filled, maker_returns, t_all
            )
            b_mean = float(np.mean([r["rules"][rule]["price"] for r in filled]))
            a_mean = float(np.mean([r["ask0"] + fee(r["ask0"], th) for r in rs]))
            h = (h_all or 50.0) / 100
            cell["break_even_adverse_selection_pts"] = 100 * h * (1 - b_mean / a_mean)
        out[p] = cell
    return out


def per_bet_diff_boot(
    rs: Sequence[Mapping[str, Any]],
    filled: Sequence[Mapping[str, Any]],
    maker_returns: Sequence[float],
    taker_all: Sequence[float],
) -> tuple[list[float] | None, float | None]:
    """Event-clustered bootstrap of mean(maker on filled) - mean(taker on all): resample events, recompute both
    means as ratios of cluster sums."""
    ev = sorted({r["event_id"] for r in rs})
    if len(ev) < 2 or not filled:
        return None, None
    idx = {e: i for i, e in enumerate(ev)}
    d = len(ev)
    ms = np.bincount([idx[r["event_id"]] for r in filled], weights=maker_returns, minlength=d)
    mn = np.bincount([idx[r["event_id"]] for r in filled], minlength=d).astype(float)
    ts = np.bincount([idx[r["event_id"]] for r in rs], weights=taker_all, minlength=d)
    tn = np.bincount([idx[r["event_id"]] for r in rs], minlength=d).astype(float)
    rng = np.random.default_rng(SEED)
    w = rng.multinomial(d, np.full(d, 1.0 / d), size=N_BOOT).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        diff = (w @ ms) / (w @ mn) - (w @ ts) / (w @ tn)
    diff = diff[np.isfinite(diff)]
    if len(diff) == 0:
        return None, None
    return [100 * float(np.quantile(diff, 0.025)), 100 * float(np.quantile(diff, 0.975))], float(
        np.mean(diff <= 0)
    )


def adverse_p_two_sided(
    rs: Sequence[Mapping[str, Any]], won: Mapping[str, bool | None], level: str
) -> float | None:
    """Two-sided p of hit(filled) == hit(unfilled) by a normal two-proportion test (used for the shuffle check)."""
    f = [
        won[r["key"]]
        for r in rs
        if (r["rules"][PRIMARY_PRICE_RULE] or {}).get(level) and won[r["key"]] is not None
    ]
    u = [
        won[r["key"]]
        for r in rs
        if not (r["rules"][PRIMARY_PRICE_RULE] or {}).get(level) and won[r["key"]] is not None
    ]
    if len(f) < 2 or len(u) < 2:
        return None
    p1, p2 = sum(f) / len(f), sum(u) / len(u)
    pp = (sum(f) + sum(u)) / (len(f) + len(u))
    se = math.sqrt(max(pp * (1 - pp) * (1 / len(f) + 1 / len(u)), 1e-12))
    zz = abs(p1 - p2) / se
    return float(2 * (1 - statistics.NormalDist().cdf(zz)))


def holm(pvals: Sequence[float | None]) -> list[float | None]:
    idx = [i for i, p in enumerate(pvals) if p is not None]
    adj: list[float | None] = [None] * len(pvals)
    order = sorted(idx, key=lambda i: pvals[i])  # type: ignore[arg-type,return-value]
    m = len(order)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * float(pvals[i])))  # type: ignore[arg-type]
        adj[i] = run
    return adj


def sensitivity_grid(h_base: float, b: float, taker_cost: float) -> list[dict[str, Any]]:
    """Maker units per attempted key (maker-only) vs taker units per key, over fill rate x adverse selection."""
    taker = h_base / taker_cost - 1
    grid = []
    for a in (0, 2, 4, 6, 8, 10, 15):
        maker_bet = (h_base - a / 100) / b - 1
        grid.append(
            {
                "adverse_selection_pts": a,
                "maker_roi_per_fill_pct": round(100 * maker_bet, 2),
                "taker_roi_pct": round(100 * taker, 2),
                **{
                    f"maker_units_per_key_at_fill_{int(100 * f)}pct": round(f * maker_bet, 4)
                    for f in (0.1, 0.2, 0.3, 0.4, 0.6, 1.0)
                },
            }
        )
    return grid


def compute(rows: Sequence[Mapping[str, Any]], won: Mapping[str, bool | None]) -> dict[str, Any]:
    cells: dict[str, Any] = {}
    for g in GROUPS:
        for m in MARKETS:
            rs = [r for r in rows if r["group"] == g and r["market"] == m]
            cells[f"{g}|{m}"] = {lv: evaluate_cell(rs, won, lv) for lv in LEVELS} | {
                "descriptive_price_rules_level_V": {
                    rule: evaluate_cell(rs, won, "V_cross_or_vacated", rule)
                    for rule in PRICE_RULES
                    if rule != PRIMARY_PRICE_RULE and all(r["rules"][rule] is not None for r in rs)
                }
            }
    conf = []
    for g in GROUPS:
        c = cells[f"{g}|spread"]["V_cross_or_vacated"]
        p0 = c.get("P0_legacy_0.07", {})
        conf.append(
            {
                "member": f"{g}|spread",
                "filled": c.get("filled", 0),
                "p": p0.get("per_bet_diff_p_one_sided"),
                "diff_pts": p0.get("maker_filled_minus_taker_all_roi_pts"),
                "ci95_pts": p0.get("per_bet_diff_ci95_pts"),
            }
        )
    adj = holm([x["p"] for x in conf])
    for x, a in zip(conf, adj, strict=True):
        x["p_holm"] = a
        if x["filled"] < 30:
            x["verdict"] = "INSUFFICIENT-N"
        elif a is not None and a < ALPHA:
            x["verdict"] = "CONFIRMED (maker beats taker per bet)"
        else:
            x["verdict"] = "NOT-CONFIRMED"
    sens = {}
    for g in GROUPS:
        c = cells[f"{g}|spread"]["V_cross_or_vacated"]
        if c.get("filled") and c.get("hit_taker_all_pct") is not None:
            for p in ("P0_legacy_0.07", "P1_api_0.0695_rebate70"):
                th = PREMISES[p]["taker_theta"]
                a = c["mean_ask_cents"] / 100
                sens[f"{g}|spread|{p}"] = sensitivity_grid(
                    c["hit_taker_all_pct"] / 100, c["mean_rest_cents"] / 100, a + fee(a, th)
                )
    return {"cells": cells, "confirmatory": conf, "sensitivity": sens}


def shuffle_check(rows: Sequence[Mapping[str, Any]], won: Mapping[str, bool | None]) -> dict[str, Any]:
    rng = np.random.default_rng(SEED + 1)
    passes = Counter()
    tried = Counter()
    price_only = defaultdict(list)
    lv, th = "V_cross_or_vacated", PREMISES["P0_legacy_0.07"]["taker_theta"]
    cells = {
        f"{g}|{m}": [r for r in rows if r["market"] == m and r["group"] == g] for g in GROUPS for m in MARKETS
    }
    for _ in range(N_SHUFFLE):
        for name, rs in cells.items():
            if not rs:
                continue
            keys = [r["key"] for r in rs]
            vals = [won[k] for k in keys]
            perm = rng.permutation(len(vals))
            sw = {k: vals[j] for k, j in zip(keys, perm, strict=True)}
            p = adverse_p_two_sided(rs, sw, lv)
            if p is not None:
                tried[name] += 1
                passes[name] += p < ALPHA
            fl = [r for r in rs if (r["rules"][PRIMARY_PRICE_RULE] or {}).get(lv)]
            if fl:
                mk = float(np.mean([ret(sw[r["key"]], r["rules"][PRIMARY_PRICE_RULE]["price"]) for r in fl]))
                tk = float(np.mean([ret(sw[r["key"]], r["ask0"] + fee(r["ask0"], th)) for r in rs]))
                price_only[name].append(100 * (mk - tk))
    rate = {k: round(100 * passes[k] / tried[k], 1) for k in tried}
    worst = max(rate.values()) if rate else 0.0
    return {
        "shuffles": N_SHUFFLE,
        "note": "outcomes shuffled across the keys of each (group, market) cell; V level, primary rule; the "
        "maker-minus-taker per-bet ROI under shuffled outcomes is the price-only advantage (P0)",
        "adverse_selection_test_pass_rate_pct": rate,
        "stop": worst > 10.0,
        "price_only_advantage_pts_mean": {k: round(float(np.mean(v)), 2) for k, v in price_only.items()},
    }


def load_rows() -> list[dict[str, Any]]:
    return [json.loads(x) for x in KEY_FILLS.read_text(encoding="utf-8").splitlines() if x.strip()]


def outcomes_for(rows: Sequence[Mapping[str, Any]], scores: Mapping[str, Mapping[str, Any]]) -> dict:
    won: dict[str, bool | None] = {}
    for r in rows:
        sc = scores.get(r["event_id"])
        if sc is not None:
            won[r["key"]] = fc.grade_contract((r["sel"], r["cline"]), r["market"], sc)
    return won


def cmd_run(args: argparse.Namespace) -> int:
    require_opt_in(args.opt_in)
    sha = pin_guard()
    rows = load_rows()
    entry = claim_read(sha)
    prep_walk = fc.forward_walk()
    oc, o_audit = fc.forward_outcomes([r["event_id"] for r in prep_walk], opt_in=fc.OPT_IN_TOKEN)
    scores, s_audit = fc.forward_scores(opt_in=fc.OPT_IN_TOKEN)
    allsc = {e: {"margin": v["margin"], "total": v["total"]} for e, v in scores.items()}
    allsc.update({e: dict(v) for e, v in oc.items()})
    won = outcomes_for(rows, allsc)
    graded = [r for r in rows if r["key"] in won]
    shuffle = shuffle_check(graded, won)
    res: dict[str, Any] = {
        "id": "ncaaf-inv-maker-read-261127",
        "rule_sha256": sha,
        "read": entry,
        "outcome_audit": o_audit,
        "score_audit": {k: v for k, v in s_audit.items() if k != "events"},
        "graded_keys": len(graded),
        "ungraded_keys": len(rows) - len(graded),
        "graded_by_cell": dict(Counter(f"{r['group']}|{r['market']}" for r in graded)),
        "shuffle_check": shuffle,
    }
    if not shuffle["stop"]:
        res.update(compute(graded, won))
    else:
        res["stopped"] = "shuffled-outcome check failed (>10% of shuffles pass); no result computed"
    nc.write_json(RESULT_JSON, res)
    print(json.dumps({"graded": len(graded), "stop": shuffle["stop"]}))
    return 0


def cmd_dryrun(args: argparse.Namespace) -> int:
    """The read pipeline on synthetic coin-flip outcomes into a scratch path outside outputs/ (no read log)."""
    out = Path(args.out).resolve()
    if str(out).lower().startswith(str((REPO / "outputs").resolve()).lower()):
        return 2
    rows = load_rows()
    rng = np.random.default_rng(args.seed)
    won = {r["key"]: bool(rng.random() < 0.5) for r in rows}
    res = {"synthetic": True, "shuffle_check": shuffle_check(rows, won), **compute(rows, won)}
    nc.write_json(out, res)
    print(json.dumps({"synthetic": True, "rows": len(rows)}))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fees").set_defaults(fn=cmd_fees)
    sub.add_parser("fills").set_defaults(fn=cmd_fills)
    sub.add_parser("rule").set_defaults(fn=cmd_rule)
    sub.add_parser("verify-pin").set_defaults(fn=cmd_verify_pin)
    d = sub.add_parser("dryrun")
    d.add_argument("--out", required=True)
    d.add_argument("--seed", type=int, default=5)
    d.set_defaults(fn=cmd_dryrun)
    r = sub.add_parser("run")
    r.add_argument("--opt-in", default=None)
    r.set_defaults(fn=cmd_run)
    args = ap.parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
