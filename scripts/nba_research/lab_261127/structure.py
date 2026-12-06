"""NBA lab Stream S (quick-261127-3kr T3). RESEARCH ONLY, nothing here serves or writes runtime state.

1. Prior-season verdict tests pinned in rule_structure_261127.json (K_S = 3):
   - S1: moneyline vs spread coherence at the close (isotonic spread-to-win map fit on train).
   - S2-spread / S2-total: stale-line value per lag on teamrankings movement, 2016-17 .. 2022-23.
   ``verify_pin`` runs first; every outcome comes through ``lab_common.join_outcomes``.
2. Current-season (2026-27) PRICE-ONLY descriptives: maker vs taker, ladder coherence, Polymarket lag.
   Their loaders read allowlisted keys only, never a score / result / pnl / settled-status field, and
   never call ``join_outcomes``. They carry no verdict.

    python scripts/nba_research/lab_261127/structure.py --runtime-root E:/model-prediction-runtime
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import itertools

import inventory
import lab_common as lc

from model_prediction.domain import EASTERN, parse_utc
from model_prediction.portfolio.auto_buyer_ledger import taker_fee_per_share

HERE = Path(__file__).resolve().parent
REPO = lc.REPO
RULE = HERE / "rule_structure_261127.json"
RULE_SHA = HERE / "rule_structure_261127.sha256"
OUT = REPO / "outputs" / "nba" / "lab_261127"
BASE = REPO / "data" / "research" / "nba_lab_261127" / "base"
V10 = REPO / "data" / "research" / "nba_v10"
SCOREBOARD = V10 / "games" / "scoreboard_index.jsonl"
ESPN_LINES = V10 / "espn_odds" / "espn_lines.jsonl"
INTL = V10 / "polymarket_intl"

S2_SEASONS = range(2017, 2024)  # ESPN season_year of 2016-17 .. 2022-23
S2_MIN_LEAD = timedelta(minutes=30)
S2_MIN_MOVE = 1.0
S1_THRESHOLD = 0.03
S1_ASK_PAD = 0.005
BREAK_EVEN = 0.5225
K_S = 3
ALPHA_PLAIN = 0.05
ALPHA_K = 2 * 0.05 / K_S  # two-sided percentile alpha whose lower tail is the one-sided 0.05/K_S bound
Z_K = 2.128045234184984  # z_{1 - 0.05/3}
Z_POWER = 0.8416212335729143  # z_{0.80}
MIN_N = 200
LAG_MOVE_PTS = 1.0
LAG_MOVE_PROB = 0.03
INTL_TOKEN_PREFIX = 40

# Allowlists for the current-season loaders (outcome-free by construction).
SNAPSHOT_KEYS = (
    "event_id",
    "event_slug",
    "event_title",
    "event_start_utc",
    "market_slug",
    "market_type",
    "market_state",
    "line",
    "team",
    "observed_at_utc",
)
SIDE_KEYS = ("description", "bid", "ask")
ESPN_CAPTURE_KEYS = ("event_id", "event_start_utc", "observed_at_utc", "home_team", "away_team")
PAPER_KEYS = (
    "sport",
    "model_id",
    "market_type",
    "order_state",
    "fill_known",
    "fallback_resting_shares",
    "fee_usd",
    "fee_source",
    "primary_fee_usd",
)
OUTCOME_LIKE = ("score", "result", "pnl", "settle", "status", "closing", "clv", "winner", "resolved")


def fee(price: float) -> float:
    return taker_fee_per_share(price)


# ------------------------------------------------------------------ statistics


def boot_stat(values: Sequence[float] | np.ndarray, dates: Sequence[str]) -> dict[str, Any]:
    """Mean of per-bet values, date-clustered: plain 95% and K_S-adjusted bounds plus the MDE."""
    res = lc.cluster_bootstrap(
        {"v": np.asarray(values, float), "n": np.ones(len(values))},
        list(dates),
        lc.ratio("v", "n"),
        alphas=(ALPHA_PLAIN, ALPHA_K),
    )
    plain = res["bounds"][f"{ALPHA_PLAIN:.6g}"]
    kadj = res["bounds"][f"{ALPHA_K:.6g}"]
    se = (plain[1] - plain[0]) / (2 * 1.959963984540054) if all(map(math.isfinite, plain)) else float("nan")
    return {
        "n": len(values),
        "n_dates": res["n_dates"],
        "point": res["point"],
        "plain95": plain,
        "k_adjusted": kadj,
        "k_adjusted_lower_one_sided": kadj[0],
        "se_clustered": se,
        "mde": (Z_K + Z_POWER) * se,
    }


def verdict(stat: Mapping[str, Any], bar: float, pass_label: str) -> str:
    if stat["n"] < MIN_N:
        return "INSUFFICIENT-N"
    return pass_label if stat["k_adjusted_lower_one_sided"] > bar else "NO-GO"


def p_one_sided(stat: Mapping[str, Any], bar: float) -> float | None:
    """Normal-approximation one-sided p of 'statistic > bar' from the pinned point and clustered SE.

    Added after the run for the Task 4 Holm table; a pure function of already-reported numbers, it
    never decides a verdict here (the K_S-adjusted bootstrap bound does).
    """
    se = stat.get("se_clustered")
    if se is None or not math.isfinite(se) or se <= 0:
        return None
    return 0.5 * math.erfc((stat["point"] - bar) / se / math.sqrt(2.0))


# ------------------------------------------------------------------ prior-season loaders


def load_cohort(path: Path = BASE / "cohort.parquet") -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pylist()


def regular_season_meta(path: Path = SCOREBOARD) -> dict[str, dict[str, Any]]:
    """event_id -> season / ids / start for regular-season games, with every score field stripped."""
    meta: dict[str, dict[str, Any]] = {}
    for rec in lc.load_jsonl(path):
        if rec.get("season_type") != "regular-season":
            continue
        meta[str(rec["event_id"])] = {
            "season_year": rec.get("season_year"),
            "event_start_utc": rec.get("event_start_utc"),
            "home_team_id": rec.get("home_team_id"),
            "away_team_id": rec.get("away_team_id"),
        }
    return meta


def _team_ok(value: Any) -> bool:
    try:
        return 1 <= int(value) <= 30
    except (TypeError, ValueError):
        return False


def load_tr_events(path: Path, meta: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """S2 universe: season filter FIRST (the file holds 2026-27 rows), then regular season, team ids <= 30."""
    out = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            rec = json.loads(line)
            season = rec.get("season_year")
            if not isinstance(season, int) or season not in S2_SEASONS:
                continue
            m = meta.get(str(rec.get("event_id")))
            if m is None or not (_team_ok(m["home_team_id"]) and _team_ok(m["away_team_id"])):
                continue
            out.append(
                {
                    "event_id": str(rec["event_id"]),
                    "season_year": season,
                    "event_start_utc": rec["event_start_utc"],
                    "et_date": lc.et_date_of(rec["event_start_utc"]),
                    "spread": [
                        {"line": m_["line"], "t": m_["line_date_utc"]}
                        for m_ in rec.get("tr_spread_movement") or []
                        if m_.get("line") is not None and m_.get("line_date_utc")
                    ],
                    "total": [
                        {"line": m_["line"], "t": m_["line_date_utc"]}
                        for m_ in rec.get("tr_total_movement") or []
                        if m_.get("line") is not None and m_.get("line_date_utc")
                    ],
                }
            )
    return out


# ------------------------------------------------------------------ S1


def fit_map(lines: Sequence[float], home_wins: Sequence[int]) -> Callable[[Any], np.ndarray]:
    """Empirical P(home win) as a monotone function of the home line (harness convention, + = home fav)."""
    from sklearn.isotonic import IsotonicRegression

    iso = IsotonicRegression(increasing=True, out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(np.asarray(lines, float), np.asarray(home_wins, float))
    return lambda x: iso.predict(np.atleast_1d(np.asarray(x, float)))


def s1_line(row: Mapping[str, Any]) -> float | None:
    """The line paired with the ML close's own source (a cross-source line gap can fake a 3 pp gap)."""
    source = row.get("ml_close_source")
    value = row.get("espn_line_margin") if source == "espn_book_median" else row.get("line_margin")
    if source not in ("espn_book_median", "archive") or value is None:
        return None
    return float(value)


def s1_bets(
    rows: Sequence[Mapping[str, Any]], predict: Callable[[Any], np.ndarray]
) -> tuple[list[dict[str, Any]], Counter[str]]:
    """Outcome-free bet specs: which ML side the map says is underpriced by >= 3 pp, and its cost."""
    bets: list[dict[str, Any]] = []
    skipped: Counter[str] = Counter()
    for r in rows:
        line, ml = s1_line(r), r.get("ml_close_devig_home")
        if line is None or ml is None:
            skipped["no_paired_line_or_ml"] += 1
            continue
        implied = float(predict(line)[0])
        gap = implied - float(ml)
        if abs(gap) < S1_THRESHOLD - 1e-12:
            continue
        side = "home" if gap > 0 else "away"
        prob = float(ml) if side == "home" else 1.0 - float(ml)
        ask = min(prob + S1_ASK_PAD, 0.999)
        bets.append(
            {
                "event_id": r["event_id"],
                "season_year": r["season_year"],
                "event_start_utc": r["event_start_utc"],
                "et_date": r["et_date"],
                "side": side,
                "gap": gap,
                "devig": prob,
                "ask": ask,
                "cost": ask + fee(ask),
                "cost_06": ask + lc.FEE_SENSITIVITY_COEFFICIENT * ask * (1 - ask),
                "maker_cost": max(prob - S1_ASK_PAD, 0.001),
                "ml_close_source": r["ml_close_source"],
            }
        )
    return bets, skipped


def s1_wins(joined: Sequence[Mapping[str, Any]]) -> np.ndarray:
    return np.array(
        [
            (r["home_score"] > r["away_score"])
            if r["side"] == "home"
            else (r["away_score"] > r["home_score"])
            for r in joined
        ],
        bool,
    )


# ------------------------------------------------------------------ S2


def first_qualifying_move(
    movement: Sequence[Mapping[str, Any]], tip_utc: str, market: str
) -> dict[str, Any] | None:
    """The event's first >= 1 pt move between consecutive items whose LATER item is >= 30 min pre-tip.

    Spread lines are AWAY-signed in the teamrankings feed and are converted to the harness convention
    (+ = home favoured) before use. Nothing after the later item's timestamp is looked at.
    """
    tip = parse_utc(tip_utc)
    items = sorted(((parse_utc(str(m["t"])), float(m["line"])) for m in movement), key=lambda pair: pair[0])
    if market == "spread":
        items = [(t, lc.to_home_margin_line(v, "tr_away_signed")) for t, v in items]
    usable = [it for it in items if it[0] <= tip - S2_MIN_LEAD]
    for idx in range(1, len(usable)):
        (_ta, a), (tb, b) = usable[idx - 1], usable[idx]
        if abs(b - a) >= S2_MIN_MOVE - 1e-12:
            return {
                "pre_line": a,
                "post_line": b,
                "direction": "up" if b > a else "down",
                "move_utc": tb.isoformat(),
                "minutes_before_tip": (tip - tb).total_seconds() / 60.0,
                "opening_jump": idx == 1 and items[0][0] == usable[0][0],
            }
    return None


def grade_s2(market: str, move: Mapping[str, Any], home_score: int, away_score: int) -> int | None:
    """1 = the moved-toward side wins at the PRE-move line, 0 = loses, None = push."""
    pre = float(move["pre_line"])
    value = (home_score - away_score) if market == "spread" else (home_score + away_score)
    if value == pre:
        return None
    above = value > pre
    return int(above if move["direction"] == "up" else not above)


def s2_moves(events: Sequence[Mapping[str, Any]], market: str) -> list[dict[str, Any]]:
    out = []
    for ev in events:
        move = first_qualifying_move(ev[market], ev["event_start_utc"], market)
        if move is not None:
            out.append({k: ev[k] for k in ("event_id", "season_year", "event_start_utc", "et_date")} | move)
    return out


# ------------------------------------------------------------------ prior-season run


def run_prior(rule: Mapping[str, Any], scoreboard: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """S1 and S2 on prior seasons. Returns the results, the merged join audit and the S1 map."""
    split = rule["split"]
    cohort = load_cohort()
    train = [
        r
        for r in cohort
        if r["et_date"] < split["validation_start"] and r.get("espn_line_margin") is not None
    ]
    test = [r for r in cohort if r["et_date"] >= split["validation_start"]]
    joined_train, audit_train = lc.join_outcomes(train, scoreboard)
    predict = fit_map(
        [r["espn_line_margin"] for r in joined_train],
        [int(r["home_score"] > r["away_score"]) for r in joined_train],
    )
    bets, skipped = s1_bets(test, predict)
    joined_bets, audit_bets = lc.join_outcomes(bets, scoreboard)
    wins = s1_wins(joined_bets)
    dates = [r["et_date"] for r in joined_bets]
    cost = np.array([r["cost"] for r in joined_bets])
    s1 = boot_stat(np.where(wins, (1 - cost) / cost, -1.0), dates)
    s1["verdict"] = verdict(s1, 0.0, "GO-PROVISIONAL")
    s1["p_one_sided_normal_approx"] = p_one_sided(s1, 0.0)
    s1["hit_rate"] = float(wins.mean()) if len(wins) else None
    s1["mean_cost"] = float(cost.mean()) if len(cost) else None
    desc: dict[str, Any] = {}
    for label, key in (("maker_reference", "maker_cost"), ("fee_0.06_sensitivity", "cost_06")):
        c = np.array([r[key] for r in joined_bets])
        desc[label] = boot_stat(np.where(wins, (1 - c) / c, -1.0), dates) if len(c) else None
    for label, pred in (
        ("validation", lambda r: r["et_date"] < split["holdout_start"]),
        ("holdout", lambda r: r["et_date"] >= split["holdout_start"]),
        ("buy_home", lambda r: r["side"] == "home"),
        ("buy_away", lambda r: r["side"] == "away"),
    ):
        idx = [i for i, r in enumerate(joined_bets) if pred(r)]
        if idx:
            desc[label] = boot_stat(
                np.where(wins[idx], (1 - cost[idx]) / cost[idx], -1.0), [dates[i] for i in idx]
            )
    s1["descriptive"] = desc
    s1["map"] = {
        "n_train_fit": len(joined_train),
        "p_home_at": {
            str(x): round(float(predict(x)[0]), 4) for x in (-10.0, -5.0, -1.0, 0.0, 1.0, 5.0, 10.0)
        },
    }
    s1["n_test_rows"] = len(test)
    s1["skipped"] = dict(skipped)
    s1["sources"] = dict(Counter(r["ml_close_source"] for r in joined_bets))

    meta = regular_season_meta()
    events = load_tr_events(ESPN_LINES, meta)
    s2: dict[str, Any] = {"n_events_universe": len(events)}
    audits = [audit_train, audit_bets]
    for market in ("spread", "total"):
        moves = s2_moves(events, market)
        joined, audit = lc.join_outcomes(moves, scoreboard)
        audits.append(audit)
        graded = [(r, grade_s2(market, r, r["home_score"], r["away_score"])) for r in joined]
        pushes = sum(g is None for _, g in graded)
        kept = [(r, g) for r, g in graded if g is not None]
        stat = boot_stat([g for _, g in kept], [r["et_date"] for r, _ in kept])
        stat["verdict"] = verdict(stat, BREAK_EVEN, "VALUE-CONFIRMED")
        stat["p_one_sided_normal_approx"] = p_one_sided(stat, BREAK_EVEN)
        stat["n_moves"] = len(moves)
        stat["median_abs_move_pts"] = (
            statistics.median(abs(m["post_line"] - m["pre_line"]) for m in moves) if moves else None
        )
        stat["pushes"] = pushes
        stat["break_even"] = BREAK_EVEN
        sub: dict[str, Any] = {}
        for label, pred in (
            ("opening_jump", lambda r: r["opening_jump"]),
            ("later_move", lambda r: not r["opening_jump"]),
            ("move_up", lambda r: r["direction"] == "up"),
            ("move_down", lambda r: r["direction"] == "down"),
        ):
            part = [(r, g) for r, g in kept if pred(r)]
            if part:
                sub[label] = boot_stat([g for _, g in part], [r["et_date"] for r, _ in part])
        by_season = defaultdict(list)
        for r, g in kept:
            by_season[r["season_year"]].append(g)
        sub["per_season_hit_rate"] = {
            str(k): {"n": len(v), "hit": round(sum(v) / len(v), 4)} for k, v in sorted(by_season.items())
        }
        sub["median_minutes_before_tip"] = (
            statistics.median(r["minutes_before_tip"] for r, _ in kept) if kept else None
        )
        stat["descriptive"] = sub
        s2[f"S2_{market}"] = stat
    results = {"S1": s1, "S2_spread": s2["S2_spread"], "S2_total": s2["S2_total"], "s2_universe": len(events)}
    return {"results": results, "audit": lc.merge_audits(audits), "predict": predict}


# ------------------------------------------------------------------ current-season loaders (outcome-free)


def _pick(rec: Mapping[str, Any], keys: Iterable[str]) -> dict[str, Any]:
    return {k: rec.get(k) for k in keys}


def load_snapshots(root: Path) -> list[dict[str, Any]]:
    """Pre-start Polymarket US snapshot rows, allowlisted keys only (prices, lines, times)."""
    out = []
    for path in sorted((root / "odds" / "nba").glob("*/polymarket_snapshots.jsonl")):
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                rec = json.loads(line)
                row = _pick(rec, SNAPSHOT_KEYS)
                row["long"] = _pick(rec.get("long") or {}, SIDE_KEYS)
                row["short"] = _pick(rec.get("short") or {}, SIDE_KEYS)
                try:
                    t, start = parse_utc(str(row["observed_at_utc"])), parse_utc(str(row["event_start_utc"]))
                except (TypeError, ValueError):
                    continue
                if t >= start:
                    continue
                row["_t"], row["_start"] = t, start
                out.append(row)
    return out


def load_espn_capture(root: Path) -> list[dict[str, Any]]:
    """DraftKings pre-tip capture: devigged consensus prices and lines only."""
    out = []
    for path in sorted((root / "odds" / "nba").glob("*/espn_odds.jsonl")):
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                rec = json.loads(line)
                row = _pick(rec, ESPN_CAPTURE_KEYS)
                cons = rec.get("consensus") or {}
                ml, sp, tot = cons.get("moneyline") or {}, cons.get("spread") or {}, cons.get("total") or {}
                row["ml_home"], row["ml_away"] = ml.get("home"), ml.get("away")
                row["spread_home_line"], row["spread_home"], row["spread_away"] = (
                    sp.get("home_line"),
                    sp.get("home"),
                    sp.get("away"),
                )
                row["total_line"], row["total_over"], row["total_under"] = (
                    tot.get("line"),
                    tot.get("over"),
                    tot.get("under"),
                )
                try:
                    row["_t"], row["_start"] = (
                        parse_utc(str(row["observed_at_utc"])),
                        parse_utc(str(row["event_start_utc"])),
                    )
                except (TypeError, ValueError):
                    continue
                if row["_t"] < row["_start"]:
                    out.append(row)
    return out


def load_ledger_rows(ledgers_db: Path) -> list[dict[str, Any]]:
    """Task 1's outcome-free inventory SQL, with the settled-status column dropped."""
    rows = inventory.load_ledger(ledgers_db)
    for r in rows:
        r.pop("status", None)
    return rows


def load_paper_rows(path: Path) -> list[dict[str, Any]]:
    out = []
    if not path.is_file():
        return out
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rec = json.loads(line)
                if str(rec.get("sport", "")).lower() == "nba":
                    out.append(_pick(rec, PAPER_KEYS))
    return out


def load_quote_db_counts(db: Path) -> dict[str, Any]:
    conn = lc.connect_ro(db)
    try:
        rows = conn.execute(
            "SELECT market_type, COUNT(*), COUNT(DISTINCT observed_at_utc), MIN(observed_at_utc), "
            "MAX(observed_at_utc) FROM market_quotes WHERE sport = 'nba' AND source = 'polymarket_us' "
            "GROUP BY market_type"
        ).fetchall()
    finally:
        conn.close()
    return {r[0]: {"rows": r[1], "instants": r[2], "first": r[3], "last": r[4]} for r in rows}


def load_intl(intl_dir: Path) -> dict[str, dict[str, Any]]:
    """event slug -> moneyline outcome names, tokens, start; price history strictly before the start."""
    out: dict[str, dict[str, Any]] = {}
    histories: dict[str, list[Path]] = defaultdict(list)
    for path in (intl_dir / "history").glob("*.json"):
        histories[path.name.split("_")[0]].append(path)
    for path in sorted((intl_dir / "events").glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        for ev in payload if isinstance(payload, list) else [payload]:
            for mk in ev.get("markets") or []:
                if mk.get("sportsMarketType") != "moneyline" or mk.get("slug") != ev.get("slug"):
                    continue
                try:
                    start = parse_utc(str(mk["gameStartTime"]))
                    names = json.loads(mk["outcomes"])
                    tokens = json.loads(mk["clobTokenIds"])
                except (KeyError, TypeError, ValueError):
                    continue
                series = {}
                for name, token in zip(names, tokens, strict=False):
                    pts = []
                    # history file names carry only the first 40 digits of the token id
                    for hp in histories.get(str(token)[:INTL_TOKEN_PREFIX], []):
                        for p in json.loads(hp.read_text(encoding="utf-8")):
                            t = datetime.fromtimestamp(int(p["t"]), tz=start.tzinfo)
                            if t < start:
                                pts.append((t, float(p["p"])))
                    pts.sort()
                    series[name] = pts
                out[str(mk["slug"])] = {"start": start, "outcomes": names, "series": series}
    return out


# ------------------------------------------------------------------ current-season helpers


def home_nickname(title: str | None) -> str | None:
    """'DET Pistons vs. ATL Hawks' -> 'Hawks' (the second team is home; slug nba-<away>-<home>-date)."""
    if not title or " vs. " not in title:
        return None
    parts = title.split(" vs. ", 1)[1].split(" ", 1)
    return parts[1].strip() if len(parts) == 2 else None


def _is_team(full: str | None, nick: str | None) -> bool:
    return bool(full and nick and str(full).strip().lower().endswith(nick.strip().lower()))


def orient(row: Mapping[str, Any], home_nick: str | None) -> dict[str, Any] | None:
    """A snapshot rung as YES = 'home_margin > x' (spread) / 'total > x' (total), with bid/ask both sides.

    ``_build_snapshot``: the long side is ``team`` at the market's own ``line``; the short side is the
    negation. Total long sides are 'Over'. Only half-point lines (no pushes).
    """
    long_, short = row["long"], row["short"]
    if None in (long_.get("bid"), long_.get("ask"), short.get("bid"), short.get("ask"), row.get("line")):
        return None
    line = float(row["line"])
    if abs(line * 2 % 2 - 1) > 1e-9:
        return None
    if row["market_type"] == "total":
        desc = str(long_.get("description") or "").strip().lower()
        if desc not in ("over", "under"):
            return None
        yes, no = (long_, short) if desc == "over" else (short, long_)
        x = line
    elif row["market_type"] == "spread":
        if home_nick is None or not row.get("team"):
            return None
        if _is_team(row["team"], home_nick):
            yes, no, x = long_, short, -line
        else:
            yes, no, x = short, long_, line
    else:
        return None
    return {
        "x": x,
        "yes_bid": float(yes["bid"]),
        "yes_ask": float(yes["ask"]),
        "no_bid": float(no["bid"]),
        "no_ask": float(no["ask"]),
        "mid": (float(yes["bid"]) + float(yes["ask"])) / 2.0,
        "slug": row["market_slug"],
    }


def ml_home(row: Mapping[str, Any], home_nick: str | None) -> dict[str, float] | None:
    long_, short = row["long"], row["short"]
    if None in (long_.get("bid"), long_.get("ask"), short.get("bid"), short.get("ask")) or home_nick is None:
        return None
    home, away = (long_, short) if _is_team(row.get("team"), home_nick) else (short, long_)
    return {
        "home_bid": float(home["bid"]),
        "home_ask": float(home["ask"]),
        "away_ask": float(away["ask"]),
        "home_mid": (float(home["bid"]) + float(home["ask"])) / 2.0,
    }


CORE_MID = (0.10, 0.90)


def ladder_checks(rungs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Three tiers of ladder incoherence (YES = above the threshold, so prices must fall as x rises).

    - violations: adjacent rungs whose YES mid rises with x (wide tail books produce many of these);
      ``core_violations`` keeps only pairs whose mids both lie in 10-90%;
    - crossed: any ordered pair whose higher-threshold YES bid exceeds the lower one's YES ask (a
      pre-fee arbitrage);
    - arbs: any ordered pair where YES ask (low x) + NO ask (high x) + both taker fees < 100 c.
    """
    ordered = sorted(rungs, key=lambda r: r["x"])
    violations, core, crossed, arbs = [], [], [], []
    for a, b in itertools.pairwise(ordered):
        if a["mid"] < b["mid"] - 1e-9:
            item = (a["slug"], b["slug"], round((b["mid"] - a["mid"]) * 100, 2))
            violations.append(item)
            if all(CORE_MID[0] <= r["mid"] <= CORE_MID[1] for r in (a, b)):
                core.append(item)
    for i, a in enumerate(ordered):
        for b in ordered[i + 1 :]:
            if b["yes_bid"] > a["yes_ask"] + 1e-9:
                crossed.append((a["slug"], b["slug"], round((b["yes_bid"] - a["yes_ask"]) * 100, 2)))
            if is_arbitrage(a["yes_ask"], b["no_ask"]):
                total = a["yes_ask"] + b["no_ask"] + fee(a["yes_ask"]) + fee(b["no_ask"])
                arbs.append((a["slug"], b["slug"], round((1.0 - total) * 100, 2)))
    return {"violations": violations, "core_violations": core, "crossed": crossed, "arbs": arbs}


def is_arbitrage(yes_ask_low: float, no_ask_high: float) -> bool:
    """Buy YES at the lower threshold and NO at the higher one: one of them always pays 100 c."""
    return yes_ask_low + no_ask_high + fee(yes_ask_low) + fee(no_ask_high) < 1.0 - 1e-9


def ladder_median(rungs: Sequence[Mapping[str, Any]]) -> float | None:
    """x where the YES mid crosses 50% (first crossing, linear interpolation)."""
    ordered = sorted(rungs, key=lambda r: r["x"])
    for a, b in itertools.pairwise(ordered):
        if a["mid"] >= 0.5 >= b["mid"] and a["mid"] != b["mid"]:
            return a["x"] + (a["mid"] - 0.5) / (a["mid"] - b["mid"]) * (b["x"] - a["x"])
    return None


def trade_through(
    first_bid: float, first_t: datetime, later: Sequence[tuple[datetime, float]], start: datetime
) -> float | None:
    """Minutes to the first later pre-start observation whose ask is at or below the resting bid."""
    for t, ask in later:
        if first_t < t < start and ask <= first_bid + 1e-12:
            return (t - first_t).total_seconds() / 60.0
    return None


def _q(values: Sequence[float], q: float) -> float | None:
    if not values:
        return None
    return float(np.quantile(np.asarray(values, float), q))


def _dist(values: Sequence[float]) -> dict[str, Any]:
    return {
        "n": len(values),
        "median": _q(values, 0.5),
        "p25": _q(values, 0.25),
        "p75": _q(values, 0.75),
        "p90": _q(values, 0.9),
    }


# ------------------------------------------------------------------ (i) maker vs taker


def _side_of(row: Mapping[str, Any], snap: Mapping[str, Any]) -> str | None:
    """'long' / 'short' for the ledger row's selection, by the snapshot orientation (inventory logic)."""
    sel = str(row.get("selection") or "").lower()
    market = str(row.get("market_type") or "").lower()
    if market == "total":
        desc = str((snap.get("long") or {}).get("description") or "").strip().lower()
        if desc not in ("over", "under") or sel not in ("over", "under"):
            return None
        return "long" if desc == sel else "short"
    team = {"home": row.get("home_team"), "away": row.get("away_team")}.get(sel)
    anchor = snap.get("team")
    if not team or not anchor or anchor not in (row.get("home_team"), row.get("away_team")):
        return None
    return "long" if team == anchor else "short"


def maker_vs_taker(
    ledger_rows: Sequence[Mapping[str, Any]],
    by_slug: Mapping[str, Sequence[Mapping[str, Any]]],
    inventory_json: Mapping[str, Any],
    paper_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    snaps = inventory.SnapshotIndex()
    inv_time = parse_utc(str(inventory_json.get("generated_at_et")))
    per_model: dict[str, Any] = {}
    for model in inventory.MODELS:
        rows = [r for r in ledger_rows if r.get("model_id") == model]
        fs = inventory.first_sightings(rows)
        keys = [v["first"] for v in fs.values() if v["first"] is not None]
        at_inv = sum(
            1 for f in keys if f.get("created_at_utc") and parse_utc(str(f["created_at_utc"])) <= inv_time
        )
        costs, fills_min, causes = [], [], Counter()
        n_checked = 0
        for first in keys:
            if not first.get("snapshot_path") or not first.get("snapshot_record_id"):
                causes["no_path_or_id"] += 1
                continue
            snap, why = snaps.lookup(str(first["snapshot_path"]), str(first["snapshot_record_id"]))
            if snap is None:
                causes[why] += 1
                continue
            side = _side_of(first, snap)
            sd = (snap.get(side) or {}) if side else {}
            if side is None or sd.get("ask") is None or sd.get("bid") is None:
                causes["orientation_or_price_missing"] += 1
                continue
            ask, bid = float(sd["ask"]), float(sd["bid"])
            costs.append(100.0 * (ask + fee(ask) - bid))
            try:
                t0, start = parse_utc(str(snap["observed_at_utc"])), parse_utc(str(snap["event_start_utc"]))
            except (KeyError, TypeError, ValueError):
                causes["no_times"] += 1
                continue
            later = [
                (o["_t"], float(o[side]["ask"]))
                for o in by_slug.get(str(snap.get("market_slug")), [])
                if o[side].get("ask") is not None
            ]
            n_checked += 1
            minutes = trade_through(bid, t0, later, start)
            if minutes is not None:
                fills_min.append(minutes)
            causes["ok"] += 1
        inv_model = (inventory_json.get("ledger") or {}).get("per_model", {}).get(model) or {}
        per_model[model] = {
            "qualifying_first_sighting_keys_now": len(keys),
            "qualifying_keys_created_by_inventory_time": at_inv,
            "inventory_json_qualifying_keys": sum(
                int(m.get("qualifying_first_sighting_keys") or 0)
                for m in inv_model.values()
                if isinstance(m, dict)
            ),
            "taker_minus_maker_cents": _dist(costs),
            "resting_bid_trade_through": {
                "keys_checked": n_checked,
                "filled": len(fills_min),
                "fill_share": round(len(fills_min) / n_checked, 4) if n_checked else None,
                "minutes_to_fill": _dist(fills_min),
            },
            "causes": dict(causes),
        }
    maker_rows = [
        r
        for r in paper_rows
        if (r.get("fallback_resting_shares") or 0) > 0 or str(r.get("fee_source") or "").startswith("maker")
    ]
    return {
        "per_model": per_model,
        "maker_fee_premise": {
            "code_comment": "portfolio/auto_buyer_ledger.py: 'A post-only resting remainder is a maker fill and is "
            "not charged here' (a modelling assumption of the code, not an exchange record)",
            "nba_paper_rows": len(paper_rows),
            "nba_paper_rows_with_a_maker_fill": len(maker_rows),
            "verdict": "CONFIRMED" if maker_rows else "UNVERIFIED",
        },
        "cadence_caveat": "snapshot cadence median about 61 min, so the trade-through count is a lower-resolution "
        "estimate; an ask touching the bid also does not prove queue priority",
    }


# ------------------------------------------------------------------ (ii) ladder coherence


def _instants(
    snapshots: Sequence[Mapping[str, Any]],
) -> dict[str, list[tuple[datetime, list[Mapping[str, Any]]]]]:
    grouped: dict[tuple[str, datetime], list[Mapping[str, Any]]] = defaultdict(list)
    for r in snapshots:
        grouped[(str(r["event_id"]), r["_t"])].append(r)
    per_event: dict[str, list[tuple[datetime, list[Mapping[str, Any]]]]] = defaultdict(list)
    for (eid, t), rows in grouped.items():
        per_event[eid].append((t, rows))
    for seq in per_event.values():
        seq.sort(key=lambda pair: pair[0])
    return per_event


def ladder_coherence(
    per_event: Mapping[str, Sequence[tuple[datetime, Sequence[Mapping[str, Any]]]]],
    predict: Callable[[Any], np.ndarray],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    unresolved: Counter[str] = Counter()
    gaps: list[float] = []
    takeable = big = 0
    tiers = ("violations", "core_violations", "crossed", "arbs")
    for market in ("spread", "total"):
        instants = 0
        with_tier: Counter[str] = Counter()
        pairs: Counter[str] = Counter()
        persist: Counter[tuple[str, bool]] = Counter()
        edges: dict[str, list[float]] = {"crossed": [], "arbs": []}
        for seq in per_event.values():
            prev_ids: set[tuple[str, str, str]] = set()
            for _t, rows in seq:
                nick = home_nickname(next((r.get("event_title") for r in rows), None))
                rungs = []
                for r in rows:
                    if r["market_type"] != market:
                        continue
                    o = orient(r, nick)
                    if o is None:
                        unresolved[market] += 1
                    else:
                        rungs.append(o)
                if len(rungs) < 2:
                    prev_ids = set()
                    continue
                instants += 1
                chk = ladder_checks(rungs)
                ids = {(tier, a, b) for tier in tiers for a, b, _ in chk[tier]}
                for tier in tiers:
                    with_tier[tier] += bool(chk[tier])
                    pairs[tier] += len(chk[tier])
                for tier in edges:
                    edges[tier] += [e for _, _, e in chk[tier]]
                for i in prev_ids:
                    persist[(i[0], i in ids)] += 1
                prev_ids = ids
        out[market] = {
            "instants": instants,
            **{
                tier: {
                    "instants_with": with_tier[tier],
                    "pairs": pairs[tier],
                    "persisted_to_next_instant": persist[(tier, True)],
                    "gone_at_next_instant": persist[(tier, False)],
                }
                for tier in tiers
            },
            "crossed_edge_cents_before_fees": _dist(edges["crossed"]),
            "arbitrage_edge_cents_after_fees": _dist(edges["arbs"]),
        }
    n_ml = 0
    for seq in per_event.values():
        for _t, rows in seq:
            nick = home_nickname(next((r.get("event_title") for r in rows), None))
            ml_rows = [r for r in rows if r["market_type"] == "moneyline"]
            rungs = [o for o in (orient(r, nick) for r in rows if r["market_type"] == "spread") if o]
            if not ml_rows or len(rungs) < 2:
                continue
            ml = ml_home(ml_rows[0], nick)
            m = ladder_median(rungs)
            if ml is None or m is None:
                continue
            n_ml += 1
            implied = float(predict(m)[0])
            gap = ml["home_mid"] - implied
            gaps.append(100.0 * gap)
            big += abs(gap) >= S1_THRESHOLD
            if gap < 0:
                takeable += implied - ml["home_ask"] - fee(ml["home_ask"]) > 0
            else:
                takeable += (1 - implied) - ml["away_ask"] - fee(ml["away_ask"]) > 0
    out["ml_vs_spread_ladder"] = {
        "instants": n_ml,
        "gap_ml_mid_minus_map_cents": _dist(gaps),
        "abs_gap_cents": _dist([abs(g) for g in gaps]),
        "instants_abs_gap_ge_3pp": big,
        "instants_gap_above_cost_to_take": takeable,
        "map": "S1 isotonic map fit on prior-season train games, read at the ladder median margin",
    }
    out["orientation_unresolved_rungs"] = dict(unresolved)
    return out


# ------------------------------------------------------------------ (iii) Polymarket lag


def _pm_contract(
    rows: Sequence[Mapping[str, Any]], market: str, x: float, side: str, nick: str | None
) -> float | None:
    """Polymarket ask for YES/NO of the contract at threshold x (spread / total) or the ML side."""
    if market == "moneyline":
        ml = next((ml_home(r, nick) for r in rows if r["market_type"] == "moneyline"), None)
        if ml is None:
            return None
        return ml["home_ask"] if side == "yes" else ml["away_ask"]
    for r in rows:
        if r["market_type"] != market:
            continue
        o = orient(r, nick)
        if o is not None and abs(o["x"] - x) < 1e-9:
            return o["yes_ask"] if side == "yes" else o["no_ask"]
    return None


def dk_moves(seq: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Consecutive DK observations of one event: line moves >= 1 pt, ML devig moves >= 3 pp."""
    out = []
    for a, b in itertools.pairwise(seq):
        sa, sb = a.get("spread_home_line"), b.get("spread_home_line")
        if None not in (sa, sb, b.get("spread_home"), b.get("spread_away")) and abs(sb - sa) >= LAG_MOVE_PTS:
            toward_home = sb < sa  # ESPN convention: more negative = home more favoured
            out.append(
                {
                    "market": "spread",
                    "x": -float(sb),
                    "side": "yes" if toward_home else "no",
                    "fair": float(b["spread_home"] if toward_home else b["spread_away"]),
                    "t": b["_t"],
                }
            )
        ta, tb = a.get("total_line"), b.get("total_line")
        if None not in (ta, tb, b.get("total_over"), b.get("total_under")) and abs(tb - ta) >= LAG_MOVE_PTS:
            up = tb > ta
            out.append(
                {
                    "market": "total",
                    "x": float(tb),
                    "side": "yes" if up else "no",
                    "fair": float(b["total_over"] if up else b["total_under"]),
                    "t": b["_t"],
                }
            )
        ma, mb = a.get("ml_home"), b.get("ml_home")
        if None not in (ma, mb, b.get("ml_away")) and abs(mb - ma) >= LAG_MOVE_PROB - 1e-12:
            up = mb > ma
            out.append(
                {
                    "market": "moneyline",
                    "x": 0.0,
                    "side": "yes" if up else "no",
                    "fair": float(mb if up else b["ml_away"]),
                    "t": b["_t"],
                }
            )
    return out


def stale_check(
    move: Mapping[str, Any],
    pm_seq: Sequence[tuple[datetime, Sequence[Mapping[str, Any]]]],
    nick: str | None,
    start: datetime,
) -> dict[str, Any] | None:
    """At the first PM instant at/after the DK move: is the moved-toward side's ask below the DK fair?"""
    times = [t for t, _ in pm_seq]
    i = bisect_left(times, move["t"])
    ask = None
    while i < len(pm_seq) and pm_seq[i][0] < start:
        ask = _pm_contract(pm_seq[i][1], move["market"], move["x"], move["side"], nick)
        if ask is not None:
            break
        i += 1
    if ask is None:
        return None
    t0 = pm_seq[i][0]
    stale = ask < move["fair"] - 1e-12
    persistence = None
    if stale:
        end = start
        for t, rows in pm_seq[i + 1 :]:
            if t >= start:
                break
            later = _pm_contract(rows, move["market"], move["x"], move["side"], nick)
            if later is not None and later >= move["fair"]:
                end = t
                break
        persistence = (end - t0).total_seconds() / 60.0
    return {
        "delay_min": (t0 - move["t"]).total_seconds() / 60.0,
        "stale": stale,
        "gap_cents": 100.0 * (move["fair"] - ask),
        "gap_net_fee_cents": 100.0 * (move["fair"] - ask - fee(ask)),
        "persistence_min": persistence,
    }


def polymarket_lag(
    espn_rows: Sequence[Mapping[str, Any]],
    per_event: Mapping[str, Sequence[tuple[datetime, Sequence[Mapping[str, Any]]]]],
) -> dict[str, Any]:
    pm_index: dict[tuple[datetime, str], str] = {}
    for eid, seq in per_event.items():
        if not seq:
            continue
        rows = seq[0][1]
        nick = home_nickname(next((r.get("event_title") for r in rows), None))
        if nick:
            pm_index[(rows[0]["_start"], nick.lower())] = eid
    dk: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    seen = set()
    for r in espn_rows:
        key = (r["event_id"], r["_t"])
        if key not in seen:
            seen.add(key)
            dk[str(r["event_id"])].append(r)
    results: dict[str, list[dict[str, Any]]] = defaultdict(list)
    base: Counter[tuple[str, bool]] = Counter()
    matched = 0
    for seq in dk.values():
        seq.sort(key=lambda r: r["_t"])
        start, home = seq[0]["_start"], str(seq[0].get("home_team") or "")
        eid = next((e for (s, n), e in pm_index.items() if s == start and home.lower().endswith(n)), None)
        if eid is None:
            continue
        matched += 1
        pm_seq = per_event[eid]
        nick = home_nickname(next((r.get("event_title") for r in pm_seq[0][1]), None))
        moves = dk_moves(seq)
        moved_t = {m["t"] for m in moves}
        for m in moves:
            res = stale_check(m, pm_seq, nick, start)
            if res is not None:
                results[m["market"]].append(res)
        for b in seq[1:]:
            if b["_t"] in moved_t:
                continue
            for market, x, fair_yes, fair_no in (
                ("moneyline", 0.0, b.get("ml_home"), b.get("ml_away")),
                (
                    "spread",
                    None if b.get("spread_home_line") is None else -float(b["spread_home_line"]),
                    b.get("spread_home"),
                    b.get("spread_away"),
                ),
                ("total", b.get("total_line"), b.get("total_over"), b.get("total_under")),
            ):
                if None in (x, fair_yes, fair_no):
                    continue
                for side, fair in (("yes", fair_yes), ("no", fair_no)):
                    res = stale_check(
                        {"market": market, "x": float(x), "side": side, "fair": float(fair), "t": b["_t"]},
                        pm_seq,
                        nick,
                        start,
                    )
                    if res is not None:
                        base[(market, res["stale"])] += 1
    out: dict[str, Any] = {"dk_events": len(dk), "dk_events_matched_to_polymarket": matched}
    for market in ("spread", "total", "moneyline"):
        rs = results.get(market, [])
        stale = [r for r in rs if r["stale"]]
        b_stale, b_all = base[(market, True)], base[(market, True)] + base[(market, False)]
        out[market] = {
            "dk_moves_checked": len(rs),
            "not_reflected_at_next_pm_observation": len(stale),
            "share_not_reflected": round(len(stale) / len(rs), 4) if rs else None,
            "pm_delay_minutes": _dist([r["delay_min"] for r in rs]),
            "stale_gap_cents": _dist([r["gap_cents"] for r in stale]),
            "stale_gap_net_fee_cents": _dist([r["gap_net_fee_cents"] for r in stale]),
            "stale_net_fee_positive": sum(r["gap_net_fee_cents"] > 0 for r in stale),
            "persistence_minutes": _dist(
                [r["persistence_min"] for r in stale if r["persistence_min"] is not None]
            ),
            "no_move_base_rate": {
                "side_checks": b_all,
                "ask_below_dk_fair": b_stale,
                "share": round(b_stale / b_all, 4) if b_all else None,
            },
        }
    return out


def intl_comparison(
    intl: Mapping[str, Mapping[str, Any]],
    per_event: Mapping[str, Sequence[tuple[datetime, Sequence[Mapping[str, Any]]]]],
) -> dict[str, Any]:
    """US moneyline mid vs the intl price (latest point at/before the US instant, within 15 min)."""
    gaps, takeable, n = [], 0, 0
    moves = stale = 0
    stale_gaps = []
    events = 0
    for seq in per_event.values():
        if not seq:
            continue
        rows0 = seq[0][1]
        slug = next((r.get("event_slug") for r in rows0), None)
        ev = intl.get(str(slug))
        nick = home_nickname(next((r.get("event_title") for r in rows0), None))
        if ev is None or nick is None:
            continue
        home_name = next((nm for nm in ev["outcomes"] if nick.lower().endswith(str(nm).lower())), None)
        if home_name is None:
            home_name = next((nm for nm in ev["outcomes"] if str(nm).lower().endswith(nick.lower())), None)
        pts = ev["series"].get(home_name) if home_name else None
        if not pts:
            continue
        events += 1
        ts = [t for t, _ in pts]
        prev_p = None
        for t, rows in seq:
            ml = next((ml_home(r, nick) for r in rows if r["market_type"] == "moneyline"), None)
            j = bisect_right(ts, t) - 1
            if ml is None or j < 0 or (t - ts[j]) > timedelta(minutes=15):
                continue
            p = pts[j][1]
            n += 1
            gaps.append(100.0 * (ml["home_mid"] - p))
            takeable += (p - ml["home_ask"] - fee(ml["home_ask"]) > 0) or (
                (1 - p) - ml["away_ask"] - fee(ml["away_ask"]) > 0
            )
            if prev_p is not None and abs(p - prev_p) >= LAG_MOVE_PROB - 1e-12:
                moves += 1
                ask, fair = (ml["home_ask"], p) if p > prev_p else (ml["away_ask"], 1 - p)
                if ask < fair - 1e-12:
                    stale += 1
                    stale_gaps.append(100.0 * (fair - ask))
            prev_p = p
    return {
        "events_matched": events,
        "us_instants_with_intl_price": n,
        "us_mid_minus_intl_cents": _dist(gaps),
        "abs_gap_cents": _dist([abs(g) for g in gaps]),
        "instants_with_a_side_takeable_vs_intl_after_fee": takeable,
        "intl_moves_ge_3pp_between_us_instants": moves,
        "us_ask_below_moved_intl_price": stale,
        "stale_gap_cents": _dist(stale_gaps),
        "scope": "moneyline only; intl price = last traded/marked history point, not a two-sided book",
    }


def run_current(
    root: Path, predict: Callable[[Any], np.ndarray], inventory_json: Mapping[str, Any]
) -> dict[str, Any]:
    snaps = load_snapshots(root)
    by_slug: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in snaps:
        by_slug[str(r["market_slug"])].append(r)
    for v in by_slug.values():
        v.sort(key=lambda r: r["_t"])
    per_event = _instants(snaps)
    days = sorted({r["_t"].astimezone(EASTERN).date().isoformat() for r in snaps})
    out: dict[str, Any] = {
        "label": "outcome-free, current season, descriptive",
        "snapshot_rows_pre_start": len(snaps),
        "snapshot_events": len(per_event),
        "snapshot_dates": [days[0], days[-1]] if days else [None, None],
        "market_quotes_db": load_quote_db_counts(root / "market_quotes.db"),
    }
    out["maker_vs_taker"] = maker_vs_taker(
        load_ledger_rows(root / "ledgers" / "ledgers.db"),
        by_slug,
        inventory_json,
        load_paper_rows(root / "paper_auto_buyer" / "auto_buyer_ledger.jsonl"),
    )
    out["ladder_coherence"] = ladder_coherence(per_event, predict)
    espn = load_espn_capture(root)
    out["polymarket_lag_vs_draftkings"] = polymarket_lag(espn, per_event) | {"dk_rows_pre_tip": len(espn)}
    out["polymarket_us_vs_intl"] = intl_comparison(load_intl(INTL), per_event)
    return out


# ------------------------------------------------------------------ card


def _pct(x: float | None, digits: int = 1) -> str:
    return "n/a" if x is None or not math.isfinite(x) else f"{100 * x:.{digits}f}%"


def _ci(pair: Sequence[float]) -> str:
    return f"[{_pct(pair[0])}, {_pct(pair[1])}]"


def _c(x: float | None, digits: int = 1) -> str:
    return "n/a" if x is None else f"{x:.{digits}f} c"


def _p(stat: Mapping[str, Any]) -> str:
    p = stat.get("p_one_sided_normal_approx")
    return "n/a" if p is None else f"{p:.2g}"


def _m(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.0f} min"


CAPTURE_DESIGNS = (
    (
        "Synchronized 5-min pre-tip DraftKings + Polymarket ladder capture (makes S2 actionable)",
        (
            "Data held: DraftKings via the ESPN scoreboard capture (5 dates, 2026-11-21..25, about 10-min cadence) and "
            "Polymarket US snapshots (median gap 61 min), never on a shared clock. PIT: both are live captures with "
            "observed_at_utc, so a joint capture is point-in-time by construction. Cadence: every 5 min from T-6 h to "
            "tip, one pass that reads both sources inside the same 30 s window and stamps one capture_id. Storage: "
            "runtime odds/nba/<date>/sync_ladder.jsonl (one row per contract per pass, prices as probabilities). "
            "Cost/terms: Polymarket US gateway is the existing authenticated client (no new cost); ESPN (Disney) terms "
            "forbid automated extraction per SOURCE_REGISTER.md, so a licensed odds feed (The Odds API, terms/pricing "
            "UNVERIFIED in the register beyond its public pricing page) is the compliant source. Proposal only."
        ),
    ),
    (
        "Pregame referee-assignment capture with fetched_at",
        (
            "Data held: officials' names per game from ESPN summaries (post-game, PIT_UNVERIFIED). The register read "
            "official.nba.com stating assignments post at about 9:00 am ET on game day. Cadence: one GET per game day "
            "at 10:00 am ET plus a 4:00 pm ET re-check, storing fetched_at_utc and the page sha256. Storage: runtime "
            "referees/nba/<date>.json. Cost: free page; NBA.com terms per the register (automated use UNVERIFIED), so "
            "operator sign-off first. Proposal only."
        ),
    ),
    (
        "Paper resting-order cohort (maker fills)",
        (
            "Data held: none; every NBA paper row is an immediate fill and the maker-fee premise is UNVERIFIED. Design: "
            "for each first-sighting key the buyer would take, also post a PAPER post-only bid at the first-sighting "
            "bid, cancelled at event_start_utc; a fill is recorded only when a later snapshot shows the side's ask at "
            "or below the bid (the trade-through rule here), with the time and the queue caveat. Storage: runtime "
            "paper_auto_buyer/resting_cohort.jsonl. Cost: none (paper). Needs a faster snapshot cadence (5-10 min) to be "
            "informative. A real maker-fee check needs one operator-approved live post-only order. Proposal only."
        ),
    ),
    (
        "Official injury-report capture",
        (
            "Data held: the runtime already holds injury_reports/nba/ for 7 current-only dates (2026-11-21..27) and "
            "the research tree holds monthly official-report files from 2021-22. Cadence: every official release "
            "(about every 30-60 min on game days, plus the T-60 min pass), storing the PDF sha256, release time and "
            "fetched_at_utc so the T-60 min availability feature is point-in-time. Storage: runtime injury_reports/nba/"
            "<date>/. Cost: free public PDFs; terms per the register. Proposal only."
        ),
    ),
    (
        "Pre-tip book-close capture (replaces the uncaptured close)",
        (
            "Data held: archive and ESPN closes have no capture time, so every close-based number here is a PROXY. "
            "Design: one capture at T-5 min and one at tip for every NBA game (spread, total, ML, devigged), from a "
            "licensed feed, stamped observed_at_utc. Storage: runtime odds/nba/<date>/close_capture.jsonl. Cost/terms: "
            "UNVERIFIED (licensed feed); ESPN extraction is not compliant per the register. Proposal only."
        ),
    ),
)


def _reading(key: str, stat: Mapping[str, Any]) -> str:
    """Plain-words reading of one pinned verdict (never a new statistic)."""
    if key == "S1":
        neg = stat["plain95"][1] < 0
        return "S1 " + stat["verdict"] + (" (the plain 95% interval lies entirely below zero)" if neg else "")
    if stat["verdict"] == "VALUE-CONFIRMED":
        return (
            f"{key} VALUE-CONFIRMED: value per lag confirmed on teamrankings history only; the Polymarket "
            "premise is untested and this is not an execution GO"
        )
    return (
        f"{key} {stat['verdict']} (point {_pct(stat['point'])}, but the K_S-adjusted bound is below 52.25%)"
    )


def render_card(card: Mapping[str, Any]) -> str:
    v, cur = card["prior_season"], card.get("current_season") or {}
    lines = [
        "# NBA lab Stream S: structure card (quick-261127-3kr T3)",
        "",
        (
            f"Rule `{card['rule_id']}` sha256 `{card['rule_sha256']}` (commit `{card['rule_commit']}`). "
            f"K_S = {K_S}, verdict on the one-sided K_S-adjusted bound (alpha 0.05/3); the plain 95% bound is shown "
            "beside it. Bootstrap: 4000 draws, clustered by ET date, seed 17. Prices in percent or cents only."
        ),
        "",
        (
            "Operator hard rule 2026-11-27: no 2026-27 outcome reaches any number here. Every outcome came through "
            "`lab_common.join_outcomes`: "
            f"{card['outcome_join_audit']['n_joined']} rows joined, seasons {card['outcome_join_audit']['seasons']}, "
            f"max ET date {card['outcome_join_audit']['max_et_date']}. Current-season outcome joins: "
            f"{card['current_season_outcome_joins']}."
        ),
        "",
        "## Verdicts (prior seasons only)",
        "",
        (
            "| Test | n | Statistic | Point | Plain 95% CI | K_S-adjusted lower bound | Bar | MDE at this n | "
            "One-sided p (normal approx.) | Verdict |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    s1 = v["S1"]
    lines.append(
        f"| S1 ML vs spread coherence | {s1['n']} | fee-netted ROI | {_pct(s1['point'])} | {_ci(s1['plain95'])} | "
        f"{_pct(s1['k_adjusted_lower_one_sided'])} | > 0.0% | {_pct(s1['mde'])} ROI | {_p(s1)} | **{s1['verdict']}** |"
    )
    for key, label in (("S2_spread", "S2 stale line, spread"), ("S2_total", "S2 stale line, total")):
        s = v[key]
        lines.append(
            f"| {label} | {s['n']} | hit rate | {_pct(s['point'])} | {_ci(s['plain95'])} | "
            f"{_pct(s['k_adjusted_lower_one_sided'])} | > 52.25% | {_pct(s['mde'])} pts | {_p(s)} | **{s['verdict']}** |"
        )
    d = s1["descriptive"]
    lines += [
        "",
        "MDE = (z at 0.05/3 one-sided + z at 80% power) x the date-clustered standard error at the realised n.",
        (
            "The one-sided p is a normal approximation from the point and the clustered SE, added after the run "
            "for the synthesis's Holm table; it decides nothing here. The descriptive splits and section 3 carry no "
            "test and so no MDE."
        ),
        "",
        "Reading: " + "; ".join(_reading(k, v[k]) for k in ("S1", "S2_spread", "S2_total")) + ".",
        "",
        (
            "Placebo: the same S2 code path on fabricated random scores (dry run before the pin) gave 50.8% (spread) "
            "and 50.1% (total), so the S2 grading has no built-in tilt toward the moved-toward side."
        ),
        "",
        "### S1 detail",
        "",
        (
            f"- Map: isotonic P(home win) on the ESPN book-median close home line, fit on {s1['map']['n_train_fit']} "
            f"train games (before 2023-01-05). P(home win) at home line 0.0 = {_pct(s1['map']['p_home_at']['0.0'])}, "
            f"at home favoured by 5.0 = {_pct(s1['map']['p_home_at']['5.0'])}."
        ),
        (
            f"- Test window 2023-01-05 .. 2026-04-12: {s1['n_test_rows']} cohort games, {s1['n']} bets "
            f"(gap of 3 pp or more), sources {s1['sources']}, skipped {s1['skipped']}. Hit rate {_pct(s1['hit_rate'])}, "
            f"mean cost {_pct(s1['mean_cost'])} per $1 payout."
        ),
        (
            f"- Descriptive (no verdict): maker reference ROI {_pct((d.get('maker_reference') or {}).get('point'))}; "
            f"0.06 fee sensitivity {_pct((d.get('fee_0.06_sensitivity') or {}).get('point'))}; validation "
            f"{_pct((d.get('validation') or {}).get('point'))} (n {(d.get('validation') or {}).get('n')}); holdout "
            f"{_pct((d.get('holdout') or {}).get('point'))} (n {(d.get('holdout') or {}).get('n')}); buy home "
            f"{_pct((d.get('buy_home') or {}).get('point'))} (n {(d.get('buy_home') or {}).get('n')}); buy away "
            f"{_pct((d.get('buy_away') or {}).get('point'))} (n {(d.get('buy_away') or {}).get('n')})."
        ),
        "- PROXY: the close has no capture time; even a positive S1 would be GO-PROVISIONAL only.",
        "",
        "### S2 detail",
        "",
        (
            f"- Universe: {v['s2_universe']} regular-season games 2016-17 .. 2022-23 with teamrankings movement. A move is "
            "the event's first change of 1 pt or more between consecutive movement items whose later item is at "
            "least 30 min before tip; the moved-toward side is graded at the PRE-move line, pushes excluded."
        ),
    ]
    for key in ("S2_spread", "S2_total"):
        s, sub = v[key], v[key]["descriptive"]
        oj, lm = sub.get("opening_jump") or {}, sub.get("later_move") or {}
        lines.append(
            f"- {key}: {s['n_moves']} first moves (median size {s['median_abs_move_pts']} pts), {s['pushes']} pushes; "
            f"median {_m(sub['median_minutes_before_tip'])} "
            f"before tip. Descriptive split: opening jump {_pct(oj.get('point'))} (n {oj.get('n')}), later move "
            f"{_pct(lm.get('point'))} (n {lm.get('n')}). Per season: "
            + ", ".join(f"{k} {_pct(x['hit'])} (n {x['n']})" for k, x in sub["per_season_hit_rate"].items())
            + "."
        )
    lines += [
        (
            "- **Untested premise:** that Polymarket still offers the pre-move price after a book has moved. No "
            "prior-season data can test this. The best possible verdict is VALUE-CONFIRMED (value per lag confirmed); "
            "it is never an execution GO without a forward synchronized capture."
        ),
        "",
        "## Current season (2026-27): outcome-free, current season, descriptive",
        "",
        (
            "No verdicts. No score, result, pnl or settled-status field was loaded or filtered on; no outcome join ran. "
            "**Price-only descriptives are this task's reading of the operator rule; the orchestrator can veto them.**"
        ),
        "",
    ]
    if cur:
        lines += _render_current(cur)
    else:
        lines.append("Not run (no runtime root given).")
    lines += ["", "## Capture-job designs (proposals only, nothing built or scheduled)", ""]
    for title, body in CAPTURE_DESIGNS:
        lines += [f"**{title}.** {body}", ""]
    lines += [
        "## Caveats",
        "",
        "- The close (archive and ESPN book median) has no capture time: S1 is a proxy test.",
        (
            "- teamrankings movement items are irregular; a pre-move line was available at the book that posted it, "
            "not necessarily anywhere a bet could be placed."
        ),
        (
            "- The S1 test window overlaps windows read before by other work (see the plan's prior reads); the result "
            "is unscored for this rule, not unread."
        ),
    ]
    return "\n".join(lines) + "\n"


def _render_current(cur: Mapping[str, Any]) -> list[str]:
    mt, lc_, lag, intl = (
        cur["maker_vs_taker"],
        cur["ladder_coherence"],
        cur["polymarket_lag_vs_draftkings"],
        cur["polymarket_us_vs_intl"],
    )
    out = [
        f"Inputs: {cur['snapshot_rows_pre_start']} pre-start Polymarket US snapshot rows, {cur['snapshot_events']} "
        f"events, {cur['snapshot_dates'][0]} .. {cur['snapshot_dates'][-1]}; market_quotes.db rows "
        + ", ".join(f"{k} {x['rows']}" for k, x in sorted(cur["market_quotes_db"].items()))
        + ".",
        "",
        "### (i) Maker vs taker (per qualifying first-sighting key)",
        "",
        (
            "| Model | Keys now (at inventory time / inventory.json) | Taker minus maker, median (p25-p75) | "
            "Resting bid trade-through | Median minutes to fill |"
        ),
        "|---|---|---|---|---|",
    ]
    for model, m in mt["per_model"].items():
        tm, tt = m["taker_minus_maker_cents"], m["resting_bid_trade_through"]
        out.append(
            f"| {model} | {m['qualifying_first_sighting_keys_now']} ({m['qualifying_keys_created_by_inventory_time']} / "
            f"{m['inventory_json_qualifying_keys']}) | {_c(tm['median'])} ({_c(tm['p25'])} - {_c(tm['p75'])}) | "
            f"{tt['filled']} of {tt['keys_checked']} ({_pct(tt['fill_share'])}) | {_m(tt['minutes_to_fill']['median'])} |"
        )
    prem = mt["maker_fee_premise"]
    out += [
        "",
        (
            f"Maker-fee premise: **{prem['verdict']}**. {prem['code_comment']}. NBA paper rows: "
            f"{prem['nba_paper_rows']}, with a maker fill: {prem['nba_paper_rows_with_a_maker_fill']}. "
            f"{mt['cadence_caveat']}."
        ),
        "",
        "### (ii) Ladder coherence",
        "",
        (
            "| Market | Instants | Tier | Instants with | Pairs | Persisted / gone at the event's next instant |"
        ),
        "|---|---|---|---|---|---|",
    ]
    tier_names = {
        "violations": "adjacent mid violation (all rungs)",
        "core_violations": "adjacent mid violation (both mids 10-90%)",
        "crossed": "crossed: higher-x YES bid above lower-x YES ask (pre-fee)",
        "arbs": "executable arbitrage after both taker fees",
    }
    for market in ("spread", "total"):
        x = lc_[market]
        for tier, label in tier_names.items():
            t = x[tier]
            out.append(
                f"| {market} | {x['instants']} | {label} | {t['instants_with']} | {t['pairs']} | "
                f"{t['persisted_to_next_instant']} / {t['gone_at_next_instant']} |"
            )
        out.append(
            f"| {market} | | crossed edge median (pre-fee) / arbitrage edge median (after fees) | | | "
            f"{_c(x['crossed_edge_cents_before_fees']['median'], 2)} / "
            f"{_c(x['arbitrage_edge_cents_after_fees']['median'], 2)} |"
        )
    ml = lc_["ml_vs_spread_ladder"]
    out += [
        "",
        (
            f"ML vs the spread ladder's implied ML (S1 map at the ladder median): {ml['instants']} instants; |gap| median "
            f"{_c(ml['abs_gap_cents']['median'])}, p90 {_c(ml['abs_gap_cents']['p90'])}; gap of 3 pp or more at "
            f"{ml['instants_abs_gap_ge_3pp']} instants; gap above the cost to take at {ml['instants_gap_above_cost_to_take']}."
        ),
        "",
        "### (iii) Polymarket lag vs DraftKings (2026-11-21 .. 25)",
        "",
        (
            f"DraftKings events {lag['dk_events']}, matched to Polymarket {lag['dk_events_matched_to_polymarket']}; "
            f"{lag['dk_rows_pre_tip']} pre-tip DK rows."
        ),
        "",
        (
            "| Market | DK moves checked | Not reflected at next PM observation | Median PM delay | Stale gap median "
            "(net of fee) | Net-of-fee positive | Median persistence | No-move base rate |"
        ),
        "|---|---|---|---|---|---|---|---|",
    ]
    for market in ("spread", "total", "moneyline"):
        x = lag[market]
        b = x["no_move_base_rate"]
        out.append(
            f"| {market} | {x['dk_moves_checked']} | {x['not_reflected_at_next_pm_observation']} "
            f"({_pct(x['share_not_reflected'])}) | {_m(x['pm_delay_minutes']['median'])} | "
            f"{_c(x['stale_gap_cents']['median'])} ({_c(x['stale_gap_net_fee_cents']['median'])}) | "
            f"{x['stale_net_fee_positive']} | {_m(x['persistence_minutes']['median'])} | "
            f"{b['ask_below_dk_fair']} of {b['side_checks']} ({_pct(b['share'])}) |"
        )
    out += [
        "",
        "### Polymarket US vs intl (moneyline)",
        "",
        (
            f"{intl['events_matched']} events, {intl['us_instants_with_intl_price']} US instants with an intl price "
            f"within 15 min: US mid minus intl median {_c(intl['us_mid_minus_intl_cents']['median'])}, |gap| median "
            f"{_c(intl['abs_gap_cents']['median'])}, p90 {_c(intl['abs_gap_cents']['p90'])}; a side takeable against "
            f"the intl price after the fee at {intl['instants_with_a_side_takeable_vs_intl_after_fee']} instants. Intl "
            f"moves of 3 pp or more between US instants: {intl['intl_moves_ge_3pp_between_us_instants']}, US ask still "
            f"below the moved intl price at {intl['us_ask_below_moved_intl_price']}. {intl['scope']}."
        ),
    ]
    return out


# ------------------------------------------------------------------ main


def fabricated_scoreboard(seed: int = 5) -> list[dict[str, Any]]:
    """DRY RUN ONLY: random scores for prior-season regular-season ids (no real score is read)."""
    rng = random.Random(seed)
    out = []
    for eid, m in regular_season_meta().items():
        out.append(
            {
                "event_id": eid,
                "season_year": m["season_year"],
                "event_start_utc": m["event_start_utc"],
                "status": "completed",
                "home_score": rng.randint(85, 135),
                "away_score": rng.randint(85, 135),
            }
        )
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runtime-root")
    ap.add_argument("--out-dir", default=str(OUT))
    ap.add_argument("--fabricated-scores", action="store_true", help="dry run: random scores, no pin")
    ap.add_argument("--skip-current", action="store_true")
    args = ap.parse_args(argv)
    out_dir = Path(args.out_dir)
    rule = json.loads(RULE.read_text(encoding="utf-8"))
    if args.fabricated_scores:
        if out_dir.resolve() == OUT.resolve():
            raise SystemExit("--fabricated-scores must not write to outputs/nba/lab_261127")
        pin = {"rule_sha256": lc.canonical_sha256(rule), "rule_commit": "DRY-RUN-UNPINNED"}
        scoreboard = fabricated_scoreboard()
    else:
        try:
            pin = lc.verify_pin(RULE, RULE_SHA)
        except (lc.PinError, FileNotFoundError) as exc:
            print(f"PIN FAILED: {exc}", file=sys.stderr)
            return 2
        scoreboard = lc.load_jsonl(SCOREBOARD)
    try:
        run = run_prior(rule, scoreboard)
    except lc.CurrentSeasonOutcomeError as exc:
        print(f"GUARD REFUSED: {exc}", file=sys.stderr)
        return 2
    prior, audit = run["results"], run["audit"]
    current: dict[str, Any] = {}
    if not args.skip_current:
        root = lc.runtime_root(args.runtime_root)
        inv = json.loads((OUT / "inventory.json").read_text(encoding="utf-8"))
        current = run_current(root, run["predict"], inv)
    card = {
        "rule_id": rule["id"],
        "rule_sha256": pin["rule_sha256"],
        "rule_commit": pin["rule_commit"],
        "generated_at_et": datetime.now(EASTERN).isoformat(timespec="seconds"),
        "verdicts": {k: prior[k]["verdict"] for k in ("S1", "S2_spread", "S2_total")},
        "outcome_join_audit": audit,
        "current_season_outcome_joins": 0,
        "prior_season": prior,
        "current_season": current,
        "capture_designs": [{"title": t, "design": b} for t, b in CAPTURE_DESIGNS],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "structure_card.json").write_text(
        json.dumps(card, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )
    (out_dir / "structure_card.md").write_text(render_card(card), encoding="utf-8")
    print(json.dumps({"verdicts": card["verdicts"], "audit_max": audit["max_et_date"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
