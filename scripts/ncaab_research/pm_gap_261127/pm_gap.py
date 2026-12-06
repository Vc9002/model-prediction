"""Polymarket executable ask vs an empirical ESPN fair price, NCAAB 2026-27 (quick-261127-2zu T3).

Research only, read-only on the runtime root. The pinned rule is rule_pm_gap_261127.json; ``run`` refuses
to start (exit 2) unless its canonical sha256 equals the committed stamp, the working copy equals HEAD and
the rule commit is an ancestor of HEAD.

What it measures
    fair map     empirical residuals (actual minus ESPN close line) of season years 2019-2025, calibrated
                 out of sample on 2026. These are the ONLY outcomes this script reads.
    gap / CLV    each matched near-line Polymarket contract's first tight pre-start quote against open-fair
                 (decision, UNVERIFIED timing) and close-fair (benchmark), fee-netted, in cents.
    appendix     maker-fee premise, resting-bid fill feasibility, quote cadence, ladder coherence.

OPERATOR RULE (2026-11-27): no test reads, joins, prints or scores any 2026-27 result. Scoreboard records
dated on or after 2026-07-01 are dropped before an event is parsed; the ledger query names its columns and
reads no result, score, settled status or pnl; the auto-buyer ledger is projected to fee and fill fields
before anything else. Realised ROI is therefore "not run".

    OPENBLAS_NUM_THREADS=1 .venv/Scripts/python scripts/ncaab_research/pm_gap_261127/pm_gap.py run
    (also: verify-pin | probe-rules)
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import sqlite3
import statistics
import subprocess
import sys
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from itertools import pairwise
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np

REPO = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(HERE))

from espn_extend import decimal_to_probability  # noqa: F401  re-exported for tests

from model_prediction.data_sources.ncaab_team_crosswalk import TeamCrosswalk, load_espn_teams
from model_prediction.ncaab_first_sighting_report import (
    BBO_PROVENANCE,
    SCOPES,
    _connect_ro,
)
from model_prediction.portfolio.auto_buyer_ledger import taker_fee_per_share

RULE_PATH = HERE / "rule_pm_gap_261127.json"
SHA_PATH = HERE / "rule_pm_gap_261127.sha256"
MARKET_DIR = REPO / "data" / "research" / "ncaab_market"
EXT_DIR = MARKET_DIR / "pm_gap_261127"
TEAMS_JSON = REPO / "data" / "research" / "ncaab_external" / "espn_teams" / "teams.json"
OUT_DIR = REPO / "outputs" / "ncaab" / "pm_gap_261127"
RULES_PROBE = EXT_DIR / "pm_rules_probe.json"
EASTERN = ZoneInfo("America/New_York")

FIT_SEASONS = (2019, 2020, 2022, 2023, 2024, 2025)
TEST_SEASON = 2026
MAIN_ONLY_SEASONS = (2023, 2024, 2025)
SEASON_2027_FIRST_DATE = "2026-07-01"  # any scoreboard record on/after this date is 2026-27: never parsed
SPREAD_EDGES = (0.0, 4.0, 9.0, 15.0)
TOTAL_EDGES = (0.0, 137.5, 146.0)
CAL_OFFSETS = (-6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6)
NEAR_LINE_POINTS = 3.0
MAX_WIDTH = 0.05
TIGHT_WIDTH = 0.02
MATCH_WINDOW = timedelta(hours=36)
CLOSE_FINAL_MIN = timedelta(hours=4)
THRESHOLDS_CENTS = (0, 2)
K_A = 6
ALPHA = 0.05 / K_A
BOOT_N, BOOT_SEED = 4000, 17
MIN_TRADES = 100
HIGH_MAJOR = frozenset({2, 4, 7, 8, 21, 23})
CADENCE_LIMIT_MIN = 30.0
ROI_NOT_RUN = "not run: operator rule, no tests on settled 2026-27 games"
Z_POWER = 0.8416212335729143  # z(0.80)
PROBE_URL = "https://docs.polymarket.us/fees"


# --------------------------------------------------------------------------- pin guard
def canonical_sha(payload: Any) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def rule_sha() -> str:
    return canonical_sha(json.loads(RULE_PATH.read_text(encoding="utf-8")))


def verify_pin(check_git: bool = True) -> str:
    """The rule sha matches the stamp, the working copy is committed and the commit is on HEAD."""
    stamp = SHA_PATH.read_text(encoding="utf-8").split()[0]
    digest = rule_sha()
    if digest != stamp:
        print(f"FATAL: rule sha {digest} != stamp {stamp}", file=sys.stderr)
        raise SystemExit(2)
    if check_git:
        rels = [p.relative_to(REPO).as_posix() for p in (RULE_PATH, SHA_PATH)]
        dirty = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", *rels], cwd=REPO, check=False)
        commit = subprocess.run(
            ["git", "log", "-1", "--format=%H", "--", rels[0]],
            cwd=REPO,
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        ancestor = subprocess.run(
            ["git", "merge-base", "--is-ancestor", commit or "HEAD~0^{tree}", "HEAD"], cwd=REPO, check=False
        )
        if dirty.returncode != 0 or not commit or ancestor.returncode != 0:
            print("FATAL: rule file not committed on HEAD or working copy differs", file=sys.stderr)
            raise SystemExit(2)
    return digest


# --------------------------------------------------------------------------- fair map (pure)
def bucket_index(edges: Sequence[float], value: float) -> int:
    """Half-open [edge_i, edge_i+1); the last bucket is unbounded above."""
    return max(0, bisect_right(list(edges), value) - 1)


@dataclass
class ResidualMap:
    """Empirical residual distribution per bucket; ties at the threshold count one half."""

    edges: tuple[float, ...]
    residuals: dict[int, np.ndarray] = field(default_factory=dict)

    @classmethod
    def fit(cls, edges: Sequence[float], rows: Iterable[tuple[float, float]]) -> ResidualMap:
        """rows: (bucket key value, residual)."""
        grouped: dict[int, list[float]] = defaultdict(list)
        for key, resid in rows:
            grouped[bucket_index(edges, key)].append(float(resid))
        return cls(tuple(edges), {b: np.sort(np.asarray(v)) for b, v in grouped.items()})

    def _arr(self, key: float) -> np.ndarray:
        arr = self.residuals.get(bucket_index(self.edges, key))
        if arr is None or not len(arr):
            raise ValueError(f"empty fair-map bucket for {key}")
        return arr

    def p_greater(self, key: float, threshold: float) -> float:
        arr = self._arr(key)
        lo, hi = np.searchsorted(arr, threshold, "left"), np.searchsorted(arr, threshold, "right")
        return float(((len(arr) - hi) + 0.5 * (hi - lo)) / len(arr))

    def p_less(self, key: float, threshold: float) -> float:
        arr = self._arr(key)
        lo, hi = np.searchsorted(arr, threshold, "left"), np.searchsorted(arr, threshold, "right")
        return float((lo + 0.5 * (hi - lo)) / len(arr))

    def counts(self) -> dict[str, int]:
        return {str(b): len(v) for b, v in sorted(self.residuals.items())}


def fair_home_cover(smap: ResidualMap, line: float, h: float) -> float:
    """P(home_margin + h > 0) given home line L: r = margin + L > L - h."""
    return smap.p_greater(abs(line), line - h)


def fair_away_cover(smap: ResidualMap, line: float, a: float) -> float:
    """P(away_margin + a > 0) = P(margin < a) = P(r < L + a)."""
    return smap.p_less(abs(line), line + a)


def fair_over(tmap: ResidualMap, total: float, x: float) -> float:
    return tmap.p_greater(total, x - total)


def fair_under(tmap: ResidualMap, total: float, x: float) -> float:
    return tmap.p_less(total, x - total)


def fair_home_win(smap: ResidualMap, line: float) -> float:
    return smap.p_greater(abs(line), line)


def side_fair(
    market: str, selection: str, line: float | None, espn_line: float, smap: ResidualMap, tmap: ResidualMap
) -> float:
    if market == "spread":
        assert line is not None
        return (fair_home_cover if selection == "home" else fair_away_cover)(smap, espn_line, line)
    if market == "total":
        assert line is not None
        return (fair_over if selection == "over" else fair_under)(tmap, espn_line, line)
    p_home = fair_home_win(smap, espn_line)
    return p_home if selection == "home" else 1.0 - p_home


# --------------------------------------------------------------------------- contracts (pure)
@dataclass(frozen=True)
class Side:
    market: str
    selection: str  # home | away | over | under
    line: float | None  # in the selection's own orientation (spread), the total line, None for moneyline
    ask: float
    bid: float

    @property
    def mid(self) -> float:
        return (self.ask + self.bid) / 2.0


def contract_sides(
    market: str, line: float | None, team_is_home: bool | None, bid: float, ask: float
) -> tuple[Side, Side]:
    """(long, short) buyable sides of one snapshot row. Long = the row's team T at line x (spread),
    over x (total), T wins (moneyline); short = the opponent at -x, under x, the opponent wins."""
    short_ask, short_bid = 1.0 - bid, 1.0 - ask
    if market == "total":
        assert line is not None
        return Side("total", "over", line, ask, bid), Side("total", "under", line, short_ask, short_bid)
    if team_is_home is None:
        raise ValueError("team orientation unresolved")
    t_sel, o_sel = ("home", "away") if team_is_home else ("away", "home")
    if market == "spread":
        assert line is not None
        return Side("spread", t_sel, line, ask, bid), Side("spread", o_sel, -line, short_ask, short_bid)
    return Side("moneyline", t_sel, None, ask, bid), Side("moneyline", o_sel, None, short_ask, short_bid)


def all_in(ask: float) -> float:
    return ask + taker_fee_per_share(ask)


def clv_cents(close_fair: float, ask: float) -> float:
    return 100.0 * (close_fair - all_in(ask))


def is_arbitrage(dominating_ask: float, dominated_opposite_ask: float) -> bool:
    """Buy the dominating leg and the dominated leg's opposite side: one always pays; executable
    only when both asks plus both taker fees are under 100 cents."""
    return all_in(dominating_ask) + all_in(dominated_opposite_ask) < 1.0


def resting_fill(bid: float, later_asks: Iterable[float]) -> bool:
    """A resting bid fills only when a later pre-start ask trades through it (ask <= bid)."""
    return any(a <= bid + 1e-12 for a in later_asks)


def home_oriented_spread(
    line: float, team_is_home: bool, bid: float, ask: float
) -> tuple[float, float, float]:
    """(h, bid, ask) of 'home covers at h' for a spread row."""
    if team_is_home:
        return line, bid, ask
    return -line, 1.0 - ask, 1.0 - bid


# --------------------------------------------------------------------------- statistics (pure)
def cluster_bootstrap_mean(
    values: Sequence[float], clusters: Sequence[str], n: int = BOOT_N, seed: int = BOOT_SEED
) -> np.ndarray:
    keys = sorted(set(clusters))
    index = {k: i for i, k in enumerate(keys)}
    sums = np.zeros(len(keys))
    cnts = np.zeros(len(keys))
    for v, c in zip(values, clusters, strict=True):
        sums[index[c]] += v
        cnts[index[c]] += 1
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(keys), size=(n, len(keys)))
    return sums[draws].sum(axis=1) / cnts[draws].sum(axis=1)


def norm_ppf(q: float) -> float:
    return statistics.NormalDist().inv_cdf(q)


def summarise_clv(values: Sequence[float], clusters: Sequence[str]) -> dict[str, Any]:
    n = len(values)
    out: dict[str, Any] = {"n": n, "days": len(set(clusters)), "mean_clv_cents": None}
    if n == 0:
        return out
    boot = cluster_bootstrap_mean(values, clusters)
    out.update(
        {
            "mean_clv_cents": float(np.mean(values)),
            "lb_bonferroni_cents": float(np.quantile(boot, ALPHA)),
            "ci95_cents": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
            "p_one_sided": float(np.mean(boot <= 0.0)),
            "share_positive": sum(1 for v in values if v > 0) / n,
        }
    )
    return out


def mde_points(n: int, p: float) -> float | None:
    if n <= 0 or not 0 < p < 1:
        return None
    return 100.0 * (norm_ppf(1 - ALPHA) + Z_POWER) * math.sqrt(p * (1 - p) / n)


def rule_verdict(stats: dict[str, Any]) -> str:
    if stats["n"] < MIN_TRADES:
        return "INSUFFICIENT-N (NO-GO)"
    if (
        stats["mean_clv_cents"] is not None
        and stats["mean_clv_cents"] > 0
        and stats["lb_bonferroni_cents"] > 0
    ):
        return "PROMISING-UNDERPOWERED"
    return "NO-GO"


def quantiles(values: Sequence[float]) -> dict[str, float] | None:
    if not values:
        return None
    arr = np.asarray(values)
    return {f"p{q}": float(np.percentile(arr, q)) for q in (5, 25, 50, 75, 95)} | {
        "mean": float(arr.mean()),
        "n": len(arr),
    }


# --------------------------------------------------------------------------- loading
def _iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except ValueError:
                continue


def load_historical() -> list[dict[str, Any]]:
    """Joined historical rows (season years 2019-2026, never 2027): lines plus final scores."""
    lines: dict[str, dict[str, Any]] = {}
    for path, seasons in (
        (MARKET_DIR / "espn_lines.jsonl", {2023, 2024, 2025, 2026}),
        (MARKET_DIR / "backfill_261120" / "espn_lines.jsonl", {2019, 2020, 2022}),
    ):
        for rec in _iter_jsonl(path):
            season = rec.get("season_year")
            if season not in seasons:  # 2027 dropped here, before any join
                continue
            sel = rec["selected"]
            lines[str(rec["event_id"])] = {
                "season": int(season),
                "spread": sel["home_spread_line"],
                "total": sel["total_line"],
                "source": "main" if "backfill" not in str(path) else "backfill",
            }
    rows = []
    seen: set[str] = set()
    for path in (MARKET_DIR / "scoreboard.jsonl", MARKET_DIR / "backfill_261120" / "scoreboard.jsonl"):
        for rec in _iter_jsonl(path):
            if str(rec.get("date", "9999")) >= SEASON_2027_FIRST_DATE or rec.get("http_status") != 200:
                continue  # 2026-27: never parsed
            for ev in rec["events"]:
                eid = str(ev["event_id"])
                line = lines.get(eid)
                if line is None or eid in seen or not ev.get("completed"):
                    continue
                if ev.get("home_score") is None or ev.get("away_score") is None:
                    continue
                if line["season"] >= 2027:
                    raise RuntimeError("2026-27 row reached the outcome join")
                seen.add(eid)
                rows.append(
                    {
                        "event_id": eid,
                        "season": line["season"],
                        "source": line["source"],
                        "spread": line["spread"],
                        "total": line["total"],
                        "margin": int(ev["home_score"]) - int(ev["away_score"]),
                        "points": int(ev["home_score"]) + int(ev["away_score"]),
                    }
                )
    return rows


def fit_maps(rows: Sequence[dict[str, Any]], seasons: Iterable[int]) -> tuple[ResidualMap, ResidualMap]:
    keep = set(seasons)
    fit = [r for r in rows if r["season"] in keep]
    smap = ResidualMap.fit(
        SPREAD_EDGES, ((abs(r["spread"]), r["margin"] + r["spread"]) for r in fit if r["spread"] is not None)
    )
    tmap = ResidualMap.fit(
        TOTAL_EDGES, ((r["total"], r["points"] - r["total"]) for r in fit if r["total"] is not None)
    )
    return smap, tmap


def _normal_p_greater(train: np.ndarray, threshold: float) -> float:
    mu, sd = float(train.mean()), float(train.std(ddof=1))
    return 1.0 - statistics.NormalDist(mu, sd).cdf(threshold)


def _cal_block(preds: list[float], real: list[float], normal: list[float] | None = None) -> dict[str, Any]:
    if not preds:
        return {"n": 0}
    p, y = np.asarray(preds), np.asarray(real)
    bins = np.minimum((p * 10).astype(int), 9)
    ece = sum(
        abs(p[bins == b].mean() - y[bins == b].mean()) * (bins == b).sum()
        for b in range(10)
        if (bins == b).any()
    )
    out = {
        "n": len(p),
        "mean_pred_pct": 100 * float(p.mean()),
        "mean_real_pct": 100 * float(y.mean()),
        "brier": float(np.mean((p - y) ** 2)),
        "ece_pct": 100 * float(ece / len(p)),
    }
    if normal:
        out["brier_normal_comparator"] = float(np.mean((np.asarray(normal) - y) ** 2))
    return out


def calibrate(rows: Sequence[dict[str, Any]], smap: ResidualMap, tmap: ResidualMap) -> dict[str, Any]:
    test = [r for r in rows if r["season"] == TEST_SEASON]
    band_of = {0: "0", 1: "1-2", 2: "1-2", 3: "3-4", 4: "3-4", 6: "6"}
    out: dict[str, Any] = {"test_season_year": TEST_SEASON, "n_games": len(test)}
    for market in ("spread", "total"):
        by_band: dict[str, tuple[list[float], list[float], list[float]]] = defaultdict(lambda: ([], [], []))
        by_d: dict[str, tuple[list[float], list[float], list[float]]] = defaultdict(lambda: ([], [], []))
        for r in test:
            line = r[market]
            if line is None or float(line) == int(line):
                continue
            mp = smap if market == "spread" else tmap
            arr = mp._arr(abs(line) if market == "spread" else line)
            for d in CAL_OFFSETS:
                if market == "spread":
                    h = line + d
                    pred = fair_home_cover(smap, line, h)
                    real = 1.0 if r["margin"] + h > 0 else 0.0
                    norm = _normal_p_greater(arr, line - h)
                else:
                    x = line + d
                    pred = fair_over(tmap, line, x)
                    real = 1.0 if r["points"] > x else 0.0
                    norm = _normal_p_greater(arr, x - line)
                for bucket in (by_band[band_of[abs(d)]], by_band["pooled"], by_d[str(abs(d))]):
                    bucket[0].append(pred)
                    bucket[1].append(real)
                    bucket[2].append(norm)
        out[market] = {
            "by_band": {k: _cal_block(*v) for k, v in sorted(by_band.items())},
            "by_abs_offset": {k: _cal_block(*v) for k, v in sorted(by_d.items(), key=lambda kv: int(kv[0]))},
        }
    preds, real = [], []
    for r in test:
        if r["spread"] is None:
            continue
        preds.append(fair_home_win(smap, r["spread"]))
        real.append(1.0 if r["margin"] > 0 else 0.0)
    out["moneyline"] = _cal_block(preds, real)
    return out


def runtime_paths(arg: str | None) -> tuple[Path, Path, Path, Path]:
    """(odds dir, ledgers.db, market_quotes.db, auto_buyer_ledger.jsonl); fail closed without a root."""
    root = arg or os.environ.get("MODEL_PREDICTION_RUNTIME_ROOT")
    if not root:
        print("FATAL: set MODEL_PREDICTION_RUNTIME_ROOT or pass --runtime-root", file=sys.stderr)
        raise SystemExit(2)
    os.environ["MODEL_PREDICTION_RUNTIME_ROOT"] = root
    from model_prediction.runtime_paths import RuntimePaths

    paths = RuntimePaths.resolve(require_external_runtime=True)
    return (
        paths.runtime_root / "odds" / "ncaab",
        paths.ledgers_db,
        paths.market_quotes_db,
        paths.runtime_root / "auto_buyer_ledger.jsonl",
    )


def parse_ts(text: str) -> datetime:
    return datetime.fromisoformat(str(text)).astimezone(UTC)


@dataclass
class Obs:
    t: datetime
    bid: float | None
    ask: float | None


@dataclass
class Contract:
    slug: str
    pm_event: str
    market: str
    line: float | None
    team: str | None
    start: datetime
    title: str
    obs: list[Obs] = field(default_factory=list)


def load_snapshots(odds_dir: Path) -> tuple[dict[str, Contract], dict[str, Any]]:
    contracts: dict[str, Contract] = {}
    counts: Counter[str] = Counter()
    for path in sorted(glob.glob(str(odds_dir / "*" / "polymarket_snapshots.jsonl"))):
        for r in _iter_jsonl(Path(path)):
            counts["rows"] += 1
            if r.get("provider") != "polymarket_us" or r.get("timestamp_valid") is not True:
                counts["drop_provider_or_timestamp"] += 1
                continue
            if r.get("market_state") != "MARKET_STATE_OPEN" or r.get("market_type") not in (
                "spread",
                "total",
                "moneyline",
            ):
                counts["drop_state_or_type"] += 1
                continue
            try:
                t, start = parse_ts(r["observed_at_utc"]), parse_ts(r["event_start_utc"])
            except (KeyError, TypeError, ValueError):
                counts["drop_bad_time"] += 1
                continue
            if t >= start:
                counts["drop_not_pre_start"] += 1
                continue
            slug = str(r["market_slug"])
            c = contracts.get(slug)
            if c is None:
                c = contracts[slug] = Contract(
                    slug,
                    str(r["event_id"]),
                    r["market_type"],
                    None if r.get("line") is None else float(r["line"]),
                    r.get("team"),
                    start,
                    str(r.get("event_title") or ""),
                )
            long = r.get("long") or {}
            c.obs.append(Obs(t, long.get("bid"), long.get("ask")))
            counts["pre_start_rows"] += 1
    for c in contracts.values():
        c.obs.sort(key=lambda o: o.t)
    counts["contracts"] = len(contracts)
    counts["events"] = len({c.pm_event for c in contracts.values()})
    return contracts, dict(counts)


def load_ext() -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    events: dict[str, dict[str, Any]] = {}
    for rec in _iter_jsonl(EXT_DIR / "scoreboard_2027_ext.jsonl"):
        if rec.get("http_status") == 200:
            for ev in rec["events"]:
                events[ev["event_id"]] = ev
    lines = {str(r["event_id"]): r for r in _iter_jsonl(EXT_DIR / "espn_lines_2027_ext.jsonl")}
    return list(events.values()), lines


@dataclass
class Match:
    espn_event: str
    home_id: str
    away_id: str
    ids: dict[str, str]  # snapshot spelling -> ESPN id
    neutral: bool = False


def match_events(
    contracts: dict[str, Contract], espn_events: list[dict[str, Any]], xwalk: TeamCrosswalk
) -> tuple[dict[str, Match], dict[str, int]]:
    by_pair: dict[frozenset[str], list[dict[str, Any]]] = defaultdict(list)
    for ev in espn_events:
        by_pair[frozenset((ev["home_team_id"], ev["away_team_id"]))].append(ev)
    reasons: Counter[str] = Counter()
    out: dict[str, Match] = {}
    seen: dict[str, Contract] = {}
    for c in contracts.values():
        seen.setdefault(c.pm_event, c)
    for pm_event, c in seen.items():
        names = [n.strip() for n in c.title.split(" vs. ")]
        if len(names) != 2:
            reasons["title_unparsed"] += 1
            continue
        ids = [xwalk.resolve([n]).espn_team_id for n in names]
        if None in ids or ids[0] == ids[1]:
            reasons["crosswalk_unresolved"] += 1
            continue
        cands = sorted(
            ((abs(parse_ts(ev["start_utc"]) - c.start), ev) for ev in by_pair.get(frozenset(ids), [])),  # type: ignore[arg-type]
            key=lambda pair: pair[0],
        )
        cands = [p for p in cands if p[0] <= MATCH_WINDOW]
        if not cands:
            reasons["no_espn_event_within_36h"] += 1
            continue
        if len(cands) > 1 and cands[0][0] == cands[1][0]:
            reasons["ambiguous_start"] += 1
            continue
        ev = cands[0][1]
        out[pm_event] = Match(
            ev["event_id"],
            ev["home_team_id"],
            ev["away_team_id"],
            dict(zip(names, ids, strict=True)),
            bool(ev.get("neutral")),
        )  # type: ignore[arg-type]
        reasons["matched"] += 1
    return out, dict(reasons)


def team_is_home(c: Contract, m: Match, xwalk: TeamCrosswalk) -> bool | None:
    if c.market == "total":
        return None
    team = c.team
    tid = m.ids.get(team) if team in m.ids else xwalk.resolve([team]).espn_team_id if team else None
    if tid == m.home_id:
        return True
    if tid == m.away_id:
        return False
    return None


def first_tight(obs: Sequence[Obs]) -> Obs | None:
    for o in obs:
        if o.bid is not None and o.ask is not None and 0.0 <= o.ask - o.bid <= MAX_WIDTH + 1e-12:
            return o
    return None


def last_mid(obs: Sequence[Obs]) -> float | None:
    for o in reversed(obs):
        if o.bid is not None and o.ask is not None:
            return (o.bid + o.ask) / 2.0
    return None


def eastern_date(t: datetime) -> str:
    return t.astimezone(EASTERN).date().isoformat()


# --------------------------------------------------------------------------- analysis
def espn_lines_for(rec: dict[str, Any] | None, start: datetime) -> dict[str, Any]:
    if rec is None or rec.get("no_line_reason") not in (None,):
        return {}
    sel = rec["selected"]
    final = parse_ts(rec["fetched_at_utc"]) - start >= CLOSE_FINAL_MIN
    return {
        "spread_open": sel["open_home_spread_line"],
        "spread_close": sel["home_spread_line"] if final else None,
        "total_open": sel["open_total_line"],
        "total_close": sel["total_line"] if final else None,
        "close_final": final,
        "ml_close_fair_home_decimal": rec.get("decimal_probs", {})
        .get("summary", {})
        .get("median_ml_close_fair_home"),
        "ml_open_fair_home_decimal": rec.get("decimal_probs", {})
        .get("summary", {})
        .get("median_ml_open_fair_home"),
    }


def build_universe(
    contracts: dict[str, Contract],
    matches: dict[str, Match],
    ext_lines: dict[str, dict[str, Any]],
    espn_by_id: dict[str, dict[str, Any]],
    xwalk: TeamCrosswalk,
    smap: ResidualMap,
    tmap: ResidualMap,
) -> tuple[list[dict[str, Any]], Counter[str]]:
    sides: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    for c in contracts.values():
        m = matches.get(c.pm_event)
        if m is None:
            counts["event_unmatched"] += 1
            continue
        home = team_is_home(c, m, xwalk)
        if c.market != "total" and home is None:
            counts["team_unresolved"] += 1
            continue
        first = first_tight(c.obs)
        if first is None:
            counts["no_tight_quote"] += 1
            continue
        espn = espn_lines_for(ext_lines.get(m.espn_event), c.start)
        key = "spread" if c.market in ("spread", "moneyline") else "total"
        open_line, close_line = espn.get(f"{key}_open"), espn.get(f"{key}_close")
        if open_line is None:
            counts["no_espn_open"] += 1
            continue
        if c.market != "moneyline":
            assert c.line is not None
            h = c.line if c.market == "total" else home_oriented_spread(c.line, bool(home), 0, 0)[0]
            offset = abs(h - open_line)
            if offset > NEAR_LINE_POINTS + 1e-9:
                counts["not_near_line"] += 1
                continue
        else:
            offset = None
        ev = espn_by_id.get(m.espn_event, {})
        confs = {ev.get("home_conference_id"), ev.get("away_conference_id")}
        tier_hits = sum(
            1 for x in (ev.get("home_conference_id"), ev.get("away_conference_id")) if _int(x) in HIGH_MAJOR
        )
        tier = "high-major" if tier_hits == 2 else "low-major" if tier_hits == 0 else "mixed"
        del confs
        assert first.bid is not None and first.ask is not None
        counts[f"near_line_{c.market}"] += 1
        for side in contract_sides(c.market, c.line, home, first.bid, first.ask):
            if not 0.0 < side.ask < 1.0:
                continue
            open_fair = side_fair(c.market, side.selection, side.line, open_line, smap, tmap)
            close_fair = (
                None
                if close_line is None
                else side_fair(c.market, side.selection, side.line, close_line, smap, tmap)
            )
            sides.append(
                {
                    "slug": c.slug,
                    "espn_event": m.espn_event,
                    "pm_event": c.pm_event,
                    "market": c.market,
                    "selection": side.selection,
                    "line": side.line,
                    "ask": side.ask,
                    "bid": side.bid,
                    "width": first.ask - first.bid,
                    "t_first": first.t,
                    "start": c.start,
                    "date": eastern_date(c.start),
                    "open_fair": open_fair,
                    "close_fair": close_fair,
                    "gap_cents": 100.0 * (open_fair - all_in(side.ask)),
                    "clv_cents": None if close_fair is None else clv_cents(close_fair, side.ask),
                    "offset": offset,
                    "whole_line": side.line is not None and float(side.line) == int(side.line),
                    "tier": tier,
                    "close_final": espn.get("close_final"),
                }
            )
    return sides, counts


def _int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def select_trades(sides: Sequence[dict[str, Any]], market: str, t_cents: float) -> list[dict[str, Any]]:
    best: dict[str, dict[str, Any]] = {}
    for s in sides:
        if s["market"] != market or s["clv_cents"] is None:
            continue
        if not all_in(s["ask"]) < s["open_fair"] - t_cents / 100.0:
            continue
        cur = best.get(s["espn_event"])
        if cur is None or (s["gap_cents"], -s["ask"], s["slug"]) > (
            cur["gap_cents"],
            -cur["ask"],
            cur["slug"],
        ):
            best[s["espn_event"]] = s
    return list(best.values())


def segment(trades: Sequence[dict[str, Any]], key: str) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for tr in trades:
        value = tr[key]
        if key == "width":
            value = "<=2c" if value <= TIGHT_WIDTH + 1e-12 else ">2c"
        groups[str(value)].append(tr)
    return {
        k: {"n": len(v), "mean_clv_cents": float(np.mean([t["clv_cents"] for t in v]))}
        for k, v in sorted(groups.items())
    }


def gap_test(sides: Sequence[dict[str, Any]]) -> dict[str, Any]:
    rules: dict[str, Any] = {}
    verdicts: dict[str, Any] = {}
    for market in ("spread", "total", "moneyline"):
        per = {}
        for t in THRESHOLDS_CENTS:
            trades = select_trades(sides, market, t)
            stats = summarise_clv([tr["clv_cents"] for tr in trades], [tr["date"] for tr in trades])
            mean_price = float(np.mean([tr["ask"] for tr in trades])) if trades else 0.5
            stats.update(
                {
                    "rule": f"{market} t={t}c",
                    "mean_ask_pct": 100 * mean_price if trades else None,
                    "mean_gap_cents": float(np.mean([tr["gap_cents"] for tr in trades])) if trades else None,
                    "realised_roi": ROI_NOT_RUN,
                    "mde_hit_rate_points": mde_points(len(trades), mean_price),
                    "verdict": rule_verdict(stats),
                    "segments": {
                        "tier": segment(trades, "tier") if trades else {},
                        "width": segment(trades, "width") if trades else {},
                        "abs_offset_points": segment(trades, "offset")
                        if trades and market != "moneyline"
                        else {},
                    },
                    "whole_number_line_trades": sum(1 for tr in trades if tr["whole_line"]),
                }
            )
            per[f"t{t}"] = stats
        order = {"INSUFFICIENT-N (NO-GO)": 0, "NO-GO": 0, "PROMISING-UNDERPOWERED": 1}
        best = max(per.values(), key=lambda s: order[s["verdict"]])
        verdict = best["verdict"] if order[best["verdict"]] else "NO-GO"
        if all((s["mean_clv_cents"] is None or s["mean_clv_cents"] <= 0) for s in per.values()):
            reason = "CLV point estimate net of fee at or below 0 for every rule"
        elif verdict == "NO-GO":
            reason = "no rule has n >= 100 with a Bonferroni CLV lower bound above 0"
        else:
            reason = (
                "CLV lower bound above 0; realised ROI not run (operator rule); open-line timing UNVERIFIED"
            )
        rules[market] = per
        verdicts[market] = {
            "verdict": verdict,
            "reason": reason,
            "rules": {k: v["verdict"] for k, v in per.items()},
        }
    return {"rules": rules, "verdicts": verdicts}


def orientation_check(
    contracts: dict[str, Contract],
    matches: dict[str, Match],
    ext_lines: dict[str, dict[str, Any]],
    xwalk: TeamCrosswalk,
) -> dict[str, Any]:
    nearest: dict[str, tuple[float, float]] = {}
    ml_diffs: list[float] = []
    for c in contracts.values():
        m = matches.get(c.pm_event)
        if m is None or c.market == "total":
            continue
        home = team_is_home(c, m, xwalk)
        first = first_tight(c.obs)
        if home is None or first is None:
            continue
        assert first.bid is not None and first.ask is not None
        if c.market == "spread":
            assert c.line is not None
            h, bid, ask = home_oriented_spread(c.line, home, first.bid, first.ask)
            dist = abs((bid + ask) / 2 - 0.5)
            if c.pm_event not in nearest or dist < nearest[c.pm_event][0]:
                nearest[c.pm_event] = (dist, h)
        else:
            rec = ext_lines.get(m.espn_event) or {}
            p_home = (rec.get("decimal_probs") or {}).get("summary", {}).get("median_ml_open_fair_home")
            if p_home is not None:
                mid = (first.bid + first.ask) / 2
                ml_diffs.append(mid - (p_home if home else 1 - p_home))
    agree = total = 0
    for pm_event, (_, h) in nearest.items():
        rec = ext_lines.get(matches[pm_event].espn_event) or {}
        open_line = (rec.get("selected") or {}).get("open_home_spread_line")
        if open_line is None or abs(open_line) < 3:
            continue
        total += 1
        agree += (h < 0) == (open_line < 0)
    diffs = np.asarray(ml_diffs) if ml_diffs else np.asarray([0.0])
    return {
        "spread_sign_agreement": {
            "events": total,
            "agree": agree,
            "rate_pct": 100 * agree / total if total else None,
        },
        "moneyline_mid_vs_espn_devig": {
            "n": len(ml_diffs),
            "mean_abs_diff_pct": 100 * float(np.mean(np.abs(diffs))),
            "share_abs_diff_over_25pct": float(np.mean(np.abs(diffs) > 0.25)) if ml_diffs else None,
        },
    }


# --------------------------------------------------------------------------- first-sighting keys (no outcomes)
def load_key_rows(ledgers_db: Path) -> list[dict[str, Any]]:
    """Named columns only: no result, score, settled status, pnl or grade is read."""
    models = [m for m, _, _ in SCOPES]
    conn = _connect_ro(ledgers_db)
    try:
        fetched = conn.execute(
            "SELECT pick_id, model_id, market_type, selection, line, edge, market_probability, created_at_utc, "
            "event_id, coalesce(json_extract(decision_payload_json, '$.market_quote_provenance'), ''), "
            "json_extract(decision_payload_json, '$.market_quote_observed_at_utc'), "
            "json_extract(decision_payload_json, '$.home_team'), "
            "json_extract(decision_payload_json, '$.away_team'), "
            "CASE WHEN status = 'archived' THEN 1 ELSE 0 END "
            "FROM ledger_records WHERE ledger_tier = 'flat' AND sport = 'ncaab' "
            f"AND model_id IN ({', '.join('?' for _ in models)})",
            models,
        ).fetchall()
    finally:
        conn.close()
    cols = (
        "pick_id",
        "model_id",
        "market_type",
        "selection",
        "line",
        "edge",
        "ask",
        "created_at_utc",
        "event_id",
        "provenance",
        "quote_observed_at_utc",
        "home_team",
        "away_team",
        "archived",
    )
    return [dict(zip(cols, rec, strict=True)) for rec in fetched]


def first_sighting_keys(rows: Sequence[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    scope = {m: (mk, since) for m, mk, since in SCOPES}
    archived = {str(r["event_id"]) for r in rows if r["archived"]}
    grouped: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        model, market = str(r["model_id"]), str(r["market_type"] or "").lower()
        mk, since = scope[model]
        if market != mk or not r["event_id"] or (since and parse_ts(r["created_at_utc"]) < parse_ts(since)):
            continue
        grouped[(model, str(r["event_id"]), market, str(r["selection"]).lower())].append(r)
    out: dict[str, list[dict[str, Any]]] = {m: [] for m in scope}
    for (model, event, _, _), key_rows in grouped.items():
        if event in archived:
            continue
        bbo = sorted(
            (r for r in key_rows if r["provenance"] == BBO_PROVENANCE),
            key=lambda r: (parse_ts(r["created_at_utc"]), str(r["pick_id"])),
        )
        if bbo:
            out[model].append(bbo[0])
    return out


def key_analysis(
    keys: dict[str, list[dict[str, Any]]],
    contracts: dict[str, Contract],
    matches: dict[str, Match],
    ext_lines: dict[str, dict[str, Any]],
    xwalk: TeamCrosswalk,
    smap: ResidualMap,
    tmap: ResidualMap,
    reorient_reversed: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Pinned pass: a key whose ledger home_team is not the ESPN home is excluded. With
    ``reorient_reversed`` (descriptive, post-hoc) a key whose ledger home and away are exactly ESPN's away and
    home (every such case seen is a neutral-site game) is re-oriented by team identity instead."""
    by_event: dict[str, list[Contract]] = defaultdict(list)
    for c in contracts.values():
        by_event[c.pm_event].append(c)
    summary: dict[str, Any] = {}
    fills: list[dict[str, Any]] = []
    flip = {"home": "away", "away": "home"}
    for model, rows in keys.items():
        cnt: Counter[str] = Counter()
        gaps, clvs, clv_days = [], [], []
        for k in rows:
            cnt["keys"] += 1
            m = matches.get(str(k["event_id"]))
            if m is None:
                cnt["no_espn_match"] += 1
                continue
            cnt["matched_espn_event"] += 1
            sel = str(k["selection"]).lower()
            if xwalk.resolve([str(k["home_team"] or "")]).espn_team_id != m.home_id:
                reversed_pair = (
                    xwalk.resolve([str(k["home_team"] or "")]).espn_team_id == m.away_id
                    and xwalk.resolve([str(k["away_team"] or "")]).espn_team_id == m.home_id
                )
                cnt["ledger_home_away_reversed" if reversed_pair else "ledger_home_mismatch"] += 1
                cnt["ledger_home_away_reversed_neutral_site"] += reversed_pair and m.neutral
                if not (reorient_reversed and reversed_pair):
                    continue
                sel = flip.get(sel, sel)
                cnt["reoriented_by_team_identity"] += 1
            market = str(k["market_type"]).lower()
            start = next((c.start for c in by_event[str(k["event_id"])]), None)
            espn = espn_lines_for(ext_lines.get(m.espn_event), start) if start else {}
            key = "spread" if market in ("spread", "moneyline") else "total"
            if espn.get(f"{key}_close") is not None:
                cnt["with_espn_close_line"] += 1
            if espn.get(f"{key}_open") is None:
                continue
            cnt["with_espn_open_line"] += 1
            line = None if k["line"] is None else float(k["line"])
            open_fair = side_fair(market, sel, line, espn[f"{key}_open"], smap, tmap)
            ask = float(k["ask"])
            gaps.append(100.0 * (open_fair - all_in(ask)))
            if espn.get(f"{key}_close") is not None:
                close_fair = side_fair(market, sel, line, espn[f"{key}_close"], smap, tmap)
                clvs.append(clv_cents(close_fair, ask))
                clv_days.append(eastern_date(start))  # type: ignore[arg-type]
            fill = key_fill(k, by_event[str(k["event_id"])], m, xwalk, market, sel, line)
            if fill is not None:
                fill["model"] = model
                fills.append(fill)
        summary[model] = {
            "counts": dict(cnt),
            "gap_vs_open_fair_cents": quantiles(gaps),
            "clv_vs_close_fair": summarise_clv(clvs, clv_days),
        }
    return summary, fills


def key_fill(
    k: dict[str, Any],
    event_contracts: list[Contract],
    m: Match,
    xwalk: TeamCrosswalk,
    market: str,
    sel: str,
    line: float | None,
) -> dict[str, Any] | None:
    quote_t = k.get("quote_observed_at_utc")
    if not quote_t:
        return None
    t0 = parse_ts(quote_t) - timedelta(seconds=1)
    for c in event_contracts:
        if c.market != market:
            continue
        home = team_is_home(c, m, xwalk)
        idx = bisect_left([o.t for o in c.obs], t0)
        valid = [o for o in c.obs[idx:] if o.bid is not None and o.ask is not None]
        if not valid:
            continue
        o = valid[0]
        assert o.bid is not None and o.ask is not None
        try:
            pair = contract_sides(market, c.line, home, o.bid, o.ask)
        except ValueError:
            continue
        for pos, side in enumerate(pair):
            if side.selection != sel or (
                line is not None and (side.line is None or abs(side.line - line) > 1e-9)
            ):
                continue
            later = []
            for later_obs in valid[1:]:
                assert later_obs.bid is not None and later_obs.ask is not None
                later.append(contract_sides(market, c.line, home, later_obs.bid, later_obs.ask)[pos].ask)
            mids = [contract_sides(market, c.line, home, v.bid, v.ask)[pos].mid for v in valid]  # type: ignore[arg-type]
            return fill_record(side, later, mids[-1], c.slug, len(valid))
    return None


def fill_record(
    side: Side, later_asks: list[float], final_mid: float, slug: str, n_obs: int
) -> dict[str, Any]:
    filled = resting_fill(side.bid, later_asks)
    return {
        "slug": slug,
        "market": side.market,
        "n_obs": n_obs,
        "filled": filled,
        "fill_clv_cents": 100.0 * (final_mid - side.bid) if filled else None,
        "taker_clv_cents": 100.0 * (final_mid - all_in(side.ask)),
    }


def universe_fills(
    contracts: dict[str, Contract],
    sides: Sequence[dict[str, Any]],
    matches: dict[str, Match],
    xwalk: TeamCrosswalk,
) -> list[dict[str, Any]]:
    out = []
    for s in sides:
        c = contracts[s["slug"]]
        home = team_is_home(c, matches[c.pm_event], xwalk)
        valid = [o for o in c.obs if o.bid is not None and o.ask is not None and o.t >= s["t_first"]]
        pos = (
            0
            if contract_sides(c.market, c.line, home, valid[0].bid, valid[0].ask)[0].selection
            == s["selection"]
            else 1
        )  # type: ignore[arg-type]
        sides_seq = [contract_sides(c.market, c.line, home, o.bid, o.ask)[pos] for o in valid]  # type: ignore[arg-type]
        out.append(
            fill_record(sides_seq[0], [x.ask for x in sides_seq[1:]], sides_seq[-1].mid, c.slug, len(valid))
        )
    return out


def fill_summary(fills: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not fills:
        return {"n": 0}
    filled = [f for f in fills if f["filled"]]
    return {
        "n": len(fills),
        "filled": len(filled),
        "fill_rate_pct": 100 * len(filled) / len(fills),
        "mean_fill_clv_cents_vs_last_mid": float(np.mean([f["fill_clv_cents"] for f in filled]))
        if filled
        else None,
        "mean_taker_clv_cents_vs_last_mid_all": float(np.mean([f["taker_clv_cents"] for f in fills])),
        "mean_taker_clv_cents_vs_last_mid_same_filled_keys": float(
            np.mean([f["taker_clv_cents"] for f in filled])
        )
        if filled
        else None,
        "median_observations_per_contract": float(np.median([f["n_obs"] for f in fills])),
    }


# --------------------------------------------------------------------------- appendix
def cadence(contracts: dict[str, Contract], market_quotes_db: Path) -> dict[str, Any]:
    gaps: list[float] = []
    per_contract: list[float] = []
    for c in contracts.values():
        ts = [o.t for o in c.obs]
        g = [(b - a).total_seconds() / 60 for a, b in pairwise(ts) if b > a]
        if g:
            gaps.extend(g)
            per_contract.append(statistics.median(g))
    snap = {
        "contracts": len(per_contract),
        "median_gap_min_pooled": statistics.median(gaps) if gaps else None,
        "median_of_contract_median_gap_min": statistics.median(per_contract) if per_contract else None,
        "p90_gap_min": float(np.percentile(gaps, 90)) if gaps else None,
    }
    mq: dict[str, Any] = {"available": False}
    if market_quotes_db.is_file():
        conn = sqlite3.connect(f"{market_quotes_db.resolve().as_uri()}?mode=ro", uri=True, timeout=10.0)
        try:
            rows = conn.execute(
                "SELECT event_id, market_type, selection, coalesce(line, ''), observed_at_utc FROM market_quotes "
                "WHERE sport = 'ncaab' AND source = 'polymarket_us' AND observed_at_utc >= '2026-11-15' "
                "AND observed_at_utc < '2026-11-19' ORDER BY event_id, market_type, selection, line, observed_at_utc"
            ).fetchall()
        finally:
            conn.close()
        series: dict[tuple[Any, ...], list[datetime]] = defaultdict(list)
        for ev, mt, sel, ln, ts in rows:
            series[(ev, mt, sel, ln)].append(parse_ts(ts))
        mg: list[float] = []
        mper: list[float] = []
        for ts_list in series.values():
            ts_list.sort()
            g = [(b - a).total_seconds() / 60 for a, b in pairwise(ts_list) if b > a]
            if g:
                mg.extend(g)
                mper.append(statistics.median(g))
        mq = {
            "available": True,
            "rows": len(rows),
            "series": len(series),
            "median_gap_min_pooled": statistics.median(mg) if mg else None,
            "median_of_series_median_gap_min": statistics.median(mper) if mper else None,
            "note": "market_quotes rows carry no event start, so these gaps include post-start rows if any",
        }
    worst = max(v for v in (snap["median_gap_min_pooled"], mq.get("median_gap_min_pooled")) if v is not None)
    verdict = "UNRESOLVABLE AT THIS CADENCE" if worst > CADENCE_LIMIT_MIN else "RESOLVABLE"
    return {
        "snapshots": snap,
        "market_quotes_dense_days": mq,
        "verdict": verdict,
        "limit_min": CADENCE_LIMIT_MIN,
    }


def _ladder(
    cnt: Counter[str], name: str, ladder: list[tuple[float, float, float]], found: set[tuple[Any, ...]]
) -> None:
    """One instant's ladder of (key, bid, ask) whose event probability rises with key: the higher key
    dominates. Counts mid violations (all quotes, and both legs at most 5c wide), crossed books (dominated
    bid above dominating ask, before fees) and executable arbitrage (after both taker fees)."""
    if len(ladder) < 2:
        return
    ladder = sorted(ladder)
    cnt[f"{name}_instants"] += 1
    flags = Counter()
    for i in range(len(ladder)):
        for j in range(i + 1, len(ladder)):
            (k1, b1, a1), (k2, b2, a2) = ladder[i], ladder[j]
            if k2 <= k1:
                continue
            gap = (b1 + a1) / 2 - (b2 + a2) / 2
            tight = a1 - b1 <= MAX_WIDTH + 1e-12 and a2 - b2 <= MAX_WIDTH + 1e-12
            flags["mid"] |= gap > 1e-9
            flags["mid_over_2c"] |= gap > 0.02
            if tight:
                flags["tight_pair"] = True
                flags["tight_mid"] |= gap > 1e-9
                flags["tight_mid_over_2c"] |= gap > 0.02
            flags["crossed"] |= b1 > a2 + 1e-9
            if is_arbitrage(a2, 1.0 - b1):  # buy the dominating leg, buy NOT the dominated leg
                found.add((name, k1, k2))
    cnt[f"{name}_monotonicity_violation_instants"] += flags["mid"]
    cnt[f"{name}_violation_over_2c_instants"] += flags["mid_over_2c"]
    cnt[f"{name}_instants_with_tight_pair"] += flags["tight_pair"]
    cnt[f"{name}_tight_violation_instants"] += flags["tight_mid"]
    cnt[f"{name}_tight_violation_over_2c_instants"] += flags["tight_mid_over_2c"]
    cnt[f"{name}_crossed_before_fees_instants"] += flags["crossed"]


def coherence(
    contracts: dict[str, Contract], matches: dict[str, Match], xwalk: TeamCrosswalk
) -> dict[str, Any]:
    instants: dict[tuple[str, datetime], list[tuple[Contract, Obs]]] = defaultdict(list)
    for c in contracts.values():
        if c.pm_event not in matches:
            continue
        for o in c.obs:
            if o.bid is not None and o.ask is not None:
                instants[(c.pm_event, o.t)].append((c, o))
    cnt: Counter[str] = Counter()
    arbs_by_event: dict[str, dict[datetime, set[tuple[Any, ...]]]] = defaultdict(dict)
    for (pm_event, t), items in instants.items():
        m = matches[pm_event]
        spread, total, ml_home = [], [], None
        for c, o in items:
            assert o.bid is not None and o.ask is not None
            if c.market == "total":
                assert c.line is not None
                total.append((c.line, o.bid, o.ask))
                continue
            home = team_is_home(c, m, xwalk)
            if home is None:
                continue
            if c.market == "spread":
                assert c.line is not None
                spread.append(home_oriented_spread(c.line, home, o.bid, o.ask))
            else:
                ml_home = (o.bid, o.ask) if home else (1.0 - o.ask, 1.0 - o.bid)
        found: set[tuple[Any, ...]] = set()
        cnt["instants"] += 1
        spread.sort()
        total.sort()
        # P(home covers h) rises with h; P(over x) falls with x, so totals are keyed on -x.
        _ladder(cnt, "spread", spread, found)
        _ladder(cnt, "total", [(-x, b, a) for x, b, a in total], found)
        if ml_home is not None:
            by_h = {round(h, 2): (b, a) for h, b, a in spread}
            lo, hi = by_h.get(-1.5), by_h.get(1.5)
            if lo or hi:
                cnt["ml_with_pm1p5_instants"] += 1
                mid = sum(ml_home) / 2
                if (lo and mid < sum(lo) / 2 - 1e-9) or (hi and mid > sum(hi) / 2 + 1e-9):
                    cnt["ml_outside_spread_bounds_instants"] += 1
                if lo and is_arbitrage(ml_home[1], 1.0 - lo[0]):
                    found.add(("ml_vs_minus1.5",))
                if hi and is_arbitrage(hi[1], 1.0 - ml_home[0]):
                    found.add(("ml_vs_plus1.5",))
        if found:
            cnt["arbitrage_instants"] += 1
            cnt["arbitrage_pairs"] += len(found)
            for f in found:
                cnt[f"arbitrage_pairs_{f[0]}"] += 1
        arbs_by_event[pm_event][t] = found
    persist = total_arbs = 0
    for times in arbs_by_event.values():
        ordered = sorted(times)
        for a, b in pairwise(ordered):
            for pair in times[a]:
                total_arbs += 1
                persist += pair in times[b]
    out: dict[str, Any] = dict(cnt)
    out["arbitrage_pairs_with_next_instant"] = total_arbs
    out["arbitrage_persisting_next_instant"] = persist
    out["arbitrage_persistence_pct"] = 100 * persist / total_arbs if total_arbs else None
    return out


FEE_FIELDS = (
    "sport",
    "model_id",
    "market_type",
    "executed_at_utc",
    "event_start_utc",
    "fallback_order_id",
    "fallback_resting_shares",
    "fallback_reconciled",
    "fallback_filled_shares",
    "fallback_filled_cost_usd",
    "fallback_is_topup_ioc",
    "primary_filled_shares",
    "primary_filled_cost_usd",
    "shares",
    "cost_usd",
    "entry_price",
    "fee_usd",
    "primary_fee_usd",
    "fee_source",
    "order_state",
    "fill_known",
)


def maker_premise(ledger_path: Path) -> dict[str, Any]:
    """Only fee and fill fields are kept; no status, pnl or result is read."""
    rows = []
    if ledger_path.is_file():
        for raw in _iter_jsonl(ledger_path):
            r = {k: raw.get(k) for k in FEE_FIELDS}
            del raw
            if str(r.get("sport") or "").lower() == "ncaab":
                rows.append(r)
    fallback = [r for r in rows if r.get("fallback_order_id") or (r.get("fallback_resting_shares") or 0) > 0]
    filled_maker = [
        r
        for r in fallback
        if (r.get("fallback_filled_shares") or 0) > 0
        and r.get("fallback_is_topup_ioc") is not True
        and r.get("fee_source") == "exchange_position_cost"
    ]
    status = (
        "CONFIRMED"
        if filled_maker
        and all(
            abs(float(r.get("fee_usd") or 0) - float(r.get("primary_fee_usd") or 0)) < 1e-6
            for r in filled_maker
        )
        else "UNVERIFIED"
    )
    return {
        "code_comment": "auto_buyer_ledger.py: 'A post-only resting remainder is a maker fill and is not charged here'",
        "ncaab_rows": len(rows),
        "fallback_rows": len(fallback),
        "fallback_rows_detail": [
            {
                k: r.get(k)
                for k in (
                    "fallback_resting_shares",
                    "fallback_filled_shares",
                    "fee_usd",
                    "primary_fee_usd",
                    "fee_source",
                    "fallback_reconciled",
                    "order_state",
                )
            }
            for r in fallback
        ],
        "filled_resting_with_exchange_cost": len(filled_maker),
        "status": status,
    }


def probe_rules() -> int:
    import httpx

    try:
        response = httpx.get(
            PROBE_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=30.0, follow_redirects=True
        )
        text = response.text
        status = response.status_code
    except httpx.HTTPError as exc:
        text, status = f"error: {type(exc).__name__}", None
    lowered = text.lower()
    keywords = {
        k: lowered.count(k)
        for k in ("overtime", "postpone", "void", "cancel", "taker", "maker", "fee", "rebate")
    }
    snippets = []
    for k in ("maker", "taker", "overtime", "postpone"):
        i = lowered.find(k)
        if i >= 0:
            snippets.append(" ".join(text[max(0, i - 200) : i + 300].split()))
    EXT_DIR.mkdir(parents=True, exist_ok=True)
    RULES_PROBE.write_text(
        json.dumps(
            {
                "url": PROBE_URL,
                "status": status,
                "fetched_at_utc": datetime.now(UTC).isoformat(),
                "chars": len(text),
                "keyword_counts": keywords,
                "snippets": snippets,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"status": status, "chars": len(text), "keyword_counts": keywords}))
    return 0


# --------------------------------------------------------------------------- run + card
def _pct(value: float | None, digits: int = 1) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}%"


def _c(value: float | None, digits: int = 2) -> str:
    return "n/a" if value is None else f"{value:+.{digits}f}c"


def _num(value: float | None, fmt: str, suffix: str = "") -> str:
    return "n/a" if value is None else format(value, fmt) + suffix


def run(args: argparse.Namespace) -> int:
    digest = verify_pin()
    odds_dir, ledgers_db, market_quotes_db, ab_ledger = runtime_paths(args.runtime_root)
    hist = load_historical()
    smap, tmap = fit_maps(hist, FIT_SEASONS)
    smap_s, tmap_s = fit_maps(hist, MAIN_ONLY_SEASONS)
    calibration = calibrate(hist, smap, tmap)
    calibration_sens = calibrate(hist, smap_s, tmap_s)
    hist_counts = Counter(r["season"] for r in hist)
    del hist

    xwalk = TeamCrosswalk(load_espn_teams(TEAMS_JSON))
    contracts, snap_counts = load_snapshots(odds_dir)
    espn_events, ext_lines = load_ext()
    espn_by_id = {e["event_id"]: e for e in espn_events}
    matches, match_reasons = match_events(contracts, espn_events, xwalk)
    sides, universe_counts = build_universe(contracts, matches, ext_lines, espn_by_id, xwalk, smap, tmap)
    sides_s, _ = build_universe(contracts, matches, ext_lines, espn_by_id, xwalk, smap_s, tmap_s)
    gap = gap_test(sides)
    gap_s = gap_test(sides_s)
    orient = orientation_check(contracts, matches, ext_lines, xwalk)

    keys = first_sighting_keys(load_key_rows(ledgers_db))
    key_summary, key_fills = key_analysis(keys, contracts, matches, ext_lines, xwalk, smap, tmap)
    key_summary_re, key_fills_re = key_analysis(
        keys, contracts, matches, ext_lines, xwalk, smap, tmap, reorient_reversed=True
    )
    trades_t0 = [s for m in ("spread", "total", "moneyline") for s in select_trades(sides, m, 0)]
    execution = {
        "maker_premise": maker_premise(ab_ledger),
        "cadence": cadence(contracts, market_quotes_db),
        "resting_bid_first_sighting_keys": fill_summary(key_fills),
        "resting_bid_first_sighting_keys_by_model": {
            m: fill_summary([f for f in key_fills if f["model"] == m]) for m in keys
        },
        "resting_bid_near_line_t0_trades": fill_summary(universe_fills(contracts, trades_t0, matches, xwalk)),
    }
    coh = coherence(contracts, matches, xwalk)
    probe = json.loads(RULES_PROBE.read_text(encoding="utf-8")) if RULES_PROBE.is_file() else None

    gap_dist = {}
    for m in ("spread", "total", "moneyline"):
        ms = [s for s in sides if s["market"] == m]
        gap_dist[m] = {
            "gap_vs_open_fair_cents": quantiles([s["gap_cents"] for s in ms]),
            "clv_vs_close_fair_cents": quantiles([s["clv_cents"] for s in ms if s["clv_cents"] is not None]),
            "whole_number_line_sides": sum(1 for s in ms if s["whole_line"]),
        }
    ext_counts: Counter[str] = Counter()
    for rec in ext_lines.values():
        sel = rec["selected"]
        ext_counts["records"] += 1
        ext_counts["spread_close"] += sel["home_spread_line"] is not None
        ext_counts["total_close"] += sel["total_line"] is not None
        ext_counts["spread_open"] += sel["open_home_spread_line"] is not None
        ext_counts["total_open"] += sel["open_total_line"] is not None
    sens = {
        m: {
            k: {"n": r["n"], "mean_clv_cents": r["mean_clv_cents"], "verdict": r["verdict"]}
            for k, r in v.items()
        }
        for m, v in gap_s["rules"].items()
    }
    matched_keys = {
        m: {
            k: v["counts"].get(k, 0)
            for k in ("keys", "matched_espn_event", "with_espn_close_line", "with_espn_open_line")
        }
        for m, v in key_summary.items()
    }
    card = {
        "rule_sha256": digest,
        "rule_id": "ncaab-pm-gap-rule-1",
        "generated_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "outcome_join_2027": "no",
        "operator_rule": ROI_NOT_RUN,
        "verdicts": gap["verdicts"],
        "rules": gap["rules"],
        "matched_first_sighting_keys": matched_keys,
        "first_sighting_keys_detail": key_summary,
        "first_sighting_keys_reoriented_descriptive": {
            "note": "post-hoc, descriptive: neutral-site keys whose ledger home/away are ESPN away/home, re-oriented by team identity",
            "detail": key_summary_re,
            "resting_bid": fill_summary(key_fills_re),
        },
        "fair_map_calibration": {
            "primary": calibration,
            "sensitivity_main_archive_2023_2025": calibration_sens,
            "fit_rows_by_season": dict(sorted(hist_counts.items())),
            "spread_bucket_n": smap.counts(),
            "total_bucket_n": tmap.counts(),
        },
        "gap_distribution": gap_dist,
        "sensitivity_gap_test": sens,
        "universe": {
            "snapshots": snap_counts,
            "event_matching": match_reasons,
            "contract_filter": dict(universe_counts),
            "espn_ext": dict(ext_counts),
            "orientation_check": orient,
        },
        "execution": execution,
        "coherence": coh,
        "rules_probe": probe,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "pm_gap_card.json").write_text(
        json.dumps(card, indent=2, sort_keys=True, default=str), encoding="utf-8"
    )
    (OUT_DIR / "pm_gap_card.md").write_text(render(card), encoding="utf-8")
    print(json.dumps({"verdicts": card["verdicts"], "matched_first_sighting_keys": matched_keys}, indent=2))
    return 0


def _render_rules(card: dict[str, Any], a: Any) -> None:
    a("| Market | Verdict | t=0c rule | t=2c rule | Reason |")
    a("|---|---|---|---|---|")
    for m, v in card["verdicts"].items():
        a(f"| {m} | **{v['verdict']}** | {v['rules']['t0']} | {v['rules']['t2']} | {v['reason']} |")
    a("")
    a(
        "| Rule | Trades | Days | Mean ask | Mean gap vs open-fair | Mean CLV vs close-fair | Bonferroni LB "
        "| Plain 95% CI | p (one-sided) | MDE hit-rate | Realised ROI |"
    )
    a("|---|---|---|---|---|---|---|---|---|---|---|")
    for per in card["rules"].values():
        for r in per.values():
            ci = r.get("ci95_cents")
            ci_txt = "n/a" if not ci else f"{ci[0]:+.2f}c to {ci[1]:+.2f}c"
            a(
                f"| {r['rule']} | {r['n']} | {r['days']} | {_pct(r['mean_ask_pct'])} | {_c(r['mean_gap_cents'])} "
                f"| {_c(r['mean_clv_cents'])} | {_c(r.get('lb_bonferroni_cents'))} | {ci_txt} "
                f"| {_num(r.get('p_one_sided'), '.3f')} | {_num(r['mde_hit_rate_points'], '.1f', ' pts')} "
                f"| {r['realised_roi']} |"
            )
    a("")
    a("### Descriptive segments (t=0c trades; no verdict)")
    a("")
    for m, per in card["rules"].items():
        parts = []
        for name, groups in per["t0"]["segments"].items():
            if groups:
                body = ", ".join(f"{k} n={g['n']} {_c(g['mean_clv_cents'])}" for k, g in groups.items())
                parts.append(f"{name}: {body}")
        a(f"- {m}: " + ("; ".join(parts) if parts else "no trades"))
    a("")
    a("### Shared-error check (CLV by offset vs 2026 calibration error at the same offset)")
    a("")
    a(
        "| Market | abs offset (pts) | t=0 trades | Mean CLV | 2026 calibration n at this abs offset | 2026 ECE |"
    )
    a("|---|---|---|---|---|---|")
    for m in ("spread", "total"):
        seg = card["rules"][m]["t0"]["segments"].get("abs_offset_points", {})
        cal = card["fair_map_calibration"]["primary"][m]["by_abs_offset"]
        for k, g in seg.items():
            cb = cal.get(str(round(float(k))), {})
            a(
                f"| {m} | {k} | {g['n']} | {_c(g['mean_clv_cents'])} | {cb.get('n', 0)} "
                f"| {_pct(cb.get('ece_pct'), 2)} |"
            )
    a("")
    a(
        "Selecting sides on fair minus ask also selects on fair-map error, and open-fair and close-fair share the "
        "map. Positive CLV that sits only on off-line rungs whose calibration error is of similar size is not "
        "evidence of a price gap. The calibration pools +d and -d rungs, so its mean error nets out by symmetry; "
        "the ECE is the comparable size. CLV is negative at every offset here, so the check is moot for the verdict."
    )
    a("")


def _render_calibration(card: dict[str, Any], a: Any) -> None:
    cal = card["fair_map_calibration"]
    a("## Fair-map calibration (out of sample, season year 2026 = 2025-26)")
    a("")
    a(
        "Joined events with a rule-1 line record and final scores, by season year (2019-2025 fit the map, 2026 is "
        f"the test season only): {cal['fit_rows_by_season']}. Spread bucket n: {cal['spread_bucket_n']}; "
        f"total bucket n: {cal['total_bucket_n']}."
    )
    a("")
    a(
        "| Map | Market | Band (abs offset) | n | Mean pred | Mean realised | Brier | Brier (normal comparator) | ECE |"
    )
    a("|---|---|---|---|---|---|---|---|---|")
    blocks = (
        ("primary 2019-2025", cal["primary"]),
        ("sensitivity 2023-2025", cal["sensitivity_main_archive_2023_2025"]),
    )
    for label, block in blocks:
        for m in ("spread", "total"):
            for band, b in block[m]["by_band"].items():
                if not b.get("n"):
                    continue
                a(
                    f"| {label} | {m} | {band} | {b['n']} | {_pct(b['mean_pred_pct'], 2)} "
                    f"| {_pct(b['mean_real_pct'], 2)} | {b['brier']:.4f} "
                    f"| {_num(b.get('brier_normal_comparator'), '.4f')} | {_pct(b['ece_pct'], 2)} |"
                )
        b = block["moneyline"]
        a(
            f"| {label} | moneyline (home win) | all | {b['n']} | {_pct(b['mean_pred_pct'], 2)} "
            f"| {_pct(b['mean_real_pct'], 2)} | {b['brier']:.4f} | n/a | {_pct(b['ece_pct'], 2)} |"
        )
    a("")
    a("## Gap distribution (every matched near-line contract side, first tight pre-start quote)")
    a("")
    a(
        "| Market | Sides | Gap vs open-fair p5 / p25 / p50 / p75 / p95 | Mean gap | CLV vs close-fair p50 "
        "| Mean CLV | Whole-number-line sides |"
    )
    a("|---|---|---|---|---|---|---|")
    for m, g in card["gap_distribution"].items():
        q, cq = g["gap_vs_open_fair_cents"], g["clv_vs_close_fair_cents"] or {}
        if not q:
            a(f"| {m} | 0 | n/a | n/a | n/a | n/a | 0 |")
            continue
        spread_txt = " / ".join(f"{q[p]:+.1f}" for p in ("p5", "p25", "p50", "p75", "p95"))
        a(
            f"| {m} | {q['n']} | {spread_txt}c | {q['mean']:+.2f}c | {_c(cq.get('p50'))} | {_c(cq.get('mean'))} "
            f"| {g['whole_number_line_sides']} |"
        )
    a("")
    a(
        "Both sides of every contract are in this table, and the two sides' fair values sum to one, so the mean gap "
        "and the mean CLV over all sides do not depend on the fair map at all: each equals minus half the bid-ask "
        "width minus the average fee. The rule rows above, one selected side per event and market, are what is tested."
    )
    a("")
    sens_parts = []
    for m, v in card["sensitivity_gap_test"].items():
        body = ", ".join(f"{k} n={r['n']} {_c(r['mean_clv_cents'])} {r['verdict']}" for k, r in v.items())
        sens_parts.append(f"{m} {body}")
    a(
        "Sensitivity (fair map fit on main-archive 2023-2025 only, descriptive): "
        + "; ".join(sens_parts)
        + "."
    )
    a("")


def _render_matching(card: dict[str, Any], a: Any) -> None:
    u = card["universe"]
    a("## Matching and first-sighting keys")
    a("")
    a(f"- Snapshots: {u['snapshots']}.")
    a(f"- Event matching (TeamCrosswalk, start within 36 h): {u['event_matching']}.")
    a(f"- Contract filter: {u['contract_filter']}.")
    a(f"- ESPN 2026-27 extension (outcome-free, rule-1 unchanged): {u['espn_ext']}.")
    o = u["orientation_check"]
    sa, ml = o["spread_sign_agreement"], o["moneyline_mid_vs_espn_devig"]
    a(
        f"- Orientation check: the spread rung nearest a 50c mid agrees in sign with the ESPN open line on "
        f"{sa['agree']} of {sa['events']} events ({_pct(sa['rate_pct'])}); moneyline long mid vs the ESPN de-vigged "
        f"decimal probability: n={ml['n']}, mean abs diff {_pct(ml['mean_abs_diff_pct'], 2)}, share over 25 pts "
        f"{_num(ml['share_abs_diff_over_25pct'], '.3f')}."
    )
    a("")
    a(
        "| Model | BBO first-sighting keys (ungraded denominator) | Matched ESPN event | With ESPN close line "
        "| With ESPN open line | Key gap vs open-fair p50 | Key CLV vs close-fair (mean, n, Bonferroni LB) |"
    )
    a("|---|---|---|---|---|---|---|")
    passes = (
        ("pinned", card["first_sighting_keys_detail"]),
        ("re-oriented (descriptive)", card["first_sighting_keys_reoriented_descriptive"]["detail"]),
    )
    for label, detail in passes:
        for m, v in detail.items():
            c, g, cl = v["counts"], v["gap_vs_open_fair_cents"] or {}, v["clv_vs_close_fair"]
            a(
                f"| {m}, {label} | {c.get('keys', 0)} | {c.get('matched_espn_event', 0)} "
                f"| {c.get('with_espn_close_line', 0)} | {c.get('with_espn_open_line', 0)} | {_c(g.get('p50'))} "
                f"| {_c(cl.get('mean_clv_cents'))}, n={cl['n']}, LB {_c(cl.get('lb_bonferroni_cents'))} |"
            )
    a("")
    reversed_n = {
        m: (
            v["counts"].get("ledger_home_away_reversed", 0),
            v["counts"].get("ledger_home_away_reversed_neutral_site", 0),
        )
        for m, v in card["first_sighting_keys_detail"].items()
    }
    a(
        "The pinned pass excludes a key whose ledger home team is not ESPN's home team. Keys with the ledger's home "
        f"and away exactly reversed against ESPN, and how many of those are ESPN neutral-site games, per model: "
        f"{reversed_n} (outcome-free check; at a neutral site the home designation is arbitrary). The re-oriented rows "
        "map those keys by team identity instead; that pass is post-hoc and descriptive."
    )
    a("")
    a(
        "Keys are counted over every BBO first sighting regardless of settlement (no settled status is read), so "
        "they differ from the graded counts of the 261126-uwm T4 report. Keys dated after the last fetched ESPN "
        "date (2026-11-26) have no ESPN event yet. Key CLV is descriptive and carries no verdict."
    )
    a("")


def _render_appendix(card: dict[str, Any], a: Any) -> None:
    e = card["execution"]
    mp, cad = e["maker_premise"], e["cadence"]
    a("## Execution and coherence appendix (descriptive, no verdict tests)")
    a("")
    a(
        f"**(i) Maker-fee premise: {mp['status']}.** {mp['code_comment']}. NCAAB auto-buyer rows {mp['ncaab_rows']}, "
        f"fallback rows {mp['fallback_rows']}, filled resting remainders with an exchange position cost "
        f"{mp['filled_resting_with_exchange_cost']}. Fallback rows (fee and fill fields only): "
        f"{mp['fallback_rows_detail']}."
    )
    a("")
    a(
        f"**(ii) Resting-bid fill feasibility: {cad['verdict']}** (pre-registered: UNRESOLVABLE when the median "
        f"inter-observation gap is over {cad['limit_min']:.0f} min). Snapshot cadence: {cad['snapshots']}. "
        f"market_quotes.db dense days 2026-11-15..18: {cad['market_quotes_dense_days']}."
    )
    a("")
    a(
        "| Population | n | Filled (trade-through) | Fill rate | Mean fill CLV vs last pre-start mid (maker, no fee) "
        "| Mean taker CLV vs last mid, same filled keys | Mean taker CLV vs last mid, all |"
    )
    a("|---|---|---|---|---|---|---|")
    pops = [("first-sighting keys, all models", e["resting_bid_first_sighting_keys"])]
    pops += [
        (f"first-sighting keys, {m}", s) for m, s in e["resting_bid_first_sighting_keys_by_model"].items()
    ]
    pops.append(("near-line t=0c trades", e["resting_bid_near_line_t0_trades"]))
    for name, s in pops:
        if not s.get("n"):
            a(f"| {name} | 0 | | | | | |")
            continue
        a(
            f"| {name} | {s['n']} | {s['filled']} | {_pct(s['fill_rate_pct'])} "
            f"| {_c(s['mean_fill_clv_cents_vs_last_mid'])} | {_c(s['mean_taker_clv_cents_vs_last_mid_same_filled_keys'])} "
            f"| {_c(s['mean_taker_clv_cents_vs_last_mid_all'])} |"
        )
    a("")
    a(
        "At this cadence a trade-through is seen only when a later snapshot happens to land on it, so the fill rate is "
        "a lower bound on true fills and fill CLV is not resolvable; the next step is the design (not the build) of a "
        "paper resting-order cohort (below)."
    )
    a("")
    h = card["coherence"]
    g = h.get
    a(
        f"**(iii) Ladder coherence** over {g('instants', 0)} pre-start snapshot instants of matched events: spread "
        f"instants {g('spread_instants', 0)}, monotonicity violations {g('spread_monotonicity_violation_instants', 0)} "
        f"(over 2c: {g('spread_violation_over_2c_instants', 0)}); total instants {g('total_instants', 0)}, violations "
        f"{g('total_monotonicity_violation_instants', 0)} (over 2c: {g('total_violation_over_2c_instants', 0)}); "
        f"moneyline with a -1.5/+1.5 spread rung {g('ml_with_pm1p5_instants', 0)}, outside the spread bounds "
        f"{g('ml_outside_spread_bounds_instants', 0)}. Executable arbitrage (both asks plus both taker fees under "
        f"100c): {g('arbitrage_instants', 0)} instants, {g('arbitrage_pairs', 0)} pairs (spread "
        f"{g('arbitrage_pairs_spread', 0)}, total {g('arbitrage_pairs_total', 0)}, ML vs -1.5 "
        f"{g('arbitrage_pairs_ml_vs_minus1.5', 0)}, ML vs +1.5 {g('arbitrage_pairs_ml_vs_plus1.5', 0)}); persisting "
        f"to the event's next instant {g('arbitrage_persisting_next_instant', 0)} of "
        f"{g('arbitrage_pairs_with_next_instant', 0)} ({_pct(g('arbitrage_persistence_pct'))}). Depth is null on "
        "most rows, so executable size is unknown."
    )
    a("")
    a(
        "Most mid violations come from far ladder rungs quoted one-sided (a 1c bid against a 99c ask has a "
        "meaningless 50c mid). Restricted to pairs where both legs are at most 5c wide: spread instants with such a "
        f"pair {g('spread_instants_with_tight_pair', 0)}, violating {g('spread_tight_violation_instants', 0)} (over 2c: "
        f"{g('spread_tight_violation_over_2c_instants', 0)}); total {g('total_instants_with_tight_pair', 0)}, violating "
        f"{g('total_tight_violation_instants', 0)} (over 2c: {g('total_tight_violation_over_2c_instants', 0)}). "
        f"Crossed books before fees (a dominated leg's bid above the dominating leg's ask): spread "
        f"{g('spread_crossed_before_fees_instants', 0)} instants, total {g('total_crossed_before_fees_instants', 0)}. "
        "The tight-pair and crossed counts were added after the pinned mid count was seen; they are descriptive."
    )
    a("")
    a(
        "## (iv) Capture-job designs for candidates without point-in-time history (designs only, nothing built)"
    )
    a("")
    for name, held, pit, design in CAPTURE_DESIGNS:
        a(f"- **{name}.** Held: {held} Point in time: {pit} Design: {design}")
    probe = card.get("rules_probe")
    probe_txt = (
        "not fetched"
        if not probe
        else f"one GET of {probe['url']} returned HTTP {probe['status']} ({probe['chars']} chars), keyword counts "
        f"{probe['keyword_counts']}"
    )
    banner = next(
        (
            s
            for s in (probe or {}).get("snippets", [])
            if "taker rebate" in s.lower() and "polymarket us" in s.lower()
        ),
        None,
    )
    if banner:
        start = banner.lower().find("polymarket us")
        probe_txt += (
            '; the page banner reads "'
            + " ".join(banner[max(start, 0) : max(start, 0) + 60].split())
            + '..." and the '
            "page lists maker and taker rebate tiers, so the modeled 0.07 x p x (1 - p) taker fee may overstate the "
            "net cost of API orders (applicability UNVERIFIED)"
        )
    a(
        "- **Polymarket resolution rules.** Held: the fee comment in auto_buyer_ledger.py only. Probe: "
        f"{probe_txt}. Overtime, postponement and void handling stay UNVERIFIED unless quoted in the probe snippets "
        "in pm_gap_card.json. Design: one rules-page snapshot per season stored with its fetch time, plus the "
        "market's resolution-source field captured with every snapshot."
    )
    a(
        "- **Paper resting-order cohort.** Held: the 15-min auto-buyer cycle and one live fallback row. Design: for "
        "each first-sighting key post a paper bid at the best bid, poll that market's book every 60 s until tip, mark "
        "filled on the first trade at or through the bid, cancel at start, and record fill time, fill price and the "
        "last pre-start mid; nothing is submitted to the exchange."
    )
    a("")


def render(card: dict[str, Any]) -> str:
    lines: list[str] = []
    a = lines.append
    a("# NCAAB Polymarket ask vs empirical ESPN fair price (quick-261127-2zu T3)")
    a("")
    a(
        f"Rule `ncaab-pm-gap-rule-1`, sha256 `{card['rule_sha256']}`, committed before any outcome join. "
        f"Generated {card['generated_at_utc']}."
    )
    a("")
    a("## Seal note")
    a("")
    a(
        "- OUTCOME_JOIN_2027 = **no**. Operator rule (2026-11-27): no test reads, joins, prints or scores any "
        "2026-27 result. espn_extend.py and pm_gap.py read no 2026-27 score, margin, total, settled status or grade "
        "from the ledger, the ESPN archive or anywhere else, and never filter or split 2026-27 rows by settlement. "
        "(maker_premise parses each auto-buyer row and keeps only fee and fill fields; nothing else is retained or "
        "printed.)"
    )
    a("- Outcomes used: season years 2019-2025 (fair-map fit) and 2026 (out-of-sample calibration) only.")
    a(
        f"- Realised ROI: **{ROI_NOT_RUN}**. GO is unreachable; the best reachable verdict is PROMISING-UNDERPOWERED."
    )
    a(
        "- Decision line: the ESPN OPENING line is assumed known at every Polymarket quote time. **UNVERIFIED** (no "
        "timestamp exists). The close is a benchmark only."
    )
    a("")
    a("## Verdicts (K_A = 6, one-sided Bonferroni alpha 0.05/6, day-clustered bootstrap 4000, seed 17)")
    a("")
    _render_rules(card, a)
    _render_calibration(card, a)
    _render_matching(card, a)
    _render_appendix(card, a)
    a("## Caveats")
    a("")
    a(
        "- About 25 Eastern game dates of 2026-27: the day-clustered bootstrap has few clusters, so intervals are wide."
    )
    a(
        "- 2019-2024 rule-1 medians include projection providers (1m8 caveat 0); the sensitivity map is reported "
        "beside the primary."
    )
    a(
        "- Whole-number lines: ties at the threshold count one half (push split evenly); Polymarket's push handling "
        "is UNVERIFIED."
    )
    a(
        "- ESPN close lines count only when the event start was at least 4 h before the odds fetch; later events are "
        "excluded from CLV."
    )
    a(
        "- The fair map was calibrated at 2026 CLOSE lines only; how well the same map prices off the OPENING line "
        "(open-fair, the decision input) is untested."
    )
    a("- Prices are shown in cents or percent only.")
    a("")
    return "\n".join(lines)


CAPTURE_DESIGNS: tuple[tuple[str, str, str, str], ...] = (
    (
        "Line-move lag",
        (
            "rule-1 ESPN open and close medians with no quote timestamp; one 2026-27 probe of the core odds movement "
            "endpoint returned 0 items (planning note)."
        ),
        "none: no timestamped external line exists in the repo.",
        (
            "a paced single-worker job every 10 min from 18 h before tip to tip that fetches ESPN current odds per "
            "scheduled event and stores the line with fetched_at_utc (append-only, outcome-free), joined to Polymarket "
            "snapshots through the crosswalk; a paid feed (The Odds API or similar) is an alternative whose terms and "
            "cost are UNVERIFIED."
        ),
    ),
    (
        "Late news and lineups",
        "post-game player boxes only (starter flags, minutes).",
        "not point in time: boxes are published after the game.",
        (
            "capture ESPN game-summary injury and roster blocks with fetched_at_utc at T-6 h, T-2 h and T-30 min, and "
            "score Polymarket ladder moves in the following window."
        ),
    ),
    (
        "Referees",
        "ESPN summary officials, available post-game only.",
        "not point in time.",
        "a pre-tip capture of officials where a source lists them before tip; otherwise DATA-GAP.",
    ),
    (
        "Public betting splits",
        "nothing held.",
        "none.",
        "a licensed splits feed captured with fetched_at_utc; source, terms and cost UNVERIFIED.",
    ),
    (
        "Live in-play",
        "pre-start snapshots only (this rule drops every post-start row).",
        "none in-play.",
        (
            "a separate in-play snapshot job at about 30 s cadence for a pilot slate, kept out of every pre-game "
            "statistic."
        ),
    ),
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("command", choices=("run", "verify-pin", "probe-rules"))
    parser.add_argument("--runtime-root", default=None)
    args = parser.parse_args(argv)
    if args.command == "verify-pin":
        print(verify_pin())
        return 0
    if args.command == "probe-rules":
        return probe_rules()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
