"""Outcome-free data inventory, CFBD venue/coach/game fetch and source probes (quick-261127-3kq Task 1).

Prior-season research data are counted through the guarded copies (or by reading only season, kickoff and event
id). Current-season data (2026 ledger, Polymarket snapshots, DraftKings pregame capture) are counted only: ledger
SQL is built from ``LEDGER_COLUMN_WHITELIST`` (no result, pnl, score, closing or CLV field is ever selected) on a
``mode=ro`` connection, and no CLV or outcome statistic is computed on current-season data. These keys are never
graded in this plan.

Subcommands (repo root):
  cfbd   CFBD venues, coaches and games 2016-2025 (cap 40 calls, stop below 2,300 remaining) + endpoint probes
  probe  one public GET per external source (generic User-Agent, paced), status and size only
  run    data_inventory.json / data_inventory.md (needs MODEL_PREDICTION_RUNTIME_ROOT or --runtime-root)
Prices are percent or cents only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "src"))

import ncaaf_common_261127 as nc

DATA = nc.LAB_DIR / "baseline"
CFBD_CACHE = DATA / "cfbd"
PROBES = DATA / "probes"
OUT = REPO / "outputs" / "ncaaf" / "baseline_261127"
INV_JSON = OUT / "data_inventory.json"
INV_MD = OUT / "data_inventory.md"
RES = REPO / "data" / "research"
CFBD_FLOOR = 2300
CFBD_MAX_CALLS = 40
UA = "Mozilla/5.0"
BOWL_EVENT = "401769076"  # 2025-season national championship, kickoff 2026-01-20T00:30Z
ANALOG_PROVENANCE = "decision_time_executable_quote"
EDGE_BUCKETS = (
    ("below 0%", -1e9, 0.0),
    ("<5%", 0.0, 0.05),
    ("5-8%", 0.05, 0.08),
    ("8-12%", 0.08, 0.12),
    ("12%+", 0.12, 1e9),
)


def _inputs(name: str) -> Path:
    return nc.INPUTS_DIR / f"{name}.jsonl"


def _rows(name: str) -> list[dict[str, Any]]:
    """Guarded copies are prior-season only; read them again through the loader (season/kickoff keys vary)."""
    keys = {
        "v5_replay_rows": ("season", "start_utc"),
        "team_game_pbp": ("season", "kickoff_utc"),
        "cfbd_lines": ("season", "start_utc"),
        "cfbd_priors": ("season", "observed_at_utc"),
        "history_snapshot": (None, "start_utc"),
    }
    if name in keys:
        s, k = keys[name]
        rows, _ = nc.load_prior_season_jsonl(_inputs(name), s, k, event_key=None)
        return rows
    idx = nc.kickoff_index(_inputs("v5_replay_rows"), "season", "start_utc")
    if name == "espn_lines":
        idx = {**nc.kickoff_index(_inputs("history_snapshot"), None, "start_utc"), **idx}
    rows, _ = nc.load_prior_season_jsonl(
        _inputs(name), "season_year" if name == "espn_lines" else "season", None, crosswalk=idx
    )
    return rows


# ================================================================================================ CFBD
def cmd_cfbd(_: argparse.Namespace) -> int:
    from model_prediction.data_sources.cfbd import CFBDClient, CFBDQuotaError
    from model_prediction.runtime_paths import load_dotenv_into_environ

    load_dotenv_into_environ(REPO / ".env")  # the key never leaves the process environment
    client = CFBDClient(cache_root=CFBD_CACHE, quota_floor=CFBD_FLOOR, max_calls=CFBD_MAX_CALLS)
    log: dict[str, Any] = {"floor": CFBD_FLOOR, "max_calls": CFBD_MAX_CALLS, "calls": []}
    try:
        info = client.info()
        log["remaining_before"] = info.get("remainingCalls")
    except Exception as exc:  # noqa: BLE001 - record, do not fail the inventory
        log["info_error"] = type(exc).__name__
        info = {}
    remaining = info.get("remainingCalls")
    if remaining is not None and int(remaining) < CFBD_FLOOR:
        log["stopped"] = f"remaining {remaining} below floor {CFBD_FLOOR}; nothing fetched"
        nc.write_json(DATA / "cfbd_fetch_log.json", log)
        print(log["stopped"])
        return 0
    client.remaining = None if remaining is None else int(remaining)
    plan: list[tuple[str, dict[str, Any], str]] = [("/venues", {}, "fetch"), ("/coaches", {}, "fetch")]
    plan += [("/games", {"year": y, "seasonType": "both"}, "fetch") for y in range(2016, 2026)]
    plan += [
        ("/ratings/elo", {"year": 2025}, "probe"),
        ("/ratings/fpi", {"year": 2025}, "probe"),
        ("/ppa/games", {"year": 2025, "week": 1}, "probe"),
        ("/stats/game/advanced", {"year": 2025, "week": 1}, "probe"),
        ("/roster", {"year": 2025, "team": "Air Force"}, "probe"),
        ("/plays", {"year": 2025, "week": 1, "team": "Air Force"}, "probe"),
    ]
    for endpoint, params, kind in plan:
        if int(params.get("year", 0)) >= nc.CURRENT_SEASON:
            raise nc.PriorSeasonGuardError("never request a current-season CFBD season")
        try:
            payload = client.fetch(endpoint, params)
            n = len(payload) if isinstance(payload, list) else 1
            first = payload[0] if isinstance(payload, list) and payload else payload
            fields = sorted(first)[:40] if isinstance(first, dict) else []
            log["calls"].append(
                {
                    "endpoint": endpoint,
                    "params": params,
                    "kind": kind,
                    "status": "ok",
                    "n": n,
                    "fields": fields,
                    "remaining_after": client.remaining,
                }
            )
        except CFBDQuotaError as exc:
            log["calls"].append(
                {
                    "endpoint": endpoint,
                    "params": params,
                    "kind": kind,
                    "status": "quota_stop",
                    "error": str(exc),
                }
            )
            break
        except Exception as exc:  # noqa: BLE001
            log["calls"].append(
                {
                    "endpoint": endpoint,
                    "params": params,
                    "kind": kind,
                    "status": "error",
                    "error": f"{type(exc).__name__}: {str(exc)[:160]}",
                }
            )
        print(endpoint, params, log["calls"][-1]["status"], client.remaining, flush=True)
    log["calls_made"] = client.calls_made
    log["remaining_after"] = client.remaining
    nc.write_json(DATA / "cfbd_fetch_log.json", log)
    return 0


# ================================================================================================ probes
PROBE_URLS: dict[str, str] = {
    "cfbfastR_data_releases": "https://api.github.com/repos/sportsdataverse/cfbfastR-data/releases?per_page=1",
    "espn_roster_current": "https://site.api.espn.com/apis/site/v2/sports/football/college-football/teams/2005/roster",
    "sports_reference_cfb": "https://www.sports-reference.com/cfb/years/2025-schedule.html",
    "sports_reference_bot_policy": "https://www.sports-reference.com/bot-traffic.html",
    "sports_reference_terms": "https://www.sports-reference.com/termsofuse.html",
    "massey_cf": "https://masseyratings.com/cf/compare.htm",
    "prediction_tracker": "https://www.thepredictiontracker.com/ncaa.html",
    "odds_api_historical_docs": "https://the-odds-api.com/historical-odds-data/",
    "odds_api_home_pricing": "https://the-odds-api.com/",
    "open_meteo_historical_forecast": "https://historical-forecast-api.open-meteo.com/v1/forecast?latitude=38.99"
    "&longitude=-104.84&start_date=2023-09-02&end_date=2023-09-02&hourly=temperature_2m",
    "open_meteo_terms": "https://open-meteo.com/en/terms",
    "on3": "https://www.on3.com/",
    "247sports": "https://247sports.com/",
    "stats_ncaa": "https://stats.ncaa.org/",
    "action_network_public_betting": "https://www.actionnetwork.com/ncaaf/public-betting",
    "covers_consensus": "https://contests.covers.com/consensus/topconsensus/ncaaf/overall",
    "polymarket_us_home": "https://polymarket.us/",
    "polymarket_us_fees_docs": "https://docs.polymarket.us/",
    "cfbd_terms": "https://collegefootballdata.com/terms",
    "cfbd_pricing": "https://collegefootballdata.com/key",
}
KEYWORDS = re.compile(
    r"([^.<>]{0,160}\b(commercial|scrap|automated|bot|rate limit|requests per|per minute|non-commercial|license|"
    r"attribution|free tier|per month|subscription|\$\d+)\b[^.<>]{0,160})",
    re.IGNORECASE,
)


def cmd_probe(_: argparse.Namespace) -> int:
    import httpx

    PROBES.mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = {}
    with httpx.Client(timeout=30, follow_redirects=True, headers={"User-Agent": UA}) as client:
        for name, url in PROBE_URLS.items():
            rec: dict[str, Any] = {"url": url, "at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")}
            try:
                r = client.get(url)
                body = r.content
                (PROBES / f"{name}.body").write_bytes(body[:2_000_000])
                text = re.sub(r"<[^>]+>", " ", body[:600_000].decode("utf-8", "replace"))
                text = re.sub(r"\s+", " ", text)
                hits = [m.group(1).strip() for m in KEYWORDS.finditer(text)][:12]
                rec.update(
                    status=r.status_code,
                    bytes=len(body),
                    content_type=r.headers.get("content-type"),
                    final_url=str(r.url),
                    keyword_snippets=hits,
                )
            except Exception as exc:  # noqa: BLE001
                rec.update(status="error", error=f"{type(exc).__name__}: {str(exc)[:160]}")
            out[name] = rec
            print(name, rec.get("status"), rec.get("bytes"), flush=True)
            time.sleep(0.6)
    nc.write_json(DATA / "probes.json", out)
    return 0


# ================================================================================================ inventory
def _by_season(rows: list[dict[str, Any]], key: str = "season") -> dict[str, int]:
    return {str(k): v for k, v in sorted(Counter(int(r[key]) for r in rows).items())}


def _field_season(path: Path, event_key: str, season_key: str, event: str) -> Any:
    """Season label of one event, reading only the event id and season fields (outcome-free)."""
    with nc.guard_path(path).open(encoding="utf-8") as f:
        for line in f:
            if event in line:
                r = json.loads(line)
                if str(r.get(event_key)) == event:
                    return r.get(season_key)
    return "not present"


def season_labelling() -> dict[str, Any]:
    src = {
        "v5_replay_rows.season": (RES / "ncaaf_v7_work" / "v5_replay_rows.jsonl", "event_id", "season"),
        "walk_holdout.season": (
            RES / "ncaaf_v71_work" / "walk_cfbd_portal_m0.5_hl45.holdout.jsonl",
            "event_id",
            "season",
        ),
        "team_game_pbp.season": (RES / "ncaaf_v7" / "team_game_pbp.jsonl", "event_id", "season"),
        "espn_lines.season_year": (RES / "ncaaf_v6" / "espn_lines.jsonl", "event_id", "season_year"),
        "cfbd_lines.season": (RES / "ncaaf_v7" / "cfbd" / "lines.jsonl", "espn_event_id", "season"),
    }
    labels = {k: _field_season(p, ek, sk, BOWL_EVENT) for k, (p, ek, sk) in src.items()}
    ok = all(str(v) == "2025" for v in labels.values())
    return {
        "event_id": BOWL_EVENT,
        "kickoff_utc": "2026-01-20T00:30:00Z",
        "labels": labels,
        "all_label_football_season_2025": ok,
        "calendar_year_sources": [] if ok else [k for k, v in labels.items() if str(v) != "2025"],
        "guard_action": "season field used directly"
        if ok
        else "cross-walk season from v5 replay rows by event id",
        "history_snapshot": "no season field; season_of(kickoff), cross-checked against v5 replay season on "
        "overlapping ids (see copies audit season_of_vs_v5_mismatches)",
    }


def prior_inventory() -> dict[str, Any]:
    v5 = _rows("v5_replay_rows")
    pbp = _rows("team_game_pbp")
    espn = _rows("espn_lines")
    cfbd = _rows("cfbd_lines")
    pri = _rows("cfbd_priors")
    snap = _rows("history_snapshot")
    walk_h = _rows("v71_walk_holdout")
    walk = _rows("v71_walk")
    copies = json.loads((DATA / "copies_audit.json").read_text(encoding="utf-8"))
    pbp_events: dict[str, int] = Counter(str(r["event_id"]) for r in pbp)
    usable: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for r in v5:
        u = usable[str(r["season"])]
        u[1] += 1
        u[0] += int(pbp_events.get(str(r["event_id"]), 0) >= 2)
    espn_avail: dict[str, dict[str, int]] = defaultdict(lambda: {"events": 0, "spread": 0, "total": 0})
    for r in espn:
        a = espn_avail[str(r["season_year"])]
        sel = r.get("selected") or {}
        a["events"] += 1
        a["spread"] += int(sel.get("home_spread_line") is not None)
        a["total"] += int(sel.get("total_line") is not None)
    cf: dict[str, dict[str, int]] = defaultdict(
        lambda: {"rows": 0, "spread_open": 0, "total_open": 0, "ml_novig_close": 0, "espn_matched": 0}
    )
    for r in cfbd:
        a = cf[str(r["season"])]
        a["rows"] += 1
        a["spread_open"] += int(r.get("spread_home_open") is not None)
        a["total_open"] += int(r.get("total_open") is not None)
        a["ml_novig_close"] += int(r.get("home_ml_novig_prob_close") is not None)
        a["espn_matched"] += int(
            bool(r.get("espn_event_id")) and not str(r.get("espn_match_status")).startswith("NO_CALL")
        )
    qb = nc.load_prior_season_jsonl(RES / "ncaaf_v6" / "qb_starters.jsonl", "season", "start_utc")
    qb_rows, qb_audit = qb
    weather = sorted((RES / "ncaaf_v6" / "weather_open_meteo" / "archive").glob("*.json"))
    coords = 0
    for p in weather:
        head = p.read_text(encoding="utf-8")[:600]
        coords += int('"request_lat"' in head and '"request_lon"' in head)
    raw_counts = {}
    for s in range(2016, 2026):
        d = nc.raw_pbp_dir(s)
        raw_counts[str(s)] = sum(1 for _ in d.glob("*.json.gz")) if d.exists() else 0
    venues = None
    vpath = CFBD_CACHE / "venues"
    if vpath.exists():
        for p in vpath.glob("*.json"):
            if p.name.endswith(".meta.json"):
                continue
            body = json.loads(p.read_text(encoding="utf-8"))
            venues = {
                "n": len(body),
                "with_lat_lon": sum(
                    1 for v in body if v.get("latitude") is not None and v.get("longitude") is not None
                ),
                "with_elevation": sum(1 for v in body if v.get("elevation") is not None),
                "with_timezone": sum(1 for v in body if v.get("timezone")),
            }
    return {
        "v5_replay_rows_by_season": _by_season(v5),
        "v5_replay_rows_prior_total": len(v5),
        "team_game_pbp_by_season": _by_season(pbp),
        "pbp_usable_share_by_season": {
            s: {"games": u[1], "both_teams_pbp": u[0], "share_pct": round(100 * u[0] / u[1], 1)}
            for s, u in sorted(usable.items())
        },
        "raw_pbp_files_by_season_2016_2025": raw_counts,
        "raw_pbp_2026": "never listed or opened (path guard)",
        "espn_lines_by_season": dict(sorted(espn_avail.items())),
        "cfbd_lines_by_season": dict(sorted(cf.items())),
        "cfbd_priors_by_season": _by_season(pri),
        "history_snapshot_by_football_season": _by_season(
            [{"season": nc.season_of(r["start_utc"])} for r in snap]
        ),
        "v71_walk_train_validation_by_season": _by_season(walk),
        "v71_walk_holdout_prior_by_season": _by_season(walk_h),
        "qb_starters_by_season": _by_season(qb_rows),
        "qb_starters_audit": qb_audit.to_json(),
        "weather_archive": {
            "venue_season_files": len(weather),
            "with_request_lat_lon": coords,
            "kind": "observed archive weather (not forecasts)",
        },
        "cfbd_venues": venues or "not fetched",
        "copies_audit": copies["files"],
        "season_of_vs_v5_mismatches": copies.get("season_of_vs_v5_mismatches"),
    }


def never_read_2014_2015() -> dict[str, Any]:
    """Search committed rule and report JSON/MD under outputs/ncaaf for windows covering 2014 or 2015."""
    pat = re.compile(r"(?<![\d.])(2014|2015)(-\d\d-\d\d|\b)(?!\.\d)")  # not a decimal fragment like -4.2015
    hits = []
    for p in sorted((REPO / "outputs" / "ncaaf").rglob("*")):
        if not p.is_file() or p.suffix not in (".json", ".md") or "baseline_261127" in p.parts:
            continue
        if not re.search(r"rule|report|prereg|gate|spec|summary|recheck|card", p.name, re.IGNORECASE):
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        for m in pat.finditer(text):
            lo, hi = max(0, m.start() - 70), min(len(text), m.end() + 70)
            hits.append({"file": p.relative_to(REPO).as_posix(), "context": re.sub(r"\s+", " ", text[lo:hi])})
    files = sorted({h["file"] for h in hits})
    return {
        "files_scanned_pattern": "outputs/ncaaf/**/*{rule,report,prereg,gate,spec,summary,recheck,card}*.{json,md}",
        "n_hits": len(hits),
        "files_with_hits": files,
        "hits": hits[:60],
    }


def _bucket(edge: Any) -> str:
    try:
        e = float(edge)
    except (TypeError, ValueError):
        return "no edge"
    for label, lo, hi in EDGE_BUCKETS:
        if lo <= e < hi:
            return label
    return "no edge"


def _truthy_text(v: Any) -> str:
    return str(v).strip().lower()


def ledger_inventory(ledgers_db: Path) -> dict[str, Any]:
    rows, cols = nc.ledger_counts(ledgers_db)
    by = lambda *ks: Counter(tuple(str(r.get(k)) for k in ks) for r in rows)
    prov = Counter(
        str(r.get("market_quote_provenance") or "(blank)") for r in rows if r["ledger_tier"] == "flat"
    )
    analog = [
        r
        for r in rows
        if r["ledger_tier"] == "flat"
        and r.get("market_quote_provenance") == ANALOG_PROVENANCE
        and r.get("market_quote_source") == "polymarket_us"
        and _truthy_text(r.get("market_quote_timestamp_valid")) in ("true", "1")
        and _truthy_text(r.get("market_quote_reconstructed")) not in ("true", "1")
    ]
    keys: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for r in analog:
        mt = str(r["market_type"]).lower()
        if mt in ("moneyline", "spread", "total") and r.get("event_id"):
            keys[(r["model_id"], str(r["event_id"]), mt, str(r["selection"]).lower())].append(r)
    key_counts: dict[str, dict[str, int]] = defaultdict(lambda: {"moneyline": 0, "spread": 0, "total": 0})
    buckets: dict[str, Counter] = defaultdict(Counter)
    per_key: list[int] = []
    for (model, _, mt, _), krows in keys.items():
        key_counts[model][mt] += 1
        first = min(krows, key=lambda x: (str(x["created_at_utc"]), str(x["pick_id"])))
        buckets[model][_bucket(first.get("edge"))] += 1
        per_key.append(len(krows))
    ev_dates = sorted(str(r.get("event_start_utc") or "")[:10] for r in analog if r.get("event_start_utc"))
    valid_text = Counter(
        f"{type(r.get('market_quote_timestamp_valid')).__name__}:{r.get('market_quote_timestamp_valid')}"
        for r in rows
        if r.get("market_quote_provenance") == ANALOG_PROVENANCE
    )
    recon_text = Counter(
        f"{type(r.get('market_quote_reconstructed')).__name__}:{r.get('market_quote_reconstructed')}"
        for r in rows
        if r.get("market_quote_provenance") == ANALOG_PROVENANCE
    )
    rng = random.Random(17)
    sample_pool = sorted(
        (r for r in analog if r.get("market_snapshot_record_id")), key=lambda x: str(x["pick_id"])
    )
    sample = rng.sample(sample_pool, min(20, len(sample_pool)))
    return {
        "ledgers_db": "RuntimePaths.resolve(require_external_runtime=True).ledgers_db (mode=ro)",
        "columns_selected": cols,
        "forbidden_names_checked": sorted(nc.LEDGER_FORBIDDEN),
        "rows_by_tier": {k[0]: v for k, v in by("ledger_tier").items()},
        "rows_by_tier_model_market": [
            {"tier": k[0], "model": k[1], "market": k[2], "rows": v}
            for k, v in sorted(by("ledger_tier", "model_id", "market_type").items())
        ],
        "rows_by_tier_status": [
            {"tier": k[0], "status": k[1], "rows": v} for k, v in sorted(by("ledger_tier", "status").items())
        ],
        "provenance_counts": dict(prov),
        "archived_two_sided_bbo_rows": prov.get("archived_two_sided_bbo", 0),
        "analog_provenance": {
            "definition": "flat tier, market_quote_provenance decision_time_executable_quote, source polymarket_us, "
            "timestamp_valid 'True', reconstructed not 'True'",
            "rows": len(analog),
            "timestamp_valid_storage": dict(valid_text),
            "reconstructed_storage": dict(recon_text),
            "event_date_range": [ev_dates[0], ev_dates[-1]] if ev_dates else None,
        },
        "first_sighting_keys": dict(sorted(key_counts.items())),
        "first_sighting_edge_buckets": {m: dict(c) for m, c in sorted(buckets.items())},
        "rows_per_key": {
            "keys": len(per_key),
            "mean": round(statistics.fmean(per_key), 2) if per_key else None,
            "median": statistics.median(per_key) if per_key else None,
            "max": max(per_key) if per_key else None,
        },
        "_two_sided_sample": [
            {
                "pick_id": r["pick_id"],
                "record_id": r["market_snapshot_record_id"],
                "event_start_utc": r.get("event_start_utc"),
                "market_type": r["market_type"],
            }
            for r in sample
        ],
        "never_graded": "These current-season keys are never graded in this plan (operator hard rule). A future "
        "NCAAF first-sighting report must use the analog provenance, and only once the operator lifts the "
        "current-season rule or the season has ended.",
    }


def _digest(row: dict[str, Any]) -> str:
    payload = {k: v for k, v in row.items() if not str(k).startswith("_")}
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def snapshot_inventory(runtime_root: Path, sample: list[dict[str, Any]]) -> dict[str, Any]:
    odds = runtime_root / "odds" / "ncaaf"
    dates = sorted(p.name for p in odds.iterdir() if (p / "polymarket_snapshots.jsonl").exists())
    want = {s["record_id"] for s in sample}
    found: dict[str, dict[str, Any]] = {}
    by_type: Counter = Counter()
    events: set[str] = set()
    first_obs: dict[tuple[str, str], tuple[str, list[dict[str, Any]]]] = {}
    n = 0
    for d in dates:
        with (odds / d / "polymarket_snapshots.jsonl").open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                n += 1
                mt = str(r.get("market_type"))
                by_type[mt] += 1
                events.add(str(r.get("event_id")))
                if want:
                    dg = _digest(r)
                    if dg in want:
                        found[dg] = r
                obs, start = str(r.get("observed_at_utc") or ""), str(r.get("event_start_utc") or "")
                if not obs or not start or obs >= start or r.get("market_state") != "MARKET_STATE_OPEN":
                    continue
                key = (str(r.get("event_id")), mt)
                cur = first_obs.get(key)
                if cur is None or obs[:16] < cur[0][:16]:
                    first_obs[key] = (obs, [r])
                elif obs[:16] == cur[0][:16]:
                    cur[1].append(r)
    asks: dict[str, list[float]] = defaultdict(list)
    widths: dict[str, list[float]] = defaultdict(list)
    sums: dict[str, list[float]] = defaultdict(list)
    for (_, mt), (_, rs) in first_obs.items():
        cands = [
            x
            for x in rs
            if (x.get("long") or {}).get("ask") is not None and (x.get("short") or {}).get("ask") is not None
        ]
        if not cands:
            continue
        near = min(cands, key=lambda x: abs(float(x["long"]["ask"]) - 0.5))
        for side in ("long", "short"):
            s = near[side]
            asks[mt].append(float(s["ask"]))
            if s.get("bid") is not None:
                widths[mt].append(float(s["ask"]) - float(s["bid"]))
        sums[mt].append(float(near["long"]["ask"]) + float(near["short"]["ask"]))

    def q(xs: list[float], p: float) -> float | None:
        if not xs:
            return None
        xs = sorted(xs)
        return round(100 * xs[min(len(xs) - 1, int(p * (len(xs) - 1) + 0.5))], 2)

    two_sided = []
    for s in sample:
        r = found.get(s["record_id"])
        two_sided.append(
            {
                "pick_id": s["pick_id"],
                "found": r is not None,
                "long_ask": None if r is None else (r.get("long") or {}).get("ask") is not None,
                "short_ask": None if r is None else (r.get("short") or {}).get("ask") is not None,
            }
        )
    return {
        "dates": len(dates),
        "date_range": [dates[0], dates[-1]] if dates else None,
        "rows": n,
        "events": len(events),
        "rows_by_market_type": dict(by_type),
        "first_prestart_near_line_cents": {
            mt: {
                "n_markets": len(sums[mt]),
                "ask_median": q(asks[mt], 0.5),
                "ask_p75": q(asks[mt], 0.75),
                "bid_ask_width_median": q(widths[mt], 0.5),
                "bid_ask_width_p75": q(widths[mt], 0.75),
                "both_asks_sum_median": q(sums[mt], 0.5),
                "both_asks_sum_p75": q(sums[mt], 0.75),
            }
            for mt in sorted(sums)
        },
        "near_line_rule": "per event and market type: the first pre-start open-market observation minute; the line "
        "whose long ask is nearest 50 cents; both sides' asks and widths",
        "two_sided_check": {
            "sampled": len(sample),
            "matched_by_record_id": sum(1 for x in two_sided if x["found"]),
            "both_asks_present": sum(1 for x in two_sided if x["long_ask"] and x["short_ask"]),
            "rows": two_sided,
            "record_id_rule": "sha256 of the snapshot row's canonical JSON (cli/forecast.py market_snapshot_record_id)",
        },
    }


def pregame_inventory(runtime_root: Path) -> dict[str, Any]:
    p = runtime_root / "ncaaf_pregame_capture" / "espn_pregame_snapshots.jsonl"
    n, events, obs = 0, set(), []
    providers: Counter = Counter()
    qb: Counter = Counter()
    with p.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            n += 1
            events.add(str(r.get("event_id")))
            obs.append(str(r.get("observed_at_utc"))[:10])
            for pr in (r.get("core_odds") or {}).get("providers") or []:
                providers[str(pr.get("provider_name"))] += 1
            qb[str(r.get("qb_depth") if isinstance(r.get("qb_depth"), str) else "present")] += 1
    return {
        "rows": n,
        "events": len(events),
        "observed_range": [min(obs), max(obs)] if obs else None,
        "providers": dict(providers),
        "qb_depth": dict(qb),
    }


def render_md(inv: dict[str, Any]) -> str:
    L = inv["ledger"]
    P = inv["prior"]
    S = inv["snapshots"]
    lines = [
        "# NCAAF data inventory (outcome-free), quick-261127-3kq Task 1",
        "",
        (
            f"As of {inv['as_of_utc']}. Prior-season data are counted through guarded copies (season <= 2025, kickoff "
            "before 2026-08-01). Current-season data are counted only; no result, pnl, score, closing or CLV field was "
            "read, and these keys are never graded in this plan."
        ),
        "",
        "## Prior-season research data",
        "",
        (
            "| Season | v5 replay games | team-game pbp rows | pbp usable share | raw pbp files | ESPN events | ESPN spread "
            "| ESPN total | CFBD rows | CFBD spread open | CFBD ML no-vig | qb_starters |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in range(2016, 2026):
        k = str(s)
        e = P["espn_lines_by_season"].get(k, {})
        c = P["cfbd_lines_by_season"].get(k, {})
        u = P["pbp_usable_share_by_season"].get(k, {})
        lines.append(
            f"| {s} | {P['v5_replay_rows_by_season'].get(k, 0)} | {P['team_game_pbp_by_season'].get(k, 0)} | "
            f"{u.get('share_pct', '')}% | {P['raw_pbp_files_by_season_2016_2025'].get(k, 0)} | {e.get('events', 0)} | "
            f"{e.get('spread', 0)} | {e.get('total', 0)} | {c.get('rows', 0)} | {c.get('spread_open', 0)} | "
            f"{c.get('ml_novig_close', 0)} | {P['qb_starters_by_season'].get(k, 0)} |"
        )
    c14, c15 = P["cfbd_lines_by_season"].get("2014", {}), P["cfbd_lines_by_season"].get("2015", {})
    nr = inv["never_read_2014_2015"]
    lab = inv["season_labelling"]
    lines += [
        "",
        (
            f"CFBD lines 2014: {c14.get('rows', 0)} rows; 2015: {c15.get('rows', 0)} rows. Weather archive: "
            f"{P['weather_archive']['venue_season_files']} venue-season files, {P['weather_archive']['with_request_lat_lon']} "
            f"with home-venue coordinates (observed, not forecasts). CFBD venues: {P['cfbd_venues']}."
        ),
        "",
        "## Guarded copies (per-file audit)",
        "",
        "| Copy | rows read | kept | dropped as current-season | refused | max season kept | max kickoff kept |",
        "|---|---|---|---|---|---|---|",
    ]
    for k, a in sorted(P["copies_audit"].items()):
        lines.append(
            f"| {k} | {a['rows_read']} | {a['rows_kept']} | {a['rows_dropped_current_season']} | "
            f"{a['rows_refused_unverifiable']} | {a['max_season_kept']} | {a['max_kickoff_kept']} |"
        )
    lines += [
        "",
        "## Season labelling (January-2026 bowl, event " + lab["event_id"] + ")",
        "",
        *[f"- {k}: {v}" for k, v in lab["labels"].items()],
        f"- all label the football season 2025: {lab['all_label_football_season_2025']}; guard: {lab['guard_action']}.",
        f"- history_snapshot season_of vs v5 season mismatches on shared ids: {P['season_of_vs_v5_mismatches']}.",
        "",
        "## 2014-2015 never-read check",
        "",
        (
            f"{nr['n_hits']} mention(s) of 2014/2015 in {len(nr['files_with_hits'])} rule/report file(s): "
            f"{', '.join(nr['files_with_hits']) or 'none found'}. Verdict: {inv['never_read_verdict']}"
        ),
        "",
        "## Current season: live ledger (counts only)",
        "",
        f"Columns selected: {', '.join(L['columns_selected'])}.",
        "",
        (
            f"Rows by tier: {L['rows_by_tier']}. Flat rows by provenance: {L['provenance_counts']}. "
            f"**archived_two_sided_bbo: {L['archived_two_sided_bbo_rows']} rows.** Analog provenance: "
            f"{L['analog_provenance']['definition']} ({L['analog_provenance']['rows']} rows; stored timestamp_valid "
            f"{L['analog_provenance']['timestamp_valid_storage']}, reconstructed {L['analog_provenance']['reconstructed_storage']}; "
            f"event dates {L['analog_provenance']['event_date_range']})."
        ),
        "",
        "| Model | ML keys | Spread keys | Total keys | first-sighting edge buckets |",
        "|---|---|---|---|---|",
    ]
    for m, kc in L["first_sighting_keys"].items():
        lines.append(
            f"| {m} | {kc['moneyline']} | {kc['spread']} | {kc['total']} | "
            f"{L['first_sighting_edge_buckets'].get(m, {})} |"
        )
    ts = S["two_sided_check"]
    lines += [
        "",
        f"Rows per key: {L['rows_per_key']}. {L['never_graded']}",
        "",
        "## Current season: Polymarket snapshots and DraftKings pregame capture (counts only)",
        "",
        (
            f"{S['dates']} dates {S['date_range']}, {S['rows']} rows, {S['events']} events; by market type "
            f"{S['rows_by_market_type']}."
        ),
        "",
        "| Market | markets | ask median (cents) | ask p75 | width median | width p75 | both asks median | both asks p75 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for mt, v in S["first_prestart_near_line_cents"].items():
        lines.append(
            f"| {mt} | {v['n_markets']} | {v['ask_median']} | {v['ask_p75']} | {v['bid_ask_width_median']} | "
            f"{v['bid_ask_width_p75']} | {v['both_asks_sum_median']} | {v['both_asks_sum_p75']} |"
        )
    lines += [
        "",
        (
            f"Two-sided check on {ts['sampled']} sampled analog first-sighting rows: {ts['matched_by_record_id']} matched by "
            f"record id, {ts['both_asks_present']} with both asks present."
        ),
        "",
        f"DraftKings pregame capture: {inv['pregame']}.",
        "",
        f"CFBD quota: {inv['cfbd_quota']}.",
        "",
    ]
    text = "\n".join(lines)
    nc.assert_no_american_odds(text)
    return text


def cmd_run(args: argparse.Namespace) -> int:
    from model_prediction.runtime_paths import RuntimePaths

    if args.runtime_root:
        import os

        os.environ["MODEL_PREDICTION_RUNTIME_ROOT"] = args.runtime_root
    rp = RuntimePaths.resolve(require_external_runtime=True)  # fails closed without a root
    t0 = time.time()
    ledger = ledger_inventory(rp.ledgers_db)
    sample = ledger.pop("_two_sided_sample")
    snaps = snapshot_inventory(rp.runtime_root, sample)
    nr = never_read_2014_2015()
    cfbd_log = DATA / "cfbd_fetch_log.json"
    quota = "not fetched"
    if cfbd_log.exists():
        lg = json.loads(cfbd_log.read_text(encoding="utf-8"))
        quota = {
            "remaining_before": lg.get("remaining_before"),
            "remaining_after": lg.get("remaining_after"),
            "calls_made": lg.get("calls_made"),
            "floor": lg.get("floor"),
        }
    inv = {
        "id": "ncaaf-data-inventory-261127",
        "as_of_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "prior": prior_inventory(),
        "season_labelling": season_labelling(),
        "never_read_2014_2015": nr,
        "never_read_verdict": args.never_read_verdict,
        "ledger": ledger,
        "snapshots": snaps,
        "pregame": pregame_inventory(rp.runtime_root),
        "cfbd_quota": quota,
        "current_season_use": "outcome-free counts, coverage and price-level distributions only; no CLV",
    }
    inv["prior_season_audit"] = nc.prior_season_audit({k: v for k, v in inv["prior"]["copies_audit"].items()})
    nc.write_result_json(INV_JSON, inv)
    INV_MD.write_text(render_md(inv), encoding="utf-8", newline="\n")
    print(f"inventory written in {time.time() - t0:.0f}s")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("cfbd").set_defaults(fn=cmd_cfbd)
    sub.add_parser("probe").set_defaults(fn=cmd_probe)
    p = sub.add_parser("run")
    p.add_argument("--runtime-root", default="")
    p.add_argument("--never-read-verdict", default="PENDING")
    p.set_defaults(fn=cmd_run)
    args = ap.parse_args()
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
