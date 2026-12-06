"""Prior-season guard and shared helpers for NCAAF improvement phase 1 (quick-261127-3kq).

OPERATOR HARD RULE (2026-11-27): no fit, screen, holdout or outcome-based statistic touches a game of the
current NCAAF season. A row is prior-season only when its football season is an integer <= 2025 AND its kickoff
(or game date) is before 2026-08-01T00:00:00Z, both required. A 2025-season bowl dated January 2026 is a
prior-season game. A missing or unparseable season or kickoff is refused, never assumed.

Everything here is read-only on its inputs. Research only: nothing imports or touches serving, promotion,
calibrators, config or the runtime root except through the read-only ledger helper (``mode=ro`` URI).
Prices are probabilities or cents; no American odds.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

REPO = Path(__file__).resolve().parents[2]
CURRENT_SEASON = 2026
KICKOFF_CUTOFF_UTC = "2026-08-01T00:00:00Z"
KICKOFF_CUTOFF = datetime(2026, 8, 1, tzinfo=UTC)
EASTERN = ZoneInfo("America/New_York")

PRIOR_SEASON_RULE = (
    "OPERATOR HARD RULE (2026-11-27): no fit, screen, holdout or outcome-based statistic touches a game of the "
    "current NCAAF season. Prior seasons means season <= 2025 AND kickoff before 2026-08-01T00:00:00Z, both "
    "required. Season is the football season (a 2025-season bowl dated January 2026 is prior-season). A source "
    "with no season field gets season_of(kickoff) (kickoff year when the month is July or later, else year - 1) "
    "or the season cross-walked from the v5 replay rows by event id. A missing or unparseable season or kickoff "
    "is refused, never assumed. Every input is read through load_prior_season_jsonl, which drops current-season "
    "rows at parse time; every target-game outcome comes from join_outcomes, which raises "
    "CurrentSeasonOutcomeError on a current-season event; every result JSON carries a prior_season_audit block."
)

# The pinned outcome source: the v5 recheck replay cache (home-perspective margin and total).
OUTCOME_SOURCE = REPO / "data" / "research" / "ncaaf_v7_work" / "v5_replay_rows.jsonl"
OUTCOME_SOURCE_SHA_PREFIX = "68caa21f0fc0f4e3"

LAB_DIR = REPO / "data" / "research" / "ncaaf_lab_261127"
INPUTS_DIR = LAB_DIR / "inputs"

# Never opened: every 2026 play-by-play summary, and the ESPN lines file whose rows are all 2026.
_FORBIDDEN_FILE_NAMES = frozenset({"espn_lines_20261114.jsonl"})


class CurrentSeasonOutcomeError(RuntimeError):
    """A target-game outcome of the current season was requested."""


class PriorSeasonGuardError(ValueError):
    """An input path, row or audit violates the prior-season rule."""


# ================================================================================================ the rule
def parse_kickoff(value: Any) -> datetime | None:
    """A UTC datetime from an ISO timestamp ('2016-08-27T02:00Z', '+00:00', 'Z') or a date ('2016-08-27').

    A date-only value is read as 00:00 UTC of that date. Anything else is None (refused by callers)."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else None
    text = str(value).strip()
    if not text:
        return None
    try:
        if len(text) == 10:
            d = date.fromisoformat(text)
            return datetime(d.year, d.month, d.day, tzinfo=UTC)
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        moment = datetime.fromisoformat(text)
    except ValueError:
        return None
    if moment.tzinfo is None:
        return None
    return moment.astimezone(UTC)


def iso_utc(moment: datetime) -> str:
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def season_of(kickoff: Any) -> int:
    """Football season of a kickoff: its year when the month is July or later, otherwise the year minus 1."""
    moment = parse_kickoff(kickoff)
    if moment is None:
        raise PriorSeasonGuardError(f"unparseable kickoff {kickoff!r}")
    return moment.year if moment.month >= 7 else moment.year - 1


def eastern_date(kickoff: Any) -> str:
    moment = parse_kickoff(kickoff)
    if moment is None:
        raise PriorSeasonGuardError(f"unparseable kickoff {kickoff!r}")
    return moment.astimezone(EASTERN).date().isoformat()


def _season_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    text = str(value).strip()
    if not text:
        return None
    try:
        number = float(text)
    except ValueError:
        return None
    return int(number) if number == int(number) else None


def is_prior_season(season: Any, kickoff: Any) -> bool:
    """True only when season is an integer <= 2025 AND the kickoff parses and is before 2026-08-01Z."""
    s = _season_int(season)
    k = parse_kickoff(kickoff)
    if s is None or k is None:
        return False
    return s <= CURRENT_SEASON - 1 and k < KICKOFF_CUTOFF


# ================================================================================================ path guard
def guard_path(path: str | Path) -> Path:
    """Refuse every path under ``ncaaf_v7/raw/2026`` (or any raw season >= 2026) and the all-2026 lines file."""
    p = Path(path)
    parts = [x.lower() for x in p.resolve().parts] if p.exists() else [x.lower() for x in p.parts]
    if p.name.lower() in _FORBIDDEN_FILE_NAMES:
        raise PriorSeasonGuardError(f"forbidden current-season file: {p}")
    for i, part in enumerate(parts[:-1]):
        if part == "raw" and i > 0 and parts[i - 1] == "ncaaf_v7":
            nxt = parts[i + 1]
            if nxt.isdigit() and int(nxt) >= CURRENT_SEASON:
                raise PriorSeasonGuardError(f"forbidden current-season play-by-play path: {p}")
    return p


def raw_pbp_dir(season: int) -> Path:
    if int(season) >= CURRENT_SEASON:
        raise PriorSeasonGuardError(f"raw play-by-play for season {season} is current-season")
    return guard_path(REPO / "data" / "research" / "ncaaf_v7" / "raw" / str(int(season)))


# ================================================================================================ loaders
def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class LoadAudit:
    path: str
    sha256: str
    season_source: str
    rows_read: int = 0
    rows_kept: int = 0
    rows_dropped_current_season: int = 0
    rows_refused_unverifiable: int = 0
    max_season_kept: int = 0
    max_kickoff_kept: str = ""
    dropped_event_ids: set[str] = field(default_factory=set)  # ids only; never serialised

    def to_json(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "sha256": self.sha256,
            "season_source": self.season_source,
            "rows_read": self.rows_read,
            "rows_kept": self.rows_kept,
            "rows_dropped_current_season": self.rows_dropped_current_season,
            "rows_refused_unverifiable": self.rows_refused_unverifiable,
            "max_season_kept": self.max_season_kept,
            "max_kickoff_kept": self.max_kickoff_kept,
        }


Crosswalk = Mapping[str, tuple[int, str]]  # event id -> (season, kickoff ISO)


def _classify(
    raw: Mapping[str, Any],
    season_key: str | None,
    kickoff_key: str | None,
    event_key: str | None,
    crosswalk: Crosswalk | None,
) -> tuple[str, int | None, datetime | None, str | None]:
    """('keep' | 'drop' | 'refuse', season, kickoff, event id) from the three permitted fields only."""
    eid = None if event_key is None or raw.get(event_key) is None else str(raw.get(event_key))
    cw = crosswalk.get(eid) if (crosswalk is not None and eid is not None) else None
    if kickoff_key is not None:
        kick = parse_kickoff(raw.get(kickoff_key))
    else:
        kick = parse_kickoff(cw[1]) if cw is not None else None
    if season_key is not None:
        if season_key not in raw or _season_int(raw.get(season_key)) is None:
            return "refuse", None, kick, eid  # season field absent or blank on this row
        season = _season_int(raw.get(season_key))
    elif cw is not None:
        season = int(cw[0])
    elif kick is not None:
        season = season_of(kick)
    else:
        season = None
    if (season is not None and season >= CURRENT_SEASON) or (kick is not None and kick >= KICKOFF_CUTOFF):
        return "drop", season, kick, eid  # either field alone marks the row current-season
    if season is None or kick is None:
        return "refuse", season, kick, eid
    if season <= CURRENT_SEASON - 1 and kick < KICKOFF_CUTOFF:
        return "keep", season, kick, eid
    return "drop", season, kick, eid


def iter_prior_season(
    records: Iterable[Mapping[str, Any]],
    audit: LoadAudit,
    season_key: str | None,
    kickoff_key: str | None,
    event_key: str | None = "event_id",
    crosswalk: Crosswalk | None = None,
) -> Iterable[dict[str, Any]]:
    max_kick: datetime | None = None
    for raw in records:
        audit.rows_read += 1
        verdict, season, kick, eid = _classify(raw, season_key, kickoff_key, event_key, crosswalk)
        if verdict == "drop":
            audit.rows_dropped_current_season += 1
            if eid is not None:
                audit.dropped_event_ids.add(eid)
            continue  # the row object is discarded here; only season, kickoff and id were looked at
        if verdict == "refuse":
            audit.rows_refused_unverifiable += 1
            if eid is not None and season is not None and season >= CURRENT_SEASON:
                audit.dropped_event_ids.add(eid)
            continue
        assert season is not None and kick is not None
        audit.rows_kept += 1
        audit.max_season_kept = max(audit.max_season_kept, season)
        if max_kick is None or kick > max_kick:
            max_kick = kick
            audit.max_kickoff_kept = iso_utc(kick)
        yield dict(raw)


def _jsonl_records(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def load_prior_season_jsonl(
    path: str | Path,
    season_key: str | None,
    kickoff_key: str | None,
    *,
    event_key: str | None = "event_id",
    crosswalk: Crosswalk | None = None,
) -> tuple[list[dict[str, Any]], LoadAudit]:
    """Prior-season rows of a JSONL file plus a per-file audit. Current-season rows are dropped at parse time.

    ``season_key`` None -> season from ``crosswalk`` (event id) else ``season_of(kickoff)``; ``kickoff_key`` None
    -> kickoff from ``crosswalk``. A row with a season field present but blank, or with no usable kickoff, is
    refused (counted, never kept)."""
    p = guard_path(path)
    source = (
        "field"
        if season_key is not None
        else ("crosswalk" if crosswalk is not None else "season_of(kickoff)")
    )
    audit = LoadAudit(path=str(p), sha256=file_sha256(p), season_source=source)
    rows = list(iter_prior_season(_jsonl_records(p), audit, season_key, kickoff_key, event_key, crosswalk))
    return rows, audit


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n")


def write_prior_season_copy(
    src: str | Path,
    dst: str | Path,
    season_key: str | None,
    kickoff_key: str | None,
    *,
    event_key: str | None = "event_id",
    crosswalk: Crosswalk | None = None,
) -> dict[str, Any]:
    """Guarded loader, then rewrite: ``dst`` holds only prior-season rows. Returns the audit plus copy sha."""
    rows, audit = load_prior_season_jsonl(
        src, season_key, kickoff_key, event_key=event_key, crosswalk=crosswalk
    )
    out = Path(dst)
    write_jsonl(out, rows)
    payload = audit.to_json()
    payload.update(source_path=payload.pop("path"), source_sha256=payload.pop("sha256"))
    payload.update(copy_path=str(out), copy_sha256=file_sha256(out))
    return payload


def write_prior_season_records_copy(
    records: Iterable[Mapping[str, Any]],
    source_label: str,
    source_sha: str,
    dst: str | Path,
    season_key: str | None,
    kickoff_key: str | None,
    *,
    event_key: str | None = "event_id",
    crosswalk: Crosswalk | None = None,
) -> dict[str, Any]:
    """``write_prior_season_copy`` for records that are not a JSONL file (e.g. a JSON object's per_event map)."""
    source = "field" if season_key is not None else ("crosswalk" if crosswalk is not None else "season_of")
    audit = LoadAudit(path=source_label, sha256=source_sha, season_source=source)
    rows = list(iter_prior_season(records, audit, season_key, kickoff_key, event_key, crosswalk))
    out = Path(dst)
    write_jsonl(out, rows)
    payload = audit.to_json()
    payload.update(source_path=payload.pop("path"), source_sha256=payload.pop("sha256"))
    payload.update(copy_path=str(out), copy_sha256=file_sha256(out))
    return payload


# ================================================================================================ outcome join
def join_outcomes(
    event_ids: Iterable[str],
    *,
    source: str | Path | None = None,
    sha_prefix: str | None = None,
) -> tuple[dict[str, dict[str, float]], dict[str, Any]]:
    """Target-game outcomes (home-perspective margin and total) for prior-season events ONLY.

    Raises CurrentSeasonOutcomeError when any requested id is a current-season event, and KeyError when an id is
    not in the pinned source at all. The audit has n_joined, max_season, max_kickoff_utc, n_current_season (0;
    a hit raises) and the source sha256."""
    src = Path(source) if source is not None else OUTCOME_SOURCE
    prefix = OUTCOME_SOURCE_SHA_PREFIX if sha_prefix is None else sha_prefix
    rows, audit = load_prior_season_jsonl(src, "season", "start_utc")
    if not audit.sha256.startswith(prefix):
        raise PriorSeasonGuardError(f"outcome source sha256 {audit.sha256[:16]} != pinned {prefix}")
    by_id = {str(r["event_id"]): r for r in rows}
    wanted = [str(e) for e in event_ids]
    current = sorted({e for e in wanted if e in audit.dropped_event_ids})
    if current:
        raise CurrentSeasonOutcomeError(
            f"{len(current)} current-season event(s) requested, e.g. {current[:3]}; refused"
        )
    missing = sorted({e for e in wanted if e not in by_id})
    if missing:
        raise KeyError(f"{len(missing)} event id(s) not in the outcome source, e.g. {missing[:3]}")
    out: dict[str, dict[str, float]] = {}
    max_season, max_kick = 0, ""
    for e in dict.fromkeys(wanted):
        r = by_id[e]
        out[e] = {"margin": float(r["margin"]), "total": float(r["total"])}
        max_season = max(max_season, int(r["season"]))
        k = iso_utc(parse_kickoff(r["start_utc"]))  # type: ignore[arg-type]
        max_kick = max(max_kick, k)
    join_audit = {
        "source": str(src),
        "source_sha256": audit.sha256,
        "n_joined": len(out),
        "max_season": max_season,
        "max_kickoff_utc": max_kick,
        "n_current_season": 0,
    }
    return out, join_audit


# ================================================================================================ audits
def prior_season_audit(
    files: Mapping[str, Mapping[str, Any]], outcome_join: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    return {
        "rule": PRIOR_SEASON_RULE,
        "current_season": CURRENT_SEASON,
        "kickoff_cutoff_utc": KICKOFF_CUTOFF_UTC,
        "files": {k: dict(v) for k, v in files.items()},
        "outcome_join": dict(outcome_join)
        if outcome_join is not None
        else {"n_joined": 0, "max_season": 0, "max_kickoff_utc": "", "n_current_season": 0},
    }


def assert_prior_season_audit(audit: Mapping[str, Any]) -> None:
    """Raise PriorSeasonGuardError unless every file and the outcome join stay in prior seasons."""
    cutoff = KICKOFF_CUTOFF_UTC[:10]
    oj = audit.get("outcome_join")
    if oj is None:
        raise PriorSeasonGuardError("prior_season_audit has no outcome_join block")
    if int(oj.get("n_current_season", -1)) != 0:
        raise PriorSeasonGuardError(f"outcome join n_current_season {oj.get('n_current_season')}")
    if int(oj.get("max_season", 9999)) > CURRENT_SEASON - 1:
        raise PriorSeasonGuardError(f"outcome join max_season {oj.get('max_season')}")
    if str(oj.get("max_kickoff_utc", "9999")) >= cutoff:
        raise PriorSeasonGuardError(f"outcome join max_kickoff_utc {oj.get('max_kickoff_utc')}")
    for name, fa in (audit.get("files") or {}).items():
        if int(fa.get("max_season_kept", 9999)) > CURRENT_SEASON - 1:
            raise PriorSeasonGuardError(f"{name}: max_season_kept {fa.get('max_season_kept')}")
        if str(fa.get("max_kickoff_kept", "9999")) >= cutoff:
            raise PriorSeasonGuardError(f"{name}: max_kickoff_kept {fa.get('max_kickoff_kept')}")


# ================================================================================================ ledger
LEDGER_COLUMN_WHITELIST: tuple[str, ...] = (
    "pick_id",
    "model_id",
    "market_type",
    "selection",
    "line",
    "edge",
    "market_probability",
    "status",
    "created_at_utc",
    "event_id",
    "ledger_tier",
    "sport",  # filter column (WHERE sport = 'ncaaf'); not an outcome
)
LEDGER_JSON_WHITELIST: tuple[str, ...] = (
    "market_quote_provenance",
    "market_quote_source",
    "market_quote_timestamp_valid",
    "market_quote_reconstructed",
    "event_start_utc",
    "market_quote_observed_at_utc",
    "market_snapshot_record_id",
)
LEDGER_FORBIDDEN: frozenset[str] = frozenset(
    {
        "result",
        "pnl_units",
        "research_pnl_units",
        "home_score",
        "away_score",
        "probability_clv",
        "settled_at_utc",
        "loss_cause",
        "loss_classification",
        "american_odds",
        "closing_probability",
        "closing_line",
        "closing_american_odds",
        "closing_market_probability",
    }
)
_FORBIDDEN_PREFIXES = ("closing_", "american_odds")


def is_forbidden_ledger_name(name: str) -> bool:
    n = name.strip().lower()
    return n in LEDGER_FORBIDDEN or any(n.startswith(p) or p in n for p in _FORBIDDEN_PREFIXES)


def build_ledger_sql(
    columns: Sequence[str] = LEDGER_COLUMN_WHITELIST,
    json_fields: Sequence[str] = LEDGER_JSON_WHITELIST,
) -> tuple[str, list[str]]:
    """SELECT over whitelisted names only, NCAAF rows of every tier. Raises on any forbidden or unknown name."""
    for name in (*columns, *json_fields):
        if is_forbidden_ledger_name(name):
            raise PriorSeasonGuardError(f"forbidden ledger field requested: {name}")
    for c in columns:
        if c not in LEDGER_COLUMN_WHITELIST:
            raise PriorSeasonGuardError(f"ledger column not whitelisted: {c}")
    for j in json_fields:
        if j not in LEDGER_JSON_WHITELIST:
            raise PriorSeasonGuardError(f"ledger json field not whitelisted: {j}")
    parts = list(columns) + [f"json_extract(decision_payload_json, '$.{j}')" for j in json_fields]
    sql = f"SELECT {', '.join(parts)} FROM ledger_records WHERE sport = ?"
    names = list(columns) + list(json_fields)
    lowered = sql.lower()
    for bad in LEDGER_FORBIDDEN:
        if bad in lowered.replace("decision_payload_json", ""):
            raise PriorSeasonGuardError(f"forbidden name {bad} in generated SQL")
    return sql, names


def connect_ro(db_path: str | Path) -> sqlite3.Connection:
    path = Path(db_path)
    if not path.is_file():
        raise FileNotFoundError(f"sqlite db not found: {path}")
    return sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=10.0)


def ledger_counts(
    ledgers_db: str | Path,
    sport: str = "ncaaf",
    columns: Sequence[str] = LEDGER_COLUMN_WHITELIST,
    json_fields: Sequence[str] = LEDGER_JSON_WHITELIST,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Whitelisted fields of every row of ``sport`` (read-only). Returns (rows, columns_selected)."""
    sql, names = build_ledger_sql(columns, json_fields)
    conn = connect_ro(ledgers_db)
    try:
        fetched = conn.execute(sql, (sport,)).fetchall()
    finally:
        conn.close()
    return [dict(zip(names, rec, strict=True)) for rec in fetched], names


# ================================================================================================ prices
PRICE_GRID: tuple[float, ...] = (0.0, 0.01, 0.02)  # premium over fair, in probability (0, 1, 2 cents)
VERDICT_PREMIUM = 0.01
MAKER_DISCOUNT = 0.01  # maker reference fill at fair - 1 cent, zero fee ("fill not assured")


def taker_fee(price: float) -> float:
    sys.path.insert(0, str(REPO / "src"))
    from model_prediction.portfolio.auto_buyer_ledger import taker_fee_per_share

    return float(taker_fee_per_share(price))


def verdict_price(fair: float = 0.5, premium: float = VERDICT_PREMIUM) -> dict[str, float]:
    price = fair + premium
    fee = taker_fee(price)
    return {"fair": fair, "premium": premium, "price": price, "fee": fee, "all_in": price + fee}


def roi_at(graded: Sequence[bool], price: float, *, fee: bool = True) -> float | None:
    """Mean return per unit staked buying at ``price`` (+ taker fee when ``fee``), flat stake, pushes excluded."""
    if not graded:
        return None
    cost = price + (taker_fee(price) if fee else 0.0)
    return sum((1.0 / cost if won else 0.0) - 1.0 for won in graded) / len(graded)


# ================================================================================================ hashing, split
def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def canonical_sha256(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def split_boundaries(
    dates: Sequence[str], train_fraction: float = 0.60, validation_fraction: float = 0.20
) -> dict[str, Any]:
    """Game-weighted complete-date boundaries: train ends on the first date whose cumulative game count reaches
    60% of games, validation on the first reaching 80%. Takes dates only (one per game); never an outcome."""
    if not dates:
        raise ValueError("no dates")
    for d in dates:
        date.fromisoformat(d)  # a date string, nothing else
    counts: dict[str, int] = {}
    for d in dates:
        counts[d] = counts.get(d, 0) + 1
    ordered = sorted(counts)
    n = len(dates)
    t_goal, v_goal = train_fraction * n, (train_fraction + validation_fraction) * n
    cum, train_end, val_end = 0, None, None
    for d in ordered:
        cum += counts[d]
        if train_end is None and cum >= t_goal:
            train_end = d
        if val_end is None and cum >= v_goal:
            val_end = d
    assert train_end is not None and val_end is not None
    if val_end == train_end:
        raise ValueError("degenerate split")
    n_train = sum(c for d, c in counts.items() if d <= train_end)
    n_val = sum(c for d, c in counts.items() if train_end < d <= val_end)
    return {
        "method": "game_weighted_complete_eastern_dates_60_20_20",
        "train_end_date": train_end,
        "validation_end_date": val_end,
        "holdout_start_after": val_end,
        "n_games": n,
        "n_train": n_train,
        "n_validation": n_val,
        "n_holdout": n - n_train - n_val,
        "first_date": ordered[0],
        "last_date": ordered[-1],
    }


def window_of(eastern: str, bounds: Mapping[str, Any]) -> str:
    if eastern <= bounds["train_end_date"]:
        return "train"
    return "validation" if eastern <= bounds["validation_end_date"] else "holdout"


# ================================================================================================ rendering
def assert_no_american_odds(text: str) -> None:
    """Refuse a signed three-digit price token (e.g. -110, +120) anywhere in rendered output."""
    import re

    hit = re.search(r"(?<![\w.])[+-][1-9]\d{2}(?![\d.%])", text)
    if hit:
        raise PriorSeasonGuardError(f"signed three-digit price token in output: {hit.group(0)!r}")


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


def write_result_json(path: Path, obj: Mapping[str, Any]) -> None:
    """Every result writer: assert the prior_season_audit, then write."""
    audit = obj.get("prior_season_audit")
    if audit is None:
        raise PriorSeasonGuardError("result JSON without prior_season_audit")
    assert_prior_season_audit(audit)
    write_json(path, obj)


def kickoff_index(
    path: str | Path, season_key: str | None, kickoff_key: str, event_key: str = "event_id"
) -> dict[str, tuple[int, str]]:
    """event id -> (season, kickoff) over EVERY row, reading only the three permitted fields (no outcome or other
    field is kept). Used to classify sources that lack a kickoff or a season; current-season ids are included so
    their rows are classified as dropped rather than refused."""
    out: dict[str, tuple[int, str]] = {}
    for raw in _jsonl_records(guard_path(path)):
        eid, kick = raw.get(event_key), parse_kickoff(raw.get(kickoff_key))
        if eid is None or kick is None:
            continue
        season = _season_int(raw.get(season_key)) if season_key is not None else season_of(kick)
        if season is not None:
            out.setdefault(str(eid), (season, iso_utc(kick)))
    return out


__all__ = [
    "CURRENT_SEASON",
    "KICKOFF_CUTOFF_UTC",
    "PRICE_GRID",
    "PRIOR_SEASON_RULE",
    "VERDICT_PREMIUM",
    "CurrentSeasonOutcomeError",
    "PriorSeasonGuardError",
    "assert_no_american_odds",
    "assert_prior_season_audit",
    "build_ledger_sql",
    "canonical_sha256",
    "eastern_date",
    "guard_path",
    "is_prior_season",
    "join_outcomes",
    "ledger_counts",
    "load_prior_season_jsonl",
    "prior_season_audit",
    "season_of",
    "split_boundaries",
    "verdict_price",
    "write_prior_season_copy",
]
