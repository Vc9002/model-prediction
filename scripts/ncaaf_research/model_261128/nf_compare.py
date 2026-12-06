"""Outcome-free ledger coverage, per-pick predictions, the comparison addendum and the one-read guard (quick 261128-64i, T3).

    python nf_compare.py coverage      outcome-free: map the settled NCAAF ledger rows to ESPN games, ask the pinned model for
                                       each logged pick, write compare_coverage.json and pick_predictions_2026.jsonl
    python nf_compare.py addendum      pin the comparison rules and every sha into addendum_compare_261128.json (+ stamp)
    python nf_compare.py verify-pin    check the addendum, the stamp, the committed state and every pinned sha
    python nf_compare.py preflight     outcome-free checks of the read path (files, keys, season-key counts only)
    python nf_compare.py rehearse      run the READ code path on a synthetic ledger and 2024 data, no token, nothing sealed
    python nf_compare.py read          the one read: verify the pin, claim the season-set, load outcomes, write the result

PART (a) of T3 stops after ``addendum``; ``read`` is run later, after an independent review.

Outcome ban (the coverage stage): the ledger is opened read-only with a sqlite authorizer that refuses to read the
``result``, ``pnl_units`` and ``settled_at_utc`` columns, the SELECT is built from the constant tuples below, and every
``$.path`` of the payload is checked against ``PAYLOAD_PATHS``. Outcomes enter in ONE function (``load_ledger_outcomes`` in
``nf_cmpread``) that only a valid ``UnlockToken`` can reach.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sqlite3
import subprocess
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import timedelta
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import nf_common  # sets OPENBLAS_NUM_THREADS before numpy loads
from nf_common import (
    CACHE,
    OUT,
    REPO,
    SEALED_SEASONS,
    SealedError,
    assert_no_american_odds,
    assert_no_outcome_keys,
    canonical_sha256,
    et_date,
    file_sha256,
    iso_utc,
    parse_kickoff,
    read_json,
    write_json,
)

for _p in (
    REPO / "scripts" / "ncaaf_research" / "forward_261127",
    REPO / "scripts" / "ncaaf_research" / "structural_261127",
    REPO / "scripts" / "ncaaf_research" / "baseline_261127",
    REPO / "scripts" / "ncaaf_research" / "feature_lab_261127",
    REPO / "scripts",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import forward_core as fc  # name_match, snapshot_digest, snapshot_contract, orientation (imported unchanged)
import structural as st  # market_family (imported unchanged)

CODE = HERE
ADDENDUM = CODE / "addendum_compare_261128.json"
ADDENDUM_STAMP = CODE / "addendum_compare_261128.sha256"
COVERAGE = OUT / "compare_coverage.json"
PICK_PRED = OUT / "pick_predictions_2026.jsonl"
READ_LOG = OUT / "read_log.jsonl"
RESULT = OUT / "result_261128.json"
REPORT = OUT / "report_261128.md"
SPEC = CODE / "model_spec_261128.json"
SPEC_STAMP = CODE / "model_spec_261128.sha256"
PRED_2025_26 = OUT / "predictions_2025_2026.jsonl"
HARNESS_MODULES = ("nf_compare", "nf_cmpread", "nf_addendum_text")  # enforced at the read
INFORMATIONAL_MODULES = (
    "nf_report",
)  # rendering only: recorded in the addendum, not enforced (a typo fix must not void the pin)
# helpers the harness imports but does not own: their content is pinned too (a silent edit would change a rule)
IMPORTED_HELPERS = {
    "forward_core": REPO / "scripts" / "ncaaf_research" / "forward_261127" / "forward_core.py",
    "structural": REPO / "scripts" / "ncaaf_research" / "structural_261127" / "structural.py",
    "ncaaf_common_261127": REPO / "scripts" / "ncaaf_research" / "ncaaf_common_261127.py",
}

# ================================================================================================ outcome-free ledger select
# The ONLY ledger columns the coverage stage selects. Never: result, pnl_units, settled_at_utc, and none of the payload keys
# that hold scores, results, closes or research scoring (home_score, away_score, result, pnl_units, closing_*,
# probability_clv, research_*, loss_*, corrective_action, void_reason, settled_at_utc).
COVERAGE_COLUMNS: tuple[str, ...] = (
    "pick_id",
    "ledger_tier",
    "model_id",
    "event_id",
    "event_start_utc",
    "market_type",
    "selection",
    "line",
    "units",
    "market_probability",
    "model_probability",
    "edge",
    "created_at_utc",
    "status",
)
PAYLOAD_PATHS: tuple[str, ...] = (
    "market_quote_provenance",
    "market_quote_source",
    "market_quote_timestamp_valid",
    "market_quote_reconstructed",
    "market_snapshot_record_id",
    "market_snapshot_archive_path",
    "canonical_home_team_name",
    "canonical_away_team_name",
    "sportsbook",
)
# Paths read from the ledger's FEATURE payload (a different column): the decision-time neutral-site flag the production
# system logged at created_at_utc (a feature, not an outcome). Operator decision 2026-11-28 (third pre-game neutral source).
FEATURE_PATHS: tuple[str, ...] = ("features.is_neutral_site",)
JSON_COLUMN_PATHS = {"decision_payload_json": PAYLOAD_PATHS, "feature_payload_json": FEATURE_PATHS}
BANNED_COLUMNS = frozenset({"result", "pnl_units", "settled_at_utc"})
# any of these words anywhere in a coverage SQL text is refused (the payload paths cannot be seen by the authorizer)
BANNED_SQL_WORDS = (
    "result",
    "pnl_units",
    "settled_at_utc",
    "closing_",
    "home_score",
    "away_score",
    "research_",
    "probability_clv",
    "loss_cause",
    "loss_classification",
    "corrective_action",
    "void_reason",
    "ledger_events",
    "american_odds",
)
SQLITE_READ = 20


class OutcomeSelectError(PermissionError):
    """The coverage stage tried to read an outcome column or payload key."""


def coverage_sql(
    columns: Sequence[str] = COVERAGE_COLUMNS,
    paths: Sequence[str] = PAYLOAD_PATHS,
    feature_paths: Sequence[str] = FEATURE_PATHS,
) -> str:
    cols = ", ".join(columns)
    pay = ", ".join(f"json_extract(decision_payload_json, '$.{p}') AS p_{p}" for p in paths)
    feat = ", ".join(
        f"json_extract(feature_payload_json, '$.{p}') AS f_{p.replace('.', '_')}" for p in feature_paths
    )
    return (
        f"SELECT {cols}, {pay}, {feat} FROM ledger_records "
        "WHERE sport = 'ncaaf' AND status = 'settled' AND event_start_utc >= '2026-08-29' ORDER BY ledger_tier, pick_id"
    )


_JSON_EXTRACT = re.compile(r"json_extract\(\s*([a-z_]+)\s*,\s*'\$\.([a-z0-9_.]+)'\s*\)")


def assert_outcome_free_sql(sql: str) -> None:
    """Refuse a banned outcome name anywhere, any JSON path outside the per-column whitelist, and any mention of a payload
    column outside a whitelisted json_extract (a bare ``feature_payload_json`` would hand over the whole payload)."""
    low = sql.lower()
    for word in BANNED_SQL_WORDS:
        if word in low:
            raise OutcomeSelectError(f"coverage SQL mentions banned outcome name {word!r}")
    for col, path in _JSON_EXTRACT.findall(low):
        if path not in JSON_COLUMN_PATHS.get(col, ()):
            raise OutcomeSelectError(f"coverage SQL reads payload path {col}.{path!r} outside the whitelist")
    if "payload_json" in _JSON_EXTRACT.sub("", low):
        raise OutcomeSelectError("coverage SQL mentions a payload column outside a whitelisted json_extract")
    if low.count("$.") != len(_JSON_EXTRACT.findall(low)):
        raise OutcomeSelectError("coverage SQL has a JSON path outside json_extract(column, '$.path')")


def _authorizer(action: int, arg1: str | None, arg2: str | None, _db: str | None, _src: str | None) -> int:
    if action == SQLITE_READ and (
        str(arg2).lower() in BANNED_COLUMNS or str(arg1).lower() == "ledger_events"
    ):
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def connect_ledger_outcome_free(db: Path) -> sqlite3.Connection:
    """Read-only connection whose authorizer refuses the outcome columns (denied reads raise ``sqlite3.DatabaseError``)."""
    con = sqlite3.connect(f"{Path(db).resolve().as_uri()}?mode=ro", uri=True, timeout=10.0)
    con.set_authorizer(_authorizer)
    return con


def read_coverage_rows(
    db: Path,
    *,
    columns: Sequence[str] = COVERAGE_COLUMNS,
    paths: Sequence[str] = PAYLOAD_PATHS,
    feature_paths: Sequence[str] = FEATURE_PATHS,
) -> list[dict[str, Any]]:
    sql = coverage_sql(columns, paths, feature_paths)
    assert_outcome_free_sql(sql)
    con = connect_ledger_outcome_free(db)
    try:
        cur = con.execute(sql)
        names = [d[0] for d in cur.description]
        return [dict(zip(names, rec, strict=True)) for rec in cur.fetchall()]
    finally:
        con.close()


def row_key(r: Mapping[str, Any]) -> str:
    """The table's primary key is (pick_id, ledger_tier): pin and join on the pair, never pick_id alone."""
    return f"{r['ledger_tier']}|{r['pick_id']}"


# ================================================================================================ schedule facts (no scores)
def load_schedule_facts() -> dict[str, dict[str, Any]]:
    """event_id -> names, ids and neutral flag from the frozen snapshot's games rows, projected at parse time so no score
    leaves this function (the snapshot record is dropped after the projection)."""
    records, _ = nf_frame_load_records()
    out: dict[str, dict[str, Any]] = {}
    for r in records:
        if r.get("k") != "g":
            continue
        out[str(r["event_id"])] = {
            "home_name": r.get("home_team"),
            "away_name": r.get("away_team"),
            "home_team_id": r.get("home_team_id"),
            "away_team_id": r.get("away_team_id"),
            "start_utc": r.get("event_start_utc"),
            "neutral": r["is_neutral_site"] if isinstance(r.get("is_neutral_site"), bool) else None,
        }
    return out


def nf_frame_load_records() -> tuple[list[dict[str, Any]], str]:
    from nf_frame import load_records

    return load_records()


NEUTRAL_SOURCE = "games_jsonl_is_neutral_site"
LEDGER_NEUTRAL_SOURCE = "ledger_payload_features_is_neutral_site"
LEDGER_NEUTRAL_KEY = "f_features_is_neutral_site"


def parse_flag(value: Any) -> bool | None:
    """A neutral flag as a real bool: a bool, or the text 'True' / 'False' the ledger payload stores; anything else is unknown."""
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower() if value is not None else ""
    return {"true": True, "false": False}.get(text)


def resolve_neutral(games_flag: Any, ledger_value: Any) -> dict[str, Any]:
    """Neutral flag of a pick: the games-table flag when present (source games_jsonl_is_neutral_site), else the ledger row's own
    decision-time payload flag (ledger_payload_features_is_neutral_site, logged by the production system at created_at_utc),
    else unknown (NO_CALL_NEUTRAL_UNKNOWN downstream). When both exist and disagree the games table wins and the
    disagreement is flagged for the counts."""
    g = parse_flag(games_flag)
    f = parse_flag(ledger_value)
    if g is not None:
        return {
            "neutral_site": g,
            "neutral_source": NEUTRAL_SOURCE,
            "neutral_disagreement": f is not None and f != g,
        }
    if f is not None:
        return {"neutral_site": f, "neutral_source": LEDGER_NEUTRAL_SOURCE, "neutral_disagreement": False}
    return {"neutral_site": None, "neutral_source": NEUTRAL_SOURCE, "neutral_disagreement": False}


# ================================================================================================ mapping and orientation
def map_event(row: Mapping[str, Any], game: Any, facts: Mapping[str, Any] | None) -> dict[str, Any]:
    """Orientation of a ledger row against the ESPN game of the same event id. Returns ``status`` one of
    ``agree`` / ``reversed`` / ``unverified_no_names`` / ``name_mismatch`` / ``ambiguous``, the frame-oriented selection
    and the ET-date / kickoff comparison. A selection is mapped by TEAM, never by the ledger's home/away label."""
    out: dict[str, Any] = {}
    kick_ledger = parse_kickoff(row.get("event_start_utc"))
    out["et_date_ledger"] = None if kick_ledger is None else et_date(kick_ledger)
    out["et_date_frame"] = game.et
    out["et_date_differs"] = out["et_date_ledger"] != game.et
    out["kickoff_differs"] = kick_ledger is None or kick_ledger != game.kickoff
    lh, la = row.get("p_canonical_home_team_name"), row.get("p_canonical_away_team_name")
    fh = (facts or {}).get("home_name")
    fa = (facts or {}).get("away_name")
    if not (lh and la and fh and fa):
        out["orientation"] = "unverified_no_names"
        out["frame_selection"] = None
        return out
    straight = fc.name_match(str(lh), str(fh)) and fc.name_match(str(la), str(fa))
    swapped = fc.name_match(str(lh), str(fa)) and fc.name_match(str(la), str(fh))
    if straight and swapped:
        # shared mascot tokens ("Owls", "Tigers") match both ways: the full ESPN names decide when exactly one order is equal
        eq_straight = _norm(lh) == _norm(fh) and _norm(la) == _norm(fa)
        eq_swapped = _norm(lh) == _norm(fa) and _norm(la) == _norm(fh)
        if eq_straight != eq_swapped:
            straight, swapped = eq_straight, eq_swapped
    if straight and swapped:
        out["orientation"] = "ambiguous"
    elif straight:
        out["orientation"] = "agree"
    elif swapped:
        out["orientation"] = "reversed"
    else:
        out["orientation"] = "name_mismatch"
    sel = str(row["selection"]).lower()
    if out["orientation"] in ("agree", "reversed"):
        if sel in ("over", "under"):
            out["frame_selection"] = sel
        elif sel in ("home", "away"):
            flip = {"home": "away", "away": "home"}
            out["frame_selection"] = sel if out["orientation"] == "agree" else flip[sel]
        else:
            out["frame_selection"] = None
    else:
        out["frame_selection"] = None
    return out


def _norm(name: Any) -> str:
    return " ".join(str(name).lower().split())


def opposite_contract(market: str, selection: str, line: float | None) -> tuple[str, float | None]:
    """The other side of a contract: spread other team at -line, total the other side at the same line, moneyline the other team."""
    if market == "total":
        return ("under" if selection == "over" else "over", line)
    other = "away" if selection == "home" else "home"
    if market == "moneyline":
        return (other, None)
    return (other, None if line is None else -float(line))


def price_labels(row: Mapping[str, Any], snap_ok: bool | None) -> dict[str, str]:
    """The logged provenance triple verbatim (the cell key) and the pinned rule label it maps to. Nothing is derived from
    price == model probability: no logged row carries a model_opinion label."""
    prov = row.get("p_market_quote_provenance") or ""
    src = row.get("p_market_quote_source") or ""
    book = row.get("p_sportsbook") or ""
    logged = f"{prov or '(empty)'}|{src or '(empty)'}|{book or '(empty)'}"
    if prov == "decision_time_executable_quote" and src == "polymarket_us":
        rule = (
            "executable_quote_not_checked"
            if snap_ok is None
            else ("archived_two_sided_bbo" if snap_ok else "executable_quote_snapshot_unrecovered")
        )
    elif prov == "" and book == "espn_consensus":
        rule = "indicative_slate"
    elif prov == "espn_consensus_indicative":
        rule = "espn_consensus"
    else:
        rule = "other_logged"
    return {"provenance_logged": logged, "provenance_rule_label": rule}


FULL_FAMILIES = ("moneyline:full", "spread:full", "total:full")
ASK_TOL = 0.006  # the stored market_probability is the snapshot ask passed through a rounding conversion


def snapshot_info(
    row: Mapping[str, Any],
    frame_selection: str,
    frame_home: str,
    frame_away: str,
    snap: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Executable-quote facts from the row's archived two-sided BBO record: identity, orientation, full-game family and the
    other side's executable ask. Everything is fail-closed: any doubt makes the opposite side ineligible."""
    out: dict[str, Any] = {"snapshot_found": snap is not None, "opp_eligible": False, "opp_reason": None}
    if snap is None:
        out["opp_reason"] = "no_snapshot"
        return out
    market = str(row["market_type"]).lower()
    mp = float(row["market_probability"])
    fam = st.market_family(str(snap.get("market_slug") or ""), str(snap.get("market_type") or ""))[0]
    out["family"] = fam
    out["snap_market_type"] = snap.get("market_type")
    r = {
        "home_name": frame_home,
        "away_name": frame_away,
        "market_type": market,
        "selection": frame_selection,
        "line": row.get("line"),
    }
    sides = [
        s
        for s in ("long", "short")
        if (snap.get(s) or {}).get("ask") is not None and abs(float(snap[s]["ask"]) - mp) <= ASK_TOL
    ]
    if not sides:
        out["opp_reason"] = "ask_unrecovered"
        return out
    info = {s: fc.snapshot_contract(r, snap, s) for s in sides}
    agree = [s for s in sides if fc.orientation(r, info[s].get("contract")) == "agree"]
    side = agree[0] if agree else min(sides, key=lambda s: abs(float(snap[s]["ask"]) - mp))
    out["identity"] = info[side].get("identity")
    out["orientation"] = (
        fc.orientation(r, info[side].get("contract")) if out["identity"] == "match" else "n/a"
    )
    out["ask_same"] = float(snap[side]["ask"])
    out["snap_side"] = side
    other = "short" if side == "long" else "long"
    out["ask_opp"] = None if (snap.get(other) or {}).get("ask") is None else float(snap[other]["ask"])
    if str(snap.get("market_type") or "").lower() != market:
        out["opp_reason"] = "market_type_differs"
    elif fam not in FULL_FAMILIES:
        out["opp_reason"] = "not_full_game_family"
    elif out["identity"] != "match":
        out["opp_reason"] = f"identity_{out['identity']}"
    elif out["orientation"] != "agree":
        out["opp_reason"] = f"orientation_{out['orientation']}"
    elif out["ask_opp"] is None or not (0.0 < out["ask_opp"] < 1.0):
        out["opp_reason"] = "other_side_ask_missing"
    else:
        want = opposite_contract(
            market, frame_selection, None if row.get("line") is None else float(row["line"])
        )
        got = fc.snapshot_contract(r, snap, other).get("contract")
        if (
            got is None
            or got[0] != want[0]
            or (want[1] is not None and (got[1] is None or abs(got[1] - want[1]) > 1e-6))
        ):
            out["opp_reason"] = "other_side_contract_not_the_complement"
        else:
            out["opp_eligible"] = True
            out["opp_selection"], out["opp_line"] = want
    return out


def load_snapshot_records(runtime: Path, wanted: Mapping[str, set[str]]) -> dict[str, dict[str, Any]]:
    """digest -> snapshot record for the wanted archive dates (one pass per date file)."""
    found: dict[str, dict[str, Any]] = {}
    for date, ids in sorted(wanted.items()):
        path = runtime / "odds" / "ncaaf" / date / "polymarket_snapshots.jsonl"
        if not path.is_file():
            continue
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                snap = json.loads(line)
                d = fc.snapshot_digest(snap)
                if d in ids:
                    found[d] = snap
    return found


def archive_date(path: Any) -> str:
    return Path(str(path or "").replace("\\", "/")).parent.name


# ================================================================================================ coverage
def season_cutoff(frame: Any) -> str:
    """Latest 2026 kickoff that is final in the frozen frame (a boolean, no score)."""
    ks = [g.kickoff for g in frame.games if g.season == 2026 and g.final]
    return iso_utc(max(ks))


def build_requests(
    rows: Sequence[Mapping[str, Any]],
    frame: Any,
    facts: Mapping[str, Mapping[str, Any]],
    snaps: Mapping[str, Mapping[str, Any]],
    cutoff: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(coverage rows, pick requests). One coverage row per ledger row, in the ledger's key order."""
    cut = parse_kickoff(cutoff)
    cov: list[dict[str, Any]] = []
    reqs: list[dict[str, Any]] = []
    for r in rows:
        eid = str(r["event_id"] or "")
        market = str(r["market_type"]).lower()
        c: dict[str, Any] = {
            "key": row_key(r),
            "pick_id": r["pick_id"],
            "ledger_tier": r["ledger_tier"],
            "model_id": r["model_id"],
            "event_id": eid,
            "event_start_utc": r["event_start_utc"],
            "market": market,
            "selection": str(r["selection"]).lower(),
            "line": r["line"],
            "units": r["units"],
            "ask": r["market_probability"],
            "logged_model_probability": r["model_probability"],
            "logged_edge": r["edge"],
            "created_at_utc": r["created_at_utc"],
            "status_at_pin": r["status"],
        }
        c.update(price_labels(r, snap_ok=None))
        game = frame.by_id.get(eid)
        kick = parse_kickoff(r["event_start_utc"])
        if kick is not None and cut is not None and kick > cut:
            c["map_status"] = "UNMAPPED_after_cutoff"
        elif game is None:
            c["map_status"] = "UNMAPPED_no_frame_game"
        else:
            m = map_event(r, game, facts.get(eid))
            c.update(m)
            c["map_status"] = {
                "agree": "mapped",
                "reversed": "mapped_reversed",
                "unverified_no_names": "UNMAPPED_unverified_no_names",
                "name_mismatch": "UNMAPPED_name_mismatch",
                "ambiguous": "UNMAPPED_ambiguous",
            }[m["orientation"]]
            if m["et_date_differs"] and c["map_status"].startswith("mapped"):
                c["map_status"] = "UNMAPPED_et_date_differs"
        c["mapped"] = c["map_status"] in ("mapped", "mapped_reversed")
        if not c["mapped"]:
            cov.append(c)
            continue
        fe = facts.get(eid) or {}
        snap = snaps.get(str(r.get("p_market_snapshot_record_id") or ""))
        c["snapshot"] = snapshot_info(
            r, c["frame_selection"], str(fe.get("home_name")), str(fe.get("away_name")), snap
        )
        ok = bool(c["snapshot"].get("snapshot_found")) and c["snapshot"].get("ask_same") is not None
        c.update(price_labels(r, snap_ok=ok))
        fam = c["snapshot"].get("family")
        if r.get("p_market_snapshot_record_id") and fam is not None and fam not in FULL_FAMILIES:
            c["map_status"] = "EXCLUDED_not_full_game_family"
            c["mapped"] = False
            cov.append(c)
            continue
        nres = resolve_neutral((facts.get(eid) or {}).get("neutral"), r.get(LEDGER_NEUTRAL_KEY))
        neutral = nres["neutral_site"]
        c["neutral_site"] = neutral
        c["neutral_source_used"] = nres["neutral_source"] if neutral is not None else "none"
        c["neutral_disagreement"] = nres["neutral_disagreement"]
        reqs.append(
            {
                "pick_id": c["key"],
                "event_id": eid,
                "event_start_utc": r["event_start_utc"],
                "home_id": game.home_id,
                "away_id": game.away_id,
                "home_name": fe.get("home_name"),
                "away_name": fe.get("away_name"),
                "neutral_site": neutral,
                "neutral_source": nres["neutral_source"],
                "created_at_utc": r["created_at_utc"],
                "market": market,
                "selection": c["frame_selection"],
                "line": None if r["line"] is None else float(r["line"]),
                "season": game.season,
                "week": game.week,
                "postseason": game.postseason,
            }
        )
        cov.append(c)
    return cov, reqs


def timestamp_audit(preds: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Every predicted pick: max admitted kickoff + 5 h <= T_row <= created_at_utc, and the admitted game's ET date is
    earlier than the pick game's. T_row is printed at second precision (microseconds truncated), so 1 s of slack on the first leg."""
    checked = violations = 0
    bad: list[dict[str, Any]] = []
    for p in preds:
        if p.get("no_call") is not None or p.get("max_admitted_kickoff") is None:
            continue
        checked += 1
        t_row = parse_kickoff(p["T_row"])
        created = parse_kickoff(p["created_at_utc"])
        last = parse_kickoff(p["max_admitted_kickoff"])
        ok = (
            t_row is not None
            and created is not None
            and last is not None
            and last + timedelta(hours=5) <= t_row + timedelta(seconds=1)
            and t_row <= created
            and et_date(last) < p["et_date"]
        )
        if not ok:
            violations += 1
            bad.append(
                {
                    "pick": p.get("pick_id"),
                    "T_row": p.get("T_row"),
                    "max_admitted_kickoff": p.get("max_admitted_kickoff"),
                }
            )
    return {"checked": checked, "violations": violations, "violating": bad[:10]}


def attach_predictions(cov: list[dict[str, Any]], preds: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One output row per coverage row: the coverage facts plus the model's prediction fields (outcome-free)."""
    by_key = {p["pick_id"]: p for p in preds}
    out: list[dict[str, Any]] = []
    keep = (
        "no_call",
        "p_win",
        "p_push",
        "p_nopush",
        "p_nopush_cal_close_anchored",
        "cal_in_fitted_range_cal_close_anchored",
        "T_row",
        "T_G",
        "created_after_decision_day",
        "game_class",
        "neutral",
        "min_gp",
        "n_admitted",
        "max_admitted_kickoff",
        "mu_margin",
        "mu_total",
        "spec_sha256",
        "model_id",
    )
    for c in cov:
        row = dict(c)
        p = by_key.get(c["key"])
        if p is not None:
            for k in keep:
                row["new_" + k if k in ("no_call", "model_id", "game_class", "neutral") else k] = p.get(k)
        out.append(row)
    return out


def summarize(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Outcome-free counts: tier x model x market x provenance, mapping status, NO_CALL reasons, opposite-side availability."""
    cells: Counter = Counter()
    mapping: Counter = Counter()
    no_call: Counter = Counter()
    opp: Counter = Counter()
    reversed_rows = 0
    neutral_src: Counter = Counter()
    for r in rows:
        key = "|".join((r["ledger_tier"], str(r["model_id"]), r["market"], r["provenance_rule_label"]))
        cells[key] += 1
        mapping[f"{r['ledger_tier']}|{r['map_status']}"] += 1
        if r["map_status"] == "mapped_reversed":
            reversed_rows += 1
        if r.get("mapped"):
            neutral_src[f"{r['ledger_tier']}|{r.get('neutral_source_used')}"] += 1
            neutral_src[f"{r['ledger_tier']}|disagreement_games_table_vs_ledger_flag"] += int(
                bool(r.get("neutral_disagreement"))
            )
            reason = r.get("new_no_call") or "predicted"
            no_call[f"{r['ledger_tier']}|{r['market']}|{reason}"] += 1
            snap = r.get("snapshot") or {}
            opp[
                f"{r['ledger_tier']}|{r['market']}|{r['provenance_rule_label']}|"
                + ("eligible" if snap.get("opp_eligible") else str(snap.get("opp_reason")))
            ] += 1
    return {
        "counts_tier_model_market_provenance": dict(sorted(cells.items())),
        "mapping_status_by_tier": dict(sorted(mapping.items())),
        "reversed_rows": reversed_rows,
        "neutral_source_by_tier": dict(sorted(neutral_src.items())),
        "new_model_status_by_tier_market": dict(sorted(no_call.items())),
        "opposite_side_availability": dict(sorted(opp.items())),
    }


def cmd_coverage(_args: argparse.Namespace) -> int:
    import nf_predict
    from nf_frame import load_frame

    runtime = nf_common.runtime_root()
    from model_prediction.runtime_paths import RuntimePaths

    db = RuntimePaths.resolve(require_external_runtime=True).ledgers_db
    rows = read_coverage_rows(db)
    frame = load_frame()
    facts = load_schedule_facts()
    cutoff = season_cutoff(frame)
    wanted: dict[str, set[str]] = {}
    for r in rows:
        rid = r.get("p_market_snapshot_record_id")
        if rid:
            wanted.setdefault(archive_date(r.get("p_market_snapshot_archive_path")), set()).add(str(rid))
    snaps = load_snapshot_records(runtime, wanted)
    cov, reqs = build_requests(rows, frame, facts, snaps, cutoff)
    pr = nf_predict.load_predictor()
    preds = nf_predict.predict_picks(pr, reqs)
    for p in preds:
        assert_no_outcome_keys(p)
    audit = timestamp_audit(preds)
    out_rows = attach_predictions(cov, preds)
    PICK_PRED.parent.mkdir(parents=True, exist_ok=True)
    PICK_PRED.write_text(
        "".join(nf_predict.row_line({k: v for k, v in r.items()}) + "\n" for r in out_rows),
        encoding="utf-8",
        newline="\n",
    )
    for r in out_rows:
        assert_no_outcome_keys(r)
    keys = sorted(r["key"] for r in out_rows)
    doc = {
        "id": "ncaaf-compare-coverage-261128",
        "ledger_columns_selected": list(COVERAGE_COLUMNS),
        "payload_paths_selected": list(PAYLOAD_PATHS),
        "feature_payload_paths_selected": list(FEATURE_PATHS),
        "sql": coverage_sql(),
        "sqlite_authorizer_denies": sorted(BANNED_COLUMNS) + ["ledger_events (table)"],
        "pick_keys_sha256": canonical_sha256(keys),
        "pick_keys": keys,
        "pick_count": len(keys),
        "cutoff_final_2026_kickoff": cutoff,
        "spec_sha256": pr.spec_sha256,
        "predictions_content_sha256": nf_predict.jsonl_content_sha(PICK_PRED),
        "timestamp_audit": audit,
        "neutral_source": f"{NEUTRAL_SOURCE} first, else {LEDGER_NEUTRAL_SOURCE}",
        "snapshot_records_found": len(snaps),
        **summarize(out_rows),
        "sealed_games_2026": sorted(
            g.event_id
            for g in frame.games
            if g.season == 2026 and g.in_universe and g.kickoff <= parse_kickoff(cutoff)
        ),
        "holdout_games_2025": sorted(g.event_id for g in frame.games if g.season == 2025 and g.in_universe),
    }
    assert_no_american_odds(json.dumps(doc))
    write_json(COVERAGE, doc)
    print(
        json.dumps(
            {
                k: doc[k]
                for k in ("pick_count", "pick_keys_sha256", "cutoff_final_2026_kickoff", "timestamp_audit")
            },
            indent=1,
        )
    )
    return 0


# ================================================================================================ addendum, pin, one read
def harness_shas() -> dict[str, str]:
    """Newline-normalised content shas of the harness modules and of the unowned helpers they import."""
    out: dict[str, str] = {}
    for m in (*HARNESS_MODULES, *INFORMATIONAL_MODULES):
        p = CODE / f"{m}.py"
        out[m] = hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    for name, p in IMPORTED_HELPERS.items():
        out[name] = hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    return out


def git(*args: str) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(["git", "--no-optional-locks", *args], cwd=REPO, capture_output=True, check=False)


def committed_clean(rel: str) -> bool:
    """Tracked and equal to HEAD (no diff against the index or the worktree)."""
    if git("ls-files", "--error-unmatch", rel).returncode != 0:
        return False
    return git("diff", "--quiet", "HEAD", "--", rel).returncode == 0


def rel(path: Path) -> str:
    return path.resolve().relative_to(REPO).as_posix()


def addendum_sha(path: Path | None = None) -> str:
    return canonical_sha256(read_json(path or ADDENDUM))


def input_file_shas() -> dict[str, str]:
    """Byte shas of the untracked (git-ignored) data files the read loads: the v5 replay rows and both ESPN lines files. The
    spec pins the lab copy of the lines, not these, so they are pinned here."""
    import nf_cmpread as rd

    paths = {"v5_replay_rows": rd.REPLAY, **{f"espn_lines_{p.stem}": p for p in fc.ESPN_LINES}}
    return {name: file_sha256(Path(p)) for name, p in sorted(paths.items())}


def build_addendum() -> dict[str, Any]:
    import nf_cmpread as rd

    spec = read_json(SPEC)
    cov = read_json(COVERAGE)
    return rd.addendum_document(
        spec_sha=read_stamp(SPEC_STAMP),
        spec=spec,
        code_sha=spec["code"]["code_sha"],
        predictions_2025_2026_sha=_pred_sha(PRED_2025_26),
        pick_predictions_sha=_pred_sha(PICK_PRED),
        coverage_sha=canonical_sha256(cov),
        pick_keys_sha=cov["pick_keys_sha256"],
        cutoff=cov["cutoff_final_2026_kickoff"],
        harness=harness_shas(),
        input_files=input_file_shas(),
        coverage=cov,
        head=git("rev-parse", "HEAD").stdout.decode().strip(),
    )


def read_stamp(path: Path) -> str:
    return path.read_text(encoding="utf-8").split()[0]


def _pred_sha(path: Path) -> str:
    import nf_predict

    return nf_predict.jsonl_content_sha(path)


def cmd_addendum(_args: argparse.Namespace) -> int:
    doc = build_addendum()
    assert_no_american_odds(json.dumps(doc))
    write_json(ADDENDUM, doc)
    sha = addendum_sha()
    ADDENDUM_STAMP.write_text(f"{sha}  addendum_compare_261128.json\n", encoding="utf-8", newline="\n")
    print(sha)
    return 0


def pin_failures(*, committed_check: bool = True) -> list[str]:
    """Every reason the read must refuse. Empty list = the pin holds."""
    out: list[str] = []
    if not ADDENDUM.exists() or not ADDENDUM_STAMP.exists():
        return ["addendum or stamp missing"]
    sha = addendum_sha()
    if sha != read_stamp(ADDENDUM_STAMP):
        out.append("addendum differs from its stamp")
    a = read_json(ADDENDUM)
    pins = a.get("pins", {})
    try:
        spec_ok = read_stamp(SPEC_STAMP) == pins.get("spec_sha256") and canonical_sha256(
            read_json(SPEC)
        ) == pins.get("spec_sha256")
    except FileNotFoundError:
        spec_ok = False
    if not spec_ok:
        out.append("model spec differs from the addendum pin")
    checks = {
        "coverage_sha256": lambda: canonical_sha256(read_json(COVERAGE)),
        "pick_predictions_content_sha256": lambda: _pred_sha(PICK_PRED),
        "predictions_2025_2026_content_sha256": lambda: _pred_sha(PRED_2025_26),
        "pick_keys_sha256": lambda: read_json(COVERAGE)["pick_keys_sha256"],
    }
    for k, fn in checks.items():
        try:
            if fn() != pins.get(k):
                out.append(f"{k} differs from the addendum pin")
        except FileNotFoundError:
            out.append(f"{k}: file missing")
    try:
        files_now = input_file_shas()
    except FileNotFoundError as exc:
        files_now = {}
        out.append(f"pinned input file missing: {exc}")
    for k, v in pins.get("input_file_shas", {}).items():
        if files_now and files_now.get(k) != v:
            out.append(f"input file {k} differs from the addendum pin")
    now = harness_shas()
    for k, v in pins.get("harness_shas", {}).items():
        if k in INFORMATIONAL_MODULES:
            continue
        if now.get(k) != v:
            out.append(f"harness file {k} differs from the addendum pin")
    if committed_check:
        for p in (
            ADDENDUM,
            ADDENDUM_STAMP,
            COVERAGE,
            PICK_PRED,
            PRED_2025_26,
            SPEC,
            SPEC_STAMP,
            *(CODE / f"{m}.py" for m in HARNESS_MODULES),
        ):
            if not committed_clean(rel(p)):
                out.append(f"{rel(p)} is not committed clean")
    return out


def read_log_rows(path: Path = READ_LOG) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


SEASON_SET = "sealed_2025_2026"


def claim_read(addendum_sha256: str, *, path: Path = READ_LOG, spec_sha: str, head: str, what: str) -> None:
    """Append the one read of the sealed season-set. Keyed on the SEASON-SET, not the addendum sha: a re-pinned addendum
    can never buy a second read. Refuses (``SealedError``) when the set is already logged."""
    from datetime import UTC, datetime

    if any(r.get("season_set") == SEASON_SET for r in read_log_rows(path)):
        raise SealedError(f"the one read of the sealed season-set {SEASON_SET} is already logged; refused")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(
            json.dumps(
                {
                    "season_set": SEASON_SET,
                    "addendum_sha256": addendum_sha256,
                    "spec_sha256": spec_sha,
                    "head": head,
                    "read_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                    "what": what,
                },
                sort_keys=True,
            )
            + "\n"
        )


def issue_token() -> Any:
    """The UnlockToken, only after the whole pin holds (committed, clean, every sha equal) and the spec gate passes."""
    fails = pin_failures()
    if fails:
        raise SealedError("pin guard refused: " + "; ".join(fails))
    return nf_common.UnlockToken(addendum_sha(), issuer=nf_common.issuer())


def cmd_verify_pin(_args: argparse.Namespace) -> int:
    fails = pin_failures()
    print(
        json.dumps(
            {
                "ok": not fails,
                "failures": fails,
                "addendum_sha256": addendum_sha() if ADDENDUM.exists() else None,
            },
            indent=1,
        )
    )
    return 0 if not fails else 1


def cmd_preflight(_args: argparse.Namespace) -> int:
    import nf_cmpread as rd

    rep = rd.preflight()
    print(json.dumps(rep, indent=1, sort_keys=True))
    return 0 if rep["ok"] else 1


def cmd_rehearse(args: argparse.Namespace) -> int:
    import nf_cmpread as rd

    rep = rd.rehearse(out_dir=Path(args.out) if args.out else None, n_games=args.n_games)
    print(json.dumps(rep, indent=1, sort_keys=True)[:4000])
    return 0 if rep["ok"] else 1


def write_result_atomic(res: Mapping[str, Any]) -> None:
    """Write result_261128.json through a temp file and ``os.replace`` (a crash mid-write keeps the previous complete file)."""
    import os

    tmp = RESULT.with_name(RESULT.name + ".tmp")
    write_json(tmp, res)
    os.replace(tmp, RESULT)


def _last_checkpoint() -> dict[str, Any]:
    try:
        return read_json(RESULT)
    except (OSError, ValueError):
        return {}


def cmd_read(_args: argparse.Namespace) -> int:
    import nf_cmpread as rd

    fails = pin_failures()
    if fails:
        print("REFUSED:", "; ".join(fails))
        return 1
    pre = rd.preflight()
    if not pre["ok"]:
        print("REFUSED: preflight failed", json.dumps(pre["failures"]))
        return 1
    token = issue_token()
    spec_sha = read_stamp(SPEC_STAMP)
    claim_read(
        token.addendum_sha,
        spec_sha=spec_sha,
        head=git("rev-parse", "HEAD").stdout.decode().strip(),
        what="ledger outcomes 2026, 2025 holdout and 2026 sealed accuracy, closes, v5 replay",
    )
    try:
        # blocks run in order (ledger comparison first); the result is written atomically after each, so a crash keeps what completed
        res = rd.full_read(token=token, checkpoint=write_result_atomic, preflight_facts=pre.get("facts"))
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as exc:  # noqa: BLE001 - the claim is logged: record the failure, never lose it
        last = _last_checkpoint()
        res = {
            **last,
            "label": "READ",
            "errors": {**last.get("errors", {}), "full_read": f"{type(exc).__name__}: {exc}"},
        }
    write_result_atomic(res)
    print("result written", RESULT)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("coverage")
    sub.add_parser("addendum")
    sub.add_parser("verify-pin")
    sub.add_parser("preflight")
    rp = sub.add_parser("rehearse")
    rp.add_argument("--out", default=None)
    rp.add_argument("--n-games", type=int, default=150)
    sub.add_parser("read")
    args = ap.parse_args(argv)
    return {
        "coverage": cmd_coverage,
        "addendum": cmd_addendum,
        "verify-pin": cmd_verify_pin,
        "preflight": cmd_preflight,
        "rehearse": cmd_rehearse,
        "read": cmd_read,
    }[args.cmd](args)


_ = (math, CACHE, SEALED_SEASONS, file_sha256)  # re-exported for the read module and tests

if __name__ == "__main__":
    raise SystemExit(main())
