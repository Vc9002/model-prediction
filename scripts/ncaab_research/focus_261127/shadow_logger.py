"""NCAAB SHADOW LOGGER for ncaab-research-model-261127 (quick 261127-ncaab-focus). Research only.

Standalone and read-only: NOT part of cli/daily.py, NOT scheduled. Each run captures ONE decision time T first, then
reads only what existed at T (ledger rows created <= T, archived Polymarket snapshots observed <= T, local box
history of Eastern days before T's day) and, for every NCAAB game and market with a served row whose game has NOT
started at T (spread ncaab-spread-v7 from 2026-11-21, total ncaab-total-v6, moneyline ncaab-moneyline-v7m), appends
one row to outputs/ncaab/focus_261127/shadow_log.jsonl with:

    the research model (mean, SD, P at the line, NO_CALL reason), the served model, the pinned shadow candidates
    (total served + A1 shift -1.79, V10 beta, M6 moneyline = the research moneyline, Polymarket-implied centre + k,
    the unshrunk-SD sensitivity), the control (served p), the real two-sided ask at T with its snapshot time, and the
    bets each source makes under the fixed rule (p - ask - fee >= 0) and the pinned rule.

Idempotent and append-only: one row per (ledger event_id, market); a key already in the log is never rewritten, and
a row is written only if its game still has not started at write time. Fail closed: missing identity, features,
quote or PIT spread line -> a NO_CALL_* reason on the row (still logged, never guessed).

    python scripts/ncaab_research/focus_261127/shadow_logger.py            # append for every pre-tip key now
    python scripts/ncaab_research/focus_261127/shadow_logger.py --dry-run  # print, write nothing
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import compare
import focus_common as c
import frame
import model
import numpy as np
import pandas as pd

fw, fp, core = c.fw, c.fp, c.core
LOG = c.OUT / "shadow_log.jsonl"
SOURCES = {  # name -> probability column (home / over / home win)
    "research": "p_r",
    "control_served": "p_served",
    "research_unshrunk": "p_r_unshrunk",
    "a1_shift": "p_a1",
    "v10_beta": "p_v10",
    "pm_centre_k": "p_centre_k",
}


def logged_keys(path: Path = LOG) -> set[tuple[str, str]]:
    return {(str(r["event_id"]), r["market_type"]) for r in c.read_jsonl(path)}


def team_ids() -> dict[str, set[str]]:
    """ESPN team name -> team ids from every local box / player box / ext schedule record (identity only)."""
    out: dict[str, set[str]] = defaultdict(set)
    for base in (fw.SERVING_BOXES, fw.SERVING_PBOXES):
        for d in sorted(p for p in base.iterdir() if p.is_dir()):
            for f in d.glob("*.json"):
                r = json.loads(f.read_bytes())
                for s in ("home", "away"):
                    tid = str((r.get(s) or {}).get("team_id") or "")
                    if tid:
                        out[fw.norm_name(r[s].get("team_name"))].add(tid)
    for evs in fw.load_ext_schedule().values():
        for e in evs:
            for s in ("home", "away"):
                if e.get(f"{s}_team_id"):
                    out[fw.norm_name(e.get(f"{s}_team"))].add(str(e[f"{s}_team_id"]))
    return out


def live_keys(rows: list[dict[str, Any]], archived: set[str], t: datetime) -> list[dict[str, Any]]:
    """Latest served BBO row per (model, event) created <= t whose game starts after t."""
    scope = {m: (mk, since) for m, mk, since in fw.SCOPES}
    best: dict[tuple[str, str], dict[str, Any]] = {}
    for r in rows:
        if r["model_id"] not in scope or not r.get("event_id") or not r.get("event_start_utc"):
            continue
        mk, since = scope[r["model_id"]]
        if str(r["market_type"]).lower() != mk or r.get("market_quote_provenance") != fw.BBO:
            continue
        ct, st = fw.parse_utc(r["created_at_utc"]), fw.parse_utc(r["event_start_utc"])
        if (
            ct > t
            or st <= t
            or (since is not None and ct < fw.parse_utc(since))
            or str(r["event_id"]) in archived
        ):
            continue
        k = (r["model_id"], str(r["event_id"]))
        if k not in best or (ct, str(r["pick_id"])) > (
            fw.parse_utc(best[k]["created_at_utc"]),
            str(best[k]["pick_id"]),
        ):
            best[k] = dict(r)
    return list(best.values())


def build_live(t: datetime, ledger_db: Path, runtime: Path) -> pd.DataFrame:
    import calib

    rows, archived = fw.load_ledger_rows(ledger_db)
    rows = [r for r in rows if fw.parse_utc(r["created_at_utc"]) <= t]  # nothing written after T is visible
    keys = live_keys(rows, archived, t)
    if not keys:
        return pd.DataFrame()
    today = t.astimezone(c.EASTERN).date().isoformat()
    ids = team_ids()
    for k in keys:
        k["no_call"] = None
        k["game_day"] = fw.et_day(k["event_start_utc"])
        k["decision_day"] = today
        fw.served_reproduction(k)
        h, a = (ids.get(fw.norm_name(k.get(s))) or set() for s in ("home_team", "away_team"))
        if len(h) != 1 or len(a) != 1:
            k["no_call"] = k.get("no_call") or "NO_CALL_IDENTITY"
        else:
            k.update(espn_home_team_id=next(iter(h)), espn_away_team_id=next(iter(a)))
        k.update(espn_event_id=f"pm-{k['event_id']}", espn_reversed=False, espn_conference_competition=False)
    df = pd.DataFrame(keys)
    neu = frame.ledger_neutral(ledger_db, df["pick_id"].tolist())
    df["ledger_neutral"] = df["pick_id"].map(neu)
    df.loc[df["ledger_neutral"].isna() & df["no_call"].isna(), "no_call"] = "NO_CALL_NEUTRAL_UNKNOWN"
    df["neutral"] = df["ledger_neutral"].fillna(False).astype(bool)
    df["espn_neutral"] = df["neutral"]
    df["served_created_at_utc"] = df["created_at_utc"]
    df["role"] = "point"
    st = df[df["market_type"].isin(["spread", "total"]) & df["no_call"].isna()].copy()
    if len(st):
        st["decision_iso"] = t.isoformat()
        q = frame.quotes(st, runtime, at="decision_iso")
        df = df.merge(q, on="pick_id", how="left")
        # features with the box history of Eastern days before T's day only (pit_cut at T)
        fpts = st.assign(created_at_utc=t.isoformat())
        yday = (t.astimezone(c.EASTERN).date() - timedelta(days=1)).isoformat()
        f = frame.features(fpts, yday)
        df = df.merge(
            f[["pick_id", *[x for x in f.columns if x != "pick_id" and x not in df.columns]]],
            on="pick_id",
            how="left",
        )
    for col in ("ask_home_over", "ask_away_under", "quote_observed_utc", "quote_age_min"):
        if col not in df:
            df[col] = None
    lines = calib.pit_spread_lines(rows)
    ml = (df["market_type"] == "moneyline").to_numpy()
    df["L"] = np.nan
    df.loc[ml, "L"] = [calib.pit_line_for(lines, e, t.isoformat()) for e in df.loc[ml, "event_id"]]
    df.loc[ml, "mu"] = pd.to_numeric(df.loc[ml, "f_expected_margin"], errors="coerce")
    ps = pd.to_numeric(df["p_serving"], errors="coerce")
    df["p_served"] = np.where(
        ml,
        np.where(df["selection"].str.lower() == "home", ps, 1 - ps),
        pd.to_numeric(df.get("p_home_or_over_served"), errors="coerce"),
    )
    ex = c.daily._ledger_extras(ledger_db, df["pick_id"].tolist())
    df = df.merge(ex, on="pick_id", how="left")
    df["ask"] = pd.to_numeric(df["ask"], errors="coerce")
    df["edge"] = pd.to_numeric(df["edge"], errors="coerce")
    df["decision_utc"] = t.isoformat()
    df["decision_ts"] = t.timestamp()
    df["tip_ts"] = df["event_start_utc"].map(lambda s: fw.parse_utc(s).timestamp())
    # the decision row for predict(): decision time T; the served row's own created_at must predate it
    df["pit"] = [model.pit_check(r, t) for r in df.to_dict("records")]
    ok = df["no_call"].isna() & df["pit"].isna()
    df.loc[df["no_call"].isna() & df["pit"].notna(), "no_call"] = df["pit"]
    if ok.any():
        pr = model.predict_frame(df[ok].reset_index(drop=True))
        for col in pr.columns:
            df.loc[ok, col] = pr[col].to_numpy()
    df = frame.add_shadow_candidates(df)
    df.loc[ml, "p_m6"] = df.loc[ml, "p_r"]
    stale = ~ml & (pd.to_numeric(df["quote_age_min"], errors="coerce").fillna(np.inf) > c.QUOTE_MAX_AGE_MIN)
    df["quote_flag"] = np.where(stale, "STALE_OR_MISSING_QUOTE", None)
    return df


def bets_for(d: pd.DataFrame, pin: dict[str, Any]) -> dict[str, dict[str, dict[str, Any]]]:
    """Per row: each source's bet under the fixed rule and the market's pinned rule (outcome-free)."""
    out: dict[str, dict[str, dict[str, Any]]] = {pid: {} for pid in d["pick_id"]}
    for m in c.MARKETS:
        sub = d[d["market_type"] == m].reset_index(drop=True)
        if not len(sub):
            continue
        rules = {"fixed": compare.FIXED}
        if pin["pinned_rules"].get(m):
            rules["pinned"] = next(x for x in model.rule_grid(m) if x["id"] == pin["pinned_rules"][m])
        for sname, col in SOURCES.items():
            if col not in sub or sub[col].isna().all():
                continue
            for rname, rule in rules.items():
                ah, aa = compare.asks_of(sub)
                s = model.apply_rule(rule, sub[col].to_numpy(float), ah, aa, sub["game_day"].to_numpy())
                for i, pid in enumerate(sub["pick_id"]):
                    if s["side"][i] == 0:
                        continue
                    p, e, a = float(s["p_side"][i]), float(s["edge"][i]), float(s["ask"][i])
                    out[pid][f"{sname}|{rname}"] = {
                        "side": "home_or_over" if s["side"][i] > 0 else "away_or_under",
                        "ask": a,
                        "p_side": p,
                        "edge_raw": e,
                        "edge_after_fee": float(s["edge_after_fee"][i]),
                        "ledger_units": core.ledger_units(p, e, a, sub["model_uncertainty"].iloc[i]),
                    }
    return out


def record(r: dict[str, Any], bets: dict[str, Any], meta: dict[str, Any], logged_at: str) -> dict[str, Any]:
    def g(k: str) -> Any:
        v = r.get(k)
        return None if v is None or (isinstance(v, float) and not np.isfinite(v)) else v

    return {
        "event_id": str(r["event_id"]),
        "market_type": r["market_type"],
        "decision_utc": r["decision_utc"],
        "logged_at_utc": logged_at,
        "tip_utc": r["event_start_utc"],
        "game_day": r["game_day"],
        "home_team": r["home_team"],
        "away_team": r["away_team"],
        "served_model": r["model_id"],
        "served_pick_id": r["pick_id"],
        "served_created_at_utc": r["served_created_at_utc"],
        "served_selection": r["selection"],
        "line_home": g("line_home"),
        "pit_spread_line_home": g("L"),
        "neutral": bool(r["neutral"]),
        "ask_home_over": g("ask_home_over"),
        "ask_away_under": g("ask_away_under"),
        "served_side_ask": g("ask"),
        "quote_observed_utc": g("quote_observed_utc"),
        "quote_age_min": g("quote_age_min"),
        "quote_flag": g("quote_flag"),
        "served": {"mean": g("mu"), "scale": g("scale"), "p_home_or_over_or_home_win": g("p_served")},
        "research": {
            "mean": g("mu_r"),
            "line_anchored_point": g("mu_r_point"),
            "sd": g("sd_r"),
            "p_home_or_over_or_home_win": g("p_r"),
            "no_call": r.get("no_call") or g("no_call_r"),
        },
        "candidates": {
            "a1_shift_p": g("p_a1"),
            "v10_beta_p": g("p_v10"),
            "m6_moneyline_p": g("p_m6"),
            "pm_centre_k_mean": g("mu_centre_k"),
            "pm_centre_k_p": g("p_centre_k"),
            "research_unshrunk_p": g("p_r_unshrunk"),
        },
        "bets": bets,
        "units_stored_served": g("units_stored"),
        **meta,
    }


def run(
    ledger_db: Path,
    runtime: Path,
    dry_run: bool,
    path: Path = LOG,
    now: datetime | None = None,
    clock: Callable[[], datetime] = c.utc_now,
) -> list[dict]:
    t = now or c.utc_now()  # captured FIRST: every input is filtered to <= t
    pin = c.read_json(compare.PIN_PATH)
    meta = {"model_id": c.MODEL_ID, "model_spec_sha256": model.spec_sha(), "rule_pin_sha256": compare.pin_sha(),
            "logger_sha256": fw.sha_file(Path(__file__))}  # fmt: skip
    if meta["model_spec_sha256"] != model.SPEC_STAMP.read_text(encoding="utf-8").split()[0]:
        c.refuse("model spec differs from its stamp")
    d = build_live(t, ledger_db, runtime)
    if not len(d):
        print(f"{t.isoformat()}: no pre-tip served NCAAB rows")
        return []
    done = logged_keys(path)
    d = d[[(str(e), m) not in done for e, m in zip(d["event_id"], d["market_type"], strict=True)]]
    bets = bets_for(d, pin)
    recs = []
    for r in d.to_dict("records"):
        logged_at = clock()
        if fw.parse_utc(r["event_start_utc"]) <= logged_at:
            continue  # tipped while the run was computing: never log a row after its game started
        recs.append(record(r, bets.get(r["pick_id"], {}), meta, logged_at.isoformat()))
    if dry_run:
        for x in recs:
            print(json.dumps(c.clean(x), sort_keys=True, default=str))
    else:
        c.append_jsonl(path, recs)
    print(
        f"decision {t.isoformat()}: {len(recs)} new rows ({'dry run' if dry_run else path}); skipped {len(done)} logged keys"
    )
    return recs


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ledgers-db", default=str(fw.DEFAULT_LEDGER))
    p.add_argument("--runtime-root", default=str(fw.DEFAULT_RUNTIME))
    p.add_argument("--dry-run", action="store_true")
    p.add_argument(
        "--replay-at", help="PIT replay at a past UTC time (always a dry run; plumbing check only)"
    )
    a = p.parse_args(argv)
    if a.replay_at:
        t = fw.parse_utc(a.replay_at)
        run(Path(a.ledgers_db), Path(a.runtime_root), True, now=t, clock=lambda: t)
    else:
        run(Path(a.ledgers_db), Path(a.runtime_root), a.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
