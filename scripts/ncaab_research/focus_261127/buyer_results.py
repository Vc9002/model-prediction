"""ACTUAL NCAAB auto-buyer results by Eastern game day (quick 261127-ncaab-focus). Read-only.

Reads the live buyer ledger (``<runtime>/auto_buyer_ledger.jsonl``: real Polymarket orders) and the paper buyer
ledger (``<runtime>/paper_auto_buyer/auto_buyer_ledger.jsonl``) and the current ``auto_buyer_state.json`` cohort list;
never writes any of them. Every NCAAB row is bucketed by the Eastern game day of its tip, by book (live = real money,
paper) and cohort (the paper row's own ``cohort`` tag; live rows carry none, so their label is model / market and the
row's saved edge). Manual exits (``settlement_source = manual_sell``) are reported apart from model results. The fee
is recovered from the ledger's own arithmetic (pnl_usd is net of fee: a loss is -(cost + fee), a win shares - cost - fee).
Reconciliation: each buyer pick_id is looked up in the SQLite ledger (``mode=ro``) and its settled result compared.

    python scripts/ncaab_research/focus_261127/buyer_results.py     # -> outputs/ncaab/focus_261127/buyer_results.json
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import focus_common as c

fw = c.fw
RUNTIME = fw.DEFAULT_RUNTIME
BOOKS = {
    "live": RUNTIME / "auto_buyer_ledger.jsonl",
    "paper": RUNTIME / "paper_auto_buyer" / "auto_buyer_ledger.jsonl",
}
STATE = RUNTIME / "auto_buyer_state.json"
OUT_JSON = c.OUT / "buyer_results.json"


def _ncaab(r: dict[str, Any]) -> bool:
    return str(r.get("sport", "")).upper() == "NCAAB" or str(r.get("model_id", "")).startswith("ncaab")


def _f(x: Any) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0


def fee_of(r: dict[str, Any]) -> float | None:
    """Fee implied by the ledger's own net PnL (None for open rows and manual exits)."""
    if r.get("settlement_source") == "manual_sell" or r.get("status") != "settled":
        return None
    if r.get("fee_usd") is not None:
        return _f(r["fee_usd"])
    cost, pnl, sh = _f(r.get("cost_usd")), _f(r.get("pnl_usd")), _f(r.get("shares"))
    if r.get("result") == "win":
        return round(sh - cost - pnl, 4)
    if r.get("result") == "loss":
        return round(-pnl - cost, 4)
    return None


def load_all(books: dict[str, Path] = BOOKS) -> list[dict[str, Any]]:
    out = []
    for book, path in books.items():
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if not _ncaab(r):
                continue
            cohort = r.get("cohort") or (
                f"{r.get('model_id')}:{r.get('market_type')}:live"
                if book == "live"
                else f"{r.get('model_id')}:legacy_paper"
            )
            out.append({
                "book": book, "real_money": book == "live", "cohort": cohort, "pick_id": r.get("pick_id"),
                "model_id": r.get("model_id"), "market": r.get("market_type"), "selection": r.get("selection"),
                "line": r.get("line"), "event_id": r.get("event_id"), "home_team": r.get("home_team"),
                "away_team": r.get("away_team"), "tip_utc": r.get("event_start_utc"),
                "game_day": fw.et_day(r["event_start_utc"]) if r.get("event_start_utc") else None,
                "executed_at_utc": r.get("executed_at_utc"), "order_state": r.get("order_state"),
                "entry_price": _f(r.get("entry_price")), "shares": _f(r.get("shares")), "cost_usd": _f(r.get("cost_usd")),
                "fee_usd": fee_of(r), "pnl_usd": _f(r.get("pnl_usd")) if r.get("status") == "settled" else 0.0,
                "status": r.get("status"), "result": r.get("result"), "edge": r.get("edge"),
                "manual_exit": r.get("settlement_source") == "manual_sell" or bool(r.get("manual_exit_shares")),
            })  # fmt: skip
    return out


def by_day(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    acc: dict[tuple, dict[str, Any]] = {}
    for r in rows:
        k = (r["book"], r["cohort"], r["game_day"])
        a = acc.setdefault(k, {"book": r["book"], "cohort": r["cohort"], "game_day": r["game_day"], "fills": 0,
                               "cost_usd": 0.0, "fee_usd": 0.0, "pnl_usd": 0.0, "wins": 0, "losses": 0, "open": 0,
                               "manual_exits": 0, "manual_exit_pnl_usd": 0.0, "sum_price_x_shares": 0.0,
                               "shares": 0.0, "real_money": r["real_money"]})  # fmt: skip
        a["fills"] += 1
        a["cost_usd"] += r["cost_usd"]
        a["sum_price_x_shares"] += r["entry_price"] * r["shares"]
        a["shares"] += r["shares"]
        if r["status"] != "settled":
            a["open"] += 1
            continue
        if r["manual_exit"]:
            a["manual_exits"] += 1
            a["manual_exit_pnl_usd"] += r["pnl_usd"]
            continue
        a["fee_usd"] += r["fee_usd"] or 0.0
        a["pnl_usd"] += r["pnl_usd"]
        a["wins"] += int(r["result"] == "win")
        a["losses"] += int(r["result"] == "loss")
    out = []
    for a in sorted(acc.values(), key=lambda x: (x["game_day"] or "", x["book"], x["cohort"])):
        a["avg_price_paid_pct"] = 100 * a["sum_price_x_shares"] / a["shares"] if a["shares"] else None
        settled_cost = a["cost_usd"]
        a["roi_model_settled_pct"] = 100 * a["pnl_usd"] / settled_cost if settled_cost else None
        out.append(a)
    return out


def reconcile(rows: list[dict[str, Any]], db: Path = fw.DEFAULT_LEDGER) -> dict[str, Any]:
    """Each buyer pick_id against the SQLite ledger (read-only): present, and the same settled result."""
    picks = sorted({r["pick_id"] for r in rows if r["pick_id"]})
    if not picks:
        return {"buyer_rows": len(rows)}
    conn = fw._connect_ro(db)
    try:
        q = f"SELECT pick_id, ledger_tier, status, result FROM ledger_records WHERE pick_id IN ({', '.join('?' for _ in picks)})"
        led: dict[str, list[tuple]] = defaultdict(list)
        for pid, tier, st, res in conn.execute(q, picks).fetchall():
            led[pid].append((tier, st, res))
    finally:
        conn.close()
    cats: dict[str, int] = defaultdict(int)
    mism = []
    for r in rows:
        if r["status"] != "settled":
            cats["buyer_open"] += 1
            continue
        lr = led.get(r["pick_id"]) or []
        settled = {str(x[2]).lower() for x in lr if x[1] == "settled" and x[2]}
        tag = "manual_exit_" if r["manual_exit"] else ""
        if not lr:
            cats[tag + "not_in_ledger"] += 1
        elif not settled:
            cats[tag + "ledger_row_unsettled"] += 1
        elif r["result"] in settled:
            cats[tag + "result_agrees"] += 1
        else:
            cats[tag + "result_differs"] += 1
            mism.append(
                {
                    "pick_id": r["pick_id"],
                    "buyer": r["result"],
                    "ledger": sorted(settled),
                    "manual_exit": r["manual_exit"],
                }
            )
    return {"buyer_rows": len(rows), **cats, "differences": mism, "local_finals": grade_local(rows)}


def grade_local(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Independent check: grade each settled non-manual fill at its own line against the local ESPN final."""
    import scoreboard as sb

    fp = c.fp
    out: dict[str, int] = defaultdict(int)
    diffs = []
    by_day: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if r["status"] == "settled" and not r["manual_exit"] and r["game_day"]:
            by_day[r["game_day"]].append(dict(r))
    for day, rs in by_day.items():
        if not (fw.SERVING_BOXES / day).is_dir():
            out["no_local_box_day"] += len(rs)
            continue
        fw.map_espn(rs, sb.schedule_from_boxes(day))
        finals = fw.index_final_scores(day)
        for r in rs:
            rec = finals.get(str(r.get("espn_event_id"))) or {}
            src = rec.get("box") or rec.get("pbox") or {}
            h, a = fw.norm_name(r["home_team"]), fw.norm_name(r["away_team"])
            if h not in src or a not in src:
                out["no_local_final"] += 1
                continue
            hm, tot = src[h] - src[a], src[h] + src[a]
            sel, line = str(r["selection"]).lower(), _f(r["line"])
            if r["market"] == "total":
                v = (tot - line) * (1 if sel == "over" else -1)
            elif r["market"] == "spread":
                v = (hm if sel == "home" else -hm) + line
            else:
                v = hm if sel == "home" else -hm
            g = "push" if v == 0 else ("win" if v > 0 else "loss")
            if g == r["result"]:
                out["agrees"] += 1
            else:
                out["differs"] += 1
                diffs.append(
                    {"pick_id": r["pick_id"], "buyer": r["result"], "local": g, "market": r["market"]}
                )
    _ = fp
    return {**out, "differences": diffs}


def totals(days: list[dict[str, Any]]) -> dict[str, Any]:
    t: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for d in days:
        for k in (
            "fills",
            "cost_usd",
            "fee_usd",
            "pnl_usd",
            "wins",
            "losses",
            "open",
            "manual_exits",
            "manual_exit_pnl_usd",
        ):
            t[f"{d['book']}|{d['cohort']}"][k] += d[k]
    return {k: dict(v) for k, v in t.items()}


def main() -> int:
    rows = load_all()
    days = by_day(rows)
    state = json.loads(STATE.read_text(encoding="utf-8"))
    cohorts = [x for x in state.get("cohorts", []) if x.get("sport") == "ncaab"]
    out = {
        "read_at_utc": c.utc_now().isoformat(timespec="seconds"),
        "sources": {k: str(v) for k, v in BOOKS.items()},
        "state": {
            "enabled": state.get("enabled"),
            "live_enabled": state.get("live_enabled"),
            "ncaab_cohorts": cohorts,
            "max_daily_loss_usd": state.get("max_daily_loss_usd"),
            "max_daily_spend_usd": state.get("max_daily_spend_usd"),
            "max_game_stake_usd": state.get("max_game_stake_usd"),
        },
        "real_money_fills": sum(1 for r in rows if r["real_money"]),
        "by_day": days,
        "totals": totals(days),
        "reconcile": reconcile(rows),
        "rows": rows,
    }
    c.write_json(OUT_JSON, out)
    print(json.dumps({k: out[k] for k in ("real_money_fills", "totals", "reconcile")}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
