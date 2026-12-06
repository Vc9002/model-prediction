"""NBA forward PnL read under addendum-2 (quick-261127-fwd, operator request 2026-11-27). RESEARCH ONLY.

The second and last logged read of settled 2026-27 outcomes. It is descriptive only; addendum-1's verdicts stand.
Each row is a 1 U flat stake on a first-sighting key at the REAL ask recovered from the archived snapshot:
- win: +(1 - cost) / cost, where cost = ask + 0.07 x ask x (1 - ask) (taker_fee_per_share);
- loss: -1;
- push: 0, counted as a bet.
Gross figures use cost = ask.

    python pnl.py verify-pin
    python pnl.py counts                               # outcome-free bet counts and ROI MDE -> pnl_counts.json
    python pnl.py read --allow-2026-27-outcomes        # the ONE logged PnL read -> pnl_results.json, pnl_rows.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import forward as fw
import numpy as np
from scipy.stats import norm

inventory, lc, st = fw.inventory, fw.lc, fw.st
parse_utc, EASTERN = fw.parse_utc, fw.EASTERN

HERE = Path(__file__).resolve().parent
ADDENDUM2 = HERE / "rule_forward_pnl_addendum2_261127.json"
ADDENDUM2_SHA = HERE / "rule_forward_pnl_addendum2_261127.sha256"
OUT = fw.REPO / "outputs" / "nba" / "forward_261127" / "pnl"
COUNTS = OUT / "pnl_counts.json"
READ_LOG = OUT / "read_log.jsonl"
RESULTS = OUT / "pnl_results.json"
ROWS = OUT / "pnl_rows.jsonl"

SERVED = {
    "served v9 spread": ("nba-spread-margin-v9", "spread"),
    "served v9.2 total": ("nba-total-margin-v9.2", "total"),
    "served lr-v5 moneyline": ("nba-elo-trend-lr-v5", "moneyline"),
    "served v9 total (pre-11-24 total champion, descriptive)": ("nba-total-margin-v9", "total"),
}
ANCHOR = fw.ANCHOR
Z_MDE = float(norm.ppf(0.975) + norm.ppf(0.80))  # single test, two-sided 5%, 80% power (descriptive)
RECONCILE = {"served v9 spread|all keys": (156, -0.0620), "S2 stale total": (31, -0.3504)}
RECONCILE_TOL = 0.0006


# ------------------------------------------------------------------ arithmetic


def cost_of(ask: float, *, gross: bool = False) -> float:
    return float(ask) if gross else float(ask) + float(fw.taker_fee_per_share(float(ask)))


def units(outcome: int | None, ask: float, *, gross: bool = False) -> float:
    """1 U flat: win (1 - cost) / cost, loss -1, push (None) 0."""
    if outcome is None:
        return 0.0
    c = cost_of(ask, gross=gross)
    return (1.0 - c) / c if outcome else -1.0


# ------------------------------------------------------------------ pricing helpers (outcome-free)


def _side_asks(row: Mapping[str, Any], snap: Mapping[str, Any]) -> tuple[float | None, float | None]:
    """(ask of the key's selection, ask of the other side of the SAME contract)."""
    ask, _ = inventory.recovered_ask(row, snap)
    if ask is None:
        return None, None
    long_, short = snap.get("long") or {}, snap.get("short") or {}
    la, sa = long_.get("ask"), short.get("ask")
    if la is None or sa is None:
        return float(ask), None
    other = float(sa) if abs(float(la) - float(ask)) < 1e-12 and float(la) != float(sa) else None
    if other is None:
        other = float(la) if abs(float(sa) - float(ask)) < 1e-12 else None
    if other is None and float(la) == float(sa):
        other = float(la)
    return float(ask), other


def v9_spread_keys(
    ledger: Sequence[Mapping[str, Any]], history: Mapping[str, Any]
) -> tuple[list[dict[str, Any]], Counter]:
    """Settled v9 spread first-sighting keys with the V10 input and both sides' real asks."""
    rows = [r for r in ledger if r["model_id"] == fw.V9_SPREAD and str(r["market_type"]).lower() == "spread"]
    snaps, causes, out = inventory.SnapshotIndex(), Counter(), []
    for key, v in sorted(inventory.first_sightings(rows).items()):
        first = v["first"]
        if first is None or str(first["event_id"]) not in history:
            causes["no_qualifying_row_or_unsettled"] += 1
            continue
        inp, why = fw.v10_input(first)
        if inp is None:
            causes[why] += 1
            continue
        snap, why = snaps.lookup(str(first["snapshot_path"]), str(first["snapshot_record_id"]))
        if snap is None:
            causes[why] += 1
            continue
        ask, other = _side_asks(first, snap)
        if ask is None or other is None:
            causes["NO_CALL_ASK_UNRESOLVED"] += 1
            continue
        sel = str(first["selection"]).lower()
        out.append(
            {
                "key": "|".join(key),
                "event_id": str(first["event_id"]),
                "event_start_utc": str(first["event_start_utc"]),
                "created_at_utc": str(first["created_at_utc"]),
                "et_date": lc.et_date_of(first["event_start_utc"]),
                "selection": sel,
                "home_line": inp["home_line"],
                "p_home_cover": inp["p_home_cover"],
                "ask_home": ask if sel == "home" else other,
                "ask_away": other if sel == "home" else ask,
                "served_prob": float(first["model_probability"]),
            }
        )
        causes["ok"] += 1
    return out, causes


def side_rule(p_home: float, ask_home: float, ask_away: float) -> str | None:
    """The pinned rule for unpinned candidates: bet the side whose candidate prob - real ask >= 0."""
    edges = {"home": p_home - ask_home, "away": (1.0 - p_home) - ask_away}
    ok = {s: e for s, e in edges.items() if e >= 0}
    return max(ok, key=lambda s: ok[s]) if ok else None


def anchor_game_rows(
    ledger: Sequence[Mapping[str, Any]], history: Mapping[str, Any], which: str
) -> tuple[list[dict[str, Any]], Counter]:
    """anchor-v10, one row per (event, market). ``which`` is 'first' (earliest qualifying sighting, the
    pinned unit) or 'last' (last qualifying row before tip, descriptive, the unit behind the 43-19 tally).
    Rows logged at the same instant on both sides: take the larger real edge; an exact tie is NO_CALL."""
    snaps, causes, out = inventory.SnapshotIndex(), Counter(), []
    groups: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for r in ledger:
        if (
            r["model_id"] == ANCHOR
            and inventory.is_qualifying(r)
            and str(r["event_id"]) in history
            and parse_utc(str(r["created_at_utc"])) < parse_utc(str(r["event_start_utc"]))
        ):
            groups[(str(r["event_id"]), str(r["market_type"]).lower())].append(r)
    for (eid, market), rows in sorted(groups.items()):
        rows.sort(key=lambda r: str(r["created_at_utc"]))
        instant = rows[0]["created_at_utc"] if which == "first" else rows[-1]["created_at_utc"]
        cands = []
        for r in rows:
            if r["created_at_utc"] != instant:
                continue
            snap, _why = snaps.lookup(str(r["snapshot_path"]), str(r["snapshot_record_id"]))
            ask = inventory.recovered_ask(r, snap)[0] if snap is not None else None
            if ask is None or r.get("model_probability") is None:
                causes["unpriced_candidate"] += 1
                continue
            cands.append((float(r["model_probability"]) - ask, ask, r))
        if not cands:
            causes["NO_CALL_UNPRICED"] += 1
            continue
        cands.sort(key=lambda c: c[0], reverse=True)
        if len(cands) > 1 and abs(cands[0][0] - cands[1][0]) < 1e-12:
            causes["NO_CALL_TIE"] += 1
            continue
        edge, ask, r = cands[0]
        causes[f"ok_{'both_sides_at_instant' if len(cands) > 1 else 'one_side'}"] += 1
        out.append(_bet(r, ask, edge, f"anchor-v10 {market} ({which} sighting per game)"))
    return out, causes


def _bet(r: Mapping[str, Any], ask: float, edge: float | None, rule: str) -> dict[str, Any]:
    return {
        "rule": rule,
        "pick_id": r.get("pick_id"),
        "event_id": str(r["event_id"]),
        "event_start_utc": str(r["event_start_utc"]),
        "et_date": lc.et_date_of(r["event_start_utc"]),
        "market_type": str(r["market_type"]).lower(),
        "selection": str(r["selection"]).lower(),
        "line": None if r.get("line") in (None, "") else float(r["line"]),
        "ask": float(ask),
        "edge": edge,
    }


def served_bets(
    ledger: Sequence[Mapping[str, Any]], history: Mapping[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    priced, causes = fw.priced_first_sightings(ledger)
    bets = []
    for label, (model, market) in SERVED.items():
        rows = [r for r in priced if r["model_id"] == model and r["market_type"] == market]
        rows = [r for r in rows if r["event_id"] in history]
        for r in rows:
            bets.append(_bet(r, r["ask"], r["real_edge"], f"{label}|all keys"))
            if r["real_edge"] >= 0:
                bets.append(_bet(r, r["ask"], r["real_edge"], f"{label}|real edge >= 0"))
    return bets, causes


def v10_side_bets(keys: Sequence[Mapping[str, Any]], probs: np.ndarray, rule: str) -> list[dict[str, Any]]:
    out = []
    for k, p in zip(keys, probs, strict=True):
        side = side_rule(float(p), k["ask_home"], k["ask_away"])
        if side is None:
            continue
        ask = k["ask_home"] if side == "home" else k["ask_away"]
        line = -k["home_line"] if side == "home" else k["home_line"]
        edge = (float(p) if side == "home" else 1 - float(p)) - ask
        out.append(
            {
                "rule": rule,
                "pick_id": None,
                "key": k["key"],
                "event_id": k["event_id"],
                "event_start_utc": k["event_start_utc"],
                "et_date": k["et_date"],
                "market_type": "spread",
                "selection": side,
                "line": line,
                "ask": ask,
                "edge": edge,
            }
        )
    return out


def s2_bets(s2_rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "rule": "S2 stale total",
            "pick_id": None,
            "event_id": r["event_id"],
            "event_start_utc": r["event_start_utc"],
            "et_date": r["et_date"],
            "market_type": "total",
            "selection": "over" if r["direction"] == "up" else "under",
            "line": r["pre_line"],
            "ask": r["ask"],
            "edge": None,
        }
        for r in s2_rows
    ]


# ------------------------------------------------------------------ arm models


def arm_a_probs(keys: Sequence[Mapping[str, Any]], fits: Mapping[str, Any]) -> dict[str, np.ndarray]:
    p = np.asarray([k["p_home_cover"] for k in keys], float)
    line = np.asarray([k["home_line"] for k in keys], float)
    return {
        "V10": fw.apply_logit_slope(fits["v10_arm_a"], p),
        "line": fw.margin_line_cover(fits["margin_on_line_a"], line),
    }


def arm_b_probs(
    keys: Sequence[Mapping[str, Any]],
    scores: Mapping[str, Mapping[str, Any]],
    prior: Mapping[str, np.ndarray],
    settled: Callable[[Any, datetime], bool] = fw.settled_before,
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    """Weekly walk-forward refit; each key's prediction comes from the refit at the latest cutoff at or
    before its decision, trained on prior seasons + 2026-27 keys settled strictly before that cutoff."""
    decisions = [parse_utc(k["created_at_utc"]) for k in keys]
    days = sorted(d.astimezone(EASTERN).date().isoformat() for d in decisions)
    cutoffs = fw.refit_cutoffs(days[0], days[-1])
    train = []
    for k in keys:
        s = scores.get(k["event_id"])
        if s is None:
            continue
        margin = s["home_score"] - s["away_score"]
        train.append((k, margin))
    fits_v10, fits_line, log = {}, {}, []
    for c in cutoffs:
        scored = {
            k["event_id"] for k, d in zip(keys, decisions, strict=True) if fw.cutoff_for(d, cutoffs) == c
        }
        usable = [(k, m) for k, m in train if settled(k["event_start_utc"], c)]
        leaked = {k["event_id"] for k, _ in usable} & scored
        if leaked:
            raise fw.ForwardGuardError(f"refit would train on a scored game: {sorted(leaked)[:3]}")
        cover = [(k, m) for k, m in usable if m != k["home_line"]]
        p_in = np.asarray([k["p_home_cover"] for k, _ in cover], float)
        o_in = np.asarray([int(m > k["home_line"]) for k, m in cover], int)
        fits_v10[c] = fw.fit_logit_slope(
            np.concatenate([prior["p"], p_in]), np.concatenate([prior["o"], o_in])
        )
        fits_line[c] = fw.fit_margin_on_line(
            np.concatenate([prior["line"], [k["home_line"] for k, _ in usable]]),
            np.concatenate([prior["margin"], [float(m) for _, m in usable]]),
        )
        log.append(
            {
                "cutoff_utc": c.isoformat(),
                "in_season_keys": len(usable),
                "in_season_games": len({k["event_id"] for k, _ in usable}),
                "v10_fit": fits_v10[c],
                "line_fit": fits_line[c],
            }
        )
    v10, line = [], []
    for k, d in zip(keys, decisions, strict=True):
        c = fw.cutoff_for(d, cutoffs)
        v10.append(fw.apply_logit_slope(fits_v10[c], np.asarray([k["p_home_cover"]]))[0])
        line.append(fw.margin_line_cover(fits_line[c], np.asarray([k["home_line"]]))[0])
    return {"V10": np.asarray(v10), "line": np.asarray(line)}, log


# ------------------------------------------------------------------ statistics


def roi_mde(asks: Sequence[float]) -> float | None:
    """Outcome-free, unclustered: (z.975 + z.80) x SE of mean 1 U return at break-even win prob."""
    if not asks:
        return None
    c = np.asarray([cost_of(a) for a in asks])
    var = (1.0 - c) / c  # Var of the per-bet return when P(win) = cost
    return float(Z_MDE * math.sqrt(var.sum()) / len(c))


def summarize(bets: Sequence[Mapping[str, Any]], draws: int = fw.DRAWS) -> dict[str, Any]:
    if not bets:
        return {"n": 0, "verdict": "NO BETS"}
    w = sum(1 for b in bets if b["outcome"] == 1)
    lo = sum(1 for b in bets if b["outcome"] == 0)
    pu = sum(1 for b in bets if b["outcome"] is None)
    net = np.asarray([b["units"] for b in bets], float)
    gross = np.asarray([b["units_gross"] for b in bets], float)
    dates = [b["et_date"] for b in bets]
    stat = fw.stat_mean(net, dates, draws)
    by_date: dict[str, float] = defaultdict(float)
    for b in bets:
        by_date[b["et_date"]] += b["units"]
    cum, run = [], 0.0
    for d in sorted(by_date):
        run += by_date[d]
        cum.append([d, round(by_date[d], 4), round(run, 4)])
    return {
        "n": len(bets),
        "games": len({b["event_id"] for b in bets}),
        "n_dates": len(set(dates)),
        "w_l_p": [w, lo, pu],
        "units_net": float(net.sum()),
        "units_gross": float(gross.sum()),
        "roi_net": float(net.mean()),
        "roi_gross": float(gross.mean()),
        "roi_net_ci95": [stat["lo95"], stat["hi95"]],
        "mean_cost_cents": float(100 * np.mean([cost_of(b["ask"]) for b in bets])),
        "roi_mde": roi_mde([b["ask"] for b in bets]),
        "ci_reliable": len(set(dates)) >= 10,
        "cumulative_units_by_date": cum,
    }


def grade(bet: Mapping[str, Any], scores: Mapping[str, Mapping[str, Any]]) -> int | None | str:
    s = scores.get(bet["event_id"])
    if s is None:
        return "unjoinable"
    return fw.grade_selection(
        bet["market_type"], bet["selection"], bet["line"], s["home_score"], s["away_score"]
    )


def attach(
    bets: Sequence[Mapping[str, Any]], scores: Mapping[str, Mapping[str, Any]]
) -> list[dict[str, Any]]:
    out = []
    for b in bets:
        g = grade(b, scores)
        if g == "unjoinable":
            raise fw.ForwardGuardError(f"no score for settled event {b['event_id']}")
        out.append(
            b | {"outcome": g, "units": units(g, b["ask"]), "units_gross": units(g, b["ask"], gross=True)}
        )
    return out


# ------------------------------------------------------------------ pin and commands


def verify_addendum2() -> dict[str, str]:
    try:
        return lc.verify_pin(ADDENDUM2, ADDENDUM2_SHA)
    except lc.PinError as exc:
        raise fw.ForwardGuardError(f"addendum-2 pin refused: {exc}") from None


def _inputs(root: Path) -> dict[str, Any]:
    ledger = fw.load_forward_ledger(root / "ledgers" / "ledgers.db")
    history = fw.load_history_outcome_free()
    keys, key_causes = v9_spread_keys(ledger, history)
    served, served_causes = served_bets(ledger, history)
    a_first, a_first_c = anchor_game_rows(ledger, history, "first")
    a_last, a_last_c = anchor_game_rows(ledger, history, "last")
    s2_all, _ = fw.s2_candidates(root)
    s2 = [r for r in s2_all if r["event_id"] in history]
    fits = json.loads(fw.FROZEN_FITS.read_text(encoding="utf-8"))
    return {
        "keys": keys,
        "key_causes": key_causes,
        "served": served,
        "served_causes": served_causes,
        "anchor_first": a_first,
        "anchor_first_causes": a_first_c,
        "anchor_last": a_last,
        "anchor_last_causes": a_last_c,
        "s2": s2_bets(s2),
        "fits": fits,
    }


def _pre_read_bets(data: Mapping[str, Any]) -> list[dict[str, Any]]:
    a = arm_a_probs(data["keys"], data["fits"])
    return (
        data["served"]
        + v10_side_bets(data["keys"], a["V10"], "V10 cover shrink ARM A (frozen)")
        + v10_side_bets(data["keys"], a["line"], "line baseline ARM A (frozen)")
        + data["s2"]
        + data["anchor_first"]
        + data["anchor_last"]
    )


def cmd_counts(args: argparse.Namespace) -> int:
    addendum = json.loads(ADDENDUM2.read_text(encoding="utf-8"))
    pin = verify_addendum2()
    root = lc.runtime_root(args.runtime_root)
    data = _inputs(root)
    bets = _pre_read_bets(data)
    by_rule: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for b in bets:
        by_rule[b["rule"]].append(b)
    rules = {
        r: {
            "n": len(v),
            "games": len({b["event_id"] for b in v}),
            "n_dates": len({b["et_date"] for b in v}),
            "mean_cost_cents": float(100 * np.mean([cost_of(b["ask"]) for b in v])),
            "roi_mde": roi_mde([b["ask"] for b in v]),
        }
        for r, v in sorted(by_rule.items())
    }
    for r in addendum["rules"]:
        rules.setdefault(r, {"n": 0, "note": "NO BETS pre-read (reported as NO BETS, ROI undefined)"})
    payload = {
        "label": "OUTCOME-FREE: bet counts and single-test ROI MDE before the addendum-2 read",
        "generated_utc": datetime.now(UTC).isoformat(),
        "addendum2_sha256": pin["rule_sha256"],
        "v9_spread_key_causes": dict(data["key_causes"]),
        "anchor_first_causes": dict(data["anchor_first_causes"]),
        "anchor_last_causes": dict(data["anchor_last_causes"]),
        "rules": rules,
        "arm_b_note": "ARM B bets depend on 2026-27 outcomes used for training, so they exist only at the read",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    fw.ev.write_json(COUNTS, payload)
    print(json.dumps(rules, indent=1))
    return 0


def paired(a_bets: Sequence[Mapping[str, Any]], b_bets: Sequence[Mapping[str, Any]], keys) -> dict[str, Any]:
    a = {x["key"]: x for x in a_bets}
    b = {x["key"]: x for x in b_bets}
    groups: dict[str, dict[str, list]] = {
        "both bet, same side": {"A": [], "B": []},
        "both bet, opposite sides": {"A": [], "B": []},
        "only A bets": {"A": [], "B": []},
        "only B bets": {"A": [], "B": []},
    }
    neither = 0
    for k in keys:
        x, y = a.get(k["key"]), b.get(k["key"])
        if x and y:
            g = "both bet, same side" if x["selection"] == y["selection"] else "both bet, opposite sides"
        elif x:
            g = "only A bets"
        elif y:
            g = "only B bets"
        else:
            neither += 1
            continue
        if x:
            groups[g]["A"].append(x)
        if y:
            groups[g]["B"].append(y)
    out: dict[str, Any] = {"neither bets": neither}
    for g, arms in groups.items():
        out[g] = {arm: _short(v) for arm, v in arms.items() if v or g.startswith("both")}
    # paired per-key unit difference over every key either arm bets (no bet = 0 U)
    diff, dates = [], []
    for k in keys:
        x, y = a.get(k["key"]), b.get(k["key"])
        if x or y:
            diff.append((y["units"] if y else 0.0) - (x["units"] if x else 0.0))
            dates.append(k["et_date"])
    out["paired_units_B_minus_A_per_key"] = (
        {"n_keys": len(diff), "sum": float(np.sum(diff)), "stat": fw.stat_mean(np.asarray(diff), dates)}
        if diff
        else {"n_keys": 0}
    )
    return out


def _short(v: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not v:
        return {"n": 0}
    s = summarize(v)
    return {k: s[k] for k in ("n", "w_l_p", "units_net", "roi_net", "roi_net_ci95", "n_dates")}


def assert_one_read(read_log: Path) -> None:
    """Addendum-2 allows exactly one read: refuse while its read log has an entry."""
    if read_log.is_file() and read_log.read_text(encoding="utf-8").strip():
        raise fw.ForwardGuardError("addendum-2 read_log already has an entry: this read is one-shot")


def cmd_read(args: argparse.Namespace) -> int:
    if not args.allow_2026_27_outcomes:
        print(f"REFUSED: the addendum-2 read needs {fw.OPT_IN_FLAG}")
        return 2
    pin = verify_addendum2()
    if not COUNTS.is_file():
        raise fw.ForwardGuardError("pnl_counts.json (outcome-free, committed) must exist before the read")
    if lc._git("ls-files", "--error-unmatch", str(COUNTS.relative_to(fw.REPO))).returncode != 0:
        raise fw.ForwardGuardError("pnl_counts.json is not committed")
    assert_one_read(READ_LOG)
    root = lc.runtime_root(args.runtime_root)
    t0 = time.time()
    data = _inputs(root)
    if fw._fits_hash(data["fits"]) != data["fits"]["fit_hash"]:
        raise fw.ForwardGuardError("frozen fits hash mismatch")
    meta = {
        "addendum2_sha256": pin["rule_sha256"],
        "addendum2_commit": pin["rule_commit"],
        "mode": "real",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "kind": "descriptive PnL read",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    with READ_LOG.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(meta, sort_keys=True) + "\n")
    pre = _pre_read_bets(data)
    join_rows = [
        {
            "event_id": b["event_id"],
            "event_start_utc": b["event_start_utc"],
            "season_year": fw.FORWARD_SEASON_YEAR,
        }
        for b in pre
    ]
    joined, audit = fw.join_forward_outcomes(join_rows, lc.load_jsonl(fw.HISTORY), allow_current_season=True)
    scores = {r["event_id"]: r for r in joined}
    sets = fw.prior_training_sets()
    d_all, p_all, o_all = sets["all_prior"]
    prior = {
        "p": p_all,
        "o": o_all,
        "line": d_all["line_margin"].to_numpy(float),
        "margin": d_all["y_margin"].to_numpy(float),
    }
    b_probs, b_log = arm_b_probs(data["keys"], scores, prior)
    b_bets = {
        "V10": v10_side_bets(data["keys"], b_probs["V10"], "V10 cover shrink ARM B (weekly walk-forward)"),
        "line": v10_side_bets(data["keys"], b_probs["line"], "line baseline ARM B (weekly walk-forward)"),
    }
    graded = attach(pre + b_bets["V10"] + b_bets["line"], scores)
    by_rule: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for b in graded:
        by_rule[b["rule"]].append(b)
    table = {r: summarize(v) for r, v in sorted(by_rule.items())}
    rec = {}
    for r, (n, roi) in RECONCILE.items():
        got = table.get(r, {})
        ok = got.get("n") == n and abs(got.get("roi_net", 99) - roi) <= RECONCILE_TOL
        rec[r] = {"expected": [n, roi], "got": [got.get("n"), got.get("roi_net")], "ok": ok}
    pa = {"V10": by_rule["V10 cover shrink ARM A (frozen)"], "line": by_rule["line baseline ARM A (frozen)"]}
    pb = {
        "V10": by_rule["V10 cover shrink ARM B (weekly walk-forward)"],
        "line": by_rule["line baseline ARM B (weekly walk-forward)"],
    }
    served_keys = {
        b["event_id"] + "|spread|" + b["selection"]: b for b in by_rule["served v9 spread|all keys"]
    }
    v10a = {b["key"]: b["selection"] for b in pa["V10"]}
    declined = [b for k, b in served_keys.items() if v10a.get(k) != b["selection"]]
    payload = {
        **meta,
        "label": "DESCRIPTIVE ONLY. Second and last read of 2026-27 outcomes (addendum-2); no verdicts",
        "outcome_join_audit": audit,
        "reconciliation_with_read_1": rec,
        "table": table,
        "arm_b_refits": b_log,
        "paired_a_vs_b": {m: paired(pa[m], pb[m], data["keys"]) for m in ("V10", "line")},
        "served_v9_spread_rows_v10_declines": summarize(declined),
        "seconds": round(time.time() - t0, 1),
    }
    fw.ev.write_json(RESULTS, payload)
    with ROWS.open("w", encoding="utf-8") as handle:
        for b in graded:
            handle.write(json.dumps(b, sort_keys=True) + "\n")
    print(json.dumps({"reconciliation": rec}, indent=1))
    if not all(v["ok"] for v in rec.values()):
        print("STOP: reconciliation with read 1 failed")
        return 4
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("verify-pin")
    c = sub.add_parser("counts")
    c.add_argument("--runtime-root")
    r = sub.add_parser("read")
    r.add_argument("--runtime-root")
    r.add_argument("--allow-2026-27-outcomes", dest="allow_2026_27_outcomes", action="store_true")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "verify-pin":
            print(verify_addendum2())
            return 0
        return {"counts": cmd_counts, "read": cmd_read}[args.cmd](args)
    except (fw.ForwardGuardError, lc.CurrentSeasonOutcomeError, lc.PinError) as exc:
        print(f"REFUSED: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
