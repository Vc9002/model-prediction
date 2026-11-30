"""Frequency and effect of star news after the pick. Joins outcomes to the frozen news_events.json.

Primary tests are those in PREREG.md (K=2, adverse news vs no news, per market: win rate and
signed residual). Everything else printed is descriptive sensitivity. Read-only on ledgers.

  python scripts/research/nba_star_news_after_pick/effect.py
"""

from __future__ import annotations

import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

OUT = Path("E:/model-prediction-runtime/research/nba_star_news_after_pick")
SWINGS = Path("E:/model-prediction-runtime/research/nba_shooting_swings")
LEDGER = "file:E:/model-prediction-runtime/ledgers/ledgers.db?mode=ro"
BUYER = Path("E:/model-prediction-runtime/auto_buyer_ledger.jsonl")
N_BOOT = 4000
rng = np.random.default_rng(11)


def scores() -> dict[str, tuple[float, float]]:
    out: dict[str, tuple[float, float]] = {}
    con = sqlite3.connect(LEDGER, uri=True)
    q = (
        "select event_id, json_extract(decision_payload_json,'$.home_score'),"
        " json_extract(decision_payload_json,'$.away_score') from ledger_records where sport='nba'"
        " and json_extract(decision_payload_json,'$.home_score') not in ('', null)"
    )
    for ev, h, a in con.execute(q):
        out[ev] = (float(h), float(a))
    with open(BUYER, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("home_score") not in (None, "") and r["event_id"] not in out:
                out[r["event_id"]] = (float(r["home_score"]), float(r["away_score"]))
    with open(SWINGS / "team_games.jsonl", encoding="utf-8") as fh:
        by = defaultdict(dict)
        for line in fh:
            t = json.loads(line)
            by[t["event_id"]][t["side"]] = t["pts"]
    for ev, d in by.items():
        if ev not in out and len(d) == 2:
            out[ev] = (d["home"], d["away"])
    return out


def pick_news(p: dict, k: int) -> dict:
    """Signs per star news among each team's top-k stars: harm (+1) / help (+1) to the pick."""
    pick_side = None
    if p["market"] == "spread":
        pick_side = p["selection"]  # 'home' | 'away'
    harm = helps = adverse = recovery = 0
    for side in ("home", "away"):
        for s in p["stars"][side]:
            if s["rank"] > k or s["kind"] is None:
                continue
            if s["kind"] == "adverse":
                adverse += 1
                if p["market"] == "spread":
                    harm += side == pick_side
                    helps += side != pick_side
                else:
                    harm += p["selection"] == "over"
                    helps += p["selection"] == "under"
            else:
                recovery += 1
                if p["market"] == "spread":
                    helps += side == pick_side
                    harm += side != pick_side
                else:
                    helps += p["selection"] == "over"
                    harm += p["selection"] == "under"
    align = "none"
    if adverse or recovery:
        align = "against" if harm and not helps else "for" if helps and not harm else "mixed"
    return {"adverse": adverse, "recovery": recovery, "align": align}


def outcome(p: dict, sc: dict) -> tuple[float, float] | None:
    if p["event_id"] not in sc:
        return None
    h, a = sc[p["event_id"]]
    if p["market"] == "spread":
        m = (h - a) if p["selection"] == "home" else (a - h)
        res = m + p["line"]
    else:
        res = (h + a - p["line"]) if p["selection"] == "over" else (p["line"] - (h + a))
    return res, (1.0 if res > 0 else 0.0 if res < 0 else 0.5)


def boot_diff(groups_a: list, groups_b: list, ev_a: list, ev_b: list) -> tuple[float, float, float]:
    """cluster (event) bootstrap of mean(a) - mean(b)."""
    ea, eb = np.array(ev_a), np.array(ev_b)
    xa, xb = np.array(groups_a, float), np.array(groups_b, float)
    ua, ub = np.unique(ea), np.unique(eb)
    ia = {e: np.where(ea == e)[0] for e in ua}
    ib = {e: np.where(eb == e)[0] for e in ub}
    ds = []
    for _ in range(N_BOOT):
        sa = np.concatenate([xa[ia[e]] for e in rng.choice(ua, len(ua))])
        sb = np.concatenate([xb[ib[e]] for e in rng.choice(ub, len(ub))])
        ds.append(sa.mean() - sb.mean())
    d = xa.mean() - xb.mean()
    return float(d), float(np.quantile(ds, 0.025)), float(np.quantile(ds, 0.975))


def boot_mean(x: list, ev: list) -> tuple[float, float, float]:
    xs, es = np.array(x, float), np.array(ev)
    ue = np.unique(es)
    idx = {e: np.where(es == e)[0] for e in ue}
    ms = [np.concatenate([xs[idx[e]] for e in rng.choice(ue, len(ue))]).mean() for _ in range(N_BOOT)]
    return float(xs.mean()), float(np.quantile(ms, 0.025)), float(np.quantile(ms, 0.975))


def main() -> None:
    data = json.loads((OUT / "news_events.json").read_text())
    P = data["picks"]
    sc = scores()
    res: dict = {"n_picks": len(P), "n_events": len({p["event_id"] for p in P})}
    # ---------- frequency (outcome-free)
    freq = {}
    for k in (1, 2, 3):
        for model_set, sel in (("all", lambda p: True), ("v10", lambda p: p["model"] == "nba-anchor-v10")):
            for market in ("spread", "total"):
                rows = [p for p in P if p["market"] == market and sel(p)]
                n = len(rows)
                nn = [pick_news(p, k) for p in rows]
                adv = sum(x["adverse"] > 0 for x in nn)
                rec = sum(x["recovery"] > 0 and x["adverse"] == 0 for x in nn)
                ag = Counter(x["align"] for x in nn)
                ev_adv = len({p["event_id"] for p, x in zip(rows, nn, strict=True) if x["adverse"] > 0})
                freq[f"K{k}|{model_set}|{market}"] = {
                    "picks": n, "events": len({p["event_id"] for p in rows}), "picks_adverse": adv,
                    "share_adverse": adv / n if n else None, "picks_recovery_only": rec,
                    "events_adverse": ev_adv, "alignment": dict(ag),
                }  # fmt: skip
    res["frequency"] = freq
    lags = [p["lag_pick_to_tip_min"] for p in P if p["model"] == "nba-anchor-v10" and p["market"] == "spread"]
    res["lag_pick_to_tip_min_v10_spread"] = {
        "median": float(np.median(lags)), "p10": float(np.quantile(lags, 0.1)), "p90": float(np.quantile(lags, 0.9)),
        "mean": float(np.mean(lags)),
    }  # fmt: skip
    nl = [s["news_to_tip_min"] for p in P if p["model"] == "nba-anchor-v10" and p["market"] == "spread"
          for side in ("home", "away") for s in p["stars"][side] if s["kind"] == "adverse" and s["rank"] <= 2]  # fmt: skip
    res["adverse_news_to_tip_min_k2_v10_spread"] = {
        "n": len(nl), "median": float(np.median(nl)) if nl else None,
        "min": min(nl) if nl else None, "max": max(nl) if nl else None,
    }  # fmt: skip
    res["picks_pre_first_report"] = sum(p["game_first_report_after_pick"] for p in P)
    # ---------- effect
    eff = {}
    for model_set, sel in (("all", lambda p: True), ("v10", lambda p: p["model"] == "nba-anchor-v10")):
        for k in (1, 2, 3):
            for market in ("spread", "total"):
                rows = [(p, pick_news(p, k), outcome(p, sc)) for p in P if p["market"] == market and sel(p)]
                miss = sum(o is None for _, _, o in rows)
                rows = [r for r in rows if r[2] is not None]
                news = [r for r in rows if r[1]["adverse"] > 0]
                none = [r for r in rows if r[1]["adverse"] == 0 and r[1]["recovery"] == 0]
                ent = {
                    "n_scored": len(rows),
                    "n_missing_score": miss,
                    "n_news": len(news),
                    "n_none": len(none),
                }
                if len(news) >= 3 and none:
                    for name, i in (("residual", 0), ("win", 1)):
                        xs_a = [r[2][i] for r in news]
                        xs_b = [r[2][i] for r in none]
                        if name == "win":
                            xs_a = [x for x in xs_a]
                        d, lo, hi = boot_diff(xs_a, xs_b, [r[0]["event_id"] for r in news],
                                              [r[0]["event_id"] for r in none])  # fmt: skip
                        m_a = boot_mean(xs_a, [r[0]["event_id"] for r in news])
                        m_b = boot_mean(xs_b, [r[0]["event_id"] for r in none])
                        ent[name] = {"news_mean": m_a, "none_mean": m_b, "diff": [d, lo, hi]}
                    by = {}
                    for al in ("against", "for", "mixed"):
                        g = [r for r in news if r[1]["align"] == al]
                        if g:
                            by[al] = {
                                "n": len(g), "win_rate": float(np.mean([r[2][1] for r in g])),
                                "mean_residual": float(np.mean([r[2][0] for r in g])),
                                "events": len({r[0]["event_id"] for r in g}),
                            }  # fmt: skip
                    ent["by_alignment"] = by
                eff[f"K{k}|{model_set}|{market}"] = ent
    res["effect"] = eff
    # ---------- run-to-run line movement into the pick row
    mv = {}
    for market in ("spread", "total"):
        for label, cond in (("news_k2", lambda p: pick_news(p, 2)["adverse"] > 0),
                            ("none_k2", lambda p: pick_news(p, 2)["adverse"] == 0 and pick_news(p, 2)["recovery"] == 0)):  # fmt: skip
            xs = [p for p in P if p["market"] == market and cond(p) and p["prev_line"] is not None]
            same = [p for p in xs if p["prev_sel"] == p["selection"]]
            mv[f"{market}|{label}"] = {
                "n": len(xs), "selection_flipped_vs_prev_run": len(xs) - len(same),
                "abs_line_change_vs_prev_run_mean": float(np.mean([abs(p["line"] - p["prev_line"]) for p in same])) if same else None,
                "line_changed_share": float(np.mean([p["line"] != p["prev_line"] for p in same])) if same else None,
            }  # fmt: skip
    res["line_prev_run"] = mv
    # ---------- case table: events with K=2 adverse news for v10 spread
    buyer = {}
    with open(BUYER, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            buyer[(r["event_id"], r["market_type"], r["model_id"])] = r["executed_at_utc"]
    cases = []
    for p in P:
        if p["model"] != "nba-anchor-v10":
            continue
        n2 = pick_news(p, 2)
        if n2["adverse"] == 0 and n2["recovery"] == 0:
            continue
        o = outcome(p, sc)
        cases.append(
            {"event": f"{p['away_tri']}@{p['home_tri']}", "event_id": p["event_id"], "date": p["date_et"],
             "market": p["market"], "pick": f"{p['selection']} {p['line']}", "pick_created": p["created"][11:16] + "Z",
             "tip": p["tip"][11:16] + "Z", "lag_pick_to_tip_min": round(p["lag_pick_to_tip_min"]),
             "news": [(side, s["player"], s["rank"], s["kind"], s["status_at_pick"], (s["news_at"] or "")[11:16] + "Z")
                      for side in ("home", "away") for s in p["stars"][side] if s["kind"] and s["rank"] <= 2],
             "align": n2["align"], "residual": None if o is None else o[0],
             "buyer_executed": buyer.get((p["event_id"], p["market"], p["model"]), "")[11:16]}
        )  # fmt: skip
    res["cases_v10_k2"] = cases
    (OUT / "effect_results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "cases_v10_k2"}, indent=1)[:9000])
    for c in cases:
        print(c)


if __name__ == "__main__":
    main()
