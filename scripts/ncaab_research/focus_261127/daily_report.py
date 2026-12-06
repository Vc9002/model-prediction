"""NCAAB DAILY REPORT (quick 261127-ncaab-focus): one read-only command that scores every complete settled Eastern
game day AFTER 2026-11-26 and keeps a cumulative forward table. Not scheduled; writes nothing but its own files.

Per day it scores, flat 1U and edge-scaled (the ledger chain + buyer caps, daily_261127/core.py):
    1. ncaab-research-model-261127 vs SERVED on the same games (frame.build -> model.predict_frame): served as served
       (one row per game-market), the control (served p, rule p - ask - fee >= 0), research fixed rule and research
       pinned rule; plus accuracy sums (MAE, Brier) per market;
    2. the live SHADOW LOG rows of that day (shadow_log.jsonl): every logged source x rule bet, at the logged ask;
    3. the daily_261127 pinned rules, served-as-served every key and the buyer cohort bands (scoreboard.score_day);
    4. the ACTUAL buyer fills of that game day (buyer_results.py: live and paper ledgers, settled PnL).
and appends one record per (date, section, rule, sizing) to outputs/ncaab/focus_261127/daily_report.jsonl
(idempotent). It then rewrites daily_report.md: per rule mean / median daily PnL, % positive days with a day-bootstrap
CI, worst day, max drawdown, a running Holm-free forward z (mean / (sd / sqrt(days)); uncorrected for peeking and for
the number of rules, so it is a monitor, never a confirmatory test), and cumulative accuracy vs served.

The research TOTAL on these days is the addendum-4 W3 test (one read, >= 700 games, not before 2026-12-20): its
accuracy, its bet records and every shadow-log total bet record are WITHHELD here until that read is logged in
challenger's read_log.jsonl (game counts stay). A met gate is not enough: printing them would itself be the read.

The research SPREAD on game days 2026-11-28 .. 12-07 is the registered spread re-read
(docs/research/ncaab_spread_v7_clean_reread_261204.md): its accuracy, its bet records and every shadow-log spread
bet record of those days are WITHHELD the same way until spread_reread's read log exists, here or committed on any
branch (if git cannot answer, they stay withheld). No flag opens either seal. If the operator declines the re-read,
lifting the spread seal is a dated code change to this file.

Refuses days <= 2026-11-26 (read window) unless --dry-run, days not over (Eastern), days without a local box
directory, and days with first-sighting keys or scored rows that have no local final (--allow-partial overrides).

    python scripts/ncaab_research/focus_261127/daily_report.py                       # every complete unscored day
    python scripts/ncaab_research/focus_261127/daily_report.py --through 2026-12-05
    python scripts/ncaab_research/focus_261127/daily_report.py --day 2026-11-20 --dry-run   # reproduction, prints only
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import compare
import focus_common as c
import frame
import model
import numpy as np
import pandas as pd

fw, fp, core, daily = c.fw, c.fp, c.core, c.daily
REPORT = c.OUT / "daily_report.jsonl"
REPORT_MD = c.OUT / "daily_report.md"
GUARD_REPO = c.REPO
SEALS = {"total": "addendum-4 W3", "spread": "spread re-read 261204"}


# ============================================================================================ refusals
def check_day(day: str, dry_run: bool) -> None:
    if dry_run:
        if day > c.PROVISIONAL_LAST:
            c.refuse("--dry-run is for reproduction on days <= 2026-11-26 only")
    else:
        if day < c.FIRST_CLEAN_DAY:
            c.refuse(
                f"{day} is inside the read window (<= {c.PROVISIONAL_LAST}); the forward report starts {c.FIRST_CLEAN_DAY}"
            )
        if day >= c.et_today():
            c.refuse(f"{day} is not over yet (Eastern today {c.et_today()})")
    if not (fw.SERVING_BOXES / day).is_dir():
        c.refuse(f"no local box directory for {day}: run the daily ingest first")


# ============================================================================================ seals
def w3_read_logged() -> bool:
    import challenger as ch

    return ch.read_logged(ch.add4_sha(), "W3")


def spread_reread_logged() -> bool:
    """The registered spread re-read has been taken: its read log is here, or was committed on any branch. Git
    failing to answer leaves it not taken."""
    if str(c.RES) not in sys.path:
        sys.path.append(str(c.RES))
    import sealed_guard
    import spread_reread as rr

    if rr.READ_LOG.exists():
        return True
    rel = (rr.OUT / "read_log.jsonl").relative_to(c.REPO).as_posix()
    return bool(sealed_guard.git_out(GUARD_REPO, ["log", "--all", "--full-history", "-1", "--format=%H", "--", rel]))


def open_seals() -> dict[str, bool]:
    """Per sealed market: whether its single read has been taken."""
    return {"total": w3_read_logged(), "spread": spread_reread_logged()}


def sealed_day(market: str, day: str) -> bool:
    if market == "total":
        return day >= c.FIRST_CLEAN_DAY
    if market == "spread":
        import spread_reread as rr

        return rr.FIRST_DAY <= day <= rr.LAST_DAY
    return False


def sealed_record(r: dict[str, Any], market: str) -> bool:
    """A record showing how the research ``market`` model did on one of its sealed days: research accuracy or bets,
    or any shadow-log bet record of the market."""
    if not sealed_day(market, str(r.get("date", ""))):
        return False
    section, rule = r.get("section"), str(r.get("rule", ""))
    if section == "_accuracy":
        return rule == market and not r.get("withheld")
    if section == "research_vs_served":
        return rule.startswith(f"{market}:research")
    return section == "shadow_log" and rule.startswith(f"{market}:")


def releasable(recs: list[dict[str, Any]], opened: dict[str, bool]) -> list[dict[str, Any]]:
    return [r for r in recs if not any(sealed_record(r, m) for m in SEALS if not opened[m])]


# ============================================================================================ section 1: research
def research_section(day: str, allow_partial: bool, opened: dict[str, bool]) -> tuple[list[dict], list[dict]]:
    df = frame.build([day])
    if not len(df):
        return [], []
    unmatched = int(df["no_call"].isin(["NO_CALL_ESPN_UNMATCHED", "NO_CALL_ESPN_AMBIGUOUS"]).sum())
    if unmatched and not allow_partial:
        c.refuse(f"{day}: {unmatched} first-sighting keys have no local ESPN box yet (incomplete day)")
    j = compare.join_all(df, day)
    pts_all = j[(j["role"] == "point") & j["no_call"].isna()]
    missing = int(pts_all["actual_margin"].isna().sum())
    if missing and not allow_partial:
        c.refuse(f"{day}: {missing} scored rows have no local final yet (incomplete day); rerun later")
    pin = c.read_json(compare.PIN_PATH)
    recs, acc = [], []
    for m in c.MARKETS:
        mk = j[(j["market_type"] == m) & j["no_call"].isna()]
        pts = mk[mk["role"] == "point"].reset_index(drop=True)
        if not len(pts):
            continue
        sealed = m in SEALS and not opened[m] and sealed_day(m, day)
        tables = {
            "served_as_served_one_per_game_market": (compare.served_bets(pts, True), "units_stored"),
            "control_served_prob_fixed_rule": (
                compare.rule_bets(pts, "p_served", compare.FIXED),
                "units_rule",
            ),
        }
        if not sealed:  # a sealed research model shows not even its bets before its read
            tables["research_fixed_rule"] = (
                compare.rule_bets(pts[pts["p_r"].notna()], "p_r", compare.FIXED),
                "units_rule",
            )
            if pin["pinned_rules"].get(m):
                r = next(x for x in model.rule_grid(m) if x["id"] == pin["pinned_rules"][m])
                tables["research_pinned"] = (compare.rule_bets(pts[pts["p_r"].notna()], "p_r", r), "units_rule")
        for name, (t, ucol) in tables.items():
            for sz in ("flat", "edge"):
                recs.append(day_record(day, "research_vs_served", f"{m}:{name}", sz, t, ucol))
        act, line = compare.outcome(pts, m)
        ok = ~np.isnan(act) & pts["p_r"].notna().to_numpy()
        if sealed:
            # the game count is kept (it decides when the W3 gate opens); the accuracy sums are not computed
            acc.append({"date": day, "market": m, "withheld": SEALS[m], "n_games": int(ok.sum())})
            continue
        o = compare.binary(act[ok], line[ok])
        ob = ~np.isnan(o)
        mu_r = pts["mu_r"].to_numpy(float)[ok]
        a = {
            "date": day,
            "market": m,
            "n": int(ok.sum()),
            "sum_abs_err_served": float(np.abs(act[ok] - pts["mu"].to_numpy(float)[ok]).sum()),
            "sum_abs_err_research": float(np.abs(act[ok] - mu_r).sum()),
            "n_binary": int(ob.sum()),
            "sum_brier_served": float(((pts["p_served"].to_numpy(float)[ok][ob] - o[ob]) ** 2).sum()),
            "sum_brier_research": float(((pts["p_r"].to_numpy(float)[ok][ob] - o[ob]) ** 2).sum()),
        }
        acc.append(a)
    return recs, acc


def day_record(
    day: str, section: str, rule: str, sizing: str, t: pd.DataFrame, units_col: str
) -> dict[str, Any]:
    stake = daily.size(t, sizing, units_col) if len(t) else np.zeros(0)
    won = t["won"].to_numpy(float) if len(t) else np.zeros(0)
    graded = ~np.isnan(won)
    pnl = stake * t["pnl_unit"].to_numpy(float) if len(t) else np.zeros(0)
    return {
        "date": day,
        "section": section,
        "rule": rule,
        "sizing": sizing,
        "bets": int(((stake > 0) & graded).sum()),
        "staked_u": float(stake[graded].sum()),
        "pnl_u": float(pnl[graded].sum()),
        "wins": int((won[stake > 0] == 1).sum()),
        "losses": int((won[stake > 0] == 0).sum()),
    }


# ============================================================================================ section 2: shadow log
def shadow_section(day: str) -> tuple[list[dict], dict[str, Any]]:
    import scoreboard as sb
    import shadow_logger as sl

    rows = [r for r in c.read_jsonl(sl.LOG) if r["game_day"] == day]
    cov = {"date": day, "logged_rows": len(rows)}
    if not rows:
        return [], cov
    keys = [{"game_day": day, "home_team": r["home_team"], "away_team": r["away_team"], **r} for r in rows]
    fw.map_espn(keys, sb.schedule_from_boxes(day))
    finals = fw.index_final_scores(day)
    d = pd.DataFrame(keys)
    j, _ = fw.join_outcomes(d.assign(espn_event_id=d["espn_event_id"].fillna("")), finals, True)
    by_rule: dict[str, list[dict]] = defaultdict(list)
    for r in j.to_dict("records"):
        for key, b in (r.get("bets") or {}).items():
            side = 1.0 if b["side"] == "home_or_over" else -1.0
            if r["market_type"] == "total":
                act, line = r["actual_total"], r["line_home"]
            elif r["market_type"] == "spread":
                act, line = r["actual_margin"], r["line_home"]
            else:
                act, line = r["actual_margin"], 0.0
            won = fp.side_won(np.array([side]), np.array([act], float), np.array([line], float))[0]
            by_rule[f"{r['market_type']}:{key}"].append({
                "pick_id": r["served_pick_id"], "market": r["market_type"], "day": day,
                "game": str(r["event_id"]), "decision_ts": fw.parse_utc(r["decision_utc"]).timestamp(),
                "tip_ts": fw.parse_utc(r["tip_utc"]).timestamp(), "side": side, "ask": b["ask"],
                "p_side": b["p_side"], "edge": b["edge_raw"], "won": won,
                "pnl_unit": float(core.pnl_per_unit(np.array([won]), np.array([b["ask"]]))[0]),
                "units_rule": b["ledger_units"],
            })  # fmt: skip
    recs = []
    for rule, bl in sorted(by_rule.items()):
        t = pd.DataFrame(bl)
        for sz in ("flat", "edge"):
            recs.append(day_record(day, "shadow_log", rule, sz, t, "units_rule"))
    cov["logged_with_final"] = int(j["actual_margin"].notna().sum())
    return recs, cov


# ============================================================================================ section 3 + 4
def scoreboard_section(day: str, allow_partial: bool, dry_run: bool) -> list[dict]:
    import scoreboard as sb

    if dry_run and day > c.DEV_LAST:
        return []
    out = []
    for r in sb.score_day(day, fw.DEFAULT_LEDGER, fw.DEFAULT_RUNTIME, allow_partial, dry_run):
        if r.get("rule") == "_none":
            continue
        out.append({"date": day, "section": "daily_261127_scoreboard", "rule": r["rule"], "sizing": r["sizing"],
                    "bets": r["bets"], "staked_u": r["staked_u"], "pnl_u": r["pnl_u"], "wins": r["wins"],
                    "losses": r["losses"]})  # fmt: skip
    return out


def buyer_section(day: str) -> list[dict]:
    import buyer_results as br

    out = []
    for r in br.by_day(br.load_all()):
        if r["game_day"] != day:
            continue
        out.append({"date": day, "section": "actual_buyer", "rule": r["book"] + ":" + r["cohort"], "sizing": "actual",
                    "bets": r["fills"], "staked_u": r["cost_usd"] / 5.0, "pnl_u": r["pnl_usd"] / 5.0,
                    "wins": r["wins"], "losses": r["losses"], "open": r["open"], "cost_usd": r["cost_usd"],
                    "pnl_usd": r["pnl_usd"]})  # fmt: skip
    return out


# ============================================================================================ store + cumulative
def stored() -> list[dict]:
    return c.read_jsonl(REPORT)


def append(recs: list[dict]) -> int:
    seen = {
        (r["date"], r["section"], r["rule"], r["sizing"]) for r in stored() if r.get("section") != "_accuracy"
    }
    seen_acc = {(r["date"], r["rule"]) for r in stored() if r.get("section") == "_accuracy"}
    new = []
    for r in recs:
        k = (r["date"], r["section"], r["rule"], r["sizing"])
        if r["section"] == "_accuracy":
            if (r["date"], r["rule"]) in seen_acc:
                continue
        elif k in seen:
            continue
        new.append(r)
    c.append_jsonl(REPORT, new)
    return len(new)


def cumulative(recs: list[dict]) -> dict[str, Any]:
    days = sorted({r["date"] for r in recs})  # a scored day with no bets still counts (zero-PnL day)
    rows: dict[tuple[str, str, str], dict[str, dict]] = defaultdict(dict)
    for r in recs:
        if r["section"].startswith("_"):  # _accuracy / _coverage carry no bets
            continue
        rows[(r["section"], r["rule"], r["sizing"])][r["date"]] = r
    out = []
    for (sec, rule, sz), by in sorted(rows.items()):
        series = [{"date": d, "bets": by[d]["bets"] if d in by else 0, "staked": by[d]["staked_u"] if d in by else 0.0,
                   "pnl": by[d]["pnl_u"] if d in by else 0.0} for d in days]  # fmt: skip
        s = core.day_stats(series, c.BOOT["resamples"], c.BOOT["seed"])
        x = np.array([v["pnl"] for v in series], float)
        z = (
            float(x.mean() / (x.std(ddof=1) / math.sqrt(len(x))))
            if len(x) > 1 and x.std(ddof=1) > 0
            else None
        )
        w = sum(by[d]["wins"] for d in by)
        lo = sum(by[d]["losses"] for d in by)
        out.append({"section": sec, "rule": rule, "sizing": sz, "days": len(days), "z_forward_holm_free": z,
                    "wins": w, "losses": lo, **{k: s.get(k) for k in ("bets", "staked", "units_net", "roi_pct",
                    "mean_daily", "mean_daily_ci95", "median_daily", "pct_positive_bet_days",
                    "pct_positive_bet_days_ci95", "worst_day", "max_drawdown", "bet_days")}})  # fmt: skip
    acc: dict[str, dict] = defaultdict(lambda: defaultdict(float))
    per_day_diff: dict[str, list[float]] = defaultdict(list)
    for r in recs:
        if r["section"] != "_accuracy" or r.get("withheld"):
            continue
        a = acc[r["market"]]
        for k in (
            "n",
            "sum_abs_err_served",
            "sum_abs_err_research",
            "n_binary",
            "sum_brier_served",
            "sum_brier_research",
        ):
            a[k] += r[k]
        if r["n"]:
            per_day_diff[r["market"]].append((r["sum_abs_err_served"] - r["sum_abs_err_research"]) / r["n"])
    accuracy = {}
    for m, a in acc.items():
        dd = np.array(per_day_diff[m])
        accuracy[m] = {
            "games": int(a["n"]),
            "days": len(dd),
            "mae_served": a["sum_abs_err_served"] / a["n"] if a["n"] else None,
            "mae_research": a["sum_abs_err_research"] / a["n"] if a["n"] else None,
            "brier_served": a["sum_brier_served"] / a["n_binary"] if a["n_binary"] else None,
            "brier_research": a["sum_brier_research"] / a["n_binary"] if a["n_binary"] else None,
            "z_daily_mae_gain_holm_free": float(dd.mean() / (dd.std(ddof=1) / math.sqrt(len(dd))))
            if len(dd) > 1 and dd.std(ddof=1) > 0
            else None,
        }
    return {"days": days, "rules": out, "accuracy": accuracy, "scored_while_sealed": not_rescored(recs)}


def not_rescored(recs: list[dict]) -> dict[str, list[str]]:
    """Per sealed market, the days whose research was withheld when scored and has not been scored since."""
    out = {}
    for m in SEALS:
        held = {r["date"] for r in recs if r["section"] == "_accuracy" and r.get("withheld") and r["market"] == m}
        held -= {r["date"] for r in recs
                 if r["section"] == "research_vs_served" and r["rule"].startswith(f"{m}:research")}  # fmt: skip
        if held:
            out[m] = sorted(held)
    return out


def render(cum: dict[str, Any]) -> str:
    def f(x: Any, nd: int = 2) -> str:
        return "-" if x is None else f"{x:+.{nd}f}"

    L = [
        "# NCAAB forward daily report (CLEAN game days >= 2026-11-27)",
        "",
        f"Generated by daily_report.py. Days scored: {', '.join(cum['days']) or 'none yet'}.",
        "The forward z is Holm-free and uncorrected for daily peeking or for the number of rules: a monitor only.",
        "",
        *(
            f"Scored while the {m} seal was closed and not since: {', '.join(held)}. The {m} rules withheld then "
            "count these as zero-PnL days; after the read, --day adds their bets (not the withheld accuracy row).\n"
            for m, held in cum.get("scored_while_sealed", {}).items()
        ),
        (
            "| Section | Rule | Sizing | Days | Bets | W-L | Net U | ROI | Mean/day [95% CI] | Median/day | "
            "Positive days [CI] | Worst day | Max DD | Forward z |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in cum["rules"]:
        ci = r.get("mean_daily_ci95")
        pc = r.get("pct_positive_bet_days_ci95")
        ci_s = "" if not ci else f" [{ci[0]:+.2f}, {ci[1]:+.2f}]"
        pos = r.get("pct_positive_bet_days")
        pos_s = "-" if pos is None else f"{pos:.0f}%" + ("" if not pc else f" [{pc[0]:.0f}, {pc[1]:.0f}]")
        dd = r.get("max_drawdown")
        dd_s = "-" if dd is None else f"{dd:.2f}"
        L.append(
            f"| {r['section']} | {r['rule']} | {r['sizing']} | {r['days']} | {r['bets']} | {r['wins']}-{r['losses']} | "
            f"{f(r['units_net'])} | {f(r['roi_pct'], 1)}% | {f(r.get('mean_daily'))}{ci_s} | "
            f"{f(r.get('median_daily'))} | {pos_s} | {f(r.get('worst_day'))} | {dd_s} | {f(r['z_forward_holm_free'])} |"
        )
    L += ["", "## Cumulative accuracy vs served (a sealed research model is withheld until its read is logged)", "",
          "| Market | Games / days | MAE served | MAE research | Brier served | Brier research | z (daily MAE gain) |",
          "|---|---|---|---|---|---|---|"]  # fmt: skip
    for m, a in cum["accuracy"].items():
        L.append(
            f"| {m} | {a['games']} / {a['days']} | {f(a['mae_served'], 3)} | {f(a['mae_research'], 3)} | "
            f"{f(a['brier_served'], 4)} | {f(a['brier_research'], 4)} | {f(a['z_daily_mae_gain_holm_free'])} |"
        )
    return "\n".join(L) + "\n"


def score_day(day: str, allow_partial: bool = False, dry_run: bool = False) -> list[dict]:
    check_day(day, dry_run)
    opened = open_seals()  # only after a single read, never merely after its gate
    recs, acc = research_section(day, allow_partial, opened)
    srecs, cov = shadow_section(day)
    out = recs + srecs + scoreboard_section(day, allow_partial, dry_run) + buyer_section(day)
    for a in acc:
        out.append({"section": "_accuracy", "rule": a["market"], "sizing": "-", **a})
    out.append({"date": day, "section": "_coverage", "rule": "shadow_log", "sizing": "-", **cov})
    return releasable(out, opened)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--day")
    g.add_argument("--through")
    p.add_argument("--allow-partial", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    if a.day:
        days = [a.day]
    else:
        last = a.through or c.et_today()
        done = {r["date"] for r in stored()}
        days = [d for d in frame.day_list(c.FIRST_CLEAN_DAY, last) if d < c.et_today() and d not in done]
        if not days:
            print(f"no complete unscored game day after {c.PROVISIONAL_LAST} (Eastern today {c.et_today()})")
    for day in days:
        if not a.dry_run and not a.day and not (fw.SERVING_BOXES / day).is_dir():
            print(f"{day}: REFUSED (no local box directory yet)")
            continue
        try:
            recs = score_day(day, a.allow_partial, a.dry_run)
        except SystemExit as e:
            if a.day:
                raise
            print(f"{day}: REFUSED ({e})")
            continue
        if a.dry_run:
            for r in recs:
                print(json.dumps(c.clean(r), sort_keys=True))
        else:
            print(day, "appended", append(recs))
    if not a.dry_run:
        cum = cumulative(releasable(stored(), open_seals()))  # earlier runs may have stored sealed rows
        c.write_json(c.OUT / "daily_report_cumulative.json", cum)
        REPORT_MD.write_text(render(cum), encoding="utf-8", newline="\n")
        print(REPORT_MD)
    return 0


_ = Path
if __name__ == "__main__":
    raise SystemExit(main())
