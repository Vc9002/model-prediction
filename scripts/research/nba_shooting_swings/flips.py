"""Late injury-status flips: do changes after the decision time explain margin / total residuals?

Decision time = tip minus 60 minutes (the project's DECISION_LEAD). For every rotation player
(last 10 team games) the official report gives a status at the decision time and at the last
pre-tip report ("final"); the box gives who actually played. Per side, in rotation minutes:

    D = sum mpg*(1 - p_play(status at decision))      what the model's avail group already uses
    F = sum mpg*(1 - p_play(status at last report))   adds the late report changes
    A = sum mpg*(1 - played)                          hindsight truth (includes unreported absences)

F-D is the late-flip term, A-F what no report showed. Neither is a usable pre-game feature; they
are used only to explain residuals of the ridge_all predictions saved by study.py.

  python flips.py val|hold      (hold reads holdout_results.json written by study.py holdout)
  python flips.py runtime       (outcome-free status-transition table from runtime injury rows)
"""

from __future__ import annotations

import gzip
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import OUT, P_PLAY

RUNTIME_INJ = Path("E:/model-prediction-runtime/injury_reports/nba")
ET = ZoneInfo("America/New_York")
N_BOOT = 2000


def played_map() -> dict[tuple[str, str], float]:
    out = {}
    with gzip.open(OUT / "player_games.jsonl.gz", "rt", encoding="utf-8") as h:
        for line in h:
            r = json.loads(line)
            out[(r["event_id"], r["pid"])] = r["min"]
    return out


def ols_boot(y: np.ndarray, x: np.ndarray, dates: np.ndarray) -> dict:
    xc = np.column_stack([np.ones(len(y)), x])
    beta = np.linalg.lstsq(xc, y, rcond=None)[0]
    udates, inv = np.unique(dates, return_inverse=True)
    rng = np.random.default_rng(3)
    members = [np.where(inv == i)[0] for i in range(len(udates))]
    bs = []
    for _ in range(N_BOOT):
        pick = rng.integers(0, len(udates), len(udates))
        idx = np.concatenate([members[i] for i in pick])
        bs.append(np.linalg.lstsq(xc[idx], y[idx], rcond=None)[0])
    bs_a = np.array(bs)
    res = y - xc @ beta
    return {
        "coef": beta[1:].tolist(),
        "lo": np.quantile(bs_a, 0.025, axis=0)[1:].tolist(),
        "hi": np.quantile(bs_a, 0.975, axis=0)[1:].tolist(),
        "r2": float(1 - res.var() / y.var()),
    }


def flip_test(results_file: str) -> dict:
    results = json.loads((OUT / results_file).read_text())
    played = played_map()
    feats = {}
    with open(OUT / "features.jsonl", encoding="utf-8") as h:
        for line in h:
            r = json.loads(line)
            if r.get("flip"):
                feats[r["event_id"]] = r
    out: dict = {"file": results_file}
    table = Counter()
    played_by_pair: dict[tuple[str, str], list[float]] = defaultdict(list)
    for key in ("A_margin", "A_total", "B_margin", "B_total"):
        if key not in results:
            continue
        r = results[key]
        ids = r["_test_ids"]
        y = np.array(r["_y"])
        pred = np.array(r["_pred"]["ridge_all"])
        resid = y - pred
        keep, dec, late, hind, d_all = [], [], [], [], []
        for i, ev in enumerate(ids):
            fr = feats.get(ev)
            if fr is None:
                continue
            vals = {}
            for side in ("h", "a"):
                D = F = A = 0.0
                for pid, _name, mpg, _q, st_d, st_f in fr["flip"][side]:
                    mins = played.get((ev, pid), 0.0)
                    D += mpg * (1 - P_PLAY.get(st_d, 0.5))
                    F += mpg * (1 - P_PLAY.get(st_f, 0.5))
                    A += mpg * (0.0 if mins > 0 else 1.0)
                    if key == "A_margin" and mpg >= 10:
                        table[(st_d, st_f)] += 1
                        played_by_pair[(st_d, st_f)].append(1.0 if mins > 0 else 0.0)
                vals[side] = (D, F - D, A - F)
            sign = -1 if key.endswith("margin") else 1
            keep.append(i)
            dec.append(vals["h"][0] + sign * vals["a"][0])
            late.append(vals["h"][1] + sign * vals["a"][1])
            hind.append(vals["h"][2] + sign * vals["a"][2])
            d_all.append(r["_dates"][i] if "_dates" in r else ev)
        if len(keep) < 50:
            continue
        yy = resid[keep]
        dates = np.array(d_all)
        res = {
            "n": len(keep),
            "sd_late_flip_minutes": float(np.std(late)),
            "share_games_with_late_flip": float(np.mean(np.abs(late) > 1e-9)),
            "sd_hindsight_surprise_minutes": float(np.std(hind)),
            "resid_on_decision_minutes": ols_boot(yy, np.array(dec)[:, None], dates),
            "resid_on_late_flip": ols_boot(yy, np.array(late)[:, None], dates),
            "resid_on_hindsight_surprise": ols_boot(yy, np.array(hind)[:, None], dates),
            "resid_on_all_three": ols_boot(yy, np.column_stack([dec, late, hind]), dates),
        }
        out[key] = res
    out["status_transitions_tierA_val_window"] = {
        f"{a}->{b}": {"n": n, "p_played": float(np.mean(played_by_pair[(a, b)]))}
        for (a, b), n in sorted(table.items(), key=lambda kv: -kv[1])
        if n >= 15
    }
    return out


def runtime_transitions() -> dict:
    """Outcome-free: status at decision time vs at the last pre-tip report, 2026-11-21 onward."""
    seq: dict[tuple[str, str, str], list[tuple[datetime, str]]] = defaultdict(list)
    tip: dict[tuple[str, str], datetime] = {}
    for f in sorted(RUNTIME_INJ.glob("*/rows.jsonl")):
        with open(f, encoding="utf-8") as h:
            for line in h:
                r = json.loads(line)
                if not r.get("consistent", True) or not r.get("player_name"):
                    continue  # team-level 'not yet submitted' rows carry no player
                hh, mm = r["game_time_et"].split(" ")[0].split(":")
                hour = int(hh) % 12 + 12  # the report prints a 12h clock with no AM/PM; NBA tips are PM ET
                day = datetime.fromisoformat(r["game_date"])
                t = datetime(day.year, day.month, day.day, hour, int(mm), tzinfo=ET)
                g = (r["game_date"], r["matchup"])
                tip[g] = t.astimezone(ZoneInfo("UTC"))
                seq[(r["game_date"], r["matchup"], r["player_name"] + "|" + r["team_tricode"])].append(
                    (datetime.fromisoformat(r["published_at_utc"]), r["status"])
                )
    # capture is right-censored for games not yet played: keep only games whose last report is
    # within 75 minutes of tip (otherwise "final" is just the latest report so far)
    last_report: dict[tuple[str, str], datetime] = {}
    for (gd, mu, _player), obs in seq.items():
        ts = [x for x, _s in obs if x <= tip[(gd, mu)]]
        if ts:
            last_report[(gd, mu)] = max(last_report.get((gd, mu), max(ts)), max(ts))
    complete = {g for g, ts in last_report.items() if tip[g] - ts <= timedelta(minutes=75)}
    pairs = Counter()
    games = set()
    for (gd, mu, player), obs in seq.items():
        t = tip[(gd, mu)]
        if (gd, mu) not in complete:
            continue
        dec_t = t - timedelta(minutes=60)
        d = [s for ts, s in sorted(obs) if ts <= dec_t]
        fin = [s for ts, s in sorted(obs) if ts <= t]
        if not d or not fin:
            continue
        pairs[(d[-1], fin[-1])] += 1
        games.add((gd, mu))
    changed = sum(n for (a, b), n in pairs.items() if a != b)
    total = sum(pairs.values())
    return {
        "games": len(games),
        "player_rows": total,
        "changed_between_decision_and_tip": changed,
        "transitions": {f"{a}->{b}": n for (a, b), n in pairs.most_common() if a != b},
        "unchanged_by_status": {a: n for (a, b), n in pairs.items() if a == b},
        "games_excluded_incomplete_capture": len({g for g in tip if g not in complete}),
        "assumption": "tip time parsed from the 12h report clock as PM ET; no outcomes used",
    }


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "runtime":
        res = runtime_transitions()
        (OUT / "flip_runtime.json").write_text(json.dumps(res, indent=1))
    else:
        res = flip_test("val_results.json" if cmd == "val" else "holdout_results.json")
        (OUT / f"flip_{cmd}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
