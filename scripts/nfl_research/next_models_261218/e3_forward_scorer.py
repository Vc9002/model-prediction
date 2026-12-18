"""E3: paired forward scorer for NFL models (plan: docs/research/nfl_next_models_2026-12-18.md, section 6).

Predictions come from the SQLite ledger (read-only): for each (model, market, event) the latest row of any
status created at or before kickoff, so a game whose settled row was re-priced after kickoff falls back to
its last pre-kickoff `superseded` row. Flat and Main rows for one model collapse to that one row. Each run
merges these prediction rows (no outcomes) into a persistent per-game file, so the read does not depend on
the ledger keeping them until 2027.

Outcomes are graded from final scores in the game store, never from the ledger's result column, so voided
and never-settled rows are graded the same way as settled ones; pushes are counted and left out.
Probabilities are oriented to home win, home cover or over. Two models are paired on a game only when both
priced it on the same home-oriented line. Spread and total have one served model each, so each is paired
with an explicit constant reference, `reference:coin-flip-50` (50% on its own line); moneyline pairs the
served line-only model (`nfl-moneyline-line-lr-v5`) with the others.

Default run: counts only, no outcome metric for forward games. `--read` applies the written forward-read
rule (section 6 of the plan) once per pair, only for pairs with at least READ_MIN_PAIRED graded games, and
records the read in `e3_reads.json` so a pair can never be read twice. `--seen-metrics` prints descriptive
metrics for the pre-FORWARD_START window, which was already looked at.

Usage: python scripts/nfl_research/next_models_261218/e3_forward_scorer.py
       [--ledger PATH] [--games PATH] [--out DIR] [--read] [--seen-metrics]
"""

from __future__ import annotations

import argparse
import csv
import json
import sqlite3
import sys
from datetime import UTC, datetime, timedelta
from itertools import combinations
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUT = ROOT / "outputs/nfl_research/next_models_261218"
DEFAULT_GAMES = ROOT / "data/processed/nfl/games.jsonl"
FORWARD_START = datetime(2026, 12, 19, 5, 0, tzinfo=UTC)  # 2026-12-19 00:00 ET, after the plan commit
SEEN_START = datetime(2026, 9, 1, tzinfo=UTC)
EPS = 1e-6
HOME_SIDE = {"moneyline": "home", "spread": "home", "total": "over"}
AWAY_SIDE = {"moneyline": "away", "spread": "away", "total": "under"}
COIN = "reference:coin-flip-50"
COIN_MARKETS = ("spread", "total")
EASTERN = ZoneInfo("America/New_York")
# Forward-read rule (plan section 6), fixed 2026-12-18 before any forward outcome existed.
READ_MIN_PAIRED = 250
BOOT_DRAWS = 5000
SEED = 261218
ALPHA = 0.05
CAL_SLOPE_BAND = (0.8, 1.2)
SNAPSHOT_FIELDS = ("model", "market", "event_id", "tier", "status", "line", "p", "kickoff", "created")


def _default_ledger() -> Path:
    sys.path.insert(0, str(ROOT / "src"))
    from model_prediction.runtime_paths import RuntimePaths

    return RuntimePaths.resolve(require_external_runtime=True).ledgers_db


def _parse(ts: str | None) -> datetime | None:
    if not ts or not str(ts).strip():
        return None
    ts = str(ts).strip().replace("Z", "+00:00")
    if len(ts) >= 5 and ts[-5] in "+-" and ts[-3] != ":":
        ts = ts[:-2] + ":" + ts[-2:]
    try:
        dt = datetime.fromisoformat(ts)
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def home_line(market: str, selection: str, line: float | None) -> float | None:
    """Spread lines are stored as the selected side's handicap; totals and moneyline need no flip."""
    if line is None:
        return None
    if market == "spread":
        return float(line) if selection == "home" else -float(line)
    return float(line)


def load_predictions(ledger: Path) -> tuple[dict[tuple[str, str, str], dict[str, object]], dict[str, int]]:
    con = sqlite3.connect(f"file:{ledger.as_posix()}?mode=ro", uri=True)
    q = (
        "select ledger_tier, status, event_id, model_id, market_type, selection, line, model_probability, "
        "created_at_utc, event_start_utc from ledger_records where lower(sport)='nfl'"
    )
    out: dict[tuple[str, str, str], dict[str, object]] = {}
    counts = {"rows": 0, "no_kickoff_time": 0, "created_after_kickoff": 0, "unknown_selection": 0}
    for tier, status, ev, model, market, sel, line, p, created, start in con.execute(q):
        if market not in HOME_SIDE or p is None:
            continue
        counts["rows"] += 1
        kick, made = _parse(start), _parse(created)
        if kick is None or made is None:
            counts["no_kickoff_time"] += 1
            continue
        if kick < SEEN_START:
            continue
        if made > kick:
            counts["created_after_kickoff"] += 1
            continue
        if sel == HOME_SIDE[market]:
            p_home = float(p)
        elif sel == AWAY_SIDE[market]:
            p_home = 1.0 - float(p)
        else:
            counts["unknown_selection"] += 1
            continue
        key = (str(model), str(market), str(ev))
        row = {
            "model": str(model),
            "market": str(market),
            "event_id": str(ev),
            "tier": str(tier),
            "status": str(status),
            "line": home_line(str(market), str(sel), line),
            "p": p_home,
            "kickoff": kick.isoformat(),
            "created": made.isoformat(),
        }
        if key not in out or made.isoformat() > str(out[key]["created"]):
            out[key] = row
    con.close()
    return out, counts


def merge_snapshot(
    fresh: dict[tuple[str, str, str], dict[str, object]], path: Path
) -> dict[tuple[str, str, str], dict[str, object]]:
    """Keep every prediction row ever seen; a later pre-kickoff row for the same key replaces it."""
    merged: dict[tuple[str, str, str], dict[str, object]] = {}
    if path.exists():
        with path.open(encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                row: dict[str, object] = dict(r)
                row["line"] = None if r["line"] in ("", "None") else float(r["line"])
                row["p"] = float(r["p"])
                merged[(r["model"], r["market"], r["event_id"])] = row
    for key, row in fresh.items():
        if key not in merged or str(row["created"]) >= str(merged[key]["created"]):
            merged[key] = row
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=SNAPSHOT_FIELDS)
        w.writeheader()
        for key in sorted(merged):
            w.writerow({f: merged[key][f] for f in SNAPSHOT_FIELDS})
    tmp.replace(path)
    return merged


def load_scores(path: Path) -> dict[str, tuple[float, float]]:
    """event_id -> (home, away) final score, completed games only; the newest line per id wins."""
    scores: dict[str, tuple[float, float]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if str(rec.get("status")) != "completed":
            continue
        try:
            scores[str(rec["event_id"])] = (float(rec["home_score"]), float(rec["away_score"]))
        except (KeyError, TypeError, ValueError):
            continue
    return scores


def grade(market: str, line: float | None, score: tuple[float, float]) -> int | None:
    """1/0 for home win, home cover or over; None for a push or a tie."""
    home, away = score
    if market == "moneyline":
        value = home - away
    elif market == "spread":
        if line is None:
            return None
        value = home + line - away
    else:
        if line is None:
            return None
        value = home + away - line
    if value == 0:
        return None
    return int(value > 0)


def week_block(kickoff: datetime) -> str:
    """NFL week key: the Tuesday (ET) that starts the Thursday-to-Monday slate."""
    d = kickoff.astimezone(EASTERN).date()
    return (d - timedelta(days=(d.weekday() - 1) % 7)).isoformat()


def _ll(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def build_pairs(
    rows: dict[tuple[str, str, str], dict[str, object]],
    scores: dict[str, tuple[float, float]],
    forward: bool,
) -> dict[str, list[dict[str, object]]]:
    """Per market, every model pair with its paired games and its drop counts (no metrics)."""
    out: dict[str, list[dict[str, object]]] = {}
    for market in HOME_SIDE:
        by_model: dict[str, dict[str, dict[str, object]]] = {}
        for r in rows.values():
            kick = datetime.fromisoformat(str(r["kickoff"]))
            if r["market"] != market or (kick >= FORWARD_START) != forward:
                continue
            by_model.setdefault(str(r["model"]), {})[str(r["event_id"])] = r
        if market in COIN_MARKETS and by_model:
            # One served model logs this market, so the only honest pair is a 50% reference on the
            # same line (the first served model, by name, that priced the game).
            refs: dict[str, dict[str, object]] = {}
            for m in sorted(by_model):
                for ev, r in by_model[m].items():
                    refs.setdefault(ev, dict(r, model=COIN, p=0.5))
            by_model[COIN] = refs
        pairs = []
        for a, b in combinations(sorted(by_model), 2):
            common = sorted(set(by_model[a]) & set(by_model[b]))
            pair = {
                "a": a,
                "b": b,
                "n_common": len(common),
                "n_line_mismatch": 0,
                "n_ungraded": 0,
                "n_push": 0,
                "games": [],
            }
            for ev in common:
                ra, rb = by_model[a][ev], by_model[b][ev]
                if ra["line"] != rb["line"]:
                    pair["n_line_mismatch"] += 1  # type: ignore[operator]
                    continue
                if ev not in scores:
                    pair["n_ungraded"] += 1  # type: ignore[operator]
                    continue
                y = grade(market, ra["line"], scores[ev])  # type: ignore[arg-type]
                if y is None:
                    pair["n_push"] += 1  # type: ignore[operator]
                    continue
                kick = datetime.fromisoformat(str(ra["kickoff"]))
                pair["games"].append(
                    {
                        "event_id": ev,
                        "week": week_block(kick),
                        "kickoff": kick.isoformat(),  # type: ignore[union-attr]
                        "pa": float(ra["p"]),
                        "pb": float(rb["p"]),
                        "y": y,
                    }
                )  # type: ignore[arg-type]
            pair["n_paired"] = len(pair["games"])  # type: ignore[arg-type]
            if pair["n_common"]:
                pairs.append(pair)
        out[market] = pairs
    return out


def calibration_slope(p: np.ndarray, y: np.ndarray) -> float | None:
    """Slope of a logistic fit of y on logit(p) (Newton); 1.0 is calibrated."""
    x = np.log(np.clip(p, EPS, 1 - EPS) / (1 - np.clip(p, EPS, 1 - EPS)))
    if np.ptp(x) < 1e-9:
        return None  # a constant forecast has no slope
    beta = np.zeros(2)
    design = np.column_stack([np.ones_like(x), x])
    for _ in range(50):
        mu = 1 / (1 + np.exp(-design @ beta))
        w = mu * (1 - mu)
        hess = design.T @ (design * w[:, None])
        try:
            step = np.linalg.solve(hess, design.T @ (y - mu))
        except np.linalg.LinAlgError:
            return None
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            break
    return float(beta[1])


def pair_stats(games: list[dict[str, object]], rng: np.random.Generator) -> dict[str, object]:
    pa = np.array([float(g["pa"]) for g in games])  # type: ignore[arg-type]
    pb = np.array([float(g["pb"]) for g in games])  # type: ignore[arg-type]
    y = np.array([int(g["y"]) for g in games])  # type: ignore[call-overload]
    d = _ll(pa, y) - _ll(pb, y)
    weeks = np.array([str(g["week"]) for g in games])
    uniq = np.unique(weeks)
    sums = np.array([d[weeks == w].sum() for w in uniq])
    sizes = np.array([(weeks == w).sum() for w in uniq])
    idx = rng.integers(0, len(uniq), size=(BOOT_DRAWS, len(uniq)))
    boot = sums[idx].sum(axis=1) / sizes[idx].sum(axis=1)
    p_boot = max(2 * min(float((boot >= 0).mean()), float((boot <= 0).mean())), 1 / BOOT_DRAWS)
    order = np.argsort([str(g["kickoff"]) for g in games], kind="stable")
    half = len(order) // 2
    return {
        "n": len(games),
        "weeks": len(uniq),
        "log_loss_diff": float(d.mean()),
        "ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
        "p_boot": min(1.0, p_boot),
        "brier_diff": float((((pa - y) ** 2) - ((pb - y) ** 2)).mean()),
        "halves_log_loss_diff": [float(d[order[:half]].mean()), float(d[order[half:]].mean())],
        "slope_a": calibration_slope(pa, y),
        "slope_b": calibration_slope(pb, y),
    }


def holm(pvalues: list[float]) -> list[float]:
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def verdict(s: dict[str, object]) -> str:
    """A_BETTER / B_BETTER need every condition of plan section 6; anything else is INCONCLUSIVE."""
    lo, hi = s["ci95"]  # type: ignore[misc]
    h1, h2 = s["halves_log_loss_diff"]  # type: ignore[misc]
    lo_band, hi_band = CAL_SLOPE_BAND
    ok = s["p_holm"] < ALPHA  # type: ignore[operator]
    slope_a, slope_b = s["slope_a"], s["slope_b"]
    if (
        ok
        and hi < 0
        and s["brier_diff"] < 0
        and h1 < 0
        and h2 < 0
        and slope_a is not None
        and lo_band <= slope_a <= hi_band
    ):  # type: ignore[operator]
        return "A_BETTER"
    if (
        ok
        and lo > 0
        and s["brier_diff"] > 0
        and h1 > 0
        and h2 > 0
        and (slope_b is None or lo_band <= slope_b <= hi_band)
    ):  # type: ignore[operator]
        return "B_BETTER"  # a constant reference has no slope to check
    return "INCONCLUSIVE"


def run_read(pairs: dict[str, list[dict[str, object]]], reads_path: Path) -> list[dict[str, object]]:
    done = json.loads(reads_path.read_text(encoding="utf-8")) if reads_path.exists() else []
    read_keys = {(r["market"], r["a"], r["b"]) for r in done}
    ready = [
        (m, p)
        for m, ps in pairs.items()
        for p in ps
        if p["n_paired"] >= READ_MIN_PAIRED and (m, p["a"], p["b"]) not in read_keys
    ]  # type: ignore[operator]
    if not ready:
        return []
    rng = np.random.default_rng(SEED)
    results = []
    for market, p in ready:
        s = pair_stats(p["games"], rng)  # type: ignore[arg-type]
        results.append({"market": market, "a": p["a"], "b": p["b"], **s})
    for r, adj in zip(results, holm([float(r["p_boot"]) for r in results]), strict=True):  # type: ignore[arg-type]
        r["p_holm"] = adj
        r["verdict"] = verdict(r)
        r["read_at_utc"] = datetime.now(UTC).isoformat()
    reads_path.write_text(json.dumps(done + results, indent=2), encoding="utf-8")
    return results


def seen_metrics(pairs: dict[str, list[dict[str, object]]]) -> list[str]:
    lines = [
        "## Seen window (kickoff before FORWARD_START, already looked at; descriptive only)",
        "",
        "| Market | A | B | n | Log-loss A-B | Brier A-B |",
        "|---|---|---|---|---|---|",
    ]
    for market, ps in pairs.items():
        for p in ps:
            g = p["games"]
            if not g:
                continue
            pa = np.array([x["pa"] for x in g])  # type: ignore[index]
            pb = np.array([x["pb"] for x in g])  # type: ignore[index]
            y = np.array([x["y"] for x in g])  # type: ignore[index]
            lines.append(
                f"| {market} | {p['a']} | {p['b']} | {len(g)} | {(_ll(pa, y) - _ll(pb, y)).mean():+.4f} | "
                f"{(((pa - y) ** 2) - ((pb - y) ** 2)).mean():+.4f} |"
            )
    return lines + [""]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ledger")
    ap.add_argument("--games", default=str(DEFAULT_GAMES))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--read", action="store_true", help="apply the forward-read rule to ready pairs, once")
    ap.add_argument("--seen-metrics", action="store_true")
    args = ap.parse_args(argv)
    out = Path(args.out)
    ledger = Path(args.ledger) if args.ledger else _default_ledger()
    fresh, counts = load_predictions(ledger)
    rows = merge_snapshot(fresh, out / "e3_prediction_rows.csv")
    scores = load_scores(Path(args.games))
    fwd = build_pairs(rows, scores, forward=True)
    now = datetime.now(UTC)
    lines = [
        "# E3: NFL paired forward scorer (counts)",
        "",
        (
            f"Generated {now.isoformat()}. Forward window starts {FORWARD_START.isoformat()}; read rule: "
            f"plan section 6 (at least {READ_MIN_PAIRED} graded paired games per pair, read once)."
        ),
        f"Ledger rows: {counts}. Prediction rows kept (merged snapshot): {len(rows)}.",
        "",
        "| Market | A | B | Common games | Paired and graded | Line mismatch | Not yet graded | Push | Ready |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    count_json = []
    for market, ps in fwd.items():
        if not ps:
            lines.append(f"| {market} | none | none | 0 | 0 | 0 | 0 | 0 | no forward pair yet |")
        for p in ps:
            ready = p["n_paired"] >= READ_MIN_PAIRED  # type: ignore[operator]
            lines.append(
                f"| {market} | {p['a']} | {p['b']} | {p['n_common']} | {p['n_paired']} | "
                f"{p['n_line_mismatch']} | {p['n_ungraded']} | {p['n_push']} | {'yes' if ready else 'no'} |"
            )
            count_json.append({k: v for k, v in p.items() if k != "games"} | {"market": market})
    lines.append("")
    if args.seen_metrics:
        lines += seen_metrics(build_pairs(rows, scores, forward=False))
    report: dict[str, object] = {
        "generated_at_utc": now.isoformat(),
        "forward_start_utc": FORWARD_START.isoformat(),
        "ledger_counts": counts,
        "forward_pairs": count_json,
    }
    if args.read:
        results = run_read(fwd, out / "e3_reads.json")
        if not results:
            print("No pair is ready for a read (or every ready pair was already read).", file=sys.stderr)
        else:
            report["reads"] = results
            lines += [
                "## Forward read (plan section 6)",
                "",
                (
                    "| Market | A | B | n | Weeks | Log-loss A-B [95% CI] | Holm p | Brier A-B | Halves | "
                    "Slope A | Slope B | Verdict |"
                ),
                "|---|---|---|---|---|---|---|---|---|---|---|---|",
            ]
            for r in results:
                lo, hi = r["ci95"]  # type: ignore[misc]
                h1, h2 = r["halves_log_loss_diff"]  # type: ignore[misc]
                sa = "" if r["slope_a"] is None else f"{r['slope_a']:.2f}"
                sb = "" if r["slope_b"] is None else f"{r['slope_b']:.2f}"
                lines.append(
                    f"| {r['market']} | {r['a']} | {r['b']} | {r['n']} | {r['weeks']} | "
                    f"{r['log_loss_diff']:+.4f} [{lo:+.4f}, {hi:+.4f}] | {r['p_holm']:.3f} | "
                    f"{r['brier_diff']:+.4f} | {h1:+.4f} / {h2:+.4f} | {sa} | {sb} | {r['verdict']} |"
                )
    out.mkdir(parents=True, exist_ok=True)
    (out / "e3_forward_scorer.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out / "e3_forward_scorer.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
