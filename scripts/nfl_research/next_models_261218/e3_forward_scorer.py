"""E3: paired forward scorer for NFL models from the ledger (plan: docs/research/nfl_next_models_2026-12-18.md).

Reads the SQLite ledger read-only. One row per (model, market, event): the settled row, which the daily run
writes as the last pre-kickoff re-price (earlier ones are `superseded`). Rows created after kickoff are
dropped. Probabilities are turned into one orientation per market (home win, home cover, over) so models
that logged opposite sides are still paired on the same game.

Windows: `seen` = kickoff before FORWARD_START (already looked at, descriptive only); `forward` = kickoff on
or after FORWARD_START (the clean evidence). Accuracy only; no prices or profit.

Usage: python scripts/nfl_research/next_models_261218/e3_forward_scorer.py [--ledger PATH]
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs/nfl_research/next_models_261218"
FORWARD_START = datetime(2026, 12, 19, 5, 0, tzinfo=UTC)  # 2026-12-19 00:00 ET, after the plan commit
SEEN_START = datetime(2026, 9, 1, tzinfo=UTC)
EPS = 1e-6
HOME_SIDE = {"moneyline": "home", "spread": "home", "total": "over"}
AWAY_SIDE = {"moneyline": "away", "spread": "away", "total": "under"}


def _ledger_path(arg: str | None) -> Path:
    if arg:
        return Path(arg)
    root = os.environ.get("MODEL_PREDICTION_RUNTIME_ROOT", "E:/model-prediction-runtime")
    return Path(root) / "ledgers" / "ledgers.db"


def _parse(ts: str) -> datetime:
    ts = ts.strip().replace("Z", "+00:00")
    if len(ts) >= 5 and ts[-5] in "+-" and ts[-3] != ":":
        ts = ts[:-2] + ":" + ts[-2:]
    dt = datetime.fromisoformat(ts)
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def load(ledger: Path) -> tuple[list[dict[str, object]], int]:
    con = sqlite3.connect(f"file:{ledger.as_posix()}?mode=ro", uri=True)
    q = (
        "select ledger_tier, event_id, model_id, market_type, selection, line, model_probability, result, "
        "created_at_utc, event_start_utc from ledger_records where lower(sport)='nfl' and status='settled' "
        "and result in ('win','loss')"
    )
    out: dict[tuple[str, str, str], dict[str, object]] = {}
    n_post_kickoff = 0
    for tier, ev, model, market, sel, line, p, result, created, start in con.execute(q):
        if market not in HOME_SIDE or p is None:
            continue
        kick, made = _parse(start), _parse(created)
        if kick < SEEN_START:
            continue
        if made > kick:
            n_post_kickoff += 1
            continue
        if sel == HOME_SIDE[market]:
            p_home, y_home = float(p), int(result == "win")
        elif sel == AWAY_SIDE[market]:
            p_home, y_home = 1.0 - float(p), int(result == "loss")
        else:
            continue
        key = (str(model), str(market), str(ev))
        home_line = None
        if line is not None and market == "spread":
            home_line = float(line) if sel == "home" else -float(line)
        elif line is not None:
            home_line = float(line)
        row = {"tier": tier, "event_id": str(ev), "model": model, "market": market, "line": home_line,
               "p": p_home, "y": y_home, "kickoff": kick, "created": made}
        # Flat and Main can both hold the game; keep the latest pre-kickoff row.
        if key not in out or made > out[key]["created"]:  # type: ignore[operator]
            out[key] = row
    return list(out.values()), n_post_kickoff


def _ll(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def summarise(rows: list[dict[str, object]], window: str) -> dict[str, object]:
    res: dict[str, object] = {}
    for market in HOME_SIDE:
        mrows = [r for r in rows if r["market"] == market]
        by_model: dict[str, dict[str, dict[str, object]]] = {}
        for r in mrows:
            by_model.setdefault(str(r["model"]), {})[str(r["event_id"])] = r
        singles = {}
        for m, d in sorted(by_model.items()):
            p = np.array([float(v["p"]) for v in d.values()])
            y = np.array([int(v["y"]) for v in d.values()])
            singles[m] = {"n": len(y), "brier": float(((p - y) ** 2).mean()), "log_loss": float(_ll(p, y).mean()),
                          "coin_flip_brier": 0.25,
                          "side_hit": float(((p > 0.5) == (y == 1)).mean())}
        pairs = []
        for a, b in combinations(sorted(by_model), 2):
            common = sorted(set(by_model[a]) & set(by_model[b]))
            if len(common) < 5:
                continue
            # The outcome depends on each row's own line; pair only rows priced on the same line.
            same = [e for e in common if by_model[a][e]["line"] == by_model[b][e]["line"]]
            pa = np.array([float(by_model[a][e]["p"]) for e in same])
            pb = np.array([float(by_model[b][e]["p"]) for e in same])
            y = np.array([int(by_model[a][e]["y"]) for e in same])
            d = _ll(pa, y) - _ll(pb, y)
            pairs.append({"a": a, "b": b, "n": len(same), "n_line_mismatch": len(common) - len(same),
                          "log_loss_diff_a_minus_b": float(d.mean()),
                          "se": float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else None,
                          "brier_diff_a_minus_b": float((((pa - y) ** 2) - ((pb - y) ** 2)).mean())})
        res[market] = {"models": singles, "paired": pairs}
    return {"window": window, "markets": res}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ledger")
    args = ap.parse_args()
    rows, n_post_kickoff = load(_ledger_path(args.ledger))
    seen = [r for r in rows if r["kickoff"] < FORWARD_START]  # type: ignore[operator]
    fwd = [r for r in rows if r["kickoff"] >= FORWARD_START]  # type: ignore[operator]
    report = {"generated_at_utc": datetime.now(UTC).isoformat(), "forward_start_utc": FORWARD_START.isoformat(),
              "settled_rows_dropped_created_after_kickoff": n_post_kickoff,
              "seen": summarise(seen, "seen (descriptive only)"), "forward": summarise(fwd, "forward")}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "e3_forward_scorer.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = ["# E3: NFL paired scorer from the ledger", "",
             f"Generated {report['generated_at_utc']}. Forward window starts {FORWARD_START.isoformat()}.",
             f"Settled rows dropped because they were created after kickoff: {n_post_kickoff}.", ""]
    for key in ("seen", "forward"):
        block = report[key]
        lines += [f"## {block['window']}", ""]
        for market, m in block["markets"].items():
            lines += [f"### {market}", "", "| Model | n | Brier | Log loss | Side hit |", "|---|---|---|---|---|"]
            for name, s in m["models"].items():
                lines.append(f"| {name} | {s['n']} | {s['brier']:.4f} | {s['log_loss']:.4f} | {s['side_hit']:.1%} |")
            if m["paired"]:
                lines += ["", "| A | B | n paired | Log-loss A-B | SE | Brier A-B | line mismatches dropped |",
                          "|---|---|---|---|---|---|---|"]
                for p in m["paired"]:
                    se = "" if p["se"] is None else f"{p['se']:.4f}"
                    lines.append(f"| {p['a']} | {p['b']} | {p['n']} | {p['log_loss_diff_a_minus_b']:+.4f} | {se} | "
                                 f"{p['brier_diff_a_minus_b']:+.4f} | {p['n_line_mismatch']} |")
            lines.append("")
    (OUT / "e3_forward_scorer.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
