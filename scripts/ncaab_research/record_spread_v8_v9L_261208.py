"""Pick record of serving spread v8 against v9-with-the-line on the same 2026-27 games, through 12-07.

Operator order 2026-12-08: win rate, ROI, PnL and who wins the disagreements. A record only, never a reason
to promote (root CLAUDE.md). Predictions, lines and finals are the ones the v9 comparison froze; this adds
the stored price of each chosen line.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import eval_spread_v9 as sp
import numpy as np
import pandas as pd

from model_prediction.portfolio.auto_executor import taker_fee_per_share

OUT = sp.REPO / "outputs" / "ncaab" / "spread_v9"
LEDGER = Path("E:/model-prediction-runtime/ledgers/ledgers.db")
MIN_EDGE = 0.035  # Main's edge bar only: its line, divergence and games-played limits are not applied
BOOK_GAP = 0.02  # median bid-ask on archived NCAAB main spread lines
MODELS = {"v8": ("v8_raw", "v8_raw_sc", "v8_raw_df"), "v9": ("v9L", "v9L_sc", "v9L_df")}


def chosen_prices(frame: pd.DataFrame, gap: float) -> pd.DataFrame:
    """Home and away ask of each game's chosen line; one side is stored, the other is its complement."""
    games, _ = sp.season_2027()
    finals = {sp.pair_key(sp.lc.et_day(g.event_start_utc), g.home_team, g.away_team): g for g in games}
    flat, _ = sp.load_flat_rows(LEDGER, {k: g.event_start_utc for k, g in finals.items()})
    rows, _ = sp.main_line_rows([r for r in flat if r["market_type"] == "spread" and r["line"] is not None])
    wanted = dict(zip(frame["event_id"], frame["line"], strict=True))
    out = []
    for key, row in rows.items():
        game = finals.get(key)
        if game is None or game.event_id not in wanted or row["market_probability"] in (None, ""):
            continue
        if not np.isclose(sp.home_line(row, game.home_team), wanted[game.event_id]):
            raise AssertionError(f"line changed since the comparison: {game.event_id}")
        ask = float(row["market_probability"])
        stored_home = sp.team_key(sp.selected_team(row)) == sp.team_key(game.home_team)
        other = min(0.99, 1.0 - ask + gap)
        out.append(
            {
                "event_id": game.event_id,
                "ask_home": ask if stored_home else other,
                "ask_away": other if stored_home else ask,
                "stored_home": stored_home,
                "pick_id": row["pick_id"],
            }
        )
    return pd.DataFrame(out)


def executable_ids(pick_ids: list[str]) -> set[str]:
    """Rows priced at a real ask. The others carry an indicative or placeholder price nobody could buy."""
    conn = sqlite3.connect(f"file:{LEDGER.as_posix()}?mode=ro", uri=True)
    try:
        sql = "SELECT json_extract(decision_payload_json,'$.sportsbook') FROM ledger_records WHERE pick_id=?"
        return {
            p for p in pick_ids if conn.execute(sql, (p,)).fetchone()[0] == "polymarket_us_executable_ask"
        }
    finally:
        conn.close()


def load() -> pd.DataFrame:
    pred = pd.read_parquet(OUT / "predictions_2026_27.parquet")
    finals = json.loads((OUT / "compare_finals.json").read_text(encoding="utf-8"))
    pred["margin"] = [finals[e][0] - finals[e][1] for e in pred["event_id"]]
    return pred


def picks(d: pd.DataFrame, name: str) -> pd.DataFrame:
    mean, scale, dof = (d[c].to_numpy(float) for c in MODELS[name])
    line = d["line"].to_numpy(float)
    p_home = sp.cover_prob(mean, scale, dof, line)
    home = p_home > 0.5
    ask = np.where(home, d["ask_home"], d["ask_away"])
    diff = d["margin"].to_numpy(float) - line
    push = diff == 0
    won = (diff > 0) == home
    pnl = np.where(push, 0.0, np.where(won, (1.0 - ask) / ask, -1.0))
    fee = np.array([taker_fee_per_share(a) / a for a in ask])
    return pd.DataFrame(
        {
            "home": home,
            "won": won & ~push,
            "push": push,
            "pnl": pnl,
            "pnl_fee": pnl - fee,
            "edge": np.where(home, p_home, 1.0 - p_home) - ask,
        }
    )


def record(p: pd.DataFrame, mask: np.ndarray) -> dict[str, float]:
    q = p[mask]
    wins, pushes = int(q["won"].sum()), int(q["push"].sum())
    n = len(q)
    return {
        "bets": n,
        "wins": wins,
        "losses": n - wins - pushes,
        "pushes": pushes,
        "win_rate": wins / max(n - pushes, 1),
        "pnl_units": float(q["pnl"].sum()),
        "roi": float(q["pnl"].sum() / max(n, 1)),
        "pnl_after_fee": float(q["pnl_fee"].sum()),
        "roi_after_fee": float(q["pnl_fee"].sum() / max(n, 1)),
    }


def pnl_gap_ci(dates: np.ndarray, a: np.ndarray, b: np.ndarray) -> list[float]:
    """95% interval of the total PnL difference (b - a), resampling whole game dates."""
    per_day = pd.Series(b - a).groupby(dates).sum().to_numpy()
    rng = np.random.default_rng(20261208)
    totals = per_day[rng.integers(0, len(per_day), (4000, len(per_day)))].sum(axis=1)
    return [float(v) for v in np.percentile(totals, [2.5, 97.5])]


def compare(d: pd.DataFrame) -> dict[str, object]:
    a, b = picks(d, "v8"), picks(d, "v9")
    everything = np.ones(len(d), dtype=bool)
    split = (a["home"] != b["home"]).to_numpy()
    bet_a, bet_b = (a["edge"] >= MIN_EDGE).to_numpy(), (b["edge"] >= MIN_EDGE).to_numpy()
    dates = d["game_date"].to_numpy(str)
    return {
        "games": len(d),
        "every_game": {
            "v8": record(a, everything),
            "v9": record(b, everything),
            "pnl_gap_v9_minus_v8_ci95": pnl_gap_ci(dates, a["pnl"].to_numpy(), b["pnl"].to_numpy()),
        },
        "edge_at_least_bar": {
            "v8": record(a, bet_a),
            "v9": record(b, bet_b),
            "pnl_gap_v9_minus_v8_ci95": pnl_gap_ci(
                dates, np.where(bet_a, a["pnl"], 0.0), np.where(bet_b, b["pnl"], 0.0)
            ),
        },
        "disagreements_every_game": {
            "games": int(split.sum()),
            "v8": record(a, split),
            "v9": record(b, split),
        },
        "disagreements_bar": {
            "both_bet_opposite_sides": {
                "v8": record(a, bet_a & bet_b & split),
                "v9": record(b, bet_a & bet_b & split),
            },
            "only_v8_bets": record(a, bet_a & ~bet_b),
            "only_v9_bets": record(b, bet_b & ~bet_a),
            "both_bet_same_side": record(a, bet_a & bet_b & ~split),
        },
    }


def winners(pred: pd.DataFrame) -> dict[str, object]:
    d = pred[pred["line"].notna() & (pred["margin"] != 0)]
    a, b = d["v8_raw"] > 0, d["v9L"] > 0
    home_won = d["margin"] > 0
    split = a != b
    return {
        "games": len(d),
        "v8_winner_correct": float((a == home_won).mean()),
        "v9_winner_correct": float((b == home_won).mean()),
        "disagreements": int(split.sum()),
        "v8_right_on_disagreements": int((a == home_won)[split].sum()),
        "v9_right_on_disagreements": int((b == home_won)[split].sum()),
    }


def main() -> None:
    pred = load()
    lined = pred[pred["line"].notna()]
    result: dict[str, object] = {"all_final_games": len(pred), "games_with_a_line": len(lined)}
    for label, gap in (("book_gap_2c", BOOK_GAP), ("book_gap_0c", 0.0), ("book_gap_6c", 0.06)):
        d = lined.merge(chosen_prices(lined, gap), on="event_id", how="inner").reset_index(drop=True)
        result[label] = compare(d)
        result["priced_games"] = len(d)
        real = d[d["pick_id"].isin(executable_ids(list(d["pick_id"])))].reset_index(drop=True)
        result[f"{label}_executable_only"] = compare(real)
    result["winner"] = winners(pred)
    sp.write_json(OUT / "record_v8_v9L_261208.json", result)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
