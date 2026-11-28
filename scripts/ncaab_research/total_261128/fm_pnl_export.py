"""DESCRIPTIVE per-game export of the already-logged PnL read (addendum d1c62d41f4c1). No new inference.

    python fm_pnl_export.py --allow-2027-outcomes

The one-read guard in ``fm_pnl`` is untouched. The read persisted only aggregates, so this step re-runs the IDENTICAL
pinned join and grading (``fm_pnl.FRAME`` + ``forward.join_outcomes`` on the same local finals + ``fm_pnl.grade``)
and is allowed ONLY when: the PnL read is already logged for the pinned addendum, the addendum / frame / coverage
still match their pins, and the per-arm aggregates it recomputes equal ``pnl_result.json`` exactly (else it refuses
and writes nothing). It adds no outcome source, arm, rule or test; it only shows the games behind the published
numbers.

Writes ``outputs/ncaab/total_261128/pnl_per_game.csv`` and ``outputs/ncaab/ncaab_atlas_vs_production_games_261128.md``.
"""

from __future__ import annotations

import argparse
from typing import Any

import fm_common as c
import fm_pnl as fp
import numpy as np
import pandas as pd

fw = c.fw
CSV = c.OUT / "pnl_per_game.csv"
DOC = c.REPO / "outputs" / "ncaab" / "ncaab_atlas_vs_production_games_261128.md"
ARM_NAME = {"A": "A served", "B": "B prod every game", "C": "C atlas pinned", "D": "D atlas engine-only"}


def short_names() -> dict[str, str]:
    out: dict[str, str] = {}
    for evs in fw.load_ext_schedule().values():
        for e in evs:
            for s in ("home", "away"):
                if e.get(f"{s}_team") and e.get(f"{s}_short"):
                    out[fw.norm_name(e[f"{s}_team"])] = str(e[f"{s}_short"])
    return out


def side_label(m: str, s: float) -> str:
    if s == 0:
        return "-"
    return ("over" if s > 0 else "under") if m == "total" else ("home" if s > 0 else "away")


def per_game(j: pd.DataFrame, graded: dict[tuple[str, str], pd.DataFrame]) -> pd.DataFrame:
    names = short_names()
    rows = []
    for r in j.itertuples():
        m = r.market_type
        sh = names.get(fw.norm_name(r.home_team), r.home_team)
        sa = names.get(fw.norm_name(r.away_team), r.away_team)
        rec: dict[str, Any] = {"market": m, "date": r.game_day, "game": f"{sa} @ {sh}",
                               "line": None if m == "moneyline" else r.price_line,
                               "line_meaning": {"total": "total", "spread": "home must win by more than",
                                                "moneyline": ""}[m],
                               "price_basis": r.price_basis,
                               "final": None if pd.isna(r.pts_home) else f"{int(r.pts_away)}-{int(r.pts_home)}",
                               "actual": None if pd.isna(r.pts_home) else (r.actual_total if m == "total" else r.actual_margin)}  # fmt: skip
        p_home = {
            "A": r.p_served,
            "B": r.p_served,
            "C": r.atlas_prob if m == "moneyline" else np.nan,
            "D": r.d_p,
        }
        for arm in fp.ARMS:
            s = getattr(r, f"side_{arm}")
            g = graded[(m, arm)]
            hit = g[g["pick_id"] == r.pick_id]
            ph = p_home[arm]
            rec[f"{arm}_side"] = side_label(m, s)
            rec[f"{arm}_p_side_pct"] = None if s == 0 or pd.isna(ph) else 100 * (ph if s > 0 else 1 - ph)
            rec[f"{arm}_price_pct"] = None if s == 0 else 100 * getattr(r, f"ask_{arm}")
            if len(hit):
                w = hit["won"].iloc[0]
                rec[f"{arm}_result"] = "P" if pd.isna(w) else ("W" if w == 1 else "L")
                rec[f"{arm}_net_u"] = float(hit["pnl"].iloc[0])
            else:
                rec[f"{arm}_result"] = "no bet" if s == 0 else "ungraded"
                rec[f"{arm}_net_u"] = None
        rows.append(rec)
    return pd.DataFrame(rows).sort_values(["market", "date", "game"]).reset_index(drop=True)


def check_reproduces(res: dict[str, Any], graded: dict[tuple[str, str], pd.DataFrame]) -> None:
    for m in fp.MARKETS:
        for arm in fp.ARMS:
            want = res["markets"][m]["arms"][arm]["combined"]
            got = fp.stats(graded[(m, arm)])
            for k in ("bets", "wins", "losses", "pushes"):
                if want.get(k, 0) != got.get(k, 0):
                    c.refuse(f"export does not reproduce the logged read: {m} {arm} {k}")
            if want.get("bets") and abs(want["units_net"] - got["units_net"]) > 1e-9:
                c.refuse(f"export does not reproduce the logged read: {m} {arm} units")


def f1(x: Any, nd: int = 1) -> str:
    return "" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def u(x: Any) -> str:
    return "" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:+.2f}"


def arm_cell(r: pd.Series, arm: str) -> str:
    if r[f"{arm}_side"] == "-":
        return "no bet"
    return f"{r[f'{arm}_side']} {f1(r[f'{arm}_p_side_pct'], 0)}% @{f1(r[f'{arm}_price_pct'], 0)}c {r[f'{arm}_result']} {u(r[f'{arm}_net_u'])}"


def render(pg: pd.DataFrame) -> str:
    L = ["# ncaab-atlas vs production: every game, side by side, 2026-11-28", "",
         ("Written for Vincent. DESCRIPTIVE: these are the games behind the PnL read already logged under addendum "
         "`d1c62d41f4c1` (`ncaab_atlas_vs_production_pnl_261128.md`). Nothing new was inferred."), "",
         ("- **How the rows were rebuilt.** The read kept only totals, so `fm_pnl_export.py` re-ran the identical pinned "
         "join and grading on the same local finals. It checked that every arm's bets, W-L-P and net units equal the "
         "logged read exactly (they do), and it refuses otherwise. The one-read guard was not touched."),
         ("- **Columns.** Arm cells read: side, the model's probability for that side, the price paid in cents, "
         "W/L/P, net U (flat 1U of cost at ask + fee 0.07 x p x (1 - p))."),
         "- **Lines.** For spreads the line is the home margin to beat (+7.5 = home favoured by 7.5). The final is away-home.",
         "- **Price.** `real` = real two-sided Polymarket ask; `proxy` = ESPN close consensus fair + 1c at the ESPN close line.",
         ("- **Arms.** A = the served ledger pick; B = the production model's side on every game; C = atlas as pinned "
         "(NO BET on total / spread: its P is exactly 50%); D = atlas engine-only."),
         (
            "- **Why a probability can show under 50%.** A and B show the served row's own probability at the served "
            "row's line. On proxy-priced rows the side was chosen at the ESPN close line (as pinned), so where the two "
            "lines differ the served side can carry a probability under 50% at its own line."
        ),
        "- **Every day is PROVISIONAL** (read by earlier phases).", ""]  # fmt: skip
    for m in fp.MARKETS:
        x = pg[pg["market"] == m]
        title = {"total": "Total", "spread": "Spread", "moneyline": "Moneyline"}[m]
        L += [f"## {title}", ""]
        opp = x[(x["B_side"] != "-") & (x["D_side"] != "-") & (x["B_side"] != x["D_side"])]
        graded_opp = opp[opp["B_result"].isin(["W", "L", "P"])]
        bw = int((graded_opp["B_result"] == "W").sum())
        dw = int((graded_opp["D_result"] == "W").sum())
        pushes = int((graded_opp["B_result"] == "P").sum())
        L += [f"### Games where atlas engine-only (D) and production (B) took opposite sides: {len(opp)}", "",
              (f"Production was right on **{bw}**, atlas engine-only on **{dw}**, pushes {pushes}, ungraded "
              f"{len(opp) - len(graded_opp)}. Net U on these games: production {u(graded_opp['B_net_u'].sum())}, "
              f"atlas engine-only {u(graded_opp['D_net_u'].sum())}."), "",
              "| Date | Game | Line | Price | Final | Actual | Production (B) | Atlas engine-only (D) | Right |",
              "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for _i, r in opp.iterrows():
            right = {"W": "production", "L": "atlas", "P": "push"}.get(r["B_result"], "ungraded")
            L.append(f"| {r['date'][5:]} | {r['game']} | {f1(r['line'])} | {r['price_basis']} | {r['final'] or ''} | "
                     f"{f1(r['actual'], 0)} | {arm_cell(r, 'B')} | {arm_cell(r, 'D')} | {right} |")  # fmt: skip
        L += ["", "### Cumulative net U by date (flat 1U)", "",
              "| Date | Games | " + " | ".join(ARM_NAME[a] for a in fp.ARMS) + " |",
              "|---|---|" + "---|" * len(fp.ARMS)]  # fmt: skip
        cum = dict.fromkeys(fp.ARMS, 0.0)
        for d, g in x.groupby("date"):
            for a in fp.ARMS:
                cum[a] += float(g[f"{a}_net_u"].fillna(0).sum())
            cells = " | ".join(
                "no bets" if (g[f"{a}_side"] == "-").all() and cum[a] == 0 else u(cum[a]) for a in fp.ARMS
            )
            L.append(f"| {d[5:]} | {len(g)} | {cells} |")
        L += ["", f"### Every game ({len(x)})", "",
              "| Date | Game | Line | Price | Final | Actual | A served | B prod every game | C atlas pinned | D atlas engine-only |",
              "|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for _i, r in x.iterrows():
            L.append(f"| {r['date'][5:]} | {r['game']} | {f1(r['line'])} | {r['price_basis']} | {r['final'] or 'no final'} | "
                     f"{f1(r['actual'], 0)} | {arm_cell(r, 'A')} | {arm_cell(r, 'B')} | {arm_cell(r, 'C')} | {arm_cell(r, 'D')} |")  # fmt: skip
        L.append("")
    L += ["## Provenance", "",
          "- Per-game CSV: `outputs/ncaab/total_261128/pnl_per_game.csv`.",
          ("- Export code: `scripts/ncaab_research/total_261128/fm_pnl_export.py`, which requires the logged read and "
          "an exact reproduction check."), ""]  # fmt: skip
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--allow-2027-outcomes", action="store_true")
    a = p.parse_args(argv)
    fw.require_opt_in(a.allow_2027_outcomes, "re-join of the already-logged PnL read (descriptive export)")
    sha = fp.guard()  # pins and commits unchanged (read-only check; does not append to the read log)
    if not fp.read_logged(sha):
        c.refuse("the PnL read is not logged yet: run fm_pnl.py read first; this export only describes it")
    res = c.read_json(fp.RESULT)
    if res.get("addendum_sha256") != sha:
        c.refuse("pnl_result.json is not the logged read of the pinned addendum")
    x = pd.read_parquet(fp.FRAME)
    j, _st = fw.join_outcomes(x, fw.index_final_scores(x["game_day"].max()), True)
    graded = {(m, arm): fp.grade(j[j["market_type"] == m], arm) for m in fp.MARKETS for arm in fp.ARMS}
    check_reproduces(res, graded)
    pg = per_game(j, graded)
    pg.to_csv(CSV, index=False, lineterminator="\n", float_format="%.4f")
    DOC.write_text(render(pg), encoding="utf-8", newline="\n")
    print(CSV, DOC, len(pg))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
