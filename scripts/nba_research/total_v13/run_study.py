"""NBA Total v13 Overhaul Study:
1. Structural HL (hl3/hl10/hl25), OT-bump ablation, & pace-weight fit (< 2025-11-03)
2. AdaptiveV13PlayerState (season-isolated pace + h=180d vs 365d + box style features)
3. Ridge & HistGBR nonlinear total ensembles (< 2025-11-03) + pace-scaled sigma
4. 100% PIT-clean 2026-27 pre-freeze same-game replay comparing:
   - Single-rung vs Multi-rung Ladder Max-Net-Edge selection (asks in [15c, 85c])
   - Live ESPN requirement (dropping negative-EV PM-mid-only fallback) & edge/ask gates

Usage:
    OPENBLAS_NUM_THREADS=1 .venv/Scripts/python.exe scripts/nba_research/total_v13/run_study.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "nba_v10"))
sys.path.insert(0, str(REPO / "scripts" / "nba_research"))

from settled_common import attach, decision_book
from spread_c9_c10.models import C9Params, build_2026_27_injury_index, fit_box_prior, iter_walk_custom
from tb_settled_replay import ask, finite, grade, load_games, load_snapshots, parse_utc, pnl
from total_v12.models import date_cluster_lambda_ci, fit_total_linear
from total_v12.run_study import _load_2026_27_total_lines, _load_closing_totals, _score_total_metrics

from model_prediction.features.nba_player_ratings import (
    HOLDOUT_START,
    BoxPrior,
    InjuryReportIndex,
    MinutesModel,
    RatingParams,
    load_box_games,
)
from model_prediction.nba_v10_forward import _capture_boxes, _game_box, _schedule_after_holdout
from total_v13.models import (
    AdaptiveV13PlayerState,
    extract_v91_components,
    pace_scaled_sigma,
    structural_total_from_components,
    team_box_style_features,
)

DATA = REPO / "data" / "research" / "nba_v10"
PLAYER_DIR = DATA / "player"
BOX_PATH = PLAYER_DIR / "box_games.jsonl"
INJ_PATH = PLAYER_DIR / "injury_index.jsonl"
PLAYER_ARTIFACT = REPO / "config" / "models" / "research" / "nba-player-v10.json"
V91_TOTAL_ARTIFACT = REPO / "config" / "models" / "research" / "nba-total-margin-v9-1.json"
ANCHOR_V10_ARTIFACT = REPO / "config" / "models" / "nba-anchor-v10.json"
ANCHOR_V11_TOTAL_ARTIFACT = REPO / "config" / "models" / "research" / "nba-anchor-v11-total.json"
RUNTIME_ROOT = Path("E:/model-prediction-runtime")
OUT_DIR = REPO / "outputs" / "nba" / "total_v13"

MODEL_START = "2017-10-01"
V13_TRAIN_START = "2021-10-01"
V91_START = "2024-01-29"
VAL_START = "2025-11-03"
S27_START = "2026-10-20"
FREEZE_CUTOFF_DATE = "2026-12-04"
FREEZE_CUTOFF_UTC = parse_utc("2026-12-04T00:00:00Z")
FEE_COEFF = 0.06
NORM = NormalDist()


def _phi(z: float) -> float:
    return NORM.cdf(z)


def _walk_v13_features(
    games: list[Any],
    state: AdaptiveV13PlayerState,
    injuries: InjuryReportIndex | None,
    c9_params: C9Params,
    *,
    start: str,
    end: str,
) -> dict[str, dict[str, Any]]:
    from spread_c9_c10.models import game_features_c9

    out: dict[str, dict[str, Any]] = {}

    def on_day(day: str, day_games: list[Any], st: AdaptiveV13PlayerState) -> None:
        for g in day_games:
            feats = game_features_c9(st, g, injuries, c9_params, with_oracle=False)
            feats["home_score"] = g.home_score
            feats["away_score"] = g.away_score
            feats["start_utc"] = g.start_utc
            feats["season_year"] = g.season_year
            # Replace poss_hat with season-isolated pace_dev
            feats["poss_hat_iso"] = (
                st.pace_base
                + st.pace_dev_for(g.home_id, g.season_year)
                + st.pace_dev_for(g.away_id, g.season_year)
            )
            feats["box_style"] = team_box_style_features(st, g)
            out[str(g.event_id)] = feats

    iter_walk_custom(games, state, start=start, end=end, on_day=on_day)
    return out


def _score_strategy(
    rows: list[dict[str, Any]],
    *,
    mode: str,  # "center" or "ladder_best"
    mean_key: str,
    tb_key: str,
    sigma_base: float,
    pace_gamma: float = 0.0,
    min_net_edge: float = -1.0,
    min_gross_edge: float = -1.0,
    require_live_espn: bool = False,
    max_ask: float = 1.0,
    min_devig_lean: float = 0.0,
    ladder_ask_lo: float = 0.15,
    ladder_ask_hi: float = 0.85,
) -> dict[str, Any]:
    wins = losses = pushes = 0
    gross_pnls: list[float] = []
    net_pnls: list[float] = []
    briers: list[float] = []
    loglosses: list[float] = []
    asks_used: list[float] = []
    over_count = 0

    for r in rows:
        if require_live_espn and not r["is_live_espn"]:
            continue
        tot_rungs = r.get("pm_tot_rungs") or []
        center_q = r.get("pm_total_contract")
        if center_q is None or not tot_rungs:
            continue
        pred_t = r.get(mean_key)
        tb_t = r.get(tb_key)
        if pred_t is None or tb_t is None:
            continue
        poss = float(r.get("poss_hat_iso") or 98.5)
        sig = (
            pace_scaled_sigma(sigma_base, poss, ref_pace=98.5, gamma=pace_gamma)
            if pace_gamma != 0.0
            else sigma_base
        )

        if mode == "center":
            c_line = float(center_q["line"])
            p_o = 1.0 - _phi((c_line - float(pred_t)) / sig)
            is_tie = abs(p_o - 0.5) < max(1e-9, min_devig_lean)
            if is_tie and abs(c_line - float(center_q["ref_line"])) < 1e-6:
                pick_o = float(tb_t) >= c_line
                prob = 0.5
            else:
                pick_o = p_o > 0.5
                prob = p_o if pick_o else (1.0 - p_o)
            chosen_ask = float(center_q["ask_over"] if pick_o else center_q["ask_under"])
            chosen_line = c_line
        elif mode == "ladder_best":
            # Scan all open PM total rungs with ask in [ladder_ask_lo, ladder_ask_hi], select max net edge
            best: tuple[float, float, bool, float, float] | None = None
            for rq in tot_rungs:
                c_l = float(rq["line"])
                p_o = 1.0 - _phi((c_l - float(pred_t)) / sig)
                for is_o, a_val, pr in (
                    (True, float(rq["ask_over"]), p_o),
                    (False, float(rq["ask_under"]), 1.0 - p_o),
                ):
                    if not (ladder_ask_lo <= a_val <= ladder_ask_hi):
                        continue
                    fee = FEE_COEFF * a_val * (1.0 - a_val)
                    ne = pr - a_val - fee
                    if best is None or ne > best[0]:
                        best = (ne, pr - a_val, is_o, pr, a_val, c_l)  # type: ignore[assignment]
            if best is None:
                continue
            _, _, pick_o, prob, chosen_ask, chosen_line = best  # type: ignore[misc]
        else:
            raise ValueError(mode)

        chosen_fee = FEE_COEFF * chosen_ask * (1.0 - chosen_ask)
        net_edge = prob - chosen_ask - chosen_fee
        gross_edge = prob - chosen_ask
        if chosen_ask > max_ask or net_edge < min_net_edge or gross_edge < min_gross_edge:
            continue

        res = grade(r["game_dict"], "total", {"team": "over" if pick_o else "under", "line": chosen_line})
        if pick_o:
            over_count += 1
        if res == "win":
            wins += 1
        elif res == "loss":
            losses += 1
        else:
            pushes += 1
        gross_pnls.append(pnl(res, chosen_ask))
        net_pnls.append(pnl(res, min(0.999, chosen_ask + chosen_fee)))
        asks_used.append(chosen_ask)
        if res != "push":
            y = 1.0 if res == "win" else 0.0
            pc = min(max(prob, 1e-6), 1.0 - 1e-6)
            briers.append((prob - y) ** 2)
            loglosses.append(-(y * math.log(pc) + (1.0 - y) * math.log(1.0 - pc)))

    decided = wins + losses
    total_bets = decided + pushes
    return {
        "bets": total_bets,
        "wins": wins,
        "losses": losses,
        "pushes": pushes,
        "win_rate": (wins / decided) if decided else None,
        "gross_pnl_u": float(sum(gross_pnls)),
        "net_pnl_u": float(sum(net_pnls)),
        "net_roi": (float(sum(net_pnls)) / total_bets) if total_bets else None,
        "brier": float(np.mean(briers)) if briers else None,
        "log_loss": float(np.mean(loglosses)) if loglosses else None,
        "over_share": (over_count / total_bets) if total_bets else None,
        "avg_ask": float(np.mean(asks_used)) if asks_used else None,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    artifact = json.loads(PLAYER_ARTIFACT.read_text(encoding="utf-8"))
    minutes_model = MinutesModel.from_dict(artifact["minutes_model"])
    fringe_rates = [float(x) for x in artifact["box_prior"]["365"]["fringe_rates"]]
    closes = _load_closing_totals()
    box_hist = load_box_games(BOX_PATH)
    inj_hist = InjuryReportIndex.from_jsonl(INJ_PATH)

    spread_closes: dict[str, float] = {}
    with (DATA / "closing_lines/nba_closing_lines_2007_2026.jsonl").open(encoding="utf-8") as h:
        for line in h:
            r = json.loads(line)
            if r["date"] < HOLDOUT_START and r.get("home_spread") is not None:
                spread_closes[str(r["event_id"])] = float(r["home_spread"])

    print(
        "=== Stage 1A: Extract v9-1 structural components (2021-10-01 .. < 2026-12-04, all injury years) ===",
        flush=True,
    )
    comp_all = extract_v91_components(
        REPO / "data", V91_TOTAL_ARTIFACT, V13_TRAIN_START, FREEZE_CUTOFF_DATE, box_games=box_hist
    )
    print(f"Extracted v9-1 components for {len(comp_all)} games.", flush=True)

    print(
        "=== Stage 1B: Walk AdaptiveV13 (2021-10-01 .. < 2026-02-23, ~5147 train injury games) ===",
        flush=True,
    )
    train_games = [g for g in box_hist if g.date < VAL_START]
    prior_365 = BoxPrior.from_dict(artifact["box_prior"]["365"])
    prior_180 = fit_box_prior(train_games, 180.0, minutes_model, fringe_rates, 250.0, MODEL_START, VAL_START)
    c9_params = C9Params()

    st_v10 = AdaptiveV13PlayerState(
        RatingParams(365.0, (30.0,), (30.0,), prior_minutes=250.0),
        prior_365,
        minutes_model,
        fringe_rates=fringe_rates,
        pace_decay=0.90,
        isolate_pace_by_season=False,
    )
    st_iso365 = AdaptiveV13PlayerState(
        RatingParams(365.0, (30.0,), (30.0,), prior_minutes=250.0),
        prior_365,
        minutes_model,
        fringe_rates=fringe_rates,
        pace_decay=0.82,
        isolate_pace_by_season=True,
    )
    st_iso180 = AdaptiveV13PlayerState(
        RatingParams(180.0, (30.0,), (45.0,), prior_minutes=250.0),
        prior_180,
        minutes_model,
        fringe_rates=fringe_rates,
        pace_decay=0.82,
        isolate_pace_by_season=True,
    )

    hist_v10 = _walk_v13_features(
        box_hist, st_v10, inj_hist, c9_params, start=V13_TRAIN_START, end=HOLDOUT_START
    )
    hist_iso365 = _walk_v13_features(
        box_hist, st_iso365, inj_hist, c9_params, start=V13_TRAIN_START, end=HOLDOUT_START
    )
    hist_iso180 = _walk_v13_features(
        box_hist, st_iso180, inj_hist, c9_params, start=V13_TRAIN_START, end=HOLDOUT_START
    )

    # Substitute poss_hat -> poss_hat_iso in iso walks before linear fit
    for dmap in (hist_iso365, hist_iso180):
        for r in dmap.values():
            r["poss_hat"] = r["poss_hat_iso"]

    tr_v10 = [r for r in hist_v10.values() if r["date"] < VAL_START]
    tr_iso365 = [r for r in hist_iso365.values() if r["date"] < VAL_START]
    tr_iso180 = [r for r in hist_iso180.values() if r["date"] < VAL_START]

    fit_v10_ex = fit_total_linear(tr_v10, "v10_exavail", closes)
    fit_v10_av = fit_total_linear(tr_v10, "v10_avail", closes)
    fit_iso365 = fit_total_linear(tr_iso365, "v10_avail", closes)
    fit_iso180 = fit_total_linear(tr_iso180, "v10_avail", closes)

    # Fit structural HL/OT/pace & ML models strictly on Train (< 2025-11-03)
    def build_meta_rows(
        eids: list[str], hv10: dict, h365: dict, h180: dict, is_27: bool = False
    ) -> list[dict[str, Any]]:
        rows_out = []
        for eid in sorted(eids):
            c = comp_all.get(eid)
            rv = hv10.get(eid)
            r365 = h365.get(eid)
            r180 = h180.get(eid)
            if c is None or rv is None or r365 is None or r180 is None:
                continue
            p_v10_ex = fit_v10_ex.predict(rv, "v10_exavail")
            p_v10_av = fit_v10_av.predict(rv, "v10_avail")
            p_iso365 = fit_iso365.predict(r365, "v10_avail")
            p_iso180 = fit_iso180.predict(r180, "v10_avail")
            if None in (p_v10_ex, p_v10_av, p_iso365, p_iso180):
                continue
            bs = r365["box_style"]
            v91_m = float(c["v91_exact"])
            v91_no_ot = structural_total_from_components(c, w10=1.0, ot_scale=0.0)
            v91_hl25 = structural_total_from_components(c, w10=0.0, w25=1.0, ot_scale=0.0)
            v91_hl_blend = structural_total_from_components(c, w3=0.10, w10=0.45, w25=0.45, ot_scale=0.0)
            rows_out.append(
                {
                    "event_id": eid,
                    "date": rv["date"],
                    "actual_total": float(rv["home_score"] + rv["away_score"]),
                    "close": None if is_27 else closes.get(eid),
                    "v9_1": v91_m,
                    "v9_1_no_ot": v91_no_ot,
                    "v9_1_hl25": v91_hl25,
                    "v9_1_hl_blend": v91_hl_blend,
                    "v10_avail": float(p_v10_av),
                    "v10_exavail": float(p_v10_ex),
                    "iso365_avail": float(p_iso365),
                    "iso180_avail": float(p_iso180),
                    "av_delta": float(p_v10_av) - float(p_v10_ex),
                    "poss_hat_iso": float(r365["poss_hat_iso"]),
                    "feat_vec": [
                        v91_no_ot,
                        v91_hl25,
                        float(p_iso365),
                        float(p_iso180),
                        float(p_v10_av) - float(p_v10_ex),
                        float(c["exp_margin"]),
                        abs(float(c["exp_margin"])),
                        float(c["fatigue_total"]),
                        float(r365["poss_hat_iso"]) - float(r365["pace_base"]),
                        float(c["poss_hl10"]) - float(c["league_pace"]),
                        float(bs["fg3_share"]),
                        float(bs["ft_rate"]),
                        float(bs["tov_per_96"]),
                    ],
                }
            )
        return rows_out

    tr_eids = [eid for eid, r in hist_v10.items() if V13_TRAIN_START <= r["date"] < VAL_START]
    va_eids = [eid for eid, r in hist_v10.items() if VAL_START <= r["date"] < HOLDOUT_START]
    tr_meta = build_meta_rows(tr_eids, hist_v10, hist_iso365, hist_iso180)
    va_meta = build_meta_rows(va_eids, hist_v10, hist_iso365, hist_iso180)
    print(f"Meta rows built: train={len(tr_meta)} (2021..2025-11-02), val={len(va_meta)}", flush=True)

    X_tr = np.array([r["feat_vec"] for r in tr_meta], float)
    y_tr = np.array([r["actual_total"] for r in tr_meta], float)
    X_va = np.array([r["feat_vec"] for r in va_meta], float)

    scaler = StandardScaler().fit(X_tr)
    ridge = RidgeCV(alphas=(50.0, 200.0, 600.0, 1500.0, 4000.0)).fit(scaler.transform(X_tr), y_tr)
    hgbr = HistGradientBoostingRegressor(
        max_depth=2,
        learning_rate=0.03,
        max_iter=80,
        min_samples_leaf=80,
        l2_regularization=20.0,
        random_state=20261206,
    ).fit(X_tr, y_tr)

    def _add_ml_preds(meta_list: list[dict[str, Any]], X_mat: np.ndarray) -> None:
        r_preds = ridge.predict(scaler.transform(X_mat))
        g_preds = hgbr.predict(X_mat)
        for row, rp, gp in zip(meta_list, r_preds, g_preds, strict=True):
            row["v13_ridge"] = float(rp)
            row["v13_hgbr"] = float(gp)
            row["v13_ml_avg"] = 0.50 * float(rp) + 0.50 * float(gp)
            row["v13_struct_iso"] = 0.50 * row["v9_1_hl_blend"] + 0.50 * row["iso180_avail"]
            row["v13_no_ot_blend"] = 0.70 * row["v9_1_no_ot"] + 0.30 * row["iso365_avail"]

    _add_ml_preds(tr_meta, X_tr)
    _add_ml_preds(va_meta, X_va)

    model_keys = (
        "v9_1",
        "v9_1_no_ot",
        "v9_1_hl25",
        "v9_1_hl_blend",
        "v10_avail",
        "iso365_avail",
        "iso180_avail",
        "v13_no_ot_blend",
        "v13_struct_iso",
        "v13_ridge",
        "v13_hgbr",
        "v13_ml_avg",
    )

    val_summary: dict[str, Any] = {"close": _score_total_metrics(va_meta, "close")}
    for k in model_keys:
        m = _score_total_metrics(va_meta, k)
        sub = [r for r in va_meta if r.get("close") is not None]
        g1 = date_cluster_lambda_ci(
            [r["date"] for r in sub],
            [float(r[k]) for r in sub],
            [float(r["close"]) for r in sub],
            [float(r["actual_total"]) for r in sub],
        )
        dec = [r for r in sub if float(r["actual_total"]) != float(r["close"])]
        tb_w = sum(
            1
            for r in dec
            if (float(r[k]) >= float(r["close"])) == (float(r["actual_total"]) > float(r["close"]))
        )
        m["val_tb_acc"] = tb_w / len(dec)
        m["g1_val"] = g1
        val_summary[k] = m

    # Test pace-scaled sigma on validation Gaussian NLL
    act_va = np.array([r["actual_total"] for r in va_meta if r.get("close") is not None], float)
    clo_va = np.array([r["close"] for r in va_meta if r.get("close") is not None], float)
    poss_va = np.array([r["poss_hat_iso"] for r in va_meta if r.get("close") is not None], float)
    sigma_val_check = {}
    for gamma in (0.0, 0.25, 0.50, 1.0):
        sigs = np.array([pace_scaled_sigma(18.08, p, 98.5, gamma) for p in poss_va], float)
        nll = float(
            np.mean(0.5 * ((act_va - clo_va) / sigs) ** 2 + np.log(sigs) + 0.5 * math.log(2 * math.pi))
        )
        sigma_val_check[f"gamma_{gamma:.2f}"] = nll

    print("=== Stage 2: 2026-27 Pre-freeze replay (< 2026-12-04T00:00Z, 100% PIT-clean) ===", flush=True)
    inj_27 = build_2026_27_injury_index(
        DATA / "injury_reports" / "rows",
        RUNTIME_ROOT / "injury_reports" / "nba",
        end_date_exclusive=FREEZE_CUTOFF_DATE,
    )
    sched = _schedule_after_holdout(REPO / "data", FREEZE_CUTOFF_DATE)
    boxes_post = _capture_boxes(REPO / "data", RUNTIME_ROOT / "research" / "nba_v10_forward", sched)
    all_games = list(box_hist) + [_game_box(row, boxes_post.get(row["event_id"])) for row in sched]
    all_games.sort(key=lambda g: (g.date, g.start_utc, g.event_id))

    def _walk27(st: AdaptiveV13PlayerState) -> dict[str, dict[str, Any]]:
        w = _walk_v13_features(all_games, st, inj_27, c9_params, start=S27_START, end=FREEZE_CUTOFF_DATE)
        return {
            k: v
            for k, v in w.items()
            if v["season_year"] == 2027 and parse_utc(v["start_utc"]) < FREEZE_CUTOFF_UTC
        }

    s27_v10 = _walk27(
        AdaptiveV13PlayerState(
            RatingParams(365.0, (30.0,), (30.0,), prior_minutes=250.0),
            prior_365,
            minutes_model,
            fringe_rates=fringe_rates,
            pace_decay=0.90,
            isolate_pace_by_season=False,
        )
    )
    s27_iso365 = _walk27(
        AdaptiveV13PlayerState(
            RatingParams(365.0, (30.0,), (30.0,), prior_minutes=250.0),
            prior_365,
            minutes_model,
            fringe_rates=fringe_rates,
            pace_decay=0.82,
            isolate_pace_by_season=True,
        )
    )
    s27_iso180 = _walk27(
        AdaptiveV13PlayerState(
            RatingParams(180.0, (30.0,), (45.0,), prior_minutes=250.0),
            prior_180,
            minutes_model,
            fringe_rates=fringe_rates,
            pace_decay=0.82,
            isolate_pace_by_season=True,
        )
    )
    for dmap in (s27_iso365, s27_iso180):
        for r in dmap.values():
            r["poss_hat"] = r["poss_hat_iso"]

    s27_meta = build_meta_rows(list(s27_v10.keys()), s27_v10, s27_iso365, s27_iso180, is_27=True)
    _add_ml_preds(s27_meta, np.array([r["feat_vec"] for r in s27_meta], float))

    s27_ids = {r["event_id"] for r in s27_meta}
    espn_lines = _load_2026_27_total_lines(RUNTIME_ROOT, s27_ids, sigma_ref=17.615)
    ledger_games = load_games(RUNTIME_ROOT / "ledgers" / "ledgers.db")
    snaps = load_snapshots(RUNTIME_ROOT)
    attach(ledger_games, snaps)

    replay_rows: list[dict[str, Any]] = []
    for row in s27_meta:
        eid = row["event_id"]
        lg = ledger_games.get(eid)
        el = espn_lines.get(eid)
        is_live = bool(el and el["source"] == "espn_pretip_consensus")
        pm_contract = None
        pm_rungs: list[dict[str, float]] = []
        anch = el["anchor_total"] if is_live else None
        if lg is not None and lg.get("slug") in snaps:
            book = decision_book(snaps[lg["slug"]], lg["tip"])
            tot_q = [q for q in book if q.get("market_type") == "total" and finite(q.get("line")) is not None]
            for rq in tot_q:
                pm_rungs.append(
                    {"line": float(rq["line"]), "ask_over": ask(rq["long"]), "ask_under": ask(rq["short"])}
                )
            if tot_q:
                if is_live:
                    ref_l = float(el["total_line"])
                    q = min(tot_q, key=lambda r: (abs(float(r["line"]) - ref_l), abs(ask(r["long"]) - 0.5)))
                else:
                    q = min(tot_q, key=lambda r: abs(ask(r["long"]) - 0.5))
                    ref_l = float(q["line"])
                c_l = float(q["line"])
                ask_o, ask_u = ask(q["long"]), ask(q["short"])
                bid_o = finite((q.get("long") or {}).get("bid")) or ask_o
                bid_u = finite((q.get("short") or {}).get("bid")) or ask_u
                pm_mo, pm_mu = 0.5 * (bid_o + ask_o), 0.5 * (bid_u + ask_u)
                pm_fair_o = (pm_mo / (pm_mo + pm_mu)) if (pm_mo + pm_mu) > 0 else 0.5
                if anch is None:
                    anch = c_l - 17.615 * NORM.inv_cdf(max(0.01, min(0.99, 1.0 - pm_fair_o)))
                pm_contract = {"line": c_l, "ref_line": ref_l, "ask_over": ask_o, "ask_under": ask_u}
        replay_rows.append(
            {
                **row,
                "anchor": anch,
                "is_live_espn": is_live,
                "game_dict": lg,
                "pm_total_contract": pm_contract,
                "pm_tot_rungs": pm_rungs,
            }
        )

    paired_avail = [r for r in replay_rows if r["game_dict"] is not None and r["anchor"] is not None]
    paired_pm = [r for r in paired_avail if r["pm_total_contract"] is not None]
    accuracy_27 = {"anchor": _score_total_metrics(paired_avail, "anchor")}
    for k in model_keys:
        accuracy_27[k] = _score_total_metrics(paired_avail, k)

    # Compare clean, simplified strategies across windows
    strategies: list[tuple[str, dict[str, Any]]] = [
        ("v10", {"mode": "center", "mean_key": "anchor", "tb_key": "v9_1", "sigma_base": 17.615}),
        ("v11", {"mode": "center", "mean_key": "anchor", "tb_key": "v10_avail", "sigma_base": 17.844}),
        ("v10_raw", {"mode": "center", "mean_key": "v10_avail", "tb_key": "v10_avail", "sigma_base": 17.844}),
        ("v12_mix", {"mode": "center", "mean_key": "anchor", "tb_key": "v9_1", "sigma_base": 18.08}),
        (
            "v13_tb_hl",
            {
                "mode": "center",
                "mean_key": "anchor",
                "tb_key": "v9_1_hl_blend",
                "sigma_base": 18.08,
                "pace_gamma": 0.50,
            },
        ),
        (
            "v13_tb_ml",
            {
                "mode": "center",
                "mean_key": "anchor",
                "tb_key": "v13_ml_avg",
                "sigma_base": 18.08,
                "pace_gamma": 0.50,
            },
        ),
        (
            "v13_raw_ml",
            {
                "mode": "center",
                "mean_key": "v13_ml_avg",
                "tb_key": "v13_ml_avg",
                "sigma_base": 18.08,
                "pace_gamma": 0.50,
            },
        ),
        (
            "v13_live",
            {
                "mode": "center",
                "mean_key": "anchor",
                "tb_key": "v9_1_hl_blend",
                "sigma_base": 18.08,
                "pace_gamma": 0.50,
                "require_live_espn": True,
            },
        ),
        (
            "v13_P>=ask",
            {
                "mode": "center",
                "mean_key": "anchor",
                "tb_key": "v9_1_hl_blend",
                "sigma_base": 18.08,
                "pace_gamma": 0.50,
                "require_live_espn": True,
                "min_gross_edge": 0.0,
            },
        ),
        (
            "v13_net>=0%",
            {
                "mode": "center",
                "mean_key": "anchor",
                "tb_key": "v9_1_hl_blend",
                "sigma_base": 18.08,
                "pace_gamma": 0.50,
                "require_live_espn": True,
                "min_net_edge": 0.0,
            },
        ),
        (
            "v13_core_ladder",
            {
                "mode": "ladder_best",
                "mean_key": "anchor",
                "tb_key": "v9_1_hl_blend",
                "sigma_base": 18.08,
                "pace_gamma": 0.50,
                "require_live_espn": True,
                "ladder_ask_lo": 0.35,
                "ladder_ask_hi": 0.65,
                "min_gross_edge": 0.0,
            },
        ),
        (
            "v13_core_net>=0%",
            {
                "mode": "ladder_best",
                "mean_key": "anchor",
                "tb_key": "v9_1_hl_blend",
                "sigma_base": 18.08,
                "pace_gamma": 0.50,
                "require_live_espn": True,
                "ladder_ask_lo": 0.35,
                "ladder_ask_hi": 0.65,
                "min_net_edge": 0.0,
            },
        ),
        (
            "v13_ladder_P>=ask",
            {
                "mode": "ladder_best",
                "mean_key": "anchor",
                "tb_key": "v9_1_hl_blend",
                "sigma_base": 18.08,
                "pace_gamma": 0.50,
                "require_live_espn": True,
                "min_gross_edge": 0.0,
            },
        ),
        (
            "v13_ladder_net>=0%",
            {
                "mode": "ladder_best",
                "mean_key": "anchor",
                "tb_key": "v9_1_hl_blend",
                "sigma_base": 18.08,
                "pace_gamma": 0.50,
                "require_live_espn": True,
                "min_net_edge": 0.0,
            },
        ),
    ]

    windows = (
        ("Full", "2026-10-20"),
        ("30d", "2026-11-04"),
        ("15d", "2026-11-19"),
        ("Live ESPN", "2026-11-21"),
        ("7d", "2026-11-27"),
        ("5d", "2026-11-29"),
    )
    betting_27: dict[str, dict[str, Any]] = {}
    for wname, wstart in windows:
        sub = (
            [r for r in paired_pm if r["is_live_espn"]]
            if wname == "Live ESPN"
            else [r for r in paired_pm if r["date"] >= wstart]
        )
        betting_27[wname] = {
            "n": len(sub),
            "models": {sname: _score_strategy(sub, **cfg) for sname, cfg in strategies},
        }

    summary = {
        "ridge_alpha": float(ridge.alpha_),
        "sigma_val_nll": sigma_val_check,
        "validation_2025_11_03_to_2026_02_22": val_summary,
        "accuracy_2026_27_paired": accuracy_27,
        "betting_2026_27_paired_pm": betting_27,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    md = [
        "# NBA Total v13 Research Overhaul & Same-Game Comparison",
        "",
        f"Window: `2026-10-20 .. 2026-12-03` (`< {FREEZE_CUTOFF_DATE}T00:00Z`, 100% PIT-clean, sealed A2 untouched). Percentages only.",
        "",
        f"## 1. Out-of-Sample Validation (`2025-11-03 .. 2026-02-22`, paired n={len(va_meta)})",
        f"Pace-scaled sigma Val Gaussian NLL: {sigma_val_check}",
        "",
        f"| Model | Val RMSE | Val MAE | Val Bias | Val Tie-Break | Val Corr | G1 Val+ | 26-27 RMSE (n={len(paired_avail)}) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for k in ("close", *model_keys):
        mv = val_summary[k]
        m27 = accuracy_27.get("anchor" if k == "close" else k, {})
        g1v = mv.get("g1_val") or {}
        tb_s = f"{100 * mv['val_tb_acc']:.2f}%" if mv.get("val_tb_acc") is not None else "-"
        cor_s = f"{g1v['corr']:+.3f}" if g1v else "-"
        g1p = str(g1v["g1_ci_positive"]) if g1v else "-"
        r27 = f"{m27['rmse']:.3f}" if m27.get("rmse") else "-"
        md.append(
            f"| {k} | {mv['rmse']:.3f} | {mv['mae']:.3f} | {mv['bias']:+.2f} | {tb_s} | {cor_s} | {g1p} | {r27} |"
        )

    md += ["", "## 2. 2026-27 Same-Game Polymarket Comparison (separated by window)"]
    for wname, wstart in windows:
        wb = betting_27[wname]
        md += [
            "",
            f"### {wname} (`>= {wstart}`, n={wb['n']})",
            "| Model | Bets | W-L-P | Cover % | Gross PnL | Net PnL | Net ROI | Brier | Avg Ask |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for sname, _ in strategies:
            b = wb["models"][sname]
            wr = f"{100 * b['win_rate']:.1f}%" if b["win_rate"] is not None else "-"
            nroi = f"{100 * b['net_roi']:+.1f}%" if b["net_roi"] is not None else "-"
            br = f"{b['brier']:.4f}" if b["brier"] is not None else "-"
            aa = f"{100 * b['avg_ask']:.1f}%" if b["avg_ask"] is not None else "-"
            md.append(
                f"| {sname} | {b['bets']} | {b['wins']}-{b['losses']}-{b['pushes']} | {wr} | "
                f"{b['gross_pnl_u']:+.2f}U | {b['net_pnl_u']:+.2f}U | {nroi} | {br} | {aa} |"
            )

    (OUT_DIR / "REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_DIR / 'REPORT.md'} and {OUT_DIR / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
