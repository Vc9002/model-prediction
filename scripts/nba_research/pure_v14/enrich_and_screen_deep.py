"""Enrich unified cache with strictly PIT deep features and screen on Train -> Val ONLY.

Saves `outputs/nba/pure_v14/unified_deep_cache.pkl` without modifying `unified_cache.pkl`.
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "nba_v10"))
sys.path.insert(0, str(REPO / "scripts" / "nba_research"))

from ml_v12.features import build_post_val_injury_index
from pure_v14.pit_deep_features import DEEP_PIT_KEYS, extract_pit_deep_features
from spread_c9_c10.models import C9Params
from total_v13.models import AdaptiveV13PlayerState

from model_prediction.features.nba_player_ratings import (
    HOLDOUT_START,
    BoxPrior,
    InjuryReportIndex,
    MinutesModel,
    RatingParams,
    load_box_games,
)
from model_prediction.nba_v10_forward import _capture_boxes, _game_box, _schedule_after_holdout

DATA = REPO / "data" / "research" / "nba_v10"
BOX_PATH = DATA / "player" / "box_games.jsonl"
INJ_PATH = DATA / "player" / "injury_index.jsonl"
PLAYER_ARTIFACT = REPO / "config" / "models" / "research" / "nba-player-v10.json"
CLOSE_PATH = DATA / "closing_lines" / "nba_closing_lines_2007_2026.jsonl"
OC25_PATH = DATA / "closing_lines" / "nba_open_close_2025_26.jsonl"
IN_CACHE = REPO / "outputs" / "nba" / "pure_v14" / "unified_cache.pkl"
OUT_CACHE = REPO / "outputs" / "nba" / "pure_v14" / "unified_deep_cache.pkl"
RUNTIME_ROOT = Path("E:/model-prediction-runtime")
END_DATE_EXCL = "2026-12-13"


def main() -> None:
    d = pickle.loads(IN_CACHE.read_bytes())
    rows: list[dict[str, Any]] = d["rows"]

    artifact = json.loads(PLAYER_ARTIFACT.read_text(encoding="utf-8"))
    minutes_model = MinutesModel.from_dict(artifact["minutes_model"])
    fringe_rates = [float(x) for x in artifact["box_prior"]["365"]["fringe_rates"]]
    prior_365 = BoxPrior.from_dict(artifact["box_prior"]["365"])

    box_hist = load_box_games(BOX_PATH)
    inj_hist = InjuryReportIndex.from_jsonl(INJ_PATH)
    sched_post = _schedule_after_holdout(REPO / "data", END_DATE_EXCL)
    boxes_post = _capture_boxes(REPO / "data", RUNTIME_ROOT / "research" / "nba_v10_forward", sched_post)
    inj_post = build_post_val_injury_index(
        DATA / "injury_reports" / "rows",
        RUNTIME_ROOT / "injury_reports" / "nba",
        start_date=HOLDOUT_START,
        end_date_exclusive=END_DATE_EXCL,
    )
    all_games = list(box_hist) + [_game_box(row, boxes_post.get(row["event_id"])) for row in sched_post]
    all_games.sort(key=lambda g: (g.date, g.start_utc, g.event_id))

    st_365 = AdaptiveV13PlayerState(
        RatingParams(365.0, (30.0,), (30.0,), prior_minutes=250.0),
        prior_365,
        minutes_model,
        fringe_rates=fringe_rates,
        pace_decay=0.90,
        isolate_pace_by_season=False,
    )
    c9 = C9Params(
        rot_weight=1.0,
        starter_weight=0.7,
        deep_weight=0.7,
        max_upscale=1.65,
        max_player_min=39.0,
        replacement_scale=1.0,
    )

    print("Extracting strictly PIT deep features (2017..2026-12-12)...", flush=True)
    deep_map = extract_pit_deep_features(
        all_games, st_365, inj_hist, inj_post, c9, start_date="2018-10-16", end_date_excl=END_DATE_EXCL
    )

    matched = 0
    zero_fill = {k: 0.0 for k in DEEP_PIT_KEYS}
    for r in rows:
        eid = str(r["event_id"])
        df = deep_map.get(eid)
        if df is not None:
            r["deep"] = df
            matched += 1
        else:
            r["deep"] = dict(zero_fill)

    d["deep_keys"] = DEEP_PIT_KEYS
    OUT_CACHE.write_bytes(pickle.dumps(d, protocol=pickle.HIGHEST_PROTOCOL))
    print(f"Saved {OUT_CACHE}: matched {matched}/{len(rows)}", flush=True)

    # Strictly Train + Val screen (NO Holdout26/S27 peeking!)
    hist_cl = {
        str(x.get("event_id", "")): x
        for raw in CLOSE_PATH.open(encoding="utf-8")
        if raw.strip()
        for x in [json.loads(raw)]
    }
    oc25 = {
        str(x.get("event_id", "")): x
        for raw in OC25_PATH.open(encoding="utf-8")
        if raw.strip()
        for x in [json.loads(raw)]
    }

    def sp_cl(r: dict[str, Any]) -> float | None:
        e = str(r["event_id"])
        if e in hist_cl and hist_cl[e].get("home_spread") is not None:
            return -float(hist_cl[e]["home_spread"])
        if e in oc25 and oc25[e].get("close_home_spread") is not None:
            return -float(oc25[e]["close_home_spread"])
        return None

    def tot_cl(r: dict[str, Any]) -> float | None:
        e = str(r["event_id"])
        if e in hist_cl and (hist_cl[e].get("total_line") or hist_cl[e].get("total")) is not None:
            return float(hist_cl[e].get("total_line") or hist_cl[e].get("total"))
        if e in oc25 and oc25[e].get("close_total") is not None:
            return float(oc25[e]["close_total"])
        return None

    tr = [r for r in rows if "2021-10-01" <= r["date"] < "2025-11-03"]
    va = [r for r in rows if "2025-11-03" <= r["date"] < "2026-02-23"]

    print("\n=== VAL PURE MARGIN & TOTAL BASELINES ===")
    print(
        f"  Spread Val RMSE: m_v10={np.sqrt(np.mean([(r['margin'] - r['pure']['m_v10']) ** 2 for r in va])):.3f} | sos_sp_f={np.sqrt(np.mean([(r['margin'] - r['deep']['sos_sp_f']) ** 2 for r in va])):.3f} | sos_sp_m={np.sqrt(np.mean([(r['margin'] - r['deep']['sos_sp_m']) ** 2 for r in va])):.3f} | sos_ng_sp_f={np.sqrt(np.mean([(r['margin'] - r['deep']['sos_ng_sp_f']) ** 2 for r in va])):.3f}"
    )
    va_t = [r for r in va if r.get("tot_pure")]
    print(
        f"  Total  Val RMSE: b4={np.sqrt(np.mean([(r['actual_total'] - r['tot_pure']['base_4layer']) ** 2 for r in va_t])):.3f} | sos_tot_f={np.sqrt(np.mean([(r['actual_total'] - r['deep']['sos_tot_f']) ** 2 for r in va_t])):.3f} | sos_tot_m={np.sqrt(np.mean([(r['actual_total'] - r['deep']['sos_tot_m']) ** 2 for r in va_t])):.3f} | 50/50 b4+sos_f={np.sqrt(np.mean([(r['actual_total'] - 0.5 * (r['tot_pure']['base_4layer'] + r['deep']['sos_tot_f'])) ** 2 for r in va_t])):.3f}"
    )

    # Screen DEEP_PIT_KEYS for consistent (Actual - Close) sign in BOTH Train & Val!
    for title, pts_fn, cl_fn in [
        ("SPREAD BLINDSPOT (Actual_Margin - Close)", lambda r: float(r["margin"]), sp_cl),
        ("TOTAL  BLINDSPOT (Actual_Total  - Close)", lambda r: float(r["actual_total"]), tot_cl),
    ]:
        p_tr = [(r, pts_fn(r) - cl_fn(r)) for r in tr if cl_fn(r) is not None]
        p_va = [(r, pts_fn(r) - cl_fn(r)) for r in va if cl_fn(r) is not None]
        ytr = np.array([y for _, y in p_tr], float)
        yva = np.array([y for _, y in p_va], float)
        res = []
        for k in DEEP_PIT_KEYS:
            atr = np.array([float(r["deep"][k]) for r, _ in p_tr], float)
            ava = np.array([float(r["deep"][k]) for r, _ in p_va], float)
            if np.std(atr) < 1e-9 or np.std(ava) < 1e-9:
                continue
            ct = float(np.corrcoef(atr, ytr)[0, 1])
            cv = float(np.corrcoef(ava, yva)[0, 1])
            if ct * cv > 0:
                res.append((k, ct, cv))
        print(f"\n=== {title} (Same Sign in Train & Val) ===")
        for k, ct, cv in sorted(res, key=lambda t: -min(abs(t[1]), abs(t[2])))[:15]:
            print(f"  {k:26s} | Train r={ct:+.4f} | Val r={cv:+.4f}")


if __name__ == "__main__":
    main()
