"""Live (shadow-logger) predictions of ncaab-atlas's fixed engine-only component (spec dc287c08befd) for upcoming
games: the same phase-1 library builder (focus_261127 ``frame.features``, history cut at the decision) and the same
median imputation as the read-3 build. Outcome-free. Adds engine_mean / engine_sd / engine_prob per (game, market).

Conference game: the read-3 build used ESPN's ``conference_competition`` flag; upcoming games carry no ESPN event, so
it is rebuilt from the two teams' 2025-26 conferences (same conference -> conference game). Disclosed difference.
"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta
from typing import Any

import fm_common as c
import fm_engine_freeze as fez
import fm_prior as fpr
import numpy as np
import pandas as pd

fw, en = c.fw, c.en
FOCUS = c.RES / "focus_261127"


def _frame_mod():
    if str(FOCUS) not in sys.path:
        sys.path.append(str(FOCUS))
    import frame

    return frame


def conf_2026() -> dict[str, str]:
    return en.season_games(list(fpr.load_events().values()), 2026)[1]


def engine_rows(df: pd.DataFrame, games: list[dict[str, Any]], t: datetime) -> pd.DataFrame:
    """df: predict_slate.predict_games output (with attrs['features']). Returns df with engine_* columns."""
    s2 = fez.load_spec2()
    feats = df.attrs.get("features")
    out = df.copy()
    for k in ("engine_mean", "engine_sd", "engine_prob"):
        out[k] = np.nan
    if feats is None or not len(feats):
        return out
    conf = conf_2026()
    gmap = {g["event_id"]: g for g in games if g["event_id"] in feats.index}
    if not gmap:
        return out
    day = c.et_day(t)
    pts = pd.DataFrame([{"pick_id": e, "game_day": fw.et_day(g["start_utc"]), "decision_day": day,
                         "created_at_utc": t.isoformat(), "espn_event_id": f"pm-{e}",
                         "espn_home_team_id": str(g["home_id"]), "espn_away_team_id": str(g["away_id"]),
                         "espn_reversed": False, "espn_neutral": bool(g["neutral"]),
                         "espn_conference_competition": bool(conf.get(str(g["home_id"])) and
                                                             conf.get(str(g["home_id"])) == conf.get(str(g["away_id"])))}
                        for e, g in gmap.items()])  # fmt: skip
    last = (datetime.fromisoformat(day) - timedelta(days=1)).date().isoformat()
    lib = _frame_mod().features(pts, last).drop_duplicates("pick_id").set_index("pick_id")
    rows = []
    for r in out.itertuples():
        if r.event_id not in gmap:
            rows.append(None)
            continue
        f = feats.loc[r.event_id]
        rec = {"market_type": r.market, "price_line": np.nan if r.line is None else float(r.line),
               "E_total": f["E_total"], "E_margin": f["E_margin"], "n_min_atlas": f["n_min"], "n_h": f.get("n_h"),
               "n_a": f.get("n_a"), "neutral": f["neutral"], "rest_h": f["rest_h"], "rest_a": f["rest_a"],
               "dso": f["dso"], "month": f["month"]}  # fmt: skip
        if r.event_id in lib.index:
            rec.update({k: v for k, v in lib.loc[r.event_id].to_dict().items() if k not in rec})
        rows.append(rec)
    ok = [i for i, z in enumerate(rows) if z is not None]
    if not ok:
        return out
    y = pd.DataFrame([rows[i] for i in ok])
    for k in s2["engine_only_ridge"]["inputs"]:
        if k not in y.columns and k not in ("t_pt_l5_r0.8_h30", "m_kf_p16_q0.02", "n_min_e"):
            y[k] = np.nan  # imputed with the fit-window median, exactly as validated
    for k in y.columns:
        if k != "market_type":
            y[k] = pd.to_numeric(y[k], errors="coerce")
    import fm_read3 as r3

    pr = r3.d2_predict(y, s2)
    idx = out.index[ok]
    out.loc[idx, "engine_mean"] = pr["d2_mean"].to_numpy()
    out.loc[idx, "engine_sd"] = pr["d2_sd"].to_numpy()
    out.loc[idx, "engine_prob"] = pr["d2_p"].to_numpy()
    return out
