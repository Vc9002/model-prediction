"""NBA forward accuracy read (addendum-3): row parsing, earliest-row unit, paired stats, ARM B cutoff, guard."""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import norm

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "nba_research" / "forward_261127"))

import accuracy as acc
import forward as fw


def test_addendum3_pin_and_earlier_addenda_untouched() -> None:
    pin = acc.verify_addendum3()
    assert pin["rule_sha256"] == acc.ADDENDUM3_SHA.read_text(encoding="utf-8").split()[0]
    fw.verify_addendum()
    rule = json.loads(acc.ADDENDUM3.read_text(encoding="utf-8"))
    assert rule["family"]["K"] == acc.K == len(acc.FAMILY)
    fits = json.loads(acc.FITS.read_text(encoding="utf-8"))
    assert fits["fit_hash"] == rule["frozen_models"]["bias_shift"]["fit_hash"]


def _row(
    model, market, sel, line, prob, mi, created="2026-11-20T18:00:00Z", start="2026-11-21T00:00Z", eid="e1"
):
    return {
        "pick_id": created + sel,
        "model_id": model,
        "market_type": market,
        "selection": sel,
        "line": line,
        "model_probability": prob,
        "model_input": json.dumps(mi),
        "created_at_utc": created,
        "event_start_utc": start,
        "event_id": eid,
    }


def test_parse_total_orients_to_over() -> None:
    mi = {"inference_inputs": {"mean": 227.0, "line": 222.5, "sd": 18.0}}
    ok, why = acc.parse_total(_row(acc.V92T, "total", "under", 222.5, 0.49, mi))
    assert why == "ok" and ok["p_over"] == pytest.approx(0.51)
    assert acc.parse_total(_row(acc.V92T, "total", "over", 221.5, 0.5, mi))[1] == "NO_CALL_LINE_MISMATCH"


def test_parse_anchor_orientation_and_fail_closed() -> None:
    feat = {"features": {"anchor_mean": 2.87, "contract_line": 2.5, "sigma": 13.792}}
    p = float(norm.cdf((2.87 - 2.5) / 13.792))
    assert acc.parse_anchor(_row(acc.ANCHOR, "spread", "home", -2.5, round(p, 6), feat))[1] == "ok"
    assert acc.parse_anchor(_row(acc.ANCHOR, "spread", "away", 2.5, round(1 - p, 6), feat))[1] == "ok"
    assert acc.parse_anchor(_row(acc.ANCHOR, "spread", "home", 2.5, p, feat))[1] == "NO_CALL_SIGN_MISMATCH"
    assert acc.parse_anchor(_row(acc.ANCHOR, "spread", "home", -2.5, 0.7, feat))[1] == "NO_CALL_PROB_MISMATCH"


def test_parse_moneyline_orients_to_home() -> None:
    assert acc.parse_moneyline(_row(acc.LR5, "moneyline", "away", None, 0.3, {}))[0][
        "p_home"
    ] == pytest.approx(0.7)


def test_earliest_pregame_row_and_no_replacement() -> None:
    mi_ok = {"inference_inputs": {"mean": 225.0, "line": 220.5, "sd": 18.0}}
    early_bad = _row(acc.V9T, "total", "over", 219.5, 0.5, mi_ok, created="2026-11-20T10:00:00Z")
    later_ok = _row(acc.V9T, "total", "over", 220.5, 0.6, mi_ok, created="2026-11-20T12:00:00Z")
    after_tip = _row(acc.V9T, "total", "over", 220.5, 0.6, mi_ok, created="2026-11-21T01:00:00Z", eid="e2")
    rows, causes = acc.earliest_per_game([later_ok, early_bad, after_tip], {"e1": {}, "e2": {}})
    assert rows.get((acc.V9T, "total"), {}) == {}  # earliest row failed: NO_CALL, not replaced
    assert causes[f"{acc.V9T}|total"] == {"NO_CALL_LINE_MISMATCH": 1}
    rows, _ = acc.earliest_per_game([later_ok], {"e1": {}})
    assert rows[(acc.V9T, "total")]["e1"]["line"] == 220.5


def test_paired_sign_and_label() -> None:
    dates = [f"2026-11-{10 + i % 10:02d}" for i in range(200)]
    better = acc.paired(np.full(200, 1.0) + np.linspace(0, 0.1, 200), np.zeros(200), dates, draws=200)
    assert better["point"] > 0 and better["ci_k"][0] > 0
    assert acc.label(better, 0.001, False) == "IMPROVES-ACCURACY"
    worse = acc.paired(np.zeros(200), np.full(200, 1.0) + np.linspace(0, 0.1, 200), dates, draws=200)
    assert acc.label(worse, 0.001, False) == "WORSE"
    assert acc.label(better, 0.2, False) == "NO-DIFFERENCE"
    assert acc.label(better, 0.001, True) == "INSUFFICIENT-N"


def test_arm_b_uses_only_strictly_prior_games() -> None:
    start = datetime(2026, 11, 8, tzinfo=UTC)
    spread, scores = [], {}
    for i in range(20):
        tip = start + timedelta(days=i, hours=24)
        spread.append(
            {
                "event_id": f"g{i}",
                "event_start_utc": tip.isoformat(),
                "created_at_utc": (tip - timedelta(hours=6)).isoformat(),
                "line": 2.5,
                "served_p_cover": 0.4 + 0.01 * i,
            }
        )
        scores[f"g{i}"] = {"home_score": 100 + i % 7, "away_score": 100}
    prior = {"p": np.full(40, 0.5), "o": np.tile([0, 1], 20), "line": np.zeros(40), "margin": np.ones(40)}
    log = acc.arm_b(spread, scores, prior)
    for entry in log:
        c = datetime.fromisoformat(entry["cutoff_utc"])
        assert entry["in_season_games"] == sum(
            1 for r in spread if fw.parse_utc(r["event_start_utc"]) + fw.SETTLE_LAG < c
        )
    assert log[0]["in_season_games"] == 0 and all("v10b_p_cover" in r for r in spread)
    with pytest.raises(fw.ForwardGuardError):
        acc.arm_b(spread, scores, prior, settled=lambda _s, _c: True)


def test_one_read_guard(tmp_path: Path) -> None:
    log = tmp_path / "read_log.jsonl"
    acc.assert_one_read(log)
    log.write_text('{"mode": "real"}\n', encoding="utf-8")
    with pytest.raises(fw.ForwardGuardError):
        acc.assert_one_read(log)


def test_read_cli_refuses_without_opt_in(capsys: pytest.CaptureFixture[str]) -> None:
    assert acc.main(["read"]) == 2
    assert "REFUSED" in capsys.readouterr().out
