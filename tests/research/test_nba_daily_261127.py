"""NBA daily-profit rerun (quick-261127-daily-nba): pins, opt-in and one-read guards, rules, sizing, scoreboard."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
_BEFORE_MODULES, _BEFORE_PATH = set(sys.modules), list(sys.path)
sys.path.insert(0, str(REPO / "scripts" / "nba_research" / "daily_261127"))

import common as c
import daily as d
import scoreboard as sb

# The research scripts import each other by bare names (common, forward, daily, ...) that other sports' research
# tests reuse; drop them from the import cache and the path so a combined pytest run does not cross-wire them.
_SCRIPT_MODULES = (
    "common",
    "daily",
    "scoreboard",
    "features_fwd",
    "render",
    "summarize",
    "postread",
    "forward",
    "pnl",
    "accuracy",
    "inventory",
    "lab_common",
    "evaluate",
    "features",
    "structure",
    "build_base",
    "baseline",
)
for _name in _SCRIPT_MODULES:
    if _name not in _BEFORE_MODULES:
        sys.modules.pop(_name, None)
sys.path[:] = _BEFORE_PATH


def test_rule_and_amendment_pins_verify() -> None:
    pin = d.verify_pin()
    assert pin["rule_sha256"] == d.RULE_SHA.read_text(encoding="utf-8").split()[0]
    amend = json.loads(d.AMENDMENT.read_text(encoding="utf-8"))
    assert amend["extends_rule_sha256"] == pin["rule_sha256"]
    rule = json.loads(d.RULE.read_text(encoding="utf-8"))
    assert rule["K"]["total"] == 165
    assert rule["split"]["dev_days"][-1] == c.DEV_END and rule["split"]["test_days"][0] == c.TEST_START


def test_read_and_dev_refuse_without_opt_in(capsys) -> None:
    assert d.main(["read"]) == 2
    assert d.main(["dev"]) == 2
    assert "REFUSED" in capsys.readouterr().out


def test_one_read_guard_refuses_second_read(tmp_path: Path) -> None:
    log = tmp_path / "read_log.jsonl"
    d.assert_one_read(log)  # no file: allowed
    log.write_text("", encoding="utf-8")
    d.assert_one_read(log)  # empty file: allowed
    log.write_text('{"kind": "ONE test-day read"}\n', encoding="utf-8")
    with pytest.raises(c.fw.ForwardGuardError):
        d.assert_one_read(log)


def test_the_real_read_log_has_exactly_one_entry() -> None:
    lines = [x for x in d.READ_LOG.read_text(encoding="utf-8").splitlines() if x.strip()]
    assert len(lines) == 1
    with pytest.raises(c.fw.ForwardGuardError):
        d.assert_one_read(d.READ_LOG)


def _opp(event: str, ask_a: float, ask_b: float, market: str = "spread", line: float = -3.5) -> dict:
    return {
        "event_id": event,
        "et_date": "2026-11-10",
        "event_start_utc": "2026-11-11T00:00Z",
        "decision_utc": "2026-11-10T15:00:00Z",
        "market": market,
        "line_a": line,
        "ask_a": ask_a,
        "ask_b": ask_b,
    }


def test_apply_rule_side_threshold_band_agree() -> None:
    opps = [
        _opp("1", 0.50, 0.52),
        _opp("2", 0.50, 0.52),
        _opp("3", 0.20, 0.82, market="moneyline", line=None),
    ]
    probs = [0.60, 0.45, 0.30]
    bets = c.apply_rule(opps, probs, threshold=0.0)
    assert [(b["event_id"], b["selection"]) for b in bets] == [("1", "home"), ("2", "away"), ("3", "home")]
    assert bets[0]["line"] == pytest.approx(3.5)  # home side of home-margin line -3.5 is a +3.5 spread line
    assert bets[0]["edge_net"] == pytest.approx(0.60 - c.cost_of(0.50))
    assert c.apply_rule(opps, probs, threshold=0.10) == []
    banded = c.apply_rule(opps, probs, threshold=0.0, band=(0.30, 0.70))
    assert [b["event_id"] for b in banded] == ["1", "2"]
    disagree = c.apply_rule(opps, probs, threshold=0.0, agree=[0.40, 0.40, 0.40])
    assert [b["event_id"] for b in disagree] == ["2", "3"]


def test_ledger_rule_units_and_buyer_scale() -> None:
    assert c.ledger_rule_units(0.60, 0.50) == 1.5  # 1 + 0.08 / 0.15 = 1.53 -> 1.50
    assert c.ledger_rule_units(0.70, 0.50) == 2.0
    assert c.ledger_rule_units(0.515, 0.50) == pytest.approx(
        1.19
    )  # 1.0 U plus the raw-edge bump 0.015 / 0.08
    assert c.ledger_rule_units(0.50, 0.50) == 1.0
    assert c.buyer_scale(0.0) == 0.5 and c.buyer_scale(0.12) == 1.0
    assert c.buyer_scale(0.0775) == pytest.approx(0.75)


def test_edge_scaled_game_cap_shared_and_loss_stop() -> None:
    base = {"et_date": "2026-11-10", "ask": 0.5, "p": 0.7, "ledger_units": None, "selection": "home"}
    bets = [
        base
        | {
            "event_id": "g",
            "market": m,
            "decision_utc": f"2026-11-10T1{i}:00:00Z",
            "event_start_utc": "2026-11-11T00:00Z",
            "outcome": 1,
        }
        for i, m in enumerate(("spread", "total", "moneyline"))
    ]
    sized = c.size_edge_scaled(bets, use_ledger_units=False)
    assert [b["stake_es"] for b in sized] == pytest.approx(
        [2.0, 2.0, 1.0]
    )  # 5 U a game shared across markets
    losers = [
        base
        | {
            "event_id": f"e{i}",
            "market": "spread",
            "decision_utc": f"2026-11-10T{10 + i}:00:00Z",
            "event_start_utc": f"2026-11-10T{5 + i:02d}:00Z",
            "outcome": 0,
        }
        for i in range(8)
    ]
    sized = c.size_edge_scaled(losers, use_ledger_units=False)
    blocked = [b for b in sized if b["es_block"] == "daily_loss_stop"]
    assert blocked and all(b["stake_es"] == 0 for b in blocked)  # 10 U realised loss stops later bets


def test_payout_fee_and_push() -> None:
    cost = 0.5 + 0.07 * 0.25
    assert c.payout(1, 0.5) == pytest.approx((1 - cost) / cost)
    assert c.payout(0, 0.5, stake=2.0) == -2.0
    assert c.payout(None, 0.5) == 0.0


def test_select_respects_eligibility() -> None:
    days = ["2026-11-08", "2026-11-09"]
    rb = {
        "spread|x|t0.00|any|all": [{"et_date": "2026-11-08", "pnl_flat": 5.0}],
        "spread|y|t0.00|any|all": [{"et_date": dd, "pnl_flat": 0.5} for dd in days for _ in range(3)],
    }
    assert d.select(rb, days, 2, 4) == "spread|y|t0.00|any|all"
    assert d.select(rb, days, 1, 1) == "spread|x|t0.00|any|all"
    assert d.select(rb, days, 3, 1) is None


def test_scoreboard_append_is_idempotent(tmp_path: Path) -> None:
    path = tmp_path / "board.jsonl"
    rows = [{"date": "2026-11-27", "rule": "P-best", "pnl_flat": 1.0}]
    assert sb.append_days(path, rows, {"mode": "test"}) == 1
    assert sb.append_days(path, rows, {"mode": "test"}) == 0
    assert sb.existing_dates(path) == {"2026-11-27"}


def test_scoreboard_refuses_without_opt_in_and_fabricated_real_path(capsys) -> None:
    assert sb.main([]) == 2
    assert sb.main(["--fabricate", "1", "--out", str(sb.SCOREBOARD)]) == 2
    assert "REFUSED" in capsys.readouterr().out


def test_scoreboard_skips_dates_with_unsettled_games() -> None:
    ledger = [
        {"model_id": c.V9_SPREAD, "event_id": "1", "event_start_utc": "2026-11-28T00:30Z"},
        {"model_id": c.LR5, "event_id": "2", "event_start_utc": "2026-11-28T03:00Z"},
        {"model_id": c.V9_SPREAD, "event_id": "3", "event_start_utc": "2026-11-29T00:30Z"},
        {"model_id": "nba-spread-margin-v2", "event_id": "4", "event_start_utc": "2026-11-29T00:30Z"},
    ]
    assert sb.incomplete_dates(ledger, {"1", "3"}) == {"2026-11-27": ["2"]}
    assert sb.incomplete_dates(ledger, {"1", "2", "3"}) == {}
