"""NCAAF maker-vs-taker simulation tests (quick-261127-inv-ncaaf-maker): fill semantics, resting prices, fee
premises, the addendum pin and the one-read guard. Synthetic only; no 2026 outcome is read."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "ncaaf_research" / "inv_maker_261127"))

import maker


def test_fill_levels_cross_vacate_unknown():
    # an observed later ask at our bid fills at every level
    f = maker.fill_levels(0.50, 0.50, [(0.49, 0.50)])
    assert f == {"L_cross": True, "V_cross_or_vacated": True, "U_unknown_as_filled": True}
    # the bid level emptied (best bid fell under ours) without an observed cross: V and U only
    f = maker.fill_levels(0.50, 0.50, [(0.485, 0.495 + 0.01)])
    assert f == {"L_cross": False, "V_cross_or_vacated": True, "U_unknown_as_filled": True}
    # the book moved away (bid and ask above ours): no fill
    f = maker.fill_levels(0.50, 0.50, [(0.52, 0.525)])
    assert f == {"L_cross": False, "V_cross_or_vacated": False, "U_unknown_as_filled": False}
    # no later observation: unknown, filled only at U
    f = maker.fill_levels(0.50, 0.50, [])
    assert f == {"L_cross": False, "V_cross_or_vacated": False, "U_unknown_as_filled": True}
    # a vanished bid side counts as vacated
    assert maker.fill_levels(0.50, 0.50, [(None, 0.53)])["V_cross_or_vacated"] is True


def test_resting_price_rules():
    assert maker.resting_price("bid", 0.495, 0.50) == 0.495
    assert maker.resting_price("ask-2c", 0.495, 0.50) == pytest.approx(0.48)
    assert maker.resting_price("mid-1c", 0.49, 0.50) == pytest.approx(0.485)
    assert maker.resting_price("bid", None, 0.50) is None  # nothing to join
    assert maker.resting_price("bid", 0.50, None) is None  # no ask: no quote
    assert maker.resting_price("bid", 0.50, 0.50) is None  # crossed / locked book: cannot rest under the ask


def test_fee_premises():
    assert maker.fee(0.5, maker.PREMISES["P0_legacy_0.07"]["taker_theta"]) == pytest.approx(0.0175)
    assert maker.fee(0.5, maker.PREMISES["P1_api_0.0695_rebate70"]["taker_theta"]) == pytest.approx(
        0.0695 * 0.3 * 0.25
    )
    assert all(v["maker_theta"] == 0.0 for v in maker.PREMISES.values())
    assert maker.ret(True, 0.5) == pytest.approx(1.0)
    assert maker.ret(False, 0.5) == -1.0
    assert maker.ret(None, 0.5) == 0.0


def test_addendum_pin_and_frozen_fills():
    ok, _sha, detail = maker.pins_ok()
    assert ok, detail
    rule = json.loads(maker.RULE_PATH.read_text(encoding="utf-8"))
    assert rule["confirmatory"]["K"] == 3
    assert rule["simulation"]["primary_price_rule"] == "bid"
    assert set(rule["fee_premises"]) == set(maker.READ_PREMISES)


def test_opt_in_guard_refuses_without_token():
    with pytest.raises(maker.fc.ForwardOptInError):
        maker.require_opt_in(None)
    with pytest.raises(maker.fc.ForwardOptInError):
        maker.require_opt_in("wrong")
    maker.require_opt_in(maker.OPT_IN_TOKEN)


def test_run_refuses_without_opt_in():
    with pytest.raises(maker.fc.ForwardOptInError):
        maker.main(["run"])


def test_one_read_guard(tmp_path: Path):
    log = tmp_path / "read_log.jsonl"
    maker.claim_read("abc", log)
    with pytest.raises(SystemExit):
        maker.claim_read("abc", log)
    maker.claim_read("def", log)  # a different addendum sha may claim its own read


def test_dryrun_refuses_outputs_dir():
    assert maker.main(["dryrun", "--out", str(REPO / "outputs" / "ncaaf" / "x.json")]) == 2
