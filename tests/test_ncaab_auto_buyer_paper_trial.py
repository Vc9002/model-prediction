import json
from datetime import timedelta
from types import SimpleNamespace

import pytest

from model_prediction.portfolio import ncaab_paper_trial as trial
from model_prediction.portfolio.auto_executor import (
    AutoExecutionConfig,
    _is_disabled_auto_buyer_sport_market,
    _is_paper_ncaab_spread_v6_trial,
)
from model_prediction.portfolio.ncaab_paper_trial import eligible_trial_pick


def test_trial_cohort_is_exact_model_market_and_saved_edge():
    base = {"model_version": "ncaab-spread-v6", "sport": "ncaab", "market_type": "spread", "status": "open"}
    assert eligible_trial_pick({**base, "edge": "0.050000"}, min_edge=0.05, max_edge=0.08)
    assert eligible_trial_pick({**base, "edge": "0.079999"}, min_edge=0.05, max_edge=0.08)
    for row in (
        {**base, "edge": "0.049999"},
        {**base, "edge": "0.080000"},
        {**base, "edge": "nan"},
        {**base, "market_type": "moneyline", "edge": "0.06"},
        {**base, "market_type": "total", "edge": "0.06"},
        {**base, "model_version": "ncaab-spread-v5", "edge": "0.06"},
    ):
        assert not eligible_trial_pick(row, min_edge=0.05, max_edge=0.08)


def test_live_ncaab_spread_remains_blocked():
    row = {"model_version": "ncaab-spread-v6", "sport": "ncaab", "market_type": "spread"}
    assert _is_disabled_auto_buyer_sport_market(row)
    config = AutoExecutionConfig(mode="paper", paper_ncaab_spread_v6_trial=True)
    assert config.execute_live is False
    assert _is_paper_ncaab_spread_v6_trial(row, config)
    assert not _is_paper_ncaab_spread_v6_trial(
        row, AutoExecutionConfig(mode="live", paper_ncaab_spread_v6_trial=True)
    )
    assert not _is_paper_ncaab_spread_v6_trial({**row, "market_type": "moneyline"}, config)
    assert not _is_paper_ncaab_spread_v6_trial({**row, "market_type": "total"}, config)
    assert not _is_paper_ncaab_spread_v6_trial({**row, "model_version": "ncaab-spread-v5"}, config)


def test_trial_runner_passes_only_exact_cohort_to_paper_buyer(tmp_path, monkeypatch):
    (tmp_path / "auto_buyer_ncaab_spread_paper_trial.json").write_text(
        json.dumps(
            {
                "enabled": True,
                "model_id": "ncaab-spread-v6",
                "market_type": "spread",
                "min_saved_edge": 0.05,
                "max_saved_edge_exclusive": 0.08,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(trial.RuntimePaths, "resolve", lambda: SimpleNamespace(runtime_root=tmp_path))
    base = {"model_version": "ncaab-spread-v6", "sport": "ncaab", "market_type": "spread", "status": "open"}
    monkeypatch.setattr(
        trial,
        "read_picks",
        lambda: [
            {**base, "pick_id": "good", "edge": "0.06"},
            {**base, "pick_id": "too_high", "edge": "0.08"},
            {**base, "pick_id": "total", "market_type": "total", "edge": "0.06"},
            {**base, "pick_id": "settled", "status": "settled", "edge": "0.06"},
        ],
    )
    monkeypatch.setattr(trial, "read_flat_picks", list)
    monkeypatch.setattr(trial, "settle_auto_buyer_ledger", lambda **_: None)
    monkeypatch.setattr(
        trial, "load_auto_buyer_state", lambda: {"max_event_lookahead_hours": 1.0, "unit_value_usd": 5.0}
    )
    # Stop this test from reading/creating the operator's real runtime paper ledger.
    monkeypatch.setattr(trial, "PAPER_AUTO_BUYER_DATA_ROOT", tmp_path / "paper_auto_buyer")
    monkeypatch.setattr(trial, "capture_unmapped_cohort_markets", lambda picks, root: 0)
    captured = {}

    class PaperBuyer:
        def __init__(self, *, config, data_root):
            captured["config"] = config
            captured["data_root"] = data_root

        def evaluate_and_execute(self, picks):
            captured["picks"] = picks
            return SimpleNamespace(dry_run_orders=[])

    monkeypatch.setattr(trial, "AutoPolymarketBuyer", PaperBuyer)
    assert trial.run_ncaab_spread_paper_trial() == {
        "status": "paper",
        "candidates": 1,
        "captured_markets": 0,
        "paper_orders": 0,
    }
    assert [p["pick_id"] for p in captured["picks"]] == ["good"]
    assert captured["config"].mode == "paper"
    assert captured["config"].execute_live is False
    assert captured["config"].whitelisted_models == ("ncaab-spread-v6",)
    # The cohort must share the live buyer's persisted window, not the 24h default.
    assert captured["config"].max_event_lookahead_hours == 1.0
    # ...and the buyer's 1U dollar value, not the $0.50 code default.
    assert captured["config"].unit_value_usd == 5.0


def _install_cohort(tmp_path, monkeypatch, *, picks, flat_picks=()):
    """Shared paper-trial harness: enabled settings, isolated roots, capturing fake buyer."""
    (tmp_path / "auto_buyer_ncaab_spread_paper_trial.json").write_text(
        json.dumps(
            {
                "enabled": True,
                "model_id": "ncaab-spread-v6",
                "market_type": "spread",
                "min_saved_edge": 0.05,
                "max_saved_edge_exclusive": 0.08,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(trial.RuntimePaths, "resolve", lambda: SimpleNamespace(runtime_root=tmp_path))
    paper_root = tmp_path / "paper_auto_buyer"
    paper_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(trial, "PAPER_AUTO_BUYER_DATA_ROOT", paper_root)
    monkeypatch.setattr(trial, "read_picks", lambda: list(picks))
    monkeypatch.setattr(trial, "read_flat_picks", lambda: list(flat_picks))
    monkeypatch.setattr(trial, "settle_auto_buyer_ledger", lambda **_: None)
    monkeypatch.setattr(
        trial, "load_auto_buyer_state", lambda: {"max_event_lookahead_hours": 1.0, "unit_value_usd": 5.0}
    )
    monkeypatch.setattr(trial, "capture_unmapped_cohort_markets", lambda picks, root: 0)
    captured: dict = {}

    class PaperBuyer:
        def __init__(self, *, config, data_root):
            captured["config"] = config
            captured["data_root"] = data_root

        def evaluate_and_execute(self, picks):
            captured["picks"] = picks
            return SimpleNamespace(dry_run_orders=[])

    monkeypatch.setattr(trial, "AutoPolymarketBuyer", PaperBuyer)
    return paper_root, captured


def _write_paper_ledger(paper_root, rows):
    path = paper_root / "auto_buyer_ledger.jsonl"
    path.write_text(
        "\n".join(json.dumps(row) for row in rows) + ("\n" if rows else ""),
        encoding="utf-8",
    )


# Identity fields copied from the real 2026-11-11 17:48Z trial fill
# (PAPER-NCAAB-V6-3f661234757843c9, event_id 203460) that was re-bought at
# 21:11Z under a new pick_id (PAPER-NCAAB-V6-09543e74f6354902).
_VMI_FILL = {
    "pick_id": "3f661234757843c9",
    "order_id": "PAPER-NCAAB-V6-3f661234757843c9",
    "event_id": "203460",
    "sport": "NCAAB",
    "model_id": "ncaab-spread-v6",
    "market_type": "spread",
    "selection": "away",
    "line": 8.5,
    "away_team": "North Carolina Central Eagles",
    "home_team": "VMI Keydets",
    "event_start_utc": "2026-11-11T23:00:00Z",
    "market_slug": "asc-cbb-ncc-vamil-2026-11-11-pos-8pt5",
    "token_side": "long",
    "status": "open",
    "order_state": "ORDER_STATE_FILLED",
    "shares": 19.23,
    "entry_price": 0.52,
}


def _vmi_pick(pick_id, **overrides):
    row = {
        "model_version": "ncaab-spread-v6",
        "sport": "ncaab",
        "league": "NCAAB",
        "market_type": "spread",
        "status": "open",
        "edge": "0.06",
        "event_id": "203460",
        "selection": "away",
        "line": "8.5",
        "away_team": "North Carolina Central Eagles",
        "home_team": "VMI Keydets",
        "event_start_utc": "2026-11-11T23:00:00Z",
        "pick_id": pick_id,
    }
    row.update(overrides)
    return row


def test_reforecast_of_recorded_paper_fill_is_not_bought_again(tmp_path, monkeypatch):
    """Repro of the 2026-11-11 NC Central @ VMI duplicate (event_id 203460): the
    17:48Z fill (order_id PAPER-NCAAB-V6-3f661234757843c9) was paper-bought again
    at 21:11Z under a re-minted pick_id (order_id
    PAPER-NCAAB-V6-09543e74f6354902) because the old dedup tracked pick_id only.
    """
    reforecast = _vmi_pick("09543e74f6354902")
    unrelated = _vmi_pick(
        "unrelated",
        event_id="203999",
        away_team="Some Other Team",
        home_team="Another Team",
    )
    paper_root, captured = _install_cohort(tmp_path, monkeypatch, picks=[reforecast, unrelated])
    _write_paper_ledger(paper_root, [_VMI_FILL])

    result = trial.run_ncaab_spread_paper_trial()

    assert result["candidates"] == 1
    assert [p["pick_id"] for p in captured["picks"]] == ["unrelated"]


def test_held_game_blocks_moved_line_opposite_side_and_missing_event_id(tmp_path, monkeypatch):
    moved_line = _vmi_pick("moved_line", line="9.5")
    opposite_side = _vmi_pick("opposite_side", selection="home", line="-8.5")
    missing_event_id = _vmi_pick(
        "missing_event_id",
        event_id="",
        away_team="  north carolina central eagles  ",
        home_team="  vmi keydets  ",
    )
    paper_root, captured = _install_cohort(
        tmp_path, monkeypatch, picks=[moved_line, opposite_side, missing_event_id]
    )
    _write_paper_ledger(paper_root, [_VMI_FILL])

    result = trial.run_ncaab_spread_paper_trial()

    assert result["candidates"] == 0
    assert captured["picks"] == []


def test_same_game_passes_once_per_cycle(tmp_path, monkeypatch):
    """main and flat ledgers can both carry an open pick for the same game
    under different pick_ids; only the first occurrence should reach the buyer."""
    first = _vmi_pick("first")
    second = _vmi_pick("second")
    _paper_root, captured = _install_cohort(tmp_path, monkeypatch, picks=[first], flat_picks=[second])

    result = trial.run_ncaab_spread_paper_trial()

    assert result["candidates"] == 1
    assert [p["pick_id"] for p in captured["picks"]] == ["first"]


def test_unreadable_paper_ledger_fails_closed(tmp_path, monkeypatch):
    """An existing-but-unreadable shared paper ledger must block this cycle's
    buys entirely (fail closed), never silently treat every game as unbought."""
    paper_root, captured = _install_cohort(tmp_path, monkeypatch, picks=[_vmi_pick("x")])
    # A directory at the ledger path raises PermissionError on Windows and
    # IsADirectoryError on Linux CI when opened for reading -- both are OSError
    # subclasses, so no monkeypatch of the reader itself is needed.
    (paper_root / "auto_buyer_ledger.jsonl").mkdir()

    with pytest.raises(OSError):
        trial.run_ncaab_spread_paper_trial()

    assert "config" not in captured
    assert "picks" not in captured


def test_unmapped_cohort_pick_captures_only_its_own_contract(tmp_path):
    """A pick that entered the band on a later refresh at a moved line had no
    record in the executable snapshot file, so the buyer rejected it as unmapped
    on every cycle (2026-11-11: NC Central +8.5 after the line moved from +7.5)."""
    row = {
        "sport": "ncaab",
        "market_type": "spread",
        "selection": "away",
        "line": "8.5",
        "away_team": "North Carolina Central Eagles",
        "home_team": "VMI Keydets",
        "event_start_utc": "2026-11-11T23:00:00Z",
    }
    mapped = {**row, "away_team": "Marquette Golden Eagles", "home_team": "Michigan Wolverines"}

    def market(line: float, away: str = "North Carolina Central", home: str = "VMI") -> dict:
        return {
            "market_slug": f"asc-{away}-{line}",
            "market_type": "spread",
            "sides": [
                {"selection": "away", "team": away, "line": line},
                {"selection": "home", "team": home, "line": -line},
            ],
        }

    events = {
        "NCAAB": [
            {"title": "Other", "markets": [market(8.5, "North Carolina", "Duke")]},
            {
                "title": "North Carolina Central vs. VMI",
                "markets": [market(7.5), market(8.5), {**market(8.5), "market_type": "total"}],
            },
        ]
    }
    requested = []
    client = SimpleNamespace(
        sport_slate=lambda sport, day, tz: (
            requested.append((sport, day.isoformat())) or SimpleNamespace(events=events)
        )
    )
    calls = []

    def capture(_client, events_by_league, root, game_date):
        calls.append((events_by_league, root, game_date))
        return {"captured": 1}

    count = trial.capture_unmapped_cohort_markets(
        [row, mapped],
        tmp_path,
        client=client,
        capture_fn=capture,
        quote_fn=lambda r: {"ask": 0.5} if r is mapped else None,
    )

    assert count == 1
    assert requested == [("ncaab", "2026-11-11")]
    (events_by_league, root, game_date) = calls[0]
    assert (root, game_date) == (tmp_path, "2026-11-11")
    kept = [m for e in events_by_league["NCAAB"] for m in e["markets"]]
    assert [(m["market_type"], m["sides"][0]["team"], m["sides"][0]["line"]) for m in kept] == [
        ("spread", "North Carolina Central", 8.5)
    ]


def _write_trial_settings(tmp_path, model_id):
    (tmp_path / "auto_buyer_ncaab_spread_paper_trial.json").write_text(
        json.dumps(
            {
                "enabled": True,
                "model_id": model_id,
                "market_type": "spread",
                "min_saved_edge": 0.05,
                "max_saved_edge_exclusive": 0.08,
            }
        ),
        encoding="utf-8",
    )


def test_v7_trial_config_trades_v7_rows_only(tmp_path, monkeypatch):
    _write_trial_settings(tmp_path, "ncaab-spread-v7")
    monkeypatch.setattr(trial.RuntimePaths, "resolve", lambda: SimpleNamespace(runtime_root=tmp_path))
    base = {"sport": "ncaab", "market_type": "spread", "status": "open", "edge": "0.06"}
    monkeypatch.setattr(
        trial,
        "read_picks",
        lambda: [
            {**base, "pick_id": "v7", "model_version": "ncaab-spread-v7"},
            {**base, "pick_id": "v6", "model_version": "ncaab-spread-v6"},
        ],
    )
    monkeypatch.setattr(trial, "read_flat_picks", list)
    monkeypatch.setattr(trial, "settle_auto_buyer_ledger", lambda **_: None)
    monkeypatch.setattr(
        trial, "load_auto_buyer_state", lambda: {"max_event_lookahead_hours": 1.0, "unit_value_usd": 5.0}
    )
    monkeypatch.setattr(trial, "PAPER_AUTO_BUYER_DATA_ROOT", tmp_path / "paper_auto_buyer")
    monkeypatch.setattr(trial, "capture_unmapped_cohort_markets", lambda picks, root: 0)
    captured = {}

    class PaperBuyer:
        def __init__(self, *, config, data_root):
            captured["config"] = config

        def evaluate_and_execute(self, picks):
            captured["picks"] = picks
            return SimpleNamespace(dry_run_orders=[])

    monkeypatch.setattr(trial, "AutoPolymarketBuyer", PaperBuyer)
    assert trial.run_ncaab_spread_paper_trial()["candidates"] == 1
    assert [p["pick_id"] for p in captured["picks"]] == ["v7"]
    assert captured["config"].whitelisted_models == ("ncaab-spread-v7",)


def test_trial_config_naming_another_model_raises(tmp_path, monkeypatch):
    _write_trial_settings(tmp_path, "ncaab-spread-v5")
    monkeypatch.setattr(trial.RuntimePaths, "resolve", lambda: SimpleNamespace(runtime_root=tmp_path))
    # Fence off every side effect so a regression (no raise) cannot reach the real paper ledger.
    monkeypatch.setattr(trial, "PAPER_AUTO_BUYER_DATA_ROOT", tmp_path / "paper_auto_buyer")
    monkeypatch.setattr(trial, "settle_auto_buyer_ledger", lambda **_: None)
    monkeypatch.setattr(trial, "read_picks", list)
    monkeypatch.setattr(trial, "read_flat_picks", list)
    monkeypatch.setattr(
        trial, "load_auto_buyer_state", lambda: {"max_event_lookahead_hours": 1.0, "unit_value_usd": 5.0}
    )
    monkeypatch.setattr(trial, "capture_unmapped_cohort_markets", lambda picks, root: 0)
    monkeypatch.setattr(
        trial,
        "AutoPolymarketBuyer",
        lambda **_: SimpleNamespace(evaluate_and_execute=lambda picks: SimpleNamespace(dry_run_orders=[])),
    )
    with pytest.raises(ValueError, match="ncaab-spread-v6, ncaab-spread-v7, ncaab-spread-v8 or ncaab-spread-v11"):
        trial.run_ncaab_spread_paper_trial()
    with pytest.raises(ValueError, match="ncaab-spread-v6, ncaab-spread-v7, ncaab-spread-v8 or ncaab-spread-v11"):
        trial.paper_trial_status()


def test_v8_trial_config_trades_v8_rows_only(tmp_path, monkeypatch):
    _write_trial_settings(tmp_path, "ncaab-spread-v8")
    monkeypatch.setattr(trial.RuntimePaths, "resolve", lambda: SimpleNamespace(runtime_root=tmp_path))
    base = {"sport": "ncaab", "market_type": "spread", "status": "open", "edge": "0.06"}
    monkeypatch.setattr(
        trial,
        "read_picks",
        lambda: [
            {**base, "pick_id": "v8", "model_version": "ncaab-spread-v8"},
            {**base, "pick_id": "v7", "model_version": "ncaab-spread-v7"},
        ],
    )
    monkeypatch.setattr(trial, "read_flat_picks", list)
    monkeypatch.setattr(trial, "settle_auto_buyer_ledger", lambda **_: None)
    monkeypatch.setattr(
        trial, "load_auto_buyer_state", lambda: {"max_event_lookahead_hours": 1.0, "unit_value_usd": 5.0}
    )
    monkeypatch.setattr(trial, "PAPER_AUTO_BUYER_DATA_ROOT", tmp_path / "paper_auto_buyer")
    monkeypatch.setattr(trial, "capture_unmapped_cohort_markets", lambda picks, root: 0)
    captured = {}

    class PaperBuyer:
        def __init__(self, *, config, data_root):
            captured["config"] = config

        def evaluate_and_execute(self, picks):
            captured["picks"] = picks
            return SimpleNamespace(dry_run_orders=[])

    monkeypatch.setattr(trial, "AutoPolymarketBuyer", PaperBuyer)
    assert trial.run_ncaab_spread_paper_trial()["candidates"] == 1
    assert [p["pick_id"] for p in captured["picks"]] == ["v8"]
    assert captured["config"].whitelisted_models == ("ncaab-spread-v8",)


def test_real_buyer_treats_v6_and_v7_trial_rows_identically(tmp_path):
    """The bypass and whitelist are the only id-dependent steps: same row, same outcome under either id."""
    from model_prediction.domain import iso_utc, utc_now
    from model_prediction.portfolio.auto_executor import AutoPolymarketBuyer

    now = utc_now()
    row = {
        "pick_id": "p1",
        "event_id": "game-1",
        "sport": "ncaab",
        "market_type": "spread",
        "selection": "away",
        "status": "open",
        "decision": "CALL",
        "reason_code": "FLAT_CALL",
        "edge": "0.06",
        "line": 10.5,
        "model_probability": 0.56,
        "units": 1.0,
        "away_team": "Away",
        "home_team": "Home",
        "created_at_utc": iso_utc(now),
        "event_start_utc": iso_utc(now + timedelta(hours=6)),
        "market_quote_provenance": "indicative_slate",
        "market_quote_timestamp_valid": "False",
    }

    def run(config_model, row_model):
        buyer = AutoPolymarketBuyer(
            config=AutoExecutionConfig(
                mode="paper",
                execute_live=False,
                paper_ncaab_spread_v6_trial=True,
                whitelisted_models=(config_model,),
                blacklisted_models=(),
                edge_scaled_sizing_enabled=False,
                require_model_timestamp=True,
                capture_missing_slates=False,
                unit_value_usd=15.0,
                max_game_stake_usd=75.0,
                max_daily_spend_usd=750.0,
                min_edge=0.0,
                max_edge=0.25,
            ),
            live_quote_fn=lambda slug: {"market_slug": slug, "ask": 0.50, "side": "long"},
            data_root=tmp_path / f"{config_model}-{row_model}",
        )
        result = buyer.evaluate_and_execute([{**row, "model_id": row_model}])
        counters = {k: v for k, v in vars(result).items() if k.startswith("rejected_")}
        return counters, len(result.dry_run_orders)

    v6 = run("ncaab-spread-v6", "ncaab-spread-v6")
    v7 = run("ncaab-spread-v7", "ncaab-spread-v7")
    assert v7 == v6 and v6[1] == 1
    crossed_counters, crossed_orders = run("ncaab-spread-v7", "ncaab-spread-v6")
    assert crossed_orders == 0 and crossed_counters["rejected_not_whitelisted"] == 1


def test_trial_bypass_accepts_v7_and_still_refuses_live():
    row = {"model_version": "ncaab-spread-v7", "sport": "ncaab", "market_type": "spread"}
    assert _is_paper_ncaab_spread_v6_trial(
        row, AutoExecutionConfig(mode="paper", paper_ncaab_spread_v6_trial=True)
    )
    assert not _is_paper_ncaab_spread_v6_trial(
        row, AutoExecutionConfig(mode="live", paper_ncaab_spread_v6_trial=True)
    )
