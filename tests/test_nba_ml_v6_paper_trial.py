import json
from dataclasses import replace
from datetime import timedelta
from types import SimpleNamespace

import pytest

from model_prediction.domain import iso_utc, parse_utc, utc_now
from model_prediction.portfolio import nba_ml_v6_paper_trial as trial
from model_prediction.portfolio.auto_executor import AutoExecutionConfig, AutoPolymarketBuyer


def _game(event_id: str, home: str, away: str, start, **extra) -> dict:
    """A template row as the forecast writes it for the champion moneyline (another model's numbers)."""
    return {
        "event_id": event_id,
        "sport": "nba",
        "market_type": "moneyline",
        "status": "open",
        "model_id": "nba-elo-trend-lr-v5",
        "home_team": home,
        "away_team": away,
        "event_start_utc": iso_utc(start),
        "selection": "home",
        "edge": 0.11,
        "market_probability": 0.6,
        "model_probability": 0.7,
        "american_odds": "-150",
        "market_quote_observed_at_utc": iso_utc(start - timedelta(hours=3)),
        "rationale": "Learned LR call (aec-nba-dal-den-2026-11-24)",
        **extra,
    }


class _Engine:
    """Returns a fixed home probability per event and records what it was asked."""

    def __init__(self, probabilities: dict[str, float]):
        self.probabilities = probabilities
        self.calls: list[tuple[int, list[str]]] = []

    def predict_games(self, history, upcoming):
        self.calls.append((len(history), [g.event_id for g in upcoming]))
        return [
            SimpleNamespace(
                event_id=g.event_id,
                market_type="moneyline",
                probabilities={"home": self.probabilities[g.event_id]},
            )
            for g in upcoming
        ] + [
            SimpleNamespace(event_id=g.event_id, market_type="spread", probabilities={"away": 0.5})
            for g in upcoming
        ]


class _Store:
    def __init__(self, teams: set[str], per_day: dict[str, int] | None = None, history_age_days: int = 1):
        self.history_age_days = history_age_days
        self.teams = teams
        self.per_day = per_day or {}
        self.asked: list[str] = []

    def games_before(self, sport, day):
        assert sport == "nba"
        self.asked.append(day)
        latest = parse_utc(f"{day}T00:00:00Z") - timedelta(days=self.history_age_days)
        return [SimpleNamespace(home_team=t, away_team=t, start=latest) for t in sorted(self.teams)] * max(
            1, self.per_day.get(day, 1)
        )


def test_probabilities_use_history_before_the_games_et_date_and_skip_unknown_teams():
    start = utc_now() + timedelta(hours=1)
    rows = [
        _game("1", "Denver Nuggets", "Dallas Mavericks", start),
        _game("2", "Los Angeles Clippers", "Dallas Mavericks", start),  # name the history does not know
    ]
    engine = _Engine({"1": 0.62, "2": 0.4})
    store = _Store({"Denver Nuggets", "Dallas Mavericks"})
    out = trial.home_win_probabilities(rows, engine=engine, store=store)
    assert out == {"1": 0.62}
    # The engine is only asked about the game whose teams it knows, so no default-rated team is priced.
    assert [ids for _, ids in engine.calls] == [["1"]]
    assert len(store.asked) == 1


def test_polymarket_clippers_name_is_mapped_to_the_history_name_not_skipped():
    start = utc_now() + timedelta(hours=1)
    rows = [_game("7", "Houston Rockets", "Los Angeles Clippers", start)]
    engine = _Engine({"7": 0.45})
    store = _Store({"Houston Rockets", "LA Clippers"})
    assert trial.home_win_probabilities(rows, engine=engine, store=store) == {"7": 0.45}
    assert [ids for _, ids in engine.calls] == [["7"]]


def test_probabilities_are_one_history_per_et_date():
    # 02:30Z is still the previous ET evening, so these two share one history cutoff.
    base = utc_now().replace(hour=2, minute=30, second=0, microsecond=0) + timedelta(days=1)
    rows = [
        _game("1", "Denver Nuggets", "Dallas Mavericks", base),
        _game("2", "Denver Nuggets", "Dallas Mavericks", base + timedelta(hours=24)),
    ]
    engine = _Engine({"1": 0.6, "2": 0.55})
    store = _Store({"Denver Nuggets", "Dallas Mavericks"})
    trial.home_win_probabilities(rows, engine=engine, store=store)
    assert len(store.asked) == len(set(store.asked)) == 2


def test_pick_rows_price_both_sides_and_carry_no_template_numbers():
    now = utc_now()
    template = _game("401", "Denver Nuggets", "Dallas Mavericks", now + timedelta(hours=1))
    home, away = trial.build_pick_rows(template, 0.64, now=now)
    assert (home["selection"], away["selection"]) == ("home", "away")
    assert home["model_probability"] == pytest.approx(0.64)
    assert away["model_probability"] == pytest.approx(0.36)
    for row in (home, away):
        assert row["model_id"] == row["model_version"] == "nba-moneyline-v9"
        assert row["status"] == "open" and row["decision"] == "CALL"
        assert row["created_at_utc"] == iso_utc(now)
        # Another model's edge, odds, probabilities and quote time must not ride along.
        for stale in ("edge", "american_odds", "market_probability", "market_quote_observed_at_utc"):
            assert stale not in row
        assert row["event_id"] == "401" and row["home_team"] == "Denver Nuggets"
    assert home["pick_id"] == "nba-ml-v6-401-home" and away["pick_id"] == "nba-ml-v6-401-away"
    # The template is not mutated.
    assert template["edge"] == 0.11 and template["model_probability"] == 0.7


def test_trial_games_are_one_open_nba_moneyline_per_event_inside_the_lookahead():
    now = utc_now()
    soon = now + timedelta(minutes=40)
    rows = [
        _game("1", "A", "B", soon),
        _game("1", "A", "B", soon, model_id="other"),  # duplicate event from another tier
        _game("2", "C", "D", now + timedelta(hours=5)),  # beyond the 1h window
        _game("3", "E", "F", now - timedelta(minutes=5)),  # already started
        _game("4", "G", "H", soon, status="settled"),
        _game("5", "I", "J", soon, market_type="spread"),
        _game("6", "K", "L", soon, sport="ncaab"),
    ]
    games = trial._template_games(rows, now=now, lookahead_hours=1.0)
    assert [g["event_id"] for g in games] == ["1"]


@pytest.fixture
def harness(tmp_path, monkeypatch):
    (tmp_path / trial.SETTINGS_FILE_NAME).write_text(
        json.dumps(
            {"enabled": True, "model_id": "nba-moneyline-v9", "market_type": "moneyline", "_state_version": 1}
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        trial.RuntimePaths,
        "resolve",
        lambda *a, **k: SimpleNamespace(runtime_root=tmp_path, repo_root=tmp_path),
    )
    paper_root = tmp_path / "paper_auto_buyer"
    paper_root.mkdir()
    monkeypatch.setattr(trial, "PAPER_AUTO_BUYER_DATA_ROOT", paper_root)
    monkeypatch.setattr(trial, "settle_auto_buyer_ledger", lambda **_: None)
    monkeypatch.setattr(
        trial,
        "load_auto_buyer_state",
        lambda: {
            "enabled": True,
            "max_event_lookahead_hours": 1.0,
            "unit_value_usd": 5.0,
            "whitelist_models": ["nba-spread-margin-v9"],
            "disabled_sport_markets": [["nba", "total"]],
            "max_edge": 0.5,
            "min_edge": 0.0,
        },
    )
    captured: dict = {"recorded": []}

    class PaperBuyer:
        def __init__(self, *, config, data_root):
            captured["config"] = config
            captured["data_root"] = data_root

        def evaluate_and_execute(self, picks):
            captured["picks"] = picks
            preview = (
                {"pick_id": picks[0]["pick_id"], "market_slug": "aec-nba-dal-den-2026-11-24"}
                if picks
                else None
            )
            return SimpleNamespace(dry_run_orders=[preview] if preview else [], rejected_low_edge=1)

    monkeypatch.setattr(trial, "_TrialBuyer", PaperBuyer)
    monkeypatch.setattr(
        trial, "record_auto_buy_execution", lambda payload, **kw: captured["recorded"].append((payload, kw))
    )
    return SimpleNamespace(root=tmp_path, paper_root=paper_root, captured=captured)


def _run(harness, rows):
    now = utc_now()
    engine = _Engine({r["event_id"]: 0.64 for r in rows})
    store = _Store({"Denver Nuggets", "Dallas Mavericks", "Boston Celtics", "Miami Heat"})
    return trial.run_nba_ml_v6_paper_trial(engine=engine, store=store, pick_source=lambda: rows), now


def test_disabled_or_missing_config_does_nothing(harness):
    (harness.root / trial.SETTINGS_FILE_NAME).unlink()
    assert trial.run_nba_ml_v6_paper_trial() == {"status": "disabled", "reason": "config_missing"}
    (harness.root / trial.SETTINGS_FILE_NAME).write_text(
        json.dumps({"enabled": False, "model_id": "nba-moneyline-v9", "market_type": "moneyline"}),
        encoding="utf-8",
    )
    assert trial.run_nba_ml_v6_paper_trial() == {"status": "disabled"}
    assert "config" not in harness.captured


def test_wrong_model_in_config_is_refused(harness):
    (harness.root / trial.SETTINGS_FILE_NAME).write_text(
        json.dumps({"enabled": True, "model_id": "nba-elo-trend-lr-v5", "market_type": "moneyline"}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="nba-moneyline-v9"):
        trial.run_nba_ml_v6_paper_trial()


def test_buyer_gets_the_published_rules_in_paper_mode_for_v6_only(harness):
    rows = [_game("401", "Denver Nuggets", "Dallas Mavericks", utc_now() + timedelta(minutes=30))]
    result, _ = _run(harness, rows)
    config = harness.captured["config"]
    assert (config.mode, config.execute_live) == ("paper", False)
    assert config.whitelisted_models == ("nba-moneyline-v9",)
    assert config.blacklisted_models == () and config.disabled_sport_markets == ()
    # The published rules are fixed here, not inherited from the live state (which says 0% to 50%).
    assert (config.min_edge, config.max_edge) == (0.035, 0.12)
    assert config.min_model_probability == 0.50
    assert config.max_moneyline_price == 0.65
    assert config.unit_value_usd == 5.0
    assert config.require_model_timestamp is True
    assert config.auto_quarantine_underperforming is False
    assert [p["pick_id"] for p in harness.captured["picks"]] == [
        "nba-ml-v6-401-home",
        "nba-ml-v6-401-away",
    ]
    assert result == {
        "status": "paper",
        "candidates": 1,
        "priced": 1,
        "paper_orders": 1,
        "rejections": {"rejected_low_edge": 1},
    }
    assert config.dedup_own_ledger_only is True
    assert config.ledger_scope.order_prefix == trial.PAPER_ORDER_PREFIX


def test_fills_are_recorded_in_the_shared_paper_ledger_with_a_v6_order_id(harness):
    rows = [_game("401", "Denver Nuggets", "Dallas Mavericks", utc_now() + timedelta(minutes=30))]
    _run(harness, rows)
    ((payload, kwargs),) = harness.captured["recorded"]
    assert payload["order_id"] == "PAPER-NBA-ML-V6-nba-ml-v6-401-home"
    assert kwargs["order_state"] == "ORDER_STATE_FILLED"
    assert kwargs["jsonl_path"] == harness.paper_root / "auto_buyer_ledger.jsonl"


def test_a_game_already_in_the_paper_ledger_is_not_priced_or_bought_again(harness):
    start = utc_now() + timedelta(minutes=30)
    bought = {
        "pick_id": "old",
        "order_id": "PAPER-NBA-ML-V6-old",
        "event_id": "401",
        "sport": "NBA",
        "market_type": "moneyline",
        "selection": "away",
        "away_team": "Dallas Mavericks",
        "home_team": "Denver Nuggets",
        "event_start_utc": iso_utc(start),
        "status": "open",
    }
    (harness.paper_root / "auto_buyer_ledger.jsonl").write_text(json.dumps(bought) + "\n", encoding="utf-8")
    rows = [
        _game("401", "Denver Nuggets", "Dallas Mavericks", start),
        _game("402", "Boston Celtics", "Miami Heat", start + timedelta(minutes=5)),
    ]
    result, _ = _run(harness, rows)
    assert {p["event_id"] for p in harness.captured["picks"]} == {"402"}
    assert result["candidates"] == 1


def test_no_candidates_skips_the_engine_and_the_buyer(harness):
    result, _ = _run(harness, [])
    assert result == {"status": "paper", "candidates": 0, "priced": 0, "paper_orders": 0}
    assert "config" not in harness.captured


def test_set_enabled_round_trips_through_the_versioned_file(harness):
    assert trial.set_paper_trial_enabled(False)["enabled"] is False
    assert json.loads((harness.root / trial.SETTINGS_FILE_NAME).read_text())["enabled"] is False
    assert trial.paper_trial_status()["enabled"] is False
    with pytest.raises(TypeError):
        trial.set_paper_trial_enabled("yes")  # type: ignore[arg-type]


def test_nothing_priced_is_an_error_not_a_quiet_success(harness):
    # Both games name a team the history does not know, so no game can be priced.
    start = utc_now() + timedelta(minutes=20)
    rows = [_game("9", "Atlantis Krakens", "Dallas Mavericks", start)]
    result = trial.run_nba_ml_v6_paper_trial(
        engine=_Engine({"9": 0.6}), store=_Store({"Dallas Mavericks"}), pick_source=lambda: rows
    )
    assert result["status"] == "error" and "no games priced" in result["reason"]
    assert "config" not in harness.captured


def test_buyer_runs_on_the_shared_paper_ledger_root(harness):
    rows = [_game("401", "Denver Nuggets", "Dallas Mavericks", utc_now() + timedelta(minutes=20))]
    _run(harness, rows)
    # Its daily totals and bought-index read <root>/paper_auto_buyer, the ledger the fills go to.
    assert harness.captured["data_root"] == harness.root
    assert harness.captured["data_root"] / "paper_auto_buyer" == harness.paper_root


def _real_buyer_result(tmp_path, *, p_home: float, ask: float):
    """One game through the REAL buyer gates (only the exchange quote is faked)."""
    now = utc_now()
    state = {"max_event_lookahead_hours": 0.5, "unit_value_usd": 5.0}
    config = trial._trial_config(state)
    template = _game("401", "Denver Nuggets", "Dallas Mavericks", now + timedelta(minutes=20))
    picks = trial.build_pick_rows(template, p_home, now=now)
    buyer = trial._TrialBuyer(
        config=config,
        live_quote_fn=lambda slug: {"market_slug": slug, "ask": ask, "side": "long"},
        data_root=tmp_path,
    )
    return buyer.evaluate_and_execute(picks)


def test_real_buyer_buys_edges_between_3_5_and_7_5_percent_for_nba_moneyline(tmp_path):
    # The stock buyer demands 7.5% on an NBA moneyline; the trial's published floor is 3.5%.
    for p_home, ask in ((0.585, 0.53), (0.57, 0.53)):  # 5.5% and 4.0% edge
        result = _real_buyer_result(tmp_path / f"{p_home}", p_home=p_home, ask=ask)
        assert len(result.dry_run_orders) == 1, (p_home, ask, result)
        assert result.dry_run_orders[0]["selection"] == "home"


def test_real_buyer_still_rejects_outside_the_band_below_50_percent_and_dear_prices(tmp_path):
    cases = {
        "low_edge": (0.555, 0.53, "rejected_low_edge"),  # 2.5%
        "too_big": (0.66, 0.53, "rejected_unrealistic_edge"),  # 13%
    }
    for name, (p_home, ask, counter) in cases.items():
        result = _real_buyer_result(tmp_path / name, p_home=p_home, ask=ask)
        assert not result.dry_run_orders, name
        assert getattr(result, counter) >= 1, name
    # Model gives the side under 50%: the probability floor, not the edge band, stops it.
    below = _real_buyer_result(tmp_path / "below", p_home=0.45, ask=0.40)
    assert not below.dry_run_orders and below.rejected_below_win_probability >= 1
    # A favorite priced above 65 cents is never bought even with an in-band edge.
    dear = _real_buyer_result(tmp_path / "dear", p_home=0.78, ask=0.70)
    assert not dear.dry_run_orders


def test_other_books_fills_do_not_stop_the_trial_from_pricing_a_game(harness):
    start = utc_now() + timedelta(minutes=30)
    other = {
        "pick_id": "cohort",
        "order_id": "PAPER-cohort-1",
        "model_id": "nba-elo-trend-lr-v5",
        "event_id": "401",
        "sport": "NBA",
        "market_type": "moneyline",
        "selection": "away",
        "away_team": "Dallas Mavericks",
        "home_team": "Denver Nuggets",
        "event_start_utc": iso_utc(start),
        "status": "open",
    }
    (harness.paper_root / "auto_buyer_ledger.jsonl").write_text(json.dumps(other) + "\n", encoding="utf-8")
    result, _ = _run(harness, [_game("401", "Denver Nuggets", "Dallas Mavericks", start)])
    assert result["candidates"] == 1


def test_each_book_ignores_the_others_rows(tmp_path):
    mine = {"order_id": f"{trial.PAPER_ORDER_PREFIX}x", "model_id": trial.TRIAL_MODEL_ID}
    theirs = {"order_id": "PAPER-cohort-1", "model_id": "nba-elo-trend-lr-v5"}
    trial_buyer = trial._TrialBuyer(config=trial._trial_config({"unit_value_usd": 5.0}), data_root=tmp_path)
    assert (trial_buyer._owns_ledger_row(mine), trial_buyer._owns_ledger_row(theirs)) == (True, False)
    others = AutoPolymarketBuyer(config=AutoExecutionConfig(mode="paper"), data_root=tmp_path)
    assert (others._owns_ledger_row(mine), others._owns_ledger_row(theirs)) == (False, True)


def test_master_switch_stops_the_trial(harness, monkeypatch):
    monkeypatch.setattr(trial, "load_auto_buyer_state", lambda: {"enabled": False})
    start = utc_now() + timedelta(minutes=30)
    result, _ = _run(harness, [_game("401", "Denver Nuggets", "Dallas Mavericks", start)])
    assert result == {"status": "disabled", "reason": "auto_buyer_disabled"}
    assert "config" not in harness.captured


def test_stale_history_prices_nothing():
    rows = [_game("1", "Denver Nuggets", "Dallas Mavericks", utc_now() + timedelta(hours=1))]
    store = _Store({"Denver Nuggets", "Dallas Mavericks"}, history_age_days=trial.MAX_HISTORY_AGE_DAYS + 1)
    assert trial.home_win_probabilities(rows, engine=_Engine({"1": 0.62}), store=store) == {}


def _ledger_row(order_id: str, event_id: str, **extra) -> dict:
    now = iso_utc(utc_now())
    return {
        "pick_id": order_id,
        "order_id": order_id,
        "model_id": trial.TRIAL_MODEL_ID,
        "event_id": event_id,
        "sport": "NBA",
        "market_type": "moneyline",
        "selection": "home",
        "market_slug": f"aec-nba-{event_id}",
        "token_side": "long",
        "event_start_utc": now,
        "executed_at_utc": now,
        "status": "open",
        "cost_usd": 5.0,
        "shares": 10.0,
        **extra,
    }


@pytest.mark.parametrize("trial_owns_rows", [True, False])
def test_a_paper_book_neither_dedups_nor_stops_on_another_books_rows(tmp_path, trial_owns_rows):
    prefix = trial.PAPER_ORDER_PREFIX if trial_owns_rows else "PAPER-cohort-"
    rows = [
        _ledger_row(f"{prefix}open", "401"),
        _ledger_row(
            f"{prefix}lost",
            "402",
            status="settled",
            result="loss",
            pnl_usd=-5.0,
            settled_at_utc=iso_utc(utc_now()),
        ),
    ]
    book = tmp_path / "paper_auto_buyer"
    book.mkdir()
    (book / "auto_buyer_ledger.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    trial_config = replace(trial._trial_config({"unit_value_usd": 5.0}), max_daily_loss_usd=1.0)
    buyers = {
        True: trial._TrialBuyer(config=trial_config, data_root=tmp_path, live_quote_fn=lambda slug: {}),
        False: AutoPolymarketBuyer(
            config=AutoExecutionConfig(mode="paper", max_daily_loss_usd=1.0),
            data_root=tmp_path,
            live_quote_fn=lambda slug: {},
        ),
    }
    for is_trial, buyer in buyers.items():
        own = is_trial == trial_owns_rows
        assert (f"{prefix}open" in buyer._build_bought_index()["pick_ids"]) is own
        result = buyer.evaluate_and_execute([{"pick_id": "new", "sport": "NBA", "status": "open"}])
        assert (result.rejected_daily_loss_breaker > 0) is own


def test_a_pass_that_can_send_real_orders_still_sees_trial_rows(tmp_path):
    mine = {"order_id": f"{trial.PAPER_ORDER_PREFIX}x", "model_id": trial.TRIAL_MODEL_ID}
    for config in (AutoExecutionConfig(mode="live"), AutoExecutionConfig(mode="paper", execute_live=True)):
        assert AutoPolymarketBuyer(config=config, data_root=tmp_path)._owns_ledger_row(mine)


def test_trial_losses_never_quarantine_a_model_in_another_paper_book(tmp_path):
    old = "2026-11-01T00:00:00Z"
    lost = {"status": "settled", "result": "loss", "pnl_usd": -5.0}
    rows = [
        _ledger_row(
            f"{trial.PAPER_ORDER_PREFIX}{i}",
            str(500 + i),
            event_start_utc=old,
            executed_at_utc=old,
            settled_at_utc=old,
            **lost,
        )
        for i in range(16)
    ]
    book = tmp_path / "paper_auto_buyer"
    book.mkdir()
    (book / "auto_buyer_ledger.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    buyer = AutoPolymarketBuyer(
        config=AutoExecutionConfig(mode="paper"), data_root=tmp_path, live_quote_fn=lambda slug: {}
    )
    assert buyer.config.auto_quarantine_underperforming
    result = buyer.evaluate_and_execute([{"pick_id": "new", "sport": "NBA", "status": "open"}])
    assert not result.quarantined_models
