import importlib.util
from pathlib import Path

import pytest

MODULE = Path(__file__).resolve().parents[2] / "scripts/nba_research/dec26_accuracy/study.py"
LOADER = importlib.util.spec_from_file_location("nba_dec26_study", MODULE)
study = importlib.util.module_from_spec(LOADER)
LOADER.loader.exec_module(study)


def game(event="1", date="2026-12-20"):
    return {"id": event, "tip": f"{date}T23:00:00Z", "home": "H", "away": "A"}


def packet(row, model, **kwargs):
    stamp = row["tip"][:10] + "T21:00:00Z"
    row[model] = {"version": study.BASE[model], "artifact_sha256": "a",
                  "published": stamp, "observed": stamp, **kwargs}


def test_winner_uses_only_latest_usable_spread_and_keeps_base():
    row = game()
    packet(row, "winner", probability=.6, point=4.)
    quote = {"home": "H", "away": "A", "tip": row["tip"],
             "observed": "2026-12-20T22:00:00Z", "published": "2026-12-20T22:00:00Z", "line": 8.}
    row["spread"] = [quote | {"observed": "2026-12-20T22:01:00Z", "line": 18.},
                     quote | {"home": "A", "line": -8.}, quote]
    spec = {"model": "winner", "base_sha256": "a", "weight": .5,
            "coefficients": [.1, 1.], "intercept": 0.}
    scored = study.predict(row, [], spec)
    assert scored["point"] == 6.
    assert scored["base_point"] == 4.
    assert scored["base_probability"] == .6
    stale = quote | {"published": "2026-12-20T17:00:00Z", "observed": "2026-12-20T22:00:00Z", "line": 5.}
    fresh = quote | {"published": "2026-12-20T20:50:00Z", "observed": "2026-12-20T20:55:00Z", "line": 9.}
    assert study.line(row | {"spread": [fresh, stale]}, "spread") == 9.
    aged = fresh | {"published": "2026-12-20T15:00:00Z", "observed": "2026-12-20T15:05:00Z"}
    old = stale | {"published": "2026-12-20T12:00:00Z", "observed": "2026-12-20T21:30:00Z"}
    assert study.line(row | {"spread": [aged, old]}, "spread") is None
    row["spread"].append(quote | {"line": 9.})
    assert study.predict(row, [], spec)["status"] == "NO_CALL"


def test_totals_prior_day_final_strictly_before_cutoff_and_exact_line_push():
    row, prior, same, late = game(), game("2", "2026-12-19"), game("3"), game("4", "2026-12-19")
    same["tip"] = "2026-12-20T16:00:00Z"
    for entry in (row, prior, same, late):
        packet(entry, "total", point=230.)
    same["total"] |= {"published": "2026-12-20T14:00:00Z", "observed": "2026-12-20T14:00:00Z"}
    prior["final"] = {"observed": "2026-12-20T02:00:00Z", "total": 220.}
    same["final"] = {"observed": "2026-12-20T19:00:00Z", "total": 201.}
    late["final"] = {"observed": "2026-12-20T22:00:00Z", "total": 200.}
    spec = {"model": "total", "base_sha256": "a", "lookback": 7, "min_history": 1,
            "fraction": .5, "sigma": 18.}
    row["total_line"] = [{"home": "H", "away": "A", "tip": row["tip"], "line": 228.,
                          "published": "2026-12-20T21:00:00Z", "observed": "2026-12-20T21:00:00Z"}]
    assert study.predict(row, [same, late], spec)["status"] == "NO_CALL"
    out = study.predict(row, [prior, same, late], spec)
    assert out["point"] == 225.
    assert out["base_probability"] > .5 > out["probability"]
    row["final"] = {"observed": "2026-12-21T02:00:00Z", "total": 228.}
    summary = study.metrics([row], [prior, same, late], spec)
    assert (summary["paired"], summary["binary"], summary["pushes"]) == (1, 0, 1)


def test_missing_provenance_and_overlapping_splits_fail_closed():
    row = game()
    packet(row, "winner", point=3., probability=.6)
    assert study.base(row, "winner", "another hash") is None
    del row["winner"]["observed"]
    assert study.base(row, "winner", "a") is None
    with pytest.raises(ValueError, match="whole ET dates"):
        study.chronology([row], [game("2")])
    with pytest.raises(ValueError, match="Duplicate"):
        study.slate([row, row])


def test_holdout_is_read_once_even_by_a_second_spec(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "CLAIMS", tmp_path / "claims")
    paths = {}
    for name, date in (("train", "2026-11-01"), ("validation", "2026-11-02"), ("holdout", "2026-11-03")):
        paths[name] = tmp_path / f"{name}.json"
        study.write_once(paths[name], [game(name, date)])
    for tag in ("a", "b"):
        if tag == "b":
            # A different holdout that only overlaps the first one must be refused too.
            paths["holdout"] = tmp_path / "overlap.json"
            study.write_once(paths["holdout"], [game("holdout", "2026-11-03"), game("extra", "2026-11-04")])
        spec = tmp_path / f"{tag}.spec.json"
        study.write_once(spec, {"model": "winner", "base_sha256": "a", "weight": .5,
                                "coefficients": [.1, 1.], "intercept": 0., "holdout_count": 1 if tag == "a" else 2,
                                "holdout_out": str(tmp_path / f"{tag}.out.json"),
                                "code_sha256": study.sha(MODULE)}
                         | {f"{key}_sha256": study.sha(path) for key, path in paths.items()})
        argv = ["study", "read-holdout", "--spec", str(spec), "--spec-sha256", study.sha(spec)]
        for key, path in paths.items():
            argv += [f"--{key}", str(path)]
        monkeypatch.setattr("sys.argv", argv)
        if tag == "a":
            study.main()
        else:
            with pytest.raises(ValueError, match="already read"):
                study.main()
    assert not (tmp_path / "b.out.json").exists()


def test_pregame_cli_writes_only_research_and_refuses_changed_spec(tmp_path, monkeypatch):
    now = study.datetime.now(study.UTC)
    tip = now + study.timedelta(minutes=70)
    day = study.day(tip).isoformat()
    row = game(date=day)
    row["tip"] = tip.isoformat()
    packet(row, "winner", probability=.6, point=4.)
    stamp = (now - study.timedelta(minutes=1)).isoformat()
    row["winner"] |= {"published": stamp, "observed": stamp}
    row["spread"] = [{"tip": row["tip"], "home": "H", "away": "A", "line": 8.,
                      "published": stamp, "observed": stamp}]
    root = tmp_path / "runtime"
    (root / "research").mkdir(parents=True)
    early, spec, schedule = tmp_path / "early.json", tmp_path / "spec.json", tmp_path / "slate.json"
    frozen = {"model": "winner", "base_sha256": "a", "weight": .5,
              "coefficients": [.1, 1.], "intercept": 0., "code_sha256": study.sha(MODULE)}
    study.write_once(early, frozen | {"issue_minutes": 5})
    study.write_once(spec, frozen)
    study.write_once(schedule, [row])

    def run(path):
        monkeypatch.setattr("sys.argv", ["study", "predict-date", "--date", day, "--spec", str(path),
                                         "--slate", str(schedule), "--runtime-root", str(root),
                                         "--spec-sha256", study.sha(path)])
        study.main()

    out = root / "research" / "nba_dec26_accuracy"
    run(early)
    assert not list(out.glob("*.json"))
    run(spec)
    prediction, = out.glob("*.json")
    first = prediction.read_bytes()
    assert study.read(prediction)["row"]["point"] == 6.
    run(spec)
    assert list(out.glob("*.json")) == [prediction]
    assert prediction.read_bytes() == first
    spec.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        study.main()


def test_replay_producer_spread_rule_final_time_and_split(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("nba_dec26_packets", MODULE.with_name("produce_packets.py"))
    packets = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(packets)
    match = {"id": "1", "tip": "2026-11-10T00:30:00+00:00", "home": "New York Knicks", "away": "Milwaukee Bucks"}

    def rung(slug, team, line, mid, observed):
        return {"market_type": "spread", "market_slug": slug, "team": team, "line": line,
                "long": {"midpoint": mid, "bid": mid - .01, "ask": mid + .01}, "observed_at_utc": observed,
                "event_start_utc": "2026-11-10T00:30:00Z"}

    book = [
        rung("a", "Milwaukee Bucks", 6.5, .51, "2026-11-09T23:20:00Z"),
        rung("b", "Knicks", -9.5, .40, "2026-11-09T23:25:00Z"),
        rung("late", "Knicks", -12.5, .50, "2026-11-09T23:31:00Z"),
        rung("old", "Knicks", -3.5, .50, "2026-11-09T22:00:00Z"),
    ]
    wide = rung("wide", "Knicks", -24.5, .50, "2026-11-09T23:25:00Z")
    wide["long"] |= {"bid": .05, "ask": .95}
    closed = rung("closed", "Knicks", -15.5, .50, "2026-11-09T23:25:00Z") | {"market_state": "MARKET_STATE_HALTED"}
    invalid = rung("invalid", "Knicks", -18.5, .50, "2026-11-09T23:25:00Z") | {"timestamp_valid": False}
    quote = packets.main_spread(book + [wide, closed, invalid], match)
    assert quote["line"] == 6.5
    tied = [rung("z", "Knicks", -3.5, .55, "2026-11-09T23:25:00Z"),
            rung("y", "Knicks", -9.5, .45, "2026-11-09T23:25:00Z")]
    assert packets.main_spread(tied, match)["line"] == 3.5
    edge = [rung("new", "Knicks", -9.5, .40, "2026-11-09T17:35:00Z"),
            rung("aged", "Knicks", -3.5, .50, "2026-11-09T17:25:00Z")]
    assert packets.main_spread(edge, match)["line"] == 9.5
    cache = {"rows": [
        {"event_id": key, "start_utc": tip, "home_team": "H", "away_team": "A",
         "home_score": 1, "away_score": 0, "pure": {}}
        for key, tip in (("open", "2026-12-03T00:30:00+00:00"), ("sealed", "2026-12-04T00:00:00+00:00"))
    ]}
    monkeypatch.setattr(packets, "V13_CACHE", tmp_path / "cache.pkl")
    monkeypatch.setattr(packets, "LAST_DATE", packets.date(2030, 1, 1))
    packets.V13_CACHE.write_bytes(packets.pickle.dumps(cache))
    assert list(packets.load_games()) == ["open"]
    assert quote["observed"] == "2026-11-09T23:20:00+00:00"
    assert packets.main_spread([rung("b", "Knicks", -9.5, .4, "2026-11-09T23:25:00Z")], match)["line"] == 9.5
    assert packets.main_spread([rung("a", "Knicks", -9.5, .5, "2026-11-09T17:29:00Z")], match) is None
    assert packets.main_spread([rung("a", "Lakers", -9.5, .5, "2026-11-09T23:25:00Z")], match) is None
    # 00:30Z on Nov 10 is the evening of Nov 9 in New York, so the final is known at noon ET Nov 10.
    assert packets.final_known(study.timestamp(match["tip"])) == "2026-11-10T17:00:00+00:00"

    def nights(first, days, per_day):
        start = study.datetime.fromisoformat(first + "T23:30:00+00:00")
        return [{"id": f"{first}-{d}-{i}", "tip": (start + study.timedelta(days=d)).isoformat()}
                for d in range(days) for i in range(per_day)]

    rows = nights("2025-12-01", 70, 6) + nights("2026-10-20", 40, 6)
    parts = packets.split_total(rows)
    study.chronology(parts["train"], parts["validation"])
    study.chronology(parts["validation"], parts["holdout"])
    size = {name: len(part) for name, part in parts.items()}
    assert abs(size["train"] / sum(size.values()) - .6) <= .02
    first_validation = packets.et_day(parts["validation"][0])
    known = [row for row in parts["train"]
             if packets.date(2026, 10, 1) <= packets.et_day(row) < first_validation - packets.timedelta(days=1)]
    assert len(known) >= 20
    parts = packets.split_winner(nights("2026-10-20", 40, 6))
    assert [len(part) for part in parts.values()] == [144, 48, 48]
