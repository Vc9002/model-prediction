"""NCAAF new-feature investigation (quick-261127-inv-ncaaf-new-features) tests.

No test reads a real 2026 outcome: the opt-in loader is pointed at a temp finals file. The phase-1 guard check reads
the real pinned source only to prove it still refuses a 2026 event.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "ncaaf_research" / "inv_features_261127"))

import inv_common as ic

nc = ic.nc


def _scores_file(tmp_path: Path) -> Path:
    p = tmp_path / "games.jsonl"
    rows = [
        {
            "event_id": "E1",
            "event_start_utc": "2026-09-05T16:00Z",
            "status": "completed",
            "home_score": 31,
            "away_score": 17,
        },
        {
            "event_id": "E2",
            "event_start_utc": "2026-09-05T20:00Z",
            "status": "scheduled",
            "home_score": None,
            "away_score": None,
        },
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return p


def test_outcomes_refused_without_opt_in(tmp_path, monkeypatch):
    import forward_core as fc

    monkeypatch.setattr(fc, "SCORES", _scores_file(tmp_path))
    with pytest.raises(ic.InvOptInError):
        ic.inv_outcomes_2026(["E1"], opt_in=None)
    with pytest.raises(ic.InvOptInError):
        ic.inv_outcomes_2026(["E1"], opt_in="wrong-token")


@pytest.mark.needs_data("data/research/ncaaf_v7_work/v5_replay_rows.jsonl")
def test_outcome_join_works_with_opt_in(tmp_path, monkeypatch):
    import forward_core as fc

    monkeypatch.setattr(fc, "SCORES", _scores_file(tmp_path))
    out = ic.inv_outcomes_2026(["E1", "E2"], opt_in=ic.OPT_IN_TOKEN)
    assert out == {
        "E1": {
            "home_score": 31.0,
            "away_score": 17.0,
            "margin": 14.0,
            "total": 48.0,
            "start_utc": "2026-09-05T16:00Z",
        }
    }


@pytest.mark.needs_data("data/research/ncaaf_v7_work/v5_replay_rows.jsonl")
def test_phase1_guard_still_refuses_2026():
    import forward_core as fc

    e = next(iter(fc.forward_meta()))
    with pytest.raises(nc.CurrentSeasonOutcomeError):
        nc.join_outcomes([e])


def test_addendum_matches_stamp_and_extends_phase1():
    import forward_inv as fi

    ok, sha = fi.rule_sha()
    assert ok, sha
    rule = json.loads(fi.RULE_PATH.read_text(encoding="utf-8"))
    p1 = REPO / "scripts/ncaaf_research/feature_lab_261127/rule_feature_lab_261127.json"
    stamp = p1.with_suffix(".sha256").read_text(encoding="utf-8").split()[0]
    assert rule["extends"]["sha256"] == stamp
    assert nc.canonical_sha256(json.loads(p1.read_text(encoding="utf-8"))) == stamp  # phase-1 pin unedited
    assert rule["confirmation_family"]["K_c"] == len(rule["confirmation_family"]["members"]) >= 2


def test_second_read_refused(tmp_path, monkeypatch):
    import forward_inv as fi

    monkeypatch.setattr(fi, "READ_LOG", tmp_path / "read_log.jsonl")
    fi.claim_read("abc")
    with pytest.raises(SystemExit):
        fi.claim_read("abc")
    fi.claim_read("other-sha")  # a different sha is a different read


def test_qb_rows_primary_passer_and_tie():
    import build

    payload = {
        "boxscore": {
            "players": [
                {
                    "team": {"id": "1"},
                    "statistics": [
                        {
                            "name": "passing",
                            "labels": ["C/ATT", "YDS", "AVG", "TD", "INT", "QBR"],
                            "athletes": [
                                {"athlete": {"id": "11"}, "stats": ["10/20", "150", "7.5", "1", "0", "60"]},
                                {"athlete": {"id": "12"}, "stats": ["12/20", "90", "4.5", "0", "1", "30"]},
                            ],
                        },
                    ],
                },
                {
                    "team": {"id": "2"},
                    "statistics": [
                        {"name": "rushing", "labels": ["CAR", "YDS"], "athletes": []},
                    ],
                },
            ]
        }
    }
    meta = {"event_id": "9", "season": 2024, "start_utc": "2024-09-01T00:00Z"}
    rows = build.qb_rows(meta, payload)
    assert len(rows) == 1  # team 2 has no passing line: no row (fail closed, never guessed)
    r = rows[0]
    assert (r["qb_id"], r["qb_att"], r["team_att"], r["n_passers"]) == ("11", 20.0, 40.0, 2)


def test_q_features_use_admitted_games_only(tmp_path, monkeypatch):
    from datetime import UTC, datetime, timedelta

    import build

    rows = [
        {
            "event_id": "g1",
            "season": 2024,
            "kickoff_utc": "2024-09-01T00:00:00Z",
            "team_id": "A",
            "qb_id": "q1",
            "qb_att": 30.0,
            "qb_yds": 210.0,
            "team_att": 30.0,
            "n_passers": 1,
        },
        {
            "event_id": "g2",
            "season": 2024,
            "kickoff_utc": "2024-09-08T00:00:00Z",
            "team_id": "A",
            "qb_id": "q2",
            "qb_att": 25.0,
            "qb_yds": 200.0,
            "team_att": 30.0,
            "n_passers": 2,
        },
    ]
    p = tmp_path / "qb.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    monkeypatch.setattr(build, "QB_ROWS", p)
    kick = datetime(2024, 9, 8, 2, 0, tzinfo=UTC)  # g2 kicked 2 h earlier: not admitted (needs + 5 h)
    c1 = {"event_id": "t1", "season": 2024, "home_id": "A", "away_id": "B", "decision": kick}
    c2 = {
        "event_id": "t2",
        "season": 2024,
        "home_id": "A",
        "away_id": "B",
        "decision": kick + timedelta(days=3),
    }
    f = build.q_features([c1, c2])
    assert f["t1"]["Q__change__s"] == 0.0  # only g1 admitted
    assert f["t2"]["Q__change__s"] == 1.0  # g2 (new passer) admitted
    assert f["t1"]["Q__none_a__x"] == 1.0
