"""quick-261202-t3h: the S2 corrected rerun's comparison, loader and reproduction gate.

Synthetic fixtures under tmp_path only; no real archive, scoreboard or outcome is read.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parents[2] / "scripts" / "nba_research" / "lab_261127"
# The NCAAB lab also ships a bare ``lab_common`` module. Import ours with the others' entries set aside,
# then restore them, so one pytest process can collect several labs without binding the wrong module.
_LAB_MODULES = ("lab_common", "inventory", "structure", "clockfix_s2_rerun_261202")
_saved = {name: sys.modules.pop(name) for name in _LAB_MODULES if name in sys.modules}
sys.path.insert(0, str(LAB))
try:
    import clockfix_s2_rerun_261202 as rr
    import lab_common as lc
    import structure as st
finally:
    sys.path.remove(str(LAB))
    for _name in _LAB_MODULES:
        sys.modules.pop(_name, None)
    sys.modules.update(_saved)
assert Path(lc.__file__).resolve().parent == LAB


def _event(eid: str, season: int, start: str, spread: list[tuple[float, str]]) -> dict:
    return {
        "event_id": eid,
        "season_year": season,
        "event_start_utc": start,
        "et_date": lc.et_date_of(start),
        "spread": [{"line": line, "t": t} for line, t in spread],
        "total": [],
    }


def test_first_move_comparison_classifies_identical_shifted_added_and_replaced() -> None:
    pre = _event("pre", 2018, "2018-01-05T00:30Z", [(1.0, "2018-01-04T15:00Z"), (2.5, "2018-01-04T16:00Z")])
    shifted_old = _event(
        "shift", 2019, "2019-01-05T00:30Z", [(1.0, "2019-01-04T20:00Z"), (2.5, "2019-01-04T21:00Z")]
    )
    shifted_new = _event(
        "shift", 2019, "2019-01-05T00:30Z", [(1.0, "2019-01-04T12:00Z"), (2.5, "2019-01-04T13:00Z")]
    )
    # both stored stamps sit after tip before correction, so only the corrected series has a move
    added_old = _event(
        "add", 2019, "2019-01-06T00:30Z", [(1.0, "2019-01-06T05:00Z"), (3.0, "2019-01-06T06:00Z")]
    )
    added_new = _event(
        "add", 2019, "2019-01-06T00:30Z", [(1.0, "2019-01-05T21:00Z"), (3.0, "2019-01-05T22:00Z")]
    )
    replaced_old = _event(
        "repl", 2019, "2019-01-07T00:30Z", [(1.0, "2019-01-06T20:00Z"), (2.5, "2019-01-06T21:00Z")]
    )
    replaced_new = _event(
        "repl", 2019, "2019-01-07T00:30Z", [(4.0, "2019-01-06T12:00Z"), (6.0, "2019-01-06T13:00Z")]
    )

    out = rr.compare_first_moves(
        [pre, shifted_old, added_old, replaced_old], [pre, shifted_new, added_new, replaced_new]
    )

    classes = out["classes"]["spread"]
    assert classes == {"pre": "identical", "shift": "time_shifted", "add": "added", "repl": "replaced"}
    counts = out["counts"]["spread"]
    assert (counts["shift_as_expected"], counts["shift_unexpected"], counts["removed"]) == (1, 0, 0)
    assert out["counts"]["total"]["both_none"] == 4
    assert [(e["event_id"], e["class"]) for e in out["exceptions"]] == [("repl", "replaced")]
    assert out["shift_delta_minutes"]["spread"] == {"480": 1}


def test_a_wrong_shift_amount_is_listed_as_unexpected() -> None:
    old = _event("x", 2019, "2019-01-05T00:30Z", [(1.0, "2019-01-04T20:00Z"), (2.5, "2019-01-04T21:00Z")])
    new = _event("x", 2019, "2019-01-05T00:30Z", [(1.0, "2019-01-04T14:00Z"), (2.5, "2019-01-04T15:00Z")])
    out = rr.compare_first_moves([old], [new])
    assert out["counts"]["spread"]["shift_unexpected"] == 1
    assert [e["class"] for e in out["exceptions"]] == ["shift_unexpected"]


def test_loader_reads_the_corrected_stamp_verbatim(tmp_path: Path) -> None:
    path = tmp_path / "espn_lines.jsonl"
    record = {
        "event_id": "2",
        "season_year": 2019,
        "event_start_utc": "2019-01-05T00:30Z",
        "tr_spread_movement": [
            {"line": 1.0, "line_date_raw": "2019-01-05T06:10Z", "line_date_utc": "2019-01-04T22:10Z"}
        ],
        "tr_total_movement": [],
    }
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    events = st.load_tr_events(path, {"2": {"home_team_id": "1", "away_team_id": "2"}})
    assert [m["t"] for m in events[0]["spread"]] == ["2019-01-04T22:10Z"]


def test_reproduction_gate_fails_on_any_single_field() -> None:
    card = {
        "n": 4590,
        "point": 0.5328976034858388,
        "plain95": [0.51, 0.55],
        "verdict": "NO-GO",
        "descriptive": {"per_season_hit_rate": {"2017": {"n": 746, "hit": 0.504}}},
    }
    same = json.loads(json.dumps(card))
    assert rr.reproduces(same, card)
    same["point"] += 1e-15
    assert rr.reproduces(same, card)
    for mutate in (
        lambda d: d.update(n=4591),
        lambda d: d.update(point=d["point"] + 1e-9),
        lambda d: d["plain95"].__setitem__(1, 0.56),
        lambda d: d.update(verdict="VALUE-CONFIRMED"),
        lambda d: d["descriptive"]["per_season_hit_rate"]["2017"].update(hit=0.504 + 1e-15),
        lambda d: d.pop("n"),
        lambda d: d.update(extra=1),
    ):
        other = json.loads(json.dumps(card))
        mutate(other)
        assert not rr.reproduces(other, card)
