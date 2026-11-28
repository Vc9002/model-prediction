"""Proof tests of the prediction path and the spec gate (quick 261128-64i, T2 part b-2b).

Run alone, never with the whole suite:
    pytest tests/research/test_ncaaf_model_261128_predict.py -o addopts='' -q -rs

Data tests need the write-once inputs snapshot (``nf_run.py snapshot``); CI has no data so they skip there, locally the
verify step requires zero skips. They run on the REAL prediction function (``nf_predict.Predictor.game_row`` and
``predict_pick``), with the fit loaded from the committed spec when it exists (``fit_source`` in the proof context)
and from ablations.json before that. Both sides of every comparison rebuild everything in memory from their own
records: no disk cache, no ``cache/arms``, no preload.

The spec-gate tests build toy repos in a temp dir and run real ``git`` against them.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts" / "ncaaf_research" / "model_261128"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import nf_common
import nf_predict
import nf_spec
from nf_common import (
    OUT,
    OutcomeKeyError,
    SealedError,
    canonical_sha256,
    et_date,
    iso_utc,
    parse_kickoff,
    read_json,
)
from nf_frame import Frame, Game, decision_time, load_records, truncate_records
from nf_model import Fit, universe_queries
from nf_predict import Predictor, predict_pick
from nf_spec import Layout

PROOF: dict[str, Any] = {}
SATURDAY = 5


@pytest.fixture(scope="module", autouse=True)
def _dump_proof_context() -> Any:
    yield
    target = os.environ.get("NF_PROOF_OUT")
    if target:
        Path(target).parent.mkdir(parents=True, exist_ok=True)
        Path(target).write_text(
            json.dumps({"label": os.environ.get("NF_PROOF_LABEL"), **PROOF}, sort_keys=True, indent=1),
            encoding="utf-8",
            newline="\n",
        )


# ================================================================================================ spec gate (data-free)
def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        [
            "git",
            "-c",
            "user.email=t@example.invalid",
            "-c",
            "user.name=t",
            "-c",
            "core.autocrlf=false",
            "-c",
            "commit.gpgsign=false",
            *args,
        ],
        cwd=repo,
        check=True,
        capture_output=True,
    )


def _commit_all(repo: Path, msg: str = "c") -> None:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", msg)


def _write_spec(layout: Layout, modules: list[str], data: dict[str, Path]) -> None:
    shas = nf_spec.module_shas(layout.code_dir, modules)
    spec = {
        "code": {"modules": shas, "code_sha": nf_spec.code_sha(shas)},
        "inputs": {"data_files": {n: canonical_sha256(read_json(p)) for n, p in data.items()}},
    }
    layout.spec.write_text(json.dumps(spec, sort_keys=True, indent=1) + "\n", encoding="utf-8", newline="\n")
    layout.stamp.write_text(f"{canonical_sha256(spec)}  spec.json\n", encoding="utf-8", newline="\n")


def make_repo(tmp_path: Path, *, commit: bool = True) -> Layout:
    repo = tmp_path / "repo"
    code, data = repo / "code", repo / "data"
    code.mkdir(parents=True)
    data.mkdir()
    (code / "nf_a.py").write_text("import nf_b\nA = 1\n", encoding="utf-8", newline="\n")
    (code / "nf_b.py").write_text("B = 2\n", encoding="utf-8", newline="\n")
    (code / "nf_c.py").write_text(
        "C = 3\n", encoding="utf-8", newline="\n"
    )  # not imported by the entry: unpinned
    (data / "pin.json").write_text('{"k": 1}\n', encoding="utf-8", newline="\n")
    layout = Layout(
        repo=repo,
        code_dir=code,
        spec=code / "spec.json",
        stamp=code / "spec.sha256",
        data_files={"pin": data / "pin.json"},
        entries=("nf_a",),
        snapshot=None,
        check_fit=False,
    )
    _write_spec(layout, ["nf_a", "nf_b"], layout.data_files)
    _git(repo, "init", "-q")
    if commit:
        _commit_all(repo, "pin")
    return layout


def _failures(layout: Layout) -> str:
    rep = nf_spec.verify_spec(layout)
    return "; ".join(rep["failures"])


def test_gate_passes_on_a_committed_clean_spec(tmp_path: Path) -> None:
    layout = make_repo(tmp_path)
    rep = nf_spec.verify_spec(layout)
    assert rep["ok"] is True and rep["failures"] == []
    nf_spec.assert_gate(layout)  # does not raise


def test_gate_refuses_a_stamp_that_does_not_match_the_spec(tmp_path: Path) -> None:
    layout = make_repo(tmp_path)
    layout.stamp.write_text("0" * 64 + "  spec.json\n", encoding="utf-8", newline="\n")
    _commit_all(layout.repo, "bad stamp")
    assert "stamp" in _failures(layout)
    with pytest.raises(SealedError, match="stamp"):
        nf_spec.assert_gate(layout)


def test_gate_refuses_a_dirty_model_file(tmp_path: Path) -> None:
    layout = make_repo(tmp_path)
    (layout.code_dir / "nf_b.py").write_text(
        "B = 2\n# edited after the pin\n", encoding="utf-8", newline="\n"
    )
    msg = _failures(layout)
    assert "nf_b differs" in msg and "dirty" in msg


def test_gate_refuses_a_spec_that_is_not_committed(tmp_path: Path) -> None:
    layout = make_repo(tmp_path, commit=False)
    _git(layout.repo, "add", str(layout.code_dir / "nf_a.py"), str(layout.code_dir / "nf_b.py"))
    _git(layout.repo, "add", str(layout.data_files["pin"]))
    _git(layout.repo, "commit", "-q", "-m", "code only")
    msg = _failures(layout)
    assert "untracked" in msg and "spec.json" in msg and "nf_a" not in msg
    with pytest.raises(SealedError):
        nf_spec.assert_gate(layout)


def test_gate_refuses_a_spec_edited_after_its_commit_even_when_the_stamp_follows(tmp_path: Path) -> None:
    layout = make_repo(tmp_path)
    spec = read_json(layout.spec)
    spec["inputs"]["note"] = "edited after the commit"
    layout.spec.write_text(json.dumps(spec, sort_keys=True, indent=1) + "\n", encoding="utf-8", newline="\n")
    layout.stamp.write_text(f"{canonical_sha256(spec)}  spec.json\n", encoding="utf-8", newline="\n")
    msg = _failures(layout)  # working tree self-consistent, but HEAD holds the old spec
    assert "dirty" in msg
    _git(layout.repo, "add", str(layout.spec))  # staged but not committed: still not committed
    assert "dirty" in _failures(layout)
    _git(layout.repo, "add", str(layout.stamp))
    _git(layout.repo, "commit", "-q", "-m", "repin")
    assert nf_spec.verify_spec(layout)["ok"] is True


def test_gate_refuses_a_committed_module_the_spec_does_not_know(tmp_path: Path) -> None:
    layout = make_repo(tmp_path)
    (layout.code_dir / "nf_b.py").write_text("B = 3\n", encoding="utf-8", newline="\n")
    _commit_all(layout.repo, "module changed after the pin")  # clean and committed, but the spec is stale
    assert "nf_b differs from the spec" in _failures(layout)


def test_gate_refuses_a_new_import_outside_the_pinned_closure(tmp_path: Path) -> None:
    layout = make_repo(tmp_path)
    (layout.code_dir / "nf_a.py").write_text(
        "import nf_b\nimport nf_c\nA = 1\n", encoding="utf-8", newline="\n"
    )
    _commit_all(layout.repo, "new import")
    msg = _failures(layout)
    assert "import closure" in msg and "nf_c" in msg


def test_gate_refuses_a_changed_pinned_input_file(tmp_path: Path) -> None:
    layout = make_repo(tmp_path)
    layout.data_files["pin"].write_text('{"k": 2}\n', encoding="utf-8", newline="\n")
    _commit_all(layout.repo, "input changed")
    assert "pinned input pin differs" in _failures(layout)


def test_text_hash_and_spec_hash_survive_crlf_and_json_reformatting(tmp_path: Path) -> None:
    layout = make_repo(tmp_path)
    before = nf_spec.text_sha(layout.code_dir / "nf_b.py")
    (layout.code_dir / "nf_b.py").write_bytes(b"B = 2\r\n")  # what an autocrlf checkout does
    assert nf_spec.text_sha(layout.code_dir / "nf_b.py") == before
    spec = read_json(layout.spec)
    layout.spec.write_text(json.dumps(spec, indent=4, sort_keys=False), encoding="utf-8", newline="\r\n")
    assert nf_spec.spec_sha(layout.spec) == nf_spec.read_stamp(layout.stamp)  # canonical, not byte, sha


def test_issuer_follows_the_real_gate_and_an_unlock_token_needs_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    layout = make_repo(tmp_path)
    monkeypatch.setattr(nf_spec, "DEFAULT_LAYOUT", layout)
    token = nf_common.UnlockToken(
        "a" * 64, issuer=nf_common.issuer()
    )  # gate passes on the committed clean spec
    assert token.addendum_sha == "a" * 64
    (layout.code_dir / "nf_a.py").write_text("import nf_b\nA = 5\n", encoding="utf-8", newline="\n")  # dirty
    with pytest.raises(SealedError, match="spec gate failed"):
        nf_common.issuer()
    with pytest.raises(SealedError):
        nf_common.UnlockToken("a" * 64, issuer=object())


def test_import_closure_is_transitive_and_includes_lazy_imports(tmp_path: Path) -> None:
    code = tmp_path / "code"
    code.mkdir()
    (code / "nf_x.py").write_text("def f():\n    import nf_y\n", encoding="utf-8")
    (code / "nf_y.py").write_text("from nf_z import q\n", encoding="utf-8")
    (code / "nf_z.py").write_text("q = 1\n", encoding="utf-8")
    (code / "nf_w.py").write_text("w = 1\n", encoding="utf-8")
    assert nf_spec.import_closure(code, ("nf_x",)) == ["nf_x", "nf_y", "nf_z"]


def test_real_pinned_module_list_covers_the_import_closure_of_the_predictor() -> None:
    closure = nf_spec.import_closure(nf_spec.DEFAULT_LAYOUT.code_dir, nf_spec.ENTRY_MODULES)
    assert set(closure) >= {
        "nf_common",
        "nf_frame",
        "nf_elo",
        "nf_ratings",
        "nf_model",
        "nf_calib",
        "nf_pregame",
        "nf_predict",
        "nf_spec",
        "nf_fit",
    }
    assert "nf_compare" not in closure and "nf_report" not in closure  # task 3 files are added after the pin


# ================================================================================================ small pure helpers
def test_timestamp_audit_flags_a_row_that_admits_too_late() -> None:
    ok = {
        "event_id": "1",
        "no_call": None,
        "n_admitted": 5,
        "max_admitted_kickoff": "2025-09-06T23:00:00Z",
        "T_G": "2025-09-13T09:00:00Z",
        "et_date": "2025-09-13",
    }
    late = {**ok, "event_id": "2", "max_admitted_kickoff": "2025-09-13T07:00:00Z"}  # within 5 h of T_G
    # midnight ET of the game's own date: kickoff + 5 h == T_G passes the lag test, the ET-date rule must still refuse it
    same_day = {**ok, "event_id": "3", "max_admitted_kickoff": "2025-09-13T04:00:00Z"}
    audit = nf_predict.timestamp_audit([ok, late, same_day])
    assert audit["checked"] == 3 and audit["violations"] == 2 and audit["first_violations"] == ["2", "3"]
    assert nf_predict.timestamp_audit([{**ok, "no_call": "NO_CALL_X"}])["checked"] == 0


def test_jsonl_content_sha_survives_a_crlf_rewrite(tmp_path: Path) -> None:
    rows = [{"a": 1, "b": [1, 2]}, {"a": 2, "b": None}]
    p = tmp_path / "p.jsonl"
    p.write_text("\n".join(nf_predict.row_line(r) for r in rows) + "\n", encoding="utf-8", newline="\n")
    lf = nf_predict.jsonl_content_sha(p)
    p.write_bytes(p.read_bytes().replace(b"\n", b"\r\n"))
    assert nf_predict.jsonl_content_sha(p) == lf == canonical_sha256(rows)


def test_season_of_follows_the_espn_season_year() -> None:
    f = nf_predict.season_of
    assert f(parse_kickoff("2025-09-06T23:00:00Z")) == 2025
    assert (
        f(parse_kickoff("2026-01-05T01:00:00Z")) == 2025
    )  # a bowl in January belongs to the previous season
    assert f(parse_kickoff("2021-03-06T20:00:00Z")) == 2020  # spring FCS season labelled 2020
    assert f(parse_kickoff("2026-08-29T20:00:00Z")) == 2026


# ================================================================================================ data fixtures
@pytest.fixture(scope="module")
def records() -> list[dict[str, Any]]:
    if not nf_common.SNAPSHOT.exists():
        pytest.skip("run nf_run.py snapshot (CI has no data)")
    recs, _ = load_records()
    return recs


@pytest.fixture(scope="module")
def pinned() -> SimpleNamespace:
    """The fit the proofs run on: the committed, stamped spec when it exists, else the ablation's selected fit."""
    spec_path, stamp_path = nf_spec.DEFAULT_LAYOUT.spec, nf_spec.DEFAULT_LAYOUT.stamp
    if (
        spec_path.exists()
        and stamp_path.exists()
        and nf_spec.spec_sha(spec_path) == nf_spec.read_stamp(stamp_path)
    ):
        spec = read_json(spec_path)
        v2 = spec["variants"]["V2_fit_without_2020"]["fit"]
        out = SimpleNamespace(
            fit=Fit.from_dict(spec["fit"]),
            v2_fit=Fit.from_dict(v2),
            elo=spec["elo"]["params"],
            spec_sha=canonical_sha256(spec),
            source="spec",
        )
    else:
        abl = read_json(OUT / "ablations.json")
        fit = Fit.from_dict(abl["selected"]["fit_with_calibrators"])
        out = SimpleNamespace(
            fit=fit,
            v2_fit=fit,  # the V2 code path is exercised with the primary heads when no spec exists yet
            elo=read_json(OUT / "tracer_elo_2024.json")["chosen"],
            spec_sha=None,
            source="ablations",
        )
    PROOF["fit_source"] = out.source
    PROOF["fit_with_calibrators_sha"] = out.fit.sha()
    return out


def _predictor(frame: Frame, pinned: SimpleNamespace, **kw: Any) -> Predictor:
    return Predictor(
        frame, pinned.fit, spec_sha256=pinned.spec_sha, v2_fit=pinned.v2_fit, elo=pinned.elo, **kw
    )


@pytest.fixture(scope="module")
def full(records: list[dict[str, Any]], pinned: SimpleNamespace) -> Predictor:
    return _predictor(Frame.from_records(records), pinned)


def _saturdays(frame: Frame, season: int) -> list[str]:
    days: dict[str, int] = {}
    for g in frame.games:
        if g.season == season and g.in_universe and date.fromisoformat(g.et).weekday() == SATURDAY:
            days[g.et] = days.get(g.et, 0) + 1
    return [d for d in sorted(days) if days[d] >= 20]


def _samples(frame: Frame) -> list[tuple[str, Game]]:
    """About 18 real games: per season a week-1, a mid-season and a late-season Saturday; an FBS-FCS, a neutral-site and
    an ordinary FBS-FBS game on each (first by event id, deterministic)."""
    out: list[tuple[str, Game]] = []
    for season in (2025, 2026):
        sats = _saturdays(frame, season)
        for tag, day in (("week1", sats[0]), ("mid", sats[len(sats) // 2]), ("late", sats[-1])):
            games = sorted(
                (g for g in frame.games if g.et == day and g.in_universe and g.final),
                key=lambda g: g.event_id,
            )
            picks = {
                "fbs_fcs": next((g for g in games if g.game_class == "FBS-FCS"), None),
                "neutral": next((g for g in games if g.neutral and g.game_class == "FBS-FBS"), None),
                "fbs_fbs": next((g for g in games if not g.neutral and g.game_class == "FBS-FBS"), None),
            }
            out.extend((f"{season}:{tag}:{k}", g) for k, g in picks.items() if g is not None)
    return out


@pytest.fixture(scope="module")
def samples(full: Predictor) -> list[tuple[str, Game]]:
    s = _samples(full.frame)
    PROOF["n_sampled_games"] = len(s)
    assert len(s) >= 14 and {lab.split(":")[0] for lab, _ in s} == {"2025", "2026"}
    return s


class _Truncated:
    """Truncated frames and predictors keyed by (ET cut, decision time), each rebuilt from raw records."""

    def __init__(self, records: list[dict[str, Any]], pinned: SimpleNamespace) -> None:
        self.records, self.pinned = records, pinned
        self.cache: dict[tuple[str, str | None], Predictor] = {}

    def at(self, et_cut: str, t: Any = None, **kw: Any) -> Predictor:
        key = (et_cut, None if t is None else iso_utc(t))
        if key not in self.cache or kw:
            frame = Frame.from_records(truncate_records(self.records, et_cut, t))
            pr = _predictor(frame, self.pinned, **kw)
            if kw:
                return pr
            self.cache[key] = pr
        return self.cache[key]


@pytest.fixture(scope="module")
def trunc(records: list[dict[str, Any]], pinned: SimpleNamespace) -> _Truncated:
    return _Truncated(records, pinned)


def _norm(row: dict[str, Any]) -> dict[str, Any]:
    return json.loads(json.dumps(row, sort_keys=True))


def _req(g: Game, market: str, created: Any, *, selection: str | None = None, **kw: Any) -> dict[str, Any]:
    sel = selection or {"spread": "home", "total": "over", "moneyline": "home"}[market]
    return {
        "pick_id": f"p-{g.event_id}-{market}",
        "event_id": g.event_id,
        "event_start_utc": iso_utc(g.kickoff),
        "home_id": g.home_id,
        "away_id": g.away_id,
        "neutral_site": g.neutral,  # stand-in for the pre-game scoreboard flag (equal to the games table everywhere)
        "neutral_source": "test_stand_in_games_table",
        "created_at_utc": iso_utc(created),
        "market": market,
        "selection": sel,
        "line": None if market == "moneyline" else {"spread": -3.5, "total": 52.5}[market],
        **kw,
    }


# ================================================================================================ truncation proofs
def test_game_form_truncation_is_exact_on_the_real_prediction_function(
    full: Predictor, trunc: _Truncated, samples: list[tuple[str, Game]]
) -> None:
    n = 0
    for label, g in samples:
        q = g.query()
        a = full.game_row(q)
        b = trunc.at(g.et).game_row(q)  # every game and pbp row with et >= et(G) deleted from the raw records
        assert a["no_call"] is None and "v2_mu_margin" in a and "elo_mu_margin" in a, label
        assert _norm(a) == _norm(b), label
        n += 1
    PROOF["game_form_truncation_games_equal"] = n


def test_pick_form_truncation_is_exact_at_the_game_decision_time(
    full: Predictor, trunc: _Truncated, samples: list[tuple[str, Game]]
) -> None:
    n = 0
    for label, g in samples:
        created = decision_time(g.et) + timedelta(hours=2)  # after T_G: the row's T is capped at T_G
        for market in ("spread", "total", "moneyline"):
            req = _req(g, market, created)
            a = predict_pick(full, req)
            b = predict_pick(trunc.at(g.et), req)
            assert a["no_call"] is None and a["T_row"] == iso_utc(decision_time(g.et)), (label, market)
            assert a["created_after_decision_day"] is True
            assert _norm(a) == _norm(b), (label, market)
            n += 1
    PROOF["pick_form_truncation_rows_equal_T_G"] = n


def test_pick_form_truncation_is_exact_for_an_earlier_decision_time(
    full: Predictor, trunc: _Truncated, samples: list[tuple[str, Game]]
) -> None:
    """T < T_G (a Wednesday pick for a Saturday game): rows not final by T are deleted too."""
    n = 0
    seen: set[str] = set()
    for label, g in samples:
        season = label.split(":")[0]
        if ":late:fbs_fbs" not in label or season in seen:
            continue
        seen.add(season)
        t = decision_time(g.et) - timedelta(days=2, hours=18)
        req = _req(g, "spread", t)
        a = predict_pick(full, req)
        b = predict_pick(trunc.at(g.et, t), req)
        at_game_time = predict_pick(full, _req(g, "spread", decision_time(g.et)))
        assert a["no_call"] is None and a["T_row"] == iso_utc(t) and a["created_after_decision_day"] is False
        assert _norm(a) == _norm(b), label
        assert a["n_admitted"] < at_game_time["n_admitted"], label  # the earlier T really admits fewer games
        n += 1
    assert n == 2
    PROOF["pick_form_truncation_rows_equal_earlier_T"] = n


def test_perturbing_the_games_own_and_later_scores_changes_nothing(
    records: list[dict[str, Any]], pinned: SimpleNamespace, full: Predictor, samples: list[tuple[str, Game]]
) -> None:
    _, g0 = next(s for s in samples if s[0] == "2026:late:fbs_fbs")
    cut = g0.et
    perturbed = []
    for r in records:
        r2 = dict(r)
        if r["k"] == "g" and et_date(parse_kickoff(r["event_start_utc"])) >= cut:
            for k in ("home_score", "away_score"):
                if isinstance(r2.get(k), int):
                    r2[k] = r2[k] + 30
        perturbed.append(r2)
    pr = _predictor(Frame.from_records(perturbed), pinned)
    for lab, g in samples:
        if g.et != cut:
            continue
        assert _norm(full.game_row(g.query())) == _norm(pr.game_row(g.query())), lab
        req = _req(g, "spread", decision_time(g.et) + timedelta(hours=1))
        assert _norm(predict_pick(full, req)) == _norm(predict_pick(pr, req)), lab
    PROOF["perturbation_checked_date"] = cut


def _leaky_same_day(h: Game, q: Any, t: Any) -> bool:
    """Date-only comparison with the lag removed (the classic same-day leak)."""
    return h.final and h.event_id != q.event_id and h.et <= q.et and h.kickoff < q.kickoff


def _leaky_lookahead(h: Game, q: Any, t: Any) -> bool:
    horizon = (date.fromisoformat(q.et) + timedelta(days=7)).isoformat()
    return h.final and h.event_id != q.event_id and h.et <= horizon


VALUE_KEYS = ("mu_margin", "mu_total", "p_home_win", "v2_mu_margin", "elo_mu_margin", "elo_p_home_win")
PICK_VALUE_KEYS = ("mu_margin", "mu_total", "p_win", "p_nopush")


def test_mutation_proof_a_leaky_admission_is_seen_by_the_proof_on_the_real_function(
    full: Predictor, trunc: _Truncated, samples: list[tuple[str, Game]]
) -> None:
    """Same comparison with a leaky admission swapped into the real prediction function: values must move."""
    games = [(lab, g) for lab, g in samples if lab.startswith(("2025:late", "2026:late"))]
    for name, leaky in (("same_day", _leaky_same_day), ("lookahead", _leaky_lookahead)):
        moved_game = moved_pick = moved_control = 0
        for lab, g in games:
            t_pr = trunc.at(g.et)
            q = g.query()
            kw = {"fe": full.fe, "admit": leaky}
            leak_full = Predictor(
                full.frame, full.fit, spec_sha256=None, v2_fit=full.model_v2.fit, elo=_elo(full), **kw
            )
            leak_trunc = Predictor(
                t_pr.frame,
                t_pr.fit,
                spec_sha256=None,
                v2_fit=t_pr.model_v2.fit,
                elo=_elo(t_pr),
                fe=t_pr.fe,
                admit=leaky,
            )
            a, b = leak_full.game_row(q), leak_trunc.game_row(q)
            moved_game += any(a[k] != b[k] for k in VALUE_KEYS if k in a and k in b)
            req = _req(g, "spread", decision_time(g.et) + timedelta(hours=1))
            pa, pb = predict_pick(leak_full, req), predict_pick(leak_trunc, req)
            moved_pick += any(pa[k] != pb[k] for k in PICK_VALUE_KEYS if k in pa and k in pb)
            ca, cb = full.game_row(q), t_pr.game_row(q)  # control: the real admission moves nothing
            moved_control += any(ca[k] != cb[k] for k in VALUE_KEYS)
        assert moved_game >= 1, name
        assert moved_pick >= 1, name
        assert moved_control == 0, name
        PROOF[f"mutation_{name}_games_moved_game_form"] = moved_game
        PROOF[f"mutation_{name}_games_moved_pick_form"] = moved_pick
        PROOF[f"mutation_{name}_control_moved"] = moved_control
        PROOF[f"mutation_{name}_games_tried"] = len(games)


def _elo(pr: Predictor) -> dict[str, float]:
    assert pr.elo is not None and pr.elo_scale is not None
    return {
        "k": pr.elo.k,
        "home_elo_points": pr.elo.home,
        "regress_toward_class_mean": pr.elo.regress,
        "scale_points_per_elo": pr.elo_scale,
    }


# ================================================================================================ parity and fail-closed
def test_pick_form_at_the_decision_time_equals_the_game_form(
    full: Predictor, samples: list[tuple[str, Game]]
) -> None:
    n = 0
    for label, g in samples:
        row = full.game_row(g.query())
        if row["game_class_pregame"] != row["game_class"]:
            continue  # the frame label and the admitted-history class disagree (about 0.1% of games): not comparable
        pick = predict_pick(full, _req(g, "moneyline", decision_time(g.et)))
        assert pick["no_call"] is None and pick["T_row"] == row["T_G"], label
        for k in (
            "mu_margin",
            "mu_total",
            "min_gp",
            "n_admitted",
            "max_admitted_kickoff",
            "scale_margin",
            "scale_total",
        ):
            assert pick[k] == row[k], (label, k)
        assert pick["p_win"] == row["p_home_win"] and pick["p_push"] == 0.0, label
        n += 1
    assert n >= 12
    PROOF["pick_vs_game_parity_games"] = n


def test_pick_probabilities_are_raw_primary_and_complementary(
    full: Predictor, samples: list[tuple[str, Game]]
) -> None:
    _, g = next(s for s in samples if s[0] == "2026:late:fbs_fbs")
    t = decision_time(g.et)
    ml_h = predict_pick(full, _req(g, "moneyline", t, selection="home"))
    ml_a = predict_pick(full, _req(g, "moneyline", t, selection="away"))
    assert ml_h["p_win"] + ml_a["p_win"] == pytest.approx(1.0, abs=1e-12)
    sp_h = predict_pick(full, {**_req(g, "spread", t, selection="home"), "line": -3.0})
    sp_a = predict_pick(full, {**_req(g, "spread", t, selection="away"), "line": 3.0})
    assert sp_h["p_nopush"] + sp_a["p_nopush"] == pytest.approx(1.0, abs=1e-12)
    assert (
        sp_h["p_push"] == pytest.approx(sp_a["p_push"], abs=1e-15) and sp_h["p_push"] > 0
    )  # integer line: push mass
    ov = predict_pick(full, {**_req(g, "total", t, selection="over"), "line": 51.0})
    un = predict_pick(full, {**_req(g, "total", t, selection="under"), "line": 51.0})
    assert (
        ov["p_nopush"] + un["p_nopush"] == pytest.approx(1.0, abs=1e-12) and ov["p_push"] == un["p_push"] > 0
    )
    assert ov["p_win"] + un["p_win"] + ov["p_push"] == pytest.approx(1.0, abs=1e-12)
    # calibrated values exist only under the labelled suffix; the unsuffixed fields are the raw probabilities
    assert "p_nopush_cal_close_anchored" in sp_h and "cal_in_fitted_range_cal_close_anchored" in sp_h
    assert not any(k.endswith("_cal") for k in sp_h)
    row = full.game_row(g.query())
    assert row["p_home_win"] == ml_h["p_win"] and "p_home_win_cal_close_anchored" in row


def test_pick_form_fails_closed_with_reason_codes(full: Predictor, samples: list[tuple[str, Game]]) -> None:
    _, g = next(s for s in samples if s[0] == "2026:late:fbs_fbs")
    t = decision_time(g.et)
    ok = _req(g, "spread", t)
    assert predict_pick(full, ok)["no_call"] is None
    cases = {
        "NO_CALL_NEUTRAL_UNKNOWN": {**ok, "neutral_site": None},
        "NO_CALL_NEUTRAL_UNKNOWN ": {**ok, "neutral_site": "false"},  # a string is not a flag
        "NO_CALL_UNKNOWN_TEAM_CLASS": {**ok, "home_id": "999999999"},
        "NO_CALL_NO_TEAM_ID": {**ok, "away_id": None},
        "NO_CALL_NO_TEAM_ID  ": {**ok, "away_id": ok["home_id"]},
        "NO_CALL_BAD_MARKET": {**ok, "market": "ml"},
        "NO_CALL_BAD_SELECTION": {**ok, "selection": "over"},
        "NO_CALL_BAD_LINE": {**ok, "line": float("nan")},
        "NO_CALL_BAD_LINE ": {**ok, "line": None},
        "NO_CALL_BAD_LINE  ": {**ok, "line": True},
        "NO_CALL_NO_KICKOFF": {**ok, "event_start_utc": "not a time"},
        "NO_CALL_NO_CREATED_AT": {**ok, "created_at_utc": None},
    }
    for want, req in cases.items():
        got = predict_pick(full, req)
        assert got["no_call"] == want.strip(), (want, got["no_call"])
        assert "mu_margin" not in got and "p_nopush" not in got  # no number leaks out of a NO_CALL
    # a moneyline ignores the line; a missing line is fine there
    assert predict_pick(full, {**_req(g, "moneyline", t), "line": None})["no_call"] is None
    # the frame's own label is never a fallback: a missing flag stays NO_CALL even though the frame knows the game
    assert g.event_id in full.frame.by_id
    # outcome keys in a request are refused outright
    with pytest.raises(OutcomeKeyError):
        predict_pick(full, {**ok, "result": "win"})
    with pytest.raises(OutcomeKeyError):
        predict_pick(full, {**ok, "pnl_units": 1.0})


def test_the_decision_time_of_a_pick_never_exceeds_the_games_own(
    full: Predictor, samples: list[tuple[str, Game]]
) -> None:
    _, g = next(s for s in samples if s[0] == "2026:mid:fbs_fbs")
    t_g = decision_time(g.et)
    late = predict_pick(full, _req(g, "spread", t_g + timedelta(days=3)))
    early = predict_pick(full, _req(g, "spread", t_g - timedelta(days=3)))
    assert late["T_row"] == iso_utc(t_g) and late["created_after_decision_day"] is True
    assert early["T_row"] == iso_utc(t_g - timedelta(days=3)) and early["created_after_decision_day"] is False
    assert early["n_admitted"] <= late["n_admitted"]


def test_game_rows_carry_no_outcome_key_and_one_spec_sha(full: Predictor, pinned: SimpleNamespace) -> None:
    qs = [q for q in universe_queries(full.frame, (2026,))][-6:]
    for q in qs:
        row = full.game_row(q)
        nf_common.assert_no_outcome_keys(row)
        assert row["spec_sha256"] == pinned.spec_sha and row["no_call"] is None
        assert set(row) >= {"mu_margin", "mu_total", "p_home_win", "scale_margin", "n_admitted", "T_G"}


def test_the_pinned_fit_equals_the_ablation_fit_once_a_spec_exists(pinned: SimpleNamespace) -> None:
    abl = read_json(OUT / "ablations.json")["selected"]
    assert (
        pinned.fit.sha() == abl["fit_with_calibrators_sha"]
    )  # spec and ablations agree (or the spec is not there yet)
    assert abl["calibrators"]["cover"]["kind"] == "none"  # strict D3: the cover map was rejected
    assert pinned.fit.calib["cover"].kind == "none"


def test_games_table_neutral_flags_agree_with_the_frame_where_present(full: Predictor) -> None:
    flags = nf_predict.games_table_neutral()
    assert nf_predict.GAMES_TABLE_NEUTRAL_SOURCE == "games_jsonl_is_neutral_site"
    checked = 0
    for g in full.frame.games:
        if g.event_id in flags:
            assert flags[g.event_id] == g.neutral, g.event_id
            checked += 1
    assert checked > 10000
    missing_2026 = sum(
        1 for g in full.frame.games if g.season == 2026 and g.in_universe and g.event_id not in flags
    )
    PROOF["games_table_neutral_missing_2026_fbs_involved"] = missing_2026
    # a pick for such a game gets no flag from this source and fails closed (NO_CALL_NEUTRAL_UNKNOWN), never False
    unknown = next(
        g for g in full.frame.games if g.season == 2026 and g.in_universe and g.event_id not in flags
    )
    req = _req(unknown, "moneyline", decision_time(unknown.et))
    req["neutral_site"] = flags.get(unknown.event_id)
    assert predict_pick(full, req)["no_call"] == "NO_CALL_NEUTRAL_UNKNOWN"


# ================================================================================================ ledger-shaped input
def test_pick_form_takes_the_ledgers_timestamp_shapes_and_never_raises_on_garbage(
    full: Predictor, samples: list[tuple[str, Game]]
) -> None:
    """The ledger stores created_at_utc as ...T15:00:00.123456Z and event_start_utc as ...T15:00Z (checked read-only on
    the real ledger's timestamp columns only)."""
    _, g = next(s for s in samples if s[0] == "2026:late:fbs_fbs")
    t = decision_time(g.et) - timedelta(days=1)
    ref = predict_pick(full, _req(g, "spread", t))
    assert ref["no_call"] is None
    ledger_like = {
        **_req(g, "spread", t),
        "created_at_utc": iso_utc(t)[:-1] + ".123456Z",
        "event_start_utc": iso_utc(g.kickoff)[:16] + "Z",
    }
    got = predict_pick(full, ledger_like)
    assert (
        got["no_call"] is None
        and got["p_nopush"] == ref["p_nopush"]
        and got["kickoff_utc"] == ref["kickoff_utc"]
    )
    base = _req(g, "spread", t)
    for key, bad, reason in (
        ("created_at_utc", "2026-11-20T15:00:00", "NO_CALL_NO_CREATED_AT"),  # naive: refused, not assumed UTC
        ("created_at_utc", "2026-11-20 15:00:00", "NO_CALL_NO_CREATED_AT"),
        ("event_start_utc", "2026-11-28T00:30", "NO_CALL_NO_KICKOFF"),
        ("event_id", None, "NO_CALL_NO_EVENT_ID"),
        ("event_id", "  ", "NO_CALL_NO_EVENT_ID"),
        ("line", "-3.5", "NO_CALL_BAD_LINE"),
        ("neutral_site", 0, "NO_CALL_NEUTRAL_UNKNOWN"),
    ):
        assert predict_pick(full, {**base, key: bad})["no_call"] == reason, (key, bad)
    missing = dict(base)
    del missing["event_id"]
    assert predict_pick(full, missing)["no_call"] == "NO_CALL_NO_EVENT_ID"
    as_ints = {**base, "event_id": int(g.event_id), "home_id": int(g.home_id), "away_id": int(g.away_id)}
    assert predict_pick(full, as_ints)["p_nopush"] == ref["p_nopush"]
    garbage = (None, "", " ", 0, -1, 1.5, float("nan"), True, [], {}, "x", "2026")
    for key in (
        "event_id",
        "event_start_utc",
        "home_id",
        "away_id",
        "neutral_site",
        "created_at_utc",
        "market",
        "selection",
        "line",
        "season",
        "week",
        "postseason",
    ):
        for bad in garbage:
            out = predict_pick(full, {**base, key: bad})  # never an exception, always a dict
            assert isinstance(out, dict) and ("no_call" in out)


# ================================================================================================ gate: recorded-only inputs
def _repin(layout: Layout, **inputs: Any) -> None:
    spec = read_json(layout.spec)
    spec["inputs"].update(inputs)
    layout.spec.write_text(json.dumps(spec, sort_keys=True, indent=1) + "\n", encoding="utf-8", newline="\n")
    layout.stamp.write_text(f"{canonical_sha256(spec)}  spec.json\n", encoding="utf-8", newline="\n")
    _commit_all(layout.repo, "repin")


def test_gate_rechecks_the_espn_lines_file(tmp_path: Path) -> None:
    import dataclasses

    layout = make_repo(tmp_path)
    lines = tmp_path / "repo" / "espn_lines.jsonl"
    lines.write_text('{"a": 1}\n', encoding="utf-8", newline="\n")
    layout = dataclasses.replace(layout, espn_lines=lines)
    _repin(layout, espn_lines_sha256=nf_common.file_sha256(lines))
    assert nf_spec.verify_spec(layout)["ok"] is True
    lines.write_text('{"a": 2}\n', encoding="utf-8", newline="\n")
    assert "ESPN lines file differs" in _failures(layout)


def test_gate_rechecks_the_modules_at_the_ablation_run_commit(tmp_path: Path) -> None:
    layout = make_repo(tmp_path)
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=layout.repo, capture_output=True, text=True, check=True
    ).stdout.strip()
    run_sha = nf_spec.historical_code_sha(layout, head, ["nf_a", "nf_b"])
    _repin(
        layout,
        ablation_run_commit=head,
        ablation_run_code_sha_modules=["nf_a", "nf_b"],
        ablation_run_code_sha=run_sha,
    )
    assert nf_spec.verify_spec(layout)["ok"] is True
    # the model code moves on after the ablation run: the historical check still passes, the module check needs a re-pin
    (layout.code_dir / "nf_b.py").write_text("B = 9\n", encoding="utf-8", newline="\n")
    _commit_all(layout.repo, "later change")
    assert "nf_b differs" in _failures(layout) and "ablation-run" not in _failures(layout)
    _write_spec(layout, ["nf_a", "nf_b"], layout.data_files)
    _repin(
        layout,
        ablation_run_commit=head,
        ablation_run_code_sha_modules=["nf_a", "nf_b"],
        ablation_run_code_sha=run_sha,
    )
    assert nf_spec.verify_spec(layout)["ok"] is True
    _repin(layout, ablation_run_code_sha="0" * 64)  # a recorded sha that the commit's modules do not produce
    assert "ablation-run code sha" in _failures(layout)
