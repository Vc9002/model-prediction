from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.nba_research.pure_prob_v1 import evaluate, fit, freeze_manifest
from scripts.nba_research.pure_prob_v1 import forecast_slate as fs
from scripts.nba_research.pure_prob_v1.tests.test_model import FORM_ROWS, PAST, SHAPE, SLATE, model_of

DAY = str(SLATE["date_et"].iloc[0])


def frozen(candidate: str) -> dict:
    return {"spec": model_of(candidate).spec.to_dict(), "shape": SHAPE.to_dict()}


def save(folder: Path, rows: pd.DataFrame) -> None:
    rows.to_csv(folder / "rows.csv", index=False)
    digest = hashlib.sha256((folder / "rows.csv").read_bytes()).hexdigest()
    (folder / "manifest.json").write_text(f'{{"sha256": "{digest}"}}', encoding="utf-8")


def saved_rows() -> pd.DataFrame:
    return SLATE.drop(columns=["home_score", "away_score"]).assign(
        input_age=5.0, note="", report_fetched_utc="2026-12-21T23:00:01Z"
    )


@pytest.mark.parametrize("candidate", ["C2", "C4"])
def test_files_give_back_the_forecast(candidate: str, tmp_path: Path) -> None:
    save(tmp_path, saved_rows())
    rows, notes = fs.read_slate(tmp_path, DAY, len(SLATE))
    form = FORM_ROWS if candidate == "C4" else None
    made = fs.forecast(frozen(candidate), PAST, rows, form)
    direct = model_of(candidate).update(PAST, form).forecast(SLATE, form)
    np.testing.assert_allclose(made.table["p_home"], direct.table["p_home"], rtol=1e-12)
    out = tmp_path / "out"
    fs.write(out, rows, made, notes, {"version": "x"})
    for line in (out / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ")
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest
    table = pd.read_csv(out / "forecasts.csv", dtype={"event_id": str})
    with np.load(out / "distribution.npz") as z:
        assert z["event_id"].tolist() == table["event_id"].tolist() == SLATE["event_id"].astype(str).tolist()
        margin, total = z["joint"].sum(axis=2), z["joint"].sum(axis=1)
        np.testing.assert_allclose(margin[:, z["margins"] > 0].sum(axis=1), table["p_home"], atol=1e-9)
        assert (margin[:, z["margins"] == 0] == 0).all()
        cover = margin[:, z["margins"] > 5.5].sum(axis=1)
        over = total[:, z["totals"] > 224.5].sum(axis=1)
    np.testing.assert_allclose(cover, made.distribution.p_cover(-5.5).p, atol=1e-9)
    np.testing.assert_allclose(over, made.distribution.p_over(224.5).p, atol=1e-9)
    with pytest.raises(FileExistsError):
        fs.write(out, rows, made, notes, {})


def test_a_wrong_slate_raises(tmp_path: Path) -> None:
    n = len(SLATE)
    bad = {
        "expected": saved_rows().iloc[:-1],
        "carry scores": saved_rows().assign(home_score=100, away_score=90),
        "allow-list": saved_rows().assign(close_margin=3.5),
    }
    for message, rows in bad.items():
        save(tmp_path, rows)
        with pytest.raises(ValueError, match=message):
            fs.read_slate(tmp_path, DAY, n)
    save(tmp_path, saved_rows())
    (tmp_path / "manifest.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="manifest"):
        fs.read_slate(tmp_path, DAY, n)


def test_history_and_form_must_fit_the_slate() -> None:
    with pytest.raises(ValueError, match="slate's day"):
        fs.forecast(frozen("C2"), pd.concat([PAST, SLATE]), SLATE, None)
    with pytest.raises(ValueError, match="no form row"):
        fs.forecast(frozen("C4"), PAST, SLATE, FORM_ROWS.iloc[:-1])


@pytest.mark.parametrize("fault", [None, "changed rows", "rows not listed", "committed", "changed past"])
def test_the_slate_runs_only_on_the_sealed_rows(
    fault: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder, sealed = tmp_path / "slates" / DAY, tmp_path / "frozen.json"
    folder.mkdir(parents=True)
    save(folder, saved_rows())
    (tmp_path / "comparison.json").write_text("{}", encoding="utf-8")
    facts = frozen("C2") | {"version": "x", "code_sha256": fit.code_digest()}
    facts["rows_sha256"] = fit.rows_digest(*fit.past_rows(PAST, None))
    sealed.write_text(json.dumps(facts), encoding="utf-8")
    for module, name, value in (
        (evaluate, "OUT", tmp_path),
        (fit, "OUT", tmp_path),
        (fit, "FROZEN", sealed),
        (fit, "load_rows", lambda _: PAST.assign(S_home=1.0) if fault == "changed past" else PAST),
        (fs, "SLATES", tmp_path / "slates"),
        (freeze_manifest, "required", lambda: [sealed]),
        (freeze_manifest, "_committed", lambda _: True),
    ):
        monkeypatch.setattr(module, name, value)
    sha = freeze_manifest.write([sealed] if fault == "rows not listed" else [sealed, folder / "rows.csv"])
    if fault == "changed rows":  # rebuilt, with its own manifest in step
        save(folder, saved_rows().assign(S_home=1.0))
    given = "committed" if fault == "committed" else sha
    argv = ["x", "--date", DAY, "--games", str(len(SLATE)), "--go", "--manifest-sha256", given]
    monkeypatch.setattr("sys.argv", argv)
    if fault is None:
        fs.main()
        assert json.loads((tmp_path / f"slate_{DAY}" / "manifest.json").read_text())["approval"] == {
            "route": "manifest",
            "manifest_sha256": sha,
        }
        return
    message = {
        "changed past": "past rows are not",
        "changed rows": "changed after",
        "rows not listed": "does not list",
        "committed": "git does not",
    }
    with pytest.raises(RuntimeError, match=message[fault]):
        fs.main()
    assert not list(tmp_path.glob("slate_*"))


def test_a_failed_write_names_the_game_and_leaves_no_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = SLATE.reset_index(drop=True)
    made, notes = fs.forecast(frozen("C2"), PAST, rows, None), pd.Series("", index=rows.index)
    out = tmp_path / "slate_x"
    with pytest.raises(ValueError, match="order"):
        fs.write(out, rows.iloc[::-1], made, notes, {})
    # A team never seen before and without any strength is the one case the filters cannot fill in.
    strengths = [c for c in rows if c.startswith(("S_home", "U_home"))]
    new = rows.assign(home_id=rows["home_id"].where(rows.index > 0, "999"))
    new.loc[0, strengths] = np.nan
    with pytest.raises(ValueError, match=rf": \['{rows['event_id'].iloc[0]}'\]$"):
        fs.forecast(frozen("C2"), PAST, new, None)
    with monkeypatch.context() as m:
        m.setattr(fs.np, "savez_compressed", lambda *_, **__: (_ for _ in ()).throw(OSError("disk full")))
        with pytest.raises(OSError, match="disk full"):
            fs.write(out, rows, made, notes, {})
    assert not out.exists()
    fs.write(out, rows, made, notes, {})
    assert [p.name for p in tmp_path.iterdir()] == ["slate_x"]
