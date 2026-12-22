r"""Write one slate's nba-pure-v1 forecasts, sealed with SHA-256. Reads no line and no price.

  python -m scripts.nba_research.pure_prob_v1.forecast_slate --date 2026-12-21 --games 10 --go \
      --manifest-sha256 <hash>

In: the frozen model, history through the day before, and the slate's rows as they stood 60 minutes before
tip (slate.py). Out, in outputs/nba/pure_prob_v1/slate_<date>/: forecasts.csv, distribution.npz (the joint
chance of every margin and total), manifest.json, and SHA256SUMS last. grade_slate.py attaches lines and
scores later, and only if the checksums hold. A slate is written once.

No score of the slate's day reaches a forecast. C4's form reads whole box-score files, which may already hold
that day, but writes each day's rows before it learns from them.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import hashlib
import json
import logging
import shutil
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scripts.nba_research.pure_prob_v1 import evaluate, fit, freeze_manifest, inputs
from scripts.nba_research.pure_prob_v1.model import Forecast, PureModel, Spec
from scripts.nba_research.pure_prob_v1.shape import MARGINS, TOTALS, Shape

SLATES = inputs.RUNTIME / "research" / "nba_pure_v1" / "slates"
NOTES = ("input_age", "note", "report_fetched_utc")  # slate.py's remarks, never model inputs
FILES = ("forecasts.csv", "distribution.npz", "manifest.json")
_logger = logging.getLogger(__name__)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_slate(folder: Path, date_et: str, games: int) -> tuple[pd.DataFrame, pd.Series]:
    """The saved input rows and their remarks. Raises unless they are the saved ones, all of them."""
    path = folder / "rows.csv"
    if _sha(path) not in (folder / "manifest.json").read_text(encoding="utf-8"):
        raise ValueError(f"{path} does not match its manifest")
    ids = {c: str for c in ("event_id", "home_id", "away_id", "date_et", "tip_utc", "report_published_utc")}
    rows = pd.read_csv(path, dtype=ids)
    if {"home_score", "away_score"} & set(rows.columns):
        raise ValueError("the slate rows carry scores")
    if len(rows) != games or rows["event_id"].duplicated().any() or (rows["date_et"] != date_et).any():
        raise ValueError(f"expected {games} different games on {date_et}, found {len(rows)} rows")
    note = rows["note"].fillna("").astype(str) if "note" in rows else pd.Series("", index=rows.index)
    rows = rows.drop(columns=[c for c in NOTES if c in rows]).assign(home_score=np.nan, away_score=np.nan)
    return inputs.check(rows), note


def slate_form(rows: pd.DataFrame, date_et: str) -> tuple[pd.DataFrame, pd.Series]:
    """C4's form with the slate's games added, and a remark where a team's last games have no box score."""
    from scripts.nba_research.pure_prob_v1 import shot_form

    asked = rows[["event_id", "date_et", "season", "home_id", "away_id", "neutral"]]
    form, known = shot_form.build_form(date_et, games=asked), shot_form.load_games()
    late = [
        [g for team in (r.home_id, r.away_id) for g in shot_form.stale_form(known, str(team), date_et)]
        for r in rows.itertuples()
    ]
    return form, pd.Series([f"form lacks {len(g)} earlier games" if g else "" for g in late], rows.index)


def forecast(
    frozen: dict[str, Any],
    history: pd.DataFrame,
    rows: pd.DataFrame,
    form: pd.DataFrame | None,
) -> Forecast:
    if (history["date_et"].astype(str) >= rows["date_et"].astype(str).min()).any():
        raise ValueError("the history reaches into the slate's day")
    model = PureModel(Spec.from_dict(frozen["spec"]), Shape.from_dict(frozen["shape"]))
    model.update(history, form)

    def error(some: pd.DataFrame) -> ValueError | None:
        try:
            model.forecast(some, form)
        except ValueError as e:
            return e
        return None

    try:
        return model.forecast(rows, form)
    except ValueError as e:
        # The model's own message names no game, and an unnamed one is hard to repair at tip time.
        bad = [str(rows["event_id"].iloc[i]) for i in range(len(rows)) if error(rows.iloc[[i]])]
        raise ValueError(f"{e}: {bad}") from e


def write(out: Path, rows: pd.DataFrame, made: Forecast, flags: pd.Series, facts: dict[str, Any]) -> None:
    """All files, checksums last, so a folder without SHA256SUMS is an unfinished one."""
    if out.exists():
        raise FileExistsError(f"{out}: a slate is written once")
    keep = rows[["event_id", "date_et", "tip_utc", "home_id", "away_id"]].reset_index(drop=True)
    if (keep["event_id"].astype(str) != made.table["event_id"]).any():
        raise ValueError("forecasts are not in the order of the slate")
    table = pd.concat([keep, made.table.drop(columns="event_id")], axis=1)
    joint = np.stack([made.distribution.table(i) for i in range(len(rows))])
    broken = ~np.isclose(joint.sum(axis=(1, 2)), 1.0, rtol=0, atol=1e-9)
    if broken.any():
        raise ValueError(f"no proper distribution for {keep.loc[broken, 'event_id'].tolist()}")
    # Built beside its final place and renamed, so a failure leaves nothing that blocks another run.
    final, out = out, out.with_name(f"{out.name}.part")
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    table.assign(input_flag=flags.to_numpy()).to_csv(out / FILES[0], index=False)
    ids = np.array(made.table["event_id"].tolist(), dtype=np.str_)
    np.savez_compressed(out / FILES[1], event_id=ids, margins=MARGINS, totals=TOTALS, joint=joint)
    facts = {"made_utc": datetime.now(UTC).isoformat(), "games": len(rows)} | facts
    (out / FILES[2]).write_text(json.dumps(facts, indent=1) + "\n", encoding="utf-8")
    sums = "".join(f"{_sha(out / name)}  {name}\n" for name in FILES)
    (out / "SHA256SUMS").write_text(sums, encoding="utf-8", newline="\n")
    out.rename(final)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", required=True)
    parser.add_argument("--games", type=int, required=True)
    parser.add_argument("--go", action="store_true", help="@Chief has said go")
    parser.add_argument(
        "--manifest-sha256",
        required=True,
        help="hash of FROZEN_MANIFEST.json, which must also list the slate's rows.csv",
    )
    args = parser.parse_args()
    if not args.go:
        parser.error("a slate is written once, only with --go")
    if not (evaluate.OUT / "comparison.json").exists():
        parser.error("the comparison read comes first")
    frozen = json.loads(fit.FROZEN.read_text(encoding="utf-8"))
    if frozen["code_sha256"] != fit.code_digest():
        raise RuntimeError("the code changed after the freeze")
    route = freeze_manifest.approve(args.manifest_sha256, [SLATES / args.date / "rows.csv"])
    rows, flags = read_slate(SLATES / args.date, args.date, args.games)
    history = fit.load_rows((date.fromisoformat(args.date) - timedelta(days=1)).isoformat())
    form = None
    if frozen["spec"]["form"]:
        form, late = slate_form(rows, args.date)
        flags = (flags + "; " + late).str.strip("; ")
    if fit.rows_digest(*fit.past_rows(history, form)) != frozen["rows_sha256"]:
        raise RuntimeError("the past rows are not the ones the model was frozen on")
    made = forecast(frozen, history, rows, form)
    facts = {
        "version": frozen["version"],
        "as_of": "each game 60 minutes before its tip",
        "ratings_through": str(history["date_et"].astype(str).max()),
        "frozen_sha256": _sha(fit.FROZEN),
        "rows_sha256": _sha(SLATES / args.date / "rows.csv"),
        "approval": route,
    }
    out = evaluate.OUT / f"slate_{args.date}"
    write(out, rows, made, flags, facts)
    _logger.info("%s\n%s", out, (out / "SHA256SUMS").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
