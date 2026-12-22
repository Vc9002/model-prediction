"""Grade one saved nba-pure-v1 slate: first the lines, then the results. Research only.

``python grade_slate.py lines --date 2026-12-21``
``python grade_slate.py grade --date 2026-12-21``

Both commands check the saved forecast against its ``SHA256SUMS`` before anything else is read, and
neither writes into the forecast folder or imports the model: a line or a score cannot reach a forecast.

Line: per game and market, the newest main line in the NBA forward log
(``<runtime>/research/nba_v10_forward/pm_mids/<ET date>.jsonl``, Polymarket) observed at or before tip
minus 60 minutes. None there means missing; a later one is never used. "Main" is
``nba_v10_forward.balanced``, the rung whose mid is closest to 50c.

Pick: the side with the larger chance, which is the side above 50% once a push is set aside. The chance
shown is the plain one; where a push is possible the push chance and the chance with pushes left out are
shown beside it. An exact tie is no pick.

Final scores: ``inputs.load_games``. The last games of a date reach those files with the next
``ModelPrediction-Daily`` run (00:30, then hourly 07:02-23:02 ET); until then they read "not final".
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import sys
from collections.abc import Callable, Iterable, Mapping
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
if __package__ in (None, ""):
    sys.path.insert(0, str(REPO))

_logger = logging.getLogger(__name__)

OUTPUTS = REPO / "outputs" / "nba" / "pure_prob_v1"
FORECAST_FILES = ("forecasts.csv", "distribution.npz", "manifest.json")
SUMS = "SHA256SUMS"
LEAD = timedelta(minutes=60)
SETTLE = timedelta(minutes=10)  # the log stamps a quote, then appends it after the whole poll
MARKETS = ("moneyline", "spread", "total")
TOLERANCE = 1e-6

# (ET date) -> records of the line log / event_id -> (home points, away points) of finished games
MidsLoader = Callable[[str], Iterable[Mapping[str, Any]]]
ScoresLoader = Callable[[str], Mapping[str, tuple[int, int]]]


# ------------------------------------------------------------------ the saved forecast


def forecast_folder(date_et: str, root: Path = OUTPUTS) -> Path:
    return root / f"slate_{date_et}"


def grade_folder(date_et: str, root: Path = OUTPUTS) -> Path:
    return root / f"grade_{date_et}"


def verify(folder: Path) -> dict[str, str]:
    """SHA-256 of each forecast file, or SystemExit if any is absent, unlisted or changed."""
    sums = folder / SUMS
    if not sums.is_file():
        raise SystemExit(f"no saved forecast: {sums} does not exist")
    recorded: dict[str, str] = {}
    for line in sums.read_text(encoding="utf-8").splitlines():
        parts = line.split(maxsplit=1)
        if len(parts) == 2:
            recorded[parts[1].strip().lstrip("*")] = parts[0].lower()
    for name in FORECAST_FILES:
        path = folder / name
        if name not in recorded:
            raise SystemExit(f"{name} has no recorded SHA-256 in {sums}")
        if not path.is_file():
            raise SystemExit(f"saved forecast file is missing: {path}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != recorded[name]:
            raise SystemExit(f"{path} does not match its recorded SHA-256: refusing to go on")
    return {name: recorded[name] for name in FORECAST_FILES}


def load_forecast(folder: Path, date_et: str) -> tuple[pd.DataFrame, dict[str, tuple[np.ndarray, ...]]]:
    """The games of the slate, and per event_id its (margins, P(margin), totals, P(total))."""
    games = pd.read_csv(folder / "forecasts.csv", dtype={"event_id": str, "home_id": str, "away_id": str})
    if games["event_id"].duplicated().any():
        raise SystemExit("forecasts.csv lists a game twice")
    if set(games["date_et"].astype(str)) != {date_et}:
        raise SystemExit(f"forecasts.csv is not the {date_et} slate")
    with np.load(folder / "distribution.npz", allow_pickle=False) as data:
        ids = [str(e) for e in data["event_id"]]
        margins, totals, joint = data["margins"], data["totals"], data["joint"]
    if len(set(ids)) != len(ids) or set(ids) != set(games["event_id"]):
        raise SystemExit("forecasts.csv and distribution.npz do not hold the same games")
    if joint.shape != (len(ids), len(margins), len(totals)):
        raise SystemExit(f"distribution.npz has the wrong shape: {joint.shape}")
    out = {}
    for i, event_id in enumerate(ids):
        if not math.isclose(float(joint[i].sum()), 1.0, abs_tol=TOLERANCE):
            raise SystemExit(f"the distribution of game {event_id} does not sum to 1")
        out[event_id] = (margins, joint[i].sum(axis=1), totals, joint[i].sum(axis=0))
    for row in games.itertuples():
        margins, pm, _, _ = out[row.event_id]
        if not abs(float(pm[margins > 0].sum()) - row.p_home) <= TOLERANCE:
            raise SystemExit(f"p_home of game {row.event_id} disagrees with its distribution")
    return games, out


# ------------------------------------------------------------------ lines


def logged_mids(date_et: str) -> list[dict[str, Any]]:
    """The forward log's records for one ET game date (read only)."""
    from model_prediction.nba_v10_forward import mids_path
    from scripts.nba_research.pure_prob_v1 import inputs

    path = mids_path(inputs.RUNTIME / "research" / "nba_v10_forward", date_et)
    if not path.is_file():
        raise SystemExit(f"no line log: {path}")
    return list(inputs._jsonl(path))


def select_lines(event_id: str, tip: pd.Timestamp, records: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """The newest main spread and total observed by the earlier known start minus 60 minutes."""
    from model_prediction.nba_v10_forward import balanced

    mine = [r for r in records if str(r.get("espn_event_id")) == event_id]
    # one cutoff for all of them: a start moved earlier also rules out quotes logged before the move
    starts = [pd.Timestamp(r["event_start_utc"]) for r in mine if r.get("event_start_utc")]
    cutoff = min([tip, *starts]) - LEAD
    best: dict[str, tuple[pd.Timestamp, Mapping[str, Any]]] = {}
    for record in mine:  # the log is in write order, not time order: scan all of it
        observed = pd.Timestamp(record["observed_at_utc"])
        if observed > cutoff:
            continue
        for market in ("spread", "total"):
            quote = balanced(record.get("markets") or [], market)
            if quote is None or quote.get("contract_line") is None:
                continue
            if market not in best or observed > best[market][0]:
                best[market] = (observed, quote)
    out: dict[str, Any] = {"spread": None, "total": None}
    for market, (observed, quote) in best.items():
        contract = float(quote["contract_line"])
        # contract_line is in home-margin form (home covers when margin > C); a home spread is -C.
        out[market] = {
            "line": -contract if market == "spread" else contract,
            "mid": quote.get("p_high"),
            "observed_at_utc": observed.isoformat(),
            "minutes_before_cutoff": round((cutoff - observed).total_seconds() / 60, 1),
        }
    return out


def lines(
    date_et: str, *, root: Path = OUTPUTS, mids: MidsLoader = logged_mids, now: datetime | None = None
) -> Path:
    folder = forecast_folder(date_et, root)
    hashes = verify(folder)
    games, _ = load_forecast(folder, date_et)
    tips = {row.event_id: pd.Timestamp(row.tip_utc) for row in games.itertuples()}
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    if now < max(tips.values()) - LEAD + SETTLE:
        raise SystemExit(
            "too early: wait until 10 minutes after the last tip minus 60, or its line can still change"
        )
    records = list(mids(date_et))
    names = {str(r.get("espn_event_id")): (r.get("home_team"), r.get("away_team")) for r in records}
    payload = {
        "date_et": date_et,
        "forecast_sha256": hashes,
        "teams": {e: names[e] for e in tips if e in names},  # names only; the forecast holds ids
        "games": {event_id: select_lines(event_id, tip, records) for event_id, tip in tips.items()},
    }
    out = grade_folder(date_et, root) / "lines.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    for event_id, found in payload["games"].items():
        for market, quote in found.items():
            if quote is None:
                _logger.warning("game %s: %s line missing", event_id, market)
    return out


# ------------------------------------------------------------------ grade


def final_scores(date_et: str) -> dict[str, tuple[int, int]]:
    """Completed games of the date, from the same store the model's history reads."""
    from scripts.nba_research.pure_prob_v1 import inputs

    return {g.event_id: (g.home_score, g.away_score) for g in inputs.load_games(date_et) if g.date == date_et}


def choose(p_yes: float, push: float) -> tuple[bool | None, float]:
    """(take the yes side, its chance); (None, nan) on an exact tie."""
    p_no = 1.0 - p_yes - push
    if abs(p_yes - p_no) <= 1e-12:
        return None, math.nan
    return (True, p_yes) if p_yes > p_no else (False, p_no)


def settle(take_yes: bool, value: float, line: float) -> str:
    """Result of a pick on ``value > line`` (yes) against ``value < line`` (no)."""
    if value == line:
        return "push"
    return "right" if (value > line) == take_yes else "wrong"


def grade_game(
    row: Any,
    dist: tuple[np.ndarray, ...],
    found: Mapping[str, Any],
    score: tuple[int, int] | None,
    teams: tuple[str | None, str | None] | list[str | None] = (None, None),
) -> dict[str, Any]:
    margins, pm, totals, pt = dist
    home, away = str(teams[0] or row.home_id), str(teams[1] or row.away_id)
    # A level score (0-0 in some feeds) is a game that is not final, never a result.
    final = score is not None and score[0] != score[1]
    margin = score[0] - score[1] if final else math.nan
    total = score[0] + score[1] if final else math.nan
    flag = getattr(row, "input_flag", "")
    out: dict[str, Any] = {
        "event_id": row.event_id,
        "game": f"{away} at {home}",
        "input_flag": "" if pd.isna(flag) else str(flag),
        "final": f"{score[1]}-{score[0]}" if final else "not final",
    }
    for market in MARKETS:
        out |= {f"{market}_pick": "no pick", f"{market}_p": math.nan, f"{market}_result": ""}
    out |= {
        "spread_line": math.nan,
        "total_line": math.nan,
        "spread_push_p": math.nan,
        "total_push_p": math.nan,
        "spread_p_no_push": math.nan,
        "total_p_no_push": math.nan,
    }

    take, p = choose(float(pm[margins > 0].sum()), 0.0)
    if take is not None:
        out["moneyline_pick"], out["moneyline_p"] = home if take else away, p
        if final:
            out["moneyline_result"] = settle(take, margin, 0.0)
    if found.get("spread"):
        line = float(found["spread"]["line"])  # the home side's spread
        push = float(pm[margins == -line].sum())
        take, p = choose(float(pm[margins > -line].sum()), push)
        out["spread_line"], out["spread_push_p"] = line, push
        if take is not None:
            shown = line if take else -line
            out["spread_line"] = shown
            out["spread_pick"], out["spread_p"] = home if take else away, p
            out["spread_p_no_push"] = p / (1.0 - push)
            if final:
                out["spread_result"] = settle(take, margin, -line)
    if found.get("total"):
        line = float(found["total"]["line"])
        push = float(pt[totals == line].sum())
        take, p = choose(float(pt[totals > line].sum()), push)
        out["total_line"], out["total_push_p"] = line, push
        if take is not None:
            out["total_pick"], out["total_p"] = "over" if take else "under", p
            out["total_p_no_push"] = p / (1.0 - push)
            if final:
                out["total_result"] = settle(take, total, line)
    out["margin_mean"], out["total_mean"] = float(row.margin_mean), float(row.total_mean)
    # forecast minus actual
    out["margin_error"], out["total_error"] = row.margin_mean - margin, row.total_mean - total
    return out


def summarize(table: pd.DataFrame) -> list[str]:
    out = []
    for market in MARKETS:
        results = table[f"{market}_result"]
        right, wrong, push = (int((results == r).sum()) for r in ("right", "wrong", "push"))
        rate = f", {right / (right + wrong):.1%} right" if right + wrong else ""
        out.append(f"{market}: {right} right, {wrong} wrong, {push} push{rate}")
    for market in ("margin", "total"):
        error = table[f"{market}_error"].dropna()
        if len(error):
            out.append(
                f"{market} error over {len(error)} games: mean absolute {error.abs().mean():.2f}, "
                f"bias {error.mean():+.2f} points"
            )
    return out


def report_text(date_et: str, table: pd.DataFrame) -> str:
    def cell(row: Any, market: str) -> str:
        pick = getattr(row, f"{market}_pick")
        line = getattr(row, f"{market}_line", math.nan)
        p = getattr(row, f"{market}_p")
        if pick == "no pick":
            return "no pick" if market == "moneyline" or math.isfinite(line) else "line missing"
        if market == "spread":
            pick = f"{pick} {line:+g}"
        elif market == "total":
            pick = f"{pick} {line:g}"
        push = getattr(row, f"{market}_push_p", 0.0)
        note = ""
        if push > 0:
            note = f" (push {push:.1%}; {getattr(row, f'{market}_p_no_push'):.1%} without pushes)"
        result = getattr(row, f"{market}_result")
        return f"{pick}: {p:.1%}{note}" + (f", {result}" if result else "")

    out = [
        f"# nba-pure-v1 grade, {date_et} ET",
        "",
        "Lines: Polymarket main line, last one at or before tip minus 60 minutes. Final is away-home.",
        "Errors are forecast minus actual, margin as home minus away.",
        "",
        "| Game | Moneyline | Spread | Total | Final | Margin error | Total error | Input flag |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in table.itertuples():
        errors = [f"{e:+.1f}" if math.isfinite(e) else "" for e in (row.margin_error, row.total_error)]
        cells = [row.game, *(cell(row, m) for m in MARKETS), row.final, *errors, row.input_flag]
        out.append("| " + " | ".join(str(c).replace("|", "/") for c in cells) + " |")
    out += ["", "## All games", "", *(f"- {line}" for line in summarize(table))]
    clean = table[table["input_flag"] == ""]
    if len(clean) < len(table):
        out += ["", "## Games without an input flag", "", *(f"- {line}" for line in summarize(clean))]
    return "\n".join(out) + "\n"


def grade(date_et: str, *, root: Path = OUTPUTS, scores: ScoresLoader = final_scores) -> Path:
    folder = forecast_folder(date_et, root)
    hashes = verify(folder)
    games, distributions = load_forecast(folder, date_et)
    out = grade_folder(date_et, root)
    saved = out / "lines.json"
    if not saved.is_file():
        raise SystemExit(f"run `lines` first: {saved} does not exist")
    payload = json.loads(saved.read_text(encoding="utf-8"))
    if payload.get("forecast_sha256") != hashes or payload.get("date_et") != date_et:
        raise SystemExit("lines.json was made for a different saved forecast: run `lines` again")
    if set(payload["games"]) != set(games["event_id"]):
        raise SystemExit("lines.json and forecasts.csv do not hold the same games")
    finals = scores(date_et)
    table = pd.DataFrame(
        [
            grade_game(
                row,
                distributions[row.event_id],
                payload["games"][row.event_id],
                finals.get(row.event_id),
                payload["teams"].get(row.event_id, (None, None)),
            )
            for row in games.itertuples()
        ]
    )
    table.to_csv(out / "grade.csv", index=False, lineterminator="\n")
    text = report_text(date_et, table)
    (out / "grade.md").write_text(text, encoding="utf-8")
    print(text)
    return out / "grade.md"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("lines", "grade"))
    parser.add_argument("--date", required=True, help="ET date, YYYY-MM-DD")
    args = parser.parse_args()
    _logger.info("wrote %s", {"lines": lines, "grade": grade}[args.command](args.date))


if __name__ == "__main__":
    main()
