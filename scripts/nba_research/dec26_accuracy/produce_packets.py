"""Build the replay train/validation/holdout packets for study.py. See README.md, "Replay packets".

These rows are a walk-forward replay: base forecasts are recomputed after the fact from
point-in-time features and fits that end before 2025-11-03. They are not contemporaneous captures.
No accuracy figure is computed or printed here, because the holdout read is one-time.

    python scripts/nba_research/dec26_accuracy/produce_packets.py --model winner \
        --out-dir <dir> --snapshot-root <runtime root>/odds/nba
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
import sys
from collections import Counter, defaultdict
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
ET = ZoneInfo("America/New_York")
# The sealed NBA injury-side test (docs/research/sealed_tests.md, A2) owns every tip from here on.
SEAL = datetime(2026, 12, 4, tzinfo=UTC)
LAST_DATE = date(2026, 12, 2)
SEASON_START = date(2026, 10, 1)
BASE_FIT_END = date(2025, 11, 3)

V13_ARTIFACT = ROOT / "config/models/nba-ml-v13.json"
V13_CACHE = ROOT / "outputs/nba/ml_v13/dataset_cache.pkl"
V14_CACHE = ROOT / "outputs/nba/total_v14/dataset_cache.json"
V14_MANIFEST = Path(__file__).resolve().parent / "base_v14_hgbr.json"
BOOK_WINDOW = timedelta(minutes=15)
MAX_AGE = timedelta(hours=6)
MAX_WIDTH = 0.10  # a 5/95 quote on a far rung has a 50% midpoint and would pass for the main line


def utc(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    if parsed.utcoffset() is None:
        raise ValueError(f"Timestamp requires an offset: {value}")
    return parsed.astimezone(UTC)


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def et_day(row: dict) -> date:
    return utc(row["tip"]).astimezone(ET).date()


def final_known(tip: datetime) -> str:
    """An archived final counts as known from noon ET on the day after the game's ET date."""
    next_day = tip.astimezone(ET).date() + timedelta(days=1)
    return datetime.combine(next_day, time(12), ET).astimezone(UTC).isoformat()


def side_of(team: object, home: str, away: str) -> str | None:
    """'home' / 'away' when ``team`` names exactly one side (full name or nickname)."""
    name = str(team or "").lower().strip()
    if not name:
        return None
    hits = [
        side for side, full in (("home", home.lower()), ("away", away.lower()))
        if full == name or full.endswith(" " + name)
    ]
    return hits[0] if len(hits) == 1 else None


def main_spread(records: list[dict], game: dict) -> dict | None:
    """The main home-margin spread at T-60: the rung priced nearest 50% in the newest pregame book.

    One quote per game, since study.line() declines conflicting values at equal recency. A book is
    the latest record per market within BOOK_WINDOW of the newest record at or before the cutoff.
    """
    decision = utc(game["tip"]) - timedelta(hours=1)
    latest: dict[str, tuple[datetime, float, dict]] = {}
    for rec in records:
        if rec.get("market_type") != "spread" or rec.get("timestamp_valid") is False:
            continue
        if rec.get("market_state") not in (None, "MARKET_STATE_OPEN"):
            continue
        side = side_of(rec.get("team"), game["home"], game["away"])
        long = rec.get("long") or {}
        line, mid, bid, ask = rec.get("line"), long.get("midpoint"), long.get("bid"), long.get("ask")
        if side is None or None in (line, mid, bid, ask) or round(float(ask) - float(bid), 6) > MAX_WIDTH:
            continue
        observed = utc(rec["observed_at_utc"])
        if not decision - MAX_AGE <= observed <= decision or utc(rec["event_start_utc"]).astimezone(ET).date() != et_day(game):
            continue
        # ``line`` is the long team's handicap; away +L and home -L both mean "home by L".
        home_margin = float(line) if side == "away" else -float(line)
        key = str(rec["market_slug"])
        if key not in latest or observed > latest[key][0]:
            latest[key] = (observed, round(abs(float(mid) - 0.5), 6), {"line": home_margin, "market_slug": key})
    if not latest:
        return None
    newest = max(item[0] for item in latest.values())
    book = [item for item in latest.values() if newest - item[0] <= BOOK_WINDOW]
    observed, _, quote = min(book, key=lambda item: (item[1], abs(item[2]["line"]), item[2]["market_slug"]))
    stamp = observed.isoformat()
    return quote | {"tip": game["tip"], "home": game["home"], "away": game["away"],
                    "published": stamp, "observed": stamp, "source": "polymarket_us_capture"}


def packet_row(game: dict, model: str, forecast: dict) -> dict:
    tip = utc(game["tip"])
    if et_day(game) < BASE_FIT_END:
        raise ValueError(f"{game['id']}: the base fit is not earlier than this game")
    issued = (tip - timedelta(hours=1)).isoformat()
    margin = game["home_score"] - game["away_score"]
    final = {"observed": final_known(tip)}
    if model == "winner":
        final["margin"] = margin
    else:
        final["total"] = game["home_score"] + game["away_score"]
    return {"id": game["id"], "tip": game["tip"], "home": game["home"], "away": game["away"],
            "provenance": "walk_forward_replay",
            model: forecast | {"published": issued, "observed": issued, "replay": True},
            "final": final}


def split_winner(rows: list[dict]) -> dict[str, list[dict]]:
    """60/20/20 by count, each boundary moved to the nearest whole ET date."""
    counts = sorted(Counter(map(et_day, rows)).items())
    cumulative = np.cumsum([n for _, n in counts])
    cuts = [int(np.argmin(abs(cumulative - share * len(rows)))) for share in (0.6, 0.8)]
    first_val, first_holdout = (counts[i + 1][0] for i in cuts)
    out: dict[str, list[dict]] = {"train": [], "validation": [], "holdout": []}
    for row in rows:
        d = et_day(row)
        out["train" if d < first_val else "validation" if d < first_holdout else "holdout"].append(row)
    return out


def split_total(rows: list[dict], warmup: int = 20, lookback: int = 14) -> dict[str, list[dict]]:
    """Validation starts once the new season has ``warmup`` finals behind it.

    study.fit needs every validation game to have 20 prior misses, which no opening-week game has.
    So opening week stays in train, the rest of the season splits in half by date into validation
    and holdout, and train is filled with the newest whole dates of the previous season up to 60%.
    """
    season = [row for row in rows if et_day(row) >= SEASON_START]
    counts = sorted(Counter(map(et_day, season)).items())
    start = next(
        d for d, _ in counts
        if sum(n for prior, n in counts if d - timedelta(days=lookback) <= prior < d - timedelta(days=1))
        >= warmup
    )
    later = [row for row in season if et_day(row) >= start]
    half = split_date(later, 0.5)
    validation = [row for row in later if et_day(row) < half]
    holdout = [row for row in later if et_day(row) >= half]
    target = round(1.5 * len(later))
    before = sorted(row for row in {et_day(r) for r in rows} if row < start)
    per_day = Counter(map(et_day, rows))
    kept, size = set(), 0
    for d in reversed(before):
        if size and abs(size + per_day[d] - target) >= abs(size - target):
            break
        kept.add(d)
        size += per_day[d]
    return {"train": [row for row in rows if et_day(row) in kept],
            "validation": validation, "holdout": holdout}


def split_date(rows: list[dict], share: float) -> date:
    counts = sorted(Counter(map(et_day, rows)).items())
    cumulative = np.cumsum([n for _, n in counts])
    return counts[int(np.argmin(abs(cumulative - share * len(rows)))) + 1][0]


def load_games() -> dict[str, dict]:
    """Completed games before the seal, with v13 inputs. Sealed tips are dropped at load."""
    with V13_CACHE.open("rb") as handle:
        cached = pickle.load(handle)["rows"]
    games = {}
    for r in cached:
        tip = utc(str(r["start_utc"]))
        if tip >= SEAL or not BASE_FIT_END <= tip.astimezone(ET).date() <= LAST_DATE:
            continue
        games[str(r["event_id"])] = {
            "id": str(r["event_id"]), "tip": tip.isoformat(), "home": r["home_team"], "away": r["away_team"],
            "home_score": int(r["home_score"]), "away_score": int(r["away_score"]), "pure": r["pure"],
        }
    return games


def winner_rows(snapshot_root: Path) -> tuple[list[dict], dict]:
    artifact = json.loads(V13_ARTIFACT.read_bytes())
    features, params = artifact["features"], artifact["parameters"]
    mean, scale, coef = (np.asarray(params[k], float) for k in ("scaler_mean", "scaler_scale", "coef"))
    by_day: dict[date, list[dict]] = defaultdict(list)
    snapshots = hashlib.sha256()
    for path in sorted(snapshot_root.glob("2026-*/polymarket_snapshots.jsonl")):
        if path.parent.name > SEAL.date().isoformat():
            continue
        with path.open(encoding="utf-8") as handle:
            for text in handle:
                if '"spread"' not in text:
                    continue
                rec = json.loads(text)
                if rec.get("market_type") != "spread" or not rec.get("event_start_utc"):
                    continue
                snapshots.update(text.encode())
                by_day[utc(rec["event_start_utc"]).astimezone(ET).date()].append(rec)
    rows, excluded = [], defaultdict(list)
    for game in load_games().values():
        if et_day(game) < SEASON_START:
            continue
        quote = main_spread(by_day.get(et_day(game), []), game)
        values = [game["pure"].get(name) for name in features]
        if quote is None:
            excluded["no_usable_spread_in_6h_before_cutoff"].append(game["id"])
            continue
        if any(v is None or not math.isfinite(v) for v in values):
            excluded["missing_v13_feature"].append(game["id"])
            continue
        score = params["intercept"] + float(np.dot(coef, (np.asarray(values) - mean) / scale))
        row = packet_row(game, "winner", {
            "version": "nba-ml-v13", "artifact_sha256": sha(V13_ARTIFACT),
            "point": float(game["pure"]["m_v10"]), "probability": 1 / (1 + math.exp(-score)),
        })
        rows.append(row | {"spread": [quote]})
    info = {"excluded": dict(excluded),
            "inputs": {"v13_cache_sha256": sha(V13_CACHE), "spread_records_sha256": snapshots.hexdigest()}}
    return rows, info


def v14_points(manifest: dict) -> dict[str, float]:
    """Refit the frozen v14 HGBR leg on its own train rows (< 2025-11-03) and score the later rows."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    if sha(V14_CACHE) != manifest["cache_sha256"]:
        raise ValueError("v14 dataset cache does not match base_v14_hgbr.json")
    cache = json.loads(V14_CACHE.read_bytes())
    columns = [cache["feat_names"].index(key) for key in manifest["feature_keys"]]

    def matrices(rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
        x = np.array([r["feat"] for r in rows], float)[:, columns]
        blend = sum(w * np.array([r[k] for r in rows], float) for k, w in manifest["base_weights"].items())
        return x, blend

    train = cache["tr_rows"]
    if max(r["date"] for r in train) >= BASE_FIT_END.isoformat():
        raise ValueError("v14 train rows reach the replay window")
    x, blend = matrices(train)
    model = HistGradientBoostingRegressor(**manifest["hgbr"]).fit(
        x, np.array([r["actual"] for r in train], float) - blend
    )
    later = cache["va_rows"] + cache["s27_rows"]
    x, blend = matrices(later)
    return {str(r["event_id"]): float(p) for r, p in zip(later, blend + model.predict(x), strict=True)}


def total_rows() -> tuple[list[dict], dict]:
    points = v14_points(json.loads(V14_MANIFEST.read_bytes()))
    games = load_games()
    excluded = {"v14_row_outside_window_or_unjoined": sorted(set(points) - set(games)),
                "game_without_v14_row": sorted(set(games) - set(points))}
    rows = [
        packet_row(games[key], "total",
                   {"version": "v14_hgbr", "artifact_sha256": sha(V14_MANIFEST), "point": point})
        for key, point in points.items() if key in games
    ]
    info = {"excluded": excluded,
            "inputs": {"v13_cache_sha256": sha(V13_CACHE), "v14_cache_sha256": sha(V14_CACHE)}}
    return rows, info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("winner", "total"), required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--snapshot-root", type=Path, help="runtime root's odds/nba (winner only)")
    args = parser.parse_args(argv)
    if args.model == "winner":
        if args.snapshot_root is None:
            parser.error("--snapshot-root is required for winner")
        rows, info = winner_rows(args.snapshot_root)
        splitter = split_winner
    else:
        rows, info = total_rows()
        splitter = split_total
    rows.sort(key=lambda row: (utc(row["tip"]), row["id"]))
    splits = splitter(rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    # Excluded games are listed against the split window they fall in, so coverage is reportable.
    summary = {"model": args.model, "provenance": "walk_forward_replay",
               "producer_sha256": sha(Path(__file__))} | info | {"splits": {}}
    games = load_games()
    for name, part in splits.items():
        first, last = et_day(part[0]), et_day(part[-1])
        summary.setdefault("excluded_in_split_dates", {})[name] = {
            reason: sum(first <= et_day(games[i]) <= last for i in ids if i in games)
            for reason, ids in info["excluded"].items()
        }
    for name, part in splits.items():
        path = args.out_dir / f"{args.model}-{name}.json"
        with path.open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(part, handle, indent=1, sort_keys=True, allow_nan=False)
        summary["splits"][name] = {"games": len(part), "first": et_day(part[0]).isoformat(),
                                   "last": et_day(part[-1]).isoformat(), "sha256": sha(path)}
    text = json.dumps(summary, indent=2)
    (args.out_dir / f"{args.model}-manifest.json").write_text(text + "\n", encoding="utf-8")
    sys.stdout.write(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
