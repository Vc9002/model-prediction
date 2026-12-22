"""Break-it checks for the `nba-joint-v1` loader and price code: two independent recounts and a screen
for broken features.

The recounts repeat the 60-minute price rules in separate code on purpose, so nothing here imports the
loader's `_movement_at`, `quote_at` or `oriented`. Where the raw data holds two equally new readings the
recount keeps every candidate and reports a match that depends on the choice as `tie_only`.

The screen correlates each cached feature with result minus closing line. It decides nothing except
whether a field looks broken; it is not a feature ranking.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
import pandas as pd

from scripts.nba_research.overhaul_261221.common import heavy_slot
from scripts.nba_research.overhaul_261221.data import ESPN_LINES, OUT, PM_TABLE, load_training

FILLS = Path(
    os.environ.get(
        "NBA_OVERHAUL_FILLS",
        "C:/Users/Vince/AppData/Local/Temp/claude/3c4e37e4a6ec2934/ada9907a-ad46-4234-8854-3b4cc4961bc7"
        "/scratchpad/intl_t60/fills.jsonl",
    )
)
SCREEN_OUT = OUT / "leak_screen.json"
SEED = 20261221
BOOK_SEASONS = range(2017, 2024)
SIDES = {
    "margin": ("tr_spread_movement", "away_implied", "home_implied", 13.792),
    "total": ("tr_total_movement", "under_implied", "over_implied", 17.615),
}
TAIL = {2: math.erfc(2 / math.sqrt(2)), 3: math.erfc(3 / math.sqrt(2)), 4: math.erfc(4 / math.sqrt(2))}


@dataclass
class Recount:
    """`worst` is the largest gap in the compared number (points for lines, probability for quotes)."""

    compared: int = 0
    match: int = 0
    tie_only: int = 0
    differ: int = 0
    tied: int = 0  # comparisons where the raw data holds more than one distinct reading
    worst: float = 0.0
    examples: list[str] = field(default_factory=list)

    def add(self, label: str, gap: float, first_choice: bool, ok: bool, readings: int) -> None:
        self.compared += 1
        self.tied += readings > 1
        self.worst = max(self.worst, gap)
        if not ok:
            self.differ += 1
            if len(self.examples) < 10:
                self.examples.append(label)
        elif first_choice:
            self.match += 1
        else:
            self.tie_only += 1


def _stamp(text: str) -> float:
    return datetime.strptime(text, "%Y-%m-%dT%H:%MZ").replace(tzinfo=UTC).timestamp()


def raw_book_lines(event_ids: set[str], path: Path = ESPN_LINES) -> dict[tuple[str, str], list[tuple]]:
    """(event, market) -> every (line, p_low, centre, age_min) sharing the newest usable stamp at or before
    tip - 60 min, file order. The last one in the file is first in the returned list."""
    out: dict[tuple[str, str], list[tuple]] = {}
    with path.open(encoding="utf-8") as handle:
        for text in handle:
            record = json.loads(text)
            event_id = str(record["event_id"])
            if event_id not in event_ids:
                continue
            cutoff = datetime.fromisoformat(record["event_start_utc"]).timestamp() - 3600
            for kind, (key, low, high, sigma) in SIDES.items():
                usable = []
                for item in record.get(key) or []:
                    if not item.get("line_date_utc"):
                        continue
                    at, line = _stamp(item["line_date_utc"]), item.get("line")
                    a, b = item.get(low), item.get(high)
                    if at > cutoff or line is None or not a or not b or not (0 < a < 1 and 0 < b < 1):
                        continue
                    if abs(line) > 40 if kind == "margin" else not 120 < line < 300:
                        continue
                    usable.append((at, line, a / (a + b)))
                if not usable:
                    continue
                newest = max(u[0] for u in usable)
                out[(event_id, kind)] = [
                    (line, p, line - sigma * NormalDist().inv_cdf(p), (cutoff - newest) / 60)
                    for at, line, p in reversed(usable)
                    if at == newest
                ]
    return out


def compare_books(
    games: pd.DataFrame, raw: Mapping[tuple[str, str], list[tuple]], event_ids: list[str]
) -> Recount:
    out = Recount()
    rows = games.set_index("event_id")
    for event_id in event_ids:
        for kind in SIDES:
            loaded = rows.loc[event_id]
            columns = (f"book_{kind}_line", f"book_{kind}_p_low", f"book_{kind}", f"book_{kind}_age_min")
            got = tuple(float(loaded[c]) for c in columns)
            candidates = raw.get((event_id, kind), [])
            if not candidates and math.isnan(got[0]):
                continue
            hits = [
                i
                for i, c in enumerate(candidates)
                if all(abs(a - b) < 1e-9 for a, b in zip(c, got, strict=True))
            ]
            gap = abs(candidates[0][2] - got[2]) if candidates and not math.isnan(got[2]) else math.inf
            out.add(
                f"{event_id} {kind} loader={got} raw={candidates[:3]}",
                gap,
                0 in hits,
                bool(hits),
                len({c[:3] for c in candidates}),
            )
    return out


def read_fills(path: Path = FILLS) -> dict[str, dict[str, Any]]:
    """Last `ok` record per game, as `prices_t60.main` keeps it."""
    records: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for text in handle:
            record = json.loads(text)
            if record["status"] == "ok":
                records[str(record["event_id"])] = record
    return records


def decision_time(record: Mapping[str, Any]) -> float:
    starts = [datetime.fromisoformat(m["game_start"]) for m in record["markets"] if m.get("game_start")]
    return min(t.timestamp() for t in [datetime.fromisoformat(record["tip"]), *starts]) - 3600


def _contract(market: Mapping[str, Any], home: str, away: str) -> tuple[str, float, int, bool] | None:
    """(kind, x, outcome index of the named side, whether to take the complement)."""
    names = market["outcomes"]
    if names[0] == "Over" and market["line"] is not None:
        return "total", float(market["line"]), 0, False
    if market["line"] is None:
        hits = [i for i, n in enumerate(names) if home.endswith(n)]
        if hits:
            return "ml", 0.0, hits[0], False
        hits = [i for i, n in enumerate(names) if away.endswith(n)]
        return ("ml", 0.0, hits[0], True) if hits else None
    # The team and its sign come from the title alone, so a wrong outcome order would show up here.
    title = re.match(r"^(?:.*?: )?(.+?) \(([-+]?\d+(?:\.\d+)?)\)\s*$", market["question"])
    if title is None or title[1] not in names:
        return None
    team, signed = title[1], float(title[2])
    if home.endswith(team) == away.endswith(team):
        return None
    index = names.index(team)
    return ("spread", -signed, index, False) if home.endswith(team) else ("spread", signed, index, True)


def raw_quotes(record: Mapping[str, Any]) -> list[tuple[str, float, list[tuple[float, float, Any, int]]]]:
    """Per contract: (kind, x, candidate (p, age, other_age, fills in the last hour))."""
    # A game whose venue start is more than 12 h from the tip is left out of the table altogether.
    tip = datetime.fromisoformat(record["tip"])
    starts = [datetime.fromisoformat(m["game_start"]) for m in record["markets"] if m.get("game_start")]
    if any(abs((start - tip).total_seconds()) > 12 * 3600 for start in starts):
        return []
    decision = decision_time(record)
    out = []
    for market in record["markets"]:
        contract = _contract(market, record["home"], record["away"])
        if contract is None:
            continue
        kind, x, index, flip = contract
        sides: dict[bool, list[tuple[float, float]]] = {True: [], False: []}
        recent = 0
        for stamp, outcome, price, _, action in market["fills"]:
            if stamp > decision or not 0 < price < 1:
                continue
            recent += decision - stamp <= 3600
            first = price if outcome == 0 else 1 - price
            sides[(outcome == 0) == (action == "BUY")].append((stamp, first if index == 0 else 1 - first))
        newest = []
        for fills in sides.values():
            if fills:
                top = max(f[0] for f in fills)
                newest.append((top, [p for at, p in fills if at == top]))
        if not newest:
            continue
        newest.sort(key=lambda s: -s[0])
        ages = [(decision - s[0]) / 60 for s in newest]
        both = len(newest) == 2 and ages[1] - ages[0] <= 60
        candidates = []
        for p in newest[0][1]:
            for q in newest[1][1] if both else [p]:
                value = (p + q) / 2
                candidates.append((1 - value if flip else value, ages[0], ages[1] if both else None, recent))
        out.append((kind, x, candidates))
    return out


def read_quotes(path: Path = PM_TABLE) -> dict[str, dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return {r["event_id"]: r for r in map(json.loads, handle)}


def stored_contracts(rows: Mapping[str, Mapping[str, Any]]) -> list[tuple[str, str, int]]:
    return [
        (e, k, i)
        for e, r in sorted(rows.items())
        for k in ("ml", "spread", "total")
        for i in range(len(r[k]))
    ]


def compare_quotes(
    rows: Mapping[str, Mapping[str, Any]],
    records: Mapping[str, Mapping[str, Any]],
    picks: list[tuple[str, str, int]],
) -> Recount:
    out = Recount()
    cache: dict[str, list] = {}
    for event_id, kind, i in picks:
        x, p, age, other, n60 = rows[event_id][kind][i]
        mine = cache.setdefault(event_id, raw_quotes(records[event_id]))
        options = [(j, c) for k, y, cs in mine if k == kind and y == x for j, c in enumerate(cs)]
        hits = [
            j
            for j, c in options
            if abs(c[0] - p) <= 5.1e-5
            and abs(c[1] - age) <= 0.0501
            and (c[2] is None) == (other is None)
            and (other is None or abs(c[2] - other) <= 0.0501)
            and c[3] == n60
        ]
        gap = min((abs(c[0] - p) for _, c in options), default=math.inf)
        out.add(
            f"{event_id} {kind} x={x} stored={p},{age} raw={options[:3]}",
            gap,
            0 in hits,
            bool(hits),
            len({c[:3] for _, c in options}),
        )
    return out


def missing_contracts(
    rows: Mapping[str, Mapping[str, Any]], records: Mapping[str, Mapping[str, Any]]
) -> dict:
    """Contract counts per game and kind that the recount and the stored table disagree on."""
    extra, absent = 0, 0
    for event_id, record in records.items():
        mine = [(k, x) for k, x, _ in raw_quotes(record)]
        stored = rows.get(event_id)
        for kind in ("ml", "spread", "total"):
            a = sum(k == kind for k, _ in mine)
            b = len(stored[kind]) if stored else 0
            absent += max(a - b, 0)
            extra += max(b - a, 0)
    return {"in_fills_not_in_table": absent, "in_table_not_in_fills": extra}


def _feature_table(
    games: pd.DataFrame, inputs: Mapping[str, Mapping[str, Any]], section: str, seasons: tuple[int, ...]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    chosen = games[games["season"].isin(seasons)].reset_index(drop=True)
    rows = []
    for event_id in chosen["event_id"]:
        values = (inputs.get(event_id) or {}).get(section.split(".")[0]) or {}
        if "." in section:
            values = values.get(section.split(".")[1]) or {}
        rows.append({k: float(v) for k, v in values.items() if isinstance(v, (int, float))})
    return chosen, pd.DataFrame(rows, index=chosen.index).replace([np.inf, -np.inf], np.nan)


def correlate(x: np.ndarray, y: np.ndarray) -> tuple[int, float | None, float | None]:
    """(pairs, r, r * sqrt(n)); no r for a constant or nearly empty column."""
    both = np.isfinite(x) & np.isfinite(y)
    n = int(both.sum())
    if n < 3 or np.ptp(x[both]) == 0 or np.ptp(y[both]) == 0:
        return n, None, None
    r = float(np.corrcoef(x[both], y[both])[0, 1])
    return n, r, r * math.sqrt(n)


def screen(games: pd.DataFrame, inputs: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """`results`: feature against result minus close. `line_move`: feature against close minus the
    60-minute line, which needs no result and can see a field that already holds the close (that one has
    no correlation with result minus close, so `results` cannot)."""
    plan = (("pure", (2019, 2020, 2021)), ("deep", (2019, 2020, 2021)), ("tot_pure.feats", (2024, 2025)))
    results, moves = [], []
    for section, seasons in plan:
        chosen, table = _feature_table(games, inputs, section, seasons)
        for name in table.columns:
            x = table[name].to_numpy(float)
            for target in ("margin", "total"):
                residual = (chosen[target] - chosen[f"close_{target}"]).to_numpy(float)
                n, r, z = correlate(x, residual)
                missing = 1 - float(np.isfinite(x).mean())
                results.append(
                    {"feature": f"{section}.{name}", "target": target, "seasons": list(seasons), "n": n}
                    | {"missing_share": round(missing, 4), "r": r, "z": z}
                )
        # 2024 and 2025 have no stamped 60-minute line, so this side uses the seasons that do.
        chosen, table = _feature_table(games, inputs, section, (2019, 2020, 2021, 2022, 2023))
        for name in table.columns:
            x = table[name].to_numpy(float)
            for target in ("margin", "total"):
                move = (chosen[f"close_{target}"] - chosen[f"book_{target}"]).to_numpy(float)
                n, r, z = correlate(x, move)
                moves.append({"feature": f"{section}.{name}", "target": target, "n": n, "r": r, "z": z})

    def ranked(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return sorted(rows, key=lambda row: -abs(row["z"]) if row["z"] is not None else math.inf)

    def tails(rows: list[dict[str, Any]]) -> dict[str, Any]:
        tested = [abs(row["z"]) for row in rows if row["z"] is not None]
        return {
            "features": len({row["feature"] for row in rows}),
            "tests": len(rows),
            "with_z": len(tested),
        } | {
            f"over_{k}": {"seen": sum(z > k for z in tested), "by_chance": round(len(tested) * share, 2)}
            for k, share in TAIL.items()
        }

    return {
        "results_summary": tails(results),
        "line_move_summary": tails(moves),
        "results": ranked(results),
        "line_move": ranked(moves),
    }


def main() -> None:
    with heavy_slot("leak-screen"):
        games, inputs = load_training()
        report = screen(games, inputs)

        pool = games[games["season"].isin(BOOK_SEASONS)]["event_id"].tolist()
        rng = np.random.default_rng(SEED)
        raw = raw_book_lines(set(pool))
        sample = [pool[i] for i in rng.choice(len(pool), 300, replace=False)]
        report["book_recount_300_games"] = asdict(compare_books(games, raw, sample))
        report["book_recount_all"] = asdict(compare_books(games, raw, pool))

        if FILLS.exists():
            rows, records = read_quotes(), read_fills()
            contracts = stored_contracts(rows)
            picks = [contracts[i] for i in rng.choice(len(contracts), 200, replace=False)]
            report["pm_recount_200_quotes"] = asdict(compare_quotes(rows, records, picks))
            report["pm_recount_all"] = asdict(compare_quotes(rows, records, contracts))
            report["pm_contract_counts"] = missing_contracts(rows, records)

    SCREEN_OUT.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")
    for key, value in report.items():
        if key in ("results", "line_move"):
            print(key, "ten largest:")
            for row in value[:10]:
                print(f"  {row['feature']:45s} {row['target']:6s} n={row['n']:5d} z={row['z']:+.2f}")
        else:
            print(key, value)


if __name__ == "__main__":
    main()
