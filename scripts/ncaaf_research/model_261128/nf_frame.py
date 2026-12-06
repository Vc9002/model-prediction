"""Input snapshot, game frame and the single point-in-time admission function (quick 261128-64i).

PIT rule, the only admission function every later component uses
----------------------------------------------------------------
Decision time for game G is T_G = 09:00Z on et_date(G) (the cutoff the v5 production replays use). A ledger row uses
T = min(created_at_utc, T_G). ``admitted(H; G, T)`` is true iff H is not G, et_date(H) < et_date(G),
kickoff(H) + 5 h <= T, and H is final. ``history_as_of`` returns the admitted games in a fixed order.

HARD RULE for bit-identity: no frame-wide derived quantity may be computed from rows that are not admitted (team
index, team class, league means, normalisers, initial ratings). Everything downstream is built from
``history_as_of`` output, or from admission-day batches that are provably the same admitted set (see
``admission_day``).
"""

from __future__ import annotations

import bisect
import gzip
import hashlib
import io
import json
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

from nf_common import (
    CACHE,
    MANIFEST,
    REPO,
    SNAPSHOT,
    clean,
    et_date,
    file_sha256,
    iso_utc,
    parse_kickoff,
    read_json,
    runtime_root,
    write_json,
)

ADMIT_LAG = timedelta(hours=5)  # a game is final-and-recorded no earlier than kickoff + 5 h
CLASSES = ("FBS-FBS", "FBS-FCS", "FCS-FCS")

PIT_RULES = [
    "T_G = 09:00Z on et_date(G); row form T = min(created_at_utc, T_G).",
    "admitted(H; G, T): H is not G, et_date(H) < et_date(G), kickoff(H) + 5 h <= T, and H is final.",
    "history_as_of(G, T) returns admitted games ordered (kickoff, event_id).",
    (
        "No frame-wide derived quantity (team index, team class, league mean, normaliser, initial rating) is "
        "computed from rows that are not admitted."
    ),
    (
        "admission_day(H) is the first ET date D > et_date(H) with kickoff(H) + 5 h <= 09:00Z of D; the admitted "
        "set at T_G equals the games with admission_day <= et_date(G)."
    ),
    (
        "A team's class comes from admitted rows only (FBS-FBS and FCS-FCS rows are unambiguous; the FBS-FCS label "
        "is unordered, so a partner of known class decides, else home is FBS)."
    ),
    (
        "A game is final when both scores exist and its status, when present, is completed. A legacy 2026 row "
        "with no status field is final only when pbp rows exist for it (flagged legacy_final_by_pbp)."
    ),
    (
        "Pre-2026-10-16 2026 rows lack archived scoreboards (no team ids, no status, neutral flag unreliable): "
        "kept and flagged, ids resolved from the same game's own pbp rows."
    ),
]

PBP_METRICS = (
    "plays",
    "drives",
    "points",
    "points_per_drive",
    "success_rate",
    "yards_per_play",
    "explosive_rate",
    "turnovers",
    "sec_per_play",
)
PBP_FIELDS = tuple(f"{side}_{m}{suf}" for side in ("off", "def") for m in PBP_METRICS for suf in ("", "_ng"))
PBP_KEEP = (
    "event_id",
    "team_id",
    "opponent_id",
    "is_home",
    "kickoff_utc",
    "neutral_site",
    "game_class",
    "season",
    "points_for",
    "points_against",
    "pbp_final_score_match",
)
GAME_KEEP = (
    "event_id",
    "event_start_utc",
    "season_year",
    "week",
    "season_type",
    "status",
    "is_neutral_site",
    "home_team",
    "away_team",
    "home_team_id",
    "away_team_id",
    "home_score",
    "away_score",
    "feed_groups",
)
HIST_KEEP = ("event_id", "home_id", "away_id", "game_class", "neutral")

SRC_GAMES = REPO / "data" / "processed" / "ncaaf" / "games.jsonl"
SRC_HIST = REPO / "data" / "research" / "ncaaf_lab_261127" / "inputs" / "history_snapshot.jsonl"
SRC_PBP_OLD = REPO / "data" / "research" / "ncaaf_v7" / "team_game_pbp.jsonl"
PBP_RUNTIME_REL = Path("research") / "ncaaf_v7" / "pbp" / "2026.jsonl"


# ============================================================================================ admission
def decision_time(et_day: str | date) -> datetime:
    d = date.fromisoformat(et_day) if isinstance(et_day, str) else et_day
    return datetime(d.year, d.month, d.day, 9, 0, tzinfo=UTC)


def admission_day(kickoff: datetime, et_day: str) -> str:
    """First ET date D > et_date(H) whose 09:00Z cutoff is at or after kickoff + 5 h."""
    ready = kickoff + ADMIT_LAG
    d = date.fromisoformat(et_day) + timedelta(days=1)
    while decision_time(d) < ready:
        d += timedelta(days=1)
    return d.isoformat()


@dataclass(frozen=True, slots=True)
class Query:
    """What is known about a game before it is played (no score, no pbp)."""

    event_id: str
    season: int
    kickoff: datetime
    et: str
    week: int | None
    home_id: str
    away_id: str
    game_class: str
    neutral: bool
    postseason: bool

    @property
    def decision_time(self) -> datetime:
        return decision_time(self.et)


@dataclass(frozen=True, slots=True)
class Game:
    event_id: str
    season: int
    kickoff: datetime
    et: str
    week: int | None
    home_id: str
    away_id: str
    game_class: str
    neutral: bool
    postseason: bool
    home_score: int | None
    away_score: int | None
    final: bool
    flags: tuple[str, ...] = ()

    @property
    def kickoff_iso(self) -> str:
        return iso_utc(self.kickoff)

    @property
    def in_universe(self) -> bool:
        """Evaluation universe: at least one FBS team. FCS-FCS games are rating inputs only."""
        return self.game_class != "FCS-FCS"

    @property
    def adm_day(self) -> str:
        return admission_day(self.kickoff, self.et)

    @property
    def total(self) -> int:
        assert self.home_score is not None and self.away_score is not None
        return self.home_score + self.away_score

    def query(self) -> Query:
        return Query(
            self.event_id,
            self.season,
            self.kickoff,
            self.et,
            self.week,
            self.home_id,
            self.away_id,
            self.game_class,
            self.neutral,
            self.postseason,
        )


def admitted(h: Game, q: Query, t: datetime) -> bool:
    """The one admission function."""
    return h.final and h.event_id != q.event_id and h.et < q.et and h.kickoff + ADMIT_LAG <= t


Admit = Callable[[Game, Query, datetime], bool]


# ============================================================================================ snapshot io
def _read_jsonl_bytes(path: Path) -> tuple[str, list[dict[str, Any]]]:
    """Hash and parse the same bytes (the daily job keeps rewriting these files)."""
    data = path.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    rows = [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]
    return sha, rows


def _dump(records: Iterable[dict[str, Any]]) -> bytes:
    text = "\n".join(json.dumps(clean(r), sort_keys=True, separators=(",", ":")) for r in records) + "\n"
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0, compresslevel=6) as gz:  # mtime 0: byte-stable
        gz.write(text.encode("utf-8"))
    return buf.getvalue()


def load_records(path: Path = SNAPSHOT) -> tuple[list[dict[str, Any]], str]:
    data = path.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    text = gzip.decompress(data).decode("utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()], sha


def build_snapshot_records() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Whitelisted records from the raw inputs plus the input provenance block."""
    inputs: dict[str, Any] = {}
    sha, games = _read_jsonl_bytes(SRC_GAMES)
    inputs["games"] = {"path": "data/processed/ncaaf/games.jsonl", "sha256": sha, "rows": len(games)}
    sha, hist = _read_jsonl_bytes(SRC_HIST)
    inputs["history_snapshot"] = {
        "path": "data/research/ncaaf_lab_261127/inputs/history_snapshot.jsonl",
        "sha256": sha,
        "rows": len(hist),
    }
    sha, pbp_old = _read_jsonl_bytes(SRC_PBP_OLD)
    pbp_old = [r for r in pbp_old if int(r["season"]) <= 2025]
    inputs["pbp_seasons_le_2025"] = {
        "path": "data/research/ncaaf_v7/team_game_pbp.jsonl",
        "sha256": sha,
        "rows_kept": len(pbp_old),
    }
    sha, pbp_new = _read_jsonl_bytes(runtime_root() / PBP_RUNTIME_REL)
    pbp_new = [r for r in pbp_new if int(r["season"]) == 2026]
    inputs["pbp_season_2026"] = {
        "path": "runtime_root/" + PBP_RUNTIME_REL.as_posix(),
        "sha256": sha,
        "rows_kept": len(pbp_new),
    }
    recs: list[dict[str, Any]] = []
    for g in games:
        recs.append({"k": "g", **{f: g.get(f) for f in GAME_KEEP}})
    for h in hist:
        recs.append({"k": "h", **{f: h.get(f) for f in HIST_KEEP}, "start_utc": h.get("start_utc")})
    for p in (*pbp_old, *pbp_new):
        recs.append({"k": "p", **{f: p.get(f) for f in (*PBP_KEEP, *PBP_FIELDS)}})

    def sort_key(r: dict[str, Any]) -> tuple[Any, ...]:
        if r["k"] == "g":
            return (0, str(r["event_start_utc"]), str(r["event_id"]), "")
        if r["k"] == "h":
            return (1, str(r["start_utc"]), str(r["event_id"]), "")
        return (2, str(r["kickoff_utc"]), str(r["event_id"]), str(r["team_id"]))

    recs.sort(key=sort_key)
    return recs, inputs


# ============================================================================================ frame
def _is_postseason(season_type: Any, et_day: str) -> bool:
    if season_type == "post-season":
        return True
    if season_type == "regular-season":
        return False
    month, day = int(et_day[5:7]), int(et_day[8:10])  # heuristic for rows with no label: bowl window
    return month == 1 or (month == 12 and day >= 15)


def _as_id(v: Any) -> str | None:
    return None if v is None or str(v).strip() == "" else str(v)


class Frame:
    """All games of the snapshot with ESPN-id keys, plus pbp rows by event."""

    def __init__(self, games: list[Game], pbp: dict[str, dict[str, dict[str, Any]]], report: dict[str, Any]):
        self.games = sorted(games, key=lambda g: (g.kickoff, g.event_id))
        self.pbp = pbp
        self.report = report
        self.by_id = {g.event_id: g for g in self.games}
        self._kicks = [g.kickoff for g in self.games]
        self._batches: list[tuple[str, list[Game]]] | None = None

    # ------------------------------------------------------------------------------------ building
    @classmethod
    def from_records(cls, records: Sequence[dict[str, Any]]) -> Frame:
        rep: Counter[str] = Counter()
        hist: dict[str, dict[str, Any]] = {}
        pbp: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
        raw_games: list[dict[str, Any]] = []
        for r in records:
            if r["k"] == "g":
                raw_games.append(r)
            elif r["k"] == "h":
                hist[str(r["event_id"])] = r
            elif r["k"] == "p":
                pbp[str(r["event_id"])][str(r["team_id"])] = r
        games: list[Game] = []
        seen: set[str] = set()
        for g in raw_games:
            eid = str(g["event_id"])
            if eid in seen:
                rep["duplicate_event_id"] += 1
                continue
            seen.add(eid)
            built = cls._build_game(g, hist.get(eid), pbp.get(eid, {}), rep)
            if built is not None:
                games.append(built)
        rep["pbp_orphan_events"] = len(set(pbp) - seen)
        rep["history_only_events"] = len(set(hist) - seen)
        rep["pbp_events_not_two_rows"] = sum(1 for rows in pbp.values() if len(rows) != 2)
        return cls(games, dict(pbp), dict(rep))

    @staticmethod
    def _build_game(
        g: dict[str, Any], h: dict[str, Any] | None, prow: dict[str, dict[str, Any]], rep: Counter[str]
    ) -> Game | None:
        eid = str(g["event_id"])
        kick = parse_kickoff(g["event_start_utc"])
        season = g.get("season_year")
        if kick is None or not isinstance(season, int):
            rep["EXCLUDED_NO_KICKOFF_OR_SEASON"] += 1
            return None
        et = et_date(kick)
        prows = list(prow.values())
        p_home = next((r for r in prows if r.get("is_home") is True), None)
        p_away = next((r for r in prows if r.get("is_home") is False), None)

        cands: list[tuple[str, tuple[str, str]]] = []
        gh, ga = _as_id(g.get("home_team_id")), _as_id(g.get("away_team_id"))
        if gh and ga:
            cands.append(("games", (gh, ga)))
        if h is not None:
            hh, ha = _as_id(h.get("home_id")), _as_id(h.get("away_id"))
            if hh and ha:
                cands.append(("history", (hh, ha)))
        if p_home is not None and p_away is not None:
            ph, pa = _as_id(p_home.get("team_id")), _as_id(p_away.get("team_id"))
            if ph and pa:
                cands.append(("pbp", (ph, pa)))
        if not cands:
            rep["NO_CALL_NO_TEAM_ID"] += 1
            rep[f"NO_CALL_NO_TEAM_ID_season_{season}"] += 1
            return None
        source, (home_id, away_id) = cands[0]
        rep[f"ids_from_{source}"] += 1
        for name, ids in cands[1:]:
            if ids != (home_id, away_id):
                rep[f"id_disagree_{source}_vs_{name}"] += 1
        if home_id == away_id:
            rep["NO_CALL_SAME_TEAM_BOTH_SIDES"] += 1
            return None

        classes = [r.get("game_class") for r in prows if r.get("game_class") in CLASSES]
        pbp_class = classes[0] if classes else None
        hist_class = h.get("game_class") if h is not None and h.get("game_class") in CLASSES else None
        game_class = pbp_class or hist_class
        if game_class is None:
            rep["NO_CALL_NO_CLASS"] += 1
            return None
        if pbp_class and hist_class and pbp_class != hist_class:
            rep["class_disagree_pbp_vs_history"] += 1
        rep[f"class_from_{'pbp' if pbp_class else 'history'}"] += 1

        n_pbp = [r.get("neutral_site") for r in prows if isinstance(r.get("neutral_site"), bool)]
        n_hist = h.get("neutral") if h is not None and isinstance(h.get("neutral"), bool) else None
        n_games = g.get("is_neutral_site") if isinstance(g.get("is_neutral_site"), bool) else None
        if n_pbp:
            neutral, nsrc = n_pbp[0], "pbp"
        elif n_hist is not None:
            neutral, nsrc = n_hist, "history"
        elif n_games is not None:
            neutral, nsrc = n_games, "games"
        else:
            neutral, nsrc = False, "default_false"
        rep[f"neutral_from_{nsrc}"] += 1
        if len(set(n_pbp)) > 1:
            rep["neutral_disagree_within_pbp"] += 1
        for name, val in (("history", n_hist), ("games", n_games)):
            if val is not None and nsrc != name and val != neutral:
                rep[f"neutral_disagree_{nsrc}_vs_{name}"] += 1

        hs, aws = g.get("home_score"), g.get("away_score")
        have_scores = isinstance(hs, int) and isinstance(aws, int) and not isinstance(hs, bool)
        status = g.get("status")
        flags: list[str] = []
        if not have_scores:
            final = False
            rep["not_final_no_scores"] += 1
        elif status is not None:
            final = status == "completed"
            if not final:
                rep["not_final_status"] += 1
        elif season >= 2026:
            final = bool(prows)
            if final:
                flags.append("legacy_final_by_pbp")
                rep["legacy_final_by_pbp"] += 1
            else:
                rep["not_final_legacy_no_pbp"] += 1
        else:
            final = True
        if season >= 2026 and status is None:
            flags.append("legacy_2026_no_status")
            rep["legacy_2026_no_status"] += 1
        score_mismatch = (
            have_scores
            and p_home is not None
            and p_away is not None
            and (p_home.get("points_for") != hs or p_away.get("points_for") != aws)
        )
        if score_mismatch:
            rep["score_mismatch_games_vs_pbp"] += 1
            rep[f"score_mismatch_games_vs_pbp_season_{season}"] += 1
        if not prows:
            rep["game_without_pbp"] += 1
            rep[f"game_without_pbp_season_{season}"] += 1
        if g.get("week") is None:
            rep["week_missing"] += 1
        return Game(
            event_id=eid,
            season=season,
            kickoff=kick,
            et=et,
            week=g.get("week") if isinstance(g.get("week"), int) else None,
            home_id=home_id,
            away_id=away_id,
            game_class=game_class,
            neutral=bool(neutral),
            postseason=_is_postseason(g.get("season_type"), et),
            home_score=hs if have_scores else None,
            away_score=aws if have_scores else None,
            final=final,
            flags=tuple(flags),
        )

    # ------------------------------------------------------------------------------------ queries
    def history_as_of(self, q: Query, t: datetime, admit: Admit = admitted) -> list[Game]:
        """Admitted games in (kickoff, event_id) order. ``admit`` is swappable only for the mutation proof."""
        if admit is admitted:  # kickoff + 5 h <= T bounds the scan
            hi = bisect.bisect_right(self._kicks, t - ADMIT_LAG)
            pool: Sequence[Game] = self.games[:hi]
        else:
            pool = self.games
        return [h for h in pool if admit(h, q, t)]

    def pbp_rows(self, games: Iterable[Game]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for g in games:
            for team_id in sorted(self.pbp.get(g.event_id, {})):
                out.append(self.pbp[g.event_id][team_id])
        return out

    def admission_batches(self) -> list[tuple[str, list[Game]]]:
        """Final games grouped by admission day, each batch in (kickoff, event_id) order, days ascending."""
        if self._batches is None:
            by_day: dict[str, list[Game]] = defaultdict(list)
            for g in self.games:
                if g.final:
                    by_day[g.adm_day].append(g)
            self._batches = [(d, by_day[d]) for d in sorted(by_day)]
        return self._batches


# ============================================================================================ truncation
def truncate_records(
    records: Sequence[dict[str, Any]], et_cut: str, t: datetime | None = None
) -> list[dict[str, Any]]:
    """Raw-record deletion for the truncation tests: drop every game and pbp row with et_date >= ``et_cut``;
    with ``t`` also every row not final by then (kickoff + 5 h > t). The result is rebuilt through the same
    ``Frame.from_records`` builder (never a filtered built frame)."""

    def stamp(r: dict[str, Any]) -> str:
        return str(
            r["event_start_utc"] if r["k"] == "g" else r["kickoff_utc"] if r["k"] == "p" else r["start_utc"]
        )

    def drop(r: dict[str, Any]) -> bool:
        s = stamp(r)
        kick = parse_kickoff(s)
        if kick is None:
            return False
        if et_date(kick) >= et_cut:
            return True
        return t is not None and kick + ADMIT_LAG > t

    removed = {str(r["event_id"]) for r in records if r["k"] in ("g", "p", "h") and drop(r)}
    return [r for r in records if str(r["event_id"]) not in removed]


# ============================================================================================ snapshot cmds
def manifest_block(
    frame: Frame, snap_sha: str, inputs: dict[str, Any], n_records: Counter[str]
) -> dict[str, Any]:
    by_cs: Counter[str] = Counter()
    final_by_cs: Counter[str] = Counter()
    for g in frame.games:
        by_cs[f"{g.season}|{g.game_class}"] += 1
        if g.final:
            final_by_cs[f"{g.season}|{g.game_class}"] += 1
    return {
        "snapshot_sha256": snap_sha,
        "snapshot_records": dict(sorted(n_records.items())),
        "inputs": inputs,
        "games_in_frame": len(frame.games),
        "games_by_season_class": dict(sorted(by_cs.items())),
        "final_games_by_season_class": dict(sorted(final_by_cs.items())),
        "report": dict(sorted(frame.report.items())),
        "pit_rules": PIT_RULES,
        "definitions": {
            "evaluation_universe": "games with at least one FBS team (FBS-FBS, FBS-FCS); FCS-FCS rating inputs only",
            "postseason": "season_type == post-season when present, else ET date in Jan or on/after Dec 15 (heuristic)",
            "pbp_fields_kept": list(PBP_FIELDS),
            "pbp_note": "pbp fetched_at/observed_at are not used; admission is by kickoff + 5 h only",
        },
    }


def snapshot_command() -> int:
    """Write-once: build when absent, otherwise re-hash and compare with the manifest (0 = equal)."""
    if SNAPSHOT.exists():
        if not MANIFEST.exists():
            print("snapshot exists but frame_manifest.json is missing: refusing to rebuild")
            return 2
        have, want = file_sha256(SNAPSHOT), read_json(MANIFEST)["snapshot_sha256"]
        print(f"snapshot sha256 {have} vs manifest {want}: {'OK' if have == want else 'MISMATCH'}")
        return 0 if have == want else 1
    if MANIFEST.exists():
        print(
            "frame_manifest.json exists but the snapshot is missing: refusing to rebuild a different snapshot"
        )
        return 2
    records, inputs = build_snapshot_records()
    blob = _dump(records)
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / ".gitignore").write_text("*\n!.gitignore\n", encoding="utf-8", newline="\n")
    SNAPSHOT.write_bytes(blob)
    snap_sha = hashlib.sha256(blob).hexdigest()
    reread, sha2 = load_records()
    assert sha2 == snap_sha
    frame = Frame.from_records(reread)
    write_json(MANIFEST, manifest_block(frame, snap_sha, inputs, Counter(r["k"] for r in reread)))
    print(f"snapshot written: {len(reread)} records, sha256 {snap_sha}")
    return 0


def load_frame() -> Frame:
    """Frame from the on-disk snapshot, after checking its sha against the manifest (every stage does this)."""
    if not SNAPSHOT.exists():
        raise FileNotFoundError("inputs snapshot missing: run nf_run.py snapshot")
    records, sha = load_records()
    want = read_json(MANIFEST)["snapshot_sha256"]
    if sha != want:
        raise RuntimeError(f"snapshot sha256 {sha} != manifest {want}; the frozen inputs changed")
    return Frame.from_records(records)
