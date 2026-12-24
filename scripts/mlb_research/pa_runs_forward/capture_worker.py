"""One capture step of the forward test, on the test's own copy of the Stats API code.

Run as `python -I -B capture_worker.py request.json`. The hashes of the copy are checked before every
step. Ops: `boxscores` (the catch-up into the test's own file, then the ids asked for again), `schedule`
(one reply with announced starters, stamped after it arrived) and `season` (the games of a date range).
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
CAPTURE = HERE / "capture"
RUNNER_FILES = HERE / "runner_files.sha256"
# First, so the editable install of a live checkout can never supply the capture code.
sys.path.insert(0, str(CAPTURE))
sys.path.append(str(HERE))


class OutsideCopy(RuntimeError):
    pass


def check_imports() -> None:
    for name, module in list(sys.modules.items()):
        if name.split(".")[0] != "model_prediction":
            continue
        found = getattr(module, "__file__", None)
        if found is None or CAPTURE not in Path(found).resolve().parents:
            raise OutsideCopy(f"{name} was not loaded from the capture copy")


def run(request: dict) -> dict:
    import hashes

    hashes.check(RUNNER_FILES, HERE, "capture")

    from model_prediction.data_sources import mlb_statsapi as api

    check_imports()
    client = api.MLBStatsAPIClient(timeout=30)
    op = request["op"]
    if op == "boxscores":
        store = Path(request["store"])
        caught = api.catch_up_game_snapshots(client, request["end_date"], store)
        written, failed = [], []
        for game_pk in request["again"]:  # the catch-up never asks twice for a game it gave up on
            try:
                row = client.snapshot({"gamePk": game_pk}, snapshot_type="historical_reconstruction")
                api.MLBGameSnapshotStore(store).merge([row])
                written.append(game_pk)
            except Exception:  # noqa: BLE001 - one game's feed never stops the others
                failed.append(game_pk)
        result = {"written": caught.written, "again_written": written, "again_failed": failed}
    elif op == "schedule":
        params = {
            "sportId": 1,
            "startDate": request["start_date"],
            "endDate": request["end_date"],
            "hydrate": "probablePitcher",
        }
        reply = api.curl_get_json(f"{client.base_url}/v1/schedule", params, timeout=client.timeout)
        observed = datetime.now(UTC).isoformat()
        if "dates" not in reply:
            raise ValueError("the schedule reply has no 'dates' key")
        blob = json.dumps(reply, sort_keys=True, separators=(",", ":")).encode()
        result = {"observed_at_utc": observed, "sha256": hashlib.sha256(blob).hexdigest(), "reply": reply}
    elif op == "season":
        games = client.schedule(request["start_date"], request["end_date"], require_dates=True)
        result = {"observed_at_utc": datetime.now(UTC).isoformat(), "games": games}
    else:
        raise ValueError(f"unknown op {op}")
    check_imports()
    return result


def main(argv: list[str]) -> int:
    try:
        request = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
        result = run(request)
        Path(request["out"]).write_text(json.dumps(result, sort_keys=True), encoding="utf-8")
    except Exception as error:  # noqa: BLE001 - only the kind is printed: a reply could hold scores
        print(type(error).__name__, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
