"""Turn every small ledger event on a COPY of the ledger back into full text.

The way back if the code that reads event differences is ever removed: older code can then read and verify every
event, because each payload is again the exact text its hash was made from. No hash, event number or pick row changes.

    python scripts/expand_ledger_events.py <path to a copy of ledgers.db>

It rewrites the named file, so it refuses the live ledger and anything sitting where a runtime root keeps one.
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from model_prediction.runtime_ledger_store import _hash_event, event_payload
from model_prediction.runtime_paths import RuntimePaths


def _refuse_live_ledger(db_path: Path) -> None:
    real = db_path.resolve(strict=True)
    # The place is checked as well as the configured path: a checkout without the operator's .env resolves to its own
    # data folder and would not recognise the live file.
    in_runtime_place = (real.parent.name.casefold(), real.name.casefold()) == ("ledgers", "ledgers.db")
    live = RuntimePaths.resolve().ledgers_db
    if in_runtime_place or (live.exists() and live.samefile(real)):
        raise ValueError(f"refusing to rewrite a runtime ledger: {real}. Name a copy somewhere else.")
    if real.stat().st_nlink > 1:
        raise ValueError(f"refusing {real}: it is hard-linked, so another name would change too.")


def expand(db_path: Path) -> int:
    """Rewrite ``db_path`` with full text in every event; returns how many events were expanded."""
    _refuse_live_ledger(db_path)
    conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=rw", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(ledger_events)")}
        if not columns:
            raise ValueError(f"{db_path} has no ledger_events table, so it is not a copy of the ledger")
        with conn:  # one transaction: a failure leaves the copy as it was
            conn.execute("BEGIN IMMEDIATE")
            small = []
            # A copy made before the two columns existed has nothing to expand. Its chain is still checked below, so
            # that "expanded 0 events" always means a sound file.
            if {"payload_base", "payload_delta"} <= columns:
                small = [
                    row[0]
                    for row in conn.execute(
                        "SELECT sequence FROM ledger_events "
                        "WHERE payload_base IS NOT NULL OR payload_delta IS NOT NULL ORDER BY sequence"
                    )
                ]
            for sequence in small:
                row = conn.execute("SELECT * FROM ledger_events WHERE sequence = ?", (sequence,)).fetchone()
                payload = event_payload(conn, row)
                if (
                    _hash_event(row["event_type"], row["pick_id"], payload, row["previous_hash"])
                    != row["event_hash"]
                ):
                    raise ValueError(f"event {sequence} does not rebuild to its hash; nothing was changed")
                conn.execute(
                    "UPDATE ledger_events SET payload_json = ?, payload_base = NULL, payload_delta = NULL "
                    "WHERE sequence = ?",
                    (payload, sequence),
                )
            # Only the event chain is checked, because only events change. The pick table may already disagree with
            # its events (a 2026-12-24 backup has 1,085 such picks), and that must not block the way back.
            previous_hash = None
            for row in conn.execute(
                "SELECT sequence, event_type, pick_id, payload_json, previous_hash, event_hash "
                "FROM ledger_events ORDER BY sequence"
            ):
                if (
                    row["previous_hash"] != previous_hash
                    or _hash_event(row["event_type"], row["pick_id"], row["payload_json"], previous_hash)
                    != row["event_hash"]
                ):
                    raise ValueError(f"hash chain breaks at event {row['sequence']}; nothing was changed")
                previous_hash = row["event_hash"]
            if previous_hash is None:
                raise ValueError(f"{db_path} holds no ledger events; nothing was changed")
        return len(small)
    finally:
        conn.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("copy", type=Path, help="a copy of ledgers.db, not the live file")
    args = parser.parse_args()
    print(f"expanded {expand(args.copy)} events in {args.copy}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
