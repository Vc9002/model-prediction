"""A Stats API reply is UTF-8 whatever the PC's locale is. Starter history is keyed by name."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from mlb_pa_forward_world import capture_copy

from model_prediction.data_sources import mlb_statsapi
from model_prediction.features.starter_history import _normalize_name, load_starter_index

# "é" read as cp1252 turns into two other letters. "Á" (bytes C3 81) has no cp1252 reading at all.
NAMES = ("José Soriano", "Ángel Zerpa")


@pytest.fixture
def serve() -> Iterator:
    """A local web server answering with one JSON value as UTF-8 bytes."""
    body: list[bytes] = [b""]

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "application/json;charset=UTF-8")
            self.end_headers()
            self.wfile.write(body[0])

        def log_message(self, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def answer(value: object) -> str:
        body[0] = json.dumps(value, ensure_ascii=False).encode("utf-8")
        return f"http://127.0.0.1:{server.server_address[1]}/feed"

    yield answer
    server.shutdown()
    server.server_close()


def _stored_start(path: Path, name: str) -> None:
    starter = {"player_id": 1, "name": name, "pitching": {"inningsPitched": "6.0", "earnedRuns": 2}}
    row = {"game_start_utc": "2026-05-01T23:05:00Z", "home": {"pitcher_order": [1], "players": [starter]}}
    path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("which", [lambda: mlb_statsapi, capture_copy], ids=["served", "capture-copy"])
def test_a_fetched_starter_name_finds_the_stored_starter(serve, tmp_path: Path, which, name: str) -> None:
    store = tmp_path / "snapshots.jsonl"
    _stored_start(store, name)
    reply = which().curl_get_json(serve({"fullName": name}), timeout=5)
    assert reply["fullName"] == name
    assert _normalize_name(reply["fullName"]) in load_starter_index(store)
