"""Nightly database backups are stored xz-compressed and restore to a usable database.
Temp dirs only; nothing touches the runtime root."""

from __future__ import annotations

import hashlib
import importlib.util
import os
import sqlite3
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _seed_db(path: Path) -> None:
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("CREATE TABLE t (x TEXT)")
    conn.executemany("INSERT INTO t VALUES (?)", [("payload" * 50,)] * 500)
    conn.commit()
    conn.close()


def _rows(path: Path) -> int:
    conn = sqlite3.connect(path)
    try:
        return conn.execute("SELECT count(*) FROM t").fetchone()[0]
    finally:
        conn.close()


def test_backup_is_compressed_and_restores_to_the_same_database(tmp_path):
    backup, restore = _script("backup_runtime_databases"), _script("restore_backup")
    source = tmp_path / "ledgers.db"
    _seed_db(source)
    result = backup._backup_one(source, tmp_path / "backups", "20261203T080000Z")
    packed = Path(result["dest"])
    assert result["status"] == "ok"
    assert packed.name == "ledgers.20261203T080000Z.db.xz"
    assert result["compressed_bytes"] < result["bytes"] / 5
    assert [p.name for p in packed.parent.iterdir()] == [packed.name]
    restored = restore.restore(packed, tmp_path / "out" / "restored.db")
    assert hashlib.sha256(restored.read_bytes()).hexdigest() == result["sha256"]
    assert _rows(restored) == 500


def test_compression_keeps_the_original_mtime_for_retention(tmp_path):
    backup = _script("backup_runtime_databases")
    original = tmp_path / "ledgers.20261101T080000Z.db"
    original.write_bytes(b"x" * 10_000)
    os.utime(original, ns=(1_700_000_000_000_000_000, 1_700_000_000_000_000_000))
    packed, _ = backup.compress_verified(original)
    assert packed.stat().st_mtime_ns == 1_700_000_000_000_000_000
    assert not original.exists()


def test_a_bad_compressed_copy_never_removes_the_original(tmp_path, monkeypatch):
    backup = _script("backup_runtime_databases")
    original = tmp_path / "ledgers.20261101T080000Z.db"
    original.write_bytes(b"x" * 10_000)
    monkeypatch.setattr(backup, "_sha256_stream", lambda _handle: "not-the-digest")
    with pytest.raises(RuntimeError):
        backup.compress_verified(original)
    assert original.read_bytes() == b"x" * 10_000
    assert [p.name for p in tmp_path.iterdir()] == [original.name]


def test_failed_compression_is_reported_and_keeps_the_raw_copy(tmp_path, monkeypatch):
    backup = _script("backup_runtime_databases")
    source = tmp_path / "ledgers.db"
    _seed_db(source)

    def disk_full(_path):
        raise OSError("disk full")

    monkeypatch.setattr(backup, "compress_verified", disk_full)
    result = backup._backup_one(source, tmp_path / "backups", "20261203T080000Z")
    assert result["status"] == "compression_failed"
    assert _rows(Path(result["dest"])) == 500


@pytest.mark.parametrize("suffix", ["-wal", "-shm", "-journal", ".tmp"])
def test_restore_refuses_a_leftover_beside_the_output(tmp_path, suffix):
    backup, restore = _script("backup_runtime_databases"), _script("restore_backup")
    source = tmp_path / "ledgers.db"
    _seed_db(source)
    packed = Path(backup._backup_one(source, tmp_path / "backups", "20261203T080000Z")["dest"])
    output = tmp_path / "out" / "ledgers.db"
    output.parent.mkdir()
    leftover = output.with_name(output.name + suffix)
    leftover.write_bytes(b"old")
    with pytest.raises(FileExistsError):
        restore.restore(packed, output)
    assert leftover.read_bytes() == b"old"
    assert not output.exists()


def test_an_undeletable_original_leaves_only_the_original(tmp_path, monkeypatch):
    backup = _script("backup_runtime_databases")
    original = tmp_path / "ledgers.20261101T080000Z.db"
    original.write_bytes(b"x" * 10_000)
    real_unlink = Path.unlink

    def locked(self, missing_ok=False):
        if self == original:
            raise PermissionError("held open")
        real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", locked)
    with pytest.raises(PermissionError):
        backup.compress_verified(original)
    assert [p.name for p in tmp_path.iterdir()] == [original.name]


def test_a_vanished_original_keeps_the_archive(tmp_path, monkeypatch):
    backup = _script("backup_runtime_databases")
    original = tmp_path / "ledgers.20261101T080000Z.db"
    original.write_bytes(b"x" * 10_000)
    real_unlink = Path.unlink

    def gone_first(self, missing_ok=False):
        if self == original:
            real_unlink(self)
            raise FileNotFoundError("removed by someone else")
        real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", gone_first)
    with pytest.raises(FileNotFoundError):
        backup.compress_verified(original)
    assert [p.name for p in tmp_path.iterdir()] == [original.name + ".xz"]


def test_retention_ignores_partial_archives_and_sweeps_stale_ones(tmp_path, monkeypatch):
    backup = _script("backup_runtime_databases")
    runtime = tmp_path / "runtime"
    dest = runtime / "backups"
    dest.mkdir(parents=True)
    monkeypatch.setenv("MODEL_PREDICTION_RUNTIME_ROOT", str(runtime))
    # One legacy raw copy and one compressed copy, then two partials newer than both.
    old_raw = dest / "ledgers.20261101T080000Z.db"
    old_packed = dest / "ledgers.20261102T080000Z.db.xz"
    stale = dest / "ledgers.20261103T080000Z.db.xz.tmp"
    for index, path in enumerate((old_raw, old_packed, stale)):
        path.write_bytes(b"x")
        os.utime(path, (1_700_000_000 + index, 1_700_000_000 + index))
    fresh = dest / "ledgers.20261104T080000Z.db.xz.tmp"
    fresh.write_bytes(b"x")
    monkeypatch.setattr(backup, "backup_auto_buyer_files", lambda *_a, **_k: [])
    monkeypatch.setattr(backup, "_backup_one", lambda *_a: {"status": "skipped_missing"})
    monkeypatch.setattr("sys.argv", ["backup_runtime_databases.py", "--keep", "1"])
    assert backup.main() == 0
    assert sorted(p.name for p in dest.iterdir()) == [old_packed.name, fresh.name]


def test_restore_refuses_to_overwrite(tmp_path):
    backup, restore = _script("backup_runtime_databases"), _script("restore_backup")
    source = tmp_path / "ledgers.db"
    _seed_db(source)
    packed = Path(backup._backup_one(source, tmp_path / "backups", "20261203T080000Z")["dest"])
    before = source.read_bytes()
    with pytest.raises(FileExistsError):
        restore.restore(packed, source)
    assert source.read_bytes() == before


def test_restore_never_overwrites_an_output_that_appears_meanwhile(tmp_path, monkeypatch):
    backup, restore = _script("backup_runtime_databases"), _script("restore_backup")
    source = tmp_path / "ledgers.db"
    _seed_db(source)
    packed = Path(backup._backup_one(source, tmp_path / "backups", "20261203T080000Z")["dest"])
    output = tmp_path / "out" / "ledgers.db"
    copy = restore.shutil.copyfileobj

    def copy_while_someone_else_writes_the_output(*args):
        copy(*args)
        output.write_bytes(b"theirs")

    monkeypatch.setattr(restore.shutil, "copyfileobj", copy_while_someone_else_writes_the_output)
    with pytest.raises(OSError):
        restore.restore(packed, output)
    assert output.read_bytes() == b"theirs"
    assert not output.with_name("ledgers.db.tmp").exists()
