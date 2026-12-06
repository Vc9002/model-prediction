"""Unpack an xz-compressed runtime backup into a usable file.

    python scripts/restore_backup.py <backup.db.xz> <output path>

Never overwrites: the output path must not exist, so a restore cannot clobber a live database by
accident. A restored ``.db`` is integrity-checked before it takes its final name.
"""

from __future__ import annotations

import argparse
import lzma
import os
import shutil
import sqlite3
import sys
from pathlib import Path


def restore(archive: Path, output: Path) -> Path:
    partial = output.with_name(output.name + ".tmp")
    # SQLite pairs a -wal/-journal with a database by name alone, so a leftover one beside the
    # output would be replayed onto the restored copy.
    sidecars = [output.with_name(output.name + suffix) for suffix in ("-wal", "-shm", "-journal")]
    for existing in (output, partial, *sidecars):
        if existing.exists():
            raise FileExistsError(f"refusing to restore over {existing}")
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with lzma.open(archive, "rb") as source, partial.open("wb") as out:
            shutil.copyfileobj(source, out, 8 * 1024 * 1024)
        if output.suffix == ".db":
            conn = sqlite3.connect(partial)
            try:
                integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
            finally:
                conn.close()
            if integrity != "ok":
                raise RuntimeError(f"integrity check failed for {archive}: {integrity}")
        # Neither may overwrite an output that appeared meanwhile. Windows rename already refuses and
        # works on drives without hard links; POSIX rename overwrites, so link there.
        if os.name == "nt":
            os.rename(partial, output)
        else:
            os.link(partial, output)
    finally:
        partial.unlink(missing_ok=True)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="a .xz backup file")
    parser.add_argument("output", type=Path, help="where to write the unpacked file (must not exist)")
    args = parser.parse_args()
    print(f"restored {restore(args.archive, args.output)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
