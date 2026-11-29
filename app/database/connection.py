"""Database connection factory for the local SQLite library.

Isolating connection creation here lets every other module (repository,
tests, future migration scripts) obtain a correctly configured connection
without duplicating pragma / row_factory setup.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path


def open_connection(db_path: Path) -> sqlite3.Connection:
    """Open (or create) the SQLite database at *db_path* and return it.

    Settings applied:
    - ``row_factory = sqlite3.Row`` for dict-like column access.
    - ``PRAGMA journal_mode = WAL`` for safe concurrent reads.
    - ``PRAGMA foreign_keys = ON`` for referential integrity.
    - ``check_same_thread = False`` — the single GUI thread owns every
      connection, but this silences the spurious same-thread guard that
      SQLite raises when the object is handed across internal call stacks.
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA cache_size=-8000;")
    conn.execute("PRAGMA temp_store=MEMORY;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn
