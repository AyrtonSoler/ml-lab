"""SQLite persistence (users, sessions, runs, audit log)."""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id          INTEGER PRIMARY KEY,
    username    TEXT NOT NULL UNIQUE COLLATE NOCASE,
    pw_hash     TEXT NOT NULL,
    role        TEXT NOT NULL CHECK (role IN ('admin', 'user')),
    disabled    INTEGER NOT NULL DEFAULT 0,
    created_at  REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    token_hash  TEXT PRIMARY KEY,
    user_id     INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    csrf        TEXT NOT NULL,
    created_at  REAL NOT NULL,
    expires_at  REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS invites (
    id          INTEGER PRIMARY KEY,
    token_hash  TEXT NOT NULL UNIQUE,
    created_by  INTEGER NOT NULL REFERENCES users(id),
    note        TEXT NOT NULL DEFAULT '',
    created_at  REAL NOT NULL,
    expires_at  REAL NOT NULL,
    used_by     INTEGER REFERENCES users(id) ON DELETE SET NULL,
    used_at     REAL,
    revoked     INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS runs (
    id          TEXT PRIMARY KEY,
    owner_id    INTEGER NOT NULL REFERENCES users(id),
    kind        TEXT NOT NULL,
    config      TEXT NOT NULL,
    status      TEXT NOT NULL,
    device      TEXT,
    created_at  REAL NOT NULL,
    ended_at    REAL,
    summary     TEXT
);
CREATE INDEX IF NOT EXISTS runs_owner ON runs(owner_id, created_at);
CREATE TABLE IF NOT EXISTS datasets (
    id          TEXT PRIMARY KEY,
    owner_id    INTEGER REFERENCES users(id) ON DELETE CASCADE,  -- NULL = built-in, visible to everyone
    name        TEXT NOT NULL,
    kind        TEXT NOT NULL CHECK (kind IN ('tabular', 'image', 'text')),
    source      TEXT NOT NULL,
    rows        INTEGER NOT NULL,
    cols        INTEGER NOT NULL,
    size_bytes  INTEGER NOT NULL,
    meta        TEXT NOT NULL,
    created_at  REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS datasets_owner ON datasets(owner_id, created_at);
CREATE TABLE IF NOT EXISTS audit (
    id          INTEGER PRIMARY KEY,
    ts          REAL NOT NULL,
    user_id     INTEGER,
    action      TEXT NOT NULL,
    detail      TEXT
);
"""


class Database:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as c:
            c.executescript(SCHEMA)
        self._migrate()

    def _migrate(self) -> None:
        """Schema changes for databases created by older versions (PRAGMA user_version)."""
        conn = sqlite3.connect(self.path, timeout=10)
        try:
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            if version < 1:
                # v1: datasets.kind also accepts 'text'. SQLite cannot alter a CHECK: rebuild the table.
                sql = conn.execute("SELECT sql FROM sqlite_master WHERE name = 'datasets'").fetchone()[0]
                if "'text'" not in sql:
                    conn.execute("PRAGMA foreign_keys = OFF")
                    conn.execute("BEGIN")
                    conn.execute(sql.replace("CREATE TABLE datasets", "CREATE TABLE datasets_v1", 1)
                                 .replace("('tabular', 'image')", "('tabular', 'image', 'text')"))
                    conn.execute("INSERT INTO datasets_v1 SELECT * FROM datasets")
                    conn.execute("DROP TABLE datasets")
                    conn.execute("ALTER TABLE datasets_v1 RENAME TO datasets")
                    conn.execute("CREATE INDEX IF NOT EXISTS datasets_owner ON datasets(owner_id, created_at)")
                    conn.execute("COMMIT")
                conn.execute("PRAGMA user_version = 1")
        finally:
            conn.close()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    # ------------------------------------------------------------------ audit
    def audit(self, user_id: int | None, action: str, detail: dict[str, Any] | None = None) -> None:
        with self.connect() as c:
            c.execute(
                "INSERT INTO audit (ts, user_id, action, detail) VALUES (?, ?, ?, ?)",
                (time.time(), user_id, action, json.dumps(detail) if detail else None),
            )

    # ------------------------------------------------------------------ runs
    def create_run(self, run_id: str, owner_id: int, kind: str, config: dict, device: str) -> None:
        with self.connect() as c:
            c.execute(
                "INSERT INTO runs (id, owner_id, kind, config, status, device, created_at) "
                "VALUES (?, ?, ?, ?, 'queued', ?, ?)",
                (run_id, owner_id, kind, json.dumps(config), device, time.time()),
            )

    def update_run(self, run_id: str, status: str, summary: dict | None = None, ended: bool = False) -> None:
        with self.connect() as c:
            c.execute(
                "UPDATE runs SET status = ?, summary = COALESCE(?, summary), "
                "ended_at = CASE WHEN ? THEN ? ELSE ended_at END WHERE id = ?",
                (status, json.dumps(summary) if summary else None, ended, time.time(), run_id),
            )

    def get_run(self, run_id: str) -> dict | None:
        with self.connect() as c:
            row = c.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        return _run_row(row) if row else None

    def delete_run(self, run_id: str) -> None:
        with self.connect() as c:
            c.execute("DELETE FROM runs WHERE id = ?", (run_id,))

    def count_runs(self, owner_id: int) -> int:
        with self.connect() as c:
            return c.execute("SELECT COUNT(*) FROM runs WHERE owner_id = ?", (owner_id,)).fetchone()[0]

    def list_audit(self, limit: int = 200, before: float | None = None) -> list[dict]:
        with self.connect() as c:
            rows = c.execute("SELECT a.ts, a.action, a.detail, u.username FROM audit a "
                             "LEFT JOIN users u ON u.id = a.user_id WHERE a.ts < ? ORDER BY a.ts DESC LIMIT ?",
                             (before if before is not None else float("inf"), limit)).fetchall()
        return [{"ts": r["ts"], "action": r["action"], "user": r["username"],
                 "detail": json.loads(r["detail"]) if r["detail"] else None} for r in rows]

    def list_runs(self, owner_id: int | None, limit: int = 100) -> list[dict]:
        q = "SELECT r.*, u.username AS owner FROM runs r JOIN users u ON u.id = r.owner_id"
        args: tuple = ()
        if owner_id is not None:
            q += " WHERE r.owner_id = ?"
            args = (owner_id,)
        q += " ORDER BY r.created_at DESC LIMIT ?"
        with self.connect() as c:
            rows = c.execute(q, (*args, limit)).fetchall()
        return [_run_row(r) for r in rows]

    def mark_orphan_runs(self) -> None:
        """Runs left 'running'/'queued' by a previous server process can no longer be controlled."""
        with self.connect() as c:
            c.execute(
                "UPDATE runs SET status = 'interrupted', ended_at = ? "
                "WHERE status IN ('queued', 'running', 'paused')",
                (time.time(),),
            )


def _run_row(row: sqlite3.Row) -> dict:
    d = dict(row)
    d["config"] = json.loads(d["config"])
    d["summary"] = json.loads(d["summary"]) if d.get("summary") else None
    return d
