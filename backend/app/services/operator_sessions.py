"""Persist revocable operator sessions without storing browser credentials."""

from __future__ import annotations

import hmac
import re
import secrets
import sqlite3
import time
from contextlib import closing
from pathlib import Path


class OperatorSessions:
    def __init__(self, path: Path, lifetime_seconds: int):
        self.path = path
        self.lifetime_seconds = lifetime_seconds

    @staticmethod
    def _digest(session_id: str, operator_secret: bytes) -> bytes:
        # Changing the operator token makes all previous session IDs unusable.
        return hmac.digest(operator_secret, b"airalexo-operator-session\x00" + session_id.encode(), "sha256")

    def create(self, operator_secret: bytes) -> tuple[str, int]:
        session_id = secrets.token_urlsafe(32)
        now = int(time.time())
        expires_at = now + self.lifetime_seconds
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS sessions (digest BLOB PRIMARY KEY, expires_at INTEGER NOT NULL)")
            db.execute("DELETE FROM sessions WHERE expires_at <= ?", (now,))
            db.execute("INSERT INTO sessions VALUES (?, ?)", (self._digest(session_id, operator_secret), expires_at))
        return session_id, expires_at

    def expires_at(self, session_id: str, operator_secret: bytes) -> int | None:
        if not re.fullmatch(r"[A-Za-z0-9_-]{43}", session_id) or not self.path.is_file():
            return None
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute(
                "SELECT expires_at FROM sessions WHERE digest = ? AND expires_at > ?",
                (self._digest(session_id, operator_secret), int(time.time())),
            ).fetchone()
        return row[0] if row else None

    def revoke(self, session_id: str, operator_secret: bytes) -> None:
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("DELETE FROM sessions WHERE digest = ?", (self._digest(session_id, operator_secret),))
