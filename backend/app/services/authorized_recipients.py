"""Private recipient authorization registry for both call modes."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from uuid import uuid4

_RECIPIENT_COLUMNS = "id, number, confirmed_at, prior_recording_consent_at, prior_recording_consent_reference"


@dataclass(frozen=True)
class AuthorizedRecipient:
    id: str
    number: str
    confirmed_at: str | None
    prior_recording_consent_at: str | None = None
    prior_recording_consent_reference: str | None = None


class AuthorizedRecipients:
    def __init__(self, path: Path, initial_numbers: set[str]):
        self.path = path
        self._initial_numbers = sorted(initial_numbers)
        self._initialized = False
        self._initialize_lock = Lock()
        self._revocation_lock = Lock()
        self._unpersisted_revocations: set[str] = set()

    def _connect(self) -> sqlite3.Connection:
        if not self._initialized:
            with self._initialize_lock:
                if not self._initialized:
                    self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                    with closing(sqlite3.connect(self.path)) as db, db:
                        db.execute("BEGIN IMMEDIATE")
                        db.execute(
                            "CREATE TABLE IF NOT EXISTS recipients ("
                            "id TEXT PRIMARY KEY NOT NULL, number TEXT UNIQUE NOT NULL, confirmed_at TEXT)"
                        )
                        version = db.execute("PRAGMA user_version").fetchone()[0]
                        if version == 0:
                            db.executemany("INSERT INTO recipients (id, number) VALUES (?, ?)",
                                           ((str(uuid4()), number) for number in self._initial_numbers))
                            # An empty registry after removal is also an initialized registry.
                        if version < 2:
                            db.execute("ALTER TABLE recipients ADD COLUMN prior_recording_consent_at TEXT")
                            db.execute("ALTER TABLE recipients ADD COLUMN prior_recording_consent_reference TEXT")
                            db.execute("PRAGMA user_version = 2")
                    self._initialized = True
        return sqlite3.connect(self.path)

    def list(self) -> list[AuthorizedRecipient]:
        with closing(self._connect()) as db:
            rows = db.execute(f"SELECT {_RECIPIENT_COLUMNS} FROM recipients ORDER BY number").fetchall()
        return [AuthorizedRecipient(*row) for row in rows]

    def contains(self, number: str) -> bool:
        with closing(self._connect()) as db:
            return db.execute("SELECT 1 FROM recipients WHERE number = ?", (number,)).fetchone() is not None

    def add(self, number: str) -> AuthorizedRecipient | None:
        recipient = AuthorizedRecipient(str(uuid4()), number, datetime.now(UTC).isoformat(timespec="seconds"))
        with closing(self._connect()) as db, db:
            result = db.execute(
                "INSERT INTO recipients (id, number, confirmed_at) VALUES (?, ?, ?) ON CONFLICT(number) DO NOTHING",
                (recipient.id, recipient.number, recipient.confirmed_at),
            )
        return recipient if result.rowcount else None

    def remove(self, recipient_id: str) -> None:
        with closing(self._connect()) as db, db:
            db.execute("DELETE FROM recipients WHERE id = ?", (recipient_id,))

    def prior_recording_consent(self, number: str) -> str | None:
        with self._revocation_lock, closing(self._connect()) as db:
            if number in self._unpersisted_revocations:
                return None
            row = db.execute("SELECT prior_recording_consent_at, prior_recording_consent_reference "
                             "FROM recipients WHERE number = ?", (number,)).fetchone()
        return row[0] if row and row[0] and (row[1] or "").strip() else None

    def record_prior_consent(self, recipient_id: str, reference: str) -> AuthorizedRecipient | None:
        recorded_at = datetime.now(UTC).isoformat(timespec="microseconds")
        with self._revocation_lock, closing(self._connect()) as db:
            with db:
                db.execute("UPDATE recipients SET prior_recording_consent_at = ?, prior_recording_consent_reference = ? WHERE id = ?",
                           (recorded_at, reference, recipient_id))
                row = db.execute(f"SELECT {_RECIPIENT_COLUMNS} FROM recipients WHERE id = ?", (recipient_id,)).fetchone()
            if row:
                self._unpersisted_revocations.discard(row[1])
        return AuthorizedRecipient(*row) if row else None

    def clear_prior_consent(self, *, number: str | None = None, recipient_id: str | None = None) -> None:
        with self._revocation_lock:
            if number:
                self._unpersisted_revocations.add(number)
            with closing(self._connect()) as db, db:
                db.execute("UPDATE recipients SET prior_recording_consent_at = NULL, prior_recording_consent_reference = NULL "
                           "WHERE number = ? OR id = ?", (number, recipient_id))
            if number:
                self._unpersisted_revocations.discard(number)
