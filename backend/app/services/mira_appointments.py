"""SQLite implementation of the Mira appointment repository."""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import sqlite3
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from threading import Lock
from uuid import uuid4

from app.services.mira_dataset import KOLKATA, seed

SESSION_SECONDS = 45 * 60
PROPOSAL_SECONDS = 120
VERIFICATION_SECONDS = 300
VERIFICATION_ATTEMPTS = 5
OPERATION_TOOL_NAMES = {
    "book": ("prepare_booking", "confirm_booking"),
    "reschedule": ("prepare_rescheduling", "confirm_rescheduling"),
    "cancel": ("prepare_cancellation", "confirm_cancellation"),
    "confirm_existing": ("prepare_existing_confirmation", "confirm_existing_appointment"),
}

DIRECTORY = """
SELECT d.id, d.name, d.department_id, dept.name AS department, s.name AS specialization
FROM doctors d JOIN departments dept ON dept.id = d.department_id
JOIN specializations s ON s.id = d.specialization_id
"""
SLOT_DETAILS = """
SELECT s.id, s.doctor_id, d.name AS doctor, s.starts_at, s.ends_at
FROM appointment_slots s JOIN doctors d ON d.id = s.doctor_id
"""
APPOINTMENT_DETAILS = """
SELECT a.id, a.status, a.version, a.slot_id, d.id AS doctor_id, d.name AS doctor, s.starts_at, s.ends_at
FROM appointments a JOIN appointment_slots s ON s.id = a.slot_id JOIN doctors d ON d.id = s.doctor_id
"""


class MiraError(Exception):
    def __init__(self, code: str, message: str, status: int = 409):
        super().__init__(message)
        self.code = code
        self.status = status


class SqliteMiraRepository:
    def __init__(self, path: Path, clock: Callable[[], float] = time.time):
        self.path = path
        self.clock = clock
        self._init_lock = Lock()
        self._initialized = False

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        try:
            yield db
        finally:
            db.close()

    def _initialize(self) -> None:
        with self._init_lock:
            if self._initialized:
                return
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self._connection() as db:
                db.executescript(Path(__file__).with_name("mira_schema.sql").read_text(encoding="utf-8"))
                db.execute("BEGIN IMMEDIATE")
                if "mode" not in {column["name"] for column in db.execute("PRAGMA table_info(mira_sessions)")}:
                    db.execute("ALTER TABLE mira_sessions ADD COLUMN mode TEXT NOT NULL DEFAULT 'text' "
                               "CHECK (mode IN ('text', 'voice'))")
                if db.execute("SELECT 1 FROM departments LIMIT 1").fetchone() is None:
                    seed(db, self.clock())
                db.commit()
            self._initialized = True

    @contextmanager
    def _transaction(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        self._initialize()
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db
            db.commit()

    @staticmethod
    def _session(db: sqlite3.Connection, owner: str, session_id: str, now: float) -> sqlite3.Row:
        row = db.execute(
            "SELECT * FROM mira_sessions WHERE id = ? AND owner = ? AND closed_at IS NULL AND expires_at > ?",
            (session_id, owner, now),
        ).fetchone()
        if row is None:
            raise MiraError("session_not_found", "This simulation is closed, expired, or unavailable.", 404)
        return row

    @staticmethod
    def _patient(session: sqlite3.Row) -> str:
        if session["verified_patient"] is None:
            raise MiraError("verification_required", "Verify the fictional patient first.", 403)
        return session["verified_patient"]

    @staticmethod
    def _revoke(db: sqlite3.Connection, session_id: str, now: float) -> None:
        db.execute(
            "UPDATE appointment_proposals SET revoked_at = ? WHERE session_id = ? AND result IS NULL "
            "AND revoked_at IS NULL", (now, session_id),
        )

    @staticmethod
    def _record(db: sqlite3.Connection, session_id: str, tool: str, outcome: str, now: float) -> None:
        db.execute("INSERT INTO mira_tool_events(session_id, tool, outcome, happened_at) VALUES (?, ?, ?, ?)",
                   (session_id, tool, outcome, now))

    def start(self, owner: str, *, mode: str = "text") -> str:
        session_id = uuid4().hex
        with self._transaction(write=True) as db:
            now = self.clock()
            db.execute(
                "INSERT INTO mira_sessions(id, agent_id, owner, opened_at, expires_at, mode) "
                "VALUES (?, 'mira', ?, ?, ?, ?)", (session_id, owner, now, now + SESSION_SECONDS, mode),
            )
        return session_id

    def close(self, owner: str, session_id: str) -> None:
        with self._transaction(write=True) as db:
            now = self.clock()
            self._session(db, owner, session_id, now)
            self._revoke(db, session_id, now)
            db.execute("DELETE FROM verification_challenges WHERE session_id = ?", (session_id,))
            db.execute("UPDATE mira_sessions SET closed_at = ? WHERE id = ?", (now, session_id))

    def reset(self) -> None:
        with self._transaction(write=True) as db:
            now = self.clock()
            active = db.execute(
                "SELECT 1 FROM mira_sessions WHERE closed_at IS NULL AND expires_at > ? LIMIT 1", (now,),
            ).fetchone()
            if active:
                raise MiraError("active_simulations", "End all active Mira simulations before resetting the demo.")
            for table in (
                "appointment_events", "mira_tool_events", "appointment_proposals", "mira_sessions",
                "appointments", "patients", "appointment_slots", "doctor_unavailability",
                "doctor_schedules", "doctors", "specializations", "departments",
            ):
                db.execute(f"DELETE FROM {table}")
            seed(db, now)

    def directory(self, query: str = "", department: str | None = None) -> list[dict]:
        with self._transaction() as db:
            rows = db.execute(DIRECTORY + " ORDER BY d.name").fetchall()
        terms = query.casefold().split()
        return [
            dict(row) for row in rows if (department is None or row["department_id"] == department)
            and all(term in " ".join(row).casefold() for term in terms)
        ]

    def catalog(self) -> dict:
        with self._transaction() as db:
            return {
                "departments": [dict(row) for row in db.execute("SELECT * FROM departments ORDER BY name")],
                "specializations": [dict(row) for row in db.execute("SELECT * FROM specializations ORDER BY name")],
            }

    def doctor(self, doctor_id: str) -> dict:
        with self._transaction() as db:
            row = db.execute(DIRECTORY + " WHERE d.id = ?", (doctor_id,)).fetchone()
            if row is None:
                raise MiraError("doctor_not_found", "No matching demo doctor.", 404)
            return {
                **dict(row),
                "working_hours": [dict(schedule) for schedule in db.execute(
                    "SELECT weekday, opens, closes FROM doctor_schedules WHERE doctor_id = ? ORDER BY weekday",
                    (doctor_id,),
                )],
            }

    def slots(self, doctor_id: str, date: str | None = None) -> list[dict]:
        with self._transaction() as db:
            self._require_doctor(db, doctor_id)
            now = datetime.fromtimestamp(self.clock(), KOLKATA).isoformat()
            return [dict(row) for row in db.execute(
                SLOT_DETAILS + " WHERE s.doctor_id = ? AND s.starts_at > ? "
                "AND (? IS NULL OR substr(s.starts_at, 1, 10) = ?) "
                "AND NOT EXISTS (SELECT 1 FROM appointments a WHERE a.slot_id = s.id AND a.status <> 'cancelled') "
                "AND NOT EXISTS (SELECT 1 FROM doctor_unavailability u WHERE u.doctor_id = s.doctor_id "
                "AND u.starts_at < s.ends_at AND u.ends_at > s.starts_at) ORDER BY s.starts_at",
                (doctor_id, now, date, date),
            )]

    @staticmethod
    def _require_doctor(db: sqlite3.Connection, doctor_id: str) -> None:
        if db.execute("SELECT 1 FROM doctors WHERE id = ?", (doctor_id,)).fetchone() is None:
            raise MiraError("doctor_not_found", "No matching demo doctor.", 404)

    def demo_patients(self) -> list[dict]:
        with self._transaction() as db:
            return [dict(row) for row in db.execute("SELECT id, name FROM patients ORDER BY id")]

    @staticmethod
    def _code_digest(challenge_id: str, code: str) -> str:
        return hashlib.sha256(f"{challenge_id}:{code}".encode()).hexdigest()

    def initiate_verification(self, owner: str, session_id: str, patient_id: str) -> None:
        with self._transaction(write=True) as db:
            now = self.clock()
            session = self._session(db, owner, session_id, now)
            if session["verified_patient"] is not None:
                raise MiraError("already_verified", "Start a new simulation to switch patients.")
            existing = db.execute("SELECT * FROM verification_challenges WHERE session_id = ?",
                                  (session_id,)).fetchone()
            if existing and (existing["created_at"] + 30 > now or
                             (existing["attempts"] >= VERIFICATION_ATTEMPTS and existing["expires_at"] > now)):
                raise MiraError("verification_retry_later", "Wait before requesting another demo code.", 429)
            if db.execute("SELECT 1 FROM patients WHERE id = ?", (patient_id,)).fetchone() is None:
                raise MiraError("demo_patient_not_found", "Select a fictional patient from the dashboard.", 404)
            db.execute("DELETE FROM verification_challenges WHERE session_id = ?", (session_id,))
            challenge = uuid4().hex
            code = f"{secrets.randbelow(1_000_000):06d}"
            db.execute(
                "INSERT INTO verification_challenges(id, session_id, patient_id, code_digest, created_at, expires_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (challenge, session_id, patient_id, self._code_digest(challenge, code), now, now + VERIFICATION_SECONDS),
            )
            db.execute("INSERT INTO simulation_inbox VALUES (?, ?)", (challenge, code))
            self._record(db, session_id, "initiate_patient_verification", "code_sent_to_simulated_inbox", now)

    def inbox(self, owner: str, session_id: str) -> dict | None:
        with self._transaction() as db:
            now = self.clock()
            self._session(db, owner, session_id, now)
            row = db.execute(
                "SELECT c.patient_id, c.expires_at, i.code FROM verification_challenges c "
                "JOIN simulation_inbox i ON i.challenge_id = c.id "
                "WHERE c.session_id = ? AND c.expires_at > ? AND c.consumed_at IS NULL AND c.attempts < ?",
                (session_id, now, VERIFICATION_ATTEMPTS),
            ).fetchone()
            return dict(row) if row else None

    def verify(self, owner: str, session_id: str, code: str) -> bool:
        with self._transaction(write=True) as db:
            now = self.clock()
            self._session(db, owner, session_id, now)
            challenge = db.execute(
                "SELECT * FROM verification_challenges WHERE session_id = ? AND consumed_at IS NULL "
                "AND expires_at > ? AND attempts < ?", (session_id, now, VERIFICATION_ATTEMPTS),
            ).fetchone()
            accepted = bool(challenge and hmac.compare_digest(
                challenge["code_digest"], self._code_digest(challenge["id"], code),
            ))
            if accepted:
                db.execute("UPDATE verification_challenges SET consumed_at = ? WHERE id = ?",
                           (now, challenge["id"]))
                db.execute("DELETE FROM simulation_inbox WHERE challenge_id = ?", (challenge["id"],))
                db.execute("UPDATE mira_sessions SET verified_patient = ? WHERE id = ?",
                           (challenge["patient_id"], session_id))
            elif challenge:
                db.execute("UPDATE verification_challenges SET attempts = attempts + 1 WHERE id = ?", (challenge["id"],))
                if challenge["attempts"] + 1 == VERIFICATION_ATTEMPTS:
                    db.execute("DELETE FROM simulation_inbox WHERE challenge_id = ?", (challenge["id"],))
            self._record(db, session_id, "verify_patient", "verified" if accepted else "code_not_accepted", now)
            return accepted

    def appointments(self, owner: str, session_id: str) -> list[dict]:
        with self._transaction() as db:
            patient = self._patient(self._session(db, owner, session_id, self.clock()))
            return [dict(row) for row in db.execute(
                APPOINTMENT_DETAILS + " WHERE a.patient_id = ? ORDER BY s.starts_at, a.id", (patient,),
            )]

    def history(self, owner: str, session_id: str) -> list[dict]:
        with self._transaction() as db:
            patient = self._patient(self._session(db, owner, session_id, self.clock()))
            return [dict(row) for row in db.execute(
                "SELECT appointment_id, operation, old_slot, new_slot, happened_at FROM appointment_events "
                "WHERE patient_id = ? ORDER BY id DESC", (patient,),
            )]

    def snapshot(self, owner: str, session_id: str) -> dict:
        with self._transaction() as db:
            now = self.clock()
            session = self._session(db, owner, session_id, now)
            proposal = db.execute(
                "SELECT * FROM appointment_proposals WHERE session_id = ? AND expires_at > ? "
                "AND revoked_at IS NULL AND result IS NULL", (session_id, now),
            ).fetchone()
            events = db.execute(
                "SELECT tool, outcome, happened_at FROM mira_tool_events WHERE session_id = ? ORDER BY id DESC LIMIT 40",
                (session_id,),
            ).fetchall()
            verification_pending = db.execute(
                "SELECT 1 FROM verification_challenges WHERE session_id = ? AND consumed_at IS NULL "
                "AND expires_at > ? AND attempts < ?",
                (session_id, now, VERIFICATION_ATTEMPTS),
            ).fetchone() is not None
            return {
                "id": session_id, "agent_id": session["agent_id"], "expires_at": session["expires_at"],
                "mode": session["mode"],
                "verified_patient": session["verified_patient"],
                "verification_pending": verification_pending,
                "pending": self._readback(db, proposal) if proposal else None,
                "tool_events": [dict(row) for row in events],
            }

    def record(self, owner: str, session_id: str, tool: str, outcome: str) -> None:
        with self._transaction(write=True) as db:
            now = self.clock()
            self._session(db, owner, session_id, now)
            self._record(db, session_id, tool, outcome, now)

    @staticmethod
    def _slot(db: sqlite3.Connection, slot_id: str) -> sqlite3.Row:
        slot = db.execute(SLOT_DETAILS + " WHERE s.id = ?", (slot_id,)).fetchone()
        if slot is None:
            raise MiraError("slot_not_found", "The selected slot does not exist.", 404)
        return slot

    @staticmethod
    def _appointment(db: sqlite3.Connection, patient: str, appointment_id: int) -> sqlite3.Row:
        appointment = db.execute(
            APPOINTMENT_DETAILS + " WHERE a.patient_id = ? AND a.id = ?", (patient, appointment_id),
        ).fetchone()
        if appointment is None:
            raise MiraError("appointment_not_found", "No matching appointment for the verified patient.", 404)
        return appointment

    @staticmethod
    def _require_available(db: sqlite3.Connection, slot: sqlite3.Row, now: float) -> None:
        if datetime.fromisoformat(slot["starts_at"]).timestamp() <= now or db.execute(
            "SELECT 1 FROM appointments WHERE slot_id = ? AND status <> 'cancelled' "
            "UNION ALL SELECT 1 FROM doctor_unavailability WHERE doctor_id = ? AND starts_at < ? AND ends_at > ?",
            (slot["id"], slot["doctor_id"], slot["ends_at"], slot["starts_at"]),
        ).fetchone():
            raise MiraError("slot_unavailable", "That slot is unavailable. Choose another time.")

    @staticmethod
    def _slot_label(slot: sqlite3.Row) -> str:
        start = datetime.fromisoformat(slot["starts_at"])
        return f'{slot["doctor"]} on {start:%A} {start.day} {start:%B %Y} at {start.strftime("%I:%M %p").lstrip("0")} IST'

    def _readback(self, db: sqlite3.Connection, proposal: sqlite3.Row) -> dict:
        slot = self._slot(db, proposal["slot_id"])
        label = self._slot_label(slot)
        operation = proposal["operation"]
        if operation == "reschedule":
            original = self._slot_label(self._slot(db, proposal["old_slot"]))
            question = f"Shall I move your appointment from {original} to {label}?"
        else:
            verb = {"book": "book an appointment with", "cancel": "cancel your appointment with",
                    "confirm_existing": "mark your appointment as confirmed with"}[operation]
            question = f"Shall I {verb} {label}?"
        return {
            "id": proposal["id"], "operation": operation, "generation": proposal["generation"],
            "expires_at": proposal["expires_at"], "acknowledged": proposal["acknowledged_at"] is not None,
            "appointment_id": proposal["appointment_id"], "old_slot_id": proposal["old_slot"],
            "slot": dict(slot), "readback": question,
        }

    def prepare(
        self, owner: str, session_id: str, operation: str, *, slot_id: str | None,
        appointment_id: int | None,
    ) -> dict:
        with self._transaction(write=True) as db:
            now = self.clock()
            session = self._session(db, owner, session_id, now)
            patient = self._patient(session)
            if operation not in OPERATION_TOOL_NAMES or (
                (operation in {"book", "reschedule"}) != (slot_id is not None)
                or (operation != "book") != (appointment_id is not None)
            ):
                raise MiraError("invalid_operation", "Select the relevant appointment and slot.", 422)
            appointment = self._appointment(db, patient, appointment_id) if appointment_id is not None else None
            if appointment and (
                appointment["status"] == "cancelled"
                or (operation == "confirm_existing" and appointment["status"] == "confirmed")
                or datetime.fromisoformat(appointment["starts_at"]).timestamp() <= now
            ):
                raise MiraError("appointment_unavailable", "This appointment cannot be changed.")
            old_slot = appointment["slot_id"] if appointment else None
            target_slot = slot_id or old_slot
            if target_slot is None:
                raise MiraError("invalid_operation", "Select a slot.", 422)
            slot = self._slot(db, target_slot)
            if operation in {"book", "reschedule"}:
                self._require_available(db, slot, now)
            self._revoke(db, session_id, now)
            generation = session["generation"] + 1
            db.execute("UPDATE mira_sessions SET generation = ? WHERE id = ?", (generation, session_id))
            proposal_id = uuid4().hex
            db.execute(
                "INSERT INTO appointment_proposals(id, session_id, patient_id, operation, appointment_id, "
                "appointment_version, old_slot, slot_id, generation, created_at, expires_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (proposal_id, session_id, patient, operation, appointment_id,
                 appointment["version"] if appointment else None, old_slot, target_slot, generation,
                 now, now + PROPOSAL_SECONDS),
            )
            self._record(db, session_id, OPERATION_TOOL_NAMES[operation][0], "readback_pending", now)
            proposal = db.execute("SELECT * FROM appointment_proposals WHERE id = ?", (proposal_id,)).fetchone()
            return self._readback(db, proposal)

    def _proposal(
        self, db: sqlite3.Connection, session: sqlite3.Row, proposal_id: str, generation: int, now: float,
    ) -> sqlite3.Row:
        patient = self._patient(session)
        proposal = db.execute(
            "SELECT * FROM appointment_proposals WHERE id = ? AND session_id = ? AND patient_id = ?",
            (proposal_id, session["id"], patient),
        ).fetchone()
        if proposal is None or proposal["generation"] != generation:
            raise MiraError("stale_confirmation", "That confirmation does not match this simulation's proposal.")
        if proposal["result"] is None and (
            proposal["revoked_at"] is not None or proposal["expires_at"] <= now or generation != session["generation"]
        ):
            raise MiraError("stale_confirmation", "That proposal expired or was replaced. Request a fresh readback.")
        return proposal

    def acknowledge(self, owner: str, session_id: str, proposal_id: str, generation: int) -> None:
        with self._transaction(write=True) as db:
            now = self.clock()
            session = self._session(db, owner, session_id, now)
            proposal = self._proposal(db, session, proposal_id, generation, now)
            if proposal["result"] is None and proposal["acknowledged_at"] is None:
                db.execute("UPDATE appointment_proposals SET acknowledged_at = ? WHERE id = ?", (now, proposal_id))
                self._record(db, session_id, "confirmation_readback", "acknowledged", now)

    def withdraw(
        self, owner: str, session_id: str, proposal_id: str, generation: int, outcome: str,
    ) -> None:
        with self._transaction(write=True) as db:
            now = self.clock()
            session = self._session(db, owner, session_id, now)
            proposal = self._proposal(db, session, proposal_id, generation, now)
            if proposal["result"] is not None:
                raise MiraError("already_committed", "This appointment change already completed.")
            self._revoke(db, session_id, now)
            self._record(db, session_id, "confirmation", outcome, now)

    def repeat_readback(self, owner: str, session_id: str, proposal_id: str, generation: int) -> None:
        with self._transaction(write=True) as db:
            now = self.clock()
            session = self._session(db, owner, session_id, now)
            proposal = self._proposal(db, session, proposal_id, generation, now)
            if proposal["result"] is not None:
                raise MiraError("already_committed", "This appointment change already completed.")
            next_generation = generation + 1
            db.execute("UPDATE mira_sessions SET generation = ? WHERE id = ?", (next_generation, session_id))
            db.execute("UPDATE appointment_proposals SET generation = ?, acknowledged_at = NULL WHERE id = ?",
                       (next_generation, proposal_id))
            self._record(db, session_id, "confirmation", "clarification_needed", now)

    def mark_handoff(self, owner: str, session_id: str, reason: str) -> None:
        with self._transaction(write=True) as db:
            now = self.clock()
            self._session(db, owner, session_id, now)
            self._revoke(db, session_id, now)
            self._record(db, session_id, "transfer_to_receptionist", f"simulated_{reason}", now)

    def commit_patient_confirmation(
        self, owner: str, session_id: str, proposal_id: str, generation: int,
    ) -> dict:
        """Only the trusted patient-turn handler calls this method."""
        with self._transaction(write=True) as db:
            now = self.clock()
            session = self._session(db, owner, session_id, now)
            proposal = self._proposal(db, session, proposal_id, generation, now)
            if proposal["result"] is not None:
                return json.loads(proposal["result"])
            if proposal["acknowledged_at"] is None:
                raise MiraError("readback_not_acknowledged", "Read and acknowledge the proposed change before replying.")
            patient = proposal["patient_id"]
            operation = proposal["operation"]
            target = proposal["slot_id"]
            appointment_id = proposal["appointment_id"]
            appointment = self._appointment(db, patient, appointment_id) if appointment_id is not None else None
            if appointment and (
                appointment["version"] != proposal["appointment_version"] or appointment["status"] == "cancelled"
                or datetime.fromisoformat(appointment["starts_at"]).timestamp() <= now
            ):
                raise MiraError("appointment_changed", "The appointment changed. Review it and start again.")
            slot = self._slot(db, target)
            if operation in {"book", "reschedule"}:
                self._require_available(db, slot, now)
                overlap = db.execute(
                    "SELECT 1 FROM appointments a JOIN appointment_slots s ON s.id = a.slot_id "
                    "WHERE a.patient_id = ? AND a.status <> 'cancelled' AND (? IS NULL OR a.id <> ?) "
                    "AND s.starts_at < ? AND s.ends_at > ?",
                    (patient, appointment_id, appointment_id, slot["ends_at"], slot["starts_at"]),
                ).fetchone()
                if overlap:
                    raise MiraError("patient_schedule_conflict", "The patient already has an overlapping appointment.")
            if operation == "book":
                insert = db.execute(
                    "INSERT INTO appointments(patient_id, slot_id, status) VALUES (?, ?, 'booked')", (patient, target),
                )
                appointment_id = insert.lastrowid
            else:
                status = {"cancel": "cancelled", "reschedule": "booked", "confirm_existing": "confirmed"}[operation]
                db.execute("UPDATE appointments SET slot_id = ?, status = ?, version = version + 1 WHERE id = ?",
                           (target, status, appointment_id))
            db.execute(
                "INSERT INTO appointment_events(appointment_id, patient_id, proposal_id, operation, "
                "old_slot, new_slot, happened_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (appointment_id, patient, proposal_id, operation, proposal["old_slot"],
                 None if operation == "cancel" else target, now),
            )
            result = {
                "operation": operation, "outcome": "committed", "proposal_id": proposal_id,
                "appointment": dict(self._appointment(db, patient, appointment_id)),
            }
            db.execute("UPDATE appointment_proposals SET result = ? WHERE id = ?", (json.dumps(result), proposal_id))
            self._record(db, session_id, OPERATION_TOOL_NAMES[operation][1], "committed", now)
            return result
