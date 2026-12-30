"""MongoDB persistence for Mira's fictional hospital."""

from __future__ import annotations

import hmac
import secrets
import sqlite3
import time
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from datetime import datetime
from pathlib import Path
from threading import Lock
from typing import Any
from unicodedata import normalize
from uuid import uuid4

from pymongo import MongoClient, ReturnDocument
from pymongo.client_session import ClientSession
from pymongo.collection import Collection
from pymongo.database import Database
from pymongo.errors import PyMongoError, ServerSelectionTimeoutError
from pymongo.read_concern import ReadConcern
from pymongo.write_concern import WriteConcern

from app.services.mira_appointments import (
    MiraError, OPERATION_TOOL_NAMES, PROPOSAL_SECONDS, SESSION_SECONDS, VERIFICATION_ATTEMPTS,
    VERIFICATION_SECONDS, SqliteMiraRepository,
)
from app.services.mira_dataset import KOLKATA, seed

PERMANENT = ("departments", "specializations", "doctors", "doctor_schedules", "doctor_unavailability",
             "appointment_slots", "patients", "appointments", "appointment_events")
TRANSIENT = ("sessions", "challenges", "proposals", "tool_events")
Document = dict[str, Any]


def phone_name_key(name: str) -> str:
    return " ".join(normalize("NFKC", name).replace("’", "'").replace(".", "").casefold().split())


class Documents:
    def __init__(self, database: Database, session: ClientSession | None, prefix: str):
        self.database, self.session, self.prefix = database, session, prefix

    def collection(self, name: str) -> Collection:
        return self.database[self.prefix + name]

    def one(self, name: str, filters: Document) -> Document | None:
        return self.collection(name).find_one(filters, {"_id": 0}, session=self.session)

    def rows(self, name: str, filters: Document | None = None, *,
             sort: list[tuple[str, int]] | None = None, limit: int = 0) -> list[Document]:
        return list(self.collection(name).find(filters or {}, {"_id": 0}, sort=sort, limit=limit,
                                               session=self.session))

    def add(self, name: str, document: Document) -> None:
        self.collection(name).insert_one(dict(document), session=self.session)

    def update(self, name: str, filters: Document, **fields: Any) -> None:
        self.collection(name).update_one(filters, {"$set": fields}, session=self.session)

    def remove(self, name: str, filters: Document) -> None:
        self.collection(name).delete_many(filters, session=self.session)

    def next_id(self, name: str) -> int:
        return self.collection("metadata").find_one_and_update(
            {"_id": "repository"}, {"$inc": {name: 1}}, return_document=ReturnDocument.AFTER, session=self.session,
        )[name]


class MongoMiraRepository:
    def __init__(self, uri: str, database: str, sqlite_path: Path, clock: Callable[[], float] = time.time,
                 *, prefix: str = "mira_"):
        self.client = MongoClient(uri, connect=False, serverSelectionTimeoutMS=5000, timeoutMS=10000)
        self.database = self.client[database]
        self.sqlite_path, self.clock = sqlite_path, clock
        self.prefix = prefix
        self._initialized = False
        self._init_lock = Lock()

    @contextmanager
    def _atomic(self, *, write: bool = False) -> Iterator[Documents]:
        try:
            with self.client.start_session() as session:
                with session.start_transaction(read_concern=ReadConcern("snapshot"), write_concern=WriteConcern("majority")):
                    documents = Documents(self.database, session, self.prefix)
                    if write:
                        # Serialize the same cross-document invariants as SQLite BEGIN IMMEDIATE.
                        documents.collection("metadata").update_one(
                            {"_id": "repository"}, {"$inc": {"revision": 1}}, session=session,
                        )
                    yield documents
        except PyMongoError as exc:
            # An unreachable database also carries the transient label, but waiting for another change won't help.
            if not isinstance(exc, ServerSelectionTimeoutError) and (
                    getattr(exc, "code", None) == 112 or exc.has_error_label("TransientTransactionError")):
                raise MiraError("database_busy", "Another appointment change is in progress. Try again.") from None
            raise MiraError("mira_database_unavailable", "The Mira appointment database is unavailable.", 503) from None

    def _read_fixture(self, *, migrate: bool) -> dict[str, list[dict]]:
        importing = migrate and self.sqlite_path.is_file()
        if importing:
            connection = sqlite3.connect(self.sqlite_path.resolve().as_uri() + "?mode=ro", uri=True)
        else:
            connection = sqlite3.connect(":memory:")
        with closing(connection) as source:
            source.row_factory = sqlite3.Row
            if not importing:
                source.executescript(Path(__file__).with_name("mira_schema.sql").read_text(encoding="utf-8"))
                seed(source, self.clock())
            else:
                source.execute("BEGIN")
                if source.execute(
                    "SELECT 1 FROM mira_sessions WHERE closed_at IS NULL AND expires_at > ?", (self.clock(),)
                ).fetchone():
                    raise MiraError("active_simulations", "End active Mira simulations before migrating.")
            return {table: [dict(row) for row in source.execute(f"SELECT * FROM {table}")] for table in PERMANENT}

    def _load(self, db: Documents, fixture: dict[str, list[dict]]) -> None:
        for name, rows in fixture.items():
            if rows:
                db.collection(name).insert_many(rows, session=db.session)
        for name in ("appointments", "appointment_events"):
            db.update("metadata", {"_id": "repository"}, **{name: max((row["id"] for row in fixture[name]), default=0)})

    def initialize(self) -> None:
        with self._init_lock:
            if self._initialized:
                return
            collections = Documents(self.database, None, self.prefix)
            try:
                for name in ("departments", "specializations", "doctors", "appointment_slots", "patients",
                             "appointments", "appointment_events", "sessions", "proposals"):
                    collections.collection(name).create_index("id", unique=True)
                collections.collection("appointments").create_index(
                    "slot_id", unique=True, partialFilterExpression={"status": {"$in": ["booked", "confirmed"]}},
                )
                collections.collection("challenges").create_index("session_id", unique=True)
                collections.collection("tool_events").create_index([("session_id", 1), ("id", -1)])
                collections.collection("appointment_slots").create_index([("doctor_id", 1), ("starts_at", 1)])
            except PyMongoError:
                raise MiraError("mira_database_unavailable", "Unable to initialize the Mira appointment database.", 503) from None
            with self._atomic() as db:
                marker = db.one("metadata", {"_id": "repository"})
                if marker is not None and marker.get("schema") != 1:
                    raise MiraError("mira_database_conflict", "The MongoDB Mira schema version is unsupported.")
                if marker is None:
                    if any(db.one(name, {}) for name in (*PERMANENT, *TRANSIENT)):
                        raise MiraError("mira_database_conflict", "The MongoDB target already contains unversioned Mira data.")
                    db.add("metadata", {"_id": "repository", "schema": 1, "revision": 0, "tool_events": 0})
                    self._load(db, self._read_fixture(migrate=True))
            self._initialized = True

    @contextmanager
    def _transaction(self, *, write: bool = False) -> Iterator[Documents]:
        self.initialize()
        with self._atomic(write=write) as db:
            yield db

    @contextmanager
    def hospital_snapshot(self) -> Iterator[Documents]:
        """Read the existing hospital without creating collections or seeding data."""
        with self._atomic() as db:
            marker = db.one("metadata", {"_id": "repository"})
            if marker is None or marker.get("schema") != 1:
                raise MiraError("mira_database_unavailable", "The Mira hospital database is unavailable.", 503)
            yield db

    def _session(self, db: Documents, owner: str, session_id: str) -> Document:
        session = db.one("sessions", {"id": session_id, "owner": owner, "closed_at": None,
                                      "expires_at": {"$gt": self.clock()}})
        if session is None:
            raise MiraError("session_not_found", "This simulation is closed, expired, or unavailable.", 404)
        return session

    @staticmethod
    def _revoke(db: Documents, session_id: str, now: float) -> None:
        db.collection("proposals").update_many(
            {"session_id": session_id, "result": None, "revoked_at": None}, {"$set": {"revoked_at": now}},
            session=db.session,
        )

    def _record(self, db: Documents, session_id: str, tool: str, outcome: str) -> None:
        db.add("tool_events", {"id": db.next_id("tool_events"), "session_id": session_id, "tool": tool,
                               "outcome": outcome, "happened_at": self.clock()})

    def start(self, owner: str, *, mode: str = "text") -> str:
        if mode not in {"text", "voice"}:
            raise ValueError("Unsupported Mira simulation mode")
        with self._transaction(write=True) as db:
            now, session_id = self.clock(), uuid4().hex
            db.add("sessions", {"id": session_id, "owner": owner, "agent_id": "mira", "mode": mode,
                                "opened_at": now, "expires_at": now + SESSION_SECONDS, "closed_at": None,
                                "verified_patient": None, "generation": 0})
            return session_id

    def close(self, owner: str, session_id: str) -> None:
        with self._transaction(write=True) as db:
            self._session(db, owner, session_id)
            now = self.clock()
            self._revoke(db, session_id, now)
            db.remove("challenges", {"session_id": session_id})
            db.update("sessions", {"id": session_id}, closed_at=now)

    def reset(self) -> None:
        with self._transaction(write=True) as db:
            if db.one("sessions", {"closed_at": None, "expires_at": {"$gt": self.clock()}}):
                raise MiraError("active_simulations", "End all active Mira simulations before resetting the demo.")
            for table in (*PERMANENT, *TRANSIENT):
                db.remove(table, {})
            self._load(db, self._read_fixture(migrate=False))

    def _directory(self, db: Documents) -> list[Document]:
        departments = {row["id"]: row["name"] for row in db.rows("departments")}
        specialties = {row["id"]: row["name"] for row in db.rows("specializations")}
        return [{"id": row["id"], "name": row["name"], "department_id": row["department_id"],
                 "department": departments[row["department_id"]], "specialization": specialties[row["specialization_id"]]}
                for row in db.rows("doctors", sort=[("name", 1)])]

    def directory(self, query: str = "", department: str | None = None) -> list[dict]:
        with self._transaction() as db:
            return [row for row in self._directory(db)
                    if (department is None or row["department_id"] == department)
                    and all(term in " ".join(row.values()).casefold() for term in query.casefold().split())]

    def catalog(self) -> dict:
        with self._transaction() as db:
            return {name: db.rows(name, sort=[("name", 1)]) for name in ("departments", "specializations")}

    def doctor(self, doctor_id: str) -> dict:
        with self._transaction() as db:
            doctor = next((row for row in self._directory(db) if row["id"] == doctor_id), None)
            if not doctor:
                raise MiraError("doctor_not_found", "No matching demo doctor.", 404)
            schedule = db.rows("doctor_schedules", {"doctor_id": doctor_id}, sort=[("weekday", 1)])
            return {**doctor, "working_hours": [{key: row[key] for key in ("weekday", "opens", "closes")}
                                               for row in schedule]}

    def slots(self, doctor_id: str, date: str | None = None) -> list[dict]:
        with self._transaction() as db:
            doctor = db.one("doctors", {"id": doctor_id})
            if not doctor:
                raise MiraError("doctor_not_found", "No matching demo doctor.", 404)
            slots = db.rows("appointment_slots", {"doctor_id": doctor_id,
                            "starts_at": {"$gt": datetime.fromtimestamp(self.clock(), KOLKATA).isoformat()}},
                            sort=[("starts_at", 1)])
            occupied = {row["slot_id"] for row in db.rows("appointments", {"status": {"$ne": "cancelled"}})}
            unavailable = db.rows("doctor_unavailability", {"doctor_id": doctor_id})
            return [{**slot, "doctor": doctor["name"]} for slot in slots
                    if (date is None or slot["starts_at"][:10] == date) and slot["id"] not in occupied
                    and not any(row["starts_at"] < slot["ends_at"] and row["ends_at"] > slot["starts_at"]
                                for row in unavailable)]

    def demo_patients(self) -> list[dict]:
        with self._transaction() as db:
            return db.rows("patients", sort=[("id", 1)])

    def _challenge(self, db: Documents, session_id: str) -> Document | None:
        return db.one("challenges", {"session_id": session_id, "consumed_at": None,
                                     "expires_at": {"$gt": self.clock()}, "attempts": {"$lt": VERIFICATION_ATTEMPTS}})

    def initiate_verification(self, owner: str, session_id: str, patient_id: str) -> None:
        with self._transaction(write=True) as db:
            session, now = self._session(db, owner, session_id), self.clock()
            if session["verified_patient"] is not None:
                raise MiraError("already_verified", "Start a new simulation to switch patients.")
            existing = db.one("challenges", {"session_id": session_id})
            if existing and (existing["created_at"] + 30 > now or
                             (existing["attempts"] >= VERIFICATION_ATTEMPTS and existing["expires_at"] > now)):
                raise MiraError("verification_retry_later", "Wait before requesting another demo code.", 429)
            if not db.one("patients", {"id": patient_id}):
                raise MiraError("demo_patient_not_found", "Select a fictional patient from the dashboard.", 404)
            identifier, code = uuid4().hex, f"{secrets.randbelow(1_000_000):06d}"
            db.remove("challenges", {"session_id": session_id})
            db.add("challenges", {"id": identifier, "session_id": session_id, "patient_id": patient_id,
                                 "code_digest": SqliteMiraRepository._code_digest(identifier, code), "code": code,
                                 "created_at": now, "expires_at": now + VERIFICATION_SECONDS,
                                 "attempts": 0, "consumed_at": None})
            self._record(db, session_id, "initiate_patient_verification", "code_sent_to_simulated_inbox")

    def inbox(self, owner: str, session_id: str) -> dict | None:
        with self._transaction() as db:
            self._session(db, owner, session_id)
            challenge = self._challenge(db, session_id)
            return {key: challenge[key] for key in ("patient_id", "expires_at", "code")} if challenge else None

    def verify(self, owner: str, session_id: str, code: str) -> bool:
        with self._transaction(write=True) as db:
            self._session(db, owner, session_id)
            challenge = self._challenge(db, session_id)
            accepted = bool(challenge and hmac.compare_digest(
                challenge["code_digest"], SqliteMiraRepository._code_digest(challenge["id"], code)))
            if accepted:
                db.update("challenges", {"id": challenge["id"]}, consumed_at=self.clock(), code=None)
                db.update("sessions", {"id": session_id}, verified_patient=challenge["patient_id"])
            elif challenge:
                attempts = challenge["attempts"] + 1
                db.update("challenges", {"id": challenge["id"]}, attempts=attempts,
                          code=challenge["code"] if attempts < VERIFICATION_ATTEMPTS else None)
            self._record(db, session_id, "verify_patient", "verified" if accepted else "code_not_accepted")
            return accepted

    def _slot(self, db: Documents, slot_id: str | None) -> Document:
        slot = db.one("appointment_slots", {"id": slot_id})
        if not slot:
            raise MiraError("slot_not_found", "The selected slot does not exist.", 404)
        return {**slot, "doctor": db.one("doctors", {"id": slot["doctor_id"]})["name"]}

    def _appointment_details(self, db: Documents, row: Document) -> Document:
        slot = self._slot(db, row["slot_id"])
        return {**{key: row[key] for key in ("id", "status", "version", "slot_id")},
                **{key: slot[key] for key in ("doctor_id", "doctor", "starts_at", "ends_at")}}

    def _appointment(self, db: Documents, patient: str, appointment_id: int) -> Document:
        row = db.one("appointments", {"patient_id": patient, "id": appointment_id})
        if not row:
            raise MiraError("appointment_not_found", "No matching appointment for the verified patient.", 404)
        return self._appointment_details(db, row)

    def _can_access_appointment(self, db: Documents, session: Document, row: Document) -> bool:
        if session.get("channel") != "phone":
            return True
        # Older appointments may only have contact details on their patient record.
        patient = db.one("patients", {"id": row["patient_id"]}) or {}
        number = row.get("phone_number", patient.get("phone_number"))
        name = row.get("patient_name", patient.get("name"))
        return bool(number and number == session.get("caller_number") and name
                    and phone_name_key(name) == session.get("verified_phone_name"))

    def _session_appointment(self, db: Documents, session: Document, patient: str, identifier: int) -> Document:
        row = db.one("appointments", {"patient_id": patient, "id": identifier})
        if not row or not self._can_access_appointment(db, session, row):
            raise MiraError("appointment_not_found", "No matching appointment for the verified patient.", 404)
        return self._appointment_details(db, row)

    def appointments(self, owner: str, session_id: str) -> list[dict]:
        with self._transaction() as db:
            session = self._session(db, owner, session_id)
            patient = SqliteMiraRepository._patient(session)
            rows = [self._appointment_details(db, row) for row in db.rows("appointments", {"patient_id": patient})
                    if self._can_access_appointment(db, session, row)]
            return sorted(rows, key=lambda row: (row["starts_at"], row["id"]))

    def history(self, owner: str, session_id: str) -> list[dict]:
        with self._transaction() as db:
            session = self._session(db, owner, session_id)
            patient = SqliteMiraRepository._patient(session)
            allowed = {row["id"] for row in db.rows("appointments", {"patient_id": patient})
                       if self._can_access_appointment(db, session, row)} if session.get("channel") == "phone" else None
            return [{key: row[key] for key in ("appointment_id", "operation", "old_slot", "new_slot", "happened_at")}
                    for row in db.rows("appointment_events", {"patient_id": patient}, sort=[("id", -1)])
                    if allowed is None or row["appointment_id"] in allowed]

    _slot_label = staticmethod(SqliteMiraRepository._slot_label)
    _readback = SqliteMiraRepository._readback

    def snapshot(self, owner: str, session_id: str) -> dict:
        with self._transaction() as db:
            session = self._session(db, owner, session_id)
            proposal = db.one("proposals", {"session_id": session_id, "expires_at": {"$gt": self.clock()},
                                           "revoked_at": None, "result": None})
            events = db.rows("tool_events", {"session_id": session_id}, sort=[("id", -1)], limit=40)
            return {**{key: session[key] for key in ("id", "agent_id", "mode", "expires_at", "verified_patient")},
                    "verification_pending": self._challenge(db, session_id) is not None,
                    "pending": self._readback(db, proposal) if proposal else None,
                    "tool_events": [{key: row[key] for key in ("tool", "outcome", "happened_at")} for row in events]}

    def record(self, owner: str, session_id: str, tool: str, outcome: str) -> None:
        with self._transaction(write=True) as db:
            self._session(db, owner, session_id)
            self._record(db, session_id, tool, outcome)

    def _require_available(self, db: Documents, slot: Document, now: float) -> None:
        if (datetime.fromisoformat(slot["starts_at"]).timestamp() <= now
                or db.one("appointments", {"slot_id": slot["id"], "status": {"$ne": "cancelled"}})
                or db.one("doctor_unavailability", {"doctor_id": slot["doctor_id"],
                                                     "starts_at": {"$lt": slot["ends_at"]},
                                                     "ends_at": {"$gt": slot["starts_at"]}})):
            raise MiraError("slot_unavailable", "That slot is unavailable. Choose another time.")

    def prepare(self, owner: str, session_id: str, operation: str, *, slot_id: str | None,
                appointment_id: int | None) -> dict:
        with self._transaction(write=True) as db:
            now, session = self.clock(), self._session(db, owner, session_id)
            patient = SqliteMiraRepository._patient(session)
            if operation not in OPERATION_TOOL_NAMES or (
                (operation in {"book", "reschedule"}) != (slot_id is not None)
                or (operation != "book") != (appointment_id is not None)
            ):
                raise MiraError("invalid_operation", "Select the relevant appointment and slot.", 422)
            appointment = self._session_appointment(db, session, patient, appointment_id) if appointment_id is not None else None
            if appointment and (appointment["status"] == "cancelled"
                                or (operation == "confirm_existing" and appointment["status"] == "confirmed")
                                or datetime.fromisoformat(appointment["starts_at"]).timestamp() <= now):
                raise MiraError("appointment_unavailable", "This appointment cannot be changed.")
            original = appointment["slot_id"] if appointment else None
            target = self._slot(db, slot_id or original)
            if operation in {"book", "reschedule"}:
                self._require_available(db, target, now)
            return self._prepare_readback(db, session, patient, operation, target["id"], now, appointment)

    def _prepare_readback(self, db: Documents, session: Document, patient: str | None, operation: str,
                          slot_id: str, now: float, appointment: Document | None = None,
                          phone_contact: Document | None = None) -> Document:
        session_id = session["id"]
        self._revoke(db, session_id, now)
        generation = session["generation"] + 1
        db.update("sessions", {"id": session_id}, generation=generation)
        proposal = {"id": uuid4().hex, "session_id": session_id, "patient_id": patient,
                    "operation": operation, "appointment_id": appointment["id"] if appointment else None,
                    "appointment_version": appointment["version"] if appointment else None,
                    "old_slot": appointment["slot_id"] if appointment else None,
                    "slot_id": slot_id, "generation": generation,
                    "created_at": now, "expires_at": now + PROPOSAL_SECONDS, "result": None,
                    "revoked_at": None, "acknowledged_at": None}
        if phone_contact is not None:
            proposal["phone_contact"] = phone_contact
        db.add("proposals", proposal)
        self._record(db, session_id, OPERATION_TOOL_NAMES[operation][0], "readback_pending")
        return self._readback(db, proposal)

    def _proposal(self, db: Documents, session: Document, proposal_id: str, generation: int) -> Document:
        proposal = db.one("proposals", {"id": proposal_id, "session_id": session["id"], "generation": generation})
        phone_booking = bool(proposal and proposal.get("phone_contact") and proposal["operation"] == "book"
                             and session.get("channel") == "phone")
        if proposal is None or (proposal["result"] is None and
            (proposal["revoked_at"] is not None or proposal["expires_at"] <= self.clock()
             or generation != session["generation"])) or (
             not phone_booking and (not proposal["patient_id"] or proposal["patient_id"] != session.get("verified_patient"))
        ):
            raise MiraError("stale_confirmation", "That proposal expired or was replaced. Request a fresh readback.")
        return proposal

    def acknowledge(self, owner: str, session_id: str, proposal_id: str, generation: int) -> None:
        with self._transaction(write=True) as db:
            proposal = self._proposal(db, self._session(db, owner, session_id), proposal_id, generation)
            if proposal["result"] is None and proposal["acknowledged_at"] is None:
                db.update("proposals", {"id": proposal_id}, acknowledged_at=self.clock())
                self._record(db, session_id, "confirmation_readback", "acknowledged")

    def withdraw(self, owner: str, session_id: str, proposal_id: str, generation: int, outcome: str) -> None:
        with self._transaction(write=True) as db:
            proposal = self._proposal(db, self._session(db, owner, session_id), proposal_id, generation)
            if proposal["result"] is not None:
                raise MiraError("already_committed", "This appointment change already completed.")
            self._revoke(db, session_id, self.clock())
            self._record(db, session_id, "confirmation", outcome)

    def repeat_readback(self, owner: str, session_id: str, proposal_id: str, generation: int) -> None:
        with self._transaction(write=True) as db:
            proposal = self._proposal(db, self._session(db, owner, session_id), proposal_id, generation)
            if proposal["result"] is not None:
                raise MiraError("already_committed", "This appointment change already completed.")
            db.update("sessions", {"id": session_id}, generation=generation + 1)
            db.update("proposals", {"id": proposal_id}, generation=generation + 1, acknowledged_at=None)
            self._record(db, session_id, "confirmation", "clarification_needed")

    def mark_handoff(self, owner: str, session_id: str, reason: str) -> None:
        with self._transaction(write=True) as db:
            self._session(db, owner, session_id)
            self._revoke(db, session_id, self.clock())
            self._record(db, session_id, "transfer_to_receptionist", f"simulated_{reason}")

    def commit_patient_confirmation(self, owner: str, session_id: str, proposal_id: str, generation: int) -> dict:
        with self._transaction(write=True) as db:
            now, session = self.clock(), self._session(db, owner, session_id)
            proposal = self._proposal(db, session, proposal_id, generation)
            if proposal["result"] is not None:
                return proposal["result"]
            if proposal["acknowledged_at"] is None:
                raise MiraError("readback_not_acknowledged", "Read and acknowledge the proposed change before replying.")
            patient, operation, target, identifier = (proposal[key] for key in
                                                       ("patient_id", "operation", "slot_id", "appointment_id"))
            phone = session.get("channel") == "phone"
            contact = proposal.get("phone_contact") if phone and operation == "book" else None
            appointment = self._session_appointment(db, session, patient, identifier) if identifier is not None else None
            if appointment and (appointment["version"] != proposal["appointment_version"]
                                or appointment["status"] == "cancelled"
                                or datetime.fromisoformat(appointment["starts_at"]).timestamp() <= now):
                raise MiraError("appointment_changed", "The appointment changed. Review it and start again.")
            if operation in {"book", "reschedule"}:
                slot = self._slot(db, target)
                self._require_available(db, slot, now)
                if contact:
                    matches = [row for row in db.rows("patients", {"phone_number": contact["phone_number"]})
                               if phone_name_key(row["name"]) == phone_name_key(contact["name"])]
                    if len(matches) > 1:
                        raise MiraError("appointment_unavailable", "Reception can help with this booking.", 409)
                    if matches:
                        patient = matches[0]["id"]
                        if matches[0].get("booked_by_other") and not contact.get("for_other"):
                            db.update("patients", {"id": patient}, booked_by_other=False)
                    else:
                        patient = "P" + uuid4().hex[:12].upper()
                        db.add("patients", {"id": patient, "name": contact["name"],
                                            "phone_number": contact["phone_number"],
                                            **({"booked_by_other": True} if contact.get("for_other") else {})})
                for other in db.rows("appointments", {"patient_id": patient, "status": {"$ne": "cancelled"},
                                                     "id": {"$ne": identifier}}):
                    taken = self._slot(db, other["slot_id"])
                    if taken["starts_at"] < slot["ends_at"] and taken["ends_at"] > slot["starts_at"]:
                        # An unverified caller must not learn about a saved visit from this message.
                        raise MiraError("patient_schedule_conflict", "I can't book that time. Would another time suit you?"
                                        if contact and session.get("verified_patient") != patient
                                        else "The patient already has an overlapping appointment.")
            if operation == "book":
                identifier = db.next_id("appointments")
                booking = {"id": identifier, "patient_id": patient, "slot_id": target,
                           "status": "confirmed" if phone else "booked", "version": 1}
                if contact:
                    booking.update(patient_name=contact["name"], phone_number=contact["phone_number"], visit=contact.get("visit"))
                db.add("appointments", booking)
            else:
                status = "cancelled" if operation == "cancel" else (
                    "confirmed" if phone or operation == "confirm_existing" else "booked"
                )
                db.update("appointments", {"id": identifier}, status=status, slot_id=target,
                          version=appointment["version"] + 1)
            db.add("appointment_events", {"id": db.next_id("appointment_events"), "appointment_id": identifier,
                                           "patient_id": patient, "proposal_id": proposal_id, "operation": operation,
                                           "old_slot": proposal["old_slot"], "new_slot": None if operation == "cancel"
                                           else target, "happened_at": now})
            result = {"operation": operation, "outcome": "committed", "proposal_id": proposal_id,
                      "appointment": self._appointment(db, patient, identifier)}
            db.update("proposals", {"id": proposal_id}, result=result)
            if phone and operation == "book":
                db.update("sessions", {"id": session_id}, booked_patient=patient, phone_booking_completed=True)
            self._record(db, session_id, OPERATION_TOOL_NAMES[operation][1], "committed")
            return result
