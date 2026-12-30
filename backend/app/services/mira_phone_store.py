"""MongoDB state for incoming calls, isolated from the simulator database."""

import re
from collections.abc import Callable
from contextlib import suppress
from copy import deepcopy
from datetime import datetime
from time import monotonic
from uuid import uuid4

from app.services.mira_appointments import MiraError
from app.services.mira_dataset import KOLKATA
from app.services.mira_mongodb import Document, Documents, MongoMiraRepository, phone_name_key


MAX_CALL_BOOKINGS = 3  # A caller may also book for a relative or a colleague.
SNAPSHOT_SECONDS = 30


class CallRepository:
    """One call's view of the repository. Every trip to the database is a silence that the caller hears.

    Only this process changes a live call, so its state is reread after each change instead of several times a turn.
    Tool events are an audit trail, so they are written together when the call ends.
    """

    READS = {"unknown_number", "directory", "doctor", "catalog", "slots", "open_slots", "known_caller", "needs_doctor", "phone_profile",
             "appointments", "history", "clock"}

    def __init__(self, repo: "MiraPhoneRepository"):
        self._repo = repo
        self._snapshot: tuple[float, dict] | None = None
        self._directory: list[dict] | None = None
        self._events: list[tuple[str, str, float]] = []

    def snapshot(self, owner: str, identifier: str) -> dict:
        if self._snapshot is None or monotonic() - self._snapshot[0] > SNAPSHOT_SECONDS:
            self._snapshot = monotonic(), self._repo.snapshot(owner, identifier)
        return deepcopy(self._snapshot[1])

    def directory(self, query: str = "", department: str | None = None) -> list[dict]:
        if query or department:
            return self._repo.directory(query, department)
        if self._directory is None:
            self._directory = self._repo.directory()
        return deepcopy(self._directory)

    def record(self, _owner: str, _identifier: str, tool: str, outcome: str) -> None:
        self._events.append((tool, outcome, self._repo.clock()))

    def flush(self, identifier: str) -> None:
        events, self._events = self._events, []
        if events:
            with suppress(MiraError):
                self._repo.record_all(identifier, events)

    def __getattr__(self, name: str):
        value = getattr(self._repo, name)
        if name in self.READS or not callable(value):
            return value

        def change(*args, **kwargs):
            self._snapshot = None
            try:
                return value(*args, **kwargs)
            finally:
                self._snapshot = None

        return change


class MiraPhoneRepository(MongoMiraRepository):
    def initialize(self) -> None:
        # Never import or seed a hospital database from a simulator.
        with self._init_lock:
            if not self._initialized:
                with self.hospital_snapshot():
                    pass
                self._initialized = True

    def reset(self) -> None:
        raise MiraError("reset_forbidden", "The hospital phone database cannot be reset.", 403)

    def _session(self, db: Documents, owner: str, identifier: str) -> Document:
        session = super()._session(db, owner, identifier)
        if session.get("media_ended"):
            raise MiraError("session_not_found", "The phone session has ended.", 404)
        return session

    def reserve(self, call_uuid: str, caller: str, seconds: int) -> tuple[Document | None, bool]:
        self.initialize()
        with self._atomic(write=True) as db:
            existing = db.one("sessions", {"provider_call_uuid": call_uuid})
            if existing:
                return existing, False
            now = self.clock()
            if db.one("sessions", {"channel": "phone", "closed_at": None, "expires_at": {"$gt": now},
                                   "dial_requested": {"$ne": True}, "$or": [
                                       {"stream_claimed": True}, {"stream_deadline": {"$gt": now}},
                                   ]}):
                return None, False
            identifier = uuid4().hex
            record = {
                "id": identifier, "owner": f"phone:{identifier}", "provider_call_uuid": call_uuid,
                "mode": "voice", "channel": "phone", "caller_number": caller or None,
                "agent_id": "mira", "opened_at": now, "closed_at": None, "expires_at": now + seconds + 25,
                "stream_deadline": now + 20, "stream_claimed": False, "handoff_reason": None,
                "verified_patient": None, "generation": 0,
            }
            db.add("sessions", record)
            return record, True

    def claim(self, identifier: str, call_uuid: str) -> Document | None:
        with self._atomic(write=True) as db:
            row = db.one("sessions", {"id": identifier, "channel": "phone", "provider_call_uuid": call_uuid,
                                      "stream_claimed": False, "closed_at": None,
                                      "stream_deadline": {"$gte": self.clock()}})
            if row:
                db.update("sessions", {"id": identifier}, stream_claimed=True)
            return row

    def _phone(self, db: Documents, call_uuid: str, identifier: str | None = None) -> Document | None:
        filters = {"channel": "phone", "provider_call_uuid": call_uuid}
        if identifier is not None:
            filters["id"] = identifier
        return db.one("sessions", filters)

    def open_slots(self, department: str | None = None) -> tuple[list[Document], list[Document]]:
        """Every doctor (in one department, if given) and all of their open times, read together."""
        with self._transaction() as db:
            doctors = {row["id"]: row for row in self._directory(db)
                       if department in {None, row["department_id"]}}
            now = datetime.fromtimestamp(self.clock(), KOLKATA).isoformat()
            chosen = {"doctor_id": {"$in": sorted(doctors)}}
            occupied = {row["slot_id"] for row in db.rows("appointments", {"status": {"$ne": "cancelled"}})}
            away = db.rows("doctor_unavailability", chosen)
            slots = [slot | {"doctor": doctors[slot["doctor_id"]]["name"]}
                     for slot in db.rows("appointment_slots", chosen | {"starts_at": {"$gt": now}})
                     if slot["id"] not in occupied and not any(
                         row["doctor_id"] == slot["doctor_id"] and row["starts_at"] < slot["ends_at"]
                         and row["ends_at"] > slot["starts_at"] for row in away)]
            return list(doctors.values()), sorted(slots, key=lambda slot: (slot["starts_at"], slot["doctor_id"]))

    def _people(self, db: Documents, session: Document) -> list[Document]:
        """Patients saved under the number that is calling."""
        caller = session.get("caller_number")
        return [row for row in db.rows("patients", {"phone_number": caller}) if row.get("name")] if caller else []

    def known_caller(self, owner: str, identifier: str) -> str | None:
        """The saved name for this number, or None when nobody or several people use it."""
        with self._transaction() as db:
            # A patient that someone else booked for isn't the person who calls from this number.
            people = [row for row in self._people(db, self._session(db, owner, identifier)) if not row.get("booked_by_other")]
            return people[0]["name"] if len(people) == 1 else None

    def unknown_number(self, owner: str, identifier: str) -> bool:
        """No patient is saved under the number that is calling, so there is no visit to look up."""
        with self._transaction() as db:
            session = self._session(db, owner, identifier)
            return bool(session.get("caller_number")) and not self._people(db, session)

    def needs_doctor(self, owner: str, identifier: str, name: str, *, greeted: bool) -> bool:
        """A one-word name proves nothing if Mira already said it, or if several people share the phone."""
        key = phone_name_key(name)
        if " " in key:
            return False
        with self._transaction() as db:
            people = self._people(db, self._session(db, owner, identifier))
            matches = [row["id"] for row in people if phone_name_key(row["name"]) == key]
            if not matches or not (greeted or len(people) > 1):
                return False
            # A visit booked on this very call is no secret from the caller. Any other visit still is.
            made_now = {row["result"]["appointment"]["id"] for row in db.rows("proposals", {"session_id": identifier, "operation": "book"})
                        if row.get("result")}
            return any(row["id"] not in made_now for row in db.rows("appointments", {"patient_id": {"$in": matches}}))

    def _names_own_doctor(self, db: Documents, patient_id: str, spoken: str) -> bool:
        def words(name: str) -> set[str]:
            return set(phone_name_key(name).split()) - {"dr"}

        doctors = {row["id"]: words(row["name"]) for row in db.rows("doctors")}
        # Every doctor name that was spoken must belong to one visit, so listing the whole directory fails.
        said = set(re.findall(r"\w+", spoken.casefold())) & set().union(*doctors.values())
        slots = [self._slot(db, row["slot_id"]) for row in db.rows("appointments", {"patient_id": patient_id})]
        return bool(said) and any(said <= doctors[slot["doctor_id"]] for slot in slots)

    def _has_visit_at(self, db: Documents, patient_id: str, moments: set[str]) -> bool:
        return any(self._slot(db, row["slot_id"])["starts_at"][:16] in moments
                   for row in db.rows("appointments", {"patient_id": patient_id}) if row["status"] in {"booked", "confirmed"})

    def save_contact(self, identifier: str, call_uuid: str, name: str) -> None:
        """Remember a first-time caller who gave a name but did not book."""
        with self._atomic(write=True) as db:
            session = self._phone(db, call_uuid, identifier)
            people = self._people(db, session) if session else []
            if same := next((row for row in people if row.get("booked_by_other") and phone_name_key(row["name"]) == phone_name_key(name)), None):
                db.update("patients", {"id": same["id"]}, booked_by_other=False)  # The patient has now called in person.
            elif session and session.get("caller_number") and all(row.get("booked_by_other") for row in people):
                db.add("patients", {"id": "P" + uuid4().hex[:12].upper(), "name": name,
                                    "phone_number": session["caller_number"]})

    def verify_phone(self, owner: str, identifier: str, name: str, doctor: str | None = None,
                     moments: set[str] | None = None) -> bool:
        """Besides the name, a second proof may be asked: the doctor, or the exact day and time ("2026-12-28T11:30")."""
        with self._transaction(write=True) as db:
            session = self._session(db, owner, identifier)
            if not (caller := session.get("caller_number")):
                return False
            key = phone_name_key(name)
            context = session | {"verified_phone_name": key}
            patients = db.rows("patients", {"phone_number": caller})
            patient_ids = [row["id"] for row in patients]
            matches = {row["id"] for row in patients if row.get("name") and phone_name_key(row["name"]) == key}
            rows = db.rows("appointments", {"$or": [{"phone_number": caller}, {"patient_id": {"$in": patient_ids}}]})
            matches.update(row["patient_id"] for row in rows if self._can_access_appointment(db, context, row))
            if len(matches) != 1 or (doctor is not None and not self._names_own_doctor(db, next(iter(matches)), doctor)):
                return False
            if moments is not None and not self._has_visit_at(db, next(iter(matches)), moments):
                return False
            db.update("sessions", {"id": identifier}, verified_patient=next(iter(matches)), verified_phone_name=key)
            self._record(db, identifier, "verify_patient", "verified")
            return True

    def phone_profile(self, owner: str, identifier: str) -> Document:
        with self._transaction() as db:
            session = self._session(db, owner, identifier)
            patient_id = session.get("verified_patient")
            if not patient_id or not (key := session.get("verified_phone_name")):
                raise MiraError("verification_required", "Please verify your name before I check your details.", 403)
            patient = db.one("patients", {"id": patient_id}) or {}
            matches = [row for row in db.rows("appointments", {"patient_id": patient_id})
                       if self._can_access_appointment(db, session, row)]
            if (patient.get("phone_number") == session.get("caller_number") and patient.get("name")
                    and phone_name_key(patient["name"]) == key):
                name = patient["name"]
            elif matches:
                name = matches[0].get("patient_name", patient.get("name"))
            else:
                return {}
            return {"name": name, "phone_ending": session["caller_number"][-4:]}

    def prepare_phone_booking(self, owner: str, identifier: str, slot_id: str, name: str,
                              callback: str | None, *, spoken_name: str | None = None,
                              for_other: bool = False, visit: Document | None = None) -> Document:
        with self._transaction(write=True) as db:
            now, session = self.clock(), self._session(db, owner, identifier)
            phone = session.get("caller_number") or callback
            if not phone:
                raise MiraError("callback_required", "Please say a callback number for this booking.", 422)
            booked = [row for row in db.rows("proposals", {"session_id": identifier, "operation": "book"}) if row.get("result")]
            if len(booked) >= MAX_CALL_BOOKINGS:
                raise MiraError("already_committed", "I can't book any more appointments on this call. Please call us again for the next one.")
            slot = self._slot(db, slot_id)
            self._require_available(db, slot, now)
            if not session.get("caller_number"):
                db.update("sessions", {"id": identifier}, callback_number=phone)
            contact = {"name": name, "phone_number": phone, "spoken_name": spoken_name or name,
                       "for_other": for_other, "visit": visit}
            people, said = self._people(db, session), phone_name_key(name).split()
            if said not in [phone_name_key(row["name"]).split() for row in people]:
                # "John" and "John Smith" on one phone are the same patient, so update that record.
                same = [row["name"] for row in people
                        if all(a == b for a, b in zip(said, phone_name_key(row["name"]).split()))]
                if len(same) > 1:
                    raise MiraError("full_name_required", "Please tell me the patient's full name.", 422)
                if same:
                    contact["name"] = same[0]
            return self._prepare_readback(db, session, None, "book", slot_id, now, phone_contact=contact)

    def _readback(self, db: Documents, proposal: Document) -> Document:
        result = super()._readback(db, proposal)
        contact = proposal.get("phone_contact")
        # Say only what the caller said, or the first name from the greeting, never the rest of a saved name.
        name = contact.get("spoken_name", contact["name"]) if contact else None
        if proposal["appointment_id"] is not None:
            appointment = db.one("appointments", {"id": proposal["appointment_id"]}) or {}
            patient = db.one("patients", {"id": proposal["patient_id"]}) or {}
            name = appointment.get("patient_name") or patient.get("name")
        if name:
            readback = result["readback"]
            result["readback"] = f"For {name}, {readback[0].lower()}{readback[1:]}"
        return result

    def save_visit_note(self, owner: str, session_id: str, appointment_id: int, visit: Document) -> None:
        """Replace the note of a visit that was booked on this same call. Nothing else about the appointment changes."""
        with self._transaction(write=True) as db:
            self._session(db, owner, session_id)
            if any((row.get("result") or {}).get("appointment", {}).get("id") == appointment_id
                   for row in db.rows("proposals", {"session_id": session_id, "operation": "book"})):
                db.update("appointments", {"id": appointment_id}, visit=visit)

    def booking_announced(self, identifier: str, call_uuid: str) -> None:
        with self._atomic(write=True) as db:
            row = self._phone(db, call_uuid, identifier)
            if row and row.get("phone_booking_completed"):
                db.update("sessions", {"id": identifier}, phone_booking_announced=True, media_ended=True)

    def mark_handoff(self, owner: str, session_id: str, reason: str, *, callback: str | None = None) -> None:
        with self._atomic(write=True) as db:
            row = self._session(db, owner, session_id)
            self._revoke(db, session_id, self.clock())
            if callback and not row.get("caller_number"):
                db.update("sessions", {"id": session_id}, callback_number=callback)
            if not row.get("handoff_reason") or reason == "emergency":
                db.update("sessions", {"id": session_id}, handoff_reason=reason)
                self._record(db, session_id, "transfer_to_receptionist", "emergency_guidance" if reason == "emergency"
                             else "transfer_requested")

    def request_reception_callback(self, owner: str, session_id: str, callback: str | None) -> None:
        with self._atomic(write=True) as db:
            row = self._session(db, owner, session_id)
            number = row.get("caller_number") or callback
            if not number:
                raise MiraError("callback_required", "What callback number should reception use?", 422)
            if row.get("handoff_reason") == "callback_requested" and row.get("callback_requested"):
                return
            self._revoke(db, session_id, self.clock())
            db.update("sessions", {"id": session_id}, handoff_reason="callback_requested",
                      callback_number=number, callback_requested=True)
            self._record(db, session_id, "transfer_to_receptionist", "transfer_requested")
            self._record(db, session_id, "request_reception_callback", "callback_requested")

    def record_all(self, identifier: str, events: list[tuple[str, str, float]]) -> None:
        with self._atomic(write=True) as db:
            for tool, outcome, happened_at in events:
                db.add("tool_events", {"id": db.next_id("tool_events"), "session_id": identifier, "tool": tool,
                                       "outcome": outcome, "happened_at": happened_at})

    def end_media(self, identifier: str, call_uuid: str, *, goodbye: bool = False) -> None:
        with self._atomic(write=True) as db:
            row = self._phone(db, call_uuid, identifier)
            if row and row.get("closed_at") is None:
                self._revoke(db, identifier, self.clock())
                db.update("sessions", {"id": identifier}, media_ended=True, **({"said_goodbye": True} if goodbye else {}))

    def continue_call(self, identifier: str, call_uuid: str, select_destination: Callable[[], str | None]
                      ) -> Document | None:
        with self._atomic(write=True) as db:
            row = self._phone(db, call_uuid, identifier)
            if not row or row.get("closed_at") is not None:
                return None
            if row.get("handoff_reason") == "callback_requested":
                return row
            if row.get("phone_booking_completed") and row.get("handoff_reason") != "emergency":
                return row
            if row.get("said_goodbye") and not row.get("handoff_reason"):
                return None  # The call is simply over. Nobody needs a transfer or a callback.
            if (not row["stream_claimed"] or row.get("media_ended")) and not row.get("handoff_reason"):
                row["handoff_reason"] = "provider_unavailable"
                db.update("sessions", {"id": identifier}, handoff_reason=row["handoff_reason"])
                self._record(db, identifier, "transfer_to_receptionist", "transfer_requested")
            if not row.get("handoff_reason"):
                return None
            if row["handoff_reason"] == "emergency":
                return row
            if row.get("dial_requested"):
                return None
            if row.get("dial_outcome"):
                return row
            destination = select_destination()
            if destination is None or destination in {row.get("caller_number"), row.get("callback_number")}:
                outcome = "reception_transfer_disabled" if destination is None else "reception_transfer_loop"
                queued = self._record_dial_outcome(db, row, outcome, missed=True)
                return row | {"dial_outcome": outcome, "callback_requested": queued}
            db.update("sessions", {"id": identifier}, dial_requested=True, expires_at=self.clock() + 650)
            return row | {"transfer_number": destination}

    def _record_dial_outcome(self, db: Documents, row: Document, outcome: str, *, missed: bool) -> bool:
        phone = row.get("callback_number") or row.get("caller_number")
        callback = bool(missed and phone)
        db.update("sessions", {"id": row["id"]}, dial_outcome=outcome, callback_requested=callback)
        self._record(db, row["id"], "transfer_to_receptionist", outcome)
        if callback:
            self._record(db, row["id"], "request_reception_callback", "callback_requested")
        return callback

    def dial_result(self, identifier: str, call_uuid: str, outcome: str, *, missed: bool) -> bool:
        with self._atomic(write=True) as db:
            row = self._phone(db, call_uuid, identifier)
            if not row or not row.get("dial_requested"):
                return False
            if row.get("dial_outcome"):
                return bool(row.get("callback_requested"))
            return self._record_dial_outcome(db, row, outcome, missed=missed)

    def call_record(self, call_uuid: str) -> Document | None:
        """Return one call with the changes that it committed, for its private call files."""
        with self._atomic() as db:
            if not (row := self._phone(db, call_uuid)):
                return None
            changes = [change["result"] for change in db.rows("proposals", {"session_id": row["id"]})
                       if change.get("result")]
            return row | {"operations": [change["operation"] for change in changes],
                          "appointment_ids": [change["appointment"]["id"] for change in changes]}

    def finish(self, call_uuid: str) -> None:
        with self._atomic(write=True) as db:
            row = self._phone(db, call_uuid)
            if row and row.get("closed_at") is None:
                db.update("sessions", {"id": row["id"]}, closed_at=self.clock())
                self._revoke(db, row["id"], self.clock())
