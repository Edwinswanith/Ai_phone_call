"""Read-only projections of the fictional hospital's MongoDB appointments."""

from __future__ import annotations

import base64
import binascii
import json
import math
from collections import Counter, defaultdict
from collections.abc import Callable
from datetime import date, datetime, time
from typing import Literal

from app.services.mira_appointments import MiraError
from app.services.mira_dataset import KOLKATA
from app.services.mira_mongodb import Document, Documents

Status = Literal["booked", "confirmed", "cancelled"]
ACTIVE_STATUSES = ["booked", "confirmed"]


def page_rows(rows: list[Document], key: Callable[[Document], tuple], cursor: str | None, limit: int,
              key_types: tuple[type, type]) -> Document:
    after = None
    if cursor is not None:
        try:
            parts = json.loads(base64.b64decode(cursor, altchars=b"-_", validate=True))
            if not isinstance(parts, list) or len(parts) != 2:
                raise ValueError
            for value, expected in zip(parts, key_types):
                if expected is float:
                    if type(value) not in (float, int) or not math.isfinite(value):
                        raise ValueError
                elif type(value) is not expected:
                    raise ValueError
            after = tuple(parts)
        except (ValueError, OverflowError):
            raise MiraError("invalid_cursor", "The list cursor is invalid.", 422) from None
    page = sorted((row for row in rows if after is None or key(row) > after), key=key)[:limit + 1]
    next_cursor = None
    if len(page) > limit:
        page.pop()
        next_cursor = base64.urlsafe_b64encode(json.dumps(key(page[-1])).encode()).decode()
    return {"items": page, "next_cursor": next_cursor, "total": len(rows)}


def _day_bounds(first: date, last: date) -> tuple[str, str]:
    return (datetime.combine(first, time.min, KOLKATA).isoformat(),
            datetime.combine(last, time.max, KOLKATA).isoformat())


def _appointment(row: Document, slot: Document, doctor: Document, patient: Document) -> Document:
    return {
        "id": row["id"], "version": row["version"], "status": row["status"],
        "patient": {key: patient[key] for key in ("id", "name")},
        "doctor": {key: doctor[key] for key in ("id", "name", "department_id", "department")},
        "appointment_type": doctor["specialization"],
        "slot_id": slot["id"], "starts_at": slot["starts_at"], "ends_at": slot["ends_at"],
    }


def _booking(upcoming: list[Document], past: list[Document]) -> Document:
    """The booking to show first: the next visit, otherwise the latest earlier one."""
    row = upcoming[0] if upcoming else past[0] if past else None
    return {
        "booking_status": upcoming[0]["status"] if upcoming else "past" if past else "none",
        "appointment_type": row["appointment_type"] if row else None,
        "next_appointment_at": upcoming[0]["starts_at"] if upcoming else None,
    }


def _event(row: Document, slots: dict[str, Document]) -> Document:
    return {
        **{key: row[key] for key in ("id", "appointment_id", "operation", "happened_at")},
        "source": row.get("source", "mira"), "actor": row.get("actor"),
        "old_starts_at": slots.get(row.get("old_slot"), {}).get("starts_at"),
        "new_starts_at": slots.get(row.get("new_slot"), {}).get("starts_at"),
    }


def _cursor_key(cursor: str) -> tuple[str, int]:
    try:
        start, identifier = json.loads(base64.b64decode(cursor, altchars=b"-_", validate=True))
        if not isinstance(start, str) or type(identifier) is not int or identifier < 1:
            raise ValueError
        parsed = datetime.fromisoformat(start)
        if parsed.isoformat() != start or parsed.utcoffset() != parsed.replace(tzinfo=KOLKATA).utcoffset():
            raise ValueError
        return start, identifier
    except (ValueError, TypeError, binascii.Error):
        raise MiraError("invalid_cursor", "The appointment cursor is invalid.", 422) from None


def _covered(start: str, end: str, intervals: list[Document]) -> bool:
    for interval in intervals:
        if interval["starts_at"] <= start < interval["ends_at"]:
            start = interval["ends_at"]
            if start >= end:
                return True
    return False


class HospitalRead:
    """Build dashboard responses in a single read-only MongoDB snapshot."""

    def __init__(self, db: Documents, as_of: float):
        self.db = db
        self.as_of = as_of

    def _doctors(self, department: str | None = None, doctor_id: str | None = None) -> dict[str, Document]:
        filters = {key: value for key, value in (("department_id", department), ("id", doctor_id))
                   if value is not None}
        doctors = self.db.rows("doctors", filters, sort=[("name", 1), ("id", 1)])
        departments = {row["id"]: row["name"] for row in self.db.rows("departments")}
        specialties = {row["id"]: row["name"] for row in self.db.rows("specializations")}
        return {
            row["id"]: {"id": row["id"], "name": row["name"], "department_id": row["department_id"],
                        "department": departments[row["department_id"]],
                        "specialization": specialties[row["specialization_id"]]}
            for row in doctors
        }

    def _window(self, first: date, last: date, doctors: dict[str, Document]) -> tuple[
        list[Document], list[Document], list[Document], list[Document]
    ]:
        start, end = _day_bounds(first, last)
        scope = {"doctor_id": {"$in": list(doctors)}}
        order = [("starts_at", 1), ("doctor_id", 1)]
        slots = self.db.rows("appointment_slots", scope | {"starts_at": {"$gte": start, "$lte": end}}, sort=order)
        unavailable = self.db.rows("doctor_unavailability", scope | {
            "starts_at": {"$lte": end}, "ends_at": {"$gt": start},
        }, sort=order)
        schedules = self.db.rows("doctor_schedules", scope, sort=[("weekday", 1), ("opens", 1)])
        appointments = self.db.rows("appointments", {"slot_id": {"$in": [row["id"] for row in slots]}})
        return slots, unavailable, schedules, appointments

    def _slot_states(self, slots: list[Document], unavailable: list[Document],
                     appointments: list[Document]) -> list[tuple[Document, str, Document | None]]:
        occupied = {row["slot_id"]: row for row in appointments if row["status"] in ACTIVE_STATUSES}
        blocks: dict[str, list[Document]] = defaultdict(list)
        for row in unavailable:
            blocks[row["doctor_id"]].append(row)
        now = datetime.fromtimestamp(self.as_of, KOLKATA).isoformat()
        results = []
        for slot in slots:
            appointment = occupied.get(slot["id"])
            if appointment:
                state = "occupied"
            elif any(block["starts_at"] < slot["ends_at"] and block["ends_at"] > slot["starts_at"]
                     for block in blocks[slot["doctor_id"]]):
                state = "blocked"
            elif slot["starts_at"] <= now:
                state = "elapsed"
            else:
                state = "available"
            results.append((slot, state, appointment))
        return results

    def _patients(self, ids: set[str]) -> dict[str, Document]:
        return {row["id"]: row for row in self.db.rows("patients", {"id": {"$in": sorted(ids)}})}

    def overview(self, day: date) -> Document:
        doctors = self._doctors()
        slots, unavailable, schedules, appointments = self._window(day, day, doctors)
        states = self._slot_states(slots, unavailable, appointments)
        availability = Counter(state for _, state, _ in states)
        status = Counter(row["status"] for row in appointments)
        next_slots = {}
        for slot, state, _ in states:
            if state == "available":
                next_slots.setdefault(slot["doctor_id"], slot["starts_at"])
        doctor_states = []
        for doctor in doctors.values():
            identifier = doctor["id"]
            hours = [row for row in schedules if row["doctor_id"] == identifier and row["weekday"] == day.weekday()]
            blocks = [row for row in unavailable if row["doctor_id"] == identifier]
            next_slot = next_slots.get(identifier)
            if next_slot:
                state = "available"
            elif hours and all(_covered(
                datetime.combine(day, time.fromisoformat(row["opens"]), KOLKATA).isoformat(),
                datetime.combine(day, time.fromisoformat(row["closes"]), KOLKATA).isoformat(), blocks,
            ) for row in hours):
                state = "on_leave"
            elif hours:
                state = "full"
            else:
                state = "not_working"
            doctor_states.append({"id": identifier, "name": doctor["name"], "state": state,
                                  "next_available_at": next_slot})
        return {
            "date": day.isoformat(), "as_of": self.as_of,
            "slots": {"total": len(slots), **{state: availability[state] for state in
                                             ("available", "occupied", "blocked", "elapsed")}},
            "appointments": {"total": len(appointments), **{state: status[state] for state in
                                                            ("booked", "confirmed", "cancelled")}},
            "doctors": doctor_states,
        }

    def calendar(self, first: date, last: date, department: str | None, doctor_id: str | None) -> Document:
        doctors = self._doctors(department, doctor_id)
        slots, unavailable, schedules, appointments = self._window(first, last, doctors)
        hours: dict[str, list[Document]] = defaultdict(list)
        for row in schedules:
            hours[row["doctor_id"]].append({key: row[key] for key in ("weekday", "opens", "closes")})
        patients = self._patients({row["patient_id"] for row in appointments if row["status"] in ACTIVE_STATUSES})
        return {
            "as_of": self.as_of,
            "doctors": [{key: doctor[key] for key in ("id", "name", "department_id", "specialization")}
                        | {"working_hours": hours[doctor["id"]]} for doctor in doctors.values()],
            "slots": [
                {key: slot[key] for key in ("id", "doctor_id", "starts_at", "ends_at")}
                | {"state": state, "appointment": (
                    _appointment(row, slot, doctors[slot["doctor_id"]], patients[row["patient_id"]]) if row else None
                )} for slot, state, row in self._slot_states(slots, unavailable, appointments)
            ],
            "unavailability": [
                {key: row[key] for key in ("doctor_id", "starts_at", "ends_at", "reason")}
                | {"id": row.get("id", f"{row['doctor_id']}:{row['starts_at']}")} for row in unavailable
            ],
        }

    def appointments(self, *, query: str, status: Status | None, department: str | None,
                     doctor_id: str | None, patient_id: str | None, first: date | None, last: date | None,
                     cursor: str | None, limit: int) -> Document:
        after = _cursor_key(cursor) if cursor is not None else None
        doctors = self._doctors(department, doctor_id)
        filters = {key: value for key, value in (("status", status), ("patient_id", patient_id)) if value is not None}
        rows = self.db.rows("appointments", filters)
        bounds = {}
        if first is not None:
            bounds["$gte"] = _day_bounds(first, first)[0]
        if last is not None:
            bounds["$lte"] = _day_bounds(last, last)[1]
        slot_filter = {"id": {"$in": [row["slot_id"] for row in rows]}, "doctor_id": {"$in": list(doctors)}}
        if bounds:
            slot_filter["starts_at"] = bounds
        slots = {row["id"]: row for row in self.db.rows("appointment_slots", slot_filter)}
        rows = [row for row in rows if row["slot_id"] in slots]
        patients = self._patients({row["patient_id"] for row in rows})
        term = query.strip().casefold()
        rows = [row for row in rows if not term or any(term in value for value in (
            patients[row["patient_id"]]["name"].casefold(), row["patient_id"].casefold(), str(row["id"]),
        ))]

        def start_key(row: Document) -> tuple[str, int]:
            return slots[row["slot_id"]]["starts_at"], row["id"]

        total = len(rows)
        page = sorted((row for row in rows if after is None or start_key(row) > after), key=start_key)[:limit + 1]
        next_cursor = None
        if len(page) > limit:
            page.pop()
            next_cursor = base64.urlsafe_b64encode(json.dumps(start_key(page[-1])).encode()).decode()
        items = []
        for row in page:
            slot = slots[row["slot_id"]]
            items.append(_appointment(row, slot, doctors[slot["doctor_id"]], patients[row["patient_id"]]))
        return {"items": items, "next_cursor": next_cursor, "total": total}

    def appointment(self, identifier: int) -> Document:
        row = self.db.one("appointments", {"id": identifier})
        if row is None:
            raise MiraError("appointment_unavailable", "The appointment is unavailable.", 404)
        events = self.db.rows("appointment_events", {"appointment_id": identifier},
                              sort=[("happened_at", 1), ("id", 1)])
        slot_ids = {row["slot_id"]}
        slot_ids.update(event[key] for event in events for key in ("old_slot", "new_slot") if event.get(key))
        slots = {slot["id"]: slot for slot in self.db.rows("appointment_slots", {"id": {"$in": sorted(slot_ids)}})}
        slot = slots[row["slot_id"]]
        doctor = self._doctors(doctor_id=slot["doctor_id"])[slot["doctor_id"]]
        patient = self._patients({row["patient_id"]})[row["patient_id"]]
        history = [_event(event, slots) for event in events]
        visit = row.get("visit") or {}
        # Health details are shown for the one appointment that is opened, never in lists or on the calendar.
        return _appointment(row, slot, doctor, patient) | {"history": history, "visit": {
            key: visit.get(key) for key in ("concern", "description", "duration", "notes", "recommended_department")}}

    def patients(self, query: str, cursor: str | None, limit: int) -> Document:
        term = query.strip().casefold()
        digits = "".join(filter(str.isdigit, term))
        patients = [row for row in self.db.rows("patients")
                    if not term or any(term in row[key].casefold() for key in ("name", "id"))
                    or (len(digits) >= 3 and digits in (row.get("phone_number") or ""))]
        page = page_rows(patients, lambda row: (row["name"].casefold(), row["id"]), cursor, limit, (str, str))
        visits = self._visits(page["items"])
        page["items"] = [{"id": row["id"], "name": row["name"], "phone_number": row.get("phone_number"),
                          **_booking(*visits[row["id"]])} for row in page["items"]]
        return page

    def _visits(self, patients: list[Document]) -> dict[str, tuple[list[Document], list[Document]]]:
        """Each patient's upcoming visits, soonest first, and earlier or cancelled ones, latest first."""
        people = {row["id"]: row for row in patients}
        appointments = self.db.rows("appointments", {"patient_id": {"$in": sorted(people)}})
        slots = {row["id"]: row for row in self.db.rows(
            "appointment_slots", {"id": {"$in": [row["slot_id"] for row in appointments]}},
        )}
        doctors = self._doctors() if appointments else {}
        now = datetime.fromtimestamp(self.as_of, KOLKATA).isoformat()
        visits: dict[str, tuple[list[Document], list[Document]]] = {identifier: ([], []) for identifier in people}
        for row in appointments:
            slot = slots[row["slot_id"]]
            upcoming, past = visits[row["patient_id"]]
            group = upcoming if row["status"] in ACTIVE_STATUSES and slot["starts_at"] >= now else past
            group.append(_appointment(row, slot, doctors[slot["doctor_id"]], people[row["patient_id"]]))
        for upcoming, past in visits.values():
            upcoming.sort(key=lambda row: (row["starts_at"], row["id"]))
            past.sort(key=lambda row: (row["starts_at"], row["id"]), reverse=True)
        return visits

    def patient(self, identifier: str) -> Document:
        patient = self.db.one("patients", {"id": identifier})
        if patient is None:
            raise MiraError("patient_not_found", "The patient is unavailable.", 404)
        sessions = self.db.rows("sessions", {"verified_patient": identifier})
        verification = self.db.rows("tool_events", {
            "session_id": {"$in": [row["id"] for row in sessions]}, "tool": "verify_patient", "outcome": "verified",
        }, sort=[("happened_at", -1)], limit=1)
        upcoming, past = self._visits([patient])[identifier]
        return {
            "id": patient["id"], "name": patient["name"], "phone_number": patient.get("phone_number"),
            **_booking(upcoming, past),
            "last_verified_at": verification[0]["happened_at"] if verification else None,
            "upcoming": upcoming, "past": past,
        }

    def activity(self, cursor: str | None, limit: int) -> Document:
        page = page_rows(self.db.rows("appointment_events"), lambda row: (-row["happened_at"], -row["id"]),
                         cursor, limit, (float, int))
        rows = page["items"]
        patients = self._patients({row["patient_id"] for row in rows})
        doctors = self._doctors()
        slots = {row["id"]: row for row in self.db.rows("appointment_slots", {"id": {
            "$in": sorted({row[key] for row in rows for key in ("old_slot", "new_slot") if row.get(key)}),
        }})}
        items = []
        for row in rows:
            patient = patients[row["patient_id"]]
            doctor = doctors[slots[row.get("new_slot") or row["old_slot"]]["doctor_id"]]
            items.append(_event(row, slots) | {
                "patient": {key: patient[key] for key in ("id", "name")},
                "doctor": {key: doctor[key] for key in ("id", "name")},
            })
        page["items"] = items
        return page
