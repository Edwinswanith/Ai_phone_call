"""Project Mira session and handoff events for the hospital dashboard."""

from collections import defaultdict
from datetime import date, datetime, time
from typing import Literal

from app.services.mira_appointments import MiraError
from app.services.mira_dataset import KOLKATA
from app.services.mira_hospital import page_rows
from app.services.mira_mongodb import Document, Documents
from app.services.phone import mask_number

CallMode = Literal["text", "voice"]
CallStatus = Literal["active", "ended", "expired"]
AssistanceStatus = Literal["open", "resolved"]
APPOINTMENT_OUTCOMES = {"book": "booked", "reschedule": "rescheduled", "cancel": "cancelled",
                        "confirm_existing": "confirmed"}


class HospitalMonitoring:
    def __init__(self, db: Documents, as_of: float, secondary: "HospitalMonitoring | None" = None):
        self.db = db
        self.as_of = as_of
        self.secondary = secondary

    def _sessions(self, sessions: list[Document]) -> list[tuple[Document, list[Document], list[Document]]]:
        ids = [row["id"] for row in sessions]
        events: dict[str, list[Document]] = defaultdict(list)
        for row in self.db.rows("tool_events", {"session_id": {"$in": ids}},
                                sort=[("happened_at", 1), ("id", 1)]):
            events[row["session_id"]].append(row)
        proposals = self.db.rows("proposals", {"session_id": {"$in": ids}, "result": {"$ne": None}})
        owners = {row["id"]: row["session_id"] for row in proposals}
        changes: dict[str, list[Document]] = defaultdict(list)
        for row in self.db.rows("appointment_events", {"proposal_id": {"$in": list(owners)}},
                                sort=[("happened_at", 1), ("id", 1)]):
            changes[owners[row["proposal_id"]]].append(row)
        patient_ids = {row["id"]: row.get("verified_patient") or row.get("booked_patient") for row in sessions}
        patients = {row["id"]: row for row in self.db.rows("patients", {
            "id": {"$in": sorted({identifier for identifier in patient_ids.values() if identifier})},
        })}
        return [(self._call(row, events[row["id"]], changes[row["id"]], patients.get(patient_ids[row["id"]])),
                 events[row["id"]], changes[row["id"]]) for row in sessions]

    def _status(self, session: Document) -> CallStatus:
        if session.get("closed_at") is not None:
            return "ended"
        return "expired" if session["expires_at"] <= self.as_of else "active"

    @staticmethod
    def _assistance(event: Document) -> bool:
        return event["tool"] == "transfer_to_receptionist" and (
            event["outcome"].startswith("simulated_") or event["outcome"] in {"transfer_requested", "emergency_guidance"}
        )

    def _call(self, session: Document, events: list[Document], changes: list[Document],
              patient: Document | None) -> Document:
        opened, ended, status = session["opened_at"], session.get("closed_at"), self._status(session)
        assistance = next((event for event in reversed(events) if self._assistance(event)), None)
        change = changes[-1] if changes else None
        if assistance and (not change or assistance["happened_at"] >= change["happened_at"]):
            outcome = "assistance"
        elif change:
            outcome = APPOINTMENT_OUTCOMES[change["operation"]]
        else:
            outcome = None if status == "active" else "no_change"
        return {
            "id": session["id"], "mode": session["mode"], "status": status,
            "channel": session.get("channel", "browser" if session["mode"] == "voice" else "text"),
            "caller": mask_number(session.get("caller_number") or "") or None,
            "opened_at": opened, "ended_at": ended,
            "duration_seconds": max(0, (self.as_of if ended is None else ended) - opened)
            if status != "expired" else None,
            "patient": {key: patient[key] for key in ("id", "name")} if patient else None,
            "outcome": outcome, "assistance_reason": session.get("handoff_reason") or (
                assistance["outcome"].removeprefix("simulated_") if assistance else None
            ),
        }

    def calls(self, mode: CallMode | None, status: CallStatus | None, first: date | None, last: date | None,
              cursor: str | None, limit: int) -> Document:
        filters: Document = {"mode": mode} if mode is not None else {"mode": {"$in": ["text", "voice"]}}
        bounds = {}
        if first is not None:
            bounds["$gte"] = datetime.combine(first, time.min, KOLKATA).timestamp()
        if last is not None:
            bounds["$lte"] = datetime.combine(last, time.max, KOLKATA).timestamp()
        if bounds:
            filters["opened_at"] = bounds
        sessions = []
        for store in (self, self.secondary):
            if store is not None:
                sessions.extend(row | {"store": store} for row in store.db.rows("sessions", filters)
                                if status is None or store._status(row) == status)
        page = page_rows(sessions, lambda row: (-row["opened_at"], row["id"]), cursor, limit,
                         (float, str))
        by_id = {}
        for store in (self, self.secondary):
            if store is not None:
                by_id.update({call["id"]: call for call, _, _ in store._sessions(
                    [row for row in page["items"] if row["store"] is store],
                )})
        page["items"] = [by_id[row["id"]] for row in page["items"]]
        return page

    def call(self, identifier: str) -> Document:
        session = self.db.one("sessions", {"id": identifier, "mode": {"$in": ["text", "voice"]}})
        if session is None:
            if self.secondary:
                return self.secondary.call(identifier)
            raise MiraError("call_not_found", "The Mira session is unavailable.", 404)
        [(call, events, changes)] = self._sessions([session])
        return call | {
            "events": [{key: row[key] for key in ("tool", "outcome", "happened_at")} for row in events],
            "appointment_ids": list(dict.fromkeys(row["appointment_id"] for row in changes)),
        }

    def assistance_requests(self, status: AssistanceStatus | None, cursor: str | None, limit: int) -> Document:
        items = self._assistance_rows()
        if self.secondary:
            items.extend(self.secondary._assistance_rows())
        items = [row for row in items if status is None or (row["resolved_at"] is None) == (status == "open")]
        return page_rows(items, lambda row: (-row["requested_at"], row["id"]), cursor, limit, (float, str))

    def _assistance_rows(self) -> list[Document]:
        events = self.db.rows("tool_events", {"tool": "transfer_to_receptionist"})
        connected = {row["session_id"]: row["happened_at"] for row in events if row["outcome"] == "reception_connected"}
        requests = {row["session_id"]: row for row in events if row["outcome"] == "transfer_requested"}
        requests.update({row["session_id"]: row for row in events if row["outcome"] == "emergency_guidance"})
        sessions = {row["id"]: row for row in self.db.rows("sessions", {"id": {
            "$in": list(requests),
        }})}
        items = [{"id": str(row["id"]), "call_id": row["session_id"],
                  "reason": row["outcome"].removeprefix("simulated_"), "requested_at": row["happened_at"],
                  "resolved_at": None, "resolved_by": None, "note": None, "callback_number": None}
                 for row in events if row["outcome"].startswith("simulated_")]
        for request in requests.values():
            session = sessions.get(request["session_id"])
            if session is None:
                continue
            emergency = request["outcome"] == "emergency_guidance"
            resolved = None if emergency else connected.get(session["id"])
            items.append({
                "id": f"phone:{request['id']}", "call_id": session["id"],
                "reason": "emergency" if emergency else session.get("handoff_reason"),
                "requested_at": request["happened_at"], "resolved_at": resolved,
                "resolved_by": "plivo" if resolved is not None else None,
                "note": "callback_requested" if session.get("callback_requested") else session.get("dial_outcome"),
                "callback_number": (session.get("callback_number") or session.get("caller_number"))
                if resolved is None else None,
            })
        return items
