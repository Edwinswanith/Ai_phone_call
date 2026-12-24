"""P0 dashboard contract tests using an isolated read-only MongoDB snapshot double."""

from contextlib import contextmanager
from datetime import datetime
from operator import ge, gt, le, ne

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.services.mira_hospital_monitoring import HospitalMonitoring
from app.services.mira_mongodb import MongoMiraRepository
from conftest import make_settings

ROOT = "/api/mira/hospital"
TOKEN = "hospital-test-operator-token-over-32-characters"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
DAY = "2026-12-24"


def ist(hour: str, day: str = DAY) -> str:
    return f"{day}T{hour}:00+05:30"


class ReadOnlyDocuments:
    def __init__(self):
        slots = [
            {"id": f"S{i}", "doctor_id": "D1", "starts_at": ist(start), "ends_at": ist(end)}
            for i, (start, end) in enumerate([("08:00", "08:30"), ("09:00", "09:30"), ("10:00", "10:30"),
                                             ("11:00", "11:30"), ("12:00", "12:30")], 1)
        ]
        slots.append({"id": "S6", "doctor_id": "D3", "starts_at": ist("12:00", "2026-12-30"),
                      "ends_at": ist("12:30", "2026-12-30")})
        self.tables = {
            "metadata": [{"_id": "repository", "schema": 1}],
            "departments": [{"id": "heart", "name": "Cardiology"}, {"id": "skin", "name": "Dermatology"}],
            "specializations": [{"id": 1, "name": "Cardiologist"}, {"id": 2, "name": "Dermatologist"}],
            "doctors": [
                {"id": doctor, "name": doctor, "department_id": department, "specialization_id": specialty}
                for doctor, department, specialty in [("D1", "heart", 1), ("D2", "heart", 1),
                                                      ("D3", "skin", 2), ("D4", "skin", 2)]
            ],
            "doctor_schedules": [
                {"doctor_id": doctor, "weekday": weekday, "opens": "08:00", "closes": "13:00"}
                for doctor, weekday in [("D1", 3), ("D2", 3), ("D3", 3), ("D4", 2)]
            ],
            "doctor_unavailability": [
                {"doctor_id": "D1", "starts_at": ist("08:30"), "ends_at": ist("10:30"), "reason": "Meeting"},
                {"doctor_id": "D2", "starts_at": ist("00:00"), "ends_at": ist("00:00", "2026-12-25"),
                 "reason": "Leave"},
            ],
            "appointment_slots": slots,
            "patients": [{"id": "P1", "name": "Anita Rao"}, {"id": "P2", "name": "Ravi Shah"}],
            "appointments": [
                {"id": identifier, "version": 2, "patient_id": patient, "slot_id": slot, "status": status}
                for identifier, patient, slot, status in [
                    (18, "P1", "S1", "cancelled"), (2, "P2", "S2", "booked"),
                    (3, "P1", "S4", "confirmed"), (4, "P2", "S2", "cancelled"), (5, "P2", "S6", "booked"),
                ]
            ],
            "appointment_events": [
                {"id": 1, "appointment_id": 3, "patient_id": "P1", "operation": "reschedule",
                 "old_slot": "S1", "new_slot": "S4",
                 "happened_at": 100},
                {"id": 2, "appointment_id": 3, "patient_id": "P1", "operation": "confirm_existing", "old_slot": "S4",
                 "new_slot": "S4", "source": "staff", "actor": "operator", "happened_at": 101},
            ],
            "sessions": [], "proposals": [], "tool_events": [],
        }

    def rows(self, name, filters=None, *, sort=None, limit=0):
        def matches(row):
            for field, condition in (filters or {}).items():
                value = row.get(field)
                if not isinstance(condition, dict):
                    if value != condition:
                        return False
                    continue
                for operation, target in condition.items():
                    compare = {"$gte": ge, "$gt": gt, "$lte": le, "$ne": ne, "$in": lambda a, b: a in b}[operation]
                    if not compare(value, target):
                        return False
            return True

        rows = [row for row in self.tables[name] if matches(row)]
        for key, direction in reversed(sort or []):
            rows.sort(key=lambda row: row[key], reverse=direction < 0)
        return rows[:limit] if limit else rows

    def one(self, name, filters):
        return next(iter(self.rows(name, filters)), None)


@pytest.fixture
def hospital(tmp_path, monkeypatch):
    settings = make_settings(conversation_operator_token=TOKEN, mira_mongodb_uri="mongodb://127.0.0.1:1",
                             conversation_session_db=str(tmp_path / "sessions.sqlite3"))
    app = create_app(settings)
    documents = ReadOnlyDocuments()
    repo = app.state.mira_repository
    assert isinstance(repo, MongoMiraRepository)
    repo.clock = lambda: datetime.fromisoformat(ist("11:30")).timestamp()

    @contextmanager
    def atomic(*, write=False):
        assert not write
        yield documents

    monkeypatch.setattr(repo, "_atomic", atomic)
    with TestClient(app, base_url="https://127.0.0.1", client=("127.0.0.1", 50000)) as client:
        yield client, documents


def test_every_hospital_route_checks_operator_and_origin(hospital):
    client, _ = hospital
    paths = ["/me", f"/overview?date={DAY}", f"/calendar?from={DAY}&to={DAY}", "/appointments", "/appointments/3",
             "/calls", "/calls/session", "/assistance-requests", "/patients", "/patients/P1", "/activity"]
    for path in paths:
        assert client.get(ROOT + path).json()["detail"]["code"] == "operator_required"
        response = client.get(ROOT + path, headers=AUTH | {"Origin": "https://other.example"})
        assert response.status_code == 403
        assert response.json()["detail"]["code"] == "forbidden"
    origin = "http://127.0.0.1:5173"
    assert client.post("/api/operator/session", headers=AUTH | {"Origin": origin,
                       "X-AiraLexo-Request": "dashboard"}).status_code == 200
    profile = client.get(ROOT + "/me", headers={"Origin": origin})
    assert profile.json()["role"] == "operator"
    assert profile.json()["storage"] == "mongodb"
    assert profile.headers["Cache-Control"] == "private, no-store"


def test_calendar_and_overview_use_identical_occupancy_rules(hospital):
    client, _ = hospital
    overview = client.get(ROOT + "/overview", params={"date": DAY}, headers=AUTH).json()
    assert overview["slots"] == {"total": 5, "available": 1, "occupied": 2, "blocked": 1, "elapsed": 1}
    assert overview["appointments"] == {"total": 4, "booked": 1, "confirmed": 1, "cancelled": 2}
    assert {row["id"]: row["state"] for row in overview["doctors"]} == {
        "D1": "available", "D2": "on_leave", "D3": "full", "D4": "not_working",
    }
    assert overview["doctors"][0]["next_available_at"] == ist("12:00")
    calendar = client.get(ROOT + "/calendar", params={"from": DAY, "to": DAY, "department": "heart"},
                          headers=AUTH).json()
    assert [row["id"] for row in calendar["doctors"]] == ["D1", "D2"]
    assert [row["state"] for row in calendar["slots"]] == ["elapsed", "occupied", "blocked", "occupied", "available"]
    assert [row["appointment"]["status"] for row in calendar["slots"] if row["appointment"]] == ["booked", "confirmed"]
    assert {row["doctor_id"] for row in calendar["unavailability"]} == {"D1", "D2"}
    assert calendar["doctors"][0]["working_hours"] == [{"weekday": 3, "opens": "08:00", "closes": "13:00"}]
    week = client.get(ROOT + "/calendar", params={"from": DAY, "to": "2026-12-30", "doctor_id": "D3"},
                      headers=AUTH).json()
    assert [row["id"] for row in week["slots"]] == ["S6"]
    assert client.get(ROOT + f"/calendar?from={DAY}&to=2026-12-31", headers=AUTH).status_code == 422


def test_appointments_paginate_ties_and_filter_by_search_and_slot_day(hospital):
    client, _ = hospital
    first = client.get(ROOT + "/appointments", params={"from": DAY, "to": DAY, "limit": 2}, headers=AUTH).json()
    assert first["total"] == 4
    assert [row["id"] for row in first["items"]] == [18, 2]
    last = client.get(ROOT + "/appointments", params={"from": DAY, "to": DAY, "limit": 2,
                      "cursor": first["next_cursor"]}, headers=AUTH).json()
    assert last["total"] == 4
    assert [row["id"] for row in last["items"]] == [4, 3]
    assert last["next_cursor"] is None
    for query, expected in [({"q": "ANITA"}, [18, 3]), ({"q": "p2", "status": "booked"}, [2, 5]),
                            ({"q": "18"}, [18]), ({"department": "heart", "doctor_id": "D1", "patient_id": "P1"},
                                                 [18, 3])]:
        response = client.get(ROOT + "/appointments", params=query, headers=AUTH).json()
        assert [row["id"] for row in response["items"]] == expected
    for query, code in [({"cursor": "not-valid!"}, "invalid_cursor"), ({"limit": 101}, "invalid_request"),
                        ({"from": "2026-12-25", "to": DAY}, "invalid_date_range")]:
        response = client.get(ROOT + "/appointments", params=query, headers=AUTH)
        assert response.status_code == 422
        assert response.json()["detail"]["code"] == code


def test_appointment_history_and_missing_database(hospital):
    client, documents = hospital
    appointment = client.get(ROOT + "/appointments/3", headers=AUTH).json()
    assert appointment["patient"] == {"id": "P1", "name": "Anita Rao"}
    assert appointment["doctor"]["department"] == "Cardiology"
    assert appointment["history"] == [
        {"id": 1, "appointment_id": 3, "operation": "reschedule", "source": "mira", "actor": None,
         "old_starts_at": ist("08:00"), "new_starts_at": ist("11:00"), "happened_at": 100},
        {"id": 2, "appointment_id": 3, "operation": "confirm_existing", "source": "staff", "actor": "operator",
         "old_starts_at": ist("11:00"), "new_starts_at": ist("11:00"), "happened_at": 101},
    ]
    assert client.get(ROOT + "/appointments/99", headers=AUTH).json()["detail"]["code"] == "appointment_unavailable"
    documents.tables["metadata"].clear()
    response = client.get(ROOT + "/appointments", headers=AUTH)
    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "mira_database_unavailable"


def test_hospital_does_not_use_simulator_sqlite_fallback(tmp_path):
    app = create_app(make_settings(conversation_operator_token=TOKEN, mira_mongodb_uri=None,
                                   conversation_session_db=str(tmp_path / "sessions.sqlite3")))
    with TestClient(app, base_url="http://localhost", client=("127.0.0.1", 50000)) as client:
        response = client.get(ROOT + "/appointments", headers=AUTH)
    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "mira_database_unavailable"


def test_call_outcomes_require_a_committed_change_or_recorded_handoff(hospital):
    client, documents = hospital
    now = datetime.fromisoformat(ist("11:30")).timestamp()
    documents.tables["sessions"] = [
        {"id": identifier, "mode": mode, "verified_patient": patient, "opened_at": now + opened,
         "closed_at": now + closed if closed is not None else None, "expires_at": now + expires,
         "owner": "private-owner"}
        for identifier, mode, patient, opened, closed, expires in [
            ("active", "voice", None, -20, None, 40), ("assistance", "voice", "P1", -60, -30, 100),
            ("change", "voice", "P1", -300, -239, 50), ("expired", "text", None, -600, None, -1),
        ]
    ]
    documents.tables["appointment_events"][0].update(proposal_id="accepted", happened_at=now - 250)
    documents.tables["sessions"][1].update(channel="phone", caller_number="+919876543210",
                                          handoff_reason="caller_requested", callback_requested=True)
    documents.tables["proposals"] = [
        {"id": "accepted", "session_id": "change", "result": {"outcome": "committed"}},
        {"id": "pending", "session_id": "active", "result": None},
    ]
    documents.tables["tool_events"] = [
        {"id": 9, "session_id": "assistance", "tool": "transfer_to_receptionist",
         "outcome": "simulated_caller_requested", "happened_at": now - 48},
        {"id": 10, "session_id": "active", "tool": "prepare_booking",
         "outcome": "readback_pending", "happened_at": now - 10},
    ]
    params = {"mode": "voice", "from": DAY, "to": DAY, "limit": 2}
    first = client.get(ROOT + "/calls", params=params, headers=AUTH).json()
    assert first["total"] == 3
    assert [(row["status"], row["outcome"], row["duration_seconds"]) for row in first["items"]] == [
        ("active", None, 20), ("ended", "assistance", 30),
    ]
    assert first["items"][0]["channel"] == "browser"
    assert first["items"][0]["caller"] is None
    assert first["items"][1]["channel"] == "phone"
    assert first["items"][1]["caller"] == "+9198•••••210"
    second = client.get(ROOT + "/calls", params=params | {"cursor": first["next_cursor"]}, headers=AUTH).json()
    assert second["items"][0]["outcome"] == "rescheduled"
    detail = client.get(ROOT + "/calls/change", headers=AUTH).json()
    assert detail["duration_seconds"] == 61
    assert detail["appointment_ids"] == [3]
    assert detail["patient"] == {"id": "P1", "name": "Anita Rao"}
    assert "owner" not in detail
    expired = client.get(ROOT + "/calls", params={"status": "expired"}, headers=AUTH).json()["items"][0]
    assert expired["duration_seconds"] is None and expired["outcome"] == "no_change"
    queue = client.get(ROOT + "/assistance-requests?status=open", headers=AUTH).json()
    assert queue["items"] == [{"id": "9", "call_id": "assistance", "reason": "caller_requested",
                               "requested_at": now - 48, "resolved_at": None, "resolved_by": None, "note": None,
                               "callback_number": None}]
    assert client.get(ROOT + "/assistance-requests?status=resolved", headers=AUTH).json()["total"] == 0
    assert client.get(ROOT + "/calls/missing", headers=AUTH).status_code == 404


def test_real_assistance_queue_distinguishes_connected_and_callback():
    documents = ReadOnlyDocuments()
    documents.tables["sessions"] = [
        {"id": "s1", "handoff_reason": "caller_requested", "dial_outcome": "reception_connected"},
        {"id": "s2", "handoff_reason": "provider_unavailable", "dial_outcome": "reception_no-answer",
         "callback_requested": True},
    ]
    documents.tables["tool_events"] = [
        {"id": 1, "session_id": "s1", "tool": "transfer_to_receptionist", "outcome": "transfer_requested",
         "happened_at": 100},
        {"id": 2, "session_id": "s1", "tool": "transfer_to_receptionist", "outcome": "reception_connected",
         "happened_at": 110},
        {"id": 3, "session_id": "s2", "tool": "transfer_to_receptionist", "outcome": "transfer_requested",
         "happened_at": 120},
    ]
    read = HospitalMonitoring(documents, 150)
    [open_request] = read.assistance_requests("open", None, 50)["items"]
    [resolved_request] = read.assistance_requests("resolved", None, 50)["items"]
    assert open_request["call_id"] == "s2" and open_request["note"] == "callback_requested"
    assert resolved_request["call_id"] == "s1" and resolved_request["resolved_at"] == 110


def test_patient_records_and_activity_derive_only_from_appointment_and_verification_events(hospital):
    client, documents = hospital
    documents.tables["sessions"] = [{"id": "s1", "verified_patient": "P1"}, {"id": "s2", "verified_patient": None}]
    documents.tables["tool_events"] = [
        {"session_id": "s1", "tool": "verify_patient", "outcome": "verified", "happened_at": 101},
        {"session_id": "s1", "tool": "verify_patient", "outcome": "code_not_accepted", "happened_at": 199},
        {"session_id": "s2", "tool": "verify_patient", "outcome": "verified", "happened_at": 220},
    ]
    patients = client.get(ROOT + "/patients", params={"limit": 1}, headers=AUTH).json()
    assert patients["total"] == 2
    assert patients["items"] == [{"id": "P1", "name": "Anita Rao", "phone_number": None, "booking_status": "past",
                                  "appointment_type": "Cardiologist", "next_appointment_at": None}]
    next_page = client.get(ROOT + "/patients", params={"cursor": patients["next_cursor"]}, headers=AUTH).json()
    assert next_page["items"][0]["next_appointment_at"] == ist("12:00", "2026-12-30")
    p1 = client.get(ROOT + "/patients/P1", headers=AUTH).json()
    assert p1["last_verified_at"] == 101
    assert [row["id"] for row in p1["past"]] == [3, 18]
    p2 = client.get(ROOT + "/patients/P2", headers=AUTH).json()
    assert p2["last_verified_at"] is None
    assert [row["id"] for row in p2["upcoming"]] == [5]
    feed = client.get(ROOT + "/activity?limit=1", headers=AUTH).json()
    assert feed["items"][0]["source"] == "staff"
    second = client.get(ROOT + "/activity", params={"cursor": feed["next_cursor"]}, headers=AUTH).json()
    assert second["items"][0] == {
        "id": 1, "appointment_id": 3, "operation": "reschedule", "source": "mira", "actor": None,
        "patient": {"id": "P1", "name": "Anita Rao"}, "doctor": {"id": "D1", "name": "D1"},
        "old_starts_at": ist("08:00"), "new_starts_at": ist("11:00"), "happened_at": 100,
    }
