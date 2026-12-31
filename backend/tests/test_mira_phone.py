"""Offline Plivo webhook, phone identity, and media bridge regressions."""

import asyncio
import base64
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from datetime import datetime
from unittest.mock import AsyncMock, Mock
from xml.etree import ElementTree

import pytest
from fastapi.testclient import TestClient
from google.genai import types
from pymongo import MongoClient
from plivo.utils.signature_v3 import construct_get_url, construct_post_url, get_signature_v3
from starlette.websockets import WebSocketDisconnect

from app.api.mira_phone import CALLBACK, MEDIA, PhoneMedia, _stream_start
from app.main import create_app
from app.services.mira_appointments import MiraError, SqliteMiraRepository
from app.services.mira_conversation import ProposalRef
from app.services.mira_gemini import function_reply
from app.services.mira_phone_store import MiraPhoneRepository
from app.services.mira_transfer_settings import validate_number
from app.voice.mira_phone_identity import PhoneGemini
from app.voice.mira_providers import MiraProviderError
from app.voice.mira_voice import MiraVoiceSession, VoiceEvent
from conftest import AUTH_TOKEN, make_settings
from test_mira_voice import NOW, conversation, new_proposal

NUMBER, RECEPTION, CALLER = "+918012345678", "+919876543210", "+919876543211"
PUBLIC = "https://phone.example.com"
CALL_ID = "c47559b5-846a-462a-8cc9-7da8c4dae78f"
SESSION = "f" * 32
FIELDS = {"CallUUID": CALL_ID, "To": NUMBER[1:], "From": CALLER, "Direction": "inbound"}
TRANSFER = "/api/mira/hospital/settings/transfer"
OPERATOR = "phone-test-operator-token-at-least-32-characters"
ORIGIN = "http://127.0.0.1:5173"


def signed(path, fields):
    url = construct_post_url(PUBLIC + path, fields).decode()
    return {"X-Plivo-Signature-V3": get_signature_v3(AUTH_TOKEN, url, "offline-nonce").decode(),
            "X-Plivo-Signature-V3-Nonce": "offline-nonce"}


class PhoneDocuments:
    def __init__(self):
        self.rows_by_name = {"sessions": [], "patients": [], "tool_events": [], "proposals": [],
                             "metadata": [{"_id": "repository", "schema": 1}],
                             "hospital_settings": [], "hospital_settings_history": [],
                             "appointments": [], "appointment_events": [], "challenges": [],
                             "doctor_unavailability": [],
                             "departments": [{"id": "general-medicine", "name": "General Medicine"}],
                             "specializations": [{"id": 1, "name": "Internal Medicine"}],
                             "doctors": [{"id": "D01", "name": "Dr Asha Demo", "department_id": "general-medicine",
                                          "specialization_id": 1}],
                             "appointment_slots": [
                                 {"id": "D01-20261224-1000", "doctor_id": "D01",
                                  "starts_at": "2026-12-24T10:00:00+05:30", "ends_at": "2026-12-24T10:30:00+05:30"},
                                 {"id": "D01-20261224-1030", "doctor_id": "D01",
                                  "starts_at": "2026-12-24T10:30:00+05:30", "ends_at": "2026-12-24T11:00:00+05:30"},
                             ]}

    @staticmethod
    def matches(row, filters):
        for key, value in filters.items():
            if key == "$or":
                if not any(PhoneDocuments.matches(row, branch) for branch in value):
                    return False
                continue
            if isinstance(value, dict):
                current = row.get(key)
                if "$gt" in value and (current is None or current <= value["$gt"]):
                    return False
                if "$gte" in value and (current is None or current < value["$gte"]):
                    return False
                if "$ne" in value and current == value["$ne"]:
                    return False
                if "$in" in value and current not in value["$in"]:
                    return False
                if "$lt" in value and (current is None or current >= value["$lt"]):
                    return False
            elif row.get(key) != value:
                return False
        return True

    def rows(self, name, filters=None, *, sort=None, limit=0):
        rows = [row.copy() for row in self.rows_by_name[name] if self.matches(row, filters or {})]
        for key, order in reversed(sort or []):
            rows.sort(key=lambda row: row[key], reverse=order < 0)
        return rows[:limit] if limit else rows

    def one(self, name, filters):
        return next(iter(self.rows(name, filters)), None)

    def add(self, name, row):
        self.rows_by_name[name].append(row.copy())

    def next_id(self, name):
        return len(self.rows_by_name[name]) + 1

    def update(self, name, filters, **changes):
        for row in self.rows_by_name[name]:
            if self.matches(row, filters):
                row.update(changes)

    def collection(self, name):
        assert name == "proposals"
        return Mock(update_many=lambda filters, fields, **_: self.update(name, filters, **fields["$set"]))

    session = None


@pytest.fixture
def phone(tmp_path, monkeypatch):
    settings = make_settings(
        mira_inbound_enabled=True, mira_inbound_routing_approved=True, mira_inbound_number=NUMBER,
        mira_reception_number=RECEPTION, mira_mongodb_uri="mongodb://127.0.0.1:1",
        mira_inbound_database="offline_phone", live_calls_enabled=False,
        public_base_url="https://other-phone.example.com", public_ws_url="wss://other-phone.example.com",
        mira_public_base_url=PUBLIC, mira_public_ws_url="wss://phone.example.com", gemini_api_key="fake-gemini",
        gemini_model="gemini-3.5-flash", mira_voice_engine="deepgram", mira_voice="flux-priya-en",
        deepgram_api_key="fake-deepgram", conversation_session_db=str(tmp_path / "sessions.sqlite3"),
        conversation_operator_token=OPERATOR,
    )
    app = create_app(settings)
    repo = app.state.mira_phone_repository
    assert isinstance(repo, MiraPhoneRepository)
    repo.clock = lambda: datetime.fromisoformat("2026-12-23T12:00:00+05:30").timestamp()
    documents = PhoneDocuments()

    @contextmanager
    def atomic(*, write=False):
        before = deepcopy(documents.rows_by_name)
        try:
            yield documents
        except Exception:
            documents.rows_by_name = before
            raise

    monkeypatch.setattr(repo, "_atomic", atomic)
    monkeypatch.setattr(app.state.mira_transfer_settings.repo, "_atomic", atomic)
    with TestClient(app, base_url="https://127.0.0.1", client=("127.0.0.1", 50000)) as client:
        yield client, repo, documents, settings


def test_answer_rejects_bad_signature_and_wrong_destination_and_is_off_by_default(phone):
    client, _, documents, settings = phone
    path = CALLBACK + "/answer"
    assert client.post(path, data=FIELDS).status_code == 403
    wrong = FIELDS | {"To": "+918011111111"}
    assert client.post(path, data=wrong, headers=signed(path, wrong)).status_code == 403
    settings.mira_inbound_enabled = False
    assert client.post(path, data=FIELDS, headers=signed(path, FIELDS)).status_code == 404
    assert documents.rows_by_name["sessions"] == []
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(MEDIA + "/" + SESSION):
            pytest.fail("Disabled inbound WebSocket accepted")


def test_duplicate_answer_busy_websocket_signature_and_single_claim(phone):
    client, repo, documents, _ = phone
    path = CALLBACK + "/answer"
    response = client.post(path, data=FIELDS, headers=signed(path, FIELDS))
    retry = client.post(path, data=FIELDS, headers=signed(path, FIELDS))
    assert response.status_code == 200 and retry.content == response.content
    xml = ElementTree.fromstring(response.content)
    assert xml.find("Stream").attrib["keepCallAlive"] == "true"
    assert xml.find("Redirect") is not None
    [call] = documents.rows_by_name["sessions"]
    assert call["channel"] == "phone"
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(MEDIA + "/" + call["id"]):
            pytest.fail("Unsigned inbound WebSocket accepted")
    assert repo.claim(call["id"], "not-the-call") is None
    assert repo.claim(call["id"], CALL_ID)
    assert repo.claim(call["id"], CALL_ID) is None
    busy = FIELDS | {"CallUUID": "another-call"}
    blocked = client.post(path, data=busy, headers=signed(path, busy))
    assert "another caller" in blocked.text
    assert ElementTree.fromstring(blocked.content).find("Stream") is None


def test_handoff_uses_configured_number_and_records_no_answer_once(phone):
    client, repo, docs, _ = phone
    call, _ = repo.reserve(CALL_ID, CALLER, 180)
    repo.claim(call["id"], CALL_ID)
    repo.mark_handoff(call["owner"], call["id"], "provider_unavailable")
    path = CALLBACK + "/continue/" + call["id"]
    redirect = client.post(path, data=FIELDS, headers=signed(path, FIELDS))
    root = ElementTree.fromstring(redirect.content)
    assert root.findtext("Dial/Number") == RECEPTION
    assert "trouble" in root.findtext("Speak")
    assert ElementTree.fromstring(client.post(path, data=FIELDS, headers=signed(path, FIELDS)).content).find("Dial") is None
    action = CALLBACK + "/dial-result/" + call["id"]
    params = {"DialStatus": "no-answer", "DialALegUUID": CALL_ID}
    for _ in range(2):
        reply = client.post(action, data=params, headers=signed(action, params))
        assert "requested a callback" in reply.text
    assert [row["outcome"] for row in docs.rows_by_name["tool_events"]].count("callback_requested") == 1
    hangup = CALLBACK + "/hangup"
    assert client.post(hangup, data=FIELDS, headers=signed(hangup, FIELDS)).status_code == 204
    assert docs.rows_by_name["sessions"][0]["closed_at"] is not None


def _operator_dashboard(client):
    headers = {"Origin": ORIGIN, "X-AiraLexo-Request": "dashboard"}
    assert client.post("/api/operator/session",
                       headers=headers | {"Authorization": f"Bearer {OPERATOR}"}).status_code == 200
    return headers


@pytest.mark.parametrize("typed, saved", [
    ("9876543210", "+919876543210"), ("98765 43210", "+919876543210"), ("09876543210", "+919876543210"),
    ("919876543210", "+919876543210"), ("+91 98765-43210", "+919876543210"), ("0091 9876543210", "+919876543210"),
    ("9198765432", "+919198765432"), ("022 12345678", "+912212345678"), (None, None),
])
def test_the_country_code_is_added_once(typed, saved):
    assert validate_number(typed) == saved


def test_transfer_setting_auth_seed_versions_null_and_audit(phone):
    client, _, docs, settings = phone
    settings.mira_inbound_enabled = False
    assert client.get(TRANSFER).status_code == 401
    headers = _operator_dashboard(client)
    seed = client.get(TRANSFER, headers=headers)
    assert seed.json() == {"number": RECEPTION, "version": 0, "updated_at": None, "updated_by": None}
    assert seed.headers["Cache-Control"] == "private, no-store"
    assert client.put(TRANSFER, headers={"Origin": ORIGIN}, json={"number": None, "version": 0}).status_code == 403
    assert client.put(TRANSFER, headers=headers | {"Origin": "https://other.example"},
                      json={"number": None, "version": 0}).status_code == 403
    for number in ["987654321", "98765432101", "0123456789", "+91+919876543210", "+919198765432100", "98765abcde", "",
                   "+441234567890", "+910123456789", 919876543210]:
        result = client.put(TRANSFER, headers=headers, json={"number": number, "version": 0})
        assert result.status_code == 422 and result.json()["detail"]["code"] == "invalid_number"
    for own in (NUMBER, NUMBER[3:]):
        loop = client.put(TRANSFER, headers=headers, json={"number": own, "version": 0})
        assert loop.status_code == 422 and loop.json()["detail"]["code"] == "transfer_loop"
    landline = "+912212345678"
    saved = client.put(TRANSFER, headers=headers, json={"number": landline, "version": 0}).json()
    assert saved["number"] == landline and saved["version"] == 1 and saved["updated_by"] == "operator"
    stale = client.put(TRANSFER, headers=headers, json={"number": None, "version": 0})
    assert stale.status_code == 409 and stale.json()["detail"]["code"] == "settings_changed"
    disabled = client.put(TRANSFER, headers=headers, json={"number": None, "version": 1}).json()
    assert disabled["number"] is None and disabled["version"] == 2
    assert client.get(TRANSFER, headers=headers).json() == disabled
    assert [(row["old_number"], row["new_number"], row["who"]) for row in docs.rows_by_name[
        "hospital_settings_history"
    ]] == [(RECEPTION, landline, "operator"), (landline, None, "operator")]
    assert not docs.rows_by_name["sessions"]


@pytest.mark.parametrize("destination", ["+912212345678", CALLER, None])
def test_handoff_reads_current_number_and_records_callback_without_dial_when_blocked(phone, destination):
    client, repo, docs, _ = phone
    call, _ = repo.reserve(CALL_ID, CALLER, 180)
    repo.claim(call["id"], CALL_ID)
    repo.mark_handoff(call["owner"], call["id"], "caller_requested")
    headers = _operator_dashboard(client)
    assert client.put(TRANSFER, headers=headers, json={"number": destination, "version": 0}).status_code == 200
    path = CALLBACK + "/continue/" + call["id"]
    outcome = client.post(path, data=FIELDS, headers=signed(path, FIELDS))
    root = ElementTree.fromstring(outcome.content)
    if destination and destination != CALLER:
        assert root.findtext("Dial/Number") == destination
    else:
        assert root.find("Dial") is None and "requested a callback" in root.findtext("Speak")
        assert client.post(path, data=FIELDS, headers=signed(path, FIELDS)).text == outcome.text
        assert [row["outcome"] for row in docs.rows_by_name["tool_events"]].count("callback_requested") == 1


def test_mira_introduction_and_reception_questions_do_not_request_a_transfer(phone):
    _, repo, docs, _ = phone
    docs.rows_by_name["departments"] = [{"name": "Cardiology"}, {"name": "General Medicine"}]
    docs.rows_by_name["specializations"] = []
    call, _ = repo.reserve(CALL_ID, CALLER, 180)
    engine = PhoneGemini(repo, call)
    assert engine.greeting == "Hello, this is Mira from hospital reception. How can I help you today?"
    assert engine.identity_turn("Who am I speaking with?", True).intent == "reception_identity"
    assert "not a person" in engine.identity_turn("Am I speaking with a human?", True).reply
    assert engine.identity_turn("What departments do you have?", True) is engine.identity_turn("What's your refund policy?", True) is None
    assert not docs.rows_by_name["sessions"][0]["handoff_reason"]


def test_caller_can_queue_one_callback_without_dialling_reception(phone):
    client, repo, docs, _ = phone
    call, _ = repo.reserve(CALL_ID, CALLER, 180)
    repo.claim(call["id"], CALL_ID)
    engine = PhoneGemini(repo, call)
    assert engine.identity_turn("Could someone from there ring me in the evening?", True) is None
    assert engine._run_action("request_reception_callback", {}).intent == "phone_handoff"
    assert engine._run_action("request_reception_callback", {}).intent == "phone_handoff"
    path = CALLBACK + "/continue/" + call["id"]
    result = client.post(path, data=FIELDS, headers=signed(path, FIELDS))
    root = ElementTree.fromstring(result.content)
    assert root.find("Dial") is None and "requested a callback" in root.findtext("Speak")
    assert client.post(path, data=FIELDS, headers=signed(path, FIELDS)).text == result.text
    assert docs.rows_by_name["sessions"][0]["callback_number"] == CALLER
    assert [row["outcome"] for row in docs.rows_by_name["tool_events"]].count("callback_requested") == 1


def test_phone_acknowledgment_is_optional_and_cannot_replace_grounded_results(phone):
    _, repo, _, _ = phone
    call, _ = repo.reserve(CALL_ID, CALLER, 180)
    engine = PhoneGemini(repo, call)

    async def run():
        def plan(preface):
            response = function_reply(("get_available_slots", {"doctor_id": "D01", "date": "2026-12-24"}))
            response.candidates[0].content.parts.insert(0, types.Part.from_text(text=preface))
            return response

        engine.generate = AsyncMock(side_effect=[plan("Of course."), plan("Of course."),
                                                plan("Your appointment is already confirmed.")])
        engine.generate.timings = {}
        first = await engine.respond("What times are open tomorrow?")
        assert first.reply.startswith("Of course. ") and "10:00 AM" in first.reply
        second = await engine.respond("Could you repeat the times?")
        third = await engine.respond("Can you check the schedule again?")
        assert second.reply == third.reply
        assert "confirmed" not in third.reply and "Done" not in third.reply and "10:30 AM" in third.reply
        assert engine.generate.await_count == 3

    asyncio.run(run())


@pytest.mark.parametrize(("number", "name", "allowed"), [
    (CALLER, "Anita Rao", True), (CALLER, "Rita Thomas", False),
    ("+919876543212", "Anita Rao", False), ("", "Anita Rao", False),
])
def test_existing_appointment_requires_saved_caller_and_name(phone, number, name, allowed):
    _, repo, docs, _ = phone
    docs.add("patients", {"id": "P100", "name": "Anita Rao", "phone_number": CALLER})
    for slot_id, contact, identifier in [("D01-20261224-1000", CALLER, 1),
                                         ("D01-20261224-1030", RECEPTION, 2)]:
        docs.add("appointments", {"id": identifier, "patient_id": "P100", "slot_id": slot_id,
                 "status": "booked", "version": 1, "phone_number": contact, "patient_name": "Anita Rao"})
    call, _ = repo.reserve(CALL_ID, number, 180)
    engine = PhoneGemini(repo, call)
    assert "How can I help you today?" in engine.greeting
    assert "name" not in engine.greeting.lower()
    result, reply = engine._execute("get_patient_appointments", {})
    if not number:
        assert result["intent"] == "phone_handoff"
    else:
        assert "name" in reply
        turn = engine.identity_turn(name, True)
        if allowed:
            assert "10:00 AM" in turn.reply and "10:30 AM" not in turn.reply
            with pytest.raises(MiraError, match="No matching appointment"):
                repo.prepare(call["owner"], call["id"], "cancel", slot_id=None, appointment_id=2)
        else:
            assert turn.intent == "patient_lookup_unmatched" and "10:" not in turn.reply
    assert bool(docs.rows_by_name["sessions"][0]["verified_patient"]) is allowed


@pytest.mark.parametrize("registered", [False, True])
def test_compound_rescheduling_request_checks_records_before_planning(phone, registered):
    _, repo, docs, _ = phone
    if registered:
        docs.add("patients", {"id": "P100", "name": "Kishore", "phone_number": CALLER})
        docs.add("appointments", {"id": 1, "patient_id": "P100", "slot_id": "D01-20261224-1000",
                                 "status": "booked", "version": 1})
    call, _ = repo.reserve(CALL_ID, CALLER, 180)
    engine = PhoneGemini(repo, call)
    engine.generate = AsyncMock()

    turn = engine.identity_turn("I am a Kishore, and I need to reschedule my appointment", True)

    assert turn is not None
    if registered:
        assert "10:00 AM" in turn.reply and "What day" in turn.reply
        assert engine.state.requested_appointment == 1
    else:
        assert "couldn't match" in turn.reply and "new appointment" in turn.reply
        assert not docs.rows_by_name["patients"] and not docs.rows_by_name["appointments"]
    assert not docs.rows_by_name["proposals"]
    engine.generate.assert_not_awaited()


@pytest.mark.parametrize(("utterance", "expected", "expected_status"), [
    ("When is my next appointment?", "10:00 AM", "confirmed"),
    ("Is my booking confirmed?", "10:00 AM", "confirmed"),
    ("What is my appointment history?", "rescheduled", "December"),
    ("What phone number do you have on file for me?", "ending in", "one one"),
])
def test_phone_reads_verified_stored_information_before_replying(phone, utterance, expected, expected_status):
    _, repo, docs, _ = phone
    docs.add("patients", {"id": "P100", "name": "Kishore Rao", "phone_number": CALLER})
    docs.add("appointments", {"id": 1, "patient_id": "P100", "slot_id": "D01-20261224-1000",
                             "status": "confirmed", "version": 1})
    docs.add("appointment_events", {"id": 1, "patient_id": "P100", "appointment_id": 1,
                                    "operation": "reschedule", "old_slot": None, "new_slot": "D01-20261224-1000",
                                    "happened_at": datetime.fromisoformat("2026-12-23T15:00:00+05:30").timestamp()})
    call, _ = repo.reserve(CALL_ID, CALLER, 180)
    engine = PhoneGemini(repo, call)
    engine.generate = AsyncMock()
    first = engine.identity_turn(utterance, True)
    assert first is not None and "name" in first.reply and "10:00 AM" not in first.reply
    answer = engine.identity_turn("Kishore Rao", True)
    assert expected in answer.reply and expected_status in answer.reply
    assert CALLER not in answer.reply and not docs.rows_by_name["proposals"]
    engine.generate.assert_not_awaited()


def test_rescheduling_corrected_name_and_followup_require_acknowledged_confirmation(phone):
    _, repo, docs, _ = phone
    old_slot, new_slot = "D01-20261224-1000", "D01-20261224-1030"
    docs.add("patients", {"id": "P100", "name": "Kishore Rao", "phone_number": CALLER})
    docs.add("appointments", {"id": 1, "patient_id": "P100", "slot_id": old_slot,
                             "status": "booked", "version": 1})
    call, _ = repo.reserve(CALL_ID, CALLER, 180)
    engine = PhoneGemini(repo, call)

    assert engine.identity_turn("I am Rita and I need to move my appointment", False) is None
    assert engine.identity_turn("I am Rita and I need to move my appointment", True).intent == "patient_lookup_unmatched"
    assert "10:00 AM" in engine.identity_turn("Kishore Rao", True).reply

    async def run():
        engine.generate = AsyncMock(return_value=function_reply(("prepare_rescheduling", {
            "appointment_id": 1, "slot_id": new_slot,
        })))
        engine.generate.timings = {}
        turn = await engine.respond("The same morning at ten thirty, please")
        assert turn.pending and turn.pending["operation"] == "reschedule"
        context = str(engine.generate.await_args.args[0])
        assert "Verified appointment choices" in context and "Kishore Rao" not in context
        proposal = ProposalRef(proposal_id=turn.pending["id"], generation=turn.pending["generation"])
        repeated = await engine.respond("Yes, reschedule it", heard_proposal=proposal)
        assert repeated.result is None
        assert docs.rows_by_name["appointments"][0]["slot_id"] == old_slot
        proposal = ProposalRef(proposal_id=repeated.pending["id"], generation=repeated.pending["generation"])
        repo.acknowledge(call["owner"], call["id"], proposal.proposal_id, proposal.generation)
        assert (await engine.respond("Yes, reschedule it", heard_proposal=proposal)).result
        assert docs.rows_by_name["appointments"][0]["slot_id"] == new_slot

    asyncio.run(run())


def test_phone_private_reads_are_fresh_and_scoped_to_the_verified_caller(phone):
    _, repo, docs, _ = phone
    docs.add("patients", {"id": "P100", "name": "Kishore Rao", "phone_number": CALLER})
    docs.add("appointments", {"id": 1, "patient_id": "P100", "slot_id": "D01-20261224-1000",
                             "status": "booked", "version": 1})
    foreign, _ = repo.reserve(CALL_ID, RECEPTION, 180)
    outsider = PhoneGemini(repo, foreign)
    assert outsider.identity_turn("When is my next appointment?", True).intent == "get_patient_appointments"
    denied = outsider.identity_turn("Kishore Rao", True)
    assert denied.intent == "patient_lookup_unmatched" and "10:00" not in denied.reply
    repo.finish(CALL_ID)
    call, _ = repo.reserve("another-provider-call", CALLER, 180)
    engine = PhoneGemini(repo, call)
    assert engine.identity_turn("When is my wife's appointment?", True).intent == "phone_identity"
    assert engine.identity_turn("What are my lab test results?", True) is None  # The model has no such records and says so.
    engine.identity_turn("When is my next appointment?", True)
    assert "10:00 AM" in engine.identity_turn("Kishore Rao", True).reply
    docs.update("appointments", {"id": 1}, slot_id="D01-20261224-1030", status="confirmed")
    assert "10:30 AM" in engine.identity_turn("What time is that again?", True).reply
    assert "couldn't find" in engine.identity_turn("Do I have an appointment today?", True).reply
    assert "couldn't find" in engine.identity_turn("When is my appointment with Dr Singh?", True).reply
    assert "10:30 AM" in engine.identity_turn("When is my appointment with Dr Asha?", True).reply


def test_cancellation_lookup_waits_for_confirmation_and_availability_reads_open_slots(phone):
    _, repo, docs, _ = phone
    docs.add("patients", {"id": "P100", "name": "Kishore Rao", "phone_number": CALLER})
    docs.add("appointments", {"id": 1, "patient_id": "P100", "slot_id": "D01-20261224-1000",
                             "status": "confirmed", "version": 1})
    call, _ = repo.reserve(CALL_ID, CALLER, 180)
    engine = PhoneGemini(repo, call)
    result, reply = engine._execute("get_available_slots", {"doctor_id": "D01", "date": "2026-12-24",
                                                            "local_time": None, "period": None})
    assert len(result["slots"]) == 1 and "10:30 AM" in reply and "10:00 AM" not in reply
    assert engine.snapshot()["verified_patient"] is None
    assert "name" in engine.identity_turn("Please cancel my appointment", True).reply
    proposal = engine.identity_turn("Kishore Rao", True).pending
    assert proposal["operation"] == "cancel"
    assert docs.rows_by_name["appointments"][0]["status"] == "confirmed"
    repo.acknowledge(call["owner"], call["id"], proposal["id"], proposal["generation"])
    ref = ProposalRef(proposal_id=proposal["id"], generation=proposal["generation"])
    result = asyncio.run(engine.respond("Yes, cancel it", heard_proposal=ref))
    assert result.result and docs.rows_by_name["appointments"][0]["status"] == "cancelled"


@pytest.mark.parametrize("registered", [False, True])
def test_no_appointment_can_switch_to_a_new_booking_without_implicit_writes(phone, registered):
    _, repo, docs, _ = phone
    if registered:
        docs.add("patients", {"id": "P100", "name": "Kishore", "phone_number": CALLER})
    call, _ = repo.reserve(CALL_ID, CALLER, 180)
    engine = PhoneGemini(repo, call)
    assert engine.identity_turn("I don't want to reschedule my appointment", True) is None
    turn = engine.identity_turn("I need to reschedule my appointment", True)
    assert "name" in turn.reply
    turn = engine.identity_turn("Kishore", True)
    assert ("couldn't find an upcoming appointment" if registered else "couldn't match") in turn.reply
    assert bool(engine.snapshot()["verified_patient"]) is registered
    turn = engine.identity_turn("Yes, please" if registered else "Book a new one", True)
    assert turn.intent == "new_booking" and "specialty" in turn.reply
    assert engine.action is None
    assert not docs.rows_by_name["appointments"] and not docs.rows_by_name["proposals"]


@pytest.mark.parametrize(("caller", "volunteered", "confirmed"), [
    (CALLER, False, True), ("", False, True), (CALLER, True, True), (CALLER, False, False),
])
def test_new_patient_has_one_readback_and_is_created_only_with_booking(phone, caller, volunteered, confirmed):
    _, repo, docs, _ = phone
    call, _ = repo.reserve(CALL_ID, caller, 180)
    engine = PhoneGemini(repo, call)

    async def run():
        slot = "D01-20261224-1000"
        engine.state.slots = [repo._slot(docs, slot)]
        engine.generate = AsyncMock(return_value=function_reply(("prepare_booking", {"slot_id": slot})))
        engine.generate.timings = {}
        request = "My name is Anita Rao, the first time please" if volunteered else "The first time please"
        engine.identity_turn(request, True)
        turn = await engine.respond(request)
        if not volunteered:
            assert "name" in turn.reply and turn.pending is None
            turn = engine.identity_turn("Anita Rao", True)
        if not caller:
            assert "callback number" in turn.reply and turn.pending is None
            turn = engine.identity_turn("nine eight seven six five four three two one one", True)
        assert turn.pending and "For Anita Rao" in turn.reply
        assert "Dr Asha Demo" in turn.reply and "24 December 2026 at 10:00 AM" in turn.reply
        assert turn.reply.count("?") == 1 and "birth" not in turn.reply and CALLER not in turn.reply
        assert not docs.rows_by_name["patients"] and not docs.rows_by_name["appointments"]
        if confirmed:
            ref = ProposalRef(proposal_id=turn.pending["id"], generation=turn.pending["generation"])
            repo.acknowledge(call["owner"], call["id"], ref.proposal_id, ref.generation)
            result = await engine.respond("Yes", heard_proposal=ref)
            assert result.result["appointment"]["status"] == "confirmed"
            [patient] = docs.rows_by_name["patients"]
            [appointment] = docs.rows_by_name["appointments"]
            assert patient["phone_number"] == CALLER and "date_of_birth" not in patient
            assert appointment["patient_name"] == "Anita Rao" and appointment["phone_number"] == CALLER
        else:
            repo.finish(CALL_ID)
            assert docs.rows_by_name["sessions"][0]["closed_at"] is not None
            assert not docs.rows_by_name["patients"] and not docs.rows_by_name["appointments"]

    asyncio.run(run())


def test_emergency_uses_native_prompt_without_dialing_reception(phone, monkeypatch):
    client, repo, _, _ = phone
    call, _ = repo.reserve(CALL_ID, CALLER, 180)
    engine = PhoneGemini(repo, call)
    assert engine.identity_turn("I can't breathe", False).intent == "phone_emergency"
    path = CALLBACK + "/continue/" + call["id"]
    response = client.post(path, data=FIELDS, headers=signed(path, FIELDS))
    root = ElementTree.fromstring(response.content)
    assert "1 1 2" in root.findtext("Speak")
    assert root.find("Dial") is None
    @contextmanager
    def empty_simulator():
        yield PhoneDocuments()

    monkeypatch.setattr(client.app.state.mira_repository, "hospital_snapshot", empty_simulator)
    where = "/api/mira/hospital/assistance-requests?status=open"
    assert client.get(where).status_code == 401
    headers = _operator_dashboard(client)
    [alert] = client.get(where, headers=headers).json()["items"]
    assert alert["reason"] == "emergency" and alert["callback_number"] == CALLER
    record = client.get(f"/api/mira/hospital/calls/{call['id']}", headers=headers)
    assert CALLER not in record.text and "callback_number" not in record.json()


@pytest.mark.parametrize(("channel", "expected"), [("phone", "confirmed"), ("browser", "booked")])
def test_rescheduling_confirms_phone_appointments_only(phone, channel, expected):
    _, repo, docs, _ = phone
    docs.add("patients", {"id": "P100", "name": "Anita Rao", "phone_number": CALLER})
    docs.add("appointments", {"id": 1, "patient_id": "P100", "slot_id": "D01-20261224-1000",
             "status": "booked", "version": 1, "phone_number": CALLER, "patient_name": "Anita Rao"})
    call, _ = repo.reserve(CALL_ID, CALLER, 180)
    if channel == "phone":
        assert repo.verify_phone(call["owner"], call["id"], "Anita Rao")
    else:
        docs.update("sessions", {"id": call["id"]}, channel="browser", verified_patient="P100")
    proposal = repo.prepare(call["owner"], call["id"], "reschedule", slot_id="D01-20261224-1030", appointment_id=1)
    repo.acknowledge(call["owner"], call["id"], proposal["id"], proposal["generation"])
    result = repo.commit_patient_confirmation(call["owner"], call["id"], proposal["id"], proposal["generation"])
    assert result["appointment"]["status"] == expected


def test_booking_success_acknowledgment_leaves_room_for_a_followup_and_goodbye(phone):
    client, repo, docs, _ = phone
    call, _ = repo.reserve(CALL_ID, CALLER, 180)
    assert repo.claim(call["id"], CALL_ID)
    engine = PhoneGemini(repo, call)
    slot = "D01-20261224-1000"
    engine.state.slots = [repo._slot(docs, slot)]

    class OfflineSpeech:
        async def stream(self, _):
            yield (1500).to_bytes(2, "little", signed=True) * 160

    async def run():
        adapter = PhoneMedia(Mock(send_json=AsyncMock()), "stream-123")
        voice = MiraVoiceSession(engine, adapter.emit, tts=OfflineSpeech(), pre_turn=engine.identity_turn,
                                 settle=.005, final_wait=.02)
        try:
            engine._execute("prepare_booking", {"slot_id": slot})
            readback = engine.identity_turn("Anita Rao", True)
            await voice._speak(readback, 0)
            await voice.stream_task
            await adapter.receive(voice, {"event": "playedStream", "streamId": "stream-123", "name": "mira-1"})
            await voice.speech_start()
            await voice.speech_end()
            await voice.final(VoiceEvent(event="final", text="Yes"), explicit=True)
            await voice.pending_task
            assert docs.rows_by_name["appointments"][0]["status"] == "confirmed"
            assert adapter.stop_reason is None
            await voice.stream_task
            await adapter.receive(voice, {"event": "playedStream", "streamId": "stream-123", "name": "mira-2"})
            assert adapter.booking_acknowledged and adapter.stop_reason is None
            followup = engine._run_action("get_patient_appointments", {"purpose": "check"})
            assert "10:00 AM" in followup.reply
            await voice._speak(engine.identity_turn("No, that's all", True), 0)
            await voice.stream_task
            assert adapter.stop_reason is None
            await adapter.receive(voice, {"event": "playedStream", "streamId": "stream-123", "name": "mira-3"})
            assert adapter.stop_reason == "goodbye"
            repo.booking_announced(call["id"], CALL_ID)
        finally:
            await voice.stop()

    asyncio.run(run())
    path = CALLBACK + "/continue/" + call["id"]
    root = ElementTree.fromstring(client.post(path, data=FIELDS, headers=signed(path, FIELDS)).content)
    assert [child.tag for child in root] == ["Hangup"]


def test_signed_media_provider_failure_runs_real_websocket_cleanup(phone, monkeypatch):
    client, repo, docs, _ = phone
    call, _ = repo.reserve(CALL_ID, CALLER, 180)
    monkeypatch.setattr(repo, "directory", lambda: [])
    monkeypatch.setattr("app.api.mira_phone.gemini_client", lambda _: nullcontext(Mock()))
    monkeypatch.setattr("app.api.mira_phone.MiraFlux", lambda _: nullcontext(Mock()))

    class OfflineFailure:
        def __init__(self, *_):
            pass

        async def stream(self, _):
            yield b"\0" * 320
            raise MiraProviderError("offline synthesis failure")

    monkeypatch.setattr("app.api.mira_phone.LiveSpeech", OfflineFailure)
    # No caller packets are sent, so NovaStream has no socket to start or close.
    nonce = "offline-media"
    path = MEDIA + "/" + call["id"]
    url = construct_get_url("wss://phone.example.com" + path, {}).decode()
    headers = {"X-Plivo-Signature-V3": get_signature_v3(AUTH_TOKEN, url, nonce).decode(),
               "X-Plivo-Signature-V3-Nonce": nonce}
    with client.websocket_connect(path, headers=headers) as socket:
        socket.send_json({"event": "start", "start": {"streamId": "stream-123", "callId": CALL_ID,
                          "mediaFormat": {"encoding": "audio/x-mulaw", "sampleRate": 8000}}})
        with pytest.raises(WebSocketDisconnect):
            while True:
                socket.receive_json()
    assert docs.rows_by_name["sessions"][0]["handoff_reason"] == "provider_unavailable"


def test_plivo_media_frame_split_checkpoint_and_stale_playback_ack():
    async def exercise():
        ws = Mock(send_json=AsyncMock())
        voice = Mock(audio=AsyncMock(), event=AsyncMock())
        stream = "stream-123"
        adapter = PhoneMedia(ws, stream)
        assert _stream_start({"event": "start", "start": {"streamId": stream, "callId": CALL_ID,
                             "mediaFormat": {"encoding": "audio/x-mulaw", "sampleRate": 8000}}}) == (stream, CALL_ID)
        payload = base64.b64encode(b"\xff" * 80).decode()
        for number in (1, 1, 2):
            await adapter.receive(voice, {"event": "media", "streamId": stream,
                                         "media": {"payload": payload, "chunk": number}})
        voice.audio.assert_awaited_once_with(b"\xff" * 160)
        for generation in (1, 2):
            await adapter.emit({"event": "speak", "intent": "appointment", "id": generation})
            await adapter.emit({"event": "audio_end", "id": generation})
            if generation == 1:
                await adapter.emit({"event": "clear", "playback_id": generation})
        for marker in ("mira-1", "mira-2", "mira-2"):
            await adapter.receive(voice, {"event": "playedStream", "streamId": stream, "name": marker})
        assert [event.args[0].event for event in voice.event.await_args_list] == [
            "playback_started", "playback_voiced", "playback_finished",
        ]
        assert all(event.args[0].playback_id == 2 for event in voice.event.await_args_list)
        assert [event.args[0]["event"] for event in ws.send_json.await_args_list] == [
            "checkpoint", "clearAudio", "checkpoint",
        ]

    asyncio.run(exercise())


@pytest.mark.parametrize("case", ["book", "hangup", "interrupt", "unclear", "slot_taken"])
def test_booking_over_phone_playback_boundary(tmp_path, case):
    class OfflineSpeech:
        async def stream(self, _):
            yield (1500).to_bytes(2, "little", signed=True) * 160

    async def exercise():
        repo = SqliteMiraRepository(tmp_path / "appointments.sqlite3", lambda: NOW)
        engine = conversation(repo, "P030")
        pending = await new_proposal(engine)
        ws = Mock(send_json=AsyncMock())
        adapter = PhoneMedia(ws, "stream-123")
        voice = MiraVoiceSession(engine, adapter.emit, tts=OfflineSpeech(), settle=.005, final_wait=.02)
        try:
            await voice._speak(engine.repeat(pending), 0)
            await voice.stream_task
            ack = {"event": "playedStream", "streamId": "stream-123", "name": "mira-1"}
            if case == "interrupt":
                await voice.speech_start()
            await adapter.receive(voice, ack)
            if case == "slot_taken":
                other = conversation(repo, "P029")
                taken = repo.prepare(other.owner, other.session_id, "book", slot_id=engine.state.slots[0]["id"],
                                     appointment_id=None)
                repo.acknowledge(other.owner, other.session_id, taken["id"], taken["generation"])
                booked = await other.respond("Yes", heard_proposal=ProposalRef(proposal_id=taken["id"],
                                                                               generation=taken["generation"]))
                assert booked.result["outcome"] == "committed"
            if case != "hangup":
                if case != "interrupt":
                    await voice.speech_start()
                await voice.speech_end()
                await voice.final(VoiceEvent(event="final", text="Maybe" if case == "unclear" else "Yes",
                                             confidence=.98), explicit=True)
                await voice.pending_task
                assert len(repo.appointments(engine.owner, engine.session_id)) == (case == "book")
            else:
                await voice.stop()
                repo.close(engine.owner, engine.session_id)
                reconnected = conversation(repo, "P030")
                assert repo.appointments(reconnected.owner, reconnected.session_id) == []
        finally:
            await voice.stop()

    asyncio.run(exercise())


def test_unreachable_database_is_not_reported_as_busy():
    repo = MiraPhoneRepository("mongodb://127.0.0.1:1/?serverSelectionTimeoutMS=50", "offline", None)
    repo.client = MongoClient("mongodb://127.0.0.1:1", connect=False, serverSelectionTimeoutMS=50)
    with pytest.raises(MiraError) as failure:
        with repo.hospital_snapshot():
            pass
    assert failure.value.code == "mira_database_unavailable"
