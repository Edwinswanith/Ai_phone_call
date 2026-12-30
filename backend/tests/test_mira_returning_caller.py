"""Saved patients: recognition by number, privacy before verification, and no duplicate records."""

import asyncio
from unittest.mock import AsyncMock

import pytest

from app.services.mira_conversation import ProposalRef
from app.services.mira_gemini import function_reply
from app.voice.mira_phone_identity import GREETING, PhoneGemini, patient_name
from app.voice.mira_recording import NOTICE
from test_mira_phone import CALL_ID, CALLER, phone  # noqa: F401
from test_mira_recording import SimulatedCall, recorded  # noqa: F401

TEN, HALF_PAST = "D01-20261224-1000", "D01-20261224-1030"


def patient(docs, name="John Smith", identifier="P1", slot=TEN):
    docs.add("patients", {"id": identifier, "name": name, "phone_number": CALLER})
    if slot:
        docs.add("appointments", {"id": len(docs.rows_by_name["appointments"]) + 1, "patient_id": identifier,
                                  "slot_id": slot, "status": "confirmed", "version": 1, "patient_name": name,
                                  "phone_number": CALLER})


def ring(repo, docs, number=CALLER):
    call, _ = repo.reserve(CALL_ID, number, 180)
    docs.rows_by_name.setdefault("departments", [{"id": "general-medicine", "name": "General Medicine"}])
    docs.rows_by_name.setdefault("specializations", [{"id": 1, "name": "Internal Medicine"}])
    for doctor in docs.rows_by_name["doctors"]:
        doctor.update(department_id="general-medicine", specialization_id=1)
    engine = PhoneGemini(repo, call)
    engine.recognise()
    engine.state.slots = [repo._slot(docs, slot) for slot in (TEN, HALF_PAST)]
    return engine


def confirm(engine, pending):
    engine.repo.acknowledge(engine.owner, engine.session_id, pending["id"], pending["generation"])
    ref = ProposalRef(proposal_id=pending["id"], generation=pending["generation"])
    return asyncio.run(engine.respond("Yes", heard_proposal=ref))


def test_returning_caller_is_greeted_and_books_without_giving_a_name(phone):  # noqa: F811
    _, repo, docs, _ = phone
    patient(docs)
    engine = ring(repo, docs)
    assert engine.opening(recorded=False) == "Hello John, welcome back! This is Mira. So, how can I help you today?"
    assert NOTICE in engine.opening(recorded=True)
    turn = engine._run_action("prepare_booking", {"slot_id": HALF_PAST})
    assert turn.reply.startswith("For John, shall I book") and "Smith" not in turn.reply
    assert confirm(engine, turn.pending).result
    assert [row["id"] for row in docs.rows_by_name["patients"]] == ["P1"]
    assert docs.rows_by_name["patients"][0].keys() == {"id", "name", "phone_number"}
    booking = docs.rows_by_name["appointments"][-1]
    assert booking["patient_id"] == "P1" and booking["patient_name"] == "John Smith"


def test_saved_visit_is_mentioned_only_after_the_full_name(phone):  # noqa: F811
    _, repo, docs, _ = phone
    patient(docs)
    engine = ring(repo, docs)
    question = engine.identity_turn("When is my appointment?", True)
    assert question.reply == "To protect your privacy, please tell me your full name."
    assert "10:00" not in engine.identity_turn("John", True).reply
    assert "10:00 AM" in engine.identity_turn("John Smith", True).reply


@pytest.mark.parametrize(("words", "acknowledged"), [
    ("Hello, this is John Smith", True), ("Hello, this is John", False), ("My name is Rita Thomas", False),
])
def test_introduction_acknowledges_an_existing_visit(phone, words, acknowledged):  # noqa: F811
    _, repo, docs, _ = phone
    patient(docs)
    turn = ring(repo, docs).identity_turn(words, True)
    assert ("already have an appointment booked" in turn.reply) is acknowledged and "10:00" not in turn.reply
    assert turn.reply.startswith(("Thank you, ", "Hi "))  # A name is always acknowledged, whether or not it is on file.


@pytest.mark.parametrize(("answers", "verified"), [
    (["Dr Asha"], True), (["Dr Ravi", "I think Dr Asha Demo"], True), (["I don't know", "Dr Ravi"], False),
    (["Asha or Ravi", "Asha Ravi Khan"], False),
])
def test_one_word_name_needs_the_doctor_because_the_greeting_said_it(phone, answers, verified):  # noqa: F811
    _, repo, docs, _ = phone
    docs.add("doctors", {"id": "D02", "name": "Dr Ravi Khan"})
    patient(docs, "Edwin")
    engine = ring(repo, docs)
    turn = engine.identity_turn("Please cancel my appointment", True)
    assert "which doctor" in turn.reply and "Asha" not in turn.reply
    for answer in answers:
        turn = engine.identity_turn(answer, True)
    assert bool(turn.pending) is verified and bool(engine.snapshot()["verified_patient"]) is verified
    assert verified or turn.intent == "phone_identity"  # The visit stays private, and the call goes on.


def test_shared_phone_gets_a_neutral_greeting_and_asks_who_is_calling(phone):  # noqa: F811
    _, repo, docs, _ = phone
    patient(docs)
    patient(docs, "John Paul", "P2", HALF_PAST)
    engine = ring(repo, docs)
    assert engine.known is None and engine.opening(recorded=False) == GREETING
    docs.rows_by_name["appointments"].pop()
    assert "name" in engine._run_action("prepare_booking", {"slot_id": HALF_PAST}).reply
    assert "full name" in engine.identity_turn("John", True).reply
    turn = engine.identity_turn("John Paul", True)
    assert confirm(engine, turn.pending).result["appointment"]["id"]
    assert docs.rows_by_name["appointments"][-1]["patient_id"] == "P2" and len(docs.rows_by_name["patients"]) == 2


@pytest.mark.parametrize("words", ["I want to book for my daughter", "I'm not John", "No, wrong person"])
def test_booking_for_someone_else_asks_their_name(phone, words):  # noqa: F811
    _, repo, docs, _ = phone
    patient(docs)
    engine = ring(repo, docs)
    engine.identity_turn(words, True)
    assert "patient's name" in engine._run_action("prepare_booking", {"slot_id": HALF_PAST}).reply
    turn = engine.identity_turn("Mary Smith", True)
    assert "For Mary Smith" in turn.reply and confirm(engine, turn.pending).result
    assert [row["name"] for row in docs.rows_by_name["patients"]] == ["John Smith", "Mary Smith"]


def test_overlap_does_not_reveal_a_saved_visit(phone):  # noqa: F811
    _, repo, docs, _ = phone
    patient(docs)
    docs.add("doctors", {"id": "D02", "name": "Dr Ravi Khan"})
    docs.add("appointment_slots", docs.one("appointment_slots", {"id": TEN}) | {"id": "D02-X", "doctor_id": "D02"})
    engine = ring(repo, docs)
    engine.state.slots = [repo._slot(docs, "D02-X")]
    turn = confirm(engine, engine._run_action("prepare_booking", {"slot_id": "D02-X"}).pending)
    assert turn.intent == "patient_schedule_conflict" and "already" not in turn.reply


@pytest.mark.parametrize("text", ["looking for a doctor", "calling about my visit", "what do you mean", "not John"])
def test_ordinary_words_are_not_saved_as_a_name(text):
    assert patient_name(text) is None


def test_first_call_without_a_booking_is_remembered_next_time(recorded, monkeypatch):  # noqa: F811
    client, repo, docs, _ = recorded
    with SimulatedCall(client, repo, monkeypatch) as call:
        call.say("My name is Anita Rao", function_reply(("search_doctors", {"query": "", "department": None})))
        call.wait(call.listening)
        call.hang_up()
    [saved] = docs.rows_by_name["patients"]
    assert saved["name"] == "Anita Rao" and saved["phone_number"] == CALLER
    assert not docs.rows_by_name["appointments"]
    repo.finish(CALL_ID)
    engine = PhoneGemini(repo, repo.reserve("another-provider-call", CALLER, 180)[0])
    engine.generate = AsyncMock()
    engine.recognise()
    assert engine.opening(recorded=True).startswith("Hello Anita, welcome back!")
    repo.save_contact(engine.session_id, "another-provider-call", "Someone Else")
    assert len(docs.rows_by_name["patients"]) == 1


def test_unknown_or_hidden_number_gets_the_normal_greeting(phone):  # noqa: F811
    _, repo, docs, _ = phone
    patient(docs)
    assert ring(repo, docs, "").opening(recorded=False) == GREETING


def test_booked_time_is_refused_and_the_nearest_open_time_is_offered(phone):  # noqa: F811
    _, repo, docs, _ = phone
    patient(docs, "Rita Thomas")
    engine = ring(repo, docs, "+919876543212")
    ask = {"doctor_id": "D01", "date": "2026-12-24", "local_time": "10:00", "period": None}
    result, reply = engine._execute("get_available_slots", ask)
    assert [slot["id"] for slot in result["slots"]] == [HALF_PAST]
    assert reply.startswith("That time isn't available with Dr Asha Demo.") and "10:30 AM" in reply and "Rita" not in reply
    engine.name = "Anita Rao"
    assert engine._run_action("prepare_booking", {"slot_id": HALF_PAST}).pending
    patient(docs, "Ravi Shah", "P2", HALF_PAST)  # Someone else takes it before this caller says yes.
    turn = confirm(engine, engine.snapshot()["pending"])
    assert turn.intent == "slot_unavailable" and len(docs.rows_by_name["appointments"]) == 2
    assert "no open slots" in engine._execute("get_available_slots", ask)[1]
