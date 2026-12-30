"""On 29 December 2026 the user said it plainly: callers say things in any way they like. The word rules may answer only what is certain."""

import pytest

from app.voice.mira_phone_identity import PHONE_CONFIG
from test_mira_phone import CALLER, phone  # noqa: F401
from test_mira_quick_steps import quick
from test_mira_whole_calls import Talk, fill, says, tell

MODEL = "Let me see."
MOVE = ("I can't come tomorrow morning, is there any other time?", "I have some work at that time, can I come later?", "Actually I am not able to come at that time",
        "I need to postpone my doctor visit", "Can you prepone my appointment?", "My appointment, can we do it some other day?", "Make it 11 instead of 9",
        "I got an appointment but I am stuck in office, what to do?", "Appointment timing change pannanum", "Tomorrow's appointment I want in the afternoon")
CANCEL = ("I don't want the appointment anymore", "Remove my booking", "Drop my appointment", "I am feeling better, no need to come", "I won't be coming for my appointment")


def with_visit(phone, *plans):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs, known="Vikram Kumar")
    docs.add("appointments", {"id": 32, "patient_id": "P1", "slot_id": "D06-20261225-0900", "status": "confirmed", "version": 1,
                              "phone_number": CALLER, "patient_name": "Vikram Kumar"})
    talk = Talk(repo, docs, *plans)
    talk.engine.quick = talk.engine.ask_when = talk.engine.ask_reason = True
    return talk


def visit(purpose):
    return "get_patient_appointments", {"purpose": purpose}


@pytest.mark.parametrize("words", [*MOVE, *CANCEL])
def test_the_model_decides_what_they_mean(phone, words):  # noqa: F811
    talk = with_visit(phone, tell(MODEL))
    says(talk, words)
    assert talk.engine.generate.await_count == 1


@pytest.mark.parametrize("words", MOVE)
def test_moving_in_any_words_goes_on_after_the_name(phone, words):  # noqa: F811
    talk = with_visit(phone, visit("move"))
    replies = says(talk, words, "Vikram Kumar.")
    assert "full name" in replies[0] and "Meera" not in replies[0]
    assert "Dr Meera Kulkarni" in replies[1] and replies[1].endswith("?") and talk.engine.rescheduling
    assert talk.booked() == ["D06-20261225-0900"]


def test_the_new_time_is_kept_while_the_name_is_checked(phone):  # noqa: F811
    talk = with_visit(phone, visit("move"))
    replies = says(talk, "Make it 11 AM instead of 9 AM", "Vikram Kumar.", "Yes.")
    assert "11:00 AM" in replies[1] and "shall I move" in replies[1]
    assert talk.booked() == ["D06-20261225-1100"]


@pytest.mark.parametrize("words", CANCEL)
def test_cancelling_in_any_words_still_needs_a_yes(phone, words):  # noqa: F811
    talk = with_visit(phone, visit("cancel"))
    replies = says(talk, words, "Vikram Kumar.")
    assert "shall I cancel" in replies[1] and talk.booked() == ["D06-20261225-0900"]


@pytest.mark.parametrize("words", ["When is my appointment?", "Tell me my appointment details", "What time is my booking tomorrow?", "Do I have any appointment?"])
def test_a_plain_question_needs_no_model(phone, words):  # noqa: F811
    talk = with_visit(phone)
    replies = says(talk, words, "Vikram Kumar.")
    assert "9:00 AM" in replies[1].replace("09:", "9:") and talk.engine.generate.await_count == 0


def test_a_new_caller_who_wants_one_is_not_asked_for_privacy(phone):  # noqa: F811
    talk = quick(phone, tell("Sure. What is the visit about?"))
    assert "privacy" not in says(talk, "Fix one appointment for me")[0]


def test_the_model_must_say_the_purpose_and_never_tells_that_a_visit_exists(phone):  # noqa: F811
    tool = next(tool for tool in PHONE_CONFIG.tools[0].function_declarations if tool.name == "get_patient_appointments")
    assert tool.parameters_json_schema["required"] == ["purpose"]
    note = with_visit(phone).engine._situation()
    assert "Don't say that a visit exists" in note and "Meera" not in note and "Vikram" not in note
