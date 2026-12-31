"""Why the patient is coming: asked kindly, saved with the booking, and never more than the caller said."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.services.mira_hospital import HospitalRead
from app.voice.mira_phone_identity import KEEPS_PRIVATE, clean_reply
from app.voice.mira_visit import checked_note, concerns, duration, rule_note
from test_mira_phone import phone  # noqa: F401
from test_mira_whole_calls import Talk, book, fill, tell

MEERA = tell("Dr Meera Kulkarni in Orthopaedics is free tomorrow at 9:00 AM or 9:30 AM. Which is easier?", "D06-20261225-0900", "D06-20261225-0930")


def answer(**note):
    part = SimpleNamespace(text=json.dumps({"concern": None, "description": None, "duration": None, "notes": None} | note))
    return AsyncMock(return_value=SimpleNamespace(candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]))]))


def run(phone, *plans, lines, summarise=None, known="Kisho", ask=True):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs, known=known)

    async def call():
        talk = Talk(repo, docs, *plans)
        talk.engine.ask_reason, talk.engine.summarise = ask, summarise
        replies = [await talk.say(line) for line in lines]
        await talk.engine.finish_note()
        return talk, replies

    return asyncio.run(call())


def saved(talk):
    return next(row for row in talk.docs.rows_by_name["appointments"] if row["status"] == "confirmed")


# ------------------------------------------------------------ Reading the caller's words
@pytest.mark.parametrize(("words", "found"), (
    ("my knee is paining", ["Knee pain"]), ("pain in my lower back", ["Back pain"]), ("bone pain", ["Bone pain"]), ("I have a tooth ache", ["Tooth pain"]),
    ("fever and headache", ["Fever", "Headache"]), ("skin allergies", ["Skin allergy or rash"]), ("chest discomfort", ["Chest discomfort"]),
    ("regular health check up", ["Health check-up"]), ("stomach pain", ["Stomach pain"]), ("no fever, only cough", ["Cough"]),
    ("I want to come back on Monday", []), ("book an appointment for my mother", []), ("on the other hand Monday is fine", []),
))
def test_the_problem_is_read_from_plain_words(words, found):
    assert concerns(words) == found


@pytest.mark.parametrize(("words", "asked", "found"), (
    ("knee pain for the past two weeks", False, "Two weeks"), ("fever since Monday", False, "Since Monday"), ("it started 3 days ago", False, "3 days"),
    ("two weeks", True, "Two weeks"), ("two weeks", False, None), ("I can come after two days", False, None), ("in 2 weeks", False, None),
))
def test_how_long_is_read_only_when_it_was_said(words, asked, found):
    assert duration(words, asked=asked) == found


def test_a_note_never_goes_beyond_the_callers_words():
    turns = [("I have knee pain for two weeks, mostly when walking", False)]
    note = checked_note(json.dumps({"concern": "Arthritis", "description": "Probably arthritis of the knee.", "duration": "3 weeks", "notes": "Has diabetes"}), turns)
    assert note == rule_note(turns) and note["concern"] == "Knee pain" and note["duration"] == "Two weeks" and note["notes"] is None
    good = checked_note(json.dumps({"concern": "Knee pain", "description": "Knee pain, mostly when walking.", "duration": "2 weeks", "notes": None}), turns)
    assert good == {"concern": "Knee pain", "description": "Knee pain, mostly when walking.", "duration": "2 weeks", "notes": None}


# ------------------------------------------------------------ Saved with the booking
def test_the_reason_is_saved_with_the_booking_and_shown_for_that_visit_only(phone):  # noqa: F811
    talk, _ = run(phone, MEERA, lines=["My knee is paining for two weeks, mostly when walking", "9 AM is fine", "Yes"],
                  summarise=answer(concern="Knee pain", description="Knee pain, mostly when walking.", duration="2 weeks"))
    row = saved(talk)
    assert row["visit"] == {"concern": "Knee pain", "description": "Knee pain, mostly when walking.", "duration": "2 weeks", "notes": None,
                            "recommended_department": "Orthopaedics"}
    read = HospitalRead(talk.engine.repo._db if hasattr(talk.engine.repo, "_db") else talk.docs, talk.engine.repo.clock())
    assert read.appointment(row["id"])["visit"] == row["visit"]
    assert "visit" not in str(read.appointments(query="", status=None, department=None, doctor_id=None, patient_id=None, first=None, last=None,
                                                cursor=None, limit=50)["items"][0].keys())


@pytest.mark.parametrize("broken", (AsyncMock(side_effect=RuntimeError("down")), AsyncMock(side_effect=TimeoutError), answer(concern="Slipped disc")))
def test_without_gemini_the_callers_own_words_stay(phone, broken):  # noqa: F811
    talk, _ = run(phone, MEERA, lines=["I have back pain for 3 days", "9 AM is fine", "Yes"], summarise=broken)
    visit = saved(talk)["visit"]
    assert (visit["concern"], visit["duration"], visit["description"]) == ("Back pain", "3 days", "I have back pain for 3 days")


def test_the_note_cannot_change_a_visit_of_another_call(phone):  # noqa: F811
    talk, _ = run(phone, MEERA, lines=["I have back pain", "9 AM is fine", "Yes"])
    talk.docs.rows_by_name["appointments"].append({"id": 999, "patient_id": "P9", "slot_id": "D06-20261226-0900", "status": "confirmed", "version": 1})
    talk.engine.repo.save_visit_note(talk.engine.owner, talk.engine.session_id, 999, {"concern": "x"})
    assert "visit" not in talk.docs.rows_by_name["appointments"][-1]


# ------------------------------------------------------------ Asked kindly, and once
def test_the_reason_is_asked_once_before_the_booking(phone):  # noqa: F811
    talk, replies = run(phone, MEERA, lines=["Tomorrow with Dr Meera Kulkarni please", "9 AM is fine", "Knee pain", "Yes"])
    assert replies[1] == "Sure. And what would you like to see the doctor about?"
    assert "shall I book" in replies[2] and saved(talk)["visit"]["concern"] == "Knee pain"


@pytest.mark.parametrize("words", ("No", "I'd rather not say", "It's personal", "Just a visit"))
def test_a_caller_who_does_not_want_to_say_is_not_pressed(phone, words):  # noqa: F811
    talk, replies = run(phone, MEERA, lines=["Tomorrow with Dr Meera Kulkarni please", "9 AM is fine", words, "Yes"])
    assert "shall I book" in replies[2] and "about" not in replies[2]
    assert saved(talk)["visit"]["concern"] is None and saved(talk)["visit"]["duration"] is None


def test_the_reason_is_not_asked_again_when_it_was_said_or_asked(phone):  # noqa: F811
    _, replies = run(phone, MEERA, lines=["My sugar is high", "9 AM is fine"])
    assert "shall I book" in replies[1]
    _, replies = run(phone, tell("Of course. What would you like to see the doctor about?"), MEERA, lines=["I want an appointment", "Something private", "9 AM is fine"])
    assert "shall I book" in replies[2]


def test_since_monday_is_not_a_wish_for_monday(phone):  # noqa: F811
    talk, _ = run(phone, tell("Oh, that sounds painful. Since when has it been like this?"), MEERA, lines=["I have knee pain", "From Monday", "9 AM is fine", "Yes"])
    row = saved(talk)
    assert row["slot_id"] == "D06-20261225-0900" and row["visit"]["duration"] == "Since Monday"


def test_mira_knows_what_the_visit_is_for(phone):  # noqa: F811
    talk, replies = run(phone, MEERA, tell("It's for your back pain."), lines=["I have back pain", "9 AM is fine", "Yes", "What is my appointment for?"])
    assert replies[3].startswith("It's for your back pain."), replies
    assert "They said it is about: back pain" in talk.engine.turn_config().system_instruction


# ------------------------------------------------------------ The two calls of 24 December 2026, 15:13 and 15:17
def test_a_name_in_a_greeting_does_not_choose_a_doctor(phone):  # noqa: F811
    """ "Hi, Neel Shah. Edwin here." sent a headache to that doctor's department."""
    _, replies = run(phone, tell("Sorry to hear that. Dr Aditi Narang in Neurology can see you tomorrow at 9:00 AM or 9:30 AM. Which works best?",
                                 "D07-20261225-0900", "D07-20261225-0930"), lines=["Hi, Meera Kulkarni. Edwin here. I'm having headaches for the past one week."])
    assert "Dev Malhotra" in replies[0] and "Meera" not in replies[0]  # The general doctor comes first for a headache.


@pytest.mark.parametrize("words", (
    "So there is any there is any alternate doctor is available. So I not like to visit the doctor. They must also I prefer any... Another doctor is available.",
    "Okay. So could you suggest me any alternative doctors?", "I don't like this doctor, is there another doctor?",
))
def test_a_wish_for_another_doctor_is_heard(phone, words):  # noqa: F811
    _, replies = run(phone, tell("Dr Dev Malhotra is free on Monday at 9:30 AM or 10:00 AM. Which would you prefer?", "D12-20261228-0930", "D12-20261228-1000"),
                     tell("Dr Nisha Krishnan is also free on Monday at 11:00 AM or 11:30 AM. Would one of those suit you?", "D11-20261228-1100", "D11-20261228-1130"),
                     lines=["I have fever, Monday please", words])
    assert "Nisha" in replies[1] and "Dev" not in replies[1]


@pytest.mark.parametrize("words", ("From Monday my back is paining", "Saturday I fell down and hurt my leg", "Fever from Tuesday"))
def test_a_day_inside_the_reason_does_not_move_the_booking(phone, words):  # noqa: F811
    """Found by random calls: the visit moved to the day on which the pain began."""
    talk, _ = run(phone, MEERA, lines=["Tomorrow with Dr Meera Kulkarni please", "9 AM is fine", words, "Yes"])
    assert saved(talk)["slot_id"] == "D06-20261225-0900" and saved(talk)["visit"]["concern"]


def test_a_day_chosen_together_with_the_problem_still_counts(phone):  # noqa: F811
    talk, _ = run(phone, tell("Of course. What health issue are you having?"), MEERA, lines=["I want an appointment", "Knee pain, Monday please"])
    assert [day.isoformat() for day in talk.engine.asked.days] == ["2026-12-28"]


@pytest.mark.parametrize("words", ("I don't want to share that", "I'd rather not say", "It's personal", "No, I don't want to tell the reason", "I prefer not to say"))
def test_keeping_the_reason_private_at_the_readback_needs_only_one_yes(phone, words):  # noqa: F811
    """Found with the real Gemini: the refusal dropped the visit, and Mira asked for the same yes twice."""
    talk, replies = run(phone, MEERA, lines=["Tomorrow with Dr Meera Kulkarni please", "9 AM is fine", "No", words, "Yes"], ask=True)
    assert replies[3] == "That's completely fine. Shall I book it?" and saved(talk)["slot_id"] == "D06-20261225-0900"


@pytest.mark.parametrize("words", ("I don't want it", "I don't want that", "I don't want to", "I don't like it", "I can't", "I don't want this doctor", "No, I don't want to visit"))
def test_refusing_the_visit_is_not_keeping_a_reason_private(words):
    assert not KEEPS_PRIVATE.fullmatch(clean_reply(words))
