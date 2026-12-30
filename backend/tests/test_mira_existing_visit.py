"""A caller asks about the visit they already have. From the call of 28 December 2026, 11:33.

The caller gave the right day and time, but Mira wanted the doctor's name, asked for it three times and ended the call.
"""

from datetime import date, datetime

import pytest

from app.voice.mira_wishes import read_visit_time
from test_mira_phone import phone  # noqa: F401
from test_mira_whole_calls import Talk, fill, kishos_visit, says, tell

LOOKUP = ("get_patient_appointments", {})


def start(phone, *plans, now="2026-12-28T11:33:00+05:30", slot="D05-20261228-1130", known="Kisho"):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs, known=known)
    kishos_visit(docs, slot)
    repo.clock = lambda: datetime.fromisoformat(now).timestamp()
    return Talk(repo, docs, *plans)


def verified(talk):
    return bool(talk.engine.snapshot()["verified_patient"])


def test_replay_of_the_call_of_28_december(phone):  # noqa: F811
    talk = start(phone, tell("Hello, welcome to Apollo Hospital. What health problem are you booking an appointment for?"), LOOKUP)
    replies = says(
        talk, "So I want to know so I will book your appointment for the ride.",
        "So I don't book any appointment so I want to know. So today, if my come to the hospital day. Right? Because I booked in last Friday to Monday. "
        "Today, I have a appointment. Right?",
        "I want to know so that I can create my appointment date. Right?",
        "So today, 11:30AM, I have appointment. Right?")
    assert replies[0].startswith("What health problem")  # One greeting is enough.
    assert "what time is your appointment" in replies[1] and "Vikram" not in replies[1]
    assert replies[3].startswith("Yes, I can see your visit with Dr Vikram Balan") and "11:30 AM" in replies[3]
    assert len(set(replies)) == 4


@pytest.mark.parametrize("line", ["Do I have an appointment today at 11:30 AM?", "When is my appointment? I think it is today at 11:30"])
def test_day_and_time_in_the_question_need_no_second_question(phone, line):  # noqa: F811
    talk = start(phone, LOOKUP)
    reply, = says(talk, line)
    assert "Dr Vikram Balan" in reply and "11:30 AM" in reply


def test_the_day_and_then_the_time(phone):  # noqa: F811
    talk = start(phone, LOOKUP)
    replies = says(talk, "When is my appointment?", "It is on Monday", "Eleven thirty")
    assert "what day and time" in replies[0] and replies[1] == "And what time is your appointment?"
    assert "Dr Vikram Balan" in replies[2]


def test_the_doctor_still_works(phone):  # noqa: F811
    talk = start(phone, LOOKUP)
    assert "11:30 AM" in says(talk, "When is my appointment?", "Vikram Balan")[1]


def test_two_wrong_guesses_close_the_visit_but_not_the_call(phone):  # noqa: F811
    talk = start(phone, tell("Sure. What health problem do you have?"))
    replies = says(talk, "When is my appointment?", "Today at 12 PM", "Dr Meera Kulkarni", "When is my appointment? Today at 11:30 AM", "Yes")
    assert "doesn't match" in replies[1] and "book a new appointment" in replies[2]
    assert "book a new appointment" in replies[3]  # The right answer comes too late: no endless guessing.
    assert not verified(talk) and not any("Vikram" in reply or "11:30" in reply for reply in replies)
    assert all(intent != "phone_handoff" for *_, intent in talk.log) and "?" in replies[4]


def test_a_guess_inside_the_question_counts(phone):  # noqa: F811
    talk = start(phone, tell("Sure. What health problem do you have?"))
    says(talk, "Do I have an appointment today at 12 PM?", "today at 1 PM", "Do I have an appointment today at 11:30 AM?")
    assert not verified(talk)


def test_many_days_or_only_one_part_prove_nothing(phone):  # noqa: F811
    talk = start(phone, LOOKUP)
    says(talk, "When is my appointment?", "Tuesday, Wednesday or Thursday at 11:30 AM", "I don't remember")
    assert not verified(talk)


def test_who_does_not_remember_can_go_on(phone):  # noqa: F811
    talk = start(phone, tell("Sure. What health problem do you have?"))
    replies = says(talk, "When is my appointment?", "I don't remember", "I really forgot", "Yes please")
    assert len(set(replies)) == 4 and "book a new appointment" in replies[2]
    assert "health problem" in replies[3] and not verified(talk)


def test_a_new_time_is_not_taken_for_the_old_one(phone):  # noqa: F811
    talk = start(phone, now="2026-12-28T08:00:00+05:30")
    replies = says(talk, "Please change my appointment to Wednesday at 11 AM", "Today at 11:30 AM")
    assert talk.engine.doctor_attempts == 0 and verified(talk)
    assert "11:00 AM" in replies[1] and "30 December" in replies[1]


def test_a_visit_that_just_began_is_not_denied(phone):  # noqa: F811
    talk = start(phone)
    replies = says(talk, "Cancel my appointment", "Today at 11:30 AM")
    assert "was today at 11:30 AM" in replies[1] and "new one" in replies[1]


@pytest.mark.parametrize("text, days, time", [
    ("So today, 11:30AM, I have appointment. Right?", {28}, 690), ("my appointment is on Monday", {28, 35}, None),
    ("half past eleven", set(), 690), ("tomorrow morning at nine", {29}, 540), ("I booked it last Friday", set(), None),
    ("the 30th at 2 PM", {30}, 840), ("9 or 10 AM today", {28}, None), ("I have fever for 2 days", set(), None),
])
def test_what_is_read(text, days, time):
    found, minute = read_visit_time(text, date(2026, 12, 28))
    assert {(day - date(2026, 11, 30)).days for day in found} == days and minute == time
