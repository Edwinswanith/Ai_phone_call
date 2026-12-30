"""The call of 28 December 2026, 17:55. Vikram Kumar wanted to move his visit to between 3 and 6 PM, and went round in circles for two minutes."""

from datetime import date

import pytest

from app.voice.mira_wishes import read_wish
from test_mira_phone import CALLER, phone  # noqa: F401
from test_mira_whole_calls import Talk, fill, says, tell


def vikram(phone, *plans):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs, known="Vikram Kumar")
    for number, slot in ((32, "D06-20261230-0900"), (31, "D05-20261224-0900")):
        docs.add("appointments", {"id": number, "patient_id": "P1", "slot_id": slot, "status": "confirmed", "version": 1,
                                  "phone_number": CALLER, "patient_name": "Vikram Kumar"})
    docs.rows_by_name["appointment_slots"].append({"id": "D05-20261224-0900", "doctor_id": "D05", "starts_at": "2026-12-24T09:00:00+05:30",
                                                   "ends_at": "2026-12-24T09:30:00+05:30"})
    return Talk(repo, docs, *plans)


ASK = "I want to reschedule the consultant on 30 December between three PM to 6PM. So which time is available?"


def test_the_callers_own_name_chooses_no_doctor_and_old_visits_are_not_read(phone):  # noqa: F811
    talk = vikram(phone)
    replies = says(talk, "What time is my appointment?", "Vikram Kumar.")
    assert "full name" in replies[0] and "Dr Meera Kulkarni" in replies[1] and "24 December" not in replies[1]
    assert talk.engine.talk_doctor != "D05"


def test_a_range_that_is_not_open_gets_an_honest_no_and_the_nearest_time(phone):  # noqa: F811
    talk = vikram(phone)
    reply = says(talk, "What time is my appointment?", "Vikram Kumar.", ASK)[2]
    assert "has nothing at that time. The closest is" in reply and reply.endswith("Is that time okay?") and "What day" not in reply
    assert len(talk.engine.state.slots) == 1 and talk.engine.state.slots[0]["doctor_id"] == "D06"
    assert talk.booked().count("D06-20261230-0900") == 1  # Nothing has moved yet.


def test_an_open_range_is_offered(phone):  # noqa: F811
    talk = vikram(phone)
    reply = says(talk, "What time is my appointment?", "Vikram Kumar.", "I want to reschedule it to 30 December, between 10 AM and 11 AM")[2]
    assert "I can move it to" in reply and "10:00 AM" in reply


def test_a_true_answer_about_the_visit_is_spoken(phone):  # noqa: F811
    talk = vikram(phone, tell("Your appointment with Dr Meera Kulkarni is at 9:00 AM. Would you like a later time?"))
    says(talk, "What time is my appointment?", "Vikram Kumar.", ASK)
    assert "is at 9:00 AM" in says(talk, "In that range?")[0]


@pytest.mark.parametrize("words, after, before, times", [
    ("reschedule tomorrow between three PM to 6PM", 900, 1080, ()), ("Can you book 3PM to 6PM any time slot", 900, 1080, ()),
    ("change it from 11 AM to 11:30 AM", None, None, (690,)), ("I am busy 3 PM to 6 PM", None, None, ())])
def test_a_range_is_a_range(words, after, before, times):
    wish = read_wish(words, date(2026, 12, 24))
    assert (wish.after, wish.before, wish.times) == (after, before, times)
