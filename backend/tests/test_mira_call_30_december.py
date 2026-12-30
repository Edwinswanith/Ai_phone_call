"""The call of 30 December 2026, 12:28. "You can, Meera" became the patient's name, and a refused doctor was offered again."""

import pytest

from app.voice.mira_phone_identity import plain_introduction
from test_mira_phone import phone  # noqa: F401
from test_mira_quick_steps import quick
from test_mira_whole_calls import Talk, book, fill, says, tell


@pytest.mark.parametrize(("heard", "meant"), [
    ("Yeah. You can, Meera.", "Yeah. You can, Mira."), ("Yes, go ahead, Meera", "Yes, go ahead, Mira"), ("No, thank you so much Meera.", "No, thank you so much Mira."),
    ("My name is, Meera.", "My name is, Meera."), ("Yeah, it is Meera.", "Yeah, it is Meera."), ("Book it for Meera.", "Book it for Meera."),
    ("Meera.", "Meera."), ("Yes, Dr Meera.", "Yes, Dr Meera."), ("Yeah, you can book Dr Meera Kulkarni.", "Yeah, you can book Dr Meera Kulkarni.")])
def test_a_yes_that_ends_with_her_name_is_said_to_mira(heard, meant):
    assert plain_introduction(heard) == meant


def test_the_yes_books_at_once_under_the_callers_own_name(phone):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs)
    talk = Talk(repo, docs, book("D06-20261230-1100"))
    replies = says(talk, "Knee pain, Wednesday 11 AM", "Yeah. You can, Meera.")
    assert replies[-1].startswith("Done, Kisho.") and "Meera" not in replies[-1].split("booked with")[0]
    assert [row["patient_name"] for row in docs.rows_by_name["appointments"] if row["slot_id"] == "D06-20261230-1100"] == ["Kisho"]


@pytest.mark.parametrize(("words", "doctor"), [
    ("I'm not quite good with that, so I would like to see any other topic on Wednesday.", "Dr Vikram Balan"),
    ("Yes, that's good. Wednesday.", "Dr Meera Kulkarni"), ("No problem, that's good. Wednesday.", "Dr Meera Kulkarni")])
def test_not_good_is_no_yes_to_another_doctor(phone, words, doctor):  # noqa: F811
    """The model rightly went back to the first doctor, and the application replaced that with the doctor they had refused."""
    first, other = ("D05-20261230-1100", "D05-20261230-1130"), ("D06-20261230-1100", "D06-20261230-1130")
    talk = quick(phone, tell(f"No problem. {doctor} is free on Wednesday at 11:00 AM and 11:30 AM. Which one suits you?",
                             *(first if doctor == "Dr Vikram Balan" else other)))
    engine = talk.engine
    engine.name, engine.talk_doctor, engine.reason_asked, engine.when_asked, engine.ask_reason = "Kishore", "D05", True, True, False
    engine.last_reply = "Sorry, nobody in Orthopaedics has a time that late. The latest is with Dr Meera Kulkarni, on Wednesday 30 December at 1:30 PM. " \
                        "Would you like to see Dr Meera Kulkarni instead?"
    engine.state.slots = [slot for slot in engine.calendar if slot["id"] == "D06-20261230-1130"]
    reply = says(talk, words)[0]
    assert doctor in reply and ({"Dr Vikram Balan", "Dr Meera Kulkarni"} - {doctor}).pop() not in reply
