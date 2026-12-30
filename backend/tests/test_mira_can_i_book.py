"""The call of 28 December 2026, 16:59. The caller agreed twice, was asked the same question again, and hung up without a visit."""

import pytest

from app.voice.mira_phone_identity import agrees
from test_mira_phone import phone  # noqa: F401
from test_mira_quick_steps import quick
from test_mira_whole_calls import says, tell

PENDING = {"operation": "book", "slot": {"starts_at": "2026-12-25T09:00:00+05:30", "doctor": "Dr Meera Kulkarni"}}


def test_the_call_of_16_59_is_booked(phone):  # noqa: F811
    talk = quick(phone, tell("Sure! What is the visit about?"),
                 tell("I am sorry you are feeling unwell. Dr Meera Kulkarni in orthopaedics has 9:00 AM free tomorrow. Shall I book that?", "D06-20261225-0900"))
    talk.engine.name = "Vikram"
    replies = says(talk, "Hello, Meera. So I want to book a consultant tomorrow 9AM.", "So I have a knee pain. Past two days.", "Okay.", "Okay. Can I book this?")
    assert replies[1].endswith("Is that time okay?") and "shall I book" in replies[2]
    assert replies[3].startswith("Done, Vikram.") and talk.booked() == ["D06-20261225-0900"]


@pytest.mark.parametrize("words, yes", [
    ("Okay. Can I book this?", True), ("Yes, can you book it please?", True), ("Can you book it?", True), ("Yeah. Yeah, please can you book this for me?", True),
    ("Can I book this?", False), ("Okay, can I book this tomorrow?", False), ("Okay. Can I book this for my mother?", False), ("Okay, can I book another one?", False),
    ("No. Can you book it?", False), ("Can you not book it?", False), ("Okay, can I book this at 10 AM?", False), ("Okay. Can I change this?", False)])
def test_only_a_wish_to_book_exactly_this_is_a_yes(words, yes):
    assert agrees(words, PENDING) == yes


@pytest.mark.parametrize("operation", ["cancel", "reschedule"])
def test_it_never_agrees_to_another_change(operation):
    assert not agrees("Okay. Can I book this?", PENDING | {"operation": operation})
