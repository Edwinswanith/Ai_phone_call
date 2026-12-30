"""The call of 28 December 2026, 17:25. It booked, but "after 3 PM" got morning times without a word, and "11 AM" was asked three times."""

import pytest

from test_mira_phone import phone  # noqa: F401
from test_mira_quick_steps import quick
from test_mira_whole_calls import book, says, tell

OFFER = "Dr Vikram Balan is free on Wednesday 30 December at 11:00 AM and 11:30 AM. Which one suits you?"


def offered(phone, *plans):  # noqa: F811
    talk = quick(phone, *plans)
    engine = talk.engine
    engine.name, engine.talk_doctor, engine.reason_asked, engine.when_asked, engine.last_reply = "Kishore", "D05", True, True, OFFER
    engine.ask_reason = False
    engine.state.slots = [slot for slot in engine.calendar if slot["id"] in {"D05-20261230-1100", "D05-20261230-1130"}]
    assert len(engine.state.slots) == 2
    return talk


@pytest.mark.parametrize("words", ["So fine. You book the level.", "Yes. Lovely name is fine.", "Leaven is good for me", "Yes, a lemon"])
def test_a_word_that_sounds_like_an_offered_time_is_left_to_the_model(phone, words):  # noqa: F811
    """No list of wrong words: the model hears which times were offered, and the final question still says the time."""
    talk = offered(phone, book("D05-20261230-1100"))
    reply = says(talk, words)[0]
    assert "shall I book" in reply and "11:00 AM" in reply and talk.booked() == []
    assert "You just offered 11:00 AM or 11:30 AM." in talk.engine.generate.await_args.args[1].system_instruction


def test_yes_to_a_yes_or_no_question_needs_no_model(phone):  # noqa: F811
    talk = offered(phone)
    talk.engine.state.slots = talk.engine.state.slots[:1]
    talk.engine.last_reply = "Sorry, I couldn't hear that. Is 11:00 AM okay, yes or no?"
    assert "shall I book" in says(talk, "Yes. Yes.")[0] and talk.engine.generate.await_count == 0


def test_asking_again_for_a_late_time_gets_an_answer(phone):  # noqa: F811
    talk = offered(phone, tell("6 PM is not free. Would another time work?"), tell("There are no slots after 8:00 PM. Would another time work?"))
    first, second = says(talk, "I want 8 PM. Is that time free?", "I want after 8PM. 8PM to 9PM. So any time is available that time?")
    assert first.startswith("Sorry, nobody in") and "The latest is with" in first
    assert "has nothing after" in second and second.endswith("or is the morning better for you?"), second
