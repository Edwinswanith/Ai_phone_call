"""The call of 28 December 2026, 16:30. "A little bleeding in my hand" ended the call as an emergency, and Kishore came out as Tishore."""

import pytest

from app.services.mira_gemini import clean_reply
from app.services.mira_safety import BLEEDING_CHECK, EMERGENCY
from app.voice.mira_hearing import likely_name
from test_mira_hello import new_caller
from test_mira_phone import phone  # noqa: F401
from test_mira_whole_calls import says, tell

WORDS = "So I have a like, a little blood bleeding in my hand. So now I would like to be visit in the hospital for that."
OFFER = "Dr Nisha Krishnan in general medicine can see you. What day and time would you like to come?"


@pytest.mark.parametrize("answer", ["No", "No, it's not heavy", "No, just a little", "It has stopped now", "Not that heavy"])
def test_a_little_bleeding_is_asked_about_and_the_booking_goes_on(phone, answer):  # noqa: F811
    talk = new_caller(phone, tell(OFFER))
    replies = says(talk, WORDS, answer)
    assert replies == [BLEEDING_CHECK, OFFER] and "112" in BLEEDING_CHECK.replace(" ", "")
    assert "no emergency now" in talk.engine.generate.await_args.args[1].system_instruction


@pytest.mark.parametrize("answer", ["Yes", "Yes, it's not stopping", "It is heavy", "No, it won't stop", "It's still bleeding", "It is a lot", "It didn't stop"])
def test_real_bleeding_is_still_an_emergency(phone, answer):  # noqa: F811
    talk = new_caller(phone, tell(OFFER))
    says(talk, WORDS, answer)
    assert talk.log[-1][2] == "phone_emergency"


@pytest.mark.parametrize("words", ["There is heavy bleeding in my hand", "a small cut and the bleeding is not stopping", "Little bleeding, and he is unconscious"])
def test_danger_is_not_asked_about(phone, words):  # noqa: F811
    assert EMERGENCY.search(clean_reply(words))
    talk = new_caller(phone)
    says(talk, words)
    assert talk.log[-1][2] == "phone_emergency"


@pytest.mark.parametrize("words", ["My mother is vomiting a little blood", "A little bleeding from my head after I fell", "I am pregnant and have a little bleeding"])
def test_dangerous_places_do_not_get_the_mild_question(phone, words):  # noqa: F811
    assert BLEEDING_CHECK not in says(new_caller(phone, tell("Tell me more.")), words)[0]


def test_it_can_still_become_an_emergency_later(phone):  # noqa: F811
    talk = new_caller(phone, tell(OFFER))
    says(talk, WORDS, "No", "Now it is bleeding heavily")
    assert talk.log[-1][2] == "phone_emergency"


@pytest.mark.parametrize("heard, name", [("Tishore", "Kishore"), ("Kishore", None), ("Krishna", None), ("Tisha", None), ("Edwin", None), ("Suresha", None),
                                         ("Jonathan", None), ("Kishore Kumar", None)])
def test_only_a_name_that_nobody_has_is_questioned(heard, name):
    assert likely_name(heard) == name


def test_tishore_is_asked_about_once(phone):  # noqa: F811
    assert says(new_caller(phone), "This is Tishore.", "Yes") == ["Hi! Did you say Kishore?", "Hi Kishore! How can I help you today?"]
    replies = says(new_caller(phone), "This is Tishore.", "No", "Tishore")
    assert replies[1] == "Sorry about that. What is your name, please?" and "Tishore" in replies[2] and "Did you say" not in replies[2]


def test_a_request_instead_of_an_answer_goes_on(phone):  # noqa: F811
    talk = new_caller(phone, tell("Sure. What health problem are you having?"))
    assert says(talk, "This is Tishore.", "I want to book an appointment")[1] == "Sure. What health problem are you having?" and talk.engine.name == "Tishore"
