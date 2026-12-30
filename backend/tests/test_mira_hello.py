"""The call of 28 December 2026, 14:56. "Hi, Edwin here" must get "Hi Edwin!", as from a person at the desk.

Mira knew the name, but the model was only told "From Wizard", so it said hello three times and explained that it was automated.
"""

import asyncio

import pytest

from app.voice.mira_phone_identity import patient_name
from test_mira_phone import phone  # noqa: F401
from test_mira_relisten import Line, answer, utterance
from test_mira_whole_calls import Talk, fill, says, tell


def new_caller(phone, *plans, known=None):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs, known=known)
    talk = Talk(repo, docs, *plans)
    talk.engine.last_reply = talk.engine.opening(recorded=True)
    return talk


@pytest.mark.parametrize("words", [
    "Hi. Edwin here. From Wizard.", "Hi, I am Edwin.", "Hello, this is Edwin.", "My name is Edwin.", "Hi, Edwin here.", "Myself Edwin, from Chennai.",
    "Good morning, Edwin speaking.", "Hi, I'm Edwin, calling from Green Tech.",
])
def test_a_name_is_greeted_like_a_person_does(phone, words):  # noqa: F811
    assert says(new_caller(phone), words) == ["Hi Edwin! How can I help you today?"]


def test_the_name_with_a_problem_gets_both(phone):  # noqa: F811
    talk = new_caller(phone, tell("Oh, that sounds painful. Since when has it been like this?"), tell("Dr Rao can help. What day would you like?"))
    replies = says(talk, "Hi, my name is Edwin and I have back pain", "Two days")
    assert replies[0] == "Hi Edwin! Oh, that sounds painful. Since when has it been like this?" and "Edwin" not in replies[1]


@pytest.mark.parametrize("words", ["I have had pain from yesterday, my name is Edwin", "Edwin here, from Monday I have fever"])
def test_since_when_is_not_a_place(phone, words):  # noqa: F811
    assert "How can I help" not in says(new_caller(phone, tell("I hope you feel better soon. What day would you like?")), words)[0]


def test_a_lost_name_is_asked_for_once(phone):  # noqa: F811
    replies = says(new_caller(phone, tell("Hello, how can I help you today?")), "Hi. Here.", "Edwin", "I'm")
    assert replies[0] == "Hi! Sorry, I didn't catch your name. Who is calling, please?" and replies[1] == "Hi Edwin! How can I help you today?"
    assert "catch your name" not in replies[2]


def test_after_the_question_a_problem_is_not_a_name(phone):  # noqa: F811
    talk = new_caller(phone, tell("I hope you feel better soon. Since when?"))
    assert says(talk, "Hi. Here.", "Fever")[1] == "I hope you feel better soon. Since when?" and talk.engine.name is None


def test_a_known_caller_is_greeted_by_name_only_once(phone):  # noqa: F811
    talk = new_caller(phone, known="Kisho")
    assert "Hello Kisho" in talk.engine.last_reply and says(talk, "This is Kisho.")[0].startswith("Thank you, Kisho.")


@pytest.mark.parametrize("model, spoken", [
    ("Hello, this is Apollo Hospital. How can I help you today?", "Hi! What can I do for you?"),
    ("I am an automated assistant here to help with health visits. How can I assist you today?", "What can I do for you?"),
    ("Hello, how can I help you today? Are you looking to book an appointment?", "Hi! What can I do for you? Are you looking to book an appointment?"),
])
def test_no_second_hello_and_no_talk_about_machines(phone, model, spoken):  # noqa: F811
    talk = new_caller(phone, tell(model))
    talk.engine.last_reply = "Hello, this is Mira from hospital reception. How can I help you today?"
    assert says(talk, "Hi, good afternoon to you") == [spoken]


def test_the_hospital_is_still_named_when_asked(phone):  # noqa: F811
    assert "Apollo" in says(new_caller(phone, tell("Hi, this is Apollo Hospital. How can I help you?")), "Is this Apollo?")[0]


@pytest.mark.parametrize("words", ["Are you a robot?", "Are you a real person?", "Am I talking to a machine?"])
def test_a_direct_question_is_still_answered_honestly(phone, words):  # noqa: F811
    reply = says(new_caller(phone), words)[0]
    assert "digital receptionist" in reply and "not a person" in reply and "automated" not in reply


@pytest.mark.parametrize("first, again, heard, reply", [
    ("Hi. Here.", "Hi. Edwin here.", "Hi. Edwin here.", "Hi Edwin! How can I help you today?"),
    ("I'm admin.", "I'm Edwin.", "I'm Edwin.", "Hi Edwin! How can I help you today?"),
    ("Yeah. I'm... Vikram here.", "Yeah, I'm Kishore here.", "Yeah, I'm Kishore here.", "Hi Kishore! How can I help you today?"),
    ("Vikram here.", "", "Vikram here.", "Hi! Sorry, I didn't catch your name. Who is calling, please?"),
    ("Hi. Here.", "Hi. Here.", "Hi. Here.", "Hi! Sorry, I didn't catch your name. Who is calling, please?"),
])
def test_an_unclear_hello_is_listened_to_again(phone, first, again, heard, reply):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs, known=None)

    async def call():
        line = Line(repo, docs, [], [])
        turn = await utterance(line, first, .55, [answer(again)])
        assert turn["heard"] == heard and turn["reply"] == reply and line.clips[0][1] is True

    asyncio.run(call())


def test_a_clear_hello_is_not_listened_to_twice(phone):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs, known=None)

    async def call():
        line = Line(repo, docs, [], [])
        assert (await utterance(line, "Hi. Edwin here.", .95))["reply"].startswith("Hi Edwin!") and not line.clips

    asyncio.run(call())


@pytest.mark.parametrize("words", ["I'm", "Im", "It's", "That's", "I'll", "I’m"])
def test_these_are_never_names(words):
    assert patient_name(words) is None


@pytest.mark.parametrize("words", ["Hi. I'm.", "I'm... I'm", "This is I'm", "I'm here", "Yes, I'm here.", "I'm I'm here", "I am, I am here", "Yeah. I'm... here."])
def test_an_unfinished_introduction_is_not_greeted_by_name(phone, words):  # noqa: F811
    talk = new_caller(phone, tell("Yes, tell me, what do you need?"))
    reply = says(talk, words)[0]
    assert talk.engine.name is None and "I'm!" not in reply and "Im!" not in reply and "Hi I" not in reply, reply


def test_the_model_does_not_greet_with_a_name_it_picked_up(phone):  # noqa: F811
    assert "Isha" not in says(new_caller(phone, tell("Hi Isha! What do you need?")), "Yeah. Isha is my, no")[0]


def test_the_prompt_never_talks_about_machines():
    import re

    from app.voice.mira_prompt import PHONE_PROMPT

    assert not re.search(r"\b(?:ai|automated|automatic|assistant|bot|robot|virtual|machine|computer)\b", PHONE_PROMPT, re.I)
