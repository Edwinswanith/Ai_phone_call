"""The call of 28 December 2026, 16:36. "Hi Mira" was written "Hi, Meera", so she missed the greeting, corrected the caller and lost their name."""

import asyncio

import pytest

from app.voice.mira_phone_identity import plain_introduction
from test_mira_muffled_line import line_for
from test_mira_phone import phone  # noqa: F401
from test_mira_quick_steps import NEW, quick
from test_mira_relisten import answer, utterance
from test_mira_whole_calls import says, tell


@pytest.mark.parametrize("heard, meant", [
    ("Hi, Meera.", "Hi, Mira."), ("Hello Meera, my name is Kishore.", "Hello Mira, my name is Kishore."), ("Hi, Meera here.", "Hi, This is Meera."),
    ("My name is Meera.", "My name is Meera."), ("I want Dr Meera Kulkarni", "I want Dr Meera Kulkarni"), ("Yes, Meera Kulkarni is fine", "Yes, Meera Kulkarni is fine"),
])
def test_only_a_greeting_to_her_means_mira(heard, meant):
    assert plain_introduction(heard) == meant


def test_the_call_of_16_36_runs_smoothly(phone):  # noqa: F811
    talk = quick(phone, tell("Oh, I hope you feel better soon. Since when have you had this headache?"))
    talk.engine.last_reply = "Hi! This is Mira from hospital reception. This call is recorded. How can I help you today?"
    replies = says(talk, "Hi, Meera.", "Hi, Meera.", "Hi, Meera. My name is Kishore.", "Okay. I want to book an appointment here.", "Like, I have a headache.")
    assert replies[:4] == ["Yes, I'm listening. How can I help you today?", "Yes, I can hear you. Please go ahead.",
                           "Hi Kishore! How can I help you today?", f"Sure, I can help with that. {NEW}"]
    assert talk.engine.generate.await_count == 1 and talk.engine.talk_doctor is None


def test_isha_after_hi_meera_is_asked_about_and_chooses_no_doctor(phone):  # noqa: F811
    async def call():
        line = line_for(phone)
        turn = await utterance(line, "Hi, Meera. My name is Isha.", .737, [answer("Hi Meera. My name is Tisha.", .6)])
        assert turn["reply"] == "Hi! Sorry, I didn't catch your name. Who is calling, please?" and not line.talk.engine.talk_doctor

    asyncio.run(call())


def test_hello_while_times_are_open_keeps_the_offer(phone):  # noqa: F811
    talk = quick(phone, tell("Which time suits you?"))
    talk.engine.state.slots = talk.engine.calendar[:2]
    assert "I'm listening" not in says(talk, "Hi Mira")[0]
