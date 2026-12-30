"""The call of 28 December 2026, 16:03, booked correctly. But plain steps waited 1.3 to 1.9 seconds for the model, and "9 AM" came out as
"the name name", which cost one more listening."""

import asyncio

import pytest

from app.voice.mira_hearing import likely_time
from test_mira_hello import new_caller
from test_mira_muffled_line import line_for
from test_mira_phone import phone  # noqa: F401
from test_mira_relisten import utterance
from test_mira_whole_calls import says, tell

NEW, WHEN = "What health problem are you having?", "Dr Meera Kulkarni in orthopaedics can see you. What day and time would you like to come?"


def quick(phone, *plans):  # noqa: F811
    talk = new_caller(phone, *plans)
    talk.engine.quick = talk.engine.ask_when = talk.engine.ask_reason = True
    return talk


def test_the_call_of_16_03_needs_the_model_only_twice(phone):  # noqa: F811
    talk = quick(phone, tell("Oh, I hope you feel better soon. Since when have you had this bone pain?"), tell(WHEN))
    replies = says(talk, "Hi Mira. This is Kishore.", "So I would like to book an appointment in your hospital.", "So I have a bone pain", "Like, past two days.",
                   "So I would like to visit her tomorrow.", "Okay. The name name is works for me. You get it.", "Yes. Book.")
    assert replies[1] == f"Sure, I can help with that. {NEW}"
    assert replies[4] == "Tomorrow, Dr Meera Kulkarni is free at 9:00 AM and 9:30 AM. Which one suits you?"
    assert "Kishore" in replies[5] and "9:00 AM" in replies[5] and "shall I book" in replies[5]
    assert talk.booked() == ["D06-20261225-0900"] and talk.engine.generate.await_count == 2


@pytest.mark.parametrize("words", ["I want to book an appointment for my mother", "I want to book an appointment with Dr Meera", "I need an appointment tomorrow",
                                   "I want to book an appointment for fever", "Can I book an appointment for a headache?", "I want to cancel my appointment",
                                   "I don't want an appointment"])
def test_anything_more_than_the_wish_is_not_a_quick_step(phone, words):  # noqa: F811
    talk = quick(phone, tell("Tell me more."), tell("Tell me more."))
    assert NEW not in says(talk, words)[0]


@pytest.mark.parametrize("words", ["Tomorrow evening", "Tomorrow after 11", "Not tomorrow", "Tomorrow with another doctor", "Tomorrow at 10", "Tomorrow for my son",
                                   "Is tomorrow possible?", "On Sunday"])
def test_a_day_with_a_condition_is_not_a_quick_step(phone, words):  # noqa: F811
    talk = quick(phone, *[tell("I'll check that for you.")] * 3)
    talk.engine.talk_doctor, talk.engine.when_asked, talk.engine.last_reply = "D06", True, WHEN
    says(talk, words)
    assert talk.log[-1][2] != "quick_step"


def test_a_different_day_works_too(phone):  # noqa: F811
    talk = quick(phone)
    talk.engine.talk_doctor, talk.engine.last_reply = "D05", WHEN
    assert says(talk, "I can come on Monday")[0] == "On Monday, Dr Vikram Balan is free at 11:00 AM and 11:30 AM. Which one suits you?"


@pytest.mark.parametrize("words, time", [("the name name is works for me", 540), ("okay fine", None), ("any one is okay", None), ("that works for me", None),
                                         ("i am fine with that", None), ("hello new year", None), ("the second one works", None)])
def test_only_a_sound_like_the_time_counts(words, time):
    assert likely_time(words, [540, 570]) == time


def test_a_time_that_is_understood_is_not_listened_to_twice(phone):  # noqa: F811
    async def call():
        line = line_for(phone)
        engine = line.talk.engine
        engine.name = "Kishore"
        engine.state.slots = [slot for slot in engine.calendar if slot["id"] in {"D06-20261225-0900", "D06-20261225-0930"}]
        engine.last_reply = "Tomorrow, Dr Meera Kulkarni is free at 9:00 AM and 9:30 AM. Which one suits you?"
        turn = await utterance(line, "Okay. The name name is works for me.", .389)
        assert not line.clips and "9:00 AM" in turn["reply"] and "shall I book" in turn["reply"]

    asyncio.run(call())
