"""The call of 28 December 2026, 15:33, from a phone with a very muffled sound.

"Kishore" came out as "Krishna", with and without the word list. Saying the name again changed nothing. "11 AM works for me" came
out as "Hello, New Year" with 0.12, and Mira answered "Happy New Year!".
"""

import asyncio

import numpy as np
import pytest

from app.voice.mira_hearing import from_word_list
from app.voice.mira_relisten import clearer
from test_mira_hello import new_caller
from test_mira_phone import phone  # noqa: F401
from test_mira_relisten import Line, answer, utterance
from test_mira_whole_calls import fill, says, tell

DOCTORS = {"dr", "nisha", "krishnan", "isha", "bhat", "tara", "sen"}


@pytest.mark.parametrize("name, listed", [("Krishna", True), ("Isha", True), ("Krishnan", True), ("Kishore", False), ("Edwin", False),
                                          ("Asha", False), ("Tarun", False), ("Ravi Bhatt", False)])
def test_a_name_close_to_a_doctor_is_checked(name, listed):
    assert from_word_list(name, DOCTORS) is listed


def line_for(phone, *plans):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs, known=None)
    line = Line(repo, docs, [], [], *plans)
    line.talk.engine.doctor_names |= DOCTORS
    line.talk.engine.last_reply = line.talk.engine.opening(recorded=True)
    return line


def test_krishna_is_listened_to_again_without_the_word_list(phone):  # noqa: F811
    async def call():
        line = line_for(phone)
        turn = await utterance(line, "So my name is Krishna.", .95, [answer("So my name is Kishore.", .9)])
        assert turn["reply"] == "Hi Kishore! How can I help you today?" and line.clips[0][1] is True

    asyncio.run(call())


def test_a_real_krishna_stays_krishna(phone):  # noqa: F811
    async def call():
        turn = await utterance(line_for(phone), "My name is Krishna.", .9, [answer("My name is Krishna.", .9)])
        assert turn["reply"] == "Hi Krishna! How can I help you today?"

    asyncio.run(call())


def test_saying_the_name_again_corrects_it_also_when_it_is_unclear(phone):  # noqa: F811
    async def call():
        line = line_for(phone)
        line.talk.engine.name, line.talk.engine.greeted = "Krishna", True
        turn = await utterance(line, "My name is Kishore.", .55, [answer("My name is Kishore.", .57)])
        assert turn["reply"] == "Sorry about that, Kishore. How can I help you today?" and line.talk.engine.name == "Kishore"

    asyncio.run(call())


def test_what_is_my_name_gets_the_name(phone):  # noqa: F811
    asked = "tell_saved_name", {}
    replies = says(new_caller(phone, asked), "My name is Krishna", "So what's my name?", "No, Kishore")
    assert replies[1] == "I have you as Krishna. Is that right?" and replies[2] == "Sorry about that, Kishore. How can I help you today?"
    assert says(new_caller(phone, asked), "My name is Krishna", "By which name did you save me?", "No", "Kishore")[2:] == [
        "Sorry about that. What is your name, please?", "Sorry about that, Kishore. How can I help you today?"]


def test_the_right_name_carries_on(phone):  # noqa: F811
    assert says(new_caller(phone, ("tell_saved_name", {})), "My name is Edwin", "What's my name?", "Yes that's right")[2] == "Thank you. How can I help you today?"


def test_a_guessed_answer_to_the_times_becomes_a_yes_or_no_question(phone):  # noqa: F811
    async def call():
        line = line_for(phone, tell("Happy New Year! How can I help?"))
        engine = line.talk.engine
        engine.name = "Kishore"
        engine.state.slots = sorted((slot for slot in engine.calendar if slot["doctor_id"] == "D05"), key=lambda slot: slot["starts_at"])[:2]
        first, second = (int(slot["starts_at"][11:13]) for slot in engine.state.slots)
        engine.last_reply = f"{engine.state.slots[0]['doctor']} is free at {first}:00 AM and {second}:30 AM. Which is easier?"
        turn = await utterance(line, "Hello, New Year.", .124, [None])
        assert turn["reply"].startswith("Sorry, the line isn't clear. Is ") and "New Year" not in turn["reply"] and len(engine.state.slots) == 1

    asyncio.run(call())


def test_a_guess_that_is_clear_the_second_time_is_used(phone):  # noqa: F811
    async def call():
        line = line_for(phone, tell("I hope you feel better soon. Since when?"))
        turn = await utterance(line, "I have a sieve her.", .1, [answer("I have a fever now.", .9)])
        assert turn["heard"] == "I have a fever now." and turn["heard_first"] == "I have a sieve her." and line.clips[0][1] is False

    asyncio.run(call())


def test_a_clear_turn_is_not_listened_to_twice(phone):  # noqa: F811
    async def call():
        line = line_for(phone, tell("I hope you feel better soon. Since when?"))
        await utterance(line, "I have a fever now.", .5)
        assert not line.clips

    asyncio.run(call())


def test_five_in_the_evening_gets_the_latest_time_and_not_a_list(phone):  # noqa: F811
    talk = new_caller(phone, tell("I hope you feel better soon. Dr Rao can see you. What day and time would you like?"),
                      tell("We don't have evening slots available. Which works best for you?"))
    row = next(row for row in talk.engine.schedule[0])
    talk.engine.talk_doctor = row["id"]
    reply = says(talk, "I have back pain for one week", "I would like to come in the evening at 5 PM")[1]
    assert "has a time that late. The latest is with" in reply


def test_the_same_wrong_name_twice_is_spelled(phone):  # noqa: F811
    replies = says(new_caller(phone), "My name is Krishna", "My name is Krishna", "No, K I S H O R E")
    assert replies[1:] == ["I'm hearing Krishna. Is that right? If not, please spell it for me.", "Sorry about that, Kishore. How can I help you today?"]


def test_the_same_right_name_twice_goes_on(phone):  # noqa: F811
    assert says(new_caller(phone), "My name is Edwin", "My name is Edwin", "Yes")[2] == "Thank you. How can I help you today?"


def test_the_offered_times_are_expected_in_the_second_listening(phone):  # noqa: F811
    async def call():
        line = line_for(phone)
        engine, expected = line.talk.engine, []
        engine.name = "Kishore"
        engine.state.slots = [slot for slot in engine.calendar if slot["id"] in {"D11-20261225-1100", "D11-20261225-1230"}]
        engine.last_reply = "Dr Nisha Krishnan is free tomorrow at 11:00 AM and 12:30 PM. Which is easier?"

        async def hear(audio, *, names, expected=()):
            line.clips.append(expected)
            return answer("Yeah. 11 AM works for me.", .65)

        line.voice.listen_twice(hear)
        turn = await utterance(line, "Yeah. Allow me if works for me.", .41)
        assert line.clips == [("11 AM", "12:30 PM")] and "11:00 AM" in turn["reply"] and "shall I book" in turn["reply"]

    asyncio.run(call())


def test_only_a_muffled_sound_is_lifted():
    t = np.arange(8000) / 8000
    low, high = 8000 * np.sin(2 * np.pi * 400 * t), np.sin(2 * np.pi * 2800 * t)
    clear, muffled = ((low + size * high).astype("<i2").tobytes() for size in (2000, 300))
    assert clearer(clear) == clear
    share = [np.abs(np.fft.rfft(np.frombuffer(sound, "<i2")))[2800] for sound in (muffled, clearer(muffled))]
    assert 3 < share[1] / share[0] < 6 and clearer(b"") == b""
