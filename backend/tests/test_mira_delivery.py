"""The way Mira speaks: natural sentences with every fact kept, and voice settings that can never silence her."""

import asyncio
import json
import re
from urllib.parse import parse_qs, urlparse

import pytest
from websockets.exceptions import InvalidHandshake
from websockets.protocol import State

from app.voice import deepgram_speech, mira_phone_identity, mira_providers
from app.voice.mira_delivery import _PLAIN, as_spoken
from app.voice.mira_phone_identity import EMERGENCY_GUIDANCE
from app.voice.mira_providers import MiraFlux
from conftest import make_settings
from test_mira_phone import phone  # noqa: F401
from test_mira_whole_calls import Talk, book, fill, kishos_visit, says


@pytest.mark.parametrize(("written", "spoken"), [
    ("For Kisho, shall I book an appointment with Dr Vikram Balan on Wednesday 30 December 2026 at 11:30 AM IST?",
     "So, that's Dr Vikram Balan, on Wednesday, 30 December, at 11:30 AM, for Kisho. Shall I book it?"),
    ("For Kisho, shall I move your appointment from Dr Vikram Balan on Wednesday 30 December 2026 at 11:00 AM IST to Dr Vikram Balan on "
     "Wednesday 30 December 2026 at 11:30 AM IST?",
     "So, for Kisho, that's Dr Vikram Balan, on Wednesday, 30 December. We'd change it from 11:00 AM, to 11:30 AM. Shall I move it?"),
    ("For Kisho, shall I move your appointment from Dr Vikram Balan on Wednesday 30 December 2026 at 11:00 AM IST to Dr Vikram Balan on "
     "Thursday 31 December 2026 at 09:00 AM IST?",
     "So, for Kisho, that's Dr Vikram Balan. We'd change it from Wednesday, 30 December, at 11:00 AM, to Thursday, 31 December, at 9:00 AM. "
     "Shall I move it?"),
    ("I don't have the fees here.", "I don't have the fees here."),
])
def test_the_final_question_has_pauses_and_every_fact(written, spoken):
    assert as_spoken(written) == spoken


def test_the_real_questions_are_the_ones_that_are_reworded(phone):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs)
    booking = says(Talk(repo, docs, book("D06-20261230-1100")), "Knee pain, Wednesday 11 AM")[-1]
    assert as_spoken(booking) == "So, that's Dr Meera Kulkarni, on Wednesday, 30 December, at 11:00 AM, for Kisho. Shall I book it?"


@pytest.mark.parametrize(("words", "ending"), [("Cancel my appointment", "Shall I cancel it?"), ("Change my appointment to 11:30", "Shall I move it?")])
def test_changes_are_reworded_too(phone, words, ending):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs)
    kishos_visit(docs)
    reply = as_spoken(says(Talk(repo, docs), words, "Doctor Vikram Balan")[-1])
    assert reply.startswith("So, ") and reply.endswith(ending) and all(fact in reply for fact in ("Kisho", "Vikram Balan", "30 December", "11:00 AM"))


class Socket:
    state = State.OPEN

    def __init__(self):
        self.packets = [b"\x01\x00" * 80, json.dumps({"type": "SpeechMetadata"})]

    async def send(self, _):
        pass

    async def recv(self):
        return self.packets.pop(0)

    async def close(self):
        pass


@pytest.mark.parametrize(("options", "refused", "expected"), [
    ({}, False, [{"expressivity": ["1"], "speed": ["0.9"]}]),  # The voice the user chose.
    ({"mira_voice_expressivity": 0, "mira_voice_speed": 1.0}, False, [{}]),
    ({"mira_voice_expressivity": 2, "mira_voice_speed": 1.0}, False, [{"expressivity": ["2"]}]),
    ({}, True, [{"expressivity": ["1"], "speed": ["0.9"]}, {}]),
])
def test_delivery_settings_are_sent_and_a_refusal_never_silences_mira(monkeypatch, options, refused, expected):
    asked = []

    async def connect(url, **_):
        query = parse_qs(urlparse(url).query)
        asked.append({key: query[key] for key in ("expressivity", "speed") if key in query})
        if refused and asked[-1]:
            raise InvalidHandshake("no")
        return Socket()

    monkeypatch.setattr(mira_providers, "connect", connect)
    monkeypatch.setattr(deepgram_speech, "connect", connect)

    async def speak():
        async with MiraFlux(make_settings(deepgram_api_key="test-key", **options)) as flux:
            return b"".join([chunk async for chunk in flux.stream("flux-priya-en", "Hello")])

    assert asyncio.run(speak()) and asked == expected


@pytest.mark.parametrize(("written", "spoken"), [
    ("I can't advise on medicines or treatment, but a doctor can. What day and time would you like to come?",
     "Sorry, I can't advise on medicines. The doctor can tell you. What day and time would you like to come?"),
    ("Okay, I've dropped that request. What time would suit you better?", "Okay, I won't book that. What time would suit you better?"),
    ("Your previous appointment records show Dr Meera Kulkarni, Monday 7 December, 10:00 AM IST.", "I can see your earlier visits: Dr Meera Kulkarni, Monday 7 December, 10:00 AM."),
    ("Your appointment is cancelled. Is there anything else I can help with?", "Done, your appointment is cancelled. Anything else I can help you with?"),
])
def test_the_applications_words_sound_like_a_receptionist(written, spoken):
    assert as_spoken(written) == spoken


def test_no_system_words_are_left():
    """Nobody at a reception desk says these."""
    for sentence in _PLAIN.values():
        assert not re.search(r"\b(?:demo|simulat\w*|proposal|verif\w*|records?|request|system|directory|selection|specialty|IST)\b", sentence, re.I), sentence


@pytest.mark.parametrize(("slot", "other", "words"), [
    ("D06-20261225-1000", False, "Done, Kisho. You're booked with Dr Meera Kulkarni tomorrow at 10:00 AM."),
    ("D06-20261228-1000", False, "Done, Kisho. You're booked with Dr Meera Kulkarni on Monday at 10:00 AM."),
    ("D06-20261228-1000", True, "Done. Ravi is booked with Dr Meera Kulkarni on Monday at 10:00 AM."),
])
def test_the_booking_is_said_with_the_right_name_and_day(phone, slot, other, words):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs)
    engine = Talk(repo, docs).engine
    engine.for_someone_else, engine.name = other, "Ravi Kumar" if other else None
    assert engine._booked_words(next(row for row in engine.calendar if row["id"] == slot)) == words


@pytest.mark.parametrize(("written", "spoken"), [
    ("Done, Kisho. You're booked with Dr Meera Kulkarni tomorrow at 10:00 AM. Is there anything else I can help with?",
     "Done, Kisho, you're all booked! That's Dr Meera Kulkarni, tomorrow at 10:00 AM. Anything else I can help you with?"),
    ("Done. You're booked with Dr Meera Kulkarni today at 4:00 PM.", "Done, you're all booked! That's Dr Meera Kulkarni, today at 4:00 PM."),
    ("Done. Ravi is booked with Dr Meera Kulkarni on Monday, 4 January, at 10:00 AM.",
     "Done, Ravi is all booked! That's Dr Meera Kulkarni, on Monday, 4 January, at 10:00 AM."),
    ("May I have your name, please?", "And, what's your name, please?"),
    ("To protect your privacy, what day and time is your appointment? Or which doctor is it with?",
     "Just to keep your details safe, what day and time is your appointment? Or which doctor is it with?"),
])
def test_the_fixed_sentences_have_the_chosen_style(written, spoken):
    assert as_spoken(written) == spoken


def test_saying_a_sentence_again_changes_nothing_more():
    """ "Sorry, what?" makes her repeat the words that were already reworded."""
    booked = "Done, Kisho. You're booked with Dr Meera Kulkarni tomorrow at 10:00 AM."
    for written in (*_PLAIN, booked, booked.replace("Done, Kisho. You're", "Done. Ravi is")):
        assert as_spoken(as_spoken(written)) == as_spoken(written), written


@pytest.mark.parametrize("pattern", ["ASKS_WHEN", "ASKS_REASON", "HOW_LONG", "HELP_QUESTION", "MORE_QUESTION", "HOW_CAN_I_HELP", "OTHER_DOCTOR", "BOOK_THAT"])
def test_the_engine_still_knows_which_question_it_asked(pattern):
    listens = getattr(mira_phone_identity, pattern)
    for written in _PLAIN:
        if listens.search(written):
            assert listens.search(as_spoken(written)), written


def test_safety_sentences_are_never_reworded():
    for sentence in (EMERGENCY_GUIDANCE, "This call is recorded.", "Your appointment is confirmed.", "I'll connect you to hospital reception."):
        assert as_spoken(sentence) == sentence
