"""Many callers say "Hi" or their name while Mira is still saying her opening message. She stops, answers that, and then says the rest."""

import asyncio
from time import perf_counter

import pytest

from app.voice.mira_recording import NOTICE, CallRecorder
from app.voice.mira_voice import Playback
from test_mira_phone import phone  # noqa: F401
from test_mira_relisten import Line, utterance
from test_mira_whole_calls import fill, tell

WHO, HELP = "This is Mira from hospital reception.", "How can I help you today?"


def opened(phone, seconds, *plans, known=None, recorded=True):  # noqa: F811
    """A call in which the caller starts to speak this many seconds into the opening message."""
    _, repo, docs, _ = phone
    fill(repo, docs, known=known)
    line = Line(repo, docs, [], [], *plans)
    voice, line.spoken = line.voice, []
    voice.recorder = CallRecorder() if recorded else None

    async def emit(message):
        line.events.append(message)
        if message["event"] == "speak":
            line.spoken.append(message["text"])

    voice.emit = emit

    async def cut(after=seconds):
        voice.playback = Playback(voice.playback_id, perf_counter() - after - .5, None, voice.turn_id, perf_counter(), started=True, server_voiced=after > 0)
        await voice.speech_start()
        voice.input = None

    async def begin():
        await voice.start(voice.engine.opening(recorded=recorded))
        await cut()

    line.begin, line.cut = begin, cut
    return line


def run(line, *turns):
    async def call():
        await line.begin()
        for words in turns:
            await utterance(line, words, .95)

    asyncio.run(call())
    return line.spoken[1:]


@pytest.mark.parametrize("words, reply", [
    ("Hi.", f"Hi! {WHO} {NOTICE} {HELP}"), ("Hello?", f"Hi! {WHO} {NOTICE} {HELP}"), ("Good morning.", f"Good morning! {WHO} {NOTICE} {HELP}"),
    ("Hi, this is Kishore.", f"Hi Kishore! {WHO} {NOTICE} {HELP}"), ("Hello, my name is Kishore.", f"Hi Kishore! {WHO} {NOTICE} {HELP}"),
])
def test_an_early_hi_gets_a_hi_and_then_the_opening(phone, words, reply):  # noqa: F811
    assert run(opened(phone, 1), words) == [reply]


@pytest.mark.parametrize("words, hello", [("Hi.", "Hi!"), ("Hi Mira, this is Kishore.", "Hi Kishore!")])
def test_who_she_is_is_not_said_twice(phone, words, hello):  # noqa: F811
    assert run(opened(phone, 4), words) == [f"{hello} {NOTICE} {HELP}"]


def test_a_request_is_answered_after_the_opening(phone):  # noqa: F811
    spoken = run(opened(phone, 1, tell("Oh, that sounds painful. Since when has it been like this?")), "I have back pain.")
    assert spoken == [f"Hi! {WHO} {NOTICE} Oh, that sounds painful. Since when has it been like this?"]


def test_a_name_and_a_request(phone):  # noqa: F811
    spoken = run(opened(phone, 1, tell("Oh, that sounds painful. Since when has it been like this?")), "Hi, my name is Kishore and I have back pain.")
    assert spoken == [f"Hi Kishore! {WHO} {NOTICE} Oh, that sounds painful. Since when has it been like this?"]


def test_the_name_afterwards_does_not_start_it_again(phone):  # noqa: F811
    line = opened(phone, 1)

    async def call():
        await line.begin()
        await utterance(line, "Hi.", .95)
        line.voice.recorder.started = True  # They heard this one to its end.
        await utterance(line, "This is Kishore.", .95)

    asyncio.run(call())
    assert line.spoken[2] == f"Hi Kishore! {HELP}"


def test_interrupting_twice_says_hi_once(phone):  # noqa: F811
    line = opened(phone, 1, tell("Sure, I can help with that. What health problem are you having?"))

    async def call():
        await line.begin()
        await utterance(line, "Hi.", .95)
        await line.cut(3.6)
        await utterance(line, "I want to book an appointment.", .95)

    asyncio.run(call())
    assert line.spoken[2] == f"{NOTICE} Sure, I can help with that. What seems to be the problem?"


def test_a_saved_caller_is_welcomed_back(phone):  # noqa: F811
    assert run(opened(phone, 1, known="Kisho"), "Hi.") == [f"Hi Kisho, welcome back! {WHO} {NOTICE} {HELP}"]
    assert run(opened(phone, 1, known="Kisho"), "Hi, this is Kisho.")[0].startswith(f"Hi Kisho! {WHO} {NOTICE}")


def test_without_a_recording_there_is_no_notice(phone):  # noqa: F811
    assert run(opened(phone, 1, recorded=False), "Hi.") == [f"Hi! {WHO} {HELP}"]


def test_a_cough_starts_the_opening_again_and_an_emergency_comes_first(phone):  # noqa: F811
    line = opened(phone, 1)
    line.voice.levels.last = -20
    assert run(line, "") and WHO.removeprefix("This is ") in line.spoken[1]
    assert WHO not in run(opened(phone, 1), "My father is unconscious and not breathing.")[0]


def test_after_the_whole_opening_nothing_changes(phone):  # noqa: F811
    line = opened(phone, 1)

    async def call():
        await line.voice.start(line.voice.engine.opening(recorded=True))
        line.voice.playback, line.voice.recorder.started = None, True
        await utterance(line, "Hi, this is Kishore.", .95)

    asyncio.run(call())
    assert line.spoken[1] == f"Hi Kishore! {HELP}"
