"""The call of 31 December 2026, 11:32. One reply came in a much deeper voice, several seconds of speech were not written, and
Mira said "I'll note that down" about words that nobody had understood."""

import asyncio
from types import SimpleNamespace

import numpy as np
import pytest
from google.genai import types

from app.services.mira_conversation import MiraConversation  # noqa: F401
from app.voice.mira_gemini_speech import LOWEST_PITCH, GeminiSpeech, voice_pitch
from app.voice.mira_phone_identity import MISSED
from app.voice.mira_providers import ProviderUsage, RecognitionWord
from conftest import make_settings
from test_mira_constant_noise import detector, on  # noqa: F401
from test_mira_expressive import Usual
from test_mira_phone import phone  # noqa: F401
from test_mira_relisten import answer, heard_turns, utterance
from test_mira_whole_calls import tell

ASK = "I'm sorry to hear that. Since when?"
LITE = "gemini-3.8-flash-lite-tts"


def voice(hertz, seconds=2.0, rate=24_000):
    t = np.arange(int(seconds * rate)) / rate
    return (sum(np.sin(2 * np.pi * hertz * n * t) / n for n in range(1, 9)) * 4000).astype("<i2").tobytes()


def google(*takes, **settings):
    """Each request gets the next take, in packets of 40 ms. An exception is raised instead of a take."""
    calls, closed, left = [], [], list(takes)

    async def packets(take):
        try:
            for place in range(0, len(take), 1920):
                part = types.Part.from_bytes(data=take[place:place + 1920], mime_type="audio/L16;codec=pcm;rate=24000")
                yield types.GenerateContentResponse(candidates=[types.Candidate(
                    content=types.Content(parts=[part]), finish_reason="STOP" if place + 1920 >= len(take) else None)])
        finally:
            closed.append(True)

    async def generate(**request):
        calls.append(request)
        take = left.pop(0)
        if isinstance(take, Exception):
            raise take
        return packets(take)

    speech = GeminiSpeech(make_settings(mira_gemini_tts_model=LITE, **settings), ProviderUsage(), Usual(), SimpleNamespace(generate_content_stream=generate))
    return speech, calls, closed


async def listen(speech, words="What time suits you?"):
    return [chunk async for chunk in speech.stream(words)]


@pytest.mark.parametrize("hertz", [100, 125, 131, 160, 200, 245, 300])
def test_the_pitch_is_measured(hertz):
    assert abs(voice_pitch(voice(hertz, 1, 8000)) - hertz) < .04 * hertz


def test_silence_and_noise_have_no_pitch():
    assert voice_pitch(b"") is None and voice_pitch(bytes(16_000)) is None
    assert voice_pitch((np.random.default_rng(1).normal(size=8000) * 3000).astype("<i2").tobytes()) is None


def test_the_deep_start_is_never_heard_and_the_same_request_is_sent_again(caplog):
    speech, calls, closed = google(voice(131), voice(200))
    sound = asyncio.run(listen(speech))
    assert abs(voice_pitch(b"".join(sound)[:16_000]) - 200) < 8
    assert len(calls) == 2 and calls[0] == calls[1] and closed == [True, True]  # Same model, voice, style and words.
    assert speech.wrong_voices == 1 and speech.tries == 2 and not speech.failed and not speech.usual.said
    assert "131" in caplog.text or "13" in caplog.text


@pytest.mark.parametrize("hertz", [155, 175, 200, 242, 300])
def test_her_own_voice_is_played_unchanged_and_asked_for_once(hertz):
    speech, calls, _ = google(voice(hertz))
    checked = b"".join(asyncio.run(listen(speech)))
    plain, *_ = google(voice(hertz), mira_gemini_tts_voice="Another")
    assert len(calls) == 1 and checked == b"".join(asyncio.run(listen(plain))) and not speech.wrong_voices


def test_her_voice_starts_after_half_a_second_of_sound():
    speech, *_ = google(voice(200))
    assert .5 <= len(asyncio.run(listen(speech))[0]) / 16_000 <= .7


def test_a_second_deep_start_is_played_because_silence_is_worse():
    speech, calls, _ = google(voice(131), voice(128))
    assert asyncio.run(listen(speech)) and len(calls) == 2 and not speech.usual.said


def test_a_short_deep_reply_is_asked_for_again_too():
    speech, calls, _ = google(voice(131, .45), voice(200, .45))
    assert abs(voice_pitch(b"".join(asyncio.run(listen(speech, "Okay.")))) - 200) < 8 and len(calls) == 2


def test_only_her_chosen_voice_is_checked():
    assert set(LOWEST_PITCH) == {"Callirrhoe"}
    speech, calls, _ = google(voice(110), mira_gemini_tts_voice="Another")
    assert asyncio.run(listen(speech)) and len(calls) == 1


# ------------------------------------------------------------ Speech that recognition did not write

async def turn(line, text, seconds, unwritten, confidence=.95):
    from time import perf_counter

    from app.voice.mira_voice import Utterance

    session = line.voice
    await line.play(1, False)
    onset = session.timeline.cursor
    await line.play(seconds, False)
    end = session.timeline.cursor / 8000
    current = Utterance(session.capture_id + 1, audio_onset=onset, audio_start=onset / 8000, audio_tail=end, final_coverage=end, generation=session.playback_id)
    current.ends_at = current.final_at = perf_counter() - 3
    current.finals, current.spans = {onset: (1, text, confidence)}, {onset: end - unwritten}
    current.words = {onset: tuple(RecognitionWord(word, confidence) for word in text.split())}
    session.input = current
    await session._settle(current)
    return heard_turns(line)[-1]


@pytest.mark.parametrize("text, seconds, unwritten", [
    ("I have a like, a... Like,", 4.6, .2), ("Also, I have a... Some", 3.1, .2), ("Like, I have pain", 2.4, .9)])
def test_long_speech_with_few_words_is_listened_to_again(phone, text, seconds, unwritten):  # noqa: F811
    async def scenario(line):
        line.again.append(answer("I have a like, a severe headache, a severe headache.", .8))
        heard = await turn(line, text, seconds, unwritten)
        assert heard["heard"].endswith("a severe headache.") and heard["heard_first"] == text and len(line.clips) == 1

    on(phone, scenario, tell(ASK))


@pytest.mark.parametrize("text, seconds", [("I want to book an appointment.", 1.9), ("Yes.", .5), ("So the pain is since yesterday, in my knee.", 3.0)])
def test_ordinary_speech_is_listened_to_once(phone, text, seconds):  # noqa: F811
    async def scenario(line):
        await turn(line, text, seconds, .2)
        assert not line.clips

    on(phone, scenario, tell(ASK))


def test_an_unsure_second_listening_is_not_used(phone):  # noqa: F811
    async def scenario(line):
        line.again.append(answer("I have a like a shiver its three one minute take", .5))
        assert (await turn(line, "I have a like, a... Like,", 4.6, .2))["heard"] == "I have a like, a... Like,"

    on(phone, scenario, tell(ASK))


# ------------------------------------------------------------ Words that nobody understood

@pytest.mark.parametrize("claim", ["I'll note that down for the doctor. Would 9:00 AM suit you?", "Noted. What time suits you?",
                                   "I'll pass that on to the doctor.", "I will let the doctor know about that."])
def test_she_never_says_that_she_noted_what_nobody_understood(phone, claim):  # noqa: F811
    async def scenario(line):
        said = await utterance(line, "no stain also.", .1, [None])
        assert said["reply"] == MISSED and said["not_spoken"]

    on(phone, scenario, tell(claim), last="How can I help you today?")


def test_a_clear_sentence_may_be_noted(phone):  # noqa: F811
    async def scenario(line):
        assert (await utterance(line, "I am allergic to dust also.", .95))["reply"] != MISSED

    on(phone, scenario, tell("I'll note that down. What time suits you?"))


def test_the_model_is_told_to_ask_again_only_when_words_were_guessed(phone):  # noqa: F811
    async def scenario(line):
        engine = line.talk.engine
        engine.planned_text, engine.unclear_words = "no stain also.", ("stain",)
        engine.badly_heard = True
        assert "makes no sense" in engine._situation() and "say it once more" in engine._situation()
        engine.badly_heard = False
        assert "makes no sense, don't guess" not in engine._situation()

    on(phone, scenario)
