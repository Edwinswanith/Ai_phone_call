"""The call of 24 December 2026, 13:58: from the caller's sound, through recognition, to Mira's answer."""

import asyncio
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from pipecat.audio.g711 import pcm_to_ulaw

from app.api.mira_phone import PhoneVoice
from app.voice.mira_phone_identity import corrected_name, spoken_name
from app.voice.mira_providers import NovaStream, ProviderUsage, RecognitionResult, RecognitionWord
from app.voice.mira_relisten import SecondHearing
from conftest import make_settings
from test_mira_phone import phone  # noqa: F401
from test_mira_whole_calls import Talk, book, fill, tell

SLOT = "D05-20261230-1130"


def answer(text, confidence=.95):
    return text, tuple(RecognitionWord(word, confidence) for word in text.split())


class Line:
    """Real audio frames and voice detection. Only the two recognitions, the model and the voice are replaced."""

    def __init__(self, repo, docs, live, again, *plans):
        self.talk, self.sent, self.clips, self.again = Talk(repo, docs, *plans), bytearray(), [], list(again)
        self.live, self.events, line = list(live), [], self

        class Recognition(NovaStream):
            async def start(self, receive, failed):
                self.receive, self.generation, self.written_bytes, self.tasks = receive, self.generation + 1, 0, []

            async def send(self, packet):
                line.sent += packet
                self.written_bytes += len(packet)
                return len(packet)

            async def finalize(self):
                text, confidence, first, last = line.live.pop(0)
                if text is None:
                    return
                words = tuple(RecognitionWord(word, confidence if place == len(text.split()) - 1 else .99) for place, word in enumerate(text.split()))
                await self.receive(RecognitionResult(first, self.written_bytes / 8000, text, confidence, True, True, last, words, first, self.generation))

            async def close(self):
                pass

        async def hear(audio, *, names, expected=()):
            line.clips.append((bytes(audio), names))
            return line.again.pop(0) if line.again else None

        async def emit(message):
            line.events.append(message)

        settings = make_settings(deepgram_api_key="offline")
        self.voice = PhoneVoice(self.talk.engine, emit, stt=NovaStream.__new__(Recognition))
        NovaStream.__init__(self.voice.stt, settings, [], ProviderUsage())
        self.voice.pre_turn = self.talk.engine.identity_turn
        self.voice.listen_twice(hear)

    async def play(self, seconds, loud):
        count = int(seconds * 8000)
        t = np.arange(count) / 8000
        # A voiced sound with a moving pitch, which the real voice detector accepts as speech.
        wave = sum(np.sin(2 * np.pi * (130 * n) * t + 3 * np.sin(2 * np.pi * 3 * t)) / n for n in range(1, 18)) * (1 + np.sin(2 * np.pi * 4 * t)) * 3500
        sound = pcm_to_ulaw((wave if loud else np.zeros(count)).clip(-32000, 32000).astype("<i2").tobytes())
        for offset in range(0, len(sound) - 159, 160):
            await self.voice.audio(sound[offset:offset + 160])
        return sound


def heard_turns(line):
    return [event for event in line.events if event["event"] == "turn_trace"]


async def utterance(line, text, confidence, again=()):
    """Drive one utterance at the point where recognition has finished, with the caller's real audio positions."""
    from app.voice.mira_voice import Utterance

    voice = line.voice
    start = voice.timeline.cursor
    sound = await_audio = bytes([0x20, 0xA0] * 4000)  # One second.
    voice.call_audio += sound
    voice.timeline.cursor += len(sound)
    line.sent += await_audio
    line.again += again
    current = Utterance(voice.turn_id + 1, audio_onset=start, audio_start=start / 8000, audio_tail=(start + len(sound)) / 8000,
                        final_coverage=(start + len(sound)) / 8000, generation=voice.playback_id)
    from time import perf_counter
    current.ends_at = current.final_at = perf_counter() - 3
    if text:
        words = tuple(RecognitionWord(word, confidence if place == len(text.split()) - 1 else .99) for place, word in enumerate(text.split()))
        current.finals, current.words = {start: (1, text, confidence)}, {start: words}
    voice.input = current
    await voice._settle(current)
    voice._cancel_playback_timeout()
    voice.playback = None
    voice._stop_waiting()
    return heard_turns(line)[-1] if heard_turns(line) else None


def waiting_for_name(line):
    line.talk.engine.known = None
    line.talk.engine.action, line.talk.engine.awaiting = ("prepare_booking", {"slot_id": SLOT}), "name"
    line.talk.engine.state.slots = [slot for slot in line.talk.engine.calendar if slot["id"] == SLOT]


def test_kishore_is_not_heard_as_the_doctor_on_the_word_list(phone):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs, known=None)

    async def call():
        line = Line(repo, docs, [], [])
        waiting_for_name(line)
        turn = await utterance(line, "My name is Vikram.", .619, [answer("Hello. My name is Kishore. My name is Kishore.")])
        assert turn["heard"] == "My name is Kishore." and turn["heard_first"] == "My name is Vikram."
        assert "For Kishore, shall I book" in turn["reply"]
        audio, names = line.clips[0]
        assert names is True and audio == bytes(line.sent)[-len(audio):]  # Exactly the caller's own sound.

    asyncio.run(call())


def test_a_name_that_was_left_out_is_heard_without_asking_again(phone):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs, known=None)

    async def call():
        line = Line(repo, docs, [], [])
        waiting_for_name(line)
        turn = await utterance(line, "Yeah. My name is.", .662, [answer("Yeah. My name is Kishore.", .82)])
        assert turn["heard"] == "Yeah. My name is Kishore." and "For Kishore" in turn["reply"]

    asyncio.run(call())


@pytest.mark.parametrize("first", ["Yeah. My name is.", "My name is Vikram.", "Yeah."])
def test_the_real_answers_of_24_december_end_in_kishore(phone, first):  # noqa: F811
    """What the short clips of that call really gave: "Kishot" alone, and Kishore when both answers are heard together."""
    _, repo, docs, _ = phone
    fill(repo, docs, known=None)

    async def call():
        line = Line(repo, docs, [], [])
        waiting_for_name(line)
        turn = await utterance(line, first, .66, [answer("Hello. My name is Kishot.", .77)])
        assert "didn't catch your name" in turn["reply"] and "Kishot" not in turn["reply"]
        turn = await utterance(line, "My name is Vikram.", .619, [answer("Hello. My name is Kishore. My name is Kishore.", 1.0)])
        assert "For Kishore, shall I book" in turn["reply"]

    asyncio.run(call())


def test_an_unclear_name_is_asked_once_more_and_never_ends_the_call(phone):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs, known=None)

    async def call():
        line = Line(repo, docs, [], [])
        waiting_for_name(line)
        first = await utterance(line, "My name is Vikram.", .619, [None])
        assert "didn't catch your name" in first["reply"] and not line.talk.engine.name
        second = await utterance(line, "My name is Vikram.", .97, [answer("My name is Vikram.")])
        assert "For Vikram, shall I book" in second["reply"]  # A patient may share a doctor's name.
        assert len(line.clips[1][0]) > len(line.clips[0][0])  # Both answers together are clearer than one.

    asyncio.run(call())


def test_a_clear_name_is_not_listened_to_twice(phone):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs, known=None)

    async def call():
        line = Line(repo, docs, [], [])
        waiting_for_name(line)
        assert "For Anita Rao" in (await utterance(line, "Anita Rao", .97))["reply"] and not line.clips

    asyncio.run(call())


def test_lost_words_are_recovered_and_reach_the_model(phone):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs)

    async def call():
        line = Line(repo, docs, [], [], book("D05-20261230-1130"))
        voice = line.voice
        voice.unanswered = ""
        await voice._listen_again(type("U", (), {"audio_onset": 0, "finals": {}, "appointment_pending": False, "audio_tail": 0})())
        voice.unanswered = "But I prefer Dr Vikram Balan"
        turn = await utterance(line, "", 0, [answer("But I prefer Dr Vikram Balan on Wednesday at 11:30 AM slot.")])
        assert turn["sent_to_model"].startswith("But I prefer Dr Vikram Balan on Wednesday at 11:30 AM") or "11:30 AM" in turn["reply"]
        assert "11:30 AM" in turn["reply"] and line.clips[0][1] is False  # The doctors' list helps here.

    asyncio.run(call())


def test_a_part_that_stays_lost_is_asked_for(phone):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs)

    async def call():
        line = Line(repo, docs, [], [])
        line.voice.unanswered = "But I prefer Dr Vikram Balan"
        turn = await utterance(line, "", 0, [None])
        assert turn["reply"] == "Sure, Dr Vikram Balan. Sorry, I missed the last part. Which day and time would you like?"
        assert not line.talk.engine.state.slots

    asyncio.run(call())


def test_a_yes_from_the_second_listening_never_books(phone):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs)

    async def call():
        line = Line(repo, docs, [], [answer("Yes book it")], book(SLOT))
        await line.talk.say("Wednesday 11:30 AM with Dr Vikram")
        from app.voice.mira_voice import Utterance
        silent = Utterance(1, audio_onset=0, audio_tail=1.0, appointment_pending=True)
        assert await line.voice._listen_again(silent) is None and not line.clips and not line.talk.booked()

    asyncio.run(call())


def test_every_sound_reaches_recognition_in_order(phone):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs)

    async def call():
        line = Line(repo, docs, [(None, 0, 0, 0)] * 9, [])
        played = b"".join([await line.play(.5, False), await line.play(1.2, True), await line.play(.7, False)])
        assert bytes(line.sent) == played == bytes(line.voice.call_audio)
        assert line.voice.timeline.cursor == len(played)
        await line.voice.stop()

    asyncio.run(call())


def test_the_second_listening_request():
    seen = []

    def reply(request):
        seen.append(request)
        return httpx.Response(200, json={"results": {"channels": [{"alternatives": [{"transcript": "My name is Kishore.", "words": [
            {"word": "kishore", "punctuated_word": "Kishore.", "confidence": .9}]}]}]}})

    async def call():
        async with SecondHearing(make_settings(deepgram_api_key="offline"), ["Isha Bhat"], httpx.MockTransport(reply)) as hear:
            assert (await hear(b"\xff" * 8000, names=True))[0] == "My name is Kishore."
            await hear(b"\xff" * 8000, names=False)
            hear.left = 100
            assert await hear(b"\xff" * 8000, names=True) is None  # A limit for each call.

    asyncio.run(call())
    assert "keyterm" not in seen[0].url.params and seen[1].url.params["keyterm"] == "Isha Bhat"
    assert seen[0].url.host == "api.in.deepgram.com" and seen[0].url.params["mip_opt_out"] == "true"
    assert len(seen[0].content) == 44 + 16000


@pytest.mark.parametrize("handler", [lambda _: httpx.Response(500), lambda _: httpx.Response(200, json={}), None])
def test_a_failed_second_listening_changes_nothing(handler):
    async def call():
        async with SecondHearing(make_settings(deepgram_api_key="offline"), [], handler and httpx.MockTransport(handler)) as hear:
            assert await hear(b"\xff" * 800, names=True) is None

    asyncio.run(call())


@pytest.mark.parametrize("text, name", [
    ("So I said I said my name is Kishore, not Isha. You take it as a wrong", "Kishore"), ("No, it's Kishore, not Isha.", "Kishore"),
    ("My name is not Isha, it's Kishore", "Kishore"), ("Kishore, not Isha", "Kishore"), ("My name is Kishore. Sorry.", "Kishore"),
    ("My name is Kishore, but I want 12 PM", None), ("It's wrong", None), ("No, Isha is wrong", None), ("My name is Isha", None),
    ("It's fine", None), ("Yes, it is correct", None), ("Is my name Kishore?", None), ("I'm busy", None), ("It's okay", None),
])
def test_a_corrected_name(text, name):
    assert corrected_name(text, "Isha") == name


@pytest.mark.parametrize("text, name", [
    ("Hello. My name is Kishore. My name is Kishore.", "Kishore"), ("Yeah. My name is.", None), ("Kishore", "Kishore"), ("Yes.", None),
    ("Yeah, Anita Rao.", "Anita Rao"), ("My name is Kishore and I have fever", "Kishore"),
])
def test_a_spoken_name(text, name):
    assert spoken_name(text, alone=True) == name


def test_the_name_is_corrected_at_the_readback_without_the_model(phone):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs, known=None)

    async def call():
        talk = Talk(repo, docs, book(SLOT))
        await talk.say("Wednesday 11:30 AM with Dr Vikram")
        assert "For Isha" in await talk.say("My name is Isha")
        assert "For Kishore" in await talk.say("So I said I said my name is Kishore, not Isha. You take it as a wrong")
        assert talk.engine.generate.await_count == 1
        await talk.say("Yeah. Sure. Alright.")
        assert talk.booked() == [SLOT]

    asyncio.run(call())


@pytest.mark.parametrize("words", ["So that is any other alternative time?", "Okay, is fine, but could you please suggest me any alternative time",
                                   "Is there any other time?", "I don't like to visit any other doctor, I'm looking for a new time"])
@pytest.mark.parametrize("wrong", [
    tell("Dr Vikram Balan on Wednesday at 11:00 AM is free. Would that work?", "D05-20261230-1100"),
    tell("Dr Meera Kulkarni has 9:00 AM on Wednesday. Would that work?", "D06-20261230-0900"),
    tell("The only other time with Dr Vikram Balan on Wednesday is 12:30 PM. Would you like that?", "D05-20261230-1230"),
])
def test_another_time_is_a_new_time_with_the_same_doctor(phone, words, wrong):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs)
    keep = ("1100", "1200", "1230")
    docs.rows_by_name["appointment_slots"] = [row for row in docs.rows_by_name["appointment_slots"]
                                              if not row["id"].startswith("D05-20261230") or row["id"].endswith(keep)]

    async def call():
        talk = Talk(repo, docs, tell("Dr Vikram Balan isn't free then, but 11:00 AM is open on Wednesday. Would that work?", "D05-20261230-1100"),
                    tell("Dr Vikram Balan has 11:00 AM and 12:00 PM on Wednesday. Which one?", "D05-20261230-1100", "D05-20261230-1200"), wrong)
        await talk.say("Wednesday at 10 AM with Dr Vikram")
        await talk.say("What time would you suggest?")
        reply = await talk.say(words)
        assert "12:30 PM" in reply and "Meera" not in reply and "11:00" not in reply

    asyncio.run(call())


@pytest.mark.parametrize("words", ["Any other time with another doctor?", "But is there any other doctor at another time?"])
def test_another_doctor_is_still_offered_when_asked(phone, words):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs)

    async def call():
        talk = Talk(repo, docs, tell("Dr Vikram Balan has 11:00 AM on Wednesday. Okay?", "D05-20261230-1100"),
                    tell("Dr Meera Kulkarni has 9:00 AM on Wednesday. Would that work?", "D06-20261230-0900"))
        await talk.say("Wednesday with Dr Vikram")
        assert "Meera" in await talk.say(words)

    asyncio.run(call())


NEURO = tell("Sorry to hear that. Dr Aditi Narang in Neurology can see you tomorrow at 9:00 AM. Would that suit you?", "D07-20261225-0900")


@pytest.mark.parametrize("words, general", [
    ("several receiver on the headache and also have a little bit cold. So I decided to book an appointment", True),
    ("I have fever and headache", True), ("I have fits and fever", False), ("I have a migraine", False), ("My headache is very bad", False),
    ("I have a cold, can I see Dr Aditi", False), ("My son has fever", False),
])
def test_fever_and_cold_start_with_general_medicine(phone, words, general):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs)

    async def call():
        talk = Talk(repo, docs, NEURO)
        reply = await talk.say(words)
        assert ("General Medicine" in reply) is general and ("Neurology" in reply) is not general
        if general:
            assert "tomorrow" in reply and talk.engine.state.slots[0]["doctor_id"] in {"D11", "D12"}

    asyncio.run(call())


ARGUING = ("reply", {"text": "Dr Vikram Balan is an orthopaedics doctor, but Dr Dev Malhotra or Dr Nisha Krishnan would be better. On Wednesday, Dr Vikram Balan "
                             "has 11:00 AM open. Would you like that, or general medicine?", "offered_slot_ids": ["D05-20261230-1100"]})


@pytest.mark.parametrize("plan", [ARGUING, tell("Dr Vikram Balan is free on Wednesday at 11:00 AM. Okay?", "D05-20261230-1100"),
                                  tell("Dr Dev Malhotra has 9:00 AM on Wednesday. Okay?", "D12-20261230-0900")])
def test_the_chosen_doctor_is_offered_briefly_with_two_times(phone, plan):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs)

    async def call():
        reply = await Talk(repo, docs, plan).say("But I prefer Doctor Vikram Balan on Wednesday.")
        assert reply.startswith("Sure. Dr Vikram Balan, in Orthopaedics, is free") and "11:00 AM or 11:30 AM" in reply
        assert "Malhotra" not in reply and len(reply.split()) < 25

    asyncio.run(call())


@pytest.mark.parametrize("words", ["Is Dr Vikram Balan good for fever?", "Not Dr Vikram Balan please", "Another doctor, not Dr Vikram"])
def test_a_question_about_a_doctor_keeps_the_model_answer(phone, words):  # noqa: F811
    _, repo, docs, _ = phone
    fill(repo, docs)

    async def call():
        assert "Dev Malhotra" in await Talk(repo, docs, tell("Dr Dev Malhotra has 9:00 AM on Wednesday. Okay?", "D12-20261230-0900")).say(words)

    asyncio.run(call())


@pytest.mark.parametrize("text, longer", [("Hello.", True), ("Hi Mira,", True), ("Good morning.", True), ("Hello?", False), ("Hello, I have fever.", False), ("Yes.", False)])
def test_a_lone_hello_waits_for_the_rest(text, longer):
    assert (PhoneVoice._pause(SimpleNamespace(engine=SimpleNamespace(opening_cut=None)), text) > .6) is longer
