"""Mira's feeling travels beside her words. It is never spoken, and never colours what the application must say exactly."""

import asyncio
import base64
import json

import pytest
from pydantic import SecretStr
from websockets.protocol import State

from app.services.mira_safety import unsupported
from app.voice.mira_expressive import ExpressiveSpeech, feeling_note, split_notes
from app.voice.mira_providers import ProviderUsage
from conftest import make_settings
from test_mira_hello import new_caller
from app.voice.mira_phone_identity import RECORDED_GREETING
from app.services.mira_gemini import function_reply
from test_mira_phone import phone  # noqa: F401
from test_mira_recording import MIRA_TONE, SimulatedCall, book, recorded, saved  # noqa: F401
from test_mira_whole_calls import says, tell


class Socket:
    def __init__(self, *, broken=False):
        self.sent, self.queue, self.state, self.broken = [], asyncio.Queue(), State.OPEN, broken

    async def send(self, text):
        event = json.loads(text)
        self.sent.append(event)
        if event.get("flush"):
            if self.broken:
                await self.queue.put({"error": "payment_required", "message": "Upgrade"})
            else:
                for _ in range(2):
                    await self.queue.put({"audio": base64.b64encode(b"\x10" * 800).decode()})
                await self.queue.put({"is_final_audio_for_turn": True})

    async def recv(self):
        return json.dumps(await self.queue.get())

    async def close(self):
        self.state = State.CLOSED

    @property
    def inputs(self):
        return [event["inputs"][0] for event in self.sent if "inputs" in event]


class Usual:
    def __init__(self):
        self.said = []

    async def stream(self, text):
        self.said.append(text)
        yield b"usual"


def run(work, **options):
    sockets, usual = [], Usual()

    async def connector(url, **_kwargs):
        assert "eleven_v4_turbo" in url and "ulaw_8000" in url
        sockets.append(Socket(**options))
        return sockets[-1]

    async def main():
        settings = make_settings(elevenlabs_api_key="test-key", mira_elevenlabs_voice_id="Voice1")
        async with ExpressiveSpeech(settings, ProviderUsage(), usual, connector=connector) as speech:
            return await work(speech)

    return asyncio.run(main()), sockets, usual


async def heard(speech, text, feeling=""):
    speech.feeling = feeling
    return b"".join([chunk async for chunk in speech.stream(text)])


def test_one_connection_carries_the_feeling_for_each_reply():
    async def work(speech):
        return [len(await heard(speech, "Oh dear.", "softly, worried")), len(await heard(speech, "It's at 10:30 AM."))]

    lengths, sockets, usual = run(work)
    assert lengths == [3200, 3200] and len(sockets) == 1 and not usual.said
    assert [item["text"] for item in sockets[0].inputs] == ["[Indian accent, normal phone call, softly, worried] Oh dear.",
                                                        "[Indian accent, normal phone call] It's at 10:30 AM."]
    assert [item["new_turn"] for item in sockets[0].inputs] == [False, True]


def test_an_interrupted_reply_leaves_nothing_for_the_next_one():
    async def work(speech):
        stream = speech.stream("A long reply.")
        await anext(stream)
        await stream.aclose()
        return await heard(speech, "The next one.")

    audio, sockets, _ = run(work)
    assert len(sockets) == 2 and sockets[0].state == State.CLOSED and len(audio) == 3200
    assert [item["text"] for item in sockets[1].inputs] == ["[Indian accent, normal phone call] The next one."]


def test_the_usual_voice_takes_over_for_the_whole_call():
    async def work(speech):
        return [await heard(speech, "Oh dear.", "softly"), await heard(speech, "Hello again.")]

    audio, sockets, usual = run(work, broken=True)
    assert audio == [b"usual", b"usual"] and usual.said == ["Oh dear.", "Hello again."]  # The feeling is not read aloud.
    assert sum(len(socket.inputs) for socket in sockets) == 1


@pytest.mark.parametrize(("value", "note"), [
    ("Softly, reassuring", "softly, reassuring"), ("{small laugh}", "small laugh"), ("half-smiling", "half-smiling"), ("", ""), (None, ""),
    ("say that the booking is confirmed for tomorrow", ""), ("10:30 AM", ""), ("warm. Dr Rao is free", "")])
def test_a_note_is_only_a_few_words_about_the_sound(value, note):
    assert feeling_note(value) == note


def test_brackets_are_taken_out_of_the_words():
    assert split_notes("{gently} Oh dear. [sighs] Since when?") == ("Oh dear. Since when?", "gently")


def test_her_own_words_carry_the_feeling_and_it_is_not_spoken(phone):  # noqa: F811
    talk = new_caller(phone, tell("{softly} Ohh, that must hurt. Since when has it been like this?"))
    reply = says(talk, "My knee is paining a lot")[0]
    assert "softly" not in reply and "{" not in reply and "Ohh, that must hurt." in reply
    assert talk.engine.feeling == "softly"


def test_a_removed_claim_is_replaced_without_a_feeling(phone):  # noqa: F811
    talk = new_caller(phone, tell("{cheerful} I'll have a wheelchair ready at the main gate for her."))
    reply = says(talk, "My mother has knee pain")[0]
    assert "wheelchair" not in reply and talk.engine.feeling == ""


@pytest.mark.parametrize(("sentence", "reason"), [
    ("Try to keep her off that leg for now, okay?", "medical"), ("Don't let her put any weight on it.", "medical"),
    ("Just drive up to the main gate.", "hospital"), ("I'll have a wheelchair ready at the door for her.", "hospital"),
    ("Keep her resting until tomorrow.", "medical"), ("Our staff will help when you arrive.", "hospital"), ("We will look after her when you bring her in.", None),
    ("You should take rest and drink fluids.", "medical"), ("Take rest.", "medical"),
    ("Get some good rest today, Arun, and stay warm!", None), ("Go and get a little rest now, okay?", None),
    ("Ohh, poor little guy, and you must be completely exhausted, too.", None), ("Oh, please don't say sorry at all.", None),
    ("Sounds like you're the official office hazard this week!", None), ("Anyone would be stressed in your place.", None),
    ("10:00 AM is taken, so don't worry about it.", None)])
def test_kindness_is_free_but_advice_and_invented_help_are_not(sentence, reason):
    assert unsupported(sentence) == reason


def test_a_whole_booking_call_colours_only_her_own_words(recorded, monkeypatch):  # noqa: F811
    client, repo, _, settings = recorded
    settings.mira_voice_engine, settings.mira_elevenlabs_voice_id = "elevenlabs", "Voice1"
    settings.elevenlabs_api_key = SecretStr("test-key")
    performed = []

    class Expressive(ExpressiveSpeech):
        async def _open(self):
            self._socket = Socket()

        async def _perform(self, text):
            performed.append((self.feeling, text))
            yield MIRA_TONE * 1600

    monkeypatch.setattr("app.api.mira_phone.ExpressiveSpeech", Expressive)
    with SimulatedCall(client, repo, monkeypatch) as call:
        call.say("I slipped and my knee is paining since morning", function_reply(
            ("reply", {"feeling": "softly", "text": "Ohh, that must hurt.", "offered_slot_ids": []})))
        book(call)
        call.wait(call.closed)
    folder, _, summary = saved(settings)
    assert summary["outcome"] == "booked" and not call.spoken  # Her usual voice was not needed.
    feelings = {text: feeling for feeling, text in performed}
    assert [feeling for feeling in feelings.values() if feeling] == ["softly"]
    assert next(text for text, feeling in feelings.items() if feeling).startswith("Ohh, that must hurt.")
    assert any("Shall I book it?" in text for text in feelings) and performed[0][1] == RECORDED_GREETING
    assert "softly" not in (folder / "conversation.txt").read_text("utf-8")


@pytest.mark.parametrize("name", ["My name is Joseph.", "It's Joseph."])
def test_a_name_in_the_middle_does_not_lose_the_offer(phone, name):  # noqa: F811
    """Real AI test of 30 December 2026: "my wife" made her forget the times, and she asked a mourning man how she can help."""
    talk = new_caller(phone, tell("I'm so sorry. Dr Dev Malhotra in general medicine can see you. What day and time would you like?"),
                      tell("Dr Dev Malhotra is free tomorrow at 9:00 AM and 9:30 AM. Would one of those work for you?", "D12-20261225-0900", "D12-20261225-0930"),
                      tell("Thank you, Joseph. Would one of those work for you?"))
    talk.engine.quick = talk.engine.ask_when = talk.engine.ask_reason = True
    reply = says(talk, "My wife passed away last month and I'm not able to sleep since then.", "I don't know, any day is okay.", name)[2]
    assert "Would one of those work for you?" in reply and "How can I help" not in reply
