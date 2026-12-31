"""Whole inbound calls in the Callirrhoe voice. Mira's own code and playback are real; Google's audio and answers are scripted."""

import asyncio
import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
from google.genai import types

from app.services.mira_conversation import ProposalRef
from app.services.mira_gemini import function_reply
from app.voice.mira_gemini_speech import GeminiSpeech
from app.voice.mira_phone_identity import RECORDED_GREETING
from app.voice.mira_providers import ProviderUsage
from conftest import make_settings
from test_mira_expressive import Usual
from test_mira_gemini_speech import model, words_and_tone  # noqa: F401
from test_mira_natural_conversation import KNEE, TWO, played, spoken_line
from test_mira_phone import CALLER, phone  # noqa: F401
from test_mira_recording import MIRA_TONE, SLOT, SimulatedCall, recorded, saved  # noqa: F401
from test_mira_whole_calls import fill, tell

ELEVEN = "D05-20261230-1100"


@pytest.fixture(autouse=True)
def chosen(phone, model):  # noqa: F811
    phone[3].mira_gemini_tts_model = model


class Google:
    """Scripted speech. `fails` maps a request number to "before" or "after" its first sound; `held` keeps every end back."""

    def __init__(self, fails=None, held=False):
        self.fails, self.prompts, self.closed, self.models = fails or {}, [], 0, set()
        self.go = asyncio.Event() if held else None

    async def generate_content_stream(self, *, model, contents, config):
        self.models.add(model)
        self.prompts.append(contents)
        failure = self.fails.get(len(self.prompts))
        if failure == "before":
            raise TimeoutError
        return self.audio(failure == "after")

    async def audio(self, breaks):
        part = types.Part.from_bytes(data=MIRA_TONE * (28_800 if breaks or self.go else 4800), mime_type="audio/L16;codec=pcm;rate=24000")
        content = types.Content(role="model", parts=[part])
        try:
            yield types.GenerateContentResponse(candidates=[types.Candidate(content=content)])
            if breaks:
                raise TimeoutError
            if self.go:
                await self.go.wait()
            yield types.GenerateContentResponse(candidates=[types.Candidate(content=content, finish_reason="STOP")])
        finally:
            self.closed += 1

    @property
    def said(self):
        return [words_and_tone(prompt)[0] for prompt in self.prompts]

    @property
    def tones(self):
        return [words_and_tone(prompt)[1] for prompt in self.prompts]


# ------------------------------------------------------------ Signed telephone calls, over the real media route

def telephone(recorded, monkeypatch, google):  # noqa: F811
    client, repo, _, settings = recorded
    settings.mira_voice_engine = "gemini"
    call = SimulatedCall(client, repo, monkeypatch)
    monkeypatch.setattr("app.api.mira_phone.gemini_client", lambda _: nullcontext(SimpleNamespace(models=google)))
    return call


@pytest.mark.parametrize("fails", [{}, {2: "before"}, {2: "before", 3: "before"}])
def test_a_whole_booking_in_the_new_voice_and_with_priya_taking_over(recorded, monkeypatch, fails, model):  # noqa: F811
    _, _, documents, settings = recorded
    google = Google(fails)
    call = telephone(recorded, monkeypatch, google)
    with call:
        call.say("I slipped and my knee is paining since morning", function_reply(
            ("reply", {"feeling": "gentle concern", "text": "Ohh, that must hurt.", "offered_slot_ids": []})))
        call.say("The first time please, my name is Anita Rao", function_reply(("prepare_booking", {"slot_id": SLOT})))
        call.wait(call.listening)
        assert not documents.rows_by_name["appointments"]
        call.say("Yes")
        call.say("No, that's all, thank you")
        call.wait(call.closed)
    assert google.models == {model}  # One model for the whole call.
    folder, _, summary = saved(settings)
    conversation = json.loads((folder / "conversation.json").read_text("utf-8"))
    spoken = [turn["text"] for turn in conversation["turns"] if turn["speaker"] == "mira"]
    assert summary["outcome"] == "booked" and summary["appointment_ids"] == [1]
    assert spoken[0] == RECORDED_GREETING and "Shall I book it?" in spoken[2]
    assert "gentle concern" not in json.dumps(conversation["turns"])
    # The notice, the readback, the confirmation and everything else that is not her own reply stay calm.
    assert [index for index, tone in enumerate(google.tones) if tone == "gentle concern"] == [1]
    assert [stage for stage in conversation["trace"] if "voice_first_sound_ms" in stage]
    if fails:
        once = len(fails) == 1  # After one failure Callirrhoe comes back. After the second, Priya stays.
        assert google.said == (spoken if once else spoken[:3]) and call.voice == "flux-priya-en"
        assert call.spoken == (spoken[1:2] if once else spoken[1:])
        assert summary["errors"] == ["voice_fallback"]
    else:
        assert google.said == spoken and not call.spoken and not summary["errors"]


def test_a_readback_that_breaks_off_books_nothing_and_is_not_replayed(recorded, monkeypatch):  # noqa: F811
    _, _, documents, settings = recorded
    google = Google({2: "after"})
    call = telephone(recorded, monkeypatch, google)
    with call:
        call.say("The first time please, my name is Anita Rao", function_reply(("prepare_booking", {"slot_id": SLOT})))
        call.wait(call.closed)
    _, _, summary = saved(settings)
    assert "Shall I book it?" in google.said[-1] and len(google.said) == 2 and not call.spoken
    assert "tts_unavailable" in summary["errors"] and summary["outcome"] != "booked"
    assert not documents.rows_by_name["appointments"]


# ------------------------------------------------------------ One line, step by step

def in_the_new_voice(phone, work, *plans, fails=None, held=False, setup=None):  # noqa: F811
    async def call():
        line, google = spoken_line(phone, *plans), Google(fails, held)
        if setup:
            setup(line)
        line.voice.tts = GeminiSpeech(make_settings(), ProviderUsage(), Usual(), google)
        await work(line, google)
        await line.voice.stop()
        return line, google
    return asyncio.run(call())


async def tell_mira(line, words):
    engine = line.talk.engine
    turn = engine.identity_turn(words, True)
    if turn is None:
        waiting = engine.snapshot()["pending"]
        heard = ProposalRef(proposal_id=waiting["id"], generation=waiting["generation"]) if waiting and waiting["acknowledged"] else None
        turn = await engine.respond(words, heard_proposal=heard)
    await line.voice._speak(turn, 0.0)
    for _ in range(6):
        await asyncio.sleep(0)
    return turn


def visit(line):
    fill(line.talk.engine.repo, line.talk.docs, known="Kisho Kumar")
    line.talk.docs.rows_by_name["appointments"].append({
        "id": 1, "patient_id": "P1", "slot_id": ELEVEN, "status": "confirmed", "version": 1, "patient_name": "Kisho Kumar", "phone_number": CALLER})


def test_the_feeling_belongs_to_one_playback(phone):  # noqa: F811
    async def work(line, _):
        for words in ("My chair is killing my back", "Since Monday", "Okay"):
            await tell_mira(line, words)
            await played(line)
        await line.voice._one_moment()

    _, google = in_the_new_voice(phone, work, ("reply", {"feeling": "lightly amused", "text": "Haha, how long now?", "offered_slot_ids": []}),
                                 ("reply", {"feeling": "9 {x}", "text": "Oh, okay.", "offered_slot_ids": []}), tell("Which day suits you?"))
    assert google.tones[0] == "lightly amused" and set(google.tones[1:]) == {"calm and clear"}
    assert not any(note in line for line in google.said for note in ("amused", "{", "["))


@pytest.mark.parametrize("lines, plans, after", [
    (["I want to cancel my appointment", "Kisho Kumar"], [("prepare_cancellation", {"appointment_id": 1})], ("cancelled", ELEVEN)),
    (["I want to reschedule my appointment", "Kisho Kumar", "Same day, move it from 11 to 11:30"],
     [("prepare_rescheduling", {"appointment_id": 1, "slot_id": "D05-20261230-1130"})], ("confirmed", "D05-20261230-1130")),
])
@pytest.mark.parametrize("cut", [False, True])
def test_a_visit_changes_only_after_its_whole_readback(phone, lines, plans, after, cut):  # noqa: F811
    async def work(line, google):
        row = lambda: (line.talk.docs.rows_by_name["appointments"][0]["status"], line.talk.docs.rows_by_name["appointments"][0]["slot_id"])  # noqa: E731
        for words in lines:
            await tell_mira(line, words)
            if words != lines[-1]:
                await played(line)
        assert line.talk.engine.snapshot()["pending"]
        if cut:
            await line.voice.speech_start()  # The caller talks over the readback.
            assert line.wire.count("clearAudio") == 1
            line.voice.input = None  # They stop speaking.
            await tell_mira(line, "Yes")
            assert row() == ("confirmed", ELEVEN)
        await played(line)
        await tell_mira(line, "Yes")
        assert row() == after and set(google.tones) == {"calm and clear"}

    in_the_new_voice(phone, work, *plans * 3, setup=visit)


def test_an_interruption_stops_the_sound_at_once_and_nothing_late_arrives(phone):  # noqa: F811
    async def work(line, google):
        await tell_mira(line, KNEE)
        begun = line.wire.count("playAudio")
        assert begun and line.wire.count("checkpoint") == 0  # It plays before the rest exists.
        stream = line.voice.stream_task
        await line.voice.speech_start()
        google.go.set()
        await asyncio.gather(stream, return_exceptions=True)
        assert line.wire.count("clearAudio") == 1 and line.wire.count("playAudio") == begun and line.wire.count("checkpoint") == 0
        assert google.closed == 1 and not line.voice.tts.failed and not line.voice.tts.usual.said

    in_the_new_voice(phone, work, TWO, held=True)


def test_an_emergency_is_calm_even_after_an_amused_reply(phone):  # noqa: F811
    async def work(line, google):
        await tell_mira(line, "My chair is killing my back")
        await played(line)
        turn = await tell_mira(line, "My father has severe chest pain right now and he can't breathe")
        assert turn.intent in {"phone_emergency", "emergency_check"}
        assert google.tones == ["lightly amused", "calm and clear"] and google.said[1] == line.voice.last_turn.reply

    in_the_new_voice(phone, work, ("reply", {"feeling": "lightly amused", "text": "Haha, how long now?", "offered_slot_ids": []}))
