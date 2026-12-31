"""The 16 checks of the prompt and voice audit of 30 December 2026.

The real Google SDK builds each request. Its transport is replaced here, so nothing leaves this computer.
"""

import asyncio
import json
import socket
from datetime import datetime
from types import SimpleNamespace

import pytest

from app.services.mira_dataset import KOLKATA
from app.voice.mira_delivery import as_spoken
from app.voice.mira_expressive import ExpressiveSpeech
from app.voice.mira_prompt import PHONE_PROMPT
from app.voice.mira_providers import LiveGemini, LiveSpeech, ProviderUsage, gemini_client
from app.voice.mira_visit import NOTE_CONFIG, note_request, rule_note
from conftest import make_settings
from test_mira_change_range import vikram
from test_mira_expressive import Socket, Usual
from test_mira_natural_conversation import HALF, KNEE, TWO, book, pending, played, says, speak, spoken_line, talk, tell
from test_mira_phone import phone  # noqa: F401

NOTE = {"concern": "Back pain", "description": "My back is hurting.", "duration": None, "notes": None}


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    connect = socket.socket.connect

    def local_only(self, address):
        # Windows builds each event loop on a loopback socket pair.
        assert address[0] in {"127.0.0.1", "::1"}, "An audit test tried to reach the network."
        return connect(self, address)

    monkeypatch.setattr(socket.socket, "connect", local_only)


def intercept(client, *responses):
    bodies = []

    async def send(method, path, body, options=None, **kwargs):
        assert "streamGenerateContent" in path
        index = len(bodies)
        bodies.append(body)
        response = responses[min(index, len(responses) - 1)]

        async def chunks():
            yield SimpleNamespace(body=json.dumps(response), headers={})

        return chunks()

    client.models._api_client.async_request_streamed = send
    return bodies


def reply(text, feeling=""):
    args = {"text": text, "feeling": feeling, "offered_slot_ids": [], "unrelated": False}
    part = {"functionCall": {"name": "reply", "args": args, "id": "demo-turn"}, "thoughtSignature": "YXVkaXQ="}
    return {"candidates": [{"content": {"role": "model", "parts": [part]}, "finishReason": "STOP"}]}


def connected(engine, *responses, **settings):
    """This engine on the real adapter and the real SDK."""
    settings = make_settings(gemini_api_key="offline-key", **{"gemini_model": "gemini-3.5-flash"} | settings)
    client = gemini_client(settings)
    bodies = intercept(client, *responses)
    engine.generate = LiveGemini(settings, ProviderUsage(), client.models)
    return bodies


def field(value, *names):
    """A field of the serialized request, in either spelling."""
    return next((value[name] for name in names if name in value), None)


def instruction(body):
    return "".join(part["text"] for part in field(body, "systemInstruction", "system_instruction")["parts"])


def test_sdk_prompt_history_tools_and_feeling(phone):  # noqa: F811
    call = talk(phone, known=None)
    engine = call.engine
    bodies = connected(engine, reply("How long has your back been hurting?", "gentle concern"), reply("When would you like to come in?"))
    says(call, "I need an appointment.")
    assert not bodies
    says(call, "My back is hurting.")
    assert len(bodies) == 1
    system = instruction(bodies[0])
    assert system.startswith(PHONE_PROMPT)
    assert "Live schedule" in system and "D06 Dr Meera Kulkarni, Orthopaedics" in system and "Fri 20261225 09:00-11:30" in system
    assert datetime.now(KOLKATA).date().isoformat() in system
    contents = json.dumps(bodies[0]["contents"])
    assert "My back is hurting" in json.dumps(bodies[0]["contents"][-1]) and "I need an appointment" in contents
    declared = {row["name"]: row for tool in bodies[0]["tools"] for row in field(tool, "functionDeclarations", "function_declarations")}
    assert {"reply", "prepare_booking", "prepare_rescheduling", "transfer_to_receptionist"} <= declared.keys()
    assert not [name for name in declared if name.startswith("confirm_")]
    schema = field(declared["reply"], "parametersJsonSchema", "parameters_json_schema", "parameters")
    assert {"text", "feeling", "offered_slot_ids", "unrelated"} <= schema["properties"].keys()
    assert "gentle concern" in engine.feeling
    says(call, "I've had it for two days.")
    assert len(bodies) == 2 and engine.feeling == ""
    parts = [part for content in bodies[1]["contents"] for part in content["parts"]]
    called = next(part for part in parts if field(part, "functionCall", "function_call"))
    answered = next(part for part in parts if field(part, "functionResponse", "function_response"))
    assert field(called, "functionCall", "function_call")["id"] == "demo-turn"
    assert field(answered, "functionResponse", "function_response")["id"] == "demo-turn"
    assert field(called, "thoughtSignature", "thought_signature") == "YXVkaXQ="


def test_midnight_is_preserved_for_symptoms(phone):  # noqa: F811
    call = talk(phone, tell("Sorry to hear that. When would you like to come in?"))
    says(call, "My knee started hurting at 12:30 AM.")
    sent = call.engine.generate.await_args.args[0][-1].parts[0].text
    note = rule_note(call.engine.visit_words)["description"]
    for text in (sent, note):
        assert "12:30 AM" in text and "12:30 PM" not in text


@pytest.mark.parametrize("question", [
    "What was the second time?", "Could you repeat the second slot?", "Can you tell me the second time?", "Okay, what was the second time?"])
def test_request_to_repeat_never_selects_even_if_model_tries_to_book(phone, question):  # noqa: F811
    call = talk(phone, TWO, book(HALF))
    answer = says(call, KNEE, question)[1]
    assert not call.booked()
    assert pending(call) is None
    assert "9:30 AM" in answer
    assert "shall i" not in answer.lower() and "?" not in answer


def test_ambiguous_choice_keeps_both_times(phone):  # noqa: F811
    call = talk(phone, TWO, book(HALF))
    answer = says(call, KNEE, "Haan, that one.")[1]
    assert not call.booked() and pending(call) is None
    assert "9:00 AM" in answer and "9:30 AM" in answer
    assert answer.count("?") == 1 and len(answer.split()) <= 10


def test_move_hint_does_not_direct_a_new_booking(phone):  # noqa: F811
    call = vikram(phone, tell("Sorry, I don't know about parking."))
    engine = call.engine
    engine.quick = engine.ask_reason = engine.ask_when = True
    says(call, "What time is my appointment?", "Vikram Kumar.", "I want to reschedule it to 30 December, between 10 AM and 11 AM")
    assert engine.rescheduling and engine.offer.operation == "reschedule"
    visits = [row["id"] for row in engine.state.appointments]
    says(call, "Do you have parking?")
    config = engine.generate.await_args.args[1] if engine.generate.await_args else engine.turn_config()
    assert config.system_instruction.startswith(PHONE_PROMPT)
    dynamic = config.system_instruction.removeprefix(PHONE_PROMPT)
    assert "call prepare_rescheduling" in dynamic and "call prepare_booking" not in dynamic
    assert engine.rescheduling and [row["id"] for row in engine.state.appointments] == visits == [32]


def test_malformed_call_uses_recovery(phone):  # noqa: F811
    call = talk(phone, known=None)
    bodies = connected(call.engine, {"candidates": [{"finishReason": "MALFORMED_FUNCTION_CALL"}]})
    before = list(call.engine.state.history)
    says(call, "My back is hurting.")
    assert len(bodies) == 1
    assert call.log[-1][2] in {"model_retry", "provider_recovery"}
    assert pending(call) is None and not call.booked()
    assert call.engine.state.history == before


@pytest.mark.parametrize("raw", ["[softly]", "{gentle concern}", "[softly] How long has it been hurting?"])
def test_voice_notes_cannot_be_spoken_by_default_voice(phone, raw):  # noqa: F811
    sent = []

    class LocalSynth:
        async def stream(self, model, words):
            assert model == "flux-priya-en"
            sent.append(words)
            yield b"audio"

    async def voice(words):
        return [chunk async for chunk in LiveSpeech(LocalSynth(), "flux-priya-en", ProviderUsage()).stream(as_spoken(words))]

    call = talk(phone, tell(raw), known=None)
    asyncio.run(voice(says(call, "My knee is paining a lot.")[0]))
    assert sent
    assert sent[0].strip()
    assert not any(c in sent[0] for c in "[]{}")
    if "How long" in raw:
        assert "How long" in sent[0]


def expressive(line, sockets, usage=None):
    async def connector(url, **_options):
        sockets.append(Socket())
        return sockets[-1]

    settings = make_settings(elevenlabs_api_key="test-key", mira_elevenlabs_voice_id="Voice1", mira_elevenlabs_style="Indian accent, normal phone call")
    return ExpressiveSpeech(settings, usage or ProviderUsage(), Usual(), connector=connector)


def spoken_inputs(sockets):
    return [item["text"] for connection in sockets for item in connection.inputs]


def test_slow_response_notice_does_not_inherit_previous_tone(phone):  # noqa: F811
    async def call():
        sockets = []
        line = spoken_line(phone, ("reply", {"text": "Sounds like a busy office. How long have you had it?", "feeling": "amused", "offered_slot_ids": []}))
        async with expressive(line, sockets) as speech:
            line.voice.tts = speech
            await speak(line, "This cold is so bad my whole office is avoiding me.")
            await played(line)
            line.voice.input = None
            await line.voice._one_moment()
            await line.voice.stream_task
            await line.voice.stop()
        return spoken_inputs(sockets)

    first, second = asyncio.run(call())
    assert "amused" in first
    assert "One moment" in second
    assert "amused" not in second
    assert second.startswith("[Indian accent, normal phone call] ")


@pytest.mark.parametrize("request_type", ["phone", "visit_note"])
def test_38_flash_respects_configured_low_thinking(phone, request_type):  # noqa: F811
    model = {"gemini_model": "gemini-3.8-flash", "gemini_thinking_level": "low"}
    if request_type == "phone":
        call = talk(phone, known=None)
        bodies = connected(call.engine, reply("How long has your back been hurting?"), **model)
        says(call, "My back is hurting.")
    else:
        note = {"candidates": [{"content": {"role": "model", "parts": [{"text": json.dumps(NOTE)}]}, "finishReason": "STOP"}]}
        holder = SimpleNamespace()
        bodies = connected(holder, note, **model)
        answer = asyncio.run(holder.generate(note_request([("My back is hurting.", False)]), NOTE_CONFIG))
        assert json.loads(answer.candidates[0].content.parts[0].text) == NOTE
    assert len(bodies) == 1
    sent = field(bodies[0], "generationConfig", "generation_config")
    level = field(field(sent, "thinkingConfig", "thinking_config"), "thinkingLevel", "thinking_level")
    assert str(getattr(level, "value", level)).upper() == "LOW"
    assert field(sent, "maxOutputTokens", "max_output_tokens") == 512
    if request_type == "phone":
        mode = field(field(bodies[0], "toolConfig", "tool_config"), "functionCallingConfig", "function_calling_config")["mode"]
        assert str(getattr(mode, "value", mode)) == "ANY"
    else:
        assert field(sent, "responseMimeType", "response_mime_type") == "application/json"


def test_sdk_to_expressive_socket_keeps_the_hint_out_of_speech(phone):  # noqa: F811
    async def call():
        sockets = []
        line = spoken_line(phone)
        bodies = connected(line.talk.engine, reply("How long has your back been hurting?", "gentle concern"))
        async with expressive(line, sockets) as speech:
            line.voice.tts = speech
            await speak(line, "My back is hurting.")
            await played(line)
            await line.voice.stop()
        return line, bodies, spoken_inputs(sockets)

    line, bodies, inputs = asyncio.run(call())
    assert len(bodies) == 1
    assert line.talk.engine.last_reply == "I'm sorry to hear that. How long has your back been hurting?"
    assert inputs == ["[Indian accent, normal phone call, gentle concern] I'm sorry to hear that. How long has your back been hurting?"]
    assert "gentle" not in line.voice.last_turn.reply and "[" not in line.voice.last_turn.reply
