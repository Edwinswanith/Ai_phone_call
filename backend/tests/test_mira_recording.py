"""Simulated phone calls that check the saved audio and conversation files. No provider is contacted."""

import base64
import json
import subprocess
import threading
import time
import wave
from collections import deque
from contextlib import nullcontext
from datetime import datetime
from unittest.mock import AsyncMock, Mock

import pytest
from anyio import ClosedResourceError, EndOfStream
from pipecat.audio.vad.vad_analyzer import VADState
from plivo.utils.signature_v3 import construct_get_url, get_signature_v3
from starlette.websockets import WebSocketDisconnect

from app.api.mira_phone import CALLBACK, MEDIA
from app.services.mira_gemini import function_reply
from app.voice.mira_phone_identity import GREETING, RECORDED_GREETING, PhoneGemini
from app.voice.mira_recording import NOTICE, CallRecorder, LiveCall, refuses_recording
from app.voice.mira_voice import VoiceEvent
from app.voice.storage import ConversationStore
from conftest import AUTH_TOKEN
from test_mira_phone import CALL_ID, CALLER, FIELDS, _operator_dashboard, phone, signed  # noqa: F401 - phone is a fixture

SLOT = "D01-20261224-1000"
FRAME = 160
CALLER_TONE, MIRA_TONE = b"\x90", (6000).to_bytes(2, "little", signed=True)
ENDED = FIELDS | {"HangupCauseName": "Normal Hangup", "HangupCauseCode": "4000", "HangupSource": "Caller"}


class SimulatedCall:
    """Play a signed Plivo media stream in real time, with scripted recognition, model and speech."""

    def __init__(self, client, repo, monkeypatch, speech=None, caller_speech=None):
        self.client, self.repo = client, repo
        self.speech = speech or (lambda text: MIRA_TONE * 1600)
        self.caller_speech = caller_speech or (lambda text: CALLER_TONE * 1600)
        self.cues, self.replies = deque(), deque()
        self.outgoing = self.chunk = 0
        self.closed = threading.Event()
        self.listening = threading.Event()
        self.speaking = threading.Event()
        self.spoken: list[str] = []
        simulation = self

        class Recognition:
            def __init__(self, *_, **__):
                pass

            async def start(self, on_result, _):
                self.voice = on_result.__self__

            async def send(self, packet):
                while simulation.cues:
                    cue, text = simulation.cues.popleft()
                    if cue == "start":
                        await self.voice.speech_start()
                    else:
                        await self.voice.speech_end()
                        await self.voice.final(VoiceEvent(event="final", text=text), explicit=True)
                return len(packet)

            async def finalize(self):
                pass

            async def close(self):
                pass

        class Speech:
            def __init__(self, _speech, voice, _usage):
                simulation.voice = voice

            async def stream(self, text):
                simulation.spoken.append(text)
                pcm = simulation.speech(text)
                for offset in range(0, len(pcm), 3200):
                    yield pcm[offset:offset + 3200]

        def engine(repo, call):
            result = PhoneGemini(repo, call)
            with repo._atomic() as db:
                result.state.slots = [repo._slot(db, SLOT)]
            return result

        generate = AsyncMock(side_effect=lambda *_, **__: simulation.replies.popleft())
        generate.timings = {}
        quiet = Mock(analyze_audio=AsyncMock(return_value=VADState.QUIET), cleanup=AsyncMock())
        monkeypatch.setattr(repo, "directory", lambda *_: [])
        monkeypatch.setattr("app.voice.mira_voice.SanaPlaybackVAD", lambda **_: quiet)
        for name, value in {"gemini_client": lambda _: nullcontext(Mock()), "MiraFlux": lambda _: nullcontext(Mock()),
                            "LiveGemini": lambda *_, **__: generate, "NovaStream": Recognition, "LiveSpeech": Speech,
                            "PhoneGemini": engine}.items():
            monkeypatch.setattr(f"app.api.mira_phone.{name}", value)

    def __enter__(self):
        path = CALLBACK + "/answer"
        assert self.client.post(path, data=FIELDS, headers=signed(path, FIELDS)).status_code == 200
        with self.repo._atomic() as db:
            path = MEDIA + "/" + db.rows("sessions")[0]["id"]
        url = construct_get_url("wss://phone.example.com" + path, {}).decode()
        self.context = self.client.websocket_connect(path, headers={
            "X-Plivo-Signature-V3": get_signature_v3(AUTH_TOKEN, url, "offline").decode(),
            "X-Plivo-Signature-V3-Nonce": "offline"})
        self.socket = self.context.__enter__()
        self.socket.send_json({"event": "start", "start": {
            "streamId": "stream-123", "callId": CALL_ID,
            "mediaFormat": {"encoding": "audio/x-mulaw", "sampleRate": 8000}}})
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()
        return self

    def __exit__(self, *_):
        self.hang_up()

    def _read(self):
        playing_until = 0.0
        generation = 0
        try:
            while True:
                message = self.socket.receive_json()
                if message["event"] == "playAudio":
                    self.listening.clear()
                    self.speaking.set()
                    samples = len(message["media"]["payload"]) * 3 // 4
                    playing_until = max(playing_until, time.monotonic()) + samples / 8000
                elif message["event"] == "clearAudio":
                    generation += 1
                    playing_until = 0.0
                    self.speaking.clear()
                elif message["event"] == "checkpoint":
                    threading.Thread(target=self._acknowledge, daemon=True,
                                     args=(message["name"], playing_until, generation, lambda: generation)).start()
        except (WebSocketDisconnect, RuntimeError, ClosedResourceError, EndOfStream):
            self.closed.set()

    def _acknowledge(self, name, due, generation, current):
        time.sleep(max(0, due - time.monotonic()))
        if generation == current() and not self.closed.is_set():
            self.socket.send_json({"event": "playedStream", "streamId": "stream-123", "name": name})
            time.sleep(.02)
            self.speaking.clear()
            self.listening.set()

    def _packet(self, audio):
        self.chunk += 1
        self.socket.send_json({"event": "media", "streamId": "stream-123", "media": {
            "payload": base64.b64encode(audio.ljust(FRAME, b"\xff")).decode(), "chunk": self.chunk}})

    def send(self, audio):
        due = time.monotonic()
        for offset in range(0, len(audio), FRAME):
            if self.closed.is_set():
                return
            self._packet(audio[offset:offset + FRAME])
            due += .02
            time.sleep(max(0, due - time.monotonic()))

    def wait(self, event, seconds=6):
        limit = time.monotonic() + seconds
        while not event.is_set() and not self.closed.is_set():
            assert time.monotonic() < limit, f"The simulated call stopped after {self.spoken}"
            self.send(b"\xff" * FRAME)

    def say(self, text, *replies, interrupting=False):
        self.wait(self.speaking if interrupting else self.listening)
        if not interrupting:
            self.send(b"\xff" * FRAME * 20)  # People pause before they answer; Mira ignores an instant "yes".
        self.listening.clear()
        self.replies.extend(replies)
        self.cues.append(("start", text))
        self.send(self.caller_speech(text))
        self.cues.append(("end", text))
        self.send(b"\xff" * FRAME)

    def hang_up(self):
        if self.context:
            # A caller who hangs up closes the stream; wait for the server to finish, as Uvicorn does.
            self.socket.close()
            self.reader.join(10)
            context, self.context = self.context, None
            context.__exit__(None, None, None)


def hang_up_callback(client):
    path = CALLBACK + "/hangup"
    assert client.post(path, data=ENDED, headers=signed(path, ENDED)).status_code == 204


def saved(settings):
    [folder] = (settings.recordings_dir / "mira").glob("*/*")
    return folder, {file.name for file in folder.iterdir()}, json.loads((folder / "call.json").read_text("utf-8"))


def channels(folder):
    audio = subprocess.run(["ffmpeg", "-v", "error", "-i", str(folder / "conversation.mp3"), "-f", "s16le", "-"],
                           capture_output=True, check=True).stdout
    samples = memoryview(audio).cast("h")
    return samples[::2], samples[1::2]


@pytest.fixture
def recorded(phone, tmp_path):  # noqa: F811
    client, repo, documents, settings = phone
    settings.mira_recording_enabled = True
    settings.recordings_dir = tmp_path / "recordings"
    return client, repo, documents, settings


def book(call):
    call.say("The first time please, my name is Anita Rao", function_reply(("prepare_booking", {"slot_id": SLOT})))
    call.say("Yes")
    call.say("No, that's all, thank you")


def test_booking_call_saves_playable_stereo_audio_and_conversation(recorded, monkeypatch):
    client, repo, _, settings = recorded
    with SimulatedCall(client, repo, monkeypatch) as call:
        book(call)
        call.wait(call.closed)
    assert call.voice == settings.mira_voice == "flux-priya-en"
    hang_up_callback(client)
    folder, files, summary = saved(settings)
    assert files == {"conversation.mp3", "conversation.txt", "conversation.json", "call.json"}
    assert folder.parent.name == "2026-12-23" and folder.name.startswith("120000_")
    turns = json.loads((folder / "conversation.json").read_text("utf-8"))["turns"]
    assert [turn["speaker"] for turn in turns] == ["mira", "caller"] * 3 + ["mira"]
    assert turns[0]["text"] == RECORDED_GREETING and {turn.get("status") for turn in turns} == {"played", None}
    trace = json.loads((folder / "conversation.json").read_text("utf-8"))["trace"]
    assert trace[0]["heard"] == turns[1]["text"] and trace[0]["sent_to_model"] == "The first time please"
    text = (folder / "conversation.txt").read_text("utf-8")
    assert "Caller: Yes\n" in text and "Mira: Done, " in text and "Anything else I can help you with?\n" in text
    assert summary["outcome"] == "booked" and summary["appointment_ids"] == [1] and summary["patient_id"]
    assert summary["hangup_cause"] == "Normal Hangup" and summary["recording"] == "mp3_ready" and not summary["errors"]
    assert CALLER not in (folder / "call.json").read_text("utf-8") and summary["caller_number"].endswith("211")
    left, right = channels(folder)
    assert len(left) / 8000 == pytest.approx(summary["recording_seconds"], abs=.15)
    assert max(map(abs, left)) > 1000 and max(map(abs, right)) > 1000


def test_sudden_hang_up_and_interruption_are_saved(recorded, monkeypatch):
    client, repo, _, settings = recorded
    long = lambda text: MIRA_TONE * (1600 if NOTICE in text else 24000)  # noqa: E731
    with SimulatedCall(client, repo, monkeypatch, speech=long) as call:
        call.say("The first time please, my name is Anita Rao", function_reply(("prepare_booking", {"slot_id": SLOT})))
        call.say("Wait", interrupting=True)
        call.hang_up()
    hang_up_callback(client)
    folder, files, summary = saved(settings)
    assert files == {"conversation.mp3", "conversation.txt", "conversation.json", "call.json"}
    turns = json.loads((folder / "conversation.json").read_text("utf-8"))["turns"]
    assert "interrupted" in {turn.get("status") for turn in turns}
    assert "(interrupted)" in (folder / "conversation.txt").read_text("utf-8")
    assert summary["outcome"] == "no_change" and summary["recording_seconds"] < 3


def test_refusal_deletes_audio_and_words_but_booking_continues(recorded, monkeypatch):
    client, repo, documents, settings = recorded
    with SimulatedCall(client, repo, monkeypatch) as call:
        call.say("Please don't record this call")
        book(call)
        call.wait(call.closed)
    hang_up_callback(client)
    _, files, summary = saved(settings)
    assert files == {"call.json"} and summary["recording"] == "refused_and_deleted"
    assert summary["outcome"] == "booked" and len(documents.rows_by_name["appointments"]) == 1
    assert sum(NOTICE in text for text in call.spoken) == 1 and "deleted" in call.spoken[1]


def test_interrupted_notice_is_repeated_before_anything_is_saved(recorded, monkeypatch):
    client, repo, _, settings = recorded
    long = lambda text: MIRA_TONE * (16000 if text == RECORDED_GREETING else 1600)  # noqa: E731
    with SimulatedCall(client, repo, monkeypatch, speech=long) as call:
        call.say("The first time please, private words", function_reply(("prepare_booking", {"slot_id": SLOT})),
                 interrupting=True)
        call.wait(call.listening)
        call.hang_up()
    folder, _, summary = saved(settings)
    assert call.spoken[1].startswith(f"Hi! This is Mira from hospital reception. {NOTICE} ") and summary["turns_before_notice"] == 1
    assert "private words" not in (folder / "conversation.json").read_text("utf-8")


def test_failed_mp3_keeps_wav_and_recording_off_saves_nothing(recorded, monkeypatch):
    client, repo, _, settings = recorded
    settings.ffmpeg_path = "missing-ffmpeg"
    with SimulatedCall(client, repo, monkeypatch) as call:
        call.wait(call.listening)
        call.hang_up()
    folder, files, summary = saved(settings)
    assert "conversation.wav" in files and "mp3_encoding_failed_wav_kept" in summary["errors"]
    with wave.open(str(folder / "conversation.wav")) as audio:
        assert audio.getnchannels() == 2 and audio.getnframes()


def test_recording_is_off_by_default(phone, monkeypatch, tmp_path):  # noqa: F811
    client, repo, _, settings = phone
    settings.recordings_dir = tmp_path / "recordings"
    with SimulatedCall(client, repo, monkeypatch) as call:
        call.wait(call.listening)
        call.hang_up()
    hang_up_callback(client)
    assert call.spoken == [GREETING] and not settings.recordings_dir.exists()


def test_hangup_without_media_records_the_cause_and_clean_up_leaves_it(recorded, monkeypatch):
    client, repo, _, settings = recorded
    path = CALLBACK + "/answer"
    client.post(path, data=FIELDS, headers=signed(path, FIELDS))
    hang_up_callback(client)
    folder, files, summary = saved(settings)
    assert files == {"call.json"} and summary["hangup_cause"] == "Normal Hangup" and summary["recording"] == "no_media"
    old = folder.parent.with_name("2020-01-01")
    folder.parent.rename(old)
    ConversationStore(settings).prune()
    assert (old / folder.name / "call.json").is_file()


@pytest.mark.parametrize(("text", "refuses"), [
    ("Please don't record this call", True), ("Stop recording", True), ("I don’t want to be recorded.", True),
    ("Can you not record me? I want an appointment", True), ("No recording please", True),
    ("Do not save this call", True), ("Turn the recording off", True),
    ("I don't have my medical record", False), ("Is this recorded?", False), ("No, tomorrow please", False),
    ("I have no record of my appointment", False), ("Yes, you can record", False),
    ("Stop", False), ("Please don't cancel my appointment", False),
])
def test_recording_refusal_wording(text, refuses):
    assert refuses_recording(text) is refuses


def test_queued_audio_is_dropped_when_the_caller_interrupts():
    clock = [0]
    recorder = CallRecorder(now=lambda: clock[0])
    recorder.speak(1, RECORDED_GREETING)
    recorder.mira_audio(1, MIRA_TONE * 8000)
    clock[0] = 1_000_000_000
    recorder.caller_audio(MIRA_TONE * 8000)
    assert not recorder.audio.inbound  # The caller is not saved until the notice has played.
    recorder.played(1)
    clock[0] = 1_020_000_000
    recorder.caller_audio(MIRA_TONE * 160)
    assert recorder.audio.inbound == bytes(8000 * 2) + MIRA_TONE * 160
    recorder.speak(2, "A long reply")
    recorder.mira_audio(2, MIRA_TONE * 40000)
    clock[0] = 1_500_000_000
    recorder.interrupted(2)
    assert len(recorder.audio.outbound) == 12000 * 2
    recorder.refuse()
    assert recorder.audio is None and not recorder.turns and not recorder.needs_notice


LIVE = "/api/mira/hospital/live-call"


def test_staff_follow_a_live_call_and_its_booking(recorded, monkeypatch):
    client, repo, _, _ = recorded
    assert client.get(LIVE).status_code == 401
    headers = _operator_dashboard(client)
    assert client.get(LIVE, headers=headers).json() == {"line_open": True, "text_on": True, "call": None}
    with SimulatedCall(client, repo, monkeypatch) as call:
        call.say("The first time please, my name is Anita Rao", function_reply(("prepare_booking", {"slot_id": SLOT})))
        call.wait(call.listening)
        live = client.get(LIVE, headers=headers).json()["call"]
        assert live["ended_at"] is None and live["name"] == "Anita Rao" and live["appointment"] is None
        assert [turn["speaker"] for turn in live["turns"]] == ["mira", "caller", "mira"]
        call.say("Yes")
        call.say("No, that's all, thank you")
        call.wait(call.closed)
    response = client.get(LIVE, headers=headers)
    live = response.json()["call"]
    assert live["ended_at"] and live["appointment"]["operation"] == "book" and live["appointment"]["doctor_id"] == "D01"
    assert CALLER not in response.text and response.headers["Cache-Control"] == "private, no-store"
    later = repo.clock() + 601
    repo.clock = lambda: later
    assert client.get(LIVE, headers=headers).json()["call"] is None


def test_live_words_disappear_when_recording_is_refused():
    recorder = CallRecorder()
    live = LiveCall({"id": "x", "opened_at": 1, "caller_number": None}, recorder)
    recorder.hearing("before the notice")
    assert live.view()["speaking"] == ""
    recorder.speak(1, RECORDED_GREETING)
    recorder.played(1)
    recorder.hearing("don't rec")
    assert live.view()["speaking"] == "don't rec"
    recorder.refuse()
    recorder.hearing("private")
    view = live.view()
    assert view["refused"] and not view["turns"] and not view["speaking"]
