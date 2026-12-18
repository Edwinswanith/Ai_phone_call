"""Engine adapters. The native adapter has no cascade provider dependencies."""

import asyncio
import base64
import json
from contextlib import suppress
from decimal import Decimal
from types import SimpleNamespace
from typing import Protocol
from uuid import uuid4

import numpy as np
from google import genai
from google.genai import types
from pipecat.audio.g711 import pcm_to_ulaw, ulaw_to_pcm
from pipecat.audio.resamplers.sinc_stream_resampler import SincStreamAudioResampler

from app.voice.performance import VoicePerformance
from app.voice.playback import MEDIA_WRITE, MediaWrite
from app.voice.prompts import system_instruction
from app.voice.recording_consent import stops_recording
from app.voice.session import ConversationRequest
from app.voice.storage import ConversationStore
from benchmarks.voice_baseline.simulator.fixtures import FRAME, RATE, read_wav
from benchmarks.voice_baseline.simulator.media import NETWORKS
from benchmarks.voice_baseline.simulator.planning import LimitReached, Meter
from benchmarks.voice_baseline.simulator.scoring import case_result, contains
from .corpus import fixture_directory
from .simulator import LabPeer, schedule

LIVE_MODEL = "gemini-3.8-live"
LIVE_OUTPUT_TOKENS = 1024
LIVE_INPUT_TOKENS_PER_SECOND_BOUND = 40


class VoiceEngine(Protocol):
    """Run one isolated duplex audio session against the shared simulated peer.

    Cancellation closes the session. Returned evidence uses measured stages only.
    """

    async def run(self, settings, case, cap, scratch, manifest, budget, seed): ...


def save_played_stereo(settings, peer, folder):
    customer = [(offset, ulaw_to_pcm(frame)) for offset, frame in peer.source_samples]
    tracks = (customer, peer.played_audio)
    end = max((offset + len(frame) // 2 for channel in tracks for offset, frame in channel), default=0)
    if not end:
        return None
    audio = np.zeros((end, 2), dtype="<i2")
    for channel, frames in enumerate(tracks):
        for offset, frame in frames:
            pcm = np.frombuffer(frame, dtype="<i2")
            audio[offset:offset + len(pcm), channel] = pcm
    folder.mkdir(parents=True, exist_ok=True)
    recording = SimpleNamespace(audio=[audio.tobytes()])
    ConversationStore(settings)._save_audio(folder, recording)
    return str(folder / "conversation.mp3") if recording.recording_status == "mp3_ready" else None


class Cascade:
    async def run(self, settings, case, cap, scratch, manifest, budget, seed):
        from benchmarks.voice_baseline.simulator.runner import execute, save_media

        meter = Meter(budget, cap["limits"], cap["request_limit"], 2 * settings.gemini_max_output_tokens)
        meter.charge(stt_minute=cap["limits"]["stt_minute"])
        call, peer, evidence, manager, outcome = await execute(
            settings, case, cap["network"], seed, cap["max_seconds"], scratch,
            fixture_directory(cap["fixture"]), manifest, meter,
            scheduler=schedule, peer_type=LabPeer,
        )
        row = case_result(case, call, peer, evidence, outcome)
        row.update(provider_models=sorted({item["returned_model"] for item in evidence.requests.values()
                                           if item["returned_model"]}), budget_stop=evidence.stop_reason)
        if call.can_retain_transcript:
            row["generated_assistant"] = [item["text"] for item in evidence.requests.values() if item["text"]]
            row["customer_transcripts"] = [item["text"] for item in call.transcript if item["speaker"] == "customer"]
            row["confirmed_assistant"] = [item["text"] for item in call.transcript if item["speaker"] == "assistant"]
        for line in row["turns"]:
            timing = line["timing"]
            metrics = {
                "speech_end_to_first_generated_audio": ("speech_end", "tts_first_audio"),
                "first_playback_to_confirmation": ("first_playback", "playback_ack"),
            }
            for name, (start, end) in metrics.items():
                if start in timing and end in timing and timing[start] is not None and timing[end] >= timing[start]:
                    row["latency_samples_ms"].setdefault(name, []).append(timing[end] - timing[start])

        def save(folder, transcript):
            artifacts = save_media(manager, call, peer, folder, transcript)
            if call.can_retain_transcript and call.consent == "granted":
                if original := artifacts.pop("stereo", None):
                    artifacts["pipeline_stereo"] = original
                if audible := save_played_stereo(settings, peer, folder / "telephone-playback"):
                    artifacts["stereo"] = audible
            return artifacts
        return row, peer, save


class LiveSession:
    def __init__(self, case, network, seed, cap):
        self.performance = VoicePerformance()
        self.stop = asyncio.Event()
        self.recording_mode = case.get("recording_mode", "prior_consent")
        self.consent_prompt_played = False
        self.consent = "pending" if self.recording_mode == "prior_consent" else "disabled"
        if self.recording_mode not in {"prior_consent", "disabled"}:
            raise ValueError("This native adapter only retains synthetic prior-consent sessions.")
        self.peer = LabPeer(str(uuid4()), self.performance.epoch, NETWORKS[network], seed, self.authorized)
        self.generation = 0
        self.pending = {}
        self.customer = []
        self.generated = []
        self.confirmed = []
        self.customer_text = []
        self.assistant_text = []
        self.latency = {}
        self.usage = {"input_tokens": 0, "output_tokens": 0, "input_seconds": 0, "output_seconds": 0}
        self.output_pcm = bytearray()
        self.max_seconds = cap["max_seconds"]
        self.max_responses = cap["request_limit"]
        self.audio_in = SincStreamAudioResampler()
        self.audio_out = SincStreamAudioResampler()
        self.input_loud = 0
        self.error = None

    def authorized(self):
        return self.consent == "granted"

    async def event(self, event, **fields):
        await self.peer.send({"type": "websocket.send", "text": json.dumps(
            {"event": event, "streamId": self.peer.stream, **fields})})

    async def speak(self, pcm, turn):
        token = MEDIA_WRITE.set(MediaWrite(self.generation, turn.id if turn else None))
        try:
            await self.event("playAudio", media={"contentType": "audio/x-mulaw", "sampleRate": RATE,
                                                "payload": base64.b64encode(pcm_to_ulaw(pcm)).decode("ascii")})
        finally:
            MEDIA_WRITE.reset(token)

    async def stop_playback(self, turn):
        marks = self.performance.interrupt(turn.generation)
        turn.finish("cancelled", "interrupted")
        self.pending.pop("turn-" + str(turn.id), None)
        self.assistant_text.clear()
        self.output_pcm.clear()
        await self.audio_out.reset()
        await self.event("clearAudio")
        marks["clear_written"] = self.performance.epoch + round(self.peer.ms() * 1e6)
        self.generation += 1

    async def inbound(self, session):
        while not self.stop.is_set():
            event = json.loads((await self.peer.inbox.get())["text"])
            if event["event"] == "playedStream":
                name = event["name"]
                if name == "opening":
                    self.consent_prompt_played = True
                    if self.recording_mode == "prior_consent":
                        self.consent = "granted"
                elif playback := self.pending.pop(name, None):
                    turn, text = playback
                    turn.mark("playback_ack")
                    turn.finish("completed")
                    if self.authorized() and text:
                        self.confirmed.append(text)
            if event["event"] != "media" or not self.consent_prompt_played:
                continue
            pcm = ulaw_to_pcm(base64.b64decode(event["media"]["payload"], validate=True))
            rms = np.sqrt(np.mean(np.square(np.frombuffer(pcm, dtype="<i2").astype(np.float32))))
            self.input_loud = self.input_loud + 1 if rms >= 650 else 0
            # Once the model has finished, the provider cannot cancel audio
            # already buffered at the telephone. Clear that window locally.
            turn = self.performance.active
            if self.input_loud == 6 and turn and "native_generation_complete" in turn.marks:
                await self.stop_playback(turn)
            data = await self.audio_in.resample(pcm, RATE, 16000)
            self.usage["input_seconds"] += len(pcm) / 2 / RATE
            if self.usage["input_seconds"] > self.max_seconds + 1:
                raise LimitReached("Native audio input allowance reached.")
            await session.send_realtime_input(audio=types.Blob(data=data, mime_type="audio/pcm;rate=16000"))

    def turn(self):
        turn = self.performance.active
        if turn is None or "native_generation_complete" in turn.marks:
            if len(self.performance.turns) >= self.max_responses:
                raise LimitReached("Native response allowance reached.")
            turn = self.performance.begin()
            # Native audio exposes no separate recognition or model-input stage.
            turn.marks.pop("user_finalized", None)
            turn.generation = self.generation
        return turn

    async def receive(self, session):
        while not self.stop.is_set():
            async for message in session.receive():
                if message.go_away:
                    raise RuntimeError("Live provider requested session closure")
                if (usage := message.usage_metadata) is not None:
                    self.usage["input_tokens"] += usage.prompt_token_count or 0
                    self.usage["output_tokens"] += (usage.response_token_count or 0) + (usage.thoughts_token_count or 0)
                    bound_in = self.max_responses * (8000 + LIVE_INPUT_TOKENS_PER_SECOND_BOUND * self.max_seconds
                                                      + self.max_responses * LIVE_OUTPUT_TOKENS)
                    if self.usage["input_tokens"] > bound_in or self.usage["output_tokens"] > self.max_responses * LIVE_OUTPUT_TOKENS:
                        raise LimitReached("Reported native usage exceeded the reserved allowance.")
                server = message.server_content
                if not server:
                    continue
                if server.interim_input_transcription:
                    self.peer.log("native_input_interim")
                if server.input_transcription and server.input_transcription.text:
                    self.peer.log("native_input_transcription")
                    if self.authorized():
                        self.customer_text.append(server.input_transcription.text)
                        if stops_recording("".join(self.customer_text)):
                            self.consent = "withdrawn"
                            for trace in (self.customer_text, self.assistant_text, self.customer, self.generated,
                                          self.confirmed, self.peer.source_samples, self.peer.played_audio):
                                trace.clear()
                            self.pending.clear()
                            self.peer.log("recording_withdrawn")
                if server.interrupted:
                    if turn := self.performance.active:
                        await self.stop_playback(turn)
                    if self.authorized() and self.customer_text:
                        self.customer.append("".join(self.customer_text).strip())
                    self.customer_text.clear()
                    continue
                parts = list(server.model_turn.parts or []) if server.model_turn else []
                audio = [part.inline_data for part in parts if part.inline_data and part.inline_data.data]
                if server.output_transcription and server.output_transcription.text and self.authorized():
                    self.assistant_text.append(server.output_transcription.text)
                if audio:
                    current = self.performance.active
                    if current and "native_generation_complete" in current.marks:
                        await self.stop_playback(current)
                    turn = self.turn()
                    for part in audio:
                        mime = (part.mime_type or "audio/pcm").replace(" ", "").split(";")
                        if mime[0] != "audio/pcm" or (len(mime) > 1 and "rate=24000" not in mime[1:]):
                            raise ValueError("Native provider returned an unexpected audio format")
                        self.usage["output_seconds"] += len(part.data) / 2 / 24000
                        if self.usage["output_seconds"] > self.max_responses * LIVE_OUTPUT_TOKENS / 25:
                            raise LimitReached("Native output audio allowance reached.")
                        turn.mark("native_first_audio")
                        packet = await self.audio_out.resample(part.data, 24000, RATE)
                        self.output_pcm.extend(packet)
                        while len(self.output_pcm) >= FRAME * 2:
                            await self.speak(bytes(self.output_pcm[:FRAME * 2]), turn)
                            del self.output_pcm[:FRAME * 2]
                if server.turn_complete:
                    if self.authorized() and self.customer_text:
                        self.customer.append("".join(self.customer_text).strip())
                    self.customer_text.clear()
                    if turn := self.performance.active:
                        self.output_pcm.extend(await self.audio_out.flush())
                        if self.output_pcm:
                            await self.speak(bytes(self.output_pcm), turn)
                        self.output_pcm.clear()
                        turn.mark("native_generation_complete")
                        text = "".join(self.assistant_text).strip()
                        if self.authorized() and text:
                            self.generated.append(text)
                        self.assistant_text.clear()
                        if "native_first_audio" in turn.marks:
                            name = "turn-" + str(turn.id)
                            self.pending[name] = turn, text
                            await self.event("checkpoint", name=name)
                        else:
                            turn.finish("failed", "no_native_output")
            await asyncio.sleep(0)

    async def exchange(self, session, case, manifest, seconds, fixtures):
        self.peer.opened.set()
        tasks = [asyncio.create_task(coro) for coro in (self.inbound(session), self.receive(session),
                 self.peer.caller(), self.peer.playout())]
        outcome = "scenario_timeout"
        try:
            opening = "notice-ta-01.wav" if case["language"] in {"ta", "mixed"} else "notice-en-01.wav"
            if self.recording_mode == "disabled":
                opening = "notice-unrecorded-01.wav"
            pcm = read_wav(fixtures / opening)
            for index in range(0, len(pcm), FRAME * 2):
                await self.speak(pcm[index:index + FRAME * 2], None)
            await self.event("checkpoint", name="opening")
            driver = asyncio.create_task(schedule(case, self.peer, self, fixtures, manifest, seconds))
            tasks.append(driver)
            done, _ = await asyncio.wait(tasks, timeout=seconds, return_when=asyncio.FIRST_COMPLETED)
            for task in tasks:
                if task in done and task is not driver:
                    task.result()
                    return "pipeline_stopped"
            if driver in done:
                outcome = driver.result()
        finally:
            self.stop.set()
            self.peer.closed.set()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        return outcome

    def save(self, settings, folder, transcript):
        from benchmarks.voice_baseline.simulator.fixtures import dump
        if not self.authorized():
            return {}
        dump(transcript, {"customer": self.customer, "generated_assistant": self.generated,
                          "playback_confirmed_assistant": self.confirmed})
        artifacts = {"transcript": str(transcript)}
        if stereo := save_played_stereo(settings, self.peer, folder):
            artifacts["stereo"] = stereo
        return artifacts


class GeminiLive:
    async def run(self, settings, case, cap, scratch, manifest, budget, seed):
        budget.reserve(Decimal(cap["reservation"]))
        exchange = LiveSession(case, cap["network"], seed, cap)
        instruction = system_instruction(ConversationRequest(to="+919000000001", language=case["language"]))
        config = types.LiveConnectConfig(
            system_instruction=instruction, response_modalities=["AUDIO"], max_output_tokens=LIVE_OUTPUT_TOKENS,
            input_audio_transcription=types.AudioTranscriptionConfig(),
            output_audio_transcription=types.AudioTranscriptionConfig(),
        )
        client = genai.Client(api_key=settings.gemini_api_key.get_secret_value(), http_options={"api_version": "v1beta"})
        outcome = "provider_failure"
        budget_stop = None
        try:
            async with asyncio.timeout(cap["max_seconds"] + 7):
                async with client.aio.live.connect(model=LIVE_MODEL, config=config) as session:
                    fixtures = fixture_directory(cap["fixture"])
                    outcome = await exchange.exchange(session, case, manifest, cap["max_seconds"], fixtures)
        except LimitReached as exc:
            budget_stop = str(exc)
            outcome = "benchmark_limit"
        except TimeoutError:
            exchange.error = "Session setup or streaming exceeded the native session deadline."
        except Exception as exc:
            # Wire diagnostics may contain authorization or request metadata.
            response = getattr(exc, "rcvd", None)
            code = getattr(exc, "code", None) or getattr(response, "code", None)
            exchange.error = f"{type(exc).__name__}" + (f" (code {code})" if isinstance(code, int) else "")
        finally:
            with suppress(Exception):
                await client.aio.aclose()
        peer = exchange.peer
        turns = exchange.performance.public()
        last_answer = exchange.confirmed[-1] if exchange.confirmed else ""
        facts = [{"include": rule["include"], "status": (
            "pass" if all(contains(last_answer, group) for group in rule["include"]) else "fail"
        ) if last_answer else "pending"} for rule in case.get("checks", [])]
        samples = {}
        starts = [e for e in peer.events if e["event"] == "fixture_start"]
        for i, start in enumerate(starts):
            limit = starts[i + 1]["first_sample_ms"] if i + 1 < len(starts) else float("inf")
            for name, values in (
                ("speech_end_to_simulated_playback", peer.first_played.values()),
                ("speech_end_to_first_generated_audio", (t["marks_ms"].get("native_first_audio") for t in turns["turns"])),
                ("speech_end_to_native_input_transcription", (e["ms"] for e in peer.events
                                                              if e["event"] == "native_input_transcription")),
            ):
                if played := next((ms for ms in values if ms is not None and start["last_sample_ms"] <= ms < limit), None):
                    samples.setdefault(name, []).append(played - start["last_sample_ms"])
        for item in turns["barge_ins"]:
            clear = next((e for e in peer.clear_times if e["generation"] == item["generation"]), None)
            if clear:
                accepted = item["marks_ms"]["interrupt_accepted"]
                samples.setdefault("native_interruption_detection_to_audible_stop", []).append(clear["simulated_stop_ms"] - accepted)
        for turn in turns["turns"]:
            first = peer.first_played.get(turn["id"])
            confirmed = turn["marks_ms"].get("playback_ack")
            if first is not None and confirmed is not None:
                samples.setdefault("first_playback_to_confirmation", []).append(confirmed - first)
        critical = ["stale playback"] if peer.stale_after_clear else []
        row = {"id": case["id"], "status": "pending_human_review", "outcome": outcome,
               "complete": outcome == "completed", "critical": critical, "facts": facts,
               "performance": turns, "latency_samples_ms": samples, "duration_s": peer.ms() / 1000,
               "customer_transcripts": exchange.customer, "generated_assistant": exchange.generated,
               "confirmed_assistant": exchange.confirmed, "usage": exchange.usage,
               "estimated_cost_usd": (exchange.usage["input_tokens"] * 3 + exchange.usage["output_tokens"] * 12) / 1e6,
               "call_error_component": "Gemini Live" if exchange.error else None, "call_error": exchange.error,
               "investigation": [], "provider_models": [], "requested_model": LIVE_MODEL, "budget_stop": budget_stop,
               "recording_consent": exchange.consent, "stale_playback_count": peer.stale_after_clear,
               "actual_billed_cost_usd": None}
        return row, peer, lambda folder, transcript: exchange.save(settings, folder, transcript)
