"""Bounded consent-gated taps for the isolated cascade simulator.

The normal FastAPI app never imports these hooks. They delegate to the installed
processors and SDKs and run in a single audit process, with no production sockets.
"""

from __future__ import annotations

import asyncio
import base64
import json
from collections import defaultdict
from contextlib import aclosing, asynccontextmanager, contextmanager, nullcontext
from contextvars import ContextVar
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from deepgram.listen.v1.client import AsyncV1Client
from deepgram.listen.v1.socket_client import AsyncV1SocketClient
from google.genai.models import AsyncModels
from google.genai.types import HttpOptions, HttpRetryOptions
from pipecat.frames.frames import InputAudioRawFrame, InterimTranscriptionFrame, LLMContextFrame, LLMTextFrame, TranscriptionFrame

from app.voice import deepgram_speech, pipeline
from app.voice.playback import MEDIA_WRITE, PlivoWrites
from benchmarks.voice_baseline.simulator.probe import observe
from benchmarks.voice_lab.simulator import LabPeer
from .voice43_connectivity import provider_error

MAX_AUDIO_BYTES = 48 * 1024 * 1024
MAX_EVENTS = 150_000
MAX_TEXT_BYTES = 16 * 1024 * 1024
SOURCE = ContextVar("phase41_speak_source", default="unknown")
SYNTHESIS = ContextVar("phase41_synthesis", default=None)


class Trace:
    def __init__(self, journal: Path | None = None):
        self.call = None
        self.epoch = perf_counter_ns()
        self.events: list[dict] = []
        self.audio: dict[str, bytearray] = defaultdict(bytearray)
        self.connections: dict[tuple[str, int], tuple[object, str]] = {}
        self.next_utterance = 0
        self.audio_size = 0
        self.text_size = 0
        self.truncated = False
        self.revoked = False
        self.journal = journal
        self.provider_failures: list[dict] = []

    def bind(self, call) -> None:
        self.call = call
        self.epoch = call.performance.epoch

    def can_store_content(self) -> bool:
        if self.call and self.call.consent in {"withdrawn", "declined"}:
            self.revoke()
        return not self.revoked and bool(self.call and self.call.can_retain_transcript)

    def revoke(self) -> None:
        if self.revoked:
            return
        self.revoked = True
        self.audio.clear()
        self.audio_size = self.text_size = 0
        for item in self.events:
            item.pop("content", None)
            item.pop("audio", None)

    def event(self, label: str, *, content=None, track: str | None = None, payload: bytes | None = None, **values):
        allowed = self.can_store_content()
        if len(self.events) >= MAX_EVENTS:
            self.truncated = True
            return
        row = {"seq": len(self.events) + 1, "ms": round((perf_counter_ns() - self.epoch) / 1e6, 3),
               "event": label, **values}
        if payload is not None:
            row["bytes"] = len(payload)
        if allowed and content is not None:
            size = len(json.dumps(content, ensure_ascii=False).encode("utf-8"))
            if self.text_size + size <= MAX_TEXT_BYTES:
                self.text_size += size
                row["content"] = content
            else:
                self.truncated = True
        if allowed and track is not None and payload:
            if self.audio_size + len(payload) <= MAX_AUDIO_BYTES:
                target = self.audio[track]
                row["audio"] = {"file": track, "offset": len(target), "length": len(payload)}
                target.extend(payload)
                self.audio_size += len(payload)
            else:
                self.truncated = True
        self.events.append(row)

    def connection(self, provider: str, socket: object) -> str:
        key = provider, id(socket)
        if key not in self.connections:
            self.connections[key] = socket, f"{provider}-{len(self.connections) + 1}"
        return self.connections[key][1]

    def synthesis_id(self) -> int:
        self.next_utterance += 1
        return self.next_utterance

    def checkpoint(self, label: str, **metadata) -> None:
        """Persist only progress metadata. Consent-gated content stays in memory."""
        self.event(label, **metadata)
        if self.journal is not None:
            row = {"event": label, "ms": round((perf_counter_ns() - self.epoch) / 1e6, 3), **metadata}
            with self.journal.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, allow_nan=False) + "\n")

    def provider_failed(self, provider: str, stage: str, error: BaseException, **metadata) -> None:
        fields = {"provider": provider, "stage": stage, **provider_error(error), **metadata}
        self.provider_failures.append(fields)
        self.checkpoint("provider.failure", **fields)

    def write(self, directory: Path) -> None:
        self.can_store_content()
        self.checkpoint("audit.finish", truncated=self.truncated, content_revoked=self.revoked,
                        call_id=self.call.id if self.call else None)
        with (directory / "trace.jsonl").open("x", encoding="utf-8") as handle:
            for row in self.events:
                handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        if self.audio:
            audio_dir = directory / "raw"
            audio_dir.mkdir()
            for name, payload in self.audio.items():
                (audio_dir / name).write_bytes(payload)


class AuditPeer(LabPeer):
    audit: Trace | None = None
    first_fixture_ms: float | None = None
    media_sequence = 0

    async def event(self, data):
        if data.get("event") == "media":
            self.media_sequence += 1
            data["sequenceNumber"] = self.media_sequence
            data["media"]["chunk"] = self.media_sequence
        await super().event(data)

    def log(self, event, **detail):
        row = super().log(event, **detail)
        if self.audit:
            checkpoint_events = {"fixture_start", "fixture_delivery", "fixture_not_sent", "gemini_duplicate_attempt_blocked"}
            log = self.audit.checkpoint if event in checkpoint_events else self.audit.event
            log("simulator." + event, simulator_ms=row["ms"], **detail)
        return row

    async def send(self, message):
        await super().send(message)
        if not self.audit or message.get("type") != "websocket.send":
            return
        packet = json.loads(message["text"])
        if packet["event"] == "playAudio":
            attempt = MEDIA_WRITE.get()
            self.audit.event("output.wire", track="transmitted.ulaw", codec="g711_mulaw", sample_rate=8000,
                             payload=base64.b64decode(packet["media"]["payload"]),
                             generation=attempt.generation if attempt else None,
                             turn_id=attempt.turn_id if attempt else None)
        elif packet["event"] in {"clearAudio", "checkpoint"}:
            self.audit.event("output." + packet["event"], checkpoint=packet.get("name"),
                             generation=self.last_generation)


def generation_content(contents, instruction):
    messages = [{"role": item.role, "parts": [{"text": part.text} for part in item.parts or () if part.text is not None]}
                for item in contents]
    return {"system_instruction": instruction, "messages": messages}


def generated_event(chunk) -> tuple[dict, dict]:
    candidates = [
        {"index": item.index, "finish_reason": str(item.finish_reason) if item.finish_reason else None,
         "parts": [part.text for part in item.content.parts or () if part.text is not None and not part.thought]}
        for item in chunk.candidates or () if item.content
    ]
    counts = chunk.usage_metadata
    return ({"served_model": chunk.model_version, "finish_reasons": [str(item.finish_reason)
             for item in chunk.candidates or () if item.finish_reason], "usage": {
                 "input": counts.prompt_token_count or 0, "output": counts.candidates_token_count or 0,
                 "thinking": counts.thoughts_token_count or 0,
             } if counts else None}, {"candidates": candidates})


class TracedFluxSocket:
    def __init__(self, socket, trace: Trace):
        self.socket = socket
        self.trace = trace
        self.label = trace.connection("flux", socket)
        self.request = None

    @property
    def state(self):
        return self.socket.state

    async def send(self, data):
        packet = json.loads(data)
        if packet.get("type") == "Speak":
            self.request = SYNTHESIS.get() or {"synthesis_id": self.trace.synthesis_id(), "source": "standalone"}
        await self.socket.send(data)
        self.trace.event("tts.wire_send", connection=self.label, message_type=packet.get("type"),
                         content=packet, **(self.request or {}))

    async def recv(self):
        value = await self.socket.recv()
        details = self.request or {}
        if isinstance(value, bytes):
            self.trace.event("tts.raw_pcm", connection=self.label, track="flux-provider.pcm16", payload=value,
                             encoding="pcm16", sample_rate=8000, **details)
        else:
            try:
                packet = json.loads(value)
            except (TypeError, ValueError):
                packet = {}
            if not isinstance(packet, dict):
                packet = {}
            self.trace.event("tts.event", connection=self.label, message_type=packet.get("type"),
                             content={key: value for key, value in packet.items() if key in {
                                 "type", "sequence_id", "audio_duration_ms", "speech_id", "text", "code",
                                 "text_spoken", "text_remaining", "audio_played_ms",
                             }}, **details)
        return value

    async def close(self):
        try:
            return await self.socket.close()
        finally:
            self.trace.event("tts.socket_close", connection=self.label, **(self.request or {}))


@contextmanager
def flux_wire(trace: Trace):
    connect = deepgram_speech.connect

    async def traced_connect(url, *args, **kwargs):
        parsed = urlsplit(url)
        query = parse_qs(parsed.query)
        trace.event("tts.socket_connect", host=parsed.hostname, path=parsed.path, model=query.get("model"))
        try:
            connection = await connect(url, *args, **kwargs)
        except Exception as exc:
            synthesis = SYNTHESIS.get() or {}
            trace.provider_failed("deepgram_tts", "websocket_open", exc,
                                  turn_id=synthesis.get("turn_id"), synthesis_id=synthesis.get("synthesis_id"))
            raise
        socket = TracedFluxSocket(connection, trace)
        trace.event("tts.socket_open", connection=socket.label)
        return socket

    with patch.object(deepgram_speech, "connect", traced_connect):
        yield


@contextmanager
def capture(trace: Trace, evidence, *, use_provider_meter: bool, interview_opening: bool = False):
    """Attach trusted taps around the authentic production route for one simulated call."""
    trace.bind(evidence.call)
    evidence.peer.audit = trace
    serializer = pipeline.TrackedPlivoSerializer
    stt = pipeline.ConversationDeepgramSTT
    tts = pipeline.DeepgramFluxTTSService
    deserialize, release = serializer.deserialize, serializer.release_inbound
    stt_input, stt_callback, stt_frame = AsyncV1SocketClient.send_media, stt._on_message, stt.push_frame
    context_frame, model_frame = pipeline.TurnInput.push_frame, pipeline.ModelMonitor.push_frame
    transmit, tts_job, speak, withdraw = PlivoWrites.interrupt, tts.run_tts, pipeline.InputMonitor.speak, pipeline.InputMonitor.stop_saving
    generate = AsyncModels.generate_content_stream
    model_stream = pipeline.ConversationGemini._stream_response
    listen, synthesize = AsyncV1Client.connect, deepgram_speech.FluxSpeech.stream
    start_recording = pipeline.ConsentAudioBuffer.start_recording
    introduction = pipeline.identity_prefix(evidence.call.request, interview=True) if interview_opening else None
    stt_attempted = False

    @asynccontextmanager
    async def stt_connect(self, *args, **kwargs):
        nonlocal stt_attempted
        if stt_attempted and use_provider_meter:
            trace.checkpoint("provider.retry_blocked", provider="deepgram_stt")
            raise RuntimeError("The benchmark allows one Deepgram STT connection per session.")
        stt_attempted = True
        opened = False
        trace.checkpoint("provider.attempt", provider="deepgram_stt", stage="startup")
        try:
            async with listen(self, *args, **kwargs) as connection:
                opened = True
                trace.checkpoint("provider.connected", provider="deepgram_stt")
                yield connection
        except Exception as exc:
            trace.provider_failed("deepgram_stt", "stream" if opened else "startup", exc)
            raise

    async def flux_speech(self, model, text):
        synthesis = SYNTHESIS.get() or {}
        metadata = {key: synthesis[key] for key in ("turn_id", "synthesis_id") if key in synthesis}
        failures_before = len(trace.provider_failures)
        trace.checkpoint("provider.attempt", provider="deepgram_tts", stage="synthesis", characters=len(text), **metadata)
        try:
            async with aclosing(synthesize(self, model, text)) as stream:
                async for packet in stream:
                    yield packet
        except Exception as exc:
            if not any(item["provider"] == "deepgram_tts" and item.get("synthesis_id") == metadata.get("synthesis_id")
                       for item in trace.provider_failures[failures_before:]):
                trace.provider_failed("deepgram_tts", "synthesis", exc, **metadata)
            raise

    async def incoming(self, value):
        try:
            wire = json.loads(value) if isinstance(value, str) and len(value) <= 16384 else {}
        except (ValueError, TypeError):
            wire = {}
        if interview_opening and isinstance(wire, dict) and wire.get("event") == "playedStream":
            # Read the source before the serializer removes acknowledged checkpoints.
            name = wire.get("name")
            source = self.pending.get(name, {}).get("_fixed_source") if isinstance(name, str) else None
            if source:
                trace.event("sana.playback_ack_received", source=source, checkpoint=name)
        frame = await deserialize(self, value)
        if not isinstance(wire, dict):
            return frame
        event = wire.get("event")
        if event == "media":
            media = wire.get("media")
            payload = None
            if isinstance(media, dict) and isinstance(media.get("payload"), str):
                try:
                    payload = base64.b64decode(media["payload"], validate=True)
                except ValueError:
                    pass
            trace.event("input.wire", track="inbound.ulaw", payload=payload, frame_id=getattr(frame, "id", None),
                        codec="g711_mulaw", sample_rate=8000, media_sequence=wire.get("sequenceNumber"), accepted=bool(frame))
            if isinstance(frame, InputAudioRawFrame):
                trace.event("input.decoded", track="inbound-decoded.pcm16", payload=frame.audio, frame_id=frame.id,
                            media_sequence=wire.get("sequenceNumber"), sample_rate=frame.sample_rate)
        elif event in {"playedStream", "clearedAudio", "stop"}:
            trace.event("output.provider_ack", message_type=event, checkpoint=wire.get("name"),
                        media_sequence=wire.get("sequenceNumber"))
        return frame

    def release_slot(self, frame):
        has_slot = frame.metadata.get("media_slot")
        release(self, frame)
        if has_slot:
            trace.event("input.queue_release", frame_id=frame.id,
                        age_ms=(perf_counter_ns() - frame.metadata["inbound_received_ns"]) / 1e6)

    async def send_stt(self, data):
        await stt_input(self, data)
        trace.event("stt.audio_sent", connection=trace.connection("stt", self), track="stt.pcm16", payload=data)

    async def stt_message(self, message):
        if getattr(message, "type", None) in {"Results", "UtteranceEnd", "SpeechStarted"}:
            channel = getattr(message, "channel", None)
            alternatives = [item.model_dump(mode="json", exclude_none=True) for item in channel.alternatives or ()
                            ] if channel else []
            trace.event("stt.raw", connection=trace.connection("stt", self._connection) if self._connection else None,
                        start=getattr(message, "start", None), duration=getattr(message, "duration", None),
                        final=getattr(message, "is_final", None), speech_final=getattr(message, "speech_final", None),
                        message_type=message.type, content={"alternatives": alternatives})
        return await stt_callback(self, message)

    async def push_stt(self, frame, *args, **kwargs):
        if isinstance(frame, (InterimTranscriptionFrame, TranscriptionFrame)):
            trace.event("stt.processor_frame", frame_id=frame.id, frame_type=type(frame).__name__,
                        content={"text": frame.text}, finalized=getattr(frame, "finalized", False))
        return await stt_frame(self, frame, *args, **kwargs)

    async def push_context(self, frame, *args, **kwargs):
        if isinstance(frame, LLMContextFrame):
            context = frame.context.get_messages()
            trace.event("turn.commit", turn_id=frame.metadata.get("turn_id"), frame_id=frame.id,
                        generation=self.writer.generation if self.writer else None,
                        content={"messages": [{"role": row.get("role"), "text": row.get("content")} for row in context]})
        return await context_frame(self, frame, *args, **kwargs)

    async def push_model(self, frame, *args, **kwargs):
        if isinstance(frame, LLMTextFrame):
            trace.event("text.adapter_in", turn_id=frame.metadata.get("turn_id"), frame_id=frame.id,
                        content={"delta": frame.text})
        return await model_frame(self, frame, *args, **kwargs)

    async def gemini(self, *, model, contents, config, **kwargs):
        turn_id = pipeline.TURN_ID.get()
        turn = evidence.call.performance.turns.get(turn_id)
        attempt = 2 if turn and "gemini_retry_started" in turn.marks else 1
        if use_provider_meter:
            config.http_options = (config.http_options or HttpOptions()).model_copy(
                update={"retry_options": HttpRetryOptions(attempts=1)},
            )
        trace.checkpoint("provider.attempt", provider="gemini", stage="generation", turn_id=turn_id, attempt=attempt)
        trace.event("gemini.request", turn_id=turn_id, model=model, temperature=config.temperature,
                    max_output_tokens=config.max_output_tokens,
                    thinking=config.thinking_config.model_dump(mode="json", exclude_none=True) if config.thinking_config else None,
                    content=generation_content(contents, config.system_instruction))
        try:
            raw = await generate(self, model=model, contents=contents, config=config, **kwargs)
        except Exception as exc:
            trace.provider_failed("gemini", "request", exc, turn_id=turn_id, attempt=attempt)
            raise

        async def chunks():
            complete = False
            try:
                async with aclosing(raw) as stream:
                    async for index, chunk in enumerate_async(stream):
                        fields, content = generated_event(chunk)
                        trace.event("gemini.delta", turn_id=turn_id, chunk_index=index, content=content, **fields)
                        yield chunk
                complete = True
            except Exception as exc:
                trace.provider_failed("gemini", "stream", exc, turn_id=turn_id, attempt=attempt)
                raise
            finally:
                trace.checkpoint("gemini.stream_end", turn_id=turn_id, consumed_to_end=complete)
        return chunks()

    async def stream_gemini(self, context):
        if use_provider_meter:
            self.first_token_retry_enabled = evidence.allow_first_token_retry
        try:
            async with aclosing(model_stream(self, context)) as stream:
                async for chunk in stream:
                    yield chunk
        except TimeoutError as exc:
            turn_id = pipeline.TURN_ID.get()
            turn = self.call.performance.turns.get(turn_id)
            attempt = 2 if turn and "gemini_retry_started" in turn.marks else 1
            if not any(item["provider"] == "gemini" and item.get("turn_id") == turn_id and item.get("attempt") == attempt
                       for item in trace.provider_failures):
                stage = "stream" if turn and "gemini_first_token" in turn.marks else "first_token"
                trace.provider_failed("gemini", stage, exc, turn_id=turn_id, attempt=attempt)
            raise

    async def tts_call(self, text, context_id):
        turn = self.spoken_turns.get(context_id)
        request = {"synthesis_id": trace.synthesis_id(), "context_id": context_id,
                   "generation": self.context_generations.get(context_id),
                   "turn_id": turn.id if turn else None,
                   "source": "gemini" if turn else SOURCE.get()}
        if introduction:
            request["introduces_self"] = bool(introduction.match(text.strip()))
            if request["source"] == "sana_identity":
                request["uses_verified_candidate_name"] = pipeline.has_topic(evidence.call.interview.application.candidate_name, text)
        token = SYNTHESIS.set(request)
        trace.event("text.tts_aggregated", content={"text": text}, **request)
        completed = False
        try:
            async with aclosing(tts_job(self, text, context_id)) as stream:
                async for frame in stream:
                    trace.event("tts.admitted_pcm", track="tts-accepted.pcm16", payload=frame.audio, frame_id=frame.id, **request)
                    yield frame
            completed = True
        finally:
            trace.event("tts.adapter_end", consumed_to_end=completed, **request)
            SYNTHESIS.reset(token)

    async def fixed_speak(self, frame):
        # A frame attribute travels across the queue even though task contexts do not.
        trace.event("opening.fixed_speak_queued", source=getattr(frame, "text_type", None) or "control",
                    frame_id=frame.id, content={"text": frame.text})
        return await speak(self, frame)

    tts_frame_processing = tts.process_frame

    async def process_tts_frame(self, frame, direction):
        if not isinstance(frame, pipeline.TTSSpeakFrame):
            return await tts_frame_processing(self, frame, direction)
        token = SOURCE.set(frame.text_type or "control")
        try:
            return await tts_frame_processing(self, frame, direction)
        finally:
            SOURCE.reset(token)

    def interrupt(self):
        prior_generation = self.generation
        accepted = transmit(self)
        trace.event("output.interruption_attempt", generation=prior_generation, accepted=accepted,
                    new_generation=self.generation)
        return accepted

    async def stop_saving(self):
        trace.revoke()
        return await withdraw(self)

    async def start_opening_recording(self):
        call = evidence.call
        trace.event("sana.recording_started", consent=call.consent, notice_played=call.consent_prompt_played,
                    retained_audio_chunks=len(call.audio), retained_transcript_entries=len(call.transcript))
        return await start_recording(self)

    with (flux_wire(trace), patch.object(AsyncV1Client, "connect", stt_connect),
          patch.object(deepgram_speech.FluxSpeech, "stream", flux_speech), patch.object(serializer, "deserialize", incoming),
          patch.object(serializer, "release_inbound", release_slot), patch.object(AsyncV1SocketClient, "send_media", send_stt),
          patch.object(stt, "_on_message", stt_message), patch.object(stt, "push_frame", push_stt),
          patch.object(pipeline.TurnInput, "push_frame", push_context), patch.object(pipeline.ModelMonitor, "push_frame", push_model),
          patch.object(AsyncModels, "generate_content_stream", gemini),
          patch.object(pipeline.ConversationGemini, "_stream_response", stream_gemini), patch.object(tts, "run_tts", tts_call),
          patch.object(tts, "process_frame", process_tts_frame), patch.object(pipeline.InputMonitor, "speak", fixed_speak),
          patch.object(pipeline.InputMonitor, "stop_saving", stop_saving), patch.object(PlivoWrites, "interrupt", interrupt)):
        with (observe(evidence) if use_provider_meter else nullcontext(),
              patch.object(pipeline.ConsentAudioBuffer, "start_recording", start_opening_recording)
              if interview_opening else nullcontext()):
            yield


async def enumerate_async(stream):
    index = 0
    async for value in stream:
        yield index, value
        index += 1
