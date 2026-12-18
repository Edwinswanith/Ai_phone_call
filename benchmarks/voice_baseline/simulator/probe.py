"""Pass-through instrumentation for the real services in the isolated benchmark."""

from __future__ import annotations

from contextlib import aclosing, contextmanager
from dataclasses import dataclass, field
from unittest.mock import patch

from google.genai.models import AsyncModels
from pipecat.frames.frames import InterimTranscriptionFrame, TranscriptionFrame
from pipecat.processors.frame_processor import FrameDirection

from app.voice import pipeline
from app.voice.deepgram_speech import FluxSpeech
from app.voice.history import caller_text_from_parts

from .fixtures import RATE
from .planning import LimitReached, Meter


@dataclass
class Evidence:
    call: object
    peer: object
    meter: Meter
    requests: dict = field(default_factory=dict)
    synthesized_chars: int = 0
    stt_samples: int = 0
    stt_origin_ms: float | None = None
    stt_events: list[dict] = field(default_factory=list)
    stop_reason: str | None = None
    allow_first_token_retry: bool = False
    prior_requests: list[dict] = field(default_factory=list)

    def all_requests(self) -> tuple[dict, ...]:
        return (*self.prior_requests, *self.requests.values())

    def limit(self, error: LimitReached) -> None:
        self.stop_reason = str(error)
        self.peer.log("budget_or_execution_limit")
        self.call.end("benchmark_limit", self.stop_reason)


@contextmanager
def observe(evidence: Evidence):
    """Observe real requests without replacing a provider or changing request content."""
    generate = AsyncModels.generate_content_stream
    synthesize = FluxSpeech.stream
    listen = pipeline.ConversationDeepgramSTT.run_stt
    push = pipeline.ConversationDeepgramSTT.push_frame

    async def measured_generate(client, *, model, contents, config, **kwargs):
        turn = pipeline.TURN_ID.get()
        previous = evidence.requests.get(turn)
        state = evidence.call.performance.turns.get(turn)
        expected_retry = (evidence.allow_first_token_retry and state and state.outcome == "active"
                          and "gemini_retry_started" in state.marks and "gemini_first_token" not in state.marks)
        if previous is not None and not (expected_retry and previous["attempt"] == 1):
            evidence.peer.log("gemini_duplicate_attempt_blocked", turn=turn)
            raise RuntimeError("The benchmark allows one Gemini request per caller turn.")
        messages = [{"role": row.role, "text": "".join(part.text or "" for part in row.parts or ())}
                    for row in contents]
        instruction = config.system_instruction
        if not isinstance(instruction, str):
            raise ValueError("Unexpected non-text system instruction in this voice benchmark")
        rendered = instruction + "\n".join(row["text"] for row in messages)
        byte_bound = len(rendered.encode("utf-8")) + 256 + 24 * len(messages)
        try:
            evidence.meter.gemini(byte_bound)
        except LimitReached as exc:
            evidence.limit(exc)
            raise
        saved = {"turn": turn, "attempt": 2 if previous is not None else 1,
                 "requested_model": model, "returned_model": None, "usage": {},
                 "input_byte_proxy": byte_bound, "finished": False, "text": ""}
        if previous is not None:
            evidence.prior_requests.append(previous)
        evidence.requests[turn] = saved
        if evidence.call.can_retain_transcript:
            saved.update(system_instruction=instruction, messages=messages)
            if latest := next((row["text"] for row in reversed(messages) if row["role"] == "user"), None):
                saved["latest_caller_text"] = caller_text_from_parts([latest])
        evidence.peer.log("gemini_request", turn=turn)
        stream = await generate(client, model=model, contents=contents, config=config, **kwargs)

        async def chunks():
            async with aclosing(stream):
                async for chunk in stream:
                    if chunk.model_version:
                        saved["returned_model"] = chunk.model_version
                    if usage := chunk.usage_metadata:
                        saved["usage"] = {"input": usage.prompt_token_count or 0,
                                          "output": (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0)}
                    if evidence.call.can_retain_transcript:
                        saved["text"] += "".join(
                            part.text or "" for candidate in chunk.candidates or () if candidate.content
                            for part in candidate.content.parts or () if not part.thought
                        )
                    yield chunk
            saved["finished"] = True

        return chunks()

    async def measured_speech(service, model, text):
        try:
            evidence.meter.charge(tts_character=len(text))
        except LimitReached as exc:
            evidence.limit(exc)
            raise
        evidence.synthesized_chars += len(text)
        async with aclosing(synthesize(service, model, text)) as stream:
            async for audio in stream:
                yield audio

    async def measured_listen(service, audio):
        if service.streaming_connected:
            if evidence.stt_origin_ms is None:
                evidence.stt_origin_ms = evidence.peer.ms()
            evidence.stt_samples += len(audio) // 2
        async with aclosing(listen(service, audio)) as stream:
            async for frame in stream:
                yield frame

    async def measured_transcript(service, frame, direction=FrameDirection.DOWNSTREAM):
        if isinstance(frame, (InterimTranscriptionFrame, TranscriptionFrame)):
            result = frame.result
            alternatives = getattr(getattr(result, "channel", None), "alternatives", None) or ()
            words = alternatives[0].words if alternatives else None
            speech_offset = words[0].start if words else getattr(result, "start", None)
            item = evidence.peer.log("stt_interim" if isinstance(frame, InterimTranscriptionFrame) else "stt_segment",
                                     endpoint=bool(getattr(result, "speech_final", False)))
            if evidence.call.can_retain_transcript:
                evidence.stt_events.append({**item, "text": frame.text, "language": str(frame.language or ""),
                                            "provider_audio_start_ms": None if speech_offset is None
                                            or evidence.stt_origin_ms is None else evidence.stt_origin_ms + speech_offset * 1000})
        await push(service, frame, direction)

    with (patch.object(AsyncModels, "generate_content_stream", measured_generate),
          patch.object(FluxSpeech, "stream", measured_speech),
          patch.object(pipeline.ConversationDeepgramSTT, "run_stt", measured_listen),
          patch.object(pipeline.ConversationDeepgramSTT, "push_frame", measured_transcript)):
        yield
