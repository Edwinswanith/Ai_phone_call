"""Self-hosted Pipecat worker for a single signed Plivo media stream."""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import re
import sqlite3
import time
from collections import OrderedDict, deque
from collections.abc import Awaitable, Callable
from contextlib import aclosing, suppress
from contextvars import ContextVar
from dataclasses import dataclass
from hashlib import sha256
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from anyio import CancelScope
from deepgram.listen.v1.types import ListenV1Results
from fastapi import WebSocket
from google.api_core.exceptions import DeadlineExceeded
from loguru import logger as pipecat_logger
from pipecat.audio import g711
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams, VADState
from pipecat.audio.turn.smart_turn.base_smart_turn import SmartTurnParams
from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from pipecat.frames.frames import (
    AggregatedTextFrame,
    ErrorFrame,
    Frame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    MetricsFrame,
    OutputAudioRawFrame,
    STTMetadataFrame,
    TranscriptionFrame,
    TranscriptionFinalizedFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
    UserStartedSpeakingFrame,
    UserSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.metrics.metrics import LLMUsageMetricsData, TTFBMetricsData, TTSUsageMetricsData
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMUserAggregator, LLMUserAggregatorParams
from pipecat.processors.audio.audio_buffer_processor import AudioBufferProcessor
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.serializers.plivo import PlivoFrameSerializer
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.google.llm import GoogleLLMService, GoogleThinkingConfig
from pipecat.services.tts_service import TTSService
from pipecat.transcriptions.language import Language
from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams
from pipecat.turns.user_start.base_user_turn_start_strategy import BaseUserTurnStartStrategy
from pipecat.turns.user_stop import TurnAnalyzerUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.utils.errors import ErrorCategory, classify_http_status_code, extract_http_status_code
from pipecat.utils.text.transforms import strip_markdown
from pipecat.workers.runner import WorkerRunner

from app.config import TELEPHONY_SAMPLE_RATE as RATE, Settings
from app.voice.controls import caller_action
from app.voice.deepgram_speech import DeepgramSpeechError, FluxSpeech, render_speech, synthesis_model
from app.voice.diagnostics import record_failure
from app.voice.history import latest_caller_message, prepare_caller_turn, remember_playback
from app.voice.interview_reply import InterviewReply
from app.voice.opening_intents import opening_controls, opening_sentences
from app.voice.opening_guard import OpeningGuard, identity_prefix
from app.voice.performance import VoiceTurn
from app.voice.phase_audit import AUDIT_RESPONSE_ID, VoicePhaseAudit
from app.voice.interview_recording import StereoRecording
from app.voice.playback import PLAYBACK_GENERATION, PlivoTransport, PlivoWrites
from app.voice.prompts import recovery_prompt, spoken_opening, system_instruction, verified_call_state
from app.voice.recognition import DetectedLanguage, Recognition, technical_keyterms
from app.voice.recording_consent import consent_reply, disclosure, spoken_decision, stops_recording
from app.voice.sana_vad import SanaPlaybackVAD
from app.voice.interview import (
    AVAILABILITY_QUALIFICATIONS, AvailabilityWindow, IdentityWindow, InterviewGateReply, InterviewQuestion, InterviewState,
    OPENING_FINAL_GRACE_SECONDS, OPENING_RECOVERY_PLAYBACK_SECONDS, OPENING_RECOVERY_REPLY_SECONDS, OPENING_REPLY_SECONDS,
    SANA_IDENTITY, SANA_OPENING_SOURCES, SANA_PERMISSION, SANA_QUESTION, SANA_SYSTEM_PROMPT, has_topic,
    IDENTITY_LEAD, IDENTITY_NAME_FRAGMENTS, analyze_candidate_turn, has_identity_qualification, spoken_candidate_name, interview_fact_question, interview_reference, interview_spoken_wording, normalized,
    omit_interview_asides, safe_interview_reply, MODEL_CLOSING, RECRUITING_AFFILIATION,
)
from app.voice.identity_review import review_identity
from app.voice.question_intent import clarification_reply
from app.voice.session import DEFAULT_GREETINGS, Conversation, now

if TYPE_CHECKING:
    from app.api.conversations import Conversations

pipecat_logger.disable("pipecat")
CONSENT_PROMPT = "recording_consent"
OPENING_SOURCES = {"opening", CONSENT_PROMPT, SANA_PERMISSION}
PLAYBACK_ACK_SECONDS = 4
AVAILABILITY_TAIL_SECONDS = .75
IDENTITY_EARLY_ANSWER_SECONDS = 1.5
IDENTITY_PHASE_LIMIT_SECONDS = 45
AVAILABILITY_PHASE_LIMIT_SECONDS = 60
OPENING_PROMPT_ID = "opening_prompt_id"
INTERVIEW_QUESTION_ID = "interviewer_question_id"
EXACT_QUESTION = "exact_interviewer_question"
OPENING_INTRO_ANSWER = "sana_opening_intro_answer"
SANA_CLOSING = "sana_closing"
SANA_GEMINI_RETRY_SECONDS = 3.0
SANA_STARTUP_PCM_LIMIT = RATE * 2 * 2500 // 1000  # 2.5 s of mono linear16.
SANA_STARTUP_PACKET_LIMIT = 512  # Bound metadata overhead for unusually small packets.
TURN_ID: ContextVar[int | None] = ContextVar("voice_turn_id", default=None)
STT_AUDIO: ContextVar[dict | None] = ContextVar("stt_audio", default=None)
PIPECAT_LANGUAGES = frozenset(language.value for language in Language)

FAILURE_MESSAGES = {
    ErrorCategory.AUTHENTICATION: "The service rejected its credentials. Check the configured API key.",
    ErrorCategory.AUTHORIZATION: "The service denied access. Check the key permissions and account plan.",
    ErrorCategory.INVALID_REQUEST: "The service rejected the request. Check the configured model and settings.",
    ErrorCategory.RATE_LIMIT: "The service rate limit was reached. Wait before trying again.",
    ErrorCategory.QUOTA: "The service reported a usage or billing limit. Check available credits and quota.",
    ErrorCategory.CONNECTIVITY: "The connection failed. Check whether the service is reachable.",
    ErrorCategory.SERVER: "The service reported an internal error. Check its status before retrying.",
    ErrorCategory.CONTENT_FILTERED: "The service declined to generate a response for this content.",
}


def pipeline_failure_message(frame: ErrorFrame) -> str:
    exception = frame.exception
    if isinstance(exception, DeepgramSpeechError):
        return str(exception)
    status = extract_http_status_code(exception) if exception else None
    if status is None:
        code = getattr(exception, "code", None)
        if isinstance(code, int) and 400 <= code <= 599:
            status = code
    category = frame.category
    if status and category in (None, ErrorCategory.UNKNOWN):
        category = classify_http_status_code(status)
    message = FAILURE_MESSAGES.get(category, "The conversation stopped here. Check the backend log for details.")
    if status and 400 <= status <= 599:
        return f"HTTP {status}. {message}"
    close_code = getattr(getattr(exception, "rcvd", None), "code", None)
    if isinstance(close_code, int) and 1000 <= close_code <= 4999:
        return f"WebSocket closed with code {close_code}. {message}"
    return message


class DeepgramFluxTTSService(TTSService):
    def __init__(self, settings: Settings, speech: FluxSpeech, call: Conversation | None = None):
        super().__init__(sample_rate=RATE, push_start_frame=True, push_stop_frames=True,
                         text_transforms=[("*", strip_markdown)])
        self._app_settings = settings
        self.speech = speech
        self.call = call
        self.reply_id: int | None = None
        self.spoken_turns: dict[str, VoiceTurn] = {}
        self.context_generations: dict[str, int] = {}
        self.context_voices: dict[str, str] = {}
        self.playout: PlivoWrites | None = None
        self.speak_generation = 0
        self.speak_audit_id: int | None = None
        self.speak_prompt_id: int | None = None
        self.replay_turn_id: int | None = None
        self.context_audit_ids: dict[str, int] = {}
        self.context_prompt_ids: dict[str, int] = {}
        self.context_exact_question: dict[str, InterviewQuestion] = {}
        self.backlog: AudioBacklog | None = None
        self._opening_prefix = (identity_prefix(call.request, interview=call.interview is not None)
                                if call and (settings.cascade_opening_context_enabled or call.interview) else None)
        self._opening_guard: OpeningGuard | None = None
        self._interview_reply: InterviewReply | None = None
        self.recover_turn: Callable[[str, VoiceTurn], Awaitable[None]] | None = None

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        turn = None
        if isinstance(frame, InterruptionFrame):
            self._opening_guard = None
            self._interview_reply = None
        if isinstance(frame, InterruptionFrame) and self.playout:
            for context, generation in list(self.context_generations.items()):
                if generation != self.playout.generation:
                    self.context_generations.pop(context, None)
                    self.context_voices.pop(context, None)
                    self.spoken_turns.pop(context, None)
                    self.context_audit_ids.pop(context, None)
                    self.context_prompt_ids.pop(context, None)
                    self.context_exact_question.pop(context, None)
        if self.call and isinstance(frame, (LLMFullResponseStartFrame, LLMTextFrame, LLMFullResponseEndFrame)):
            turn = self.call.performance.turns.get(frame.metadata.get("turn_id"))
            starts_reply = isinstance(frame, LLMFullResponseStartFrame)
            if (not turn or turn.outcome != "active"
                    or (self.playout and turn.generation != self.playout.generation)
                    or (not starts_reply and turn.id != self.reply_id)):
                self.call.count("stale_model_frames_discarded")
                return
            if starts_reply:
                self.reply_id = turn.id
                self._interview_reply = (InterviewReply(turn.recruitment_scope, turn.recruitment_process_reply)
                                         if self.call.interview else None)
                self._opening_guard = (
                    OpeningGuard(self._opening_prefix, keep_greeting=turn.keep_opening_greeting,
                                 interview=self.call.interview is not None)
                    if self._opening_prefix and turn.guard_repeated_opening and (
                        self.call.opening_playback == "confirmed"
                        or (self.call.interview and self.call.interview.introduction_played)
                    )
                    else None
                )
            elif self._interview_reply and isinstance(frame, LLMTextFrame):
                if not (text := self._interview_reply.feed(frame.text)):
                    return
                spoken = LLMTextFrame(text)
                spoken.append_to_context = frame.append_to_context
                spoken.metadata.update(frame.metadata)
                frame = spoken
            elif self._interview_reply and isinstance(frame, LLMFullResponseEndFrame):
                if tail := self._interview_reply.flush():
                    await super().process_frame(LLMTextFrame(tail), direction)
        previous = self.reply_id
        if isinstance(frame, TTSSpeakFrame):
            self.reply_id = None
            self.speak_generation = frame.metadata.get(PLAYBACK_GENERATION, 0)
            prompt_id = frame.metadata.get(OPENING_PROMPT_ID)
            if (self.playout and self.speak_generation != self.playout.generation) or self.retired_prompt(prompt_id):
                self.reply_id = previous
                return
            self.speak_audit_id = frame.metadata.get(AUDIT_RESPONSE_ID)
            self.speak_prompt_id = frame.metadata.get(OPENING_PROMPT_ID)
            self.replay_turn_id = frame.metadata.get(EXACT_QUESTION)
        guard = self._opening_guard
        try:
            if isinstance(frame, LLMFullResponseEndFrame) and turn and (turn.question_followup or turn.replay_question):
                # Keep the answer and the repair in the same cancellable playback context.
                if remaining := await self._text_aggregator.flush():
                    await self._handle_aggregated_text(self._aggregated_text_frame(remaining))
                if turn.question_followup:
                    followup = AggregatedTextFrame(turn.question_followup, "sentence")
                    await super()._handle_aggregated_text(followup)
                if question := turn.replay_question:
                    await self.synthesize_question(question, "sentence", self._turn_context_id, turn)
            await super().process_frame(frame, direction)
            if (isinstance(frame, LLMFullResponseEndFrame) and turn and guard and guard is self._opening_guard
                    and guard.needs_recovery and self.recover_turn):
                await self.recover_turn("opening_only", turn)
        finally:
            if isinstance(frame, TTSSpeakFrame):
                self.reply_id = previous
                self.speak_audit_id = None
                self.speak_prompt_id = None
                self.replay_turn_id = None
            elif isinstance(frame, LLMFullResponseEndFrame) and guard is self._opening_guard:
                self._opening_guard = None
                self._interview_reply = None

    async def _handle_aggregated_text(self, src_frame: AggregatedTextFrame, context_id: str | None = None):
        state = self.call.interview if self.call else None
        if state and self.replay_turn_id is not None:
            turn = self.call.performance.turns[self.replay_turn_id]
            question = turn.replay_question
            if turn.outcome == "active" and question is state.outstanding_question:
                if src_frame.text.strip():
                    await super()._handle_aggregated_text(src_frame, context_id)
                await self.synthesize_question(question, src_frame.text_type, context_id, turn)
            return
        if self._opening_guard and self.reply_id is not None and self.call:
            started = time.perf_counter_ns()
            text = self._opening_guard.apply(src_frame.text)
            self.call.count("opening_guard_segments_checked")
            self.call.diagnostics["opening_guard_processing_ns"] = self.call.diagnostics.get(
                "opening_guard_processing_ns", 0) + time.perf_counter_ns() - started
            if text != src_frame.text:
                self.call.count("opening_guard_changes")
                if not text:
                    return
                src_frame.text = src_frame.raw_text = text
        if self.call and self.call.interview and self.reply_id is not None:
            started = time.perf_counter_ns()
            reply = self.call.performance.turns.get(self.reply_id)
            if reply:
                safe = safe_interview_reply(src_frame.text, discussing_recruitment=reply.discussing_recruitment,
                                            process_reply=reply.recruitment_process_reply)
            else:
                safe = safe_interview_reply(src_frame.text)
            audit = self.call.diagnostics
            audit["sana_reply_guard_ns"] = audit.get("sana_reply_guard_ns", 0) + time.perf_counter_ns() - started
            if safe != src_frame.text:
                self.call.count("sana_recruiting_commitments_blocked")
                src_frame.text = src_frame.raw_text = safe
            if reply and not (reply.asked_to_repeat or reply.application_reply or reply.candidate_question_ids):
                interview = self.call.interview
                next_text = interview.redirect_early_invitation(
                    src_frame.text, interview.elapsed(time.monotonic(), self.call.started_monotonic),
                )
                if next_text != src_frame.text:
                    self.call.count("sana_early_invitations_redirected")
                    src_frame.text = src_frame.raw_text = next_text
                next_text = interview.avoid_repeated_question(src_frame.text)
                if next_text != src_frame.text:
                    self.call.count("sana_repeated_questions_redirected")
                    src_frame.text = src_frame.raw_text = next_text
            if reply and src_frame.text.strip():
                reply.mark("first_usable_phrase")
        if state:
            text = interview_spoken_wording(src_frame.text, organization=state.spoken_organization)
            question = None
            if reply := self.call.performance.turns.get(self.reply_id):
                if reply.response_source == "gemini" and (MODEL_CLOSING.search(text) or RECRUITING_AFFILIATION.search(text)):
                    text = " ".join(part for part in re.split(r"(?<=[.!?])\s+", text)
                                    if not (MODEL_CLOSING.search(part) or RECRUITING_AFFILIATION.search(part)))
                    self.call.count("sana_unverified_model_dialogue_blocked")
                if "?" in text:
                    if reply.spoke_question or (reply.response_source == "gemini" and reply.hold_interviewer_question):
                        text = re.sub(r"(?:^|(?<=[.!])\s+)[^.!?]*\?.*$", "", text).strip()
                    else:
                        text = text.split("?", 1)[0] + "?"
                        reply.spoke_question = True
                if text and reply.acknowledge_connection:
                    text = f"I'm here. {text}"
                    reply.acknowledge_connection = False
                prefix, phrase = self.split_question(text) if text.endswith("?") else ("", "")
                if text and reply.technical_question and (not reply.spoke_question or prefix):
                    reply.candidate_answer_spoken = True
                if (phrase and reply.response_source == "gemini" and not reply.hold_interviewer_question
                        and (not reply.candidate_question_ids or reply.candidate_answer_spoken)):
                    prepared = await self._transform_text(phrase, src_frame.text_type)
                    if prepared and state.outstanding_question is None:
                        question = state.offer_question(phrase, render_speech(prepared))
            elif src_frame.text_type == SANA_QUESTION and state.outstanding_question:
                question = state.outstanding_question
                prefix = text.removesuffix(question.text).strip()
            if question:
                if prefix:
                    await super()._handle_aggregated_text(AggregatedTextFrame(prefix, src_frame.text_type), context_id)
                await self.synthesize_question(question, src_frame.text_type, context_id, reply)
                return
            if not text:
                return
            src_frame.text = src_frame.raw_text = text
        await super()._handle_aggregated_text(src_frame, context_id)

    @staticmethod
    def split_question(text: str) -> tuple[str, str]:
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z])", text)
        return " ".join(parts[:-1]), parts[-1]

    async def synthesize_question(self, question: InterviewQuestion, text_type: str, context_id: str | None,
                                  turn: VoiceTurn | None):
        if turn:
            turn.interviewer_question_id = question.id
        if identifier := context_id or self._turn_context_id:
            self.context_exact_question[identifier] = question
        await super()._handle_aggregated_text(AggregatedTextFrame(question.text, text_type), context_id)

    async def _transform_text(self, text: str, text_type: str) -> str | None:
        question = self.context_exact_question.get(self._turn_context_id)
        if question and text == question.text:
            return question.spoken
        return await super()._transform_text(text, text_type)

    async def on_turn_context_created(self, context_id: str):
        turn_id = self.reply_id if self.reply_id is not None else self.replay_turn_id
        turn = self.call.performance.turns.get(turn_id) if self.call else None
        if turn:
            self.spoken_turns[context_id] = turn
        elif self.speak_audit_id is not None:
            self.context_audit_ids[context_id] = self.speak_audit_id
        if not turn and self.speak_prompt_id is not None:
            self.context_prompt_ids[context_id] = self.speak_prompt_id
        self.context_generations[context_id] = turn.generation if turn else self.speak_generation

    def retired_prompt(self, prompt_id: int | None) -> bool:
        return (prompt_id is not None and self.call is not None and self.call.interview is not None
                and prompt_id != self.call.interview.gate_prompt_id)

    async def push_frame(self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM):
        context_id = getattr(frame, "context_id", None)
        turn = self.spoken_turns.get(context_id)
        if isinstance(frame, (TTSStartedFrame, TTSAudioRawFrame, TTSTextFrame, TTSStoppedFrame)):
            generation = self.context_generations.get(context_id)
            audit_id = self.context_audit_ids.get(context_id)
            prompt_id = self.context_prompt_ids.get(context_id)
            if isinstance(frame, TTSStoppedFrame):
                self.spoken_turns.pop(context_id, None)
                self.context_generations.pop(context_id, None)
                self.context_voices.pop(context_id, None)
                self.context_audit_ids.pop(context_id, None)
                self.context_prompt_ids.pop(context_id, None)
                self.context_exact_question.pop(context_id, None)
            if (self.playout and generation != self.playout.generation) or (turn and turn.outcome != "active"):
                return
            if generation is not None:
                frame.metadata[PLAYBACK_GENERATION] = generation
            if turn:
                frame.metadata["turn_id"] = turn.id
            if audit_id is not None:
                frame.metadata[AUDIT_RESPONSE_ID] = audit_id
            if prompt_id is not None:
                frame.metadata[OPENING_PROMPT_ID] = prompt_id
        await super().push_frame(frame, direction)

    async def run_tts(self, text: str, context_id: str):
        prompt_id = self.context_prompt_ids.get(context_id)
        if self.retired_prompt(prompt_id):
            return
        interview = self.call and self.call.interview
        exact = self.context_exact_question.get(context_id)
        spoken = text if exact and text == exact.spoken else render_speech(text)
        if interview:
            spoken = omit_interview_asides(spoken)
            if not spoken:
                return
        selected = ((self.call.voice_options.get("voice") or self._app_settings.sana_tts_english_model) if interview
                    else synthesis_model(self._app_settings, text))
        if selected == self._app_settings.deepgram_tts_tamil_model:
            self.context_voices[context_id] = selected
        model = self.context_voices.setdefault(context_id, selected)
        turn = self.spoken_turns.get(context_id)
        generation = self.context_generations.get(context_id, 0)
        if turn:
            turn.mark("first_phrase")
            turn.mark("tts_started")
        await self.start_ttfb_metrics()
        first_audio = True
        if self.call:
            self.call.trace_personal("tts_input", turn=turn.id if turn else None, generation=generation,
                                     model=model, text=spoken[:4000])
        observer = self.call.performance.phase_audit if self.call else None
        audit_id = self.context_audit_ids.get(context_id)
        if observer:
            observer.response(audit_id, "tts_request_started")
        try:
            async with aclosing(self.speech.stream(model, spoken)) as chunks:
                async for audio in chunks:
                    if (self.playout and generation != self.playout.generation
                            or turn and turn.outcome != "active" or self.retired_prompt(prompt_id)):
                        return
                    if first_audio:
                        first_audio = False
                        if turn:
                            turn.mark("tts_first_audio")
                        if observer:
                            observer.response(audit_id, "first_synthesized_audio")
                        await self.stop_ttfb_metrics()
                        await self.start_tts_usage_metrics(text)
                    for start in range(0, len(audio), 3200):
                        chunk = audio[start:start + 3200]
                        if self.backlog and not await self.backlog.reserve(len(chunk), turn, generation):
                            return
                        yield TTSAudioRawFrame(chunk, RATE, 1, context_id=context_id)
        except DeepgramSpeechError as exc:
            frame = ErrorFrame(error=str(exc), exception=exc)
            if turn:
                frame.metadata["turn_id"] = turn.id
            await self.push_error_frame(frame)
        finally:
            await self.stop_ttfb_metrics()


@dataclass(frozen=True)
class GateAudioSpan:
    start_sample: int
    end_sample: int
    received_at: float
    prompt_id: int | None
    question_heard: bool
    echo: bool
    availability_tail: bool = False
    before_starter: bool = False
    identity_tail: bool = False
    generation: int | None = None


class ConversationDeepgramSTT(DeepgramSTTService):
    def __init__(self, call: Conversation, *, measure_audio: bool = False, **kwargs):
        super().__init__(**kwargs)
        self._call = call
        self._measure_audio = measure_audio
        self._timed_connection = None
        self._audio_seconds = 0.0
        self._pre_disclosure_end = 0.0
        self._preconsent_end = 0.0
        self._sana_pre_prompt_end = 0.0
        self._forwarded_samples = 0
        self._gate_audio: deque[GateAudioSpan] = deque(maxlen=3072)
        self._final_segments: OrderedDict[tuple[float, float, str], tuple[bool, bool]] = OrderedDict()

    @property
    def streaming_connected(self) -> bool:
        return self._connection is not None

    async def finalize_now(self) -> bool:
        """Ask Deepgram to finish the words it is holding. The opening gate has no VAD to trigger this."""
        from deepgram.listen.v1.types import ListenV1Finalize

        if not self._connection:
            return False
        self.request_finalize()
        await self._connection.send_finalize(ListenV1Finalize(type="Finalize"))
        self._call.count("stt_gate_finalize_requests")
        return True

    def gate_position(self, start: float, end: float) -> dict:
        """Resolve Deepgram sample positions against actual forwarded media, not wall-clock offsets."""
        state = self._call.interview
        if not state:
            return {}
        if not self._gate_audio:
            if not state.opening_gate:
                return {}
            return {"sana_gate_prompt": state.gate_prompt_id,
                    "sana_gate_discard": "before_prompt" if state.gate_played_at is None else None}
        first = round(start * RATE)
        last = max(first, round(end * RATE) - 1)
        start_span = end_span = None
        for span in reversed(self._gate_audio):
            if end_span is None and span.start_sample <= last < span.end_sample:
                end_span = span
            if span.start_sample <= first < span.end_sample:
                start_span = span
                break
        if not start_span or not end_span:
            return {"sana_gate_discard": "unmapped_audio"} if state.opening_gate else {}
        if start_span.before_starter or end_span.before_starter:
            return {"sana_gate_discard": "before_starter"}
        if start_span.prompt_id is None and end_span.prompt_id is None:
            return {"sana_gate_discard": "previous_gate"} if state.opening_gate else {}
        evidence = {"sana_gate_prompt": start_span.prompt_id, "sana_audio_received_at": start_span.received_at}
        if start_span.generation is not None or end_span.generation is not None:
            evidence["sana_gate_generation"] = (start_span.generation, end_span.generation)
        if start_span.prompt_id != end_span.prompt_id or start_span.prompt_id != state.gate_prompt_id:
            evidence["sana_gate_discard"] = "previous_gate"
        elif start_span.echo or end_span.echo:
            evidence["sana_gate_discard"] = "playback_echo"
        elif not start_span.question_heard:
            identity = state.identity_window if state.phase == "identity" else None
            clean = not any(span.echo for span in self._gate_audio if span.start_sample <= last and span.end_sample > first)
            if (identity and clean and start_span.identity_tail and (end_span.identity_tail or end_span.question_heard)
                    and (identity.tail_confirmed or (state.gate_played_at is None and identity.checkpoint))):
                evidence["sana_identity_tail"] = True
            elif (state.phase == "availability" and clean and start_span.availability_tail
                    and (end_span.availability_tail or end_span.question_heard)
                    and (state.availability_tail_confirmed or (state.gate_played_at is None and state.availability_checkpoint))):
                evidence["sana_availability_tail"] = True
            elif identity and clean and identity.tail_confirmed and identity.checkpoint and all(
                span.question_heard or span.identity_tail
                or (span.generation == identity.checkpoint[1]
                    and 0 <= identity.checkpoint[0] - span.received_at <= IDENTITY_EARLY_ANSWER_SECONDS)
                for span in (start_span, end_span)
            ):
                # The candidate answered while their name was still being spoken. push_frame requires an explicit yes.
                evidence["sana_identity_early"] = True
            else:
                evidence["sana_gate_discard"] = "before_prompt"
        return evidence

    async def _on_message(self, message):
        if getattr(message, "type", None) == "SpeechStarted":
            self._call.audit_speech("provider_speech_start")
        if getattr(message, "type", None) == "UtteranceEnd":
            self._call.count("stt_utterance_end_events")
            state = self._call.interview
            word_end = getattr(message, "last_word_end", -1)
            if state and state.opening_gate and word_end > 0:
                endpoint = TranscriptionFinalizedFrame()
                endpoint.metadata["sana_gate_word_end"] = word_end
                position = max(0, word_end - 1 / RATE)
                endpoint.metadata.update(self.gate_position(position, word_end))
                if not self._gate_audio and word_end <= self._sana_pre_prompt_end:
                    endpoint.metadata["sana_gate_discard"] = "before_prompt"
                await super().push_frame(endpoint)
            elif state and state.opening_gate:
                self._call.trace_opening("endpoint_discarded", reason="before_prompt", stt_end_ms=round(word_end * 1000))
        if isinstance(message, ListenV1Results) and message.channel and message.channel.alternatives:
            first, *other = message.channel.alternatives
            if self._call.speech_audit is not None:
                self._call.audit_speech(
                    "provider_final" if message.is_final else "provider_interim",
                    text=first.transcript[:2000], endpoint=bool(message.speech_final),
                    audio_end_ms=round((message.start + message.duration) * 1000),
                    words=[{"word": word.word, "confidence": word.confidence,
                            "start_ms": round(word.start * 1000), "end_ms": round(word.end * 1000)}
                           for word in (first.words or [])[:80]],
                )
            state = self._call.interview
            if (state and state.opening_gate and (state.gate_played_at is not None
                    or (state.phase == "identity" and (state.gate_question_heard
                        or (state.identity_window and state.identity_window.checkpoint))))
                    and message.is_final and message.speech_final and not first.transcript.strip()
                    and message.start + message.duration > 0):
                endpoint = TranscriptionFinalizedFrame()
                end = message.start + message.duration
                endpoint.metadata.update(self.gate_position(max(0, end - 1 / RATE), end), sana_gate_empty_end=end)
                await super().push_frame(endpoint)
            languages = first.languages or []
            if languages and languages[0] not in PIPECAT_LANGUAGES:
                # Preserve the text and word-level data if the SDK adds a tag Pipecat has no enum for.
                first = first.model_copy(update={"languages": [language for language in languages if language in PIPECAT_LANGUAGES]})
                channel = message.channel.model_copy(update={"alternatives": [first, *other]})
                message = message.model_copy(update={"channel": channel})
        await super()._on_message(message)

    async def process_audio_frame(self, frame: InputAudioRawFrame, direction: FrameDirection):
        token = STT_AUDIO.set(frame.metadata)
        try:
            await super().process_audio_frame(frame, direction)
        finally:
            STT_AUDIO.reset(token)

    async def run_stt(self, audio: bytes):
        if self._measure_audio:
            self._call.inbound_levels.observe(audio)
        connection = self._connection
        media = STT_AUDIO.get() or {}
        if connection is not self._timed_connection:
            self._timed_connection = connection
            self._audio_seconds = self._pre_disclosure_end = self._preconsent_end = 0.0
            self._sana_pre_prompt_end = 0.0
            self._forwarded_samples = 0
            self._gate_audio.clear()
            self._final_segments.clear()
        if connection:
            self._audio_seconds += len(audio) / (2 * RATE)
            if self._call.interview:
                end = self._forwarded_samples + len(audio) // 2
                self._gate_audio.append(GateAudioSpan(
                    self._forwarded_samples, end, media.get("inbound_received_at", time.monotonic()),
                    media.get("sana_input_prompt"), bool(media.get("sana_question_heard")), bool(media.get("echo_silenced")),
                    bool(media.get("sana_availability_tail")), bool(media.get("sana_before_starter")),
                    bool(media.get("sana_identity_tail")), media.get("sana_media_generation"),
                ))
                self._forwarded_samples = end
            if media.get("before_disclosure"):
                self._pre_disclosure_end = self._audio_seconds
            if media.get("before_consent"):
                self._preconsent_end = self._audio_seconds
            if media.get("before_interview_prompt"):
                self._sana_pre_prompt_end = self._audio_seconds
        observer = self._call.performance.phase_audit
        received = media.get("inbound_received_ns")
        send_start = time.perf_counter_ns() if observer and received is not None else 0
        async for frame in super().run_stt(audio):
            yield frame
        if connection and connection is self._connection:
            self._call.count("stt_audio_frames")
            if received is not None and (observer or media.get("startup_audio_buffered")):
                completed = time.perf_counter_ns()
                if observer:
                    observer.forward(received, send_start, completed, len(audio))
                if media.get("startup_audio_buffered"):
                    self._call.count("startup_audio_frames_forwarded")
                    self._call.count("startup_audio_pcm_bytes_forwarded", len(audio))
                    diagnostics = self._call.diagnostics
                    diagnostics["startup_audio_forward_delay_ms_max"] = max(
                        diagnostics.get("startup_audio_forward_delay_ms_max", 0), round((completed - received) / 1e6),
                    )

    async def push_frame(self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM):
        if isinstance(frame, (InterimTranscriptionFrame, TranscriptionFrame)):
            result = frame.result
            start = getattr(result, "start", 0.0)
            if isinstance(result, ListenV1Results) and self._call.interview:
                words = result.channel.alternatives[0].words if result.channel and result.channel.alternatives else []
                word_start = words[0].start if words else start
                word_end = words[-1].end if words else start + result.duration
                span_start, span_duration = ((word_start, word_end - word_start) if words and self._call.interview.gating
                                             else (start, result.duration))
                frame.metadata["sana_gate_segment"] = (round(span_start, 3), round(span_duration, 3))
                frame.metadata["sana_gate_word_end"] = word_end
                position = self.gate_position(word_start, word_end)
                if position.get("sana_identity_early") and not IDENTITY_LEAD.match(normalized(frame.text)):
                    position["sana_gate_discard"] = "before_prompt"
                frame.metadata.update(position)
            if self._preconsent_end or self._pre_disclosure_end or self._sana_pre_prompt_end:
                words = result.channel.alternatives[0].words if isinstance(result, ListenV1Results) and result.channel and result.channel.alternatives else None
                speech_start = words[0].start if words else start
                frame.metadata["before_disclosure"] = speech_start < self._pre_disclosure_end
                frame.metadata["before_consent"] = speech_start < self._preconsent_end
                if not self._gate_audio:
                    frame.metadata["before_interview_prompt"] = speech_start < self._sana_pre_prompt_end
            if isinstance(frame, TranscriptionFrame):
                # Keep recognized segments if local VAD interrupts queued work.
                frame.interruptible = False
            if isinstance(frame, TranscriptionFrame) and result is not None:
                frame.finalized = frame.finalized or result.speech_final
                segment = (round(start, 3), round(result.duration, 3), frame.text.strip())
                gate = bool(self._call.interview and self._call.interview.opening_gate)
                needs_review = gate and recognition_needs_review(frame, gate=True)
                previous = self._final_segments.get(segment)
                if previous is not None and previous[1] == needs_review:
                    self._call.count("duplicate_stt_segments")
                    self._call.trace_opening("segment_discarded", reason="duplicate", words=len(frame.text.split()))
                    if frame.finalized and not previous[0]:
                        self._final_segments[segment] = (True, needs_review)
                        endpoint = TranscriptionFinalizedFrame()
                        endpoint.metadata.update(frame.metadata)
                        await super().push_frame(endpoint, direction)
                    return
                self._final_segments[segment] = (frame.finalized or bool(previous and previous[0]), needs_review)
                if len(self._final_segments) > 64:
                    self._final_segments.popitem(last=False)
        await super().push_frame(frame, direction)


class ConversationGemini(GoogleLLMService):
    def __init__(self, call: Conversation, first_token_timeout: float, *, opening_context: bool = False, **kwargs):
        super().__init__(stream_idle_timeout_secs=first_token_timeout, retry_on_timeout=False, **kwargs)
        self.call = call
        self.first_token_timeout = first_token_timeout
        self.first_token_retry_enabled = True
        self.opening_context = opening_context

    def _build_generation_params(
        self, system_instruction: str | None = None, tools: list | None = None, tool_config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        instruction = system_instruction
        if instruction:
            state = verified_call_state(self.call, opening_context=self.opening_context)
            instruction = f"{instruction}\n\n{state}"
        return super()._build_generation_params(system_instruction=instruction, tools=tools, tool_config=tool_config)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        if not isinstance(frame, LLMContextFrame):
            await super().process_frame(frame, direction)
            return
        turn = self.call.performance.turns.get(frame.metadata.get("turn_id"))
        if not turn or turn.outcome != "active":
            return
        token = TURN_ID.set(turn.id)
        try:
            if (turn.replay_question and not turn.technical_question
                    and self.call.interview.outstanding_question is turn.replay_question):
                turn.response_source = "application"
                turn.mark("application_reply")
                self.call.count("sana_application_replies")
                speak = TTSSpeakFrame(turn.application_reply or "", append_to_context=False)
                speak.metadata[PLAYBACK_GENERATION] = turn.generation
                speak.metadata[EXACT_QUESTION] = turn.id
                await self.push_frame(speak)
            elif (interview := self.call.interview) and (turn.application_reply or turn.automation_question or turn.recruitment_scope in {"process", "stage"}):
                turn.response_source = "application"
                turn.mark("application_reply")
                answer = turn.application_reply or (interview.opening_answer("automation_question") if turn.automation_question else None)
                if answer:
                    turn.recruitment_scope = "interview"
                text = f"INTERVIEW {answer}" if answer else turn.recruitment_scope.upper() + "\n"
                await self.push_frame(LLMFullResponseStartFrame())
                await self.push_frame(LLMTextFrame(text))
                await self.push_frame(LLMFullResponseEndFrame())
            else:
                turn.mark("gemini_started")
                await super().process_frame(frame, direction)
        except asyncio.CancelledError:
            turn.finish("cancelled", "call_ended" if self.call.stop.is_set() else "interrupted")
            raise
        finally:
            TURN_ID.reset(token)

    async def _stream_response(self, context: LLMContext):
        turn = self.call.performance.turns[TURN_ID.get()]
        windows = (self.first_token_timeout,)
        if self.call.interview and self.first_token_retry_enabled:
            windows += (min(self.first_token_timeout, SANA_GEMINI_RETRY_SECONDS),)
        for attempt, window in enumerate(windows):
            deadline = asyncio.get_running_loop().time() + window
            served_model = None
            try:
                turn.mark("gemini_request_started")
                async with aclosing(super()._stream_response(context)) as stream:
                    while turn.outcome == "active" and not self.call.stop.is_set():
                        try:
                            if "gemini_first_token" in turn.marks:
                                chunk = await anext(stream)
                            else:
                                async with asyncio.timeout_at(deadline):
                                    chunk = await anext(stream)
                        except StopAsyncIteration:
                            turn.mark("gemini_completed")
                            return
                        version = getattr(chunk, "model_version", None)
                        if version and served_model != version:
                            served_model = version
                            self.call.trace_personal("gemini_model", turn=turn.id, attempt=attempt + 1, model=served_model)
                        yield chunk
                return
            except (TimeoutError, DeadlineExceeded):
                self.call.trace_personal("gemini_timeout", turn=turn.id, attempt=attempt + 1,
                                         stage="stream" if "gemini_first_token" in turn.marks else "first_token")
                if (attempt + 1 == len(windows) or "gemini_first_token" in turn.marks
                        or turn.outcome != "active" or self.call.stop.is_set()):
                    raise
                turn.mark("gemini_retry_started")
                self.call.count("sana_gemini_first_token_retries")

    async def push_frame(self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM):
        turn_id = TURN_ID.get()
        if turn_id is not None:
            frame.metadata["turn_id"] = turn_id
            if (isinstance(frame, LLMTextFrame) and frame.text.strip()
                    and self.call.performance.turns[turn_id].response_source == "gemini"):
                self.call.performance.turns[turn_id].mark("gemini_first_token")
                self.call.trace_personal("gemini_text", turn=turn_id, text=frame.text[:4000])
        await super().push_frame(frame, direction)


class TrackedPlivoSerializer(PlivoFrameSerializer):
    def __init__(self, call: Conversation):
        super().__init__(call.stream_id, params=self.InputParams(auto_hang_up=False))
        self.call = call
        self.context = LLMContext()
        self.pending: dict[str, dict] = {}
        self.disclosure_sent_at: float | None = None
        self.disclosure_played_at: float | None = None
        self.on_disclosure_played: Callable[[], Awaitable[None]] | None = None
        self.closing_after_playback = False
        self.closing_played = asyncio.Event()
        self.last_media_at = time.monotonic()
        self.accepting_audio = False
        self.audio_closed = False
        self.startup_audio: deque[InputAudioRawFrame] = deque()
        self.startup_pcm_bytes = 0
        self.audio_slots = asyncio.BoundedSemaphore(50)
        self.has_queued_audio = False
        self.writer: PlivoWrites | None = None
        self.inbound_ms = 0.0
        self.last_inbound_chunk: int | None = None

    async def deserialize(self, data: str | bytes) -> Frame | None:
        if not isinstance(data, str) or len(data) > 16384:
            return None
        try:
            message = json.loads(data)
            if not isinstance(message, dict):
                return None
            if message.get("streamId", self.call.stream_id) != self.call.stream_id:
                return None
            event = message.get("event")
            if event == "media":
                if self.audio_closed or self.call.stop.is_set():
                    return None
                received_ns = time.perf_counter_ns()
                received_at = time.monotonic()
                before_consent = self.call.consent == "pending"
                before_disclosure = before_consent and not self.call.consent_prompt_played
                interview = self.call.interview
                opening = bool(interview and interview.opening_gate)
                question_heard = bool(opening and (interview.gate_question_heard or interview.gate_played_at is not None))
                tail = False
                identity_tail = False
                if opening and not question_heard and self.writer:
                    identity = interview.identity_window if interview.phase == "identity" else None
                    checkpoint = identity.checkpoint if identity else interview.availability_checkpoint
                    if checkpoint:
                        sent_at, generation = checkpoint
                        near_end = generation == self.writer.generation and 0 <= received_at - sent_at <= AVAILABILITY_TAIL_SECONDS
                        identity_tail = bool(identity and near_end)
                        tail = interview.phase == "availability" and near_end
                before_interview_prompt = opening and not (question_heard or tail or identity_tail)
                input_prompt = interview.gate_prompt_id if opening else None
                media = message.get("media")
                if not isinstance(media, dict) or not isinstance(media.get("payload"), str):
                    return None
                if media.get("track", "inbound") != "inbound":
                    return None
                raw = base64.b64decode(media["payload"], validate=True)
                if not 0 < len(raw) <= RATE:
                    return None
                if len(raw) != 160:
                    self.call.count("inbound_non_20ms_packets")
                chunk = media.get("chunk")
                if type(chunk) is int and 0 <= chunk <= 2**31 - 1:
                    last = self.last_inbound_chunk
                    if last is not None and chunk <= last:
                        self.call.count("inbound_duplicate_or_out_of_order")
                        return None
                    if last is not None and chunk > last + 1:
                        self.call.count("inbound_missing_chunks", chunk - last - 1)
                    self.last_inbound_chunk = chunk
                self.last_media_at = received_at
                if not self.accepting_audio and not interview:
                    # Keep the separate Aira startup policy.
                    self.call.count("startup_audio_frames_discarded")
                    return None
                playback_at_receipt = self.has_queued_audio
                echo_silenced = bool(self.writer and raw != raw[:1] * len(raw)
                                     and self.writer.is_exact_echo(media["payload"]))
                if echo_silenced:
                    raw = b"\xff" * len(raw)
                    self.call.count("exact_echo_packets_silenced")
            elif event == "playedStream" and message.get("streamId") == self.call.stream_id:
                name = message.get("name")
                item = self.pending.pop(name, None) if isinstance(name, str) else None
                if item:
                    turn = self.call.performance.turns.get(item.pop("_turn_id", None))
                    item.pop("_sent_at", None)
                    played_reply = item.pop("_context_text", "")
                    question_id = item.pop(INTERVIEW_QUESTION_ID, None)
                    generation = item.pop("_generation", None)
                    if self.writer and generation != self.writer.generation:
                        return None
                    prompt_id = item.pop("_prompt_id", None)
                    if prompt_id is not None and (not self.call.interview or prompt_id != self.call.interview.gate_prompt_id):
                        self.call.count("ignored_playback_events")
                        return None
                    if turn and turn.outcome != "active":
                        return None
                    if observer := self.call.performance.phase_audit:
                        observer.response(item.pop("_audit_response_id", None), "playback_ack")
                    if audit_text := item.pop("_audit_text", None):
                        self.call.audit_speech("prompt_played", text=audit_text)
                    self.call.count("playback_acknowledged")
                    if source := item.pop("_fixed_source", None):
                        self.call.count(f"{source}_playback_confirmed")
                        if source in OPENING_SOURCES and self.call.opening_playback == "queued":
                            self.call.opening_playback = "confirmed"
                        if interview := self.call.interview:
                            if source == OPENING_INTRO_ANSWER:
                                interview.introduction_played = True
                            expected = SANA_IDENTITY if interview.phase == "identity" else SANA_PERMISSION
                            if interview.gating and interview.gate_played_at is None and source == expected:
                                played_at = time.monotonic()
                                window = interview.availability_window if interview.phase == "availability" else None
                                identity = interview.identity_window if interview.phase == "identity" else None
                                recovery = bool(identity and identity.recovery_prompt_id == interview.gate_prompt_id)
                                if interview.phase == "identity":
                                    if interview.gate_deadline is not None and played_at >= interview.gate_deadline:
                                        self.call.count("ignored_expired_identity_acks")
                                        return None
                                    if recovery and (prompt_id != identity.recovery_prompt_id
                                                     or interview.gate_attempt != identity.recovery_attempt):
                                        self.call.count("ignored_stale_identity_recovery_acks")
                                        return None
                                if window and not window.acknowledge(played_at, interview.availability_prompt_kind, prompt_id):
                                    self.call.count("ignored_expired_availability_acks")
                                    return None
                                if window:
                                    interview.availability_heard_question = interview.availability_question
                                    if prompt_id == interview.gate_prompt_id:
                                        window.fresh_question_acknowledged = True
                                    self.call.trace_opening("availability_question_context",
                                        reason=interview.availability_heard_question, generation=generation)
                                if identity:
                                    duration = OPENING_RECOVERY_REPLY_SECONDS if recovery else OPENING_REPLY_SECONDS
                                    deadline = played_at + duration
                                    if recovery and interview.gate_deadline is not None:
                                        deadline = max(deadline, interview.gate_deadline)
                                    interview.gate_deadline = min(identity.limit, deadline)
                                    identity.heard_name_required = interview.identity_name_required
                                    if identity.checkpoint:
                                        sent_at, checkpoint_generation = identity.checkpoint
                                        identity.tail_confirmed = (generation == checkpoint_generation
                                            and 0 <= played_at - sent_at <= AVAILABILITY_TAIL_SECONDS)
                                        if not identity.tail_confirmed and not interview.gate_question_heard:
                                            interview.gate_reply = InterviewGateReply()
                                if interview.phase == "availability" and interview.availability_checkpoint:
                                    sent_at, checkpoint_generation = interview.availability_checkpoint
                                    interview.availability_tail_confirmed = (generation == checkpoint_generation
                                        and 0 <= played_at - sent_at <= AVAILABILITY_TAIL_SECONDS)
                                    if not interview.availability_tail_confirmed and not interview.gate_question_heard:
                                        interview.gate_reply = InterviewGateReply()
                                interview.gate_played_at = played_at
                                interview.gate_question_heard = True
                                if interview.gate_introduction_pending:
                                    interview.introduction_played = True
                                    interview.gate_introduction_pending = False
                                self.call.trace_opening("prompt_played", generation=generation)
                            if source == SANA_QUESTION and played_reply:
                                if interview.starter_pending:
                                    self.call.trace_opening("starter_acknowledged", generation=generation)
                                    interview.starter_pending = False
                                if not question_id and interview.outstanding_question:
                                    question_id = interview.outstanding_question.id
                    first_question_delivery = False
                    if (interview := self.call.interview) and question_id is not None:
                        question = interview.outstanding_question
                        first_question_delivery = bool(question and question.id == question_id and not question.acknowledged)
                        interview.acknowledge_question(question_id)
                    if turn:
                        if interview := self.call.interview:
                            if turn.candidate_question_ids:
                                if turn.candidate_answer_spoken or not (turn.technical_question or turn.spoke_question):
                                    for identifier in turn.candidate_question_ids:
                                        interview.pending_questions.pop(identifier, None)
                                    turn.mark("candidate_question_resolved")
                        remember_playback(self.context, turn.user_message_id, played_reply)
                        turn.mark("playback_ack")
                        turn.finish("completed")
                    if item.pop("_disclosure", False):
                        if interview := self.call.interview:
                            if (interview.phase != "recording" or prompt_id != interview.gate_prompt_id
                                    or self.disclosure_played_at is not None):
                                return None
                            if interview.gate_deadline is not None and time.monotonic() >= interview.gate_deadline:
                                self.call.count("ignored_expired_recording_acks")
                                return None
                        self.call.consent_prompt_played = True
                        self.disclosure_played_at = time.monotonic()
                        if self.call.interview and self.call.interview.phase == "recording":
                            self.call.interview.gate_played_at = self.disclosure_played_at
                            self.call.interview.gate_question_heard = True
                            self.call.trace_opening("prompt_played", generation=generation)
                        if self.call.consent == "pending" and self.call.recording_mode == "verbal_consent":
                            self.call.stamp("awaiting_consent")
                        if self.on_disclosure_played is not None:
                            await self.on_disclosure_played()
                    if item.pop("_closing", False):
                        self.closing_played.set()
                        if self.call.interview:
                            self.call.interview.farewell_delivery = "acknowledged"
                    if item.pop("_retain", False) and self.call.can_retain_transcript:
                        if self.call.interview:
                            item["interview_question"] = first_question_delivery
                            if first_question_delivery:
                                item[INTERVIEW_QUESTION_ID] = question_id
                                item["interviewer_question_text"] = question.text
                        self.call.transcript.append(item)
                    if not self.pending:
                        self.has_queued_audio = False
                        if self.writer:
                            self.writer.output_pending = False
                        if self.call.status == "speaking":
                            self.call.stamp("listening")
                else:
                    self.call.count("ignored_playback_events")
                return None
            elif event == "clearedAudio" and message.get("streamId") == self.call.stream_id:
                if self.writer:
                    self.writer.acknowledge_clear(message.get("sequenceNumber"))
                return None
            elif event == "stop":
                self.call.stop.set()
                self.close_audio()
                return None
            else:
                return None
            audio = await self._resample_audio_in(g711.ulaw_to_pcm(raw))
            if not audio:
                return None
            frame = InputAudioRawFrame(audio, RATE, 1)
            frame.metadata.update(before_consent=before_consent, before_disclosure=before_disclosure,
                                  before_interview_prompt=before_interview_prompt,
                                  sana_input_prompt=input_prompt, sana_question_heard=question_heard,
                                  sana_media_generation=self.writer.generation if self.writer else None,
                                  sana_availability_tail=tail, sana_identity_tail=identity_tail,
                                  sana_before_starter=bool(interview and interview.starter_pending),
                                  echo_silenced=echo_silenced, inbound_received_at=received_at,
                                  inbound_received_ns=received_ns, inbound_duration_ms=len(audio) * 500 / RATE)
            if self.audio_closed or self.call.stop.is_set():
                return None
            if not self.accepting_audio:
                self.call.count("startup_audio_frames_received")
                if (self.startup_pcm_bytes + len(audio) > SANA_STARTUP_PCM_LIMIT
                        or len(self.startup_audio) >= SANA_STARTUP_PACKET_LIMIT):
                    self.call.count("startup_audio_frames_discarded")
                    self.call.count("startup_audio_overflow_frames")
                    return None
                frame.metadata.update(startup_audio_buffered=True, startup_playback_at_receipt=playback_at_receipt)
                self.startup_audio.append(frame)
                self.startup_pcm_bytes += len(audio)
                self.call.count("startup_audio_frames_buffered")
                self.call.count("startup_audio_pcm_bytes_buffered", len(audio))
                diagnostics = self.call.diagnostics
                diagnostics["startup_audio_high_water_ms"] = max(
                    diagnostics.get("startup_audio_high_water_ms", 0), round(self.startup_pcm_bytes * 500 / RATE),
                )
                diagnostics["startup_audio_high_water_packets"] = max(
                    diagnostics.get("startup_audio_high_water_packets", 0), len(self.startup_audio),
                )
                return None
            return frame if await self.admit_audio(frame) else None
        except (ValueError, TypeError, binascii.Error):
            return None

    async def admit_audio(self, frame: InputAudioRawFrame) -> bool:
        try:
            async with asyncio.timeout(1):
                await self.audio_slots.acquire()
        except TimeoutError as exc:
            if not self.call.stop.is_set() and not self.audio_closed:
                record_failure(self.call, "Plivo media stream", "Inbound audio fell behind. Check the media link and STT status.",
                               origin="Inbound audio admission", exception=exc)
                self.call.end("audio_backpressure")
            return False
        if self.audio_closed or self.call.stop.is_set():
            self.audio_slots.release()
            return False
        media = frame.metadata
        media["media_slot"] = True
        self.inbound_ms += media["inbound_duration_ms"]
        self.call.diagnostics["inbound_high_water_ms"] = max(
            round(self.inbound_ms), self.call.diagnostics.get("inbound_high_water_ms", 0))
        interview = self.call.interview
        received_at, received_ns = media["inbound_received_at"], media["inbound_received_ns"]
        if (interview and interview.opening_gate and media["sana_input_prompt"] == interview.gate_prompt_id
                and (media["sana_question_heard"] or media.get("sana_availability_tail") or media.get("sana_identity_tail")
                     or interview.gate_interrupted_at is not None)):
            interview.gate_reply.observe_audio(frame.audio, received_at)
        if observer := self.call.performance.phase_audit:
            observer.admit(len(frame.audio))
            if interview and interview.opening_gate and interview.gate_reply.last_voice_at == received_at:
                observer.gate(interview.gate_prompt_id, interview.phase, "first_voice_received", stamp=received_ns,
                              attempt=interview.gate_attempt)
                observer.gate(interview.gate_prompt_id, interview.phase, "last_voice_received", stamp=received_ns,
                              latest=True, attempt=interview.gate_attempt)
        self.call.count("inbound_audio_frames")
        return True

    async def start_audio(self, push_audio: Callable[[InputAudioRawFrame], Awaitable[None]]) -> None:
        # The receive task appends to this FIFO until the handoff completes.
        # Only the drain sends frames. Set the live flag without yielding after the last one.
        while self.startup_audio:
            frame = self.startup_audio[0]
            if not await self.admit_audio(frame):
                self.close_audio()
                return
            self.startup_audio.popleft()
            self.startup_pcm_bytes -= len(frame.audio)
            await push_audio(frame)
            self.call.count("startup_audio_frames_released")
        self.accepting_audio = not (self.audio_closed or self.call.stop.is_set())

    def close_audio(self) -> None:
        self.audio_closed = True
        self.accepting_audio = False
        if self.startup_audio:
            discarded = len(self.startup_audio)
            self.call.count("startup_audio_frames_discarded", discarded)
            self.call.count("startup_audio_shutdown_frames", discarded)
            self.startup_audio.clear()
            self.startup_pcm_bytes = 0

    async def serialize(self, frame: Frame) -> str | bytes | None:
        if isinstance(frame, InterruptionFrame):
            if self.writer:
                return None  # The serialized writer schedules the clear before the transport resets its queue.
            if self.call.consent == "pending" and not self.closing_after_playback:
                return None
            if not self.has_queued_audio and not self.pending:
                return None
            self.pending.clear()
            self.has_queued_audio = False
            if self.call.opening_playback == "queued":
                self.call.opening_playback = "interrupted"
            self.call.count("playback_cleared")
        return await super().serialize(frame)

    def expire_playback(self, now: float):
        for name, item in list(self.pending.items()):
            sent_at = item.get("_sent_at")
            if sent_at is None or now - sent_at < PLAYBACK_ACK_SECONDS:
                continue
            self.pending.pop(name)
            self.call.count("playback_unconfirmed")
            if item.get("_fixed_source") in OPENING_SOURCES and self.call.opening_playback == "queued":
                self.call.opening_playback = "unconfirmed"
            turn = self.call.performance.turns.get(item.get("_turn_id"))
            if turn:
                turn.finish("failed", "playback_unconfirmed")
        if not self.pending and not self.has_queued_audio and self.call.status == "speaking":
            self.call.stamp("listening")

    def release_inbound(self, frame: InputAudioRawFrame):
        if frame.metadata.pop("media_slot", False):
            self.audio_slots.release()
            self.inbound_ms = max(0.0, self.inbound_ms - frame.metadata["inbound_duration_ms"])
            delay = round((time.perf_counter_ns() - frame.metadata["inbound_received_ns"]) / 1e6)
            self.call.diagnostics["inbound_queue_age_ms_max"] = max(delay, self.call.diagnostics.get("inbound_queue_age_ms_max", 0))


class InputMonitor(FrameProcessor):
    def __init__(self, call: Conversation, serializer: TrackedPlivoSerializer, manager: Conversations, buffer):
        super().__init__()
        self.call = call
        self.serializer = serializer
        self.manager = manager
        self.buffer = buffer
        self.worker: PipelineWorker | None = None
        self.closing = False
        self.consent_started_at: float | None = None
        self.identity_review_pending = False
        self.stt: ConversationDeepgramSTT | None = None
        self.consent_phrase = ""
        self.consent_phrase_started_early = False
        self.control_phrase = ""
        self.recording_stop_requested = False
        self.recovery_pending = False
        self.detected = DetectedLanguage()
        self.opening_vad: SanaPlaybackVAD | None = None
        self.starter_question: str | None = None
        self.starter_started_at: float | None = None
        self.starter_retried = False
        self.recording_before_availability = False

    async def speak(self, frame: TTSSpeakFrame):
        assert self.worker
        writer = self.serializer.writer
        if writer:
            frame.metadata[PLAYBACK_GENERATION] = writer.generation
            writer.output_pending = True
        if (state := self.call.interview) and (
            state.opening_gate or state.starter_pending
        ):
            frame.metadata[OPENING_PROMPT_ID] = state.gate_prompt_id
        if (observer := self.call.performance.phase_audit) and (state := self.call.interview):
            label = frame.text_type if frame.text_type in {*SANA_OPENING_SOURCES, SANA_QUESTION, CONSENT_PROMPT, "recovery"} else (
                "closing" if self.closing else "application"
            )
            frame.metadata[AUDIT_RESPONSE_ID] = observer.queue_response(
                label, writer.generation if writer else None, state.gate_prompt_id if state.opening_gate else None,
                attempt=state.gate_attempt if state.opening_gate else None,
            )
        await self.worker.queue_frame(frame)

    async def broadcast_interruption(self):
        if self.serializer.writer:
            self.serializer.writer.interrupt()
        await super().broadcast_interruption()

    def prior_consent_matches(self) -> bool:
        try:
            return bool(self.call.prior_consent_at and self.call.prior_consent_at ==
                        self.manager.recipients.prior_recording_consent(self.call.request.to))
        except (OSError, sqlite3.Error):
            self.call.count("recording_consent_lookup_failed")
            return False

    async def play_welcome(self):
        assert self.worker
        if self.call.opening_playback != "not_started":
            return
        self.call.opening_playback = "queued"
        self.call.count("opening_queued")
        if self.call.interview:
            await self.play_interview_gate()
        elif self.call.consent == "pending":
            await self.play_recording_notice()
        else:
            await self.speak(TTSSpeakFrame(welcome(self.call), text_type="opening"))

    async def play_recording_notice(self, *, prefix: str = "", replay: bool = False):
        state = self.call.interview
        if state and (state.phase != "recording" or self.call.consent != "pending"):
            return
        if self.call.recording_mode == "prior_consent" and not self.prior_consent_matches():
            if state:
                await self.resolve_consent("prior_unavailable", answer=prefix)
                return
            self.call.recording_mode = "verbal_consent"
            self.call.prior_consent_at = None
        self.consent_started_at = time.monotonic()
        if state and state.phase == "recording":
            self.call.consent_prompt_played = False
            self.serializer.disclosure_sent_at = None
            self.serializer.disclosure_played_at = None
            settings = getattr(self.manager, "settings", None)
            silence_limit = getattr(settings, "silence_hangup_seconds", 25)
            if not replay or not state.gate_clarified:
                # One separate playback budget for a clarified disclosure.
                # A reply window starts only after this prompt is acknowledged.
                state.gate_deadline = self.consent_started_at + (min(15, silence_limit) if state.gate_clarified else silence_limit)
            state.gate_played_at = None
            state.gate_question_heard = False
            state.gate_prompt_id += 1
            state.gate_attempt += 1
            state.gate_interrupted_at = None
            state.gate_reply = InterviewGateReply()
            state.gate_consumed_word_end = 0.0
            self.call.trace_opening("prompt_queued")
        self.call.stamp("consent_prompt")
        if state:
            if not replay:
                state.gate_response_prompt = f"{prefix} {disclosure(self.call)}".strip()
            prompt = state.gate_response_prompt
        else:
            prompt = disclosure(self.call)
        frame = TTSSpeakFrame(prompt, append_to_context=False, text_type=CONSENT_PROMPT)
        frame.interruptible = False
        await self.speak(frame)

    async def play_interview_gate(self, *, clarification: bool = False, missed_reply: bool = False,
                                  clear_previous_prompt: bool = False, connection_recovery: bool = False,
                                  replay: bool = False, prefix: str = "", preserve_question: bool = False,
                                  explain_automation: bool = False, availability_resume: bool = False):
        state = self.call.interview
        assert state
        current = time.monotonic()
        identity = state.phase == "identity"
        recovery = False
        if explain_automation:
            prefix = state.opening_answer("automation_question")
        if state.phase == "availability":
            if state.availability_window is None:
                state.availability_window = AvailabilityWindow(current + 35, current + AVAILABILITY_PHASE_LIMIT_SECONDS)
            window = state.availability_window
            if current >= window.deadline:
                return
            followup = (state.availability_prompt_kind != "initial" if replay else
                        clarification or missed_reply or connection_recovery or availability_resume)
            if followup and not window.begin_followup(current, state.gate_prompt_id + 1,
                                                      recovery=connection_recovery or missed_reply or availability_resume,
                                                      replay=replay):
                return
            if not replay:
                if connection_recovery:
                    state.availability_prompt_kind, state.availability_question = "recovery", "can_talk"
                elif missed_reply:
                    state.availability_prompt_kind = "retry"
                    state.availability_question = state.availability_heard_question or state.availability_question
                elif availability_resume:
                    state.availability_prompt_kind = "resume"
                    state.availability_question = state.availability_heard_question or state.availability_question
                elif clarification:
                    state.availability_prompt_kind, state.availability_question = "clarification", "good_time"
                else:
                    state.availability_prompt_kind = "initial"
                    state.availability_question = "ready" if state.local_microphone else "have_time"
                if preserve_question and state.availability_heard_question:
                    state.availability_question = state.availability_heard_question
        if identity:
            if state.identity_window is None:
                state.identity_window = IdentityWindow(current + IDENTITY_PHASE_LIMIT_SECONDS)
            identity_window = state.identity_window
            recovery = connection_recovery or (replay and identity_window.recovery_prompt_id == state.gate_prompt_id)
            if current >= identity_window.limit:
                return
            if recovery:
                prior_deadline = self.opening_reply_cutoff(current)
                if ((connection_recovery and identity_window.recovery_prompt_id is not None)
                        or prior_deadline is None or current >= prior_deadline):
                    return
                # Give the one recovery prompt time to play. A matching ACK
                # starts the reply window; a replay cannot renew delivery time.
                delivery_deadline = (current + OPENING_RECOVERY_PLAYBACK_SECONDS
                                     if connection_recovery else prior_deadline)
                state.gate_deadline = min(identity_window.limit, max(prior_deadline, delivery_deadline))
                identity_window.recovery_prompt_id = state.gate_prompt_id + 1
                identity_window.recovery_attempt = state.gate_attempt + 1
            elif not replay or state.gate_deadline is None:
                state.gate_deadline = min(identity_window.limit, current + 35)
            elif not state.gate_question_heard and state.gate_deadline <= current:
                state.gate_deadline = min(identity_window.limit, current + OPENING_RECOVERY_REPLY_SECONDS)
            identity_window.checkpoint = None
            identity_window.tail_confirmed = False
        state.gate_started_at = current
        state.gate_question_heard = ((recovery or (clarification and not (identity and prefix)))
                                     and (state.gate_question_heard or state.gate_played_at is not None))
        state.gate_played_at = None
        state.gate_prompt_id += 1
        state.gate_interrupted_at = None
        state.availability_checkpoint = None
        state.availability_tail_confirmed = False
        state.gate_reply = InterviewGateReply()
        if identity or state.availability_prompt_kind == "initial":
            state.gate_consumed_word_end = 0.0
        state.gate_attempt += 1
        if identity:
            state.gate_clarified = clarification
            if not (replay or recovery):
                state.identity_name_required = clarification and bool(prefix)
        else:
            state.gate_clarified |= clarification and not (missed_reply or connection_recovery or replay or availability_resume)
        state.gate_introduction_pending = not state.introduction_played and (
            (identity and prefix.startswith("This is Arjun.")) or not (identity or clarification or missed_reply)
        )
        self.call.stamp("checking_candidate" if identity else "awaiting_participation")
        reason = ("answered_and_listening" if availability_resume else
                  "recovery" if recovery or connection_recovery or missed_reply else "clarification" if clarification else None)
        self.call.trace_opening("prompt_queued", reason=reason)
        self.manager.checkpoint(self.call)
        if replay and state.gate_response_prompt:
            prompt = state.gate_response_prompt
        elif identity and recovery:
            cue = ("Could you confirm your full name?" if state.identity_name_required else
                   "Can you confirm you're the person I asked for?")
            prompt = f"{prefix} {cue}"
        elif state.phase == "availability" and state.availability_prompt_kind == "recovery":
            prompt = f"I'm here. {state.availability_invitation()}"
        elif missed_reply or (state.phase == "availability" and state.availability_prompt_kind == "retry"):
            prompt = f"Could you say that again? {state.availability_invitation()}"
        else:
            prompt = state.gate_prompt(clarification=clarification, prefix=prefix)
        state.gate_response_prompt = prompt
        frame = TTSSpeakFrame(prompt, append_to_context=False,
                              text_type=SANA_IDENTITY if identity else SANA_PERMISSION)
        frame.interruptible = False
        token = self.opening_token()
        if clear_previous_prompt:
            await self.broadcast_interruption()
        deadline = self.opening_reply_cutoff(time.monotonic())
        if state.phase == "availability" and (window := state.availability_window) and window.followup_ack_by is not None:
            deadline = window.followup_ack_by
        if self.opening_is_current(token) and (deadline is None or time.monotonic() < deadline):
            await self.speak(frame)

    def opening_token(self) -> tuple[str, int, int] | None:
        if state := self.call.interview:
            return state.phase, state.gate_prompt_id, state.gate_attempt
        return None

    def opening_is_current(self, token: tuple[str, int, int] | None) -> bool:
        return not self.closing and not self.call.stop.is_set() and self.opening_token() == token

    def opening_reply_cutoff(self, current: float) -> float | None:
        state = self.call.interview
        assert state
        if state.phase == "availability" and state.availability_window:
            return state.availability_window.cutoff(current, state.gate_reply)
        if state.phase == "identity" and state.identity_window and state.gate_deadline is not None:
            deadline = state.gate_deadline
            reply = state.gate_reply
            if (state.gate_played_at is not None and reply.first_voice_at is not None and reply.first_voice_at < deadline
                    and reply.last_voice_at is not None and reply.last_voice_at >= deadline - OPENING_FINAL_GRACE_SECONDS):
                deadline += OPENING_FINAL_GRACE_SECONDS
            return min(deadline, state.identity_window.limit)
        if state.phase == "recording":
            if state.gate_played_at is not None:
                settings = getattr(self.manager, "settings", None)
                return state.gate_played_at + min(8, getattr(settings, "silence_hangup_seconds", 8))
            return state.gate_deadline
        if state.gate_played_at is not None:
            return self.opening_reply_deadline(state.gate_played_at, state.gate_reply)
        return state.gate_deadline

    def opening_answers(self, questions: tuple[str, ...]) -> str:
        state = self.call.interview
        assert state
        answers = []
        elapsed = state.elapsed(time.monotonic(), self.call.started_monotonic)
        for kind in dict.fromkeys(questions):
            if kind == "recording_question":
                if state.local_microphone:
                    answer = "This would show the live transcript in your browser."
                elif state.personal_test:
                    answer = "This would save the audio, transcript and technical logs for this private test."
                else:
                    data = ("audio and transcript" if self.call.record_audio and self.call.retain_transcript else
                            "audio" if self.call.record_audio else "transcript")
                    answer = f"The permission is to save this interview's {data}. You can say no and still continue."
            else:
                answer = state.opening_answer(kind, elapsed=elapsed)
            if answer not in answers:
                answers.append(answer)
        return " ".join(answers)

    @staticmethod
    def recording_statement(text: str) -> tuple[str, str]:
        decision = spoken_decision(re.sub(r"^(?:but|and)[, ]+", "", text, flags=re.I))
        if decision == "granted" and "?" in text:
            decision = "unclear"
        return decision, decision

    def separate_availability_reply(self, state: InterviewState, reply: InterviewGateReply, word_start: float) -> None:
        # If no quiet-settle tick ran before a new turn, keep known questions
        # and adverse evidence without treating the previous text as part of the new reply.
        previous = state.assess_opening(reply.text())
        questions = tuple(dict.fromkeys((*reply.earlier_questions, *(q.kind for q in previous.questions))))
        if state.availability_window and "connection_check" in questions:
            state.availability_window.connection_check_seen = True
            state.availability_window.fresh_question_acknowledged = False
        self.call.trace_opening("turn_separated", reason="gap_after_provider_endpoint",
                                stt_end_ms=round(reply.final_word_end * 1000))
        next_interim = reply.pending_word_end >= word_start
        state.gate_consumed_word_end = reply.final_word_end if next_interim else max(reply.final_word_end, reply.pending_word_end)
        state.gate_attempt += 1
        state.gate_reply = InterviewGateReply(
            last_audio_at=reply.last_audio_at, last_voice_at=reply.last_voice_at,
            first_voice_at=reply.last_voice_at, quiet_since=reply.quiet_since,
            pending_word_end=reply.pending_word_end if next_interim else 0.0,
            pending_word_at=reply.pending_word_at if next_interim else None,
            heard_qualification=bool(reply.heard_qualification or reply.has_unresolved_interim_refusal()
                                     or reply.uncertain_finals or self.adverse_availability(state, reply.text())),
            earlier_questions=questions,
        )

    @staticmethod
    def adverse_availability(state: InterviewState, text: str) -> bool:
        assessment = state.assess_opening(text)
        return any(item.kind in {"no", "unavailable"}
                   or item.reason in AVAILABILITY_QUALIFICATIONS | {"question_or_uncertainty"}
                   for item in assessment.statements)

    async def finish_interview_gate(self, *, silence_fallback: bool = False, incomplete: bool = False):
        call = self.call
        state = call.interview
        if (not state or not state.opening_gate
                or not (state.gate_question_heard or state.gate_played_at is not None)
                or self.closing or call.stop.is_set()):
            return
        reply = state.gate_reply
        current = time.monotonic()
        cutoff = self.opening_reply_cutoff(current)
        if cutoff is not None and current >= cutoff:
            return
        if incomplete:
            if state.phase != "availability" or not reply.unsettled_availability_expired(current):
                return
        elif not reply.has_complete_text or (reply.last_voice_at is not None and reply.last_voice_at > reply.last_final_at
                                             and not reply.settled(current)):
            call.trace_opening("decision_deferred", reason="speech_or_final_segment_pending")
            return
        phrase = reply.text()
        observer = call.performance.phase_audit
        classification_started = time.perf_counter_ns()
        recording = state.phase == "recording"
        assessment = state.assess_opening(phrase, classify_statement=self.recording_statement if recording else None,
                                          reply_before_question_ack=reply.began_before_question_ack)
        questions = tuple(dict.fromkeys((*reply.earlier_questions, *(q.kind for q in assessment.questions))))
        decision, reason = assessment.decision.kind, assessment.decision.reason
        if not assessment.statements and assessment.questions:
            decision, reason = assessment.questions[0].kind, assessment.questions[0].reason
        unresolved_interim = reply.has_unresolved_interim_refusal()
        # A name is often a low-confidence word. The identity check already tolerates a misheard name.
        uncertain_words = reply.uncertain_finals and state.phase != "identity"
        if decision in {"yes", "granted"} and (reply.heard_qualification or uncertain_words or unresolved_interim):
            decision, reason = "unclear", "recognition_requires_confirmation"
        if incomplete and decision not in {"no", "unavailable"}:
            decision, reason = "unclear", "unfinalized_availability_segment"
        if recording and decision == "granted" and spoken_decision(phrase) != "granted":
            decision, reason = "unclear", "recording_scope_needs_confirmation"
        if not silence_fallback and reply.final_word_end and reply.last_audio_at is not None and not (
            reply.silent(current, require_voice=False) or reply.settled(current)
        ):
            call.trace_opening("decision_deferred", reason="awaiting_silence_after_affirmative"
                               if decision in {"yes", "granted"} else "awaiting_opening_reply_silence")
            return
        if (state.phase == "identity" and decision == "unclear" and reason in IDENTITY_NAME_FRAGMENTS
                and getattr(getattr(self.manager, "settings", None), "sana_identity_review", False) is True):
            # The fixed rules could not place this reply. Let the model read it before asking the candidate again.
            if self.identity_review_pending:
                return
            self.identity_review_pending = True
            try:
                name = spoken_candidate_name(state.application.candidate_name)
                verdict = await review_identity(self.manager.settings, getattr(self.manager, "transport", None),
                                                name, f"Am I speaking with {name}?", phrase)
            finally:
                self.identity_review_pending = False
            call.audit_speech("identity_review", text=phrase[:2000], decision=verdict or "unavailable")
            call.count(f"sana_identity_review_{verdict or 'unavailable'}")
            if (state.gate_reply is not reply or reply.text() != phrase or state.phase != "identity"
                    or self.closing or call.stop.is_set()):
                return  # The candidate kept talking or the call moved on. A later pass decides.
            if verdict == "confirmed":
                decision, reason = "yes", "model_confirmation"
        if observer:
            observer.gate(state.gate_prompt_id, state.phase, "aggregation_finished", stamp=classification_started,
                          attempt=state.gate_attempt)
            observer.gate(state.gate_prompt_id, state.phase, "decision", attempt=state.gate_attempt)

        reply_attempt = state.gate_attempt
        consumed_end = max(reply.final_word_end, reply.pending_word_end) if incomplete else reply.final_word_end
        state.gate_consumed_word_end = max(state.gate_consumed_word_end, consumed_end)
        state.gate_reply = InterviewGateReply()
        state.gate_attempt += 1
        clear_pending = bool(state.gate_played_at is None and self.serializer.writer and self.serializer.writer.has_output())
        if silence_fallback:
            call.count(f"sana_{state.phase}_silence_fallback")
        resolution = "incomplete_after_silence" if incomplete else "silence_fallback" if silence_fallback else "provider_endpoint"
        call.trace_opening("turn_finalized", reason=resolution,
                           words=len(phrase.split()), reply_attempt=reply_attempt)
        if reply.interim_refusals and not unresolved_interim:
            call.trace_opening("interim_evidence", reason="courtesy_revision_reconciled", reply_attempt=reply_attempt)
        if not recording or questions:
            call.trace_opening("classification", decision=decision, reason=reason, words=len(phrase.split()),
                               reply_attempt=reply_attempt)
            call.count(f"sana_{state.phase}_{decision}")
        if state.phase != "identity" and any(state.retracts_identity(clause) for clause in opening_sentences(phrase)):
            state.identity = "unconfirmed"
            await self.close_interview("candidate_identity_corrected",
                                       "Thank you for letting me know. I'll end the call here. Goodbye.")
            return
        next_step = ("recording_resolution" if recording else "advance" if decision == "yes" else
                     "close" if decision in {"no", "unavailable"} else "listen_or_clarify")
        call.audit_speech("gate_decision", text=phrase[:2000], decision=decision, reason=reason,
                          expected={"identity": "Confirm candidate identity", "availability": "Confirm participation",
                                    "recording": "Grant or decline recording permission"}[state.phase],
                          next_state=next_step)

        if recording:
            if questions and decision != "declined":
                await self.continue_opening(questions, decision, clear_pending)
            else:
                await self.resolve_consent(decision if decision in {"granted", "declined"} else "unclear",
                                           answer=self.opening_answers(questions))
            return

        if decision in {"no", "unavailable"}:
            answer = self.opening_answers(questions)
            if state.phase == "identity":
                state.identity = "unconfirmed"
                await self.close_interview("candidate_identity_unconfirmed",
                                           f"{answer} Thank you. I'll end the call here. Goodbye.".strip())
            else:
                state.agreement = "unavailable" if decision == "unavailable" else "declined"
                await self.close_interview("candidate_" + state.agreement,
                                           f"{answer} I understand. Thank you for your time. Goodbye.".strip())
            return

        if decision != "yes":
            await self.continue_opening(questions, decision, clear_pending, incomplete=incomplete,
                                        unclear_duration=reason == "unknown_availability_duration",
                                        early_confirmation=reply.began_before_question_ack and reason in {
                                            "connection_acknowledgment_only", "before_question_acknowledgment",
                                        })
            return

        # Commit the phase and invalidate its recovery before any async clear.
        if state.phase == "identity":
            state.identity = "confirmed_by_caller"
            self.recording_before_availability = call.recording_mode == "prior_consent" and call.consent == "pending"
            next_phase = "recording" if self.recording_before_availability else "availability"
            call.trace_opening("gate_transition", reason=next_phase, reply_attempt=reply_attempt)
            state.phase = next_phase
            state.gate_clarified = False
            state.gate_unclear_after_retry = False
            state.gate_replayed_after_interrupt = state.gate_playback_retried = False
            state.gate_deadline = None
            state.gate_answered_questions.clear()
            state.gate_repeat_acknowledged = False
            # The introduction itself answers the caller-identity question.
            answer = self.opening_answers(tuple(kind for kind in questions if kind != "who_is_calling"))
            if self.recording_before_availability:
                token = self.opening_token()
                if clear_pending:
                    await self.broadcast_interruption()
                if self.opening_is_current(token):
                    await self.play_recording_notice(prefix=answer)
            else:
                await self.play_interview_gate(clear_previous_prompt=clear_pending, prefix=answer)
            return

        state.agreement = "agreed"
        next_phase = "recording" if call.consent == "pending" else "background"
        call.trace_opening("gate_transition", reason=next_phase, reply_attempt=reply_attempt)
        state.phase = next_phase
        state.gate_question_heard = False
        state.gate_played_at = state.gate_interrupted_at = state.gate_deadline = None
        state.gate_prompt_id += 1
        state.gate_clarified = state.gate_replayed_after_interrupt = state.gate_playback_retried = False
        state.gate_repeat_acknowledged = False
        state.gate_answered_questions.clear()
        answer = self.opening_answers(questions)
        token = self.opening_token()
        if clear_pending:
            await self.broadcast_interruption()
        if not self.opening_is_current(token):
            return
        if next_phase == "recording":
            self.manager.checkpoint(call)
            await self.play_recording_notice(prefix=answer)
        else:
            await self.start_interview_questions(answer)

    async def continue_opening(self, questions: tuple[str, ...], decision: str, clear_pending: bool, *,
                               incomplete: bool = False, unclear_duration: bool = False,
                               early_confirmation: bool = False):
        call = self.call
        state = call.interview
        assert state
        window = state.availability_window if state.phase == "availability" else None
        if window and "connection_check" in questions:
            window.connection_check_seen = True
            window.fresh_question_acknowledged = False
        if decision == "connection_check" and window:
            current = time.monotonic()
            if not window.recovered and window.can_follow_up(current):
                await self.play_interview_gate(clarification=True, connection_recovery=True,
                                               clear_previous_prompt=clear_pending)
                return
            if not window.repeated_check_acknowledged and current < window.deadline:
                window.repeated_check_acknowledged = True
                call.trace_opening("reply_action", reason="connection_acknowledgment")
                await self.speak(TTSSpeakFrame("I'm here.", append_to_context=False))
                return
            call.trace_opening("reply_action", reason="connection_recovery_budget_used")
            return
        unanswered = tuple(kind for kind in questions if kind not in state.gate_answered_questions)
        answer = self.opening_answers(unanswered)
        state.gate_answered_questions.update(unanswered)
        duration_prefix = "Sorry, just to confirm the time." if unclear_duration and window else ""
        if incomplete and not answer:
            answer = "I only caught part of that."
        followup_prefix = f"{answer} {duration_prefix}".strip()
        if (state.phase == "identity" and "connection_check" in unanswered and state.gate_question_heard
                and state.identity_window and state.identity_window.recovery_prompt_id is None):
            state.gate_unclear_after_retry = True
            await self.play_interview_gate(clarification=state.gate_clarified, connection_recovery=True,
                                           prefix=answer, clear_previous_prompt=clear_pending)
            return
        if not state.gate_clarified and (window is None or window.can_follow_up(time.monotonic())):
            if state.phase == "recording":
                state.gate_clarified = True
                await self.play_recording_notice(prefix=answer)
            else:
                await self.play_interview_gate(clarification=True, prefix=followup_prefix,
                                               preserve_question=bool(followup_prefix),
                                               clear_previous_prompt=clear_pending)
            return

        if state.phase == "identity" and decision == "unclear" and not answer and not state.gate_unclear_after_retry:
            answer = "I still need to confirm who I'm speaking with."
        state.gate_unclear_after_retry = True
        if window and not window.recovered and window.can_follow_up(time.monotonic()) and (followup_prefix or questions):
            await self.play_interview_gate(clarification=True, availability_resume=True,
                                           prefix=followup_prefix or "I'm still here.", clear_previous_prompt=clear_pending)
            return
        if not answer and questions and not state.gate_repeat_acknowledged:
            state.gate_repeat_acknowledged = True
            answer = "I'm still here."
        if window and state.gate_question_heard and early_confirmation and not answer:
            if (not window.early_confirmation_acknowledged
                    and window.deadline - time.monotonic() >= OPENING_RECOVERY_PLAYBACK_SECONDS):
                window.early_confirmation_acknowledged = True
                answer = f"Sorry, we overlapped. Please confirm you have {state.duration_words()}."
                reason = "early_confirmation_feedback"
            else:
                reason = "early_confirmation_feedback_unavailable"
        elif (window and window.recovered and state.gate_question_heard and decision == "unclear"
              and not answer and not questions):
            if (not window.unclear_confirmation_acknowledged
                    and window.deadline - time.monotonic() >= OPENING_RECOVERY_PLAYBACK_SECONDS):
                window.unclear_confirmation_acknowledged = True
                answer = f"I couldn't confirm the timing. Please tell me if you have {state.duration_words()} now."
                reason = "unclear_confirmation_feedback"
            else:
                call.trace_opening("reply_action", reason="unclear_confirmation_closing")
                state.agreement = "unanswered"
                await self.close_interview("candidate_confirmation_unclear", "I'll let you go for now. Thanks for your time.")
                return
        else:
            reason = ("answered_with_existing_deadline" if answer and window else
                      "answered_and_listening" if answer else "listening_with_existing_deadline")
        call.trace_opening("reply_action", reason=reason)
        if answer:
            token = self.opening_token()
            if clear_pending:
                await self.broadcast_interruption()
            cutoff = self.opening_reply_cutoff(time.monotonic())
            if self.opening_is_current(token) and (cutoff is None or time.monotonic() < cutoff):
                source = OPENING_INTRO_ANSWER if answer.startswith("This is Arjun.") else "sentence"
                await self.speak(TTSSpeakFrame(answer, append_to_context=False, text_type=source))

    async def start_interview_questions(self, prefix: str = ""):
        state = self.call.interview
        assert state and state.agreement == "agreed"
        state.gate_reply = InterviewGateReply()
        state.gate_response_prompt = ""
        state.phase = "background"
        state.gate_prompt_id += 1
        state.starter_pending = True
        self.call.last_customer_activity = time.monotonic()
        self.call.stamp("listening")
        self.manager.checkpoint(self.call)
        resume = interview_reference(state.application.resume_text)
        job_description = interview_reference(state.application.job_description)
        matched = next((topic for topic in state.topics if has_topic(topic, resume)
                        and has_topic(topic, job_description)), None)
        question = (f"What's a recent project where you used {matched}?" if matched else
                    f"What's a recent project you'd like to tell me about for the {state.application.role} role?")
        self.starter_question = question
        state.offer_question(question, render_speech(question))
        self.starter_started_at = time.monotonic()
        self.call.trace_opening("prompt_queued", reason="first_interview_question")
        await self.speak(TTSSpeakFrame(f"{prefix} {question}".strip(), append_to_context=False, text_type=SANA_QUESTION))

    async def close_interview(self, reason: str, message: str):
        if self.closing or self.call.stop.is_set():
            return
        assert self.call.interview
        self.closing = True
        interview = self.call.interview
        interview.phase = "closing"
        interview.starter_pending = False
        interview.gate_prompt_id += 1
        interview.gate_reply = InterviewGateReply()
        interview.farewell_delivery = "queued"
        if reason in {"interview_target_reached", "interview_candidate_finished"}:
            interview.screening_completion = reason
        self.call.disconnect_reason = reason
        self.call.stamp("interview_closing")
        self.manager.checkpoint(self.call)
        await self.broadcast_interruption()
        self.serializer.closing_after_playback = True
        frame = TTSSpeakFrame(message, append_to_context=False, text_type=SANA_CLOSING)
        frame.interruptible = False
        await self.speak(frame)

    async def record_opt_out(self) -> bool:
        if self.call.opted_out:
            return True
        try:
            await asyncio.to_thread(self.manager.store.opt_out, self.call.request.to)
        except (OSError, ValueError):
            self.call.end("opt_out_storage_failure", "Could not persist the opt-out.")
            return False
        self.call.opted_out = True
        return True

    async def replay_opening_prompt(self, *, reason: str):
        state = self.call.interview
        assert state and state.opening_gate
        window = state.availability_window if state.phase == "availability" else None
        if window and state.availability_prompt_kind != "initial":
            current = time.monotonic()
            if window.followup_ack_by is None or current >= window.followup_ack_by or not window.can_follow_up(current):
                return
        token = self.opening_token()
        reply = state.gate_reply
        played_at = state.gate_played_at
        self.call.trace_opening("prompt_retry", reason=reason)
        writer = self.serializer.writer
        if writer and writer.has_output():
            await self.broadcast_interruption()
        if not self.opening_is_current(token) or played_at != state.gate_played_at:
            return
        if state.gate_question_heard and (reply.has_complete_text or reply.pending_word_end > reply.final_word_end):
            return
        if state.phase == "recording":
            await self.play_recording_notice(replay=True)
        else:
            followup = state.phase == "availability" and state.availability_prompt_kind != "initial"
            await self.play_interview_gate(clarification=state.gate_clarified or followup, replay=True)

    async def check_interrupted_prompt(self, current: float) -> bool:
        state = self.call.interview
        if (not state or state.gate_played_at is not None or state.gate_interrupted_at is None
                or state.gate_replayed_after_interrupt):
            return False
        if current - state.gate_interrupted_at > OPENING_REPLY_SECONDS:
            return False
        reply = state.gate_reply
        if state.gate_question_heard and reply.has_complete_text:
            # Let the existing silence-aware decision finish. A recovery timer
            # must not erase a reply merely because it interrupted playback.
            return True
        grace = OPENING_FINAL_GRACE_SECONDS if state.gating else 1.2
        if (current - state.gate_interrupted_at < grace or
                reply.last_voice_at is not None and current - reply.last_voice_at < grace):
            return True
        state.gate_replayed_after_interrupt = True
        await self.replay_opening_prompt(reason="interrupted_prompt")
        return True

    async def check_starter_playback(self, current: float):
        state = self.call.interview
        if not state or not self.starter_question or self.starter_started_at is None or state.questions_asked:
            return
        if self.call.performance.active or self.call.status in {"user_speaking", "transcribing", "thinking", "recovering"}:
            return
        if current - self.starter_started_at > 18:
            if self.starter_retried:
                await self.close_interview("first_question_playback_unconfirmed", "I couldn't finish the first question. Goodbye.")
            else:
                await self.repeat_starter_question()

    async def repeat_starter_question(self, prefix: str = ""):
        state = self.call.interview
        assert state
        token = self.opening_token()
        pending = state.starter_pending
        self.starter_retried = True
        self.starter_started_at = time.monotonic()
        self.call.count("sana_first_question_replayed")
        await self.broadcast_interruption()
        if not self.opening_is_current(token) or (pending and not state.starter_pending):
            return
        if pending:
            state.gate_prompt_id += 1
        await self.speak(TTSSpeakFrame(f"{prefix} {self.starter_question}".strip(), append_to_context=False,
                                       text_type=SANA_QUESTION))

    @staticmethod
    def opening_reply_deadline(played_at: float, reply: InterviewGateReply) -> float:
        deadline = played_at + OPENING_REPLY_SECONDS
        if (reply.first_voice_at is not None and reply.first_voice_at < deadline
                and reply.last_voice_at is not None and reply.last_voice_at >= deadline - OPENING_FINAL_GRACE_SECONDS):
            # Allow a reply that began near the deadline to settle, within a fixed bound.
            deadline += OPENING_FINAL_GRACE_SECONDS
        return deadline

    async def check_interview_gate(self, current: float):
        state = self.call.interview
        if self.closing or not state or not state.gating or state.gate_started_at is None:
            return
        reply = state.gate_reply
        if state.gate_question_heard and self.stt and reply.needs_finalize(current):
            reply.finalize_requested_end = reply.pending_word_end
            try:
                await self.stt.finalize_now()
            except Exception:  # The provider's own endpoint still arrives without this.
                self.call.count("stt_gate_finalize_failed")
        if state.phase == "availability" and (window := state.availability_window):
            cutoff = self.opening_reply_cutoff(current)
            assert cutoff is not None
            if current >= cutoff:
                reason = "playback_timeout" if window.heard_at is None else "reply_timeout"
                self.call.trace_opening("gate_timeout", reason=reason)
                state.agreement = "unanswered"
                outcome = ("opening_playback_unconfirmed" if window.heard_at is None else
                           "candidate_confirmation_unclear" if state.gate_unclear_after_retry else "candidate_confirmation_timeout")
                await self.close_interview(outcome, "I'll let you go for now. Thanks for your time.")
            elif state.gate_question_heard and (reply.settled(current) or reply.silent(
                    current, require_voice=not (reply.endpoint_word_end or reply.early_answer))):
                await self.finish_interview_gate(silence_fallback=True)
            elif state.gate_question_heard and reply.unsettled_availability_expired(current):
                await self.finish_interview_gate(silence_fallback=True, incomplete=True)
            elif await self.check_interrupted_prompt(current):
                return
            elif window.heard_at is None and not state.gate_playback_retried and current - state.gate_started_at >= 20:
                state.gate_playback_retried = True
                await self.replay_opening_prompt(reason="unconfirmed_playback")
            elif (window.can_follow_up(current) and not window.recovered and reply.empty_endpoint_at is not None
                  and current - reply.empty_endpoint_at >= OPENING_FINAL_GRACE_SECONDS and reply.missed_spoken_reply(current)):
                self.call.count("sana_availability_empty_reply_reprompt")
                await self.play_interview_gate(clarification=True, missed_reply=True)
            elif (window.heard_at is not None and window.heard_at + 14 <= current and window.can_follow_up(current)
                  and not (state.gate_clarified or window.recovered or reply.last_voice_at or reply.pending_word_end or reply.segments)):
                await self.play_interview_gate(clarification=True)
            return
        deadline = self.opening_reply_cutoff(current)
        if (state.gate_question_heard and (reply.settled(current) or reply.silent(
                    current, require_voice=not (reply.endpoint_word_end or reply.early_answer)))
                 and (deadline is None or current < deadline)):
            await self.finish_interview_gate(silence_fallback=True)
            return
        if (deadline is None or current < deadline) and await self.check_interrupted_prompt(current):
            return
        if (state.phase == "identity" and state.gate_question_heard and state.identity_window
                and state.identity_window.recovery_prompt_id is None and deadline is not None and current < deadline
                and reply.empty_endpoint_at is not None and current - reply.empty_endpoint_at >= OPENING_FINAL_GRACE_SECONDS
                and reply.missed_spoken_reply(current)):
            self.call.count("sana_identity_empty_reply_reprompt")
            await self.play_interview_gate(clarification=state.gate_clarified, connection_recovery=True,
                                           prefix="Could you say that again?")
            return
        timed_out = current >= deadline if deadline is not None else current - state.gate_started_at >= 35
        if timed_out:
            heard = state.gate_question_heard or state.gate_played_at is not None
            identity = state.identity_window
            can_prompt = not identity or (current < identity.limit and identity.recovery_prompt_id is None)
            reason = "reply_timeout" if heard else "playback_timeout"
            if state.gate_reply.last_voice_at is not None and not state.gate_reply.has_complete_text:
                reason = "no_complete_final"
            self.call.trace_opening("gate_timeout", reason=reason)
            if can_prompt and not heard and not state.gate_playback_retried:
                state.gate_playback_retried = True
                await self.replay_opening_prompt(reason="unconfirmed_playback")
                return
            if can_prompt and heard and not state.gate_clarified:
                self.call.count(f"sana_{state.phase}_reprompt_on_timeout")
                await self.play_interview_gate(clarification=True)
                return
            if state.phase == "identity":
                state.identity = "unconfirmed"
            else:
                state.agreement = "unanswered"
            if not heard:
                outcome = "opening_playback_unconfirmed"
            elif state.gate_unclear_after_retry:
                outcome = "candidate_confirmation_unclear"
            else:
                outcome = "candidate_confirmation_timeout"
            await self.close_interview(outcome, "I'll let you go for now. Thanks for your time.")

    async def on_disclosure_played(self):
        call = self.call
        if call.recording_mode != "prior_consent" or call.consent != "pending" or call.stop.is_set():
            return
        await self.resolve_consent("granted", announce=False)

    async def resolve_consent(self, decision: str, *, announce: bool = True, answer: str = ""):
        assert self.worker
        call = self.call
        if call.consent != "pending" or call.stop.is_set() or self.closing:
            return
        if decision == "granted":
            early_notice = self.recording_before_availability and call.recording_mode == "prior_consent"
            if (call.interview and (call.interview.phase != "recording"
                                   or call.interview.identity != "confirmed_by_caller"
                                   or (call.interview.agreement != "agreed" and not early_notice)
                                   or not call.consent_prompt_played or self.serializer.disclosure_played_at is None)):
                return
            if call.recording_mode == "prior_consent" and not self.prior_consent_matches():
                decision, announce = "prior_unavailable", True
        if call.interview and call.interview.phase == "recording":
            reason = "no_clear_recording_permission" if decision == "unclear" else decision
            call.trace_opening("classification", decision=decision, reason=reason)
            call.interview.gate_reply = InterviewGateReply()
        call.consent = decision
        self.consent_phrase = ""
        call.last_customer_activity = time.monotonic()
        call.stamp("listening")
        if decision == "granted":
            call.recording_authorized_at = now()
            if call.record_audio:
                call.recording_status = "recording"
                await self.buffer.start_recording()
            if call.can_retain_transcript:
                call.transcript_status = "live"
        else:
            if call.record_audio:
                call.recording_status = "not_authorized"
            if call.retain_transcript:
                call.transcript_status = "not_authorized"
        self.manager.checkpoint(call)
        if call.consent != decision or call.stop.is_set() or self.closing:
            return
        if call.interview:
            message = ("Thank you. You can ask me to stop recording at any time." if decision == "granted" and announce else
                       "We'll continue without saving the audio or transcript." if decision != "granted" else "")
            prefix = f"{answer} {message}".strip()
            await self.continue_after_recording_notice(prefix)
            return
        reply = consent_reply(call) if announce else ""
        if call.request.welcome_message.strip() not in DEFAULT_GREETINGS:
            reply = f"{reply} {call.request.welcome_message.strip()}".strip()
        if reply:
            await self.speak(TTSSpeakFrame(reply, append_to_context=False))

    async def continue_after_recording_notice(self, prefix: str):
        state = self.call.interview
        assert state and state.phase == "recording"
        if self.recording_before_availability:
            self.recording_before_availability = False
            self.call.trace_opening("gate_transition", reason="availability")
            state.phase = "availability"
            state.gate_clarified = state.gate_playback_retried = state.gate_replayed_after_interrupt = False
            state.gate_answered_questions.clear()
            await self.play_interview_gate(prefix=prefix)
        else:
            self.call.trace_opening("gate_transition", reason="starter")
            await self.start_interview_questions(prefix)

    async def stop_saving(self, *, announce: bool = True):
        if self.recording_stop_requested:
            return
        self.recording_stop_requested = True
        call = self.call
        previous = call.consent
        if previous == "granted":
            call.consent = "withdrawn"
            call.recording_withdrawn_at = now()
            # STT arrives after the audio. Discard the in-progress copy so that
            # a late recognition cannot leave any part of the request in a file.
            call.audio.clear()
            call.transcript.clear()
            call.personal_trace.clear()
            call.interim = None
            if call.interview:
                call.interview.reset_evidence(preserve_question=True)
            if call.record_audio:
                call.recording_status = "discarded"
            if call.retain_transcript:
                call.transcript_status = "discarded"
            await self.buffer.stop_recording()
        elif previous == "pending":
            call.consent = "declined"
            self.consent_phrase = ""
            if call.record_audio:
                call.recording_status = "not_authorized"
            if call.retain_transcript:
                call.transcript_status = "not_authorized"
        try:
            await asyncio.to_thread(self.manager.recipients.clear_prior_consent, number=call.request.to)
        except (OSError, sqlite3.Error):
            call.count("recording_consent_revocation_storage_failed")
        self.manager.checkpoint(call)
        if not announce:
            return
        if call.interview and call.interview.gating:
            if previous == "granted" and not self.closing and not call.stop.is_set():
                await self.speak(TTSSpeakFrame("Recording has stopped.", append_to_context=False))
            return
        if call.interview and call.interview.phase == "recording" and call.consent in {"declined", "withdrawn"}:
            token = self.opening_token()
            await self.broadcast_interruption()
            if self.opening_is_current(token):
                await self.continue_after_recording_notice("We'll continue without saving the audio or transcript.")
            return
        if not self.closing and not call.stop.is_set():
            assert self.worker
            call.last_customer_activity = time.monotonic()
            call.stamp("listening")
            await self.broadcast_interruption()
            await self.speak(TTSSpeakFrame(consent_reply(call), append_to_context=False))

    async def check_consent_timeout(self, now: float, settings: Settings):
        if self.closing:
            return
        interview = self.call.interview
        if interview and interview.phase == "recording":
            cutoff = self.opening_reply_cutoff(now)
            if cutoff is not None and now >= cutoff:
                if interview.gate_played_at is not None or interview.gate_clarified:
                    await self.resolve_consent("timed_out")
                    return
            elif await self.check_interrupted_prompt(now):
                return
        played_at = self.serializer.disclosure_played_at
        sent_at = self.serializer.disclosure_sent_at
        if played_at is not None:
            cutoff = (self.opening_reply_cutoff(now) if interview and interview.phase == "recording" else
                      played_at + min(8, settings.silence_hangup_seconds))
            if self.call.recording_mode == "verbal_consent" and cutoff is not None and now >= cutoff:
                await self.resolve_consent("timed_out")
                return
            if (interview and interview.phase == "recording" and self.call.consent == "pending"
                    and interview.gate_reply.silent(now)):
                await self.finish_interview_gate(silence_fallback=True)
                return
        elif ((sent_at is not None and now - sent_at >= PLAYBACK_ACK_SECONDS)
              or (self.consent_started_at is not None and now - self.consent_started_at >= settings.silence_hangup_seconds)):
            state = self.call.interview
            if state and state.phase == "recording" and not state.gate_playback_retried:
                state.gate_playback_retried = True
                await self.replay_opening_prompt(reason="unconfirmed_recording_notice")
                return
            await self.resolve_consent("notice_unconfirmed")

    async def finish_consent_phrase(self):
        if not self.consent_phrase:
            return
        phrase, self.consent_phrase = self.consent_phrase, ""
        started_early, self.consent_phrase_started_early = self.consent_phrase_started_early, False
        if self.call.consent_prompt_played and not started_early:
            await self.resolve_consent(spoken_decision(phrase))

    async def recover(self, reason: str, turn: VoiceTurn | None = None):
        if self.call.stop.is_set() or self.call.consent == "pending" or self.closing:
            return
        if turn and not turn.finish("failed", reason):
            return
        if self.recovery_pending:
            return
        assert self.worker
        self.recovery_pending = True
        self.call.stamp("recovering")
        self.call.last_customer_activity = time.monotonic()
        prompt = recovery_prompt(self.call.request.language)
        self.call.count("recovery_queued")
        await self.speak(TTSSpeakFrame(prompt, append_to_context=False, text_type="recovery"))

    async def detect_opening_interrupt(self, frame: InputAudioRawFrame):
        state = self.call.interview
        writer = self.serializer.writer
        if not (state and self.opening_vad and writer and not self.closing):
            return
        if frame.metadata.get("sana_input_prompt", state.gate_prompt_id) != state.gate_prompt_id:
            return
        if frame.metadata.get("startup_audio_buffered") and not frame.metadata.get("startup_playback_at_receipt"):
            return
        if (frame.metadata.get("sana_availability_tail") or frame.metadata.get("sana_identity_tail")) and state.gate_played_at is None:
            # The question has been sent. Keep a short window for its playback acknowledgment.
            return
        prompt = state.gate_prompt_id
        generation = writer.generation
        result = await self.opening_vad.analyze_audio(frame.audio)
        if not (result is VADState.SPEAKING and self.opening_vad.fast_confirmation and writer.has_output()
                and state.opening_gate and prompt == state.gate_prompt_id and generation == writer.generation
                and state.gate_interrupted_at is None and not frame.metadata.get("echo_silenced")):
            return
        confirmed_ns = time.perf_counter_ns()
        self.call.performance.speech.update(
            estimated_onset=confirmed_ns - int(self.opening_vad.fast_start_seconds * 1e9), vad_confirmed=confirmed_ns,
        )
        state.gate_interrupted_at = time.monotonic()
        state.availability_checkpoint = None
        if state.phase == "identity" and state.identity_window:
            state.identity_window.checkpoint = None
        self.call.trace_opening("speech_onset", reason="local_vad", generation=generation)
        await self.broadcast_interruption()

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        if isinstance(frame, (TranscriptionFrame, TranscriptionFinalizedFrame)):
            # Finish processing recording and opt-out commands during a barge-in.
            frame.interruptible = False
        await super().process_frame(frame, direction)
        call = self.call
        interview = call.interview
        interview_gating = bool(interview and interview.opening_gate)
        starter_pending = bool(interview and interview.starter_pending)
        if isinstance(frame, InputAudioRawFrame):
            self.serializer.release_inbound(frame)
            if frame.metadata.get("startup_audio_buffered") and not interview_gating:
                return
            if interview_gating:
                await self.detect_opening_interrupt(frame)
        if isinstance(frame, (VADUserStartedSpeakingFrame, VADUserStoppedSpeakingFrame)):
            call.audit_speech("speech_start" if isinstance(frame, VADUserStartedSpeakingFrame) else "speech_end")
            call.count("vad_started" if isinstance(frame, VADUserStartedSpeakingFrame) else "vad_stopped")
            if call.consent != "pending":
                if isinstance(frame, VADUserStartedSpeakingFrame):
                    call.performance.speech.setdefault("speech_start", time.perf_counter_ns() - int(frame.start_secs * 1e9))
                else:
                    call.performance.speech["speech_end"] = time.perf_counter_ns() - int(frame.stop_secs * 1e9)
        # Opening speech is handled here, before audio can reach model turn-taking.
        if (call.consent == "pending" or interview_gating or starter_pending or self.closing) and isinstance(frame, (
            InputAudioRawFrame, UserStartedSpeakingFrame, UserSpeakingFrame, UserStoppedSpeakingFrame,
            VADUserStartedSpeakingFrame, VADUserStoppedSpeakingFrame,
        )):
            if isinstance(frame, InputAudioRawFrame) and isinstance(self.buffer, InterviewAudioBuffer):
                # Opening audio is held out of the interview model but belongs
                # in the stereo recording once the notice has been delivered.
                await self.buffer.capture_inbound(frame)
            return
        if isinstance(frame, (UserStartedSpeakingFrame, UserSpeakingFrame, InterimTranscriptionFrame, TranscriptionFrame)):
            if call.consent != "pending" and not frame.metadata.get("before_consent"):
                call.last_customer_activity = time.monotonic()
        if isinstance(frame, UserStartedSpeakingFrame) and call.status in {"listening", "interrupted", "transcribing"}:
            call.stamp("user_speaking")
        if isinstance(frame, UserStoppedSpeakingFrame):
            if call.status in {"listening", "interrupted", "user_speaking"}:
                call.stamp("transcribing")
        discard = frame.metadata.get("sana_gate_discard")
        if "sana_gate_prompt" in frame.metadata and (
            not interview_gating or frame.metadata["sana_gate_prompt"] != interview.gate_prompt_id
        ):
            discard = "previous_gate"
        if not discard and frame.metadata.get("before_interview_prompt"):
            discard = "before_prompt"
        usable_gate_reply = bool(interview_gating and not discard and (
            interview.gate_question_heard or interview.gate_played_at is not None
            or (interview.phase == "availability" and frame.metadata.get("sana_availability_tail")
                and interview.availability_checkpoint is not None)
            or (interview.phase == "identity" and frame.metadata.get("sana_identity_tail")
                and interview.identity_window and interview.identity_window.checkpoint is not None)
        ))
        blocked = bool(call.consent == "pending" or interview_gating or starter_pending or discard
                       or frame.metadata.get("before_consent"))
        if isinstance(frame, InterimTranscriptionFrame):
            call.count("stt_interim_results")
            if discard in {"previous_gate", "unmapped_audio", "playback_echo"}:
                return
            if stops_recording(frame.text) or stops_recording(f"{self.control_phrase} {frame.text}"):
                frame.interruptible = False
                await self.stop_saving()
                return
            if usable_gate_reply:
                if observer := call.performance.phase_audit:
                    observer.gate(interview.gate_prompt_id, interview.phase, "first_interim", attempt=interview.gate_attempt)
                word_end = frame.metadata.get("sana_gate_word_end")
                if word_end is not None and (interview.phase != "availability" or word_end > interview.gate_consumed_word_end):
                    reply = interview.gate_reply
                    reply.observe_interim(word_end, time.monotonic())
                    if interview.phase == "recording":
                        reply.heard_qualification |= spoken_decision(frame.text) == "declined"
                    elif interview.phase == "identity":
                        reply.heard_qualification |= has_identity_qualification(normalized(frame.text))
                    else:
                        partial, reason = interview.classify_gate(frame.text)
                        if reason == "unknown_availability_duration":
                            if not reply.interim_duration_unresolved:
                                call.trace_opening("interim_evidence", reason="temporary_duration_unresolved")
                            reply.interim_duration_unresolved = True
                        elif partial in {"no", "unavailable"} or reason in AVAILABILITY_QUALIFICATIONS:
                            if not reply.heard_qualification:
                                call.trace_opening("interim_evidence", reason="availability_qualification")
                            position = frame.metadata.get("sana_gate_segment")
                            if normalized(frame.text) == "no" and position and len(reply.interim_refusals) < 64:
                                reply.interim_refusals[position] = frame.metadata.get("sana_gate_generation")
                            else:
                                reply.heard_qualification = True
            if blocked or self.closing:
                return
            if call.performance.phase_audit:
                call.performance.speech.setdefault("stt_first_interim", time.perf_counter_ns())
            call.trace_personal("stt_interim", text=frame.text[:2000], language=_language(frame))
            if call.status in {"listening", "interrupted"}:
                call.stamp("transcribing")
            if call.can_retain_transcript:
                call.interim = call.add_text("customer", frame.text, "interim", _language(frame))
        if isinstance(frame, TranscriptionFinalizedFrame):
            self.control_phrase = ""
            if discard:
                call.trace_opening("endpoint_discarded", reason=discard)
                return
            if interview_gating:
                if empty_end := frame.metadata.get("sana_gate_empty_end"):
                    call.trace_opening("empty_final", reason="provider_endpoint", words=0, stt_end_ms=round(empty_end * 1000))
                    if usable_gate_reply and empty_end > interview.gate_reply.empty_endpoint_end:
                        interview.gate_reply.empty_endpoint_end = empty_end
                        interview.gate_reply.empty_endpoint_at = time.monotonic()
                    return
                word_end = frame.metadata.get("sana_gate_word_end")
                call.trace_opening("endpoint_received", stt_end_ms=round(word_end * 1000) if word_end is not None else None)
                if usable_gate_reply and (
                    word_end is None or interview.gate_reply.endpoint_covers_reply(word_end)
                ):
                    await self.finish_interview_gate()
                return
            if call.consent == "pending":
                await self.finish_consent_phrase()
                return
        if isinstance(frame, TranscriptionFrame):
            call.count("stt_final_results")
            call.interim = None
            if discard in {"previous_gate", "unmapped_audio", "playback_echo"}:
                call.trace_opening("segment_discarded", reason=discard, words=len(frame.text.split()))
                self.control_phrase = ""
                return
            phrase = f"{self.control_phrase} {frame.text}".strip()
            self.control_phrase = "" if frame.finalized else phrase[-256:]
            clauses = opening_sentences(phrase) if interview and frame.finalized else ()
            actions = {item.kind for item in opening_controls(phrase)} if clauses else set()
            if "opt_out" not in actions and (stops_recording(frame.text) or stops_recording(phrase)
                                             or any(stops_recording(clause) for clause in clauses)):
                await self.stop_saving()
                return
            action = ("opt_out" if "opt_out" in actions or caller_action(phrase) == "opt_out" else
                      "end_call" if "end_call" in actions else caller_action(frame.text))
            if self.closing:
                if action == "opt_out":
                    await self.record_opt_out()
                return
            text = frame.text.strip()
            if interview_gating:
                word_end = frame.metadata.get("sana_gate_word_end", 0.0)
                position = frame.metadata.get("sana_gate_segment", (frame.id, 0))
                evidence = {"words": len(text.split()), "stt_end_ms": round(word_end * 1000) if word_end else None,
                            "audio_received_at": frame.metadata.get("sana_audio_received_at")}
                if not usable_gate_reply:
                    call.trace_opening("segment_discarded", reason="before_prompt", **evidence)
                else:
                    if (interview.phase == "availability" and text and not action and word_end
                            and interview.gate_reply.starts_separate_turn(position[0])):
                        self.separate_availability_reply(interview, interview.gate_reply, position[0])
                    if observer := call.performance.phase_audit:
                        observer.gate(interview.gate_prompt_id, interview.phase, "last_final",
                                      latest=True, attempt=interview.gate_attempt)
                    call.trace_opening("final_received", reason="provider_endpoint" if frame.finalized else "segment_final",
                                       **evidence)
            if text and not blocked:
                call.performance.speech["stt_final"] = time.perf_counter_ns()
                self.recovery_pending = False
                call.detected_language = self.detected.observe(frame.result)
            if interview and not action and re.match(r"^no[, ]+", text, re.I):
                action = caller_action(re.sub(r"^no[, ]+", "", text, flags=re.I))
            if interview and not action and re.fullmatch(r"(?:please )?(?:end|stop) (?:the |this )?interview[.!]?(?: please)?", text, re.I):
                action = "caller_ended"
            if interview and not blocked and action == "end_call" and frame.finalized and interview.candidate_finished(text):
                await self.close_interview("interview_candidate_finished", "Thanks for chatting with me today. Take care!")
                return
            if text and not blocked and call.can_retain_transcript:
                call.trace_personal("stt_final", text=text[:4000], language=_language(frame), finalized=int(frame.finalized))
                row = call.add_text("customer", text, "final", _language(frame))
                if interview and recognition_needs_review(frame):
                    row["recognition_needs_review"] = True
                call.transcript.append(row)
            if action == "pause_playback":
                if not blocked:
                    await self.broadcast_interruption()
                    call.stamp("listening")
                elif interview_gating or starter_pending:
                    call.trace_opening("reply_action", reason="caller_requested_pause")
                return
            if action:
                if self.closing:
                    return
                self.closing = True
                if interview:
                    interview.phase = "closing"
                    interview.starter_pending = False
                    interview.gate_prompt_id += 1
                    interview.gate_reply = InterviewGateReply()
                    interview.farewell_delivery = "queued"
                if action == "opt_out" and not await self.record_opt_out():
                    return
                self.serializer.closing_after_playback = True
                call.disconnect_reason = action
                goodbye = (
                    "I have recorded your request to receive no further calls. Goodbye."
                    if call.opted_out else "Thank you for your time. Goodbye."
                )
                if interview and call.opted_out:
                    goodbye = "I've noted your request. We won't call you again. Take care."
                if call.request.language == "ta":
                    goodbye = (
                        "இனி உங்களை அழைக்க வேண்டாம் என்ற உங்கள் கோரிக்கையைப் பதிவு செய்தேன். நன்றி."
                        if call.opted_out else "உங்கள் நேரத்திற்கு நன்றி. வணக்கம்."
                    )
                await self.broadcast_interruption()
                farewell = (TTSSpeakFrame(goodbye, append_to_context=False, text_type=SANA_CLOSING) if interview
                            else TTSSpeakFrame(goodbye, append_to_context=False))
                farewell.interruptible = False
                await self.speak(farewell)
                return
            if starter_pending:
                if text and not discard:
                    if frame.finalized and any(interview.retracts_identity(clause) for clause in opening_sentences(text)):
                        interview.identity = "unconfirmed"
                        interview.phase = "closing"
                        await self.stop_saving(announce=False)
                        await self.close_interview("candidate_identity_corrected",
                                                   "Thank you for letting me know. I'll end the call here. Goodbye.")
                        return
                    call.trace_opening("reply_action", reason="waiting_for_first_question")
                    if frame.finalized and self.starter_question:
                        request = analyze_candidate_turn(phrase, pending_question=self.starter_question)
                        answers = ["I'm here."] if request.connection_check else []
                        for question in request.questions:
                            if fact := interview_fact_question(question):
                                answers.append(interview.opening_answer(
                                    fact, elapsed=interview.elapsed(time.monotonic(), call.started_monotonic),
                                ))
                            else:
                                interview.remember_candidate_questions((question,))
                        if request.question_clarification:
                            answers.append(clarification_reply(normalized(request.question_clarification),
                                                               normalized(self.starter_question)))
                        if request.skip_requested:
                            interview.starter_pending = False
                            await self.broadcast_interruption()
                            frame.text = phrase
                            frame.finalized = True
                            await self.push_frame(frame, direction)
                        elif request.repeat_requested or request.connection_check:
                            await self.repeat_starter_question(" ".join(answers))
                        elif answers:
                            await self.speak(TTSSpeakFrame(" ".join(answers), append_to_context=False))
                return
            if blocked:
                call.count("stt_results_held_for_consent")
                if interview_gating:
                    if usable_gate_reply and text:
                        if word_end and word_end <= interview.gate_consumed_word_end:
                            call.trace_opening("segment_discarded", reason="reply_already_consumed")
                            return
                        reply = interview.gate_reply
                        if interview.phase == "availability":
                            speech_at = frame.metadata.get("sana_audio_received_at")
                            played_at = interview.gate_played_at
                            reply.began_before_question_ack |= played_at is None or (
                                speech_at is not None and speech_at < played_at)
                        low_confidence = recognition_needs_review(frame, gate=True)
                        if reply.segments.get(position) == text and (position in reply.uncertain_finals) != low_confidence:
                            call.trace_opening("confidence_revision", reason="needs_review" if low_confidence else "review_cleared")
                        if low_confidence:
                            best = frame.result.channel.alternatives[0]
                            source = "result" if best.confidence is not None and best.confidence < .65 else "word"
                            call.count(f"sana_{interview.phase}_low_confidence_{source}")
                        reply.early_answer |= bool(frame.metadata.get("sana_identity_early"))
                        reply.add_final(position, word_end, text, time.monotonic(),
                                        merge_cumulative=interview.gating, low_confidence=low_confidence,
                                        adverse_final=(lambda previous: self.adverse_availability(interview, previous))
                                        if interview.phase == "availability" else None,
                                        preserve_identity_qualifiers=interview.phase == "identity",
                                        generation=frame.metadata.get("sana_gate_generation"))
                        if frame.finalized and (not word_end or reply.endpoint_covers_reply(word_end)):
                            await self.finish_interview_gate()
                        elif frame.finalized and interview.phase == "availability":
                            call.trace_opening("decision_deferred", reason="unfinalized_availability_segment",
                                               stt_end_ms=round(reply.pending_word_end * 1000))
                    elif text:
                        question = interview.opening_question(text) if frame.finalized and interview.phase == "identity" else None
                        if question and not interview.gate_clarified:
                            await self.continue_opening((question,), question, clear_pending=True)
                        else:
                            call.count("sana_gate_early_transcripts")
                    return
                if call.consent == "pending" and call.recording_mode == "verbal_consent" and text:
                    phrase = f"{self.consent_phrase} {text}".strip()
                    self.consent_phrase = phrase if len(phrase) <= 256 else "Unclear response"
                    self.consent_phrase_started_early |= not call.consent_prompt_played or frame.metadata.get("before_disclosure", False)
                    if frame.finalized:
                        await self.finish_consent_phrase()
                return
            if interview and text and call.can_retain_transcript:
                interview.tracked_answer_turns = True
                interview.answer_segments.append(len(call.transcript))
        await self.push_frame(frame, direction)


def _language(frame: TranscriptionFrame | InterimTranscriptionFrame) -> str | None:
    return str(frame.language) if frame.language else None


def recognition_needs_review(frame: TranscriptionFrame, *, gate: bool = False) -> bool:
    if not isinstance(frame.result, ListenV1Results) or not frame.result.channel or not frame.result.channel.alternatives:
        return False
    best = frame.result.channel.alternatives[0]
    if best.confidence is not None and best.confidence < .65:
        return True
    return any(word.confidence is not None and word.confidence < (.65 if gate else .45)
               and (gate or len(word.word) >= 4) for word in (best.words or ()))


class ModelMonitor(FrameProcessor):
    def __init__(self, call: Conversation, input_monitor: InputMonitor):
        super().__init__()
        self.call = call
        self.input = input_monitor

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, (LLMFullResponseStartFrame, LLMTextFrame, LLMFullResponseEndFrame)):
            turn_id = frame.metadata.get("turn_id")
            turn = self.call.performance.turns.get(turn_id) if turn_id is not None else self.call.performance.active
            if not turn or turn.outcome != "active":
                if turn_id is not None:
                    self.call.count("stale_model_frames_discarded")
                return
            frame.metadata["turn_id"] = turn.id
            if turn.response_source == "application":
                if isinstance(frame, LLMFullResponseStartFrame):
                    self.call.count("sana_application_replies")
                await self.push_frame(frame, direction)
                return
            if isinstance(frame, LLMFullResponseStartFrame):
                turn.mark("gemini_started")
                self.call.count("gemini_turns_started")
                self.call.stamp("thinking")
            elif isinstance(frame, LLMTextFrame) and frame.text.strip() and "first_content_frame" not in turn.marks:
                turn.mark("first_content_frame")
                turn.mark("gemini_first_token")
                self.call.count("gemini_turns_with_text")
            elif isinstance(frame, LLMFullResponseEndFrame):
                if "gemini_first_token" not in turn.marks:
                    await self.input.recover("gemini_no_reply", turn)
                    return
                turn.mark("gemini_completed")
        await self.push_frame(frame, direction)


BACKCHANNEL = re.compile(r"(?:m+h+m+|m+\s+h+m+|uh\s*huh|hm+|mm+|சரி|ம்+)", re.IGNORECASE)
INTENT_MARKERS = frozenset({"no", "wait", "stop", "இல்லை", "வேண்டாம்", "நிறுத்துங்க", "illa"})


def normalize_turn_start(text: str) -> str:
    return " ".join(text.casefold().strip(" .,!?-–").replace("-", " ").split())


class CallerTurnStart(BaseUserTurnStartStrategy):
    def __init__(self, call: Conversation, writer: PlivoWrites, sana_vad: SanaPlaybackVAD | None = None):
        super().__init__()
        self.call = call
        self.writer = writer
        self.sana_vad = sana_vad
        self.backchannel_at: int | None = None

    async def process_frame(self, frame: Frame):
        if isinstance(frame, VADUserStartedSpeakingFrame):
            now_ns = time.perf_counter_ns()
            timing = self.call.performance.speech
            if now_ns - timing.get("vad_confirmed", 0) > 250_000_000:
                fast = self.sana_vad and self.sana_vad.fast_confirmation
                start_seconds = self.sana_vad.fast_start_seconds if fast else frame.start_secs
                timing["estimated_onset"] = now_ns - int(start_seconds * 1e9)
                timing["vad_confirmed"] = now_ns
                if fast:
                    self.call.count("sana_fast_playback_voice_starts")
            if self.writer.has_output() and self.backchannel_at and now_ns - self.backchannel_at < 300_000_000:
                self.call.count("backchannel_onsets_held")
                return
            await self.report_user_turn_started()
        elif isinstance(frame, (InterimTranscriptionFrame, TranscriptionFrame)):
            text = normalize_turn_start(frame.text)
            if not text:
                return
            if self.writer.has_output() and BACKCHANNEL.fullmatch(text):
                self.backchannel_at = time.perf_counter_ns()
                return
            self.backchannel_at = None
            if not self.writer.has_output() or text in INTENT_MARKERS or len(text.split()) >= 2 or isinstance(frame, TranscriptionFrame):
                await self.report_user_turn_started()


class ConversationUserContext(LLMUserAggregator):
    def __init__(self, writer: PlivoWrites, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.writer = writer
        self.evidence_message: dict | None = None

    def _get_context_frame(self) -> LLMContextFrame:
        frame = super()._get_context_frame()
        message = latest_caller_message(frame.context)
        frame.metadata["caller_message"] = message
        if message is not None and message is not self.evidence_message and (interview := self.writer.call.interview):
            frame.metadata["interview_transcript_segments"] = tuple(interview.answer_segments)
            interview.answer_segments.clear()
            self.evidence_message = message
        return frame

    async def broadcast_interruption(self):
        if not self.writer.serializer.closing_after_playback and self.writer.interrupt():
            await super().broadcast_interruption()

    async def _handle_transcription(self, frame: TranscriptionFrame):
        if self.writer.has_output() and BACKCHANNEL.fullmatch(normalize_turn_start(frame.text)):
            return
        await super()._handle_transcription(frame)


SANA_STT_FINAL_GRACE_SECONDS = .15


class DeepgramTurnStop(TurnAnalyzerUserTurnStopStrategy):
    """Give the last recognized segment its endpointing window before falling back."""

    def __init__(self, *, endpointing_ms: int, final_grace_seconds: float = 0, **kwargs):
        super().__init__(**kwargs)
        self.endpointing_seconds = endpointing_ms / 1000
        self.final_grace_seconds = final_grace_seconds
        self.segment_deadline = 0.0

    async def process_frame(self, frame: Frame):
        await super().process_frame(frame)
        if isinstance(frame, STTMetadataFrame):
            # The timed fallback committed 80 ms before the late final in the
            # Sana baseline. Provider-finalized turns still commit immediately.
            self._stt_timeout += self.final_grace_seconds

    async def _discard_pending_end_of_turn(self):
        self.segment_deadline = 0.0
        await super()._discard_pending_end_of_turn()

    async def _handle_transcription(self, frame: TranscriptionFrame):
        if self.final_grace_seconds and frame.finalized and self._turn_complete:
            # The finalized callback can reset the aggregator synchronously.
            # Avoid letting the no-VAD fallback re-arm itself after that commit.
            self._text = frame.text
            await self._handle_transcription_finalized()
            return
        if not frame.finalized:
            self.segment_deadline = time.monotonic() + self.endpointing_seconds
            # Pipecat normally commits a segment that arrives after its VAD-based
            # timeout. A Deepgram final segment can still be mid-utterance.
            self._timeout_expired = False
        await super()._handle_transcription(frame)
        if not frame.finalized:
            await self._maybe_report_user_turn_stopped()

    async def _maybe_report_user_turn_stopped(self):
        if self.final_grace_seconds and self._vad_user_speaking:
            return  # A provider endpoint or analyzer result can arrive during continuing speech.
        remaining = self.segment_deadline - time.monotonic()
        if not self._transcript_finalized and self._turn_complete and remaining > 0:
            if self._timeout_task is None:
                self._timeout_task = self.task_manager.create_task(
                    self._timeout_handler(remaining), f"{self}::_segment_timeout",
                )
            return
        await super()._maybe_report_user_turn_stopped()


class TurnInput(FrameProcessor):
    def __init__(self, call: Conversation, writer: PlivoWrites | None = None, *, opening_context: bool = False,
                 input_monitor: InputMonitor | None = None):
        super().__init__()
        self.call = call
        self.writer = writer
        self.opening_context = opening_context
        self.last_user_message = None
        self.input_monitor = input_monitor

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, InterruptionFrame):
            if not self.writer and self.call.performance.finish("cancelled", "interrupted"):
                self.call.interruptions += 1
                self.call.stamp("interrupted")
        elif isinstance(frame, LLMContextFrame):
            if frame.speculation or self.call.stop.is_set():
                return
            if self.call.interview and (self.call.interview.starter_pending or
                    self.call.interview.phase not in {"background", "skills", "requirements", "candidate_questions"}):
                return
            latest_user = frame.metadata.pop("caller_message", None) or latest_caller_message(frame.context)
            pending = next((message for message in reversed(frame.context.get_messages())
                            if message is latest_user or message is self.last_user_message), None)
            if pending is None or pending is self.last_user_message:
                self.call.count("duplicate_context_frames")
                return
            self.last_user_message = latest_user
            caller_text = latest_user.get("content")
            if (self.input_monitor and self.call.interview and isinstance(caller_text, str)
                    and self.call.interview.candidate_finished(caller_text)):
                await self.input_monitor.close_interview("interview_candidate_finished",
                                                         "Thanks for chatting with me today. Take care!")
                return
            turn = self.call.performance.begin()
            if self.writer:
                turn.generation = self.writer.generation
            turn.user_message_id = id(latest_user)
            frame.metadata["turn_id"] = turn.id
            frame.context = prepare_caller_turn(self.call, frame.context, latest_user, opening_context=self.opening_context,
                                                transcript_segments=frame.metadata.pop("interview_transcript_segments", ()))
        await self.push_frame(frame, direction)


class AudioBacklog:
    """Cap PCM between synthesis and the paced output transport at two seconds."""

    def __init__(self):
        self.size = 0
        self.generation = 0
        self.changed = asyncio.Condition()

    async def reserve(self, size: int, turn: VoiceTurn | None, generation: int = 0) -> bool:
        try:
            async with asyncio.timeout(3), self.changed:
                self._advance(generation)
                await self.changed.wait_for(lambda: generation != self.generation or self.size + size <= RATE * 4
                                            or (turn and turn.outcome != "active"))
                if generation != self.generation or (turn and turn.outcome != "active"):
                    return False
                self.size += size
                return True
        except TimeoutError as exc:
            raise OutputBackpressure("The voice playback queue stopped draining.") from exc

    async def release(self, size: int, generation: int = 0):
        async with self.changed:
            if generation == self.generation:
                self.size = max(0, self.size - size)
                self.changed.notify_all()

    async def reset(self, generation: int):
        async with self.changed:
            self._advance(generation)

    def _advance(self, generation: int):
        if generation > self.generation:
            self.generation = generation
            self.size = 0
            self.changed.notify_all()


class OutputBackpressure(Exception):
    pass


class ConsentAudioBuffer(AudioBufferProcessor):
    async def _process_recording(self, frame: Frame):
        if isinstance(frame, (InputAudioRawFrame, OutputAudioRawFrame)) and frame.metadata.get("before_consent"):
            return
        await super()._process_recording(frame)


class InterviewAudioBuffer(ConsentAudioBuffer):
    def __init__(self, call: Conversation):
        super().__init__(sample_rate=RATE, num_channels=2)
        self.call = call
        self.timeline: StereoRecording | None = None

    async def start_recording(self):
        if self.timeline is None:
            self.timeline = StereoRecording(time.perf_counter_ns(), RATE)
        await super().start_recording()

    async def _process_recording(self, frame: Frame):
        if isinstance(frame, InputAudioRawFrame):
            await self.capture_inbound(frame)
            return
        if not self.timeline or self.call.consent != "granted" or frame.metadata.get("before_consent"):
            return
        if isinstance(frame, OutputAudioRawFrame) and (stamp := frame.metadata.get("outbound_sent_ns")) is not None:
            self.timeline.add(await self._resample_output_audio(frame), stamp, outbound=True,
                              generation=frame.metadata.get(PLAYBACK_GENERATION))

    async def capture_inbound(self, frame: InputAudioRawFrame):
        timeline = self.timeline
        stamp = frame.metadata.get("inbound_received_ns")
        if timeline is None or self.call.consent != "granted" or frame.metadata.get("before_consent") or stamp is None:
            return
        audio = await self._resample_input_audio(frame)
        if self.timeline is timeline and self.call.consent == "granted":
            timeline.add(audio, stamp, outbound=False)

    async def stop_recording(self):
        timeline, self.timeline = self.timeline, None
        if timeline is not None and self.call.consent == "granted":
            audio = timeline.finish(self.call.ended_ns or time.perf_counter_ns())
            if audio:
                await self._call_event_handler("on_audio_data", audio, RATE, 2)
        await super().stop_recording()


class OutputMonitor(FrameProcessor):
    def __init__(self, call: Conversation, serializer: TrackedPlivoSerializer, websocket: PlivoWrites,
                 input_monitor: InputMonitor, backlog: AudioBacklog):
        super().__init__()
        self.call = call
        self.serializer = serializer
        self.websocket = websocket
        self.input_monitor = input_monitor
        self.backlog = backlog
        self.text: list[str] = []
        self.has_audio = False
        self.is_disclosure = False
        self.fixed_source: str | None = None
        self.output_turn: VoiceTurn | None = None
        self.generation = websocket.generation
        self.activity = time.monotonic()

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        call = self.call
        if isinstance(frame, OutputAudioRawFrame):
            frame.metadata["before_consent"] = call.consent != "granted"
        frame_generation = frame.metadata.get(PLAYBACK_GENERATION)
        if frame_generation is not None and frame_generation != self.websocket.generation:
            # In-flight media that already made it onto the wire can still feed the recording.
            if isinstance(frame, OutputAudioRawFrame):
                await self.push_frame(frame, direction)
            return
        if (prompt_id := frame.metadata.get(OPENING_PROMPT_ID)) is not None and (
            call.interview and prompt_id != call.interview.gate_prompt_id
        ):
            if isinstance(frame, TTSAudioRawFrame):
                await self.backlog.release(len(frame.audio), self.generation)
            return
        if isinstance(frame, InterruptionFrame):
            if call.consent == "pending" and not (self.input_monitor.closing or call.interview):
                return
            if self.generation != self.websocket.generation:
                self.text.clear()
                self.has_audio = self.is_disclosure = False
                self.fixed_source = None
                self.output_turn = None
                await self.backlog.reset(self.websocket.generation)
            if call.status == "interrupted":
                call.stamp("listening")
        elif isinstance(frame, MetricsFrame):
            for metric in frame.data:
                processor = metric.processor.lower()
                if isinstance(metric, TTFBMetricsData):
                    if "deepgram" in processor:
                        source = "deepgram_tts" if "tts" in processor else "deepgram_stt"
                    else:
                        source = "google" if "google" in processor else None
                    if source:
                        call.metrics.setdefault(f"{source}_sdk_ttfb_seconds", []).append(round(metric.value, 3))
                elif isinstance(metric, LLMUsageMetricsData):
                    for name in ("prompt_tokens", "completion_tokens", "total_tokens"):
                        value = getattr(metric.value, name, None)
                        if value is not None:
                            call.metrics.setdefault(f"llm_{name}", []).append(value)
                elif isinstance(metric, TTSUsageMetricsData):
                    call.metrics.setdefault("tts_characters", []).append(metric.value)
        elif isinstance(frame, TTSStartedFrame):
            self.generation = self.websocket.generation
            self.output_turn = call.performance.turns.get(frame.metadata.get("turn_id"))
            self.text.clear()
            self.has_audio = self.is_disclosure = False
            self.fixed_source = None
        elif isinstance(frame, TTSAudioRawFrame):
            await self.backlog.release(len(frame.audio), self.generation)
            if self.output_turn and self.output_turn.outcome != "active":
                await self.push_frame(frame, direction)
                return
            if not self.has_audio:
                self.has_audio = True
                call.count("tts_utterances_synthesized")
                call.trace_opening("prompt_first_audio", generation=self.generation)
                if call.consent != "pending" or self.input_monitor.closing:
                    call.stamp("speaking")
        elif isinstance(frame, TTSTextFrame):
            if self.output_turn and self.output_turn.outcome != "active":
                return
            self.text.append(frame.text)
            if frame.text_type == CONSENT_PROMPT:
                self.is_disclosure = True
            if frame.text_type in {CONSENT_PROMPT, "opening", "recovery", SANA_QUESTION, SANA_CLOSING,
                                  OPENING_INTRO_ANSWER, *SANA_OPENING_SOURCES}:
                self.fixed_source = frame.text_type
        elif isinstance(frame, TTSStoppedFrame):
            frame_turn = call.performance.turns.get(frame.metadata.get("turn_id"))
            if frame_turn and frame_turn.outcome != "active":
                return
            if call.consent != "pending" and call.status == "speaking":
                call.stamp("listening")
            self.activity = time.monotonic()
            # The output transport forwards this after writing the queued audio.
            # Plivo acknowledges the checkpoint after the handset playback queue drains.
            text = " ".join(" ".join(self.text).split())
            self.text.clear()
            if self.has_audio and text:
                name = uuid4().hex
                retain = call.can_retain_transcript and not self.is_disclosure
                item = call.add_text("assistant", text, "played") if retain else {}
                item["_retain"] = retain
                item["_disclosure"] = self.is_disclosure
                item["_fixed_source"] = self.fixed_source
                item["_closing"] = self.fixed_source == SANA_CLOSING if call.interview else self.serializer.closing_after_playback
                item["_turn_id"] = self.output_turn.id if self.output_turn else None
                if self.call.speech_audit is not None:
                    item["_audit_text"] = text[:2000]
                if self.output_turn:
                    item["_context_text"] = text
                    self.output_turn.checkpoint_id = name
                    if (question_id := self.output_turn.interviewer_question_id) is not None:
                        item[INTERVIEW_QUESTION_ID] = question_id
                elif self.fixed_source == SANA_QUESTION:
                    item["_context_text"] = text
                    if call.interview and call.interview.outstanding_question:
                        item[INTERVIEW_QUESTION_ID] = call.interview.outstanding_question.id
                item["_sent_at"] = time.monotonic()
                item["_generation"] = self.generation
                if observer := call.performance.phase_audit:
                    audit_id = frame.metadata.get(AUDIT_RESPONSE_ID)
                    item["_audit_response_id"] = audit_id
                if (prompt_id := frame.metadata.get(OPENING_PROMPT_ID)) is not None:
                    item["_prompt_id"] = prompt_id
                    call.trace_opening("prompt_last_audio", generation=self.generation)
                if self.output_turn:
                    self.output_turn.mark("synthesis_finished")
                checkpoint_turn = self.output_turn
                self.serializer.pending[name] = item
                interview = call.interview
                availability_checkpoint = None
                identity_checkpoint = None
                identity = interview.identity_window if interview and interview.phase == "identity" else None
                if identity and self.fixed_source == SANA_IDENTITY and item.get("_prompt_id") == interview.gate_prompt_id:
                    identity_checkpoint = (item["_sent_at"], self.generation)
                    identity.checkpoint = identity_checkpoint
                if (interview and interview.phase == "availability" and self.fixed_source == SANA_PERMISSION
                        and item.get("_prompt_id") == interview.gate_prompt_id):
                    availability_checkpoint = (item["_sent_at"], self.generation)
                    interview.availability_checkpoint = availability_checkpoint
                if await self.websocket.send_json({"event": "checkpoint", "streamId": call.stream_id, "name": name},
                                                  generation=self.generation):
                    call.count("playback_checkpoints_sent")
                    if observer:
                        observer.response(audit_id, "checkpoint_sent")
                    if checkpoint_turn:
                        checkpoint_turn.mark("checkpoint_sent")
                    if item.get("_closing") and interview and interview.farewell_delivery == "queued":
                        interview.farewell_delivery = "sent"
                    if "_prompt_id" in item:
                        call.trace_opening("prompt_checkpoint_sent", generation=self.generation)
                    if self.is_disclosure:
                        self.serializer.disclosure_sent_at = time.monotonic()
                else:
                    self.serializer.pending.pop(name, None)
                    if availability_checkpoint is not None and interview.availability_checkpoint == availability_checkpoint:
                        interview.availability_checkpoint = None
                    if identity_checkpoint is not None and identity.checkpoint == identity_checkpoint:
                        identity.checkpoint = None
            elif self.output_turn:
                await self.input_monitor.recover("reply_without_audio", self.output_turn)
            self.has_audio = self.is_disclosure = False
            self.fixed_source = None
            self.output_turn = None
        await self.push_frame(frame, direction)


def build_stt(settings: Settings, call: Conversation) -> ConversationDeepgramSTT:
    assert settings.deepgram_api_key
    recognition = Recognition(call.request.recognition_profile or settings.stt_default_profile,
                              call.request.vocabulary_group or settings.stt_default_vocabulary)
    call.recognition = recognition.public(settings)
    terms = ()
    if call.interview and settings.sana_technical_keyterms:
        application = call.interview.application
        terms = technical_keyterms("\n".join(entry.requirement for entry in call.interview.requirements),
                                   interview_reference(application.job_description),
                                   interview_reference(application.resume_text))
    if call.interview and settings.sana_name_keyterm:
        # Opt-in: the candidate's name helps the recognizer hear the identity reply.
        names = tuple(part for part in spoken_candidate_name(call.interview.application.candidate_name).split()
                      if len(part) >= 3)
        terms = tuple(dict.fromkeys((*names, *terms)))
    stt_options = recognition.provider_options(settings, interview_terms=terms)
    if call.interview:
        call.recognition["interview_keyterms_count"] = len(terms) if settings.deepgram_model.startswith("nova-3") else 0
    service = dict(
        api_key=settings.deepgram_api_key.get_secret_value(), base_url=settings.deepgram_ws_url.removesuffix("/v1/listen"),
        sample_rate=RATE, mip_opt_out=True, ttfs_p99_latency=1.0,
        measure_audio=settings.stt_audio_diagnostics_enabled,
        settings=DeepgramSTTService.Settings(**stt_options),
    )
    choice = call.voice_options.get("stt", "deepgram")
    if choice != "deepgram":
        from app.voice.bridge_stt import build_bridge_stt

        call.recognition["provider"] = choice
        return build_bridge_stt(settings, call, choice, service)
    return ConversationDeepgramSTT(call, **service)


def build_services(settings: Settings, call: Conversation, speech: FluxSpeech):
    return build_stt(settings, call), build_gemini(settings, call), DeepgramFluxTTSService(settings, speech, call)


def build_gemini(settings: Settings, call: Conversation) -> ConversationGemini:
    assert settings.gemini_api_key
    level, source = settings.gemini_thinking()
    model = call.voice_options.get("llm_model") or settings.gemini_model
    if model != settings.gemini_model:
        source = "pipecat_default"  # The configured thinking level belongs to the configured model.
    thinking = None
    if source == "configured":
        thinking = GoogleThinkingConfig(thinking_level=level)
    elif source != "provider_default" and model.startswith("gemini-2.5-"):
        thinking = GoogleThinkingConfig(thinking_budget=0)
    instruction = (SANA_SYSTEM_PROMPT if call.interview else
                   system_instruction(call.request, opening_context=settings.cascade_opening_context_enabled))
    call.prompt_fingerprint = sha256(instruction.encode("utf-8")).hexdigest()[:16]
    return ConversationGemini(
        call, settings.provider_timeout_seconds, opening_context=settings.cascade_opening_context_enabled,
        api_key=settings.gemini_api_key.get_secret_value(),
        settings=GoogleLLMService.Settings(
            model=model, system_instruction=instruction, temperature=settings.gemini_temperature,
            max_tokens=settings.gemini_max_output_tokens, use_provider_thinking_default=source == "provider_default",
            **({"thinking": thinking} if thinking else {}),
        ),
    )


def welcome(call: Conversation) -> str:
    greeting = call.request.welcome_message.strip()
    opening = spoken_opening(call.request)
    tamil = call.request.language in {"ta", "mixed"}
    processing = ("உங்களுக்குப் பதில் சொல்ல, பேசுறதை உடனுக்குடன் எழுத்தா மாற்றுவேன்." if tamil else
                  "Your speech is transcribed live so I can respond.")
    question = "என்ன கேட்க விரும்புறீங்க?" if tamil else "What would you like to ask me?"
    return f"{opening} {processing} {question if greeting in DEFAULT_GREETINGS else greeting}"


async def run_pipeline(websocket: WebSocket, manager: Conversations, call: Conversation) -> None:
    settings = manager.settings
    if call.interview and settings.sana_performance_trace_enabled:
        call.performance.phase_audit = VoicePhaseAudit(call.performance.epoch)
    serializer = TrackedPlivoSerializer(call)
    ws = PlivoWrites(websocket, serializer)
    fast_sana_playback = bool(call.interview and (settings.sana_fast_playback_interruption or call.interview.personal_test))
    output_chunks = 2 if fast_sana_playback else 4
    if call.interview:
        call.diagnostics["sana_fast_playback_interruption_enabled"] = int(fast_sana_playback)
        call.diagnostics["sana_playback_packet_ms"] = output_chunks * 10
    transport = PlivoTransport(ws, FastAPIWebsocketParams(
        audio_in_enabled=True, audio_out_enabled=True, audio_in_sample_rate=RATE,
        audio_out_sample_rate=RATE, add_wav_header=False, serializer=serializer, allowed_origins=[],
        audio_out_10ms_chunks=output_chunks,
    ))
    buffer = (InterviewAudioBuffer(call) if call.interview else
              ConsentAudioBuffer(sample_rate=RATE, num_channels=2, buffer_size=RATE * 4 * 10))

    @buffer.event_handler("on_audio_data")
    async def on_audio_data(_buffer, audio: bytes, _sample_rate: int, _channels: int):
        if call.record_audio and call.consent == "granted":
            call.audio.append(audio)

    input_monitor = InputMonitor(call, serializer, manager, buffer)
    serializer.on_disclosure_played = input_monitor.on_disclosure_played
    backlog = AudioBacklog()
    output_monitor = OutputMonitor(call, serializer, ws, input_monitor, backlog)
    async with FluxSpeech(settings, count=call.count) as speech:
        stt, llm, tts = build_services(settings, call, speech)
        input_monitor.stt = stt
        if isinstance(tts, DeepgramFluxTTSService):
            tts.backlog = backlog
            tts.playout = ws
            tts.recover_turn = input_monitor.recover
        vad_params = VADParams(start_secs=0.16, stop_secs=settings.stt_vad_stop_seconds)
        interview = call.interview
        sana_vad = SanaPlaybackVAD(sample_rate=RATE, params=vad_params, playback_active=lambda: bool(
            interview and not serializer.closing_after_playback and not call.stop.is_set() and serializer.has_queued_audio
        )) if fast_sana_playback else None
        input_monitor.opening_vad = sana_vad
        user_context = ConversationUserContext(ws, serializer.context, params=LLMUserAggregatorParams(
            vad_analyzer=sana_vad or SileroVADAnalyzer(sample_rate=RATE, params=vad_params),
            user_turn_strategies=UserTurnStrategies(
                start=[CallerTurnStart(call, ws, sana_vad)],
                stop=[DeepgramTurnStop(endpointing_ms=settings.stt_endpointing_ms,
                                       final_grace_seconds=SANA_STT_FINAL_GRACE_SECONDS if call.interview else 0,
                                       turn_analyzer=LocalSmartTurnAnalyzerV3(
                    params=SmartTurnParams(stop_secs=settings.stt_turn_stop_seconds),
                ))],
            ),
            user_turn_stop_timeout=settings.stt_turn_timeout_seconds, empty_user_turn=None,
        ))
        turn_input = TurnInput(call, ws, opening_context=settings.cascade_opening_context_enabled, input_monitor=input_monitor)
        worker = PipelineWorker(Pipeline([
            transport.input(), stt, input_monitor, user_context, turn_input, llm, ModelMonitor(call, input_monitor), tts,
            transport.output(), output_monitor, buffer,
        ]), params=PipelineParams(
            audio_in_sample_rate=RATE, audio_out_sample_rate=RATE, enable_metrics=True, enable_usage_metrics=True,
        ), enable_rtvi=False, conversation_id=call.id, idle_timeout_secs=None, check_dangling_tasks=False,
            setup_timeout_secs=settings.provider_timeout_seconds)
        input_monitor.worker = worker

        @worker.event_handler("on_pipeline_started")
        async def pipeline_started(_worker, _frame):
            if call.stop.is_set():
                return
            if isinstance(stt, ConversationDeepgramSTT) and not stt.streaming_connected:
                record_failure(call, "Deepgram speech recognition", "The live transcription connection did not initialize.")
                call.end("voice_startup_failed")
                return
            call.last_customer_activity = time.monotonic()
            serializer.last_media_at = call.last_customer_activity
            call.diagnostics["voice_startup_ms"] = round(
                (call.last_customer_activity - (call.started_monotonic or call.created_monotonic)) * 1000)
            await input_monitor.play_welcome()
            await serializer.start_audio(transport.input().push_audio_frame)

        @worker.event_handler("on_setup_timeout")
        async def setup_timed_out(_worker):
            if call.stop.is_set():
                return
            if isinstance(stt, ConversationDeepgramSTT) and not stt.streaming_connected:
                record_failure(call, "Deepgram speech recognition", "The live transcription connection timed out during startup.")
            else:
                record_failure(call, "Voice pipeline", "The voice pipeline timed out during startup.")
            call.end("voice_startup_timeout")

        @user_context.event_handler("on_user_turn_stopped")
        async def user_turn_stopped(_aggregator, _strategy, message):
            if message.content:
                call.count("user_turns_completed")
            elif call.status in {"transcribing", "user_speaking"}:
                call.stamp("listening")

        @transport.event_handler("on_client_disconnected")
        async def disconnected(_transport, _websocket):
            call.stop.set()
            serializer.close_audio()

        components = {
            stt: "Deepgram speech recognition", llm: "Google Gemini", tts: "Deepgram text-to-speech",
            transport.input(): "Plivo media stream", transport.output(): "Plivo media stream",
        }

        @worker.event_handler("on_pipeline_error")
        async def on_pipeline_error(_worker, frame):
            turn = call.performance.turns.get(frame.metadata.get("turn_id"))
            if turn and turn.outcome == "cancelled":
                call.count("ignored_cancelled_provider_events")
                return
            if isinstance(frame.exception, OutputBackpressure):
                record_failure(call, "Plivo media stream", str(frame.exception), exception=frame.exception)
                call.end("audio_backpressure")
                return
            turn = turn or call.performance.active
            if (frame.processor is llm and frame.error == "LLM completion timeout" and turn
                    and "first_phrase" not in turn.marks):
                await input_monitor.recover("gemini_timeout", turn)
                return
            if frame.fatal or isinstance(frame.exception, DeepgramSpeechError) or re.search(
                r"service|api|connect|error", frame.error, re.IGNORECASE,
            ):
                component = components.get(frame.processor, "Voice pipeline")
                record_failure(
                    call, component, pipeline_failure_message(frame),
                    origin=type(frame.processor).__name__, exception=frame.exception,
                )
                call.end("pipeline_failure")

        runner = WorkerRunner(handle_sigint=False, check_dangling_tasks=False)
        await runner.add_workers(worker)
        run = asyncio.create_task(runner.run())
        try:
            prompted_quiet_since = None
            closing_started = None
            while not call.stop.is_set() and not run.done():
                now = time.monotonic()
                serializer.expire_playback(now)
                if serializer.accepting_audio and now - serializer.last_media_at > settings.provider_timeout_seconds:
                    record_failure(call, "Plivo media stream", "Inbound audio stopped arriving. Check the media link.")
                    call.end("media_timeout")
                    break
                if input_monitor.closing:
                    closing_started = closing_started or now
                    if serializer.closing_played.is_set() or now - closing_started > 9:
                        await manager.hangup(call)
                        call.end(call.disconnect_reason or "assistant_ended")
                        break
                elif serializer.accepting_audio and call.interview and call.interview.gating:
                    await input_monitor.check_interview_gate(now)
                elif serializer.accepting_audio and call.consent == "pending":
                    await input_monitor.check_consent_timeout(now, settings)
                elif serializer.accepting_audio:
                    if interview := call.interview:
                        await input_monitor.check_starter_playback(now)
                        if input_monitor.closing:
                            continue
                        elapsed = interview.elapsed(now, call.started_monotonic)
                        if interview.outstanding_question is None:
                            interview.advance(elapsed)
                        provider_start = call.answered_monotonic or call.started_monotonic or now
                        closing_reserve = now >= provider_start + call.max_seconds - 12
                        idle = (call.status == "listening" and not call.performance.active
                                and not ws.output_pending and not serializer.has_queued_audio)
                        if closing_reserve or (elapsed >= interview.target_seconds and idle):
                            await input_monitor.close_interview("interview_target_reached",
                                                               "We're out of time for today. Thanks for chatting with me. Take care!")
                            continue
                    speech_end = call.performance.speech.get("speech_end")
                    if (call.status in {"user_speaking", "transcribing"} and speech_end
                            and time.perf_counter_ns() - speech_end > settings.stt_turn_timeout_seconds * 1e9
                            and call.performance.speech.get("stt_final", 0) < speech_end):
                        call.performance.speech.clear()
                        await input_monitor.recover("stt_finalization_timeout")
                    if prompted_quiet_since is not None and call.last_customer_activity > prompted_quiet_since:
                        prompted_quiet_since = None
                    quiet_since = prompted_quiet_since if prompted_quiet_since is not None else max(
                        call.last_customer_activity, output_monitor.activity,
                    )
                    if call.status not in {"speaking", "thinking"} or prompted_quiet_since is not None:
                        idle = now - quiet_since
                        idle_limit = max(55, settings.silence_hangup_seconds) if call.interview else settings.silence_hangup_seconds
                        prompt_limit = max(18, settings.silence_check_seconds) if call.interview else settings.silence_check_seconds
                        if idle >= idle_limit:
                            await manager.hangup(call)
                            call.end("silence_timeout")
                            break
                        if idle >= prompt_limit and prompted_quiet_since is None:
                            prompted_quiet_since = quiet_since
                            prompt = "Are you still there?" if call.request.language != "ta" else "நீங்கள் இன்னும் அழைப்பில் இருக்கிறீர்களா?"
                            await input_monitor.speak(TTSSpeakFrame(prompt))
                wake_at = time.monotonic() + 0.25
                try:
                    await asyncio.wait_for(call.stop.wait(), timeout=0.25)
                except TimeoutError:
                    lag = round(max(0.0, time.monotonic() - wake_at) * 1000)
                    call.diagnostics["event_loop_lag_ms_max"] = max(lag, call.diagnostics.get("event_loop_lag_ms_max", 0))
        finally:
            serializer.close_audio()
            with CancelScope(shield=True):
                try:
                    async with asyncio.timeout(10):
                        if not run.done():
                            await runner.cancel(reason=call.disconnect_reason or "media_disconnected")
                        await asyncio.shield(run)
                except TimeoutError as exc:
                    run.cancel()
                    await asyncio.gather(run, return_exceptions=True)
                    record_failure(call, "Voice pipeline", "The media worker did not finish shutting down in time.", exception=exc)
                    call.end("worker_shutdown_timeout")
                finally:
                    await ws.settle_clear()
                    await buffer.stop_recording()
