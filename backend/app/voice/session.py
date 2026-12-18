"""Conversation lifecycle and the data the operator is allowed to see."""

from __future__ import annotations

import asyncio
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from app.services.phone import mask_number
from app.voice.audio_quality import InboundAudioLevels
from app.voice.interview import InterviewState
from app.voice.performance import VoicePerformance
from app.voice.prompts import (
    BASELINE_PROMPT as DEFAULT_PROMPT,
    DEFAULT_AGENT_NAME,
    DEFAULT_COMPANY_NAME,
    DEFAULT_PROMPT_VERSION,
    PromptProfile,
    PromptVersion,
)
from app.voice.recognition import ConversationLanguage, RecognitionProfile, VocabularyGroup

LEGACY_DEFAULT_GREETING = "Hello, I'm Aira, an AI voice assistant from AiraLexo. This is a conversational AI test."
DEFAULT_GREETING = "Hi, I'm Aira, AiraLexo's AI voice assistant. I'm calling to introduce myself. What would you like to ask me?"
DEFAULT_GREETINGS = frozenset({LEGACY_DEFAULT_GREETING, DEFAULT_GREETING})

RecordingMode = Literal["disabled", "prior_consent", "verbal_consent"]
OpeningPlayback = Literal["not_started", "queued", "confirmed", "interrupted", "unconfirmed"]


class ConversationRequest(BaseModel):
    to: str = Field(max_length=40)
    agent_name: str = Field(default=DEFAULT_AGENT_NAME, min_length=1, max_length=50)
    company_name: str = Field(default=DEFAULT_COMPANY_NAME, min_length=1, max_length=100)
    prompt_version: PromptVersion = DEFAULT_PROMPT_VERSION
    prompt_profile: PromptProfile = "general"
    conversation_objective: str | None = Field(default=None, max_length=600)
    call_purpose: str | None = Field(default=None, max_length=240)
    speaking_style: str | None = Field(default=None, max_length=200)
    business_instructions: str = Field(default="", max_length=6000)
    business_knowledge: str = Field(default="", max_length=3000)
    system_prompt: str = Field(default=DEFAULT_PROMPT, min_length=1, max_length=6000)
    welcome_message: str = Field(default=DEFAULT_GREETING, min_length=1, max_length=500)
    language: ConversationLanguage = "en"
    recognition_profile: RecognitionProfile | None = None
    vocabulary_group: VocabularyGroup | None = None
    recording: bool = False
    recording_mode: RecordingMode | None = None
    max_duration_seconds: int | None = Field(default=None, ge=30, le=900)


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


@dataclass
class Conversation:
    request: ConversationRequest
    max_seconds: int
    record_audio: bool
    retain_transcript: bool
    id: str = field(default_factory=lambda: str(uuid4()))
    created_at: str = field(default_factory=now)
    created_monotonic: float = field(default_factory=time.monotonic)
    started_at: str | None = None
    ended_at: str | None = None
    started_monotonic: float | None = None
    answered_monotonic: float | None = None
    ended_monotonic: float | None = None
    ended_ns: int | None = None
    last_customer_activity: float = field(default_factory=time.monotonic)
    duration_seconds: float | None = None
    request_id: str | None = None
    call_uuid: str | None = None
    stream_id: str | None = None
    stream_claimed: bool = False
    stream_closed: bool = False
    submitted_to_provider: bool = False
    provider_finished: bool = False
    provider_hangup_code: int | None = None
    provider_hangup_name: str | None = None
    status: str = "submitted"
    disconnect_reason: str | None = None
    recording_mode: RecordingMode = "disabled"
    prior_consent_at: str | None = None
    consent: str = "not_requested"
    recording_authorized_at: str | None = None
    recording_withdrawn_at: str | None = None
    consent_prompt_played: bool = False
    opening_playback: OpeningPlayback = "not_started"
    preferred_language: ConversationLanguage | None = None
    transcript: list[dict] = field(default_factory=list)
    interim: dict | None = None
    events: list[dict] = field(default_factory=list)
    metrics: dict[str, list[float]] = field(default_factory=dict)
    diagnostics: dict[str, int] = field(default_factory=dict)
    speech_audit: deque[dict] | None = field(default=None, repr=False)
    performance: VoicePerformance = field(default_factory=VoicePerformance)
    prompt_fingerprint: str | None = None
    recognition: dict | None = None
    detected_language: str | None = None
    inbound_levels: InboundAudioLevels = field(default_factory=InboundAudioLevels)
    audio: list[bytes] = field(default_factory=list)
    recording_status: str = "not_requested"
    recording_duration: float | None = None
    transcript_status: str = "not_requested"
    extraction: dict | None = None
    opted_out: bool = False
    interruptions: int = 0
    error: str | None = None
    error_component: str | None = None
    stop: asyncio.Event = field(default_factory=asyncio.Event)
    deadline_task: asyncio.Task | None = None
    finalization_task: asyncio.Task | None = None
    interview: InterviewState | None = None
    interview_report: dict | None = None
    opening_evidence: list[dict] = field(default_factory=list)
    personal_trace: list[dict] = field(default_factory=list, repr=False)
    # Operator-selected providers for a browser test call. Empty means the configured pipeline.
    voice_options: dict[str, str] = field(default_factory=dict)

    def stamp(self, status: str) -> None:
        if self.ended_at or self.status == status:
            return
        self.status = status
        self.events.append({"status": status, "at": now()})
        self.events = self.events[-100:]
        if self.interview:
            self.performance.transition(status)

    def bind_call(self, call_uuid: str) -> bool:
        if self.call_uuid not in (None, call_uuid):
            return False
        self.call_uuid = call_uuid
        return True

    def count(self, event: str, amount: int = 1) -> None:
        self.diagnostics[event] = self.diagnostics.get(event, 0) + amount

    def trace_opening(self, event: str, *, reason: str | None = None, decision: str | None = None,
                      words: int | None = None, stt_end_ms: int | None = None,
                      generation: int | None = None, audio_received_at: float | None = None,
                      reply_attempt: int | None = None) -> None:
        """Record gate positions and fixed outcomes only. The caller's words and audio never enter this trace."""
        state = self.interview
        if not state or not (state.opening_gate or state.starter_pending) or self.ended_at:
            return
        if len(self.opening_evidence) >= 96:
            self.count("opening_evidence_omitted")
            return
        elapsed = time.monotonic() - (self.started_monotonic or self.created_monotonic)
        self.opening_evidence.append({
            "gate": "starter" if state.starter_pending else state.phase,
            "event": event, "elapsed_ms": max(0, round(elapsed * 1000)),
            "reason": reason, "decision": decision, "word_count": words, "stt_audio_end_ms": stt_end_ms,
            "prompt_id": state.gate_prompt_id, "playback_generation": generation,
            "reply_attempt": state.gate_attempt if reply_attempt is None else reply_attempt,
            "audio_received_elapsed_ms": (round((audio_received_at - (self.started_monotonic or self.created_monotonic)) * 1000)
                                          if audio_received_at is not None else None),
        })

    def audit_speech(self, event: str, **details: object) -> None:
        if self.speech_audit is not None and self.interview and (
                self.interview.local_microphone or self.interview.web_call):
            self.speech_audit.append({
                "event": event, "phase": self.interview.phase,
                "elapsed_ms": round((time.monotonic() - (self.started_monotonic or self.created_monotonic)) * 1000, 1),
                **details,
            })

    @property
    def can_retain_transcript(self) -> bool:
        return self.retain_transcript and self.consent == "granted"

    def trace_personal(self, event: str, **details: str | int | float | None) -> None:
        if not (self.can_retain_transcript and self.interview and self.interview.personal_test and not self.ended_at):
            return
        if len(self.personal_trace) >= 5000:
            self.count("personal_trace_events_omitted")
            return
        seconds = time.monotonic() - (self.started_monotonic or self.created_monotonic)
        self.personal_trace.append({"event": event, "seconds": round(seconds, 3), **details})

    def start(self, stream_id: str) -> None:
        self.stream_id = stream_id
        self.started_at = now()
        self.started_monotonic = time.monotonic()
        self.performance.media_started_ns = time.perf_counter_ns()
        self.last_customer_activity = self.started_monotonic
        self.stamp("media_connected")

    def add_text(self, speaker: str, text: str, state: str, language: str | None = None) -> dict:
        return {
            "speaker": speaker, "text": text, "state": state, "language": language, "at": now(),
            "seconds": round(max(0, time.monotonic() - (self.started_monotonic or self.created_monotonic)), 3),
        }

    def end(self, reason: str, error: str | None = None) -> None:
        if self.ended_at:
            return
        self.error = error or self.error
        self.performance.finish("failed" if self.error else "cancelled", "pipeline_failure" if self.error else "call_ended")
        if self.opening_playback == "queued":
            self.opening_playback = "unconfirmed"
        if self.consent == "pending":
            self.consent = "unanswered"
        if self.recording_status == "recording":
            self.recording_status = "finalizing"
        self.stamp("failed" if self.error else "completed")
        self.ended_at = now()
        self.ended_monotonic = time.monotonic()
        self.ended_ns = time.perf_counter_ns()
        if self.started_monotonic is not None:
            self.duration_seconds = round(self.ended_monotonic - self.started_monotonic, 3)
        self.disconnect_reason = reason
        if self.interview:
            self.interview.gate_reply.segments.clear()
            self.interview.pending_questions.clear()
            self.interview.answer_segments.clear()
            if self.interview.farewell_delivery in {"queued", "sent"}:
                self.interview.farewell_delivery = "unconfirmed"
            self.interview.phase = "ended"
        self.interim = None
        self.stop.set()

    def public(self, *, live: bool = False) -> dict:
        data = {
            "id": self.id, "to": mask_number(self.request.to), "request_id": self.request_id,
            "agent_name": self.request.agent_name,
            "prompt_version": self.request.prompt_version, "prompt_profile": self.request.prompt_profile,
            "prompt_fingerprint": self.prompt_fingerprint,
            "call_uuid": self.call_uuid, "status": self.status, "created_at": self.created_at,
            "started_at": self.started_at, "ended_at": self.ended_at,
            "provider_hangup_code": self.provider_hangup_code, "provider_hangup_name": self.provider_hangup_name,
            "duration_seconds": self.duration_seconds, "disconnect_reason": self.disconnect_reason,
            "recording_mode": self.recording_mode, "recording_consent": self.consent,
            "prior_recording_consent_at": self.prior_consent_at,
            "recording_authorized_at": self.recording_authorized_at, "recording_withdrawn_at": self.recording_withdrawn_at,
            "consent_prompt_played": self.consent_prompt_played,
            "recording_status": self.recording_status,
            "recording_duration": self.recording_duration, "transcript_status": self.transcript_status,
            "metrics": self.metrics, "diagnostics": self.diagnostics, "extraction": self.extraction, "error": self.error,
            "error_component": self.error_component,
            "performance": self.performance.public(), "interruptions": self.interruptions,
            "recognition": self.recognition, "detected_language": self.detected_language,
            "inbound_audio_levels": self.inbound_levels.public(),
            "estimated_cost": None, "actual_billed_cost": None,
        }
        if live:
            data.update(events=self.events, transcript=self.transcript if self.can_retain_transcript else [],
                        interim=self.interim if self.can_retain_transcript else None)
        if self.interview:
            data["interview"] = self.interview.public(retained=self.can_retain_transcript) | {
                "elapsed_seconds": self.duration_seconds if self.ended_at else
                round(self.interview.elapsed(time.monotonic(), self.started_monotonic), 1),
            }
            data["interview_report"] = self.interview_report
            data["opening_playback"] = self.opening_playback
            data["opening_evidence"] = self.opening_evidence
        return data
