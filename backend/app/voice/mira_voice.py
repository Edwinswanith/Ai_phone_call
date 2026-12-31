"""Mira browser media and offline speech fixtures, independent of Arjun's opening gates."""

import asyncio
from array import array
import base64
from collections import deque
from collections.abc import Awaitable, Callable
from contextlib import aclosing, suppress
from dataclasses import dataclass, field, replace
from datetime import date, datetime
from functools import cache
import math
import re
from time import perf_counter
from typing import Literal

from pipecat.audio.g711 import ulaw_to_pcm
from pipecat.audio.vad.vad_analyzer import VADParams, VADState
from pipecat.frames.frames import InputAudioRawFrame
from pydantic import BaseModel, ConfigDict, Field

from app.services.mira_appointments import MiraError
from app.services.mira_conversation import CONFIRMATION, EMERGENCY, GREETING, MEDICAL, RECEPTION, MiraConversation, ProposalRef
from app.services.mira_dataset import KOLKATA
from app.services.mira_gemini import MiraGemini, MiraTurn, NEGATION, clean_reply, confirms, withdraws_proposal
from app.voice.mira_attribution import (
    AVAILABILITY, TIME_WORDS, VERIFICATION, WRITE_OR_CONFIRM, AudioTimeline, CONFIDENCE, FRAME_SAMPLES, LEAD_FRAMES,
    classify_confidence, diagnostic_text,
    doctor_for_date_clarification, sample,
)
from app.voice.mira_search import AFTER_HOUR, PERIOD, TIME, SearchUpdate, parse_search_update
from app.voice.sana_vad import SanaPlaybackVAD
from app.voice.deepgram_speech import DeepgramSpeechError
from app.voice.mira_providers import LiveSpeech, MiraProviderError, NovaStream, RecognitionResult, RecognitionWord
from app.voice.mira_timeline import CAPTURE_HEADER, CapturePacket, SampleMap

FRAME_BYTES = 160
RATE = 8000
SETTLE_SECONDS = .65
FINAL_WAIT_SECONDS = 2.3
PLAYBACK_SECONDS = 35
MAX_SEGMENTS = 16
DATE_REPLY_SECONDS = 30
# While Mira speaks, a faint sound stops her only with words in it.
FAINT_WORDS_WAIT = 1.5
FAINT_CONFIDENCE = .6
STOP_WORDS = frozenset("no nope stop wait hold hello sorry excuse listen repeat".split())
YES_WORDS = frozenset("yes yeah yea yah yep yup ya haan haanji ji sure okay ok confirm confirmed approve approved correct "
                      "fine perfect absolutely definitely exactly done right alright good great cool proceed".split())
UNCLEAR_CONFIDENCE = .8
PHONE_YES_CONFIDENCE = .7


class VoiceEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")
    event: Literal[
        "mock_turn", "stage_fixture", "speech_start", "speech_end", "interim", "final",
        "playback_started", "playback_voiced", "playback_finished", "playback_failed", "playback_cleared", "end",
    ]
    text: str = Field(default="", max_length=500)
    confidence: float = Field(default=1, ge=0, le=1)
    segment: int = Field(default=0, ge=0, le=9999)
    revision: int = Field(default=0, ge=0, le=9999)
    utterance_id: int = Field(default=0, ge=0)
    playback_id: int = Field(default=0, ge=0)
    audio_kind: Literal["local_voice", "mock_audio", "live_pcm", ""] = ""


@dataclass
class Utterance:
    id: int
    proposal: ProposalRef | None = None
    ends_at: float | None = None
    final_at: float | None = None
    expected: dict[int, tuple[int, str]] = field(default_factory=dict)
    finals: dict[int, tuple[int, str, float]] = field(default_factory=dict)
    contradictory: bool = False
    block_confirmation: bool = False
    audio_start: float = 0
    audio_tail: float = 0
    final_coverage: float = 0
    provider_revisions: dict[int, int] = field(default_factory=dict)
    spans: dict[int, float] = field(default_factory=dict)
    final_windows: dict[int, tuple[int, int]] = field(default_factory=dict)
    provider_seen: dict[tuple[int, bool], RecognitionResult] = field(default_factory=dict)
    words: dict[int, tuple[RecognitionWord, ...]] = field(default_factory=dict)
    interim_ends: dict[int, float] = field(default_factory=dict)
    audio_onset: int = 0
    confirmation_onset: int = 0
    doubtful: bool = False  # Some words may be missing, or began while Mira was still asking.
    generation: int = 0
    conflicting_finals: bool = False
    verification_pending: bool = False
    withdrawal_suspected: bool = False
    appointment_pending: bool = False
    barged_in: bool = False  # The caller started while Mira was speaking.
    heard_first: str | None = None  # What live recognition wrote, when a second listening corrected it.

    def finalized(self, start: int, end: int) -> bool:
        for left, right in sorted(self.final_windows.values()):
            if end <= start:
                break
            if left <= start:
                start = max(start, right)
        return start >= end

    def resolve_interims(self) -> None:
        for key, end in list(self.interim_ends.items()):
            if self.finalized(key, sample(end)):
                self.expected.pop(key, None)
                self.interim_ends.pop(key)


@dataclass
class Playback:
    id: int
    sent_at: float
    pending: dict | None
    turn_id: int
    origin_at: float
    started: bool = False
    voiced: bool = False
    stream_complete: bool = False
    server_voiced: bool = False


@dataclass
class PublicSearchContext:
    doctor_id: str
    doctor_name: str
    anchor: date
    playback_id: int
    turn_id: int
    expires_at: float | None = None
    retry: bool = True
    offered_help: bool = False
    intent: Literal["public_availability"] = "public_availability"
    specialty: str | None = None
    day: str | None = None
    last_day: str | None = None
    local_time: str | None = None
    period: str | None = None
    after: bool = False
    hour: int | None = None
    uncertain: tuple[str, ...] = ("date",)

    def prompt(self) -> MiraTurn:
        if "specialty" in self.uncertain:
            return MiraTurn("Which specialty should I check?", "availability_specialty_clarification")
        if "doctor" in self.uncertain:
            return MiraTurn("Which doctor should I check?", "availability_doctor_clarification")
        if "time" in self.uncertain:
            text = (f"Did you mean after {self.hour} AM or after {self.hour} PM?" if self.hour
                    else f"What time should I check for {self.doctor_name}?")
            return MiraTurn(text, "availability_time_clarification")
        text = (f"Which date should I check for {self.doctor_name}?" if self.retry
                else f"I still have {self.doctor_name}. Please say the weekday or the full calendar date.")
        return MiraTurn(text, "availability_date_clarification")


class MiraVoiceSession:
    # A telephone call plans every recognized sentence. Doubtful audio can then never confirm a change,
    # but it no longer hides the caller's words from the model.
    plan_all_speech = False
    ignore_faint = False  # A telephone line also carries the room behind the caller.
    stt_reconnects = 0  # How often recognition may be reopened after its connection drops.
    speech_attempts = 1  # Synthesis may be repeated only while the caller has heard nothing of it.
    quick_final_wait: float | None = None  # The same, for words that recognition guessed but never finished.
    empty_wait: float | None = None  # The same, when recognition wrote nothing and the audio can be listened to again.
    quick_settle: float | None = None  # A shorter wait for more words when no change is waiting for a "yes".

    def __init__(
        self, engine: MiraGemini, emit: Callable[[dict], Awaitable[None]], *,
        settle: float = SETTLE_SECONDS, final_wait: float = FINAL_WAIT_SECONDS,
        stt: NovaStream | None = None, tts: LiveSpeech | None = None,
        provider_status: dict | None = None, usage: Callable[[], dict] | None = None,
        pre_turn: Callable[[str, bool], MiraTurn | None] | None = None,
    ):
        self.engine, self.emit = engine, emit
        self.settle, self.final_wait = settle, final_wait
        self.input: Utterance | None = None
        self.playback: Playback | None = None
        self.playback_id = 0
        self.completed_playback_id = 0
        self.turn_id = 0
        self.capture_id = 0
        self.pending_task: asyncio.Task | None = None
        self.playback_task: asyncio.Task | None = None
        self.vad: SanaPlaybackVAD | None = None
        self.audio_speech = False
        self.levels = VoiceLevel()
        self.faint = False  # A sound too soft for this caller's voice, while Mira is speaking.
        self.faint_from: int | None = None
        self.faint_until: float | None = None
        self.fixture: tuple[str, float] | None = None
        self.frames = 0
        self.stt, self.tts = stt, tts
        self.provider_status, self.usage = provider_status, usage
        self.pre_turn = pre_turn
        self.stt_open = False
        self.stt_failed = False
        self.stt_lost = False  # The connection dropped, and the next audio opens a new one.
        self.early: list[RecognitionResult] = []
        self.audio_floor = 0.0
        self.stream_task: asyncio.Task | None = None
        self.clear_marker: tuple[int, int, float] | None = None
        self.ack_at = 0.0
        self.ack_sample = 0
        self.playback_end_sample = 0
        self.timeline = AudioTimeline()
        self.sample_map = SampleMap()
        self.provider_write = asyncio.Lock()
        self.capture_packet: CapturePacket | None = None
        self.finalize_position: tuple[int, int] | None = None
        self.date_clarification: PublicSearchContext | None = None
        self.unanswered = ""
        self.answering = False

    async def start(self, greeting: str = GREETING) -> None:
        await self.emit({
            "event": "ready", "session_id": self.engine.session_id, "recording": False,
            "audio_timeline": 1,
            "providers": self.provider_status or {"stt": "mock", "gemini": "mock", "tts": "local or mock", "language": "en-IN",
                          "recognition_target": "nova-3", "audio_format": "8 kHz mono mu-law"},
        })
        await self._speak(MiraTurn(greeting, "greeting"), perf_counter())

    async def event(self, message: VoiceEvent) -> None:
        event = message.event
        if self.stt and event in {"stage_fixture", "mock_turn", "speech_start", "speech_end", "interim", "final"}:
            await self.emit({"event": "status", "status": "live_stt_only"})
            return
        if event == "stage_fixture":
            self.fixture = (message.text, message.confidence) if message.text.strip() else None
            await self.emit({"event": "fixture", "ready": self.fixture is not None})
        elif event == "mock_turn":
            await self.speech_start()
            await self.speech_end()
            await self.final(message, explicit=True)
        elif event == "speech_start":
            await self.speech_start()
        elif event == "speech_end":
            if self.input and message.utterance_id == self.input.id:
                await self.speech_end()
        elif event == "interim":
            if self.input and message.utterance_id == self.input.id:
                await self.interim(message)
        elif event == "final":
            if self.input and message.utterance_id == self.input.id:
                await self.final(message)
        elif event == "playback_cleared":
            if self.clear_marker and message.playback_id == self.clear_marker[0]:
                _, turn, onset = self.clear_marker
                self.clear_marker = None
                await self.emit({"event": "metrics", "turn_id": turn,
                                 "values": {"browser_clear_ack_ms": (perf_counter() - onset) * 1000}})
        elif event.startswith("playback_"):
            await self.on_playback(message)

    async def audio(self, packet: bytes) -> None:
        capture = None
        if len(packet) == FRAME_BYTES + CAPTURE_HEADER.size:
            capture = CapturePacket(*CAPTURE_HEADER.unpack_from(packet))
            previous = self.capture_packet
            if (capture.offset != capture.sequence * FRAME_SAMPLES
                    or (previous and (capture.epoch, capture.sequence) <= (previous.epoch, previous.sequence))):
                await self.emit({"event": "audio_timeline", "reason": "invalid_capture_sequence"})
                return
            self.capture_packet = capture
            packet = packet[CAPTURE_HEADER.size:]
        if len(packet) != FRAME_BYTES:
            return
        admitted = self.timeline.cursor
        frame = InputAudioRawFrame(ulaw_to_pcm(packet), RATE, 1)
        self.frames += 1
        self.timeline.add(frame.audio)
        if self.stt and not self.stt_failed:
            try:
                async with self.provider_write:
                    if not self.stt_open:
                        await self.stt.start(self.from_provider, self.recognition_failed)
                        self.stt_open, self.stt_lost = True, False
                        if isinstance(self.stt, NovaStream):
                            self.sample_map.begin(self.stt.generation)
                    previous_write = self.stt.written_bytes if isinstance(self.stt, NovaStream) else None
                    sent = await self.stt.send(packet)
                    written = self.stt.written_bytes - previous_write if isinstance(self.stt, NovaStream) else sent
                    if written == FRAME_BYTES:
                        self.sample_map.write(admitted, capture)
                    elif isinstance(self.stt, NovaStream):
                        await self.emit({"event": "audio_timeline", "reason": "no_successful_provider_write",
                                         "admitted": [admitted, self.timeline.cursor]})
            except MiraProviderError:
                await self.emit({"event": "audio_timeline", "reason": "provider_write_failed",
                                 "admitted": [admitted, self.timeline.cursor],
                                 "stream_generation": self.sample_map.generation})
                await self.recognition_failed(opening=not self.stt_open)
        if self.stt_failed:
            return
        if self.vad is None:
            self.vad = SanaPlaybackVAD(sample_rate=RATE, params=VADParams(start_secs=.2, stop_secs=.45),
                                      playback_active=lambda: self.playback is not None)
            self.vad.set_sample_rate(RATE)
        vad = await self.vad.analyze_audio(frame.audio)
        level = self.levels.add(frame.audio) if self.ignore_faint else 0.0
        if self.faint and vad == VADState.SPEAKING and (level >= self.levels.voice or self.playback is None):
            await self._believe_faint()  # It grew into a normal voice, or Mira has finished speaking.
        if vad == VADState.SPEAKING and not self.audio_speech:
            self.audio_speech = True
            if self.ignore_faint and self.playback is not None and self.input is None and level < self.levels.voice:
                # A television or somebody in the same room. Mira goes on speaking until real words are heard.
                self.faint, self.faint_from = True, max(self.timeline.cursor, self.frames * FRAME_BYTES)
                self.faint_until = None
                await self.emit({"event": "audio_timeline", "reason": "faint_sound"})
            else:
                self.faint_from = None
                await self.speech_start()
            if self.fixture:
                prefix = " ".join(self.fixture[0].split()[:2])
                await self.interim(VoiceEvent(event="interim", text=prefix))
        elif vad == VADState.QUIET and self.audio_speech and self.faint:
            self.audio_speech = self.faint = False
            self.levels.finished()
            self.faint_until = perf_counter() + FAINT_WORDS_WAIT  # Soft words may still be on their way from recognition.
            if self.stt:
                await self.stt.finalize()
        elif vad == VADState.QUIET and self.audio_speech:
            self.audio_speech = False
            self.levels.finished()
            if self.input and self.stt:
                self.input.audio_tail = max(self.input.audio_onset / RATE, (self.timeline.cursor - sample(.45)) / RATE)
            await self.speech_end()
            if self.stt:
                self.finalize_position = (self.sample_map.generation, self.sample_map.written)
                await self.stt.finalize()
                await self.emit({"event": "audio_timeline", "reason": "finalize_requested",
                                 "stream_generation": self.sample_map.generation,
                                 "provider_position": self.sample_map.written,
                                 "admitted_position": self.timeline.cursor})
            if self.fixture:
                text, confidence = self.fixture
                self.fixture = None
                await self.final(VoiceEvent(event="final", text=text, confidence=confidence, revision=1), explicit=True)
                await self.emit({"event": "fixture", "ready": False})

    async def recognition_failed(self, *, opening: bool = False) -> None:
        if self.stt_failed or (self.stt_lost and not opening):
            return
        if self.stt_reconnects > 0:
            self.stt_reconnects -= 1
            self.stt_open, self.stt_lost = False, True
            if self.input:
                self.input.block_confirmation = self.input.doubtful = True  # Some of these words were lost.
            await self.emit({"event": "status", "status": "stt_reconnecting"})
            return
        self.stt_failed = True
        if self.input:
            self.input.block_confirmation = self.input.doubtful = True
        await self.emit({"event": "status", "status": "stt_unavailable"})

    async def from_provider(self, result: RecognitionResult) -> None:
        if result.stream_generation is not None and result.raw_offsets is None:
            raw_start = result.window_start if result.window_start is not None else result.start
            raw_end = result.words_end if result.words_end is not None else result.end
            result = replace(result, raw_offsets=(raw_start, result.end, result.start, raw_end))
            async with self.provider_write:
                first, last = sample(raw_start), sample(max(raw_end, result.end))
                offset = self.sample_map.offset(first if last > first else first - 1, last)
                stale = result.stream_generation != self.sample_map.generation
            if stale or offset is None:
                current = self.input
                if current and not stale and result.text:
                    current.block_confirmation = current.doubtful = True
                    current.conflicting_finals = True
                await self._recognition_diagnostic(
                    result, current, "rejected", "stale_provider_stream" if stale else "unmapped_provider_audio",
                )
                return
            seconds = offset / RATE
            result = replace(result, start=result.start + seconds, end=result.end + seconds,
                             words_end=raw_end + seconds, window_start=raw_start + seconds)
        if self._soft_words(result):
            self.early = [*self.early[-7:], result]
            await self._believe_faint()
            return
        current = self.input
        if result.stream_generation is not None and result.stream_generation != self.sample_map.generation:
            await self._recognition_diagnostic(result, current, "rejected", "stale_provider_stream")
            return
        start = sample(result.start)
        spoken_end = sample(result.words_end if result.words_end is not None else result.end)
        floor = sample(self.audio_floor)
        if self.stt_failed or spoken_end <= floor or (result.text and start < floor):
            if not self.stt_failed and self._keep_late(result, start):
                await self._recognition_diagnostic(result, current, "kept", "kept_for_next_turn")
                return
            await self._recognition_diagnostic(result, current, "rejected",
                                               "provider_failed" if self.stt_failed else "closed_audio_span")
            return
        if not current:
            if result.text and spoken_end >= self.timeline.cursor - LEAD_FRAMES * FRAME_BYTES:
                self.early = [*self.early[-7:], result]
                await self._recognition_diagnostic(result, None, "buffered", "awaiting_local_vad")
            elif self._keep_late(result, start):
                await self._recognition_diagnostic(result, None, "kept", "kept_for_next_turn")
            else:
                await self._recognition_diagnostic(result, None, "rejected", "no_matching_utterance")
            return
        if current.generation != self.playback_id:
            await self._recognition_diagnostic(result, current, "rejected", "stale_playback_generation")
            return
        if not result.text and start < floor:
            await self._recognition_diagnostic(result, current, "rejected", "closed_audio_span")
            return
        if result.text and start < current.audio_onset:
            # One packet accounts for sub-packet word alignment only. Never cross a
            # closed turn or a completed playback boundary to recover a prefix.
            bound = current.audio_onset - FRAME_BYTES
            edge = self.playback_end_sample
            late_onset = (self.plan_all_speech and spoken_end > current.audio_onset
                          and (start >= edge or spoken_end - edge > edge - start))
            if start < max(bound, floor, edge):
                current.block_confirmation = True
            if start < max(bound, floor, edge) and not late_onset:
                if spoken_end > current.audio_onset and withdraws_proposal(result.text):
                    current.withdrawal_suspected = True
                if self._keep_late(result, start):
                    await self._recognition_diagnostic(result, current, "kept", "kept_for_next_turn")
                    return
                await self._recognition_diagnostic(result, current, "rejected", "outside_utterance_audio")
                return
        if self.timeline.cursor and (
            spoken_end > self.timeline.cursor + FRAME_BYTES or (
                current.ends_at is not None and result.text and start > sample(current.audio_tail) + sample(.45)
            )
        ):
            await self._recognition_diagnostic(result, current, "rejected", "outside_captured_audio")
            return
        key = (start, result.final)
        if current.provider_seen.get(key) == result:
            await self._recognition_diagnostic(result, current, "ignored", "duplicate_result")
            return
        if len(current.provider_seen) >= MAX_SEGMENTS * 2 and key not in current.provider_seen:
            await self._recognition_diagnostic(result, current, "rejected", "utterance_result_limit")
            return
        current.provider_seen[key] = result
        if result.final and (result.text or result.settled):
            current.final_coverage = max(current.final_coverage, result.end)
        if not result.text:
            if result.final and self.plan_all_speech and not current.appointment_pending:
                # Recognition took back a word that it had only guessed, so there is nothing more to wait for.
                left = max(floor, self.playback_end_sample, start)
                current.final_windows.setdefault(left, (left, min(self.timeline.cursor, sample(result.end))))
                current.resolve_interims()
            if current.ends_at is not None and result.final:
                self._schedule()
            return
        if current.appointment_pending and withdraws_proposal(result.text):
            current.withdrawal_suspected = True
            current.block_confirmation = True
        if start < current.confirmation_onset - FRAME_SAMPLES:
            current.block_confirmation = True
        if not result.final and current.finalized(start, spoken_end):
            if NEGATION.search(clean_reply(result.text)):
                current.contradictory = True
                if current.ends_at is not None:
                    self._schedule()
            await self._recognition_diagnostic(result, current, "ignored", "finalized_interim")
            return
        segment = start
        revision = current.provider_revisions.get(segment, 0) + 1
        current.provider_revisions[segment] = revision
        message = VoiceEvent.model_construct(event="final" if result.final else "interim", text=result.text,
            utterance_id=current.id, segment=segment, revision=revision, confidence=result.confidence)
        if result.final:
            end_of_words = result.words_end or result.end
            overlapping = [key for key, end in current.spans.items()
                           if key != segment and min(end, end_of_words) - max(key / RATE, result.start) > .08]
            prior = current.finals.get(segment)
            if prior and not clean_reply(result.text).startswith(clean_reply(prior[1]) + " ") and (
                clean_reply(result.text) != clean_reply(prior[1])
            ):
                current.conflicting_finals = True
            if overlapping:
                current.block_confirmation = True
                # Keep a new cumulative result only when it fully covers the prior span.
                if any(segment > key or end_of_words < current.spans[key] for key in overlapping):
                    current.conflicting_finals = True
                    await self._recognition_diagnostic(result, current, "rejected", "overlapping_final_conflict")
                    if current.ends_at is not None:
                        self._schedule()
                    return
                for key in overlapping:
                    if clean_reply(current.finals[key][1]) not in clean_reply(result.text):
                        current.conflicting_finals = True
                    current.finals.pop(key, None)
                    current.expected.pop(key, None)
                    current.spans.pop(key, None)
                    current.words.pop(key, None)
                    current.final_windows.pop(key, None)
            current.spans[segment] = end_of_words
            # Deepgram finalizes packet windows. Its last recognized word can end
            # before that window, especially when a tentative word disappears.
            window_start = result.window_start if result.window_start is not None else result.start
            left = max(floor, self.playback_end_sample, sample(window_start))
            right = min(self.timeline.cursor, sample(result.end))
            current.final_windows[segment] = (left, right)
            current.resolve_interims()
            current.words[segment] = result.words
            if start < self.ack_sample:
                current.block_confirmation = True
                current.doubtful |= start < self.ack_sample - sample(.3)
            await self.final(message)
        else:
            current.interim_ends[segment] = result.words_end or result.end
            await self.interim(message)
        await self._recognition_diagnostic(result, current, "accepted",
                                           "audio_supported_prefix" if result.start < current.audio_start else "matching_audio_span")

    def _diagnostic_text(self, text: str, current: Utterance | None = None) -> str:
        capture = current or self.input
        verification = (capture.verification_pending if capture else self.engine.snapshot()["verification_pending"])
        return diagnostic_text(text, verification)

    async def _recognition_diagnostic(self, result: RecognitionResult, current: Utterance | None,
                                      decision: str, reason: str) -> None:
        text = self._diagnostic_text(result.text, current)
        scores = [word.confidence for word in result.words]
        joined_words = " ".join(word.text for word in result.words)
        safe_words = text == result.text and self._diagnostic_text(joined_words, current) == joined_words
        raw = result.raw_offsets
        await self.emit({"event": "recognition_diagnostic", "capture_id": current.id if current else None,
                         "playback_generation": current.generation if current else self.playback_id,
                         "phase": "final" if result.final else "interim", "text": text,
                         "words": [{"word": word.text, "confidence": word.confidence} for word in result.words]
                         if safe_words else [],
                         "minimum_confidence": min(scores) if scores else None,
                         "average_confidence": sum(scores) / len(scores) if scores else None,
                         "vad_start": current.audio_start if current else None,
                         "audio_onset": current.audio_onset / RATE if current else None,
                         "provider_start": result.start, "provider_end": result.words_end,
                         "offset_ms": round((result.start - current.audio_start) * 1000) if current else None,
                         "timeline": {
                             "backend_admitted_samples": self.timeline.cursor,
                             "stream_generation": result.stream_generation,
                             "provider_written_samples": self.sample_map.written,
                             "provider_attempted_samples": self.stt.usage.stt_bytes
                             if isinstance(self.stt, NovaStream) else None,
                             "provider_acknowledged_samples": None,
                             "finalize_requested": self.finalize_position,
                             "playback_completion_sample": self.playback_end_sample,
                             "provider_window_seconds": raw[:2] if raw else None,
                             "provider_words_seconds": raw[2:] if raw else None,
                             "word_offsets": [{"start": w.start, "end": w.end, "confidence": w.confidence}
                                              for w in result.words],
                             "forwarded_spans": self.sample_map.evidence(sample(raw[0]), sample(raw[1]))
                             if raw and result.stream_generation == self.sample_map.generation else [],
                         },
                         "decision": decision, "reason": reason})

    def _soft_words(self, result: RecognitionResult) -> bool:
        """Somebody speaks softly while Mira does. Two words, or a word like "yes" or "stop", are enough to make her listen."""
        if self.faint_from is None or self.input or self.playback is None or not (
                self.faint or self.faint_until and perf_counter() < self.faint_until):
            return False
        words = clean_reply(result.text).split()
        end = sample(result.words_end if result.words_end is not None else result.end)
        sure = sum(word.confidence for word in result.words) / len(result.words) if result.words else result.confidence
        if not words or end < self.faint_from - sample(.5) or sure < FAINT_CONFIDENCE:
            return False
        if len(words) > 2 and " ".join(words) in clean_reply(self.speaking_text()):
            return False  # Mira's own voice, coming back from a loudspeaker.
        return len(words) > 1 or words[0] in YES_WORDS or words[0] in STOP_WORDS or words[0] in self.soft_words()

    def soft_words(self) -> frozenset[str]:
        """More single words that stop Mira when they are spoken softly."""
        return frozenset()

    def speaking_text(self) -> str:
        return ""

    async def _believe_faint(self) -> None:
        self.faint, self.faint_until = False, None
        await self.speech_start()
        if not self.audio_speech and self.input:  # The words arrived after the sound had ended.
            self.input.audio_tail = max(self.input.audio_onset / RATE, self.timeline.cursor / RATE)
            await self.speech_end()

    async def speech_start(self) -> None:
        await self._stop_settling()
        snapshot = self.engine.snapshot()
        pending = snapshot["pending"]
        appointment_pending = bool(pending)
        interrupted = self.playback is not None
        if interrupted:
            started = perf_counter()
            playback = self.playback
            self.playback = None
            self._cancel_playback_timeout()
            if self.stream_task:
                self.stream_task.cancel()
            self.clear_marker = (playback.id, playback.turn_id, started)
            await self.emit({"event": "clear", "playback_id": playback.id})
            await self.emit({"event": "metrics", "turn_id": playback.turn_id,
                             "values": {"interruption_ms": (perf_counter() - started) * 1000}})
            if playback.pending and pending and playback.pending["generation"] == pending["generation"]:
                with suppress(MiraError):
                    self.engine.repeat(pending)
            pending = None
        ref = (ProposalRef(proposal_id=pending["id"], generation=pending["generation"])
               if pending and pending["acknowledged"] and (not self.stt or perf_counter() - .32 >= self.ack_at)
               else None)
        if self.input is None:
            self.capture_id += 1
            cursor = self.faint_from or max(self.timeline.cursor, self.frames * FRAME_BYTES)
            self.faint_from = None
            floor = max(sample(self.audio_floor), self.playback_end_sample)
            estimated = max(floor, cursor - sample(.32))
            onset = self.timeline.onset(floor, estimated, recover_prefix=True)
            self.input = Utterance(self.capture_id, proposal=ref, block_confirmation=interrupted,
                                   audio_start=estimated / RATE, audio_onset=onset,
                                   confirmation_onset=self.timeline.onset(floor, estimated), generation=self.playback_id,
                                   verification_pending=snapshot.get("verification_pending", False),
                                   appointment_pending=appointment_pending, barged_in=interrupted)
        else:
            self.input.ends_at = None
            if interrupted:
                self.input.barged_in = True
                self.input.proposal = None
                self.input.block_confirmation = True
        await self.emit({"event": "status", "status": "listening", "utterance_id": self.input.id})
        early, self.early = self.early, []
        for result in early:
            await self.from_provider(result)

    async def speech_end(self) -> None:
        if self.input and self.input.ends_at is None:
            self.input.ends_at = perf_counter()
            self._schedule()

    async def interim(self, message: VoiceEvent) -> None:
        if self.input is None:
            await self.speech_start()
        current = self.input
        if len(current.expected | current.finals) >= MAX_SEGMENTS and message.segment not in current.expected:
            return
        old = current.expected.get(message.segment)
        final = current.finals.get(message.segment)
        if (old and message.revision <= old[0]) or (final and message.revision <= final[0]):
            return
        current.expected[message.segment] = (message.revision, message.text)
        if NEGATION.search(clean_reply(message.text)):
            current.contradictory = True
        await self.emit({"event": "interim", "text": self._diagnostic_text(message.text)})
        if current.ends_at is not None:
            self._schedule()

    async def final(self, message: VoiceEvent, *, explicit: bool = False) -> None:
        if not message.text.strip():
            return
        if self.input is None:
            # Late unassociated finals cannot open a fresh confirmation turn.
            if not explicit:
                return
            await self.speech_start()
        current = self.input
        if len(current.expected | current.finals) >= MAX_SEGMENTS and message.segment not in current.finals:
            return
        old = current.finals.get(message.segment)
        if old and old[0] >= message.revision:
            return
        if old and NEGATION.search(clean_reply(old[1])):
            current.contradictory = True
        current.finals[message.segment] = (message.revision, message.text, message.confidence)
        current.final_at = perf_counter()
        if current.ends_at is not None:
            self._schedule()

    def _schedule(self) -> None:
        if self.pending_task:
            self.pending_task.cancel()
        self.pending_task = asyncio.create_task(self._settle(self.input))

    async def _stop_settling(self) -> None:
        if self.pending_task:
            # A finished decision may already be saved, so let it become the reply that this speech interrupts.
            if not (self.plan_all_speech and self.answering):
                self.pending_task.cancel()
            with suppress(asyncio.CancelledError, OSError, RuntimeError):
                await self.pending_task
            self.pending_task = None

    def _public_date_turn(self, current: Utterance, text: str, reason: str | None,
                          words: tuple[RecognitionWord, ...], doctors: Callable[[], list[dict]],
                          *, eligible: bool) -> MiraTurn | None:
        previous, self.date_clarification = self.date_clarification, None
        if not eligible:
            return None
        if previous:
            update = parse_search_update(text, previous.anchor, previous.day, doctors())
            spoken = clean_reply(text)
            if (update and update.doctor_id and AVAILABILITY.search(spoken)
                    and not re.search(r"\b(?:actually|instead|meant|different)\b", spoken)):
                return None
            unclear_reply = previous.uncertain and (
                CONFIRMATION.fullmatch(spoken)
                or (TIME_WORDS.search(spoken) and not any(
                    pattern.search(spoken) for pattern in
                    (AVAILABILITY, WRITE_OR_CONFIRM, VERIFICATION, EMERGENCY, MEDICAL, RECEPTION)
                ))
            )
            if update or unclear_reply:
                if (previous.expires_at is None or perf_counter() >= previous.expires_at
                        or previous.playback_id != current.generation or current.block_confirmation):
                    return MiraTurn("Which doctor and date should I check?", "availability_context_expired")
                context = replace(previous, playback_id=self.playback_id + 1, expires_at=None, turn_id=self.turn_id)
                if update and words and reason is None:
                    turn = self._resolve_search(context, update, doctors())
                    if context.uncertain != previous.uncertain or not context.uncertain:
                        context.retry, context.offered_help = True, False
                        return turn
                    return self._recover_search(context, turn if update.alternatives else None)
                return self._recover_search(context)
        if reason == "low_confidence_date_or_time" and not current.block_confirmation:
            doctor = doctor_for_date_clarification(text, words, doctors)
            if doctor:
                period = PERIOD.search(clean_reply(text))
                clarification = PublicSearchContext(doctor["id"], doctor["name"], datetime.now(KOLKATA).date(),
                                                    self.playback_id + 1, self.turn_id,
                                                    period=period[1] if period else None)
                self.date_clarification = clarification
                return clarification.prompt()
        if (reason in {"low_confidence_date_or_time", "low_confidence_doctor_or_detail", "low_confidence_specialty",
                       "low_confidence_content"}
                and not current.block_confirmation):
            return self._grounded_search_prompt(text, reason, words, doctors())
        return None

    def _recover_search(self, context: PublicSearchContext, choices: MiraTurn | None = None) -> MiraTurn:
        self.date_clarification = context
        if context.retry:
            context.retry = False
            if choices:
                return choices
            if context.uncertain == ("date",):
                return context.prompt()
            return MiraTurn(
                "I still have the other details. Please say the missing detail clearly, or ask for the receptionist.",
                context.prompt().intent,
            )
        if context.offered_help:
            self.date_clarification = None
            result = MiraConversation(self.engine.repo).handoff(
                self.engine.owner, self.engine.session_id, "caller_requested",
            )
            return MiraTurn(result["reply"], result["intent"])
        context.offered_help = True
        return MiraTurn(
            "Please say the missing detail once more, or ask for the receptionist.",
            "availability_context_expired",
        )

    def _grounded_search_prompt(self, text: str, reason: str, words: tuple[RecognitionWord, ...],
                                doctors: list[dict]) -> MiraTurn | None:
        spoken = clean_reply(text)
        if not AVAILABILITY.search(spoken) or NEGATION.search(spoken):
            return None
        anchor = datetime.now(KOLKATA).date()
        update = parse_search_update(text, anchor, None, doctors)
        if not update or not update.day:
            return None
        observed = [clean_reply(word.text) for word in words]
        if clean_reply(" ".join(observed)) != spoken:
            return None
        low = {term for word, term in zip(words, observed) if word.confidence < CONFIDENCE}
        doctor = next((row for row in doctors if row["id"] == update.doctor_id), None)
        field = "time"
        evidence: set[str] = set()
        if reason in {"low_confidence_doctor_or_detail", "low_confidence_content"} and doctor:
            field = "doctor"
            evidence = set(clean_reply(doctor["name"]).split())
        elif reason == "low_confidence_specialty" and update.specialty:
            field = "specialty"
            evidence = set(update.specialty.split())
        elif reason == "low_confidence_date_or_time" and doctor:
            # Normalize numeric clock punctuation the same way as the provider tokens.
            matches = [match[0] for pattern in (TIME, AFTER_HOUR, PERIOD) for match in pattern.finditer(spoken)]
            evidence = set(matches) | set(" ".join(matches).split())
        if not low or not low.issubset(evidence):
            return None
        grounded_doctor = doctor if field == "time" else None
        context = PublicSearchContext(
            grounded_doctor["id"] if grounded_doctor else "", grounded_doctor["name"] if grounded_doctor else "",
            anchor, self.playback_id + 1, self.turn_id,
            day=update.day, last_day=update.last_day, uncertain=(field,),
        )
        self.date_clarification = context
        return context.prompt()

    def _resolve_search(self, context: PublicSearchContext, update: SearchUpdate, doctors: list[dict]) -> MiraTurn:
        self.date_clarification = context
        if update.specialty:
            context.uncertain = tuple(field for field in context.uncertain if field != "specialty")
            alternatives = [doctor for doctor in doctors if update.specialty in {
                                doctor["department"].casefold(), doctor.get("specialization", "").casefold()}
                            and doctor["id"] != context.doctor_id]
            context.specialty = update.specialty
            context.doctor_id = ""
            context.doctor_name = update.specialty
            if len(alternatives) == 1:
                context.doctor_id = alternatives[0]["id"]
                context.doctor_name = alternatives[0]["name"]
        if update.doctor_id:
            context.uncertain = tuple(field for field in context.uncertain if field != "specialty")
            doctor = next(doctor for doctor in doctors if doctor["id"] == update.doctor_id)
            context.doctor_id, context.doctor_name = doctor["id"], doctor["name"]
            context.specialty = doctor["department"]
        if update.day:
            context.day, context.last_day = update.day, update.last_day
        if update.period:
            context.period = update.period
            if not update.local_time and not context.hour:
                context.local_time, context.after = None, False
                context.uncertain = tuple(field for field in context.uncertain if field != "time")
        if update.hour:
            context.hour, context.after = update.hour, True
            context.local_time = None
        if update.local_time:
            context.local_time = update.local_time
            context.after = update.after or bool(context.hour)
            context.hour = None
            context.uncertain = tuple(field for field in context.uncertain if field != "time")
        if update.alternatives:
            context.day, context.last_day = None, None
            context.uncertain = ("date",)
            choices = " or ".join(date.fromisoformat(day).strftime("%A %d %B") for day in update.alternatives)
            return MiraTurn(f"Which date did you mean, {choices}?", "availability_date_clarification")
        preserved = set(context.uncertain) & {"specialty", "time"}
        context.uncertain = tuple(field for missing, field in (
            ("specialty" in preserved, "specialty"),
            (not context.doctor_id, "doctor"), (not context.day, "date"), (context.hour is not None, "time"),
        ) if missing or field in preserved)
        if context.uncertain:
            return context.prompt()
        return self.engine.public_slots(context.doctor_id, context.day, last_day=context.last_day,
                                        local_time=context.local_time, period=context.period, after=context.after)

    async def _settle(self, current: Utterance) -> None:
        end = current.ends_at
        outstanding = bool(current.interim_ends) or any(
            segment not in current.finals or current.finals[segment][0] < revision
            for segment, (revision, _) in current.expected.items()
        )
        incomplete_audio = bool(self.stt and current.final_coverage + .06 < current.audio_tail)
        if not current.finals or outstanding or incomplete_audio:
            wait = self.final_wait
            if self.quick_final_wait and current.finals and not incomplete_audio and not current.appointment_pending:
                wait = min(wait, self.quick_final_wait)
            if self.empty_wait and not current.finals and not current.expected and not current.appointment_pending:
                wait = min(wait, self.empty_wait)
            await asyncio.sleep(max(0, end + wait - perf_counter()))
        else:
            settle = self.settle if self.quick_settle is None or current.appointment_pending else min(self.settle, self.quick_settle)
            if not current.appointment_pending:  # Speaking again in this pause adds to the same sentence.
                settle += self._pause(max(current.finals.items())[1][1].strip())
            deadline = min(end + self.final_wait, max(end, current.final_at or end) + settle)
            await asyncio.sleep(max(0, deadline - perf_counter()))
        # Until this is done the caller can still go on speaking, and nothing they said is lost.
        again = await self._listen_again(current)
        self.input = None
        if self.stt:
            self.audio_floor = max(self.audio_floor, current.audio_tail, *current.spans.values())
        self._closed(current, bool(again))
        self.turn_id += 1
        start = perf_counter()
        text = " ".join(value[1] for _, value in sorted(current.finals.items()))[:500]
        snapshot = self.engine.snapshot()
        pending = snapshot["pending"]
        late = current.final_at is not None and current.final_at + self.settle > end + self.final_wait
        minimum = min((value[2] for value in current.finals.values()), default=0)
        words = tuple(word for _, span in sorted(current.words.items()) for word in span)
        if again:
            current.heard_first, (text, words) = text, again
            minimum = min((word.confidence for word in words), default=minimum)
        doctors = cache(self.engine.repo.directory)
        policy, confidence_reason, read_only = classify_confidence(
            text, minimum, words, pending=bool(pending), doctors=doctors,
        )
        integrity_reason = next((label for condition, label in (
            (self.stt_failed, "provider_failed"), (not text, "no_attributed_final"),
            (outstanding, "unresolved_interim"), (late, "settling_deadline"),
            (incomplete_audio, "incomplete_audio_coverage"), (current.conflicting_finals, "conflicting_finals"),
            (pending and current.contradictory and not NEGATION.search(clean_reply(text)), "dropped_negation"),
        ) if condition), None)
        evidence = reason = integrity_reason or confidence_reason
        heard = text
        if self.plan_all_speech:
            if missed := self._take_late(text, pending):
                heard = text = f"{missed} {text}".strip()[-500:]
            if not pending:
                # The caller went on speaking before Mira could answer, so plan both parts together.
                text = f"{self.unanswered} {text}".strip()[-500:]
            if not text and not pending:
                await self.emit({"event": "final", "text": "", "uncertain": True})
                await self._trace(current, "", evidence, minimum, None, "")
                await self._unheard(current, end)
                return
            if pending and self._agrees(text, pending):
                # Only the "yes" itself has to be clear, not every word around it.
                minimum = max((word.confidence for word in words if clean_reply(word.text) in YES_WORDS), default=minimum)
            if self._plannable(text, pending, integrity_reason, minimum):
                reason, integrity_reason, read_only = None, None, False
        uncertain = reason is not None
        visible_text = self._diagnostic_text(heard, current)
        await self.emit({"event": "final", "text": visible_text, "uncertain": uncertain})
        await self.emit({"event": "status", "status": "thinking"})
        # A change made at the readback withdraws it, so keep those words too if the caller goes on speaking. Never keep a "yes".
        self.unanswered = "" if pending and self._agrees(text, pending) else text
        self.engine.planned_text = None
        self.engine.barged_in = current.barged_in
        self.engine.doubtful = current.doubtful or current.withdrawal_suspected or (
            current.contradictory and not NEGATION.search(clean_reply(text)))  # A "no" that recognition then took back.
        self.engine.unclear_words = tuple(word.text for word in words if word.confidence < UNCLEAR_CONFIDENCE)
        try:
            result = self.pre_turn(text, bool(text and reason is None) if self.plan_all_speech else bool(
                not integrity_reason and minimum >= .85 and all(word.confidence >= .85 for word in words)
                and not current.block_confirmation and not current.contradictory
                and current.generation == self.completed_playback_id
            )) if self.pre_turn else None
            if result is None and not self.plan_all_speech:
                result = self._public_date_turn(
                    current, text, reason, words, doctors,
                    eligible=(not integrity_reason and not pending and not snapshot["verification_pending"]
                              and (not current.contradictory or bool(NEGATION.search(clean_reply(text))))
                              and not current.withdrawal_suspected and visible_text == text),
                )
            if result is None:
                spoken = clean_reply(text)
                selecting_slot = self.engine.state.slots and re.fullmatch(
                    r"(?:the )?(?:first|second|third)(?: (?:available )?(?:slot|appointment|time))?(?: please)?",
                    spoken,
                )
                public_only = (not self.plan_all_speech and policy == "availability_lookup" and not pending and not re.search(
                    r"\b(?:my|existing|history|patient|private)\b", spoken,
                ) and not selecting_slot)
                result = await self.engine.respond(
                    text, heard_proposal=None if current.block_confirmation else current.proposal, uncertain=uncertain,
                    final_at=current.final_at, read_only=read_only, private_verification=visible_text != heard,
                    withdrawal_suspected=current.withdrawal_suspected,
                    public_only=public_only,
                )
                if result.public_query and not pending and not self.plan_all_speech:
                    query = result.public_query
                    name = next((doctor["name"] for doctor in doctors() if doctor["id"] == query["doctor_id"]), None)
                    if name:
                        self.date_clarification = PublicSearchContext(
                            query["doctor_id"], name, datetime.now(KOLKATA).date(), self.playback_id + 1,
                            self.turn_id, day=query["date"], local_time=query["local_time"], period=query["period"],
                            uncertain=() if query["date"] else ("date",),
                        )
        except MiraError as error:
            result = MiraTurn(str(error), error.code)
        self.unanswered = ""
        self.answering = True
        await self._trace(current, heard, evidence, minimum, result, text)
        authorization = "committed" if result.result else ("withheld" if pending else "not_requested")
        await self.emit({"event": "turn_diagnostic", "turn_id": self.turn_id, "capture_id": current.id,
                         "playback_generation": current.generation, "policy": policy,
                         "reason": reason or ("noncritical_words_only" if read_only else
                                             "playback_or_span_not_confirmable" if current.block_confirmation else
                                             "readback_not_acknowledged_at_onset" if pending and not current.proposal else
                                             result.intent),
                         "gemini": "invoked" if "gemini_ms" in result.metrics else "not_invoked",
                         "authorization": authorization})
        result.metrics["final_to_decision_ms"] = (perf_counter() - (current.final_at or start)) * 1000
        if current.final_at is not None and current.final_at >= end:
            result.metrics["speech_end_to_final_ms"] = (current.final_at - end) * 1000
        elif current.final_at is not None:
            result.metrics["final_before_speech_end_ms"] = (end - current.final_at) * 1000
        try:
            await self._speak(result, end)
        finally:
            self.answering = False

    def _booking_state(self) -> dict | None:
        """What the application remembers about the booking, for the private call files."""
        return None

    async def _listen_again(self, current: Utterance) -> tuple[str, tuple[RecognitionWord, ...]] | None:
        """Better words for this audio, or None to keep what live recognition wrote."""
        return None

    def _closed(self, current: Utterance, again: bool) -> None:
        """Mira stops listening to this turn and prepares her answer. `again` means that all its sound was heard twice."""

    def _keep_late(self, result: RecognitionResult, start: int) -> bool:
        """Whether these words, which came too late for their own turn, wait for the next one."""
        return False

    def _take_late(self, text: str, pending: dict | None) -> str:
        """The words that waited for this turn."""
        return ""

    def _pause(self, text: str) -> float:
        """Extra time for a caller who stopped in the middle of a sentence."""
        return 0

    def _agrees(self, text: str, pending: dict) -> bool:
        return confirms(text, pending["operation"])

    def _plannable(self, text: str, pending: dict | None, integrity_reason: str | None, minimum: float) -> bool:
        """Only a spoken "yes" can write, so only a "yes" still needs clear audio."""
        if not text or integrity_reason == "provider_failed":
            return False
        if not pending or not self._agrees(text, pending):
            return True
        return integrity_reason is None and minimum >= PHONE_YES_CONFIDENCE

    async def _unheard(self, current: Utterance, origin_at: float) -> None:
        """A sound without words. The telephone session decides whether to repeat itself."""

    async def _trace(self, current: Utterance, heard: str, evidence: str | None, minimum: float,
                     result: MiraTurn | None, planned: str) -> None:
        """Follow one caller turn through every stage, for the private call files."""
        if self.plan_all_speech:
            await self.emit({
                "event": "turn_trace", "turn": self.turn_id, "heard": heard, "lowest_word_confidence": round(minimum, 3),
                "heard_first": current.heard_first, "audio_note": evidence, "interrupted_mira": current.barged_in, "planned": planned, "sent_to_model": self.engine.planned_text if result else None,
                "tools": [call["name"] for call in result.tool_calls] if result else [],
                "timing_unsure": current.block_confirmation, "words_may_be_missing": current.doubtful,
                "not_spoken": getattr(self.engine, "not_spoken", "") if result else "", "feeling": getattr(self.engine, "feeling", "") if result else "",
                "intent": result.intent if result else "no_words", "reply": result.reply if result else "",
                "booking": self._booking_state(), "speech_end_to_reply_ms": round((perf_counter() - (current.ends_at or perf_counter())) * 1000),
                "model_ms": round(result.metrics.get("gemini_ms", 0)) if result else 0,
            })

    async def _speak(self, result: MiraTurn, origin_at: float) -> None:
        self._cancel_playback_timeout()
        self.playback_id += 1
        self.engine.state.intent = result.intent
        sent = perf_counter()
        playback = Playback(self.playback_id, sent, result.pending, self.turn_id, origin_at)
        self.playback = playback
        snapshot = self.engine.snapshot()
        await self.emit({
            "event": "speak", "id": playback.id, "turn_id": playback.turn_id,
            "text": result.reply, "intent": result.intent, "context": self.engine.state.public(),
            "pending": snapshot["pending"], "verified_patient": snapshot["verified_patient"],
            "result": result.result, "tool_events": snapshot["tool_events"], "metrics": result.metrics,
            "tool_calls": result.tool_calls, "usage": self.usage() if self.usage else None,
            "streaming": self.tts is not None,
        })
        self.playback_task = asyncio.create_task(self._expire_playback(playback))
        if self.tts:
            if self.stream_task and not self.stream_task.done():
                self.stream_task.cancel()
            self.stream_task = asyncio.create_task(self._stream(playback, result.reply))

    async def _stream(self, playback: Playback, text: str, attempt: int = 1) -> None:
        origin, first = perf_counter(), True
        try:
            async with aclosing(self.tts.stream(text)) as stream:
                async for chunk in stream:
                    if self.playback is not playback:
                        return
                    if first:
                        first = False
                        await self.emit({"event": "metrics", "turn_id": playback.turn_id,
                                         "values": {"tts_first_packet_ms": (perf_counter() - origin) * 1000}})
                    if not playback.server_voiced and pcm_onset(chunk) is not None:
                        playback.server_voiced = True
                        await self.emit({"event": "metrics", "turn_id": playback.turn_id,
                                         "values": {"tts_first_voiced_packet_ms": (perf_counter() - origin) * 1000}})
                    for offset in range(0, len(chunk), 3200):
                        if self.playback is not playback:
                            return
                        await self.emit({"event": "audio", "id": playback.id,
                                         "pcm": base64.b64encode(chunk[offset:offset + 3200]).decode("ascii")})
            if self.playback is playback and playback.server_voiced:
                playback.stream_complete = True
                await self.emit({"event": "audio_end", "id": playback.id, "usage": self.usage() if self.usage else None})
            elif self.playback is playback:
                raise MiraProviderError("Synthesis did not return voiced audio.")
        except (DeepgramSpeechError, MiraProviderError, OSError):
            if first and attempt < self.speech_attempts and self.playback is playback:
                await self._stream(playback, text, attempt + 1)
            elif self.playback is playback:
                self.playback = None
                self.playback_end_sample = self.timeline.cursor
                self._cancel_playback_timeout()
                await self.emit({"event": "clear", "playback_id": playback.id})
                await self.emit({"event": "status", "status": "tts_unavailable",
                                 "usage": self.usage() if self.usage else None})

    def _cancel_playback_timeout(self) -> None:
        if self.playback_task:
            self.playback_task.cancel()
            self.playback_task = None

    async def _expire_playback(self, playback: Playback) -> None:
        await asyncio.sleep(PLAYBACK_SECONDS)
        if self.playback is playback:
            self.playback = None
            self.playback_end_sample = self.timeline.cursor
            if self.stream_task:
                self.stream_task.cancel()
            await self.emit({"event": "clear", "playback_id": playback.id})
            await self.emit({"event": "status", "status": "playback_timeout"})

    async def on_playback(self, message: VoiceEvent) -> None:
        playback = self.playback
        if playback is None or playback.id != message.playback_id:
            return
        if self.tts and message.audio_kind != "live_pcm":
            return
        now = perf_counter()
        if message.event == "playback_failed":
            self._cancel_playback_timeout()
            self.playback = None
            self.playback_end_sample = self.timeline.cursor
            await self.emit({"event": "status", "status": "playback_failed"})
        elif message.event == "playback_started" and not playback.started:
            playback.started = True
            await self.emit({"event": "status", "status": "speaking"})
            await self.emit({"event": "metrics", "turn_id": playback.turn_id,
                             "values": {"tts_first_audio_ms": (now - playback.sent_at) * 1000,
                                        "total_response_ms": (now - playback.origin_at) * 1000}})
        elif message.event == "playback_voiced" and playback.started and not playback.voiced:
            playback.voiced = True
            if message.audio_kind:
                metric = {"local_voice": "first_voiced_event_ms", "live_pcm": "browser_first_voiced_ms",
                          "mock_audio": "first_mock_marker_ms"}[message.audio_kind]
                await self.emit({"event": "metrics", "turn_id": playback.turn_id,
                                 "values": {metric: (now - playback.origin_at) * 1000}})
        elif message.event == "playback_finished" and playback.started and playback.voiced and self.input is None:
            if self.tts and (not playback.stream_complete or not playback.server_voiced):
                return
            self._cancel_playback_timeout()
            self.playback = None
            self.completed_playback_id = playback.id
            self.playback_end_sample = self.timeline.cursor
            if self.date_clarification and self.date_clarification.playback_id == playback.id:
                self.date_clarification.expires_at = now + DATE_REPLY_SECONDS
            if playback.pending:
                pending = playback.pending
                with suppress(MiraError):
                    self.engine.repo.acknowledge(self.engine.owner, self.engine.session_id,
                                                 pending["id"], pending["generation"])
                    self.ack_at = now
                    self.ack_sample = self.timeline.cursor
            await self.emit({"event": "status", "status": "listening", "pending": self.engine.snapshot()["pending"]})
            await self._waiting_for_caller()

    async def _waiting_for_caller(self) -> None:
        """Mira has finished speaking. The telephone session notices when nobody answers."""

    async def stop(self) -> None:
        await self._stop_settling()
        self._cancel_playback_timeout()
        if self.stream_task:
            self.stream_task.cancel()
            with suppress(asyncio.CancelledError, RuntimeError, OSError):
                await self.stream_task
        if self.stt:
            await self.stt.close()
        if self.vad:
            await self.vad.cleanup()


class VoiceLevel:
    """How loud this caller speaks, so that a faint sound behind them does not stop Mira.

    In twelve saved calls of December 2026 real speech peaked between -14 and -35 dB. The sounds that stopped Mira for nothing
    were at -40 dB or less.
    """

    def __init__(self) -> None:
        self.frames: deque[float] = deque(maxlen=15)  # 0.3 seconds
        self.peak = -99.0
        self.last = -99.0
        self.usual: deque[float] = deque(maxlen=9)

    def add(self, pcm: bytes) -> float:
        samples = array("h", pcm)
        self.frames.append(sum(value * value for value in samples) / max(1, len(samples)))
        rows = list(self.frames)
        loudest = max(sum(rows[index:index + 5]) / 5 for index in range(max(1, len(rows) - 4)))
        level = 10 * math.log10(loudest / 32768**2 + 1e-10)
        self.peak = max(self.peak, level)
        return level

    def finished(self) -> None:
        self.last, self.peak = self.peak, -99.0

    def understood(self) -> None:
        """The last sound had words in it, so this is how loud the caller is."""
        if self.last > -60:
            self.usual.append(self.last)

    @property
    def voice(self) -> float:
        """A sound from this level on is the caller. Someone who speaks softly gets a lower level."""
        usual = sorted(self.usual)[len(self.usual) // 2] if self.usual else -24.0
        return max(-46.0, min(-37.0, usual - 14))


def pcm_onset(chunk: bytes) -> int | None:
    for offset in range(0, len(chunk) - 319, 160):
        samples = [int.from_bytes(chunk[index:index + 2], "little", signed=True)
                   for index in range(offset, offset + 320, 2)]
        if sum(sample * sample for sample in samples) >= len(samples) * 300**2:
            return offset
    return None
