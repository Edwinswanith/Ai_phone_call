"""Monotonic, content-free measurements for one voice call."""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter_ns
from typing import TYPE_CHECKING

from app.voice.interview_reply import PROCESS_UNAVAILABLE, RecruitmentScope
from app.voice.phase_audit import VoicePhaseAudit, latency_summary_ns

if TYPE_CHECKING:
    from app.voice.interview import InterviewQuestion

LATENCIES = {
    "stt": ("speech_end", "stt_final"),
    "turn_detection": ("stt_final", "user_finalized"),
    "gemini_first_token": ("gemini_started", "gemini_first_token"),
    "first_phrase": ("gemini_first_token", "first_phrase"),
    "gemini_request_to_first_token": ("gemini_request_started", "gemini_first_token"),
    "gemini_token_to_usable_phrase": ("gemini_first_token", "first_usable_phrase"),
    "voice_to_first_interim": ("speech_start", "stt_first_interim"),
    "tts_first_audio": ("tts_started", "tts_first_audio"),
    "synthesized_to_first_write": ("tts_first_audio", "audio_sent"),
    "end_to_end": ("speech_end", "audio_sent"),
    "end_to_end_voiced": ("speech_end", "voiced_audio_sent"),
    "first_write_to_voice": ("audio_sent", "voiced_audio_sent"),
    "playback_ack": ("checkpoint_sent", "playback_ack"),
    "total": ("speech_end", "completed"),
    "onset_to_vad": ("estimated_onset", "vad_confirmed"),
    "vad_to_interrupt": ("vad_confirmed", "interrupt_accepted"),
    "onset_to_clear": ("estimated_onset", "clear_written"),
    "clear_write": ("clear_enqueued", "clear_written"),
    "clear_to_ack": ("clear_written", "clear_ack_observed"),
    "estimated_onset_to_clear_ack": ("estimated_onset", "clear_ack_observed"),
    "interruption_to_replacement_write": ("interrupt_accepted", "replacement_audio_sent"),
    "interruption_to_replacement_voice": ("interrupt_accepted", "replacement_voiced_audio_sent"),
}
BARGE_IN_STARTS = {"estimated_onset", "vad_confirmed", "clear_enqueued", "clear_written", "interrupt_accepted"}


@dataclass
class VoiceTurn:
    id: int
    marks: dict[str, int]
    outcome: str = "active"
    reason: str | None = None
    user_message_id: int | None = None
    generation: int = 0
    superseded_by: int | None = None
    checkpoint_id: str | None = None
    guard_repeated_opening: bool = False
    keep_opening_greeting: bool = False
    discussing_recruitment: bool = False
    recruitment_scope: RecruitmentScope = "interview"
    recruitment_process_reply: str = PROCESS_UNAVAILABLE
    asked_to_repeat: bool = False
    automation_question: bool = False
    response_source: str = "gemini"
    application_reply: str | None = field(default=None, repr=False)
    candidate_question_ids: tuple[int, ...] = ()
    input_intent: str | None = None
    spoke_question: bool = False
    acknowledge_connection: bool = False
    hold_interviewer_question: bool = False
    interviewer_question_id: int | None = None
    replay_question: InterviewQuestion | None = field(default=None, repr=False)
    technical_question: bool = False
    candidate_answer_spoken: bool = False
    question_followup: str | None = field(default=None, repr=False)

    def mark(self, stage: str) -> None:
        self.marks.setdefault(stage, perf_counter_ns())

    def finish(self, outcome: str, reason: str | None = None) -> bool:
        if self.outcome != "active":
            return False
        self.outcome = outcome
        self.reason = reason
        self.mark(outcome)
        return True


@dataclass
class VoicePerformance:
    epoch: int = field(default_factory=perf_counter_ns)
    media_started_ns: int | None = None
    turns: dict[int, VoiceTurn] = field(default_factory=dict)
    current: VoiceTurn | None = None
    speech: dict[str, int] = field(default_factory=dict)
    barge_ins: list[dict[str, int]] = field(default_factory=list)
    phase_audit: VoicePhaseAudit | None = None
    transitions: list[dict[str, str | float]] = field(default_factory=list)

    def transition(self, status: str) -> None:
        self.transitions.append({"state": status, "elapsed_ms": round((perf_counter_ns() - self.epoch) / 1e6, 2)})
        self.transitions = self.transitions[-100:]

    @property
    def active(self) -> VoiceTurn | None:
        if self.current and self.current.outcome == "active":
            return self.current
        return None

    def begin(self) -> VoiceTurn:
        self.finish("cancelled", "superseded")
        turn = VoiceTurn(len(self.turns) + 1, self.speech)
        if self.current and self.current.outcome != "completed":
            self.current.superseded_by = turn.id
        turn.mark("user_finalized")
        self.speech = {}
        self.turns[turn.id] = turn
        self.current = turn
        return turn

    def interrupt(self, generation: int) -> dict[str, int]:
        accepted = perf_counter_ns()
        marks = {"generation": generation, "interrupt_accepted": accepted, "output_invalidated": accepted}
        for key in ("estimated_onset", "vad_confirmed"):
            if key in self.speech:
                marks[key] = self.speech[key]
        self.barge_ins.append(marks)
        self.barge_ins = self.barge_ins[-100:]
        return marks

    def audio_written(self, turn: VoiceTurn | None, generation: int, stamp: int, *, voiced: bool = False) -> None:
        if not turn or turn.outcome != "active" or turn.generation != generation:
            return
        turn.marks.setdefault("audio_sent", stamp)
        if voiced:
            turn.marks.setdefault("voiced_audio_sent", stamp)
        if self.barge_ins and self.barge_ins[-1]["generation"] + 1 == generation:
            self.barge_ins[-1].setdefault("replacement_audio_sent", stamp)
            if voiced:
                self.barge_ins[-1].setdefault("replacement_voiced_audio_sent", stamp)

    def finish(self, outcome: str, reason: str | None = None) -> bool:
        return bool(self.current and self.current.finish(outcome, reason))

    def public(self) -> dict:
        turns = self.turns.values()
        latency = {}
        for label, (start, end) in LATENCIES.items():
            samples = [turn.marks for turn in turns] if start not in BARGE_IN_STARTS else self.barge_ins
            values = [
                marks[end] - marks[start] for marks in samples
                if start in marks and end in marks and marks[start] <= marks[end]
            ]
            if values:
                latency[label] = latency_summary_ns(values)
        confirmed = [turn.marks["audio_sent"] - turn.marks["speech_end"] for turn in turns
                     if {"speech_end", "audio_sent", "playback_ack"} <= turn.marks.keys()
                     and turn.marks["speech_end"] <= turn.marks["audio_sent"] <= turn.marks["playback_ack"]]
        if confirmed:
            latency["confirmed_first_write"] = latency_summary_ns(confirmed)
        result = {
            "schema_version": 2,
            "media_start_ms": (round((self.media_started_ns - self.epoch) / 1e6, 2)
                               if self.media_started_ns is not None else None),
            "transitions": self.transitions,
            "active_turn_id": self.active.id if self.active else None,
            "completed": sum(turn.outcome == "completed" for turn in turns),
            "cancelled": sum(turn.outcome == "cancelled" for turn in turns),
            "failed": sum(turn.outcome == "failed" for turn in turns),
            "latency": latency,
            "barge_ins": [{"generation": marks["generation"], "marks_ms": {
                key: round((timestamp - self.epoch) / 1_000_000, 2)
                for key, timestamp in marks.items() if key != "generation"
            }} for marks in self.barge_ins],
            "turns": [{"id": turn.id, "outcome": turn.outcome, "reason": turn.reason,
                       "generation": turn.generation, "response_source": turn.response_source,
                       "input_intent": turn.input_intent, "candidate_question_ids": turn.candidate_question_ids,
                       "interviewer_question_id": turn.interviewer_question_id,
                       "replay_question_id": turn.replay_question.id if turn.replay_question else None,
                       "superseded_by": turn.superseded_by, "checkpoint_id": turn.checkpoint_id,
                       "response": {
                           "generated": "gemini_first_token" in turn.marks or "application_reply" in turn.marks,
                           "generation_finished": "gemini_completed" in turn.marks or "application_reply" in turn.marks,
                           "synthesized": "tts_first_audio" in turn.marks,
                           "sent": "audio_sent" in turn.marks,
                           "playback_confirmed": "playback_ack" in turn.marks,
                           "interrupted": turn.reason == "interrupted",
                           "cancelled": turn.outcome == "cancelled",
                           "failed": turn.outcome == "failed",
                       },
                       "marks_ms": {key: round((ts - self.epoch) / 1_000_000, 2) for key, ts in turn.marks.items()}}
                      for turn in turns],
        }
        if self.phase_audit:
            result["phase_audit"] = self.phase_audit.public()
        return result
