"""Opt-in Sana timing data. This observer never receives text or samples."""

from collections import defaultdict, deque
from dataclasses import dataclass, field
from math import ceil
from statistics import median
from time import perf_counter_ns


MAX_PACKET_SAMPLES = 8192
MAX_APPLICATION_RESPONSES = 120
AUDIT_RESPONSE_ID = "voice_audit_response_id"

FIXED_STAGES = {
    "application_queue_to_tts": ("queued", "tts_request_started"),
    "application_tts_first_audio": ("tts_request_started", "first_synthesized_audio"),
    "application_first_audio_to_wire": ("first_synthesized_audio", "first_outbound_audio"),
    "application_queue_to_first_wire": ("queued", "first_outbound_audio"),
    "application_queue_to_first_voiced_wire": ("queued", "first_voiced_outbound_audio"),
    "application_first_wire_to_voice": ("first_outbound_audio", "first_voiced_outbound_audio"),
    "application_queue_to_last_wire": ("queued", "last_outbound_audio"),
    "application_queue_to_playback_ack": ("queued", "playback_ack"),
    "application_checkpoint_to_playback_ack": ("checkpoint_sent", "playback_ack"),
}

GATE_STAGES = {
    "opening_voice_to_interim": ("first_voice_received", "first_interim"),
    "opening_last_voice_to_final": ("last_voice_received", "last_final"),
    "opening_final_to_aggregation": ("last_final", "aggregation_finished"),
    "opening_aggregation_to_decision": ("aggregation_finished", "decision"),
}


def latency_summary_ns(values: list[int]) -> dict:
    ordered = sorted(values)
    if not ordered:
        return {"n": 0, "median_ms": None, "p90_ms": None, "p95_ms": None, "max_ms": None}
    return {"n": len(values), "median_ms": round(median(ordered) / 1e6, 1),
            "p90_ms": round(ordered[ceil(len(values) * .90) - 1] / 1e6, 1),
            "p95_ms": round(ordered[ceil(len(values) * .95) - 1] / 1e6, 1),
            "max_ms": round(ordered[-1] / 1e6, 1)}


@dataclass
class AuditSequence:
    label: str
    generation: int | None = None
    prompt_id: int | None = None
    attempt: int | None = None
    marks: dict[str, int] = field(default_factory=dict)

    def mark(self, event: str, stamp: int | None, latest: bool) -> None:
        at = perf_counter_ns() if stamp is None else stamp
        if latest:
            self.marks[event] = at
        else:
            self.marks.setdefault(event, at)

    def public(self, epoch: int) -> dict:
        return {"label": self.label, "generation": self.generation, "prompt_id": self.prompt_id, "attempt": self.attempt,
                "marks_ms": {key: round((value - epoch) / 1e6, 3) for key, value in self.marks.items()}}


@dataclass
class VoicePhaseAudit:
    epoch: int
    packet_spans: deque[tuple[int, int, int]] = field(default_factory=lambda: deque(maxlen=MAX_PACKET_SAMPLES))
    admitted_packets: int = 0
    admitted_pcm_bytes: int = 0
    forwarded_packets: int = 0
    forwarded_pcm_bytes: int = 0
    application_responses: dict[int, AuditSequence] = field(default_factory=dict)
    gates: dict[tuple[int, int], AuditSequence] = field(default_factory=dict)
    response_count: int = 0

    def admit(self, pcm_bytes: int) -> None:
        self.admitted_packets += 1
        self.admitted_pcm_bytes += pcm_bytes

    def forward(self, received: int, send_start: int, send_end: int, pcm_bytes: int) -> None:
        self.forwarded_packets += 1
        self.forwarded_pcm_bytes += pcm_bytes
        self.packet_spans.append((received, send_start, send_end))

    def queue_response(self, label: str, generation: int | None, prompt_id: int | None, *,
                       attempt: int | None = None) -> int | None:
        self.response_count += 1
        if len(self.application_responses) >= MAX_APPLICATION_RESPONSES:
            return None
        sequence = AuditSequence(label, generation, prompt_id, attempt)
        sequence.mark("queued", None, False)
        self.application_responses[self.response_count] = sequence
        return self.response_count

    def response(self, identifier: int | None, event: str, *, latest: bool = False) -> None:
        if identifier in self.application_responses:
            self.application_responses[identifier].mark(event, None, latest)

    def gate(self, identifier: int, phase: str, event: str, *, stamp: int | None = None,
             latest: bool = False, attempt: int = 0) -> None:
        key = (identifier, attempt)
        if key not in self.gates:
            if len(self.gates) >= MAX_APPLICATION_RESPONSES:
                return
            self.gates[key] = AuditSequence(phase, prompt_id=identifier, attempt=attempt)
        self.gates[key].mark(event, stamp, latest)

    def public(self) -> dict:
        samples = defaultdict(list)
        for received, start, end in self.packet_spans:
            if received <= start <= end:
                samples["receive_to_stt_send_start"].append(start - received)
                samples["stt_send_await"].append(end - start)
                samples["receive_to_stt_send_end"].append(end - received)
        for sequences, stages in ((self.application_responses, FIXED_STAGES), (self.gates, GATE_STAGES)):
            for sequence in sequences.values():
                for label, (start, end) in stages.items():
                    marks = sequence.marks
                    if start in marks and end in marks and marks[start] <= marks[end]:
                        samples[label].append(marks[end] - marks[start])
        latency = {name: latency_summary_ns(samples[name]) for name in (
            "receive_to_stt_send_start", "stt_send_await", "receive_to_stt_send_end", *FIXED_STAGES, *GATE_STAGES,
        )}
        return {
            "admitted_packets": self.admitted_packets, "admitted_pcm_bytes": self.admitted_pcm_bytes,
            "forwarded_packets": self.forwarded_packets, "forwarded_pcm_bytes": self.forwarded_pcm_bytes,
            "retained_packet_spans": len(self.packet_spans), "application_responses_total": self.response_count,
            "omitted_packet_spans": self.forwarded_packets - len(self.packet_spans),
            "latency": latency,
            "application_responses": [{"id": key, **value.public(self.epoch)}
                                      for key, value in self.application_responses.items()],
            "opening_gates": [value.public(self.epoch) for value in self.gates.values()],
        }
