"""Session-local audio coordinates. A socket write is not a provider acknowledgment."""

from dataclasses import dataclass
from struct import Struct

FRAME = 160
CAPTURE_HEADER = Struct(">III")


@dataclass(frozen=True)
class CapturePacket:
    epoch: int
    sequence: int
    offset: int


@dataclass
class ForwardedSpan:
    admitted: int
    provider: int
    length: int
    capture: CapturePacket | None


class SampleMap:
    def __init__(self) -> None:
        self.generation = 0
        self.written = 0
        self.spans: list[ForwardedSpan] = []

    def begin(self, generation: int) -> None:
        self.generation = generation
        self.written = 0
        self.spans.clear()

    def write(self, admitted: int, capture: CapturePacket | None) -> None:
        prior = self.spans[-1] if self.spans else None
        if prior and prior.admitted + prior.length == admitted and self._continues(prior, capture):
            prior.length += FRAME
        else:
            self.spans.append(ForwardedSpan(admitted, self.written, FRAME, capture))
        self.written += FRAME

    @staticmethod
    def _continues(prior: ForwardedSpan, capture: CapturePacket | None) -> bool:
        original = prior.capture
        if original is None or capture is None:
            return original is capture
        return (original.epoch == capture.epoch and original.offset + prior.length == capture.offset
                and original.sequence + prior.length // FRAME == capture.sequence)

    def offset(self, start: int, end: int) -> int | None:
        """Translate only a contiguous range with established ownership."""
        if not 0 <= start < end <= self.written:
            return None
        for span in reversed(self.spans):
            if span.provider <= start:
                return span.admitted - span.provider if end <= span.provider + span.length else None
        return None

    def evidence(self, start: int, end: int) -> list[dict]:
        return [{
            "generation": self.generation, "admitted": [span.admitted, span.admitted + span.length],
            "websocket_written": [span.provider, span.provider + span.length],
            "capture_epoch": span.capture.epoch if span.capture else None,
            "first_sequence": span.capture.sequence if span.capture else None,
            "source": [span.capture.offset, span.capture.offset + span.length] if span.capture else None,
        } for span in self.spans if span.provider < end and span.provider + span.length > start][-8:]
