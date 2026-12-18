"""Align the two authorized telephone tracks without padding one from the other."""

from dataclasses import dataclass, field


@dataclass
class StereoRecording:
    start_ns: int
    sample_rate: int = 8000
    inbound: bytearray = field(default_factory=bytearray, repr=False)
    outbound: bytearray = field(default_factory=bytearray, repr=False)
    generation: int | None = None

    def sample_at(self, stamp_ns: int) -> int:
        return (stamp_ns - self.start_ns) * self.sample_rate // 1_000_000_000

    def add(self, audio: bytes, stamp_ns: int, *, outbound: bool, generation: int | None = None) -> None:
        samples = len(audio) // 2
        start = self.sample_at(stamp_ns) - (0 if outbound else samples)
        if start < 0:
            audio = audio[-start * 2:]
            start = 0
        if not audio:
            return
        track = self.outbound if outbound else self.inbound
        offset = start * 2
        if outbound and generation != self.generation:
            if self.generation is not None:
                del track[offset:]
            self.generation = generation
        # A short arrival jitter changes placement less than inserting a gap into a packet train.
        if offset - len(track) > (self.sample_rate * 2 * 60 // 1000 if track else 0):
            track.extend(bytes(offset - len(track)))
        track.extend(audio)

    def finish(self, end_ns: int) -> bytes:
        limit = max(0, self.sample_at(end_ns)) * 2
        left, right = self.inbound[:limit], self.outbound[:limit]
        frames = max(len(left), len(right)) // 2
        stereo = bytearray(frames * 4)
        stereo[:len(left) * 2:4] = left[::2]
        stereo[1:len(left) * 2:4] = left[1::2]
        stereo[2:len(right) * 2:4] = right[::2]
        stereo[3:len(right) * 2:4] = right[1::2]
        return bytes(stereo)
