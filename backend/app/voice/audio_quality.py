"""Aggregate decoded caller PCM levels without retaining audio."""

from array import array
from dataclasses import dataclass
from math import log10, sqrt
from sys import byteorder

PCM_MAX = 32768
MULAW_MAX = 32124
ACTIVE_RMS_THRESHOLD = 260


@dataclass
class InboundAudioLevels:
    total_samples: int = 0
    active_samples: int = 0
    quiet_samples: int = 0
    active_energy: int = 0
    quiet_energy: int = 0
    peak: int = 0
    codec_full_scale_samples: int = 0

    def observe(self, pcm: bytes) -> None:
        if not pcm or len(pcm) % 2:
            return
        samples = array("h", pcm)
        if byteorder != "little":
            samples.byteswap()
        count = len(samples)
        energy = sum(sample * sample for sample in samples)
        peak = max(max(samples), -min(samples))
        self.total_samples += count
        self.peak = max(self.peak, peak)
        if peak >= MULAW_MAX:
            self.codec_full_scale_samples += sum(abs(value) >= MULAW_MAX for value in samples)
        if energy >= ACTIVE_RMS_THRESHOLD ** 2 * count:
            self.active_samples += count
            self.active_energy += energy
        else:
            self.quiet_samples += count
            self.quiet_energy += energy

    def public(self) -> dict | None:
        if not self.total_samples:
            return None

        def dbfs(value: float) -> float | None:
            return round(20 * log10(value / PCM_MAX), 1) if value > 0 else None

        active = dbfs(sqrt(self.active_energy / self.active_samples)) if self.active_samples else None
        quiet = dbfs(sqrt(self.quiet_energy / self.quiet_samples)) if self.quiet_samples else None
        return {
            "active_rms_dbfs": active, "quiet_rms_dbfs": quiet, "peak_dbfs": dbfs(self.peak),
            "codec_full_scale_samples": self.codec_full_scale_samples, "samples": self.total_samples,
            "active_samples": self.active_samples,
            "level_separation_db": round(active - quiet, 1) if active is not None and quiet is not None else None,
        }
