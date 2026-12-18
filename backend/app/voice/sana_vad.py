"""Use high-confidence local speech evidence during Sana playback."""

from array import array
from collections.abc import Callable

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams, VADState

FAST_CONFIDENCE = 0.90
FAST_RMS = 1200
FAST_PEAK_WINDOW_RMS = 2800
FAST_WINDOWS = 2
LOUD_ONSET_CONFIDENCE = 0.85
FOLLOWING_CONFIDENCE = 0.975


class SanaPlaybackVAD(SileroVADAnalyzer):
    def __init__(self, *, sample_rate: int, params: VADParams, playback_active: Callable[[], bool]):
        super().__init__(sample_rate=sample_rate, params=params)
        self.playback_active = playback_active
        self.armed = False
        self.strong_windows = 0
        self.peak_window = False
        self.loud_onset = False
        self.fast_confirmation = False

    @property
    def fast_start_seconds(self) -> float:
        return FAST_WINDOWS * self.num_frames_required() / self.sample_rate

    async def analyze_audio(self, buffer: bytes) -> VADState:
        self.armed = self.playback_active()
        return await super().analyze_audio(buffer)

    def voice_confidence(self, buffer: bytes):
        confidence = super().voice_confidence(buffer)
        if (self.armed and self._vad_state in (VADState.QUIET, VADState.STARTING)
                and confidence >= LOUD_ONSET_CONFIDENCE):
            samples = array("h", buffer)
            energy = sum(sample * sample for sample in samples)
            # A short burst at a window edge can raise RMS in two windows without
            # sustained speech in the second. Keep the normal detector as fallback.
            active_samples = sum(abs(sample) >= FAST_RMS // 2 for sample in samples)
            sustained = active_samples * 2 >= len(samples)
            peak = energy >= len(samples) * FAST_PEAK_WINDOW_RMS**2
            preceded_by_loud_onset = self.loud_onset
            self.loud_onset = bool(sustained and peak and confidence < FAST_CONFIDENCE)
            if sustained and confidence >= FAST_CONFIDENCE and energy >= len(samples) * FAST_RMS**2:
                # An onset split across Silero windows can leave one loud window
                # just below the fast gate. Require near-certain speech right after it.
                corroborated = preceded_by_loud_onset and bool(confidence >= FOLLOWING_CONFIDENCE)
                self.strong_windows += 1 + int(corroborated)
                self.peak_window |= peak or corroborated
                return confidence
        else:
            self.loud_onset = False
        self.strong_windows = 0
        self.peak_window = False
        return confidence

    def _run_analyzer(self, buffer: bytes) -> VADState:
        self.fast_confirmation = False
        state = super()._run_analyzer(buffer)
        if (state in (VADState.QUIET, VADState.STARTING) and self.armed
                and self.strong_windows >= FAST_WINDOWS and self.peak_window):
            # The normal loudness gate uses a smoothed 400 ms window. Strong evidence
            # in two consecutive 32 ms model windows can establish an earlier start.
            self.fast_confirmation = True
            self.strong_windows = 0
            self.peak_window = False
            self._vad_starting_count = 0
            self._vad_state = VADState.SPEAKING
        return self._vad_state
