"""Decode diagnostic uploads in memory using the configured FFmpeg tools."""

from __future__ import annotations

import json
import subprocess

from app.config import TELEPHONY_SAMPLE_RATE, Settings

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_UPLOAD_SECONDS = 120
FORMATS = {"mp3": "mp3", "wav": "wav", "m4a": "mov", "ogg": "ogg", "webm": "matroska"}


class UploadAudioError(ValueError):
    def __init__(self, message: str, *, browser_decode_rate: int | None = None):
        super().__init__(message)
        self.browser_decode_rate = browser_decode_rate


def convert_upload(settings: Settings, data: bytes, extension: str) -> tuple[int, bytes]:
    def run(program: str, args: list[str]) -> bytes:
        return subprocess.run(
            [program, *args], input=data, capture_output=True, check=True, timeout=20,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).stdout

    # Force a standalone audio container and allow only stdin for input. Embedded references
    # cannot open another file or a network URL. The original never needs a disk file.
    source = ["-v", "error", "-protocol_whitelist", "pipe", "-f", FORMATS[extension], "-i", "pipe:0"]
    try:
        info = json.loads(run(settings.ffprobe_path, [*source, "-select_streams", "a:0",
                                                     "-show_entries", "stream=sample_rate,duration", "-of", "json"]))
        rate = int(info["streams"][0]["sample_rate"])
        duration = info["streams"][0].get("duration")
    except (FileNotFoundError, PermissionError) as exc:
        raise UploadAudioError("FFmpeg or FFprobe is unavailable on the local backend.") from exc
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, IndexError) as exc:
        raise UploadAudioError("Could not read an audio track from this file. Check the file format.") from exc
    if duration and duration != "N/A" and float(duration) > MAX_UPLOAD_SECONDS + .05:
        raise UploadAudioError(f"Choose a recording no longer than {MAX_UPLOAD_SECONDS} seconds.")

    try:
        audio = run(settings.ffmpeg_path, ["-nostdin", "-xerror", *source, "-map", "0:a:0", "-vn", "-sn", "-dn",
                                           "-t", str(MAX_UPLOAD_SECONDS + 1), "-ar", str(TELEPHONY_SAMPLE_RATE),
                                           "-ac", "1", "-c:a", "pcm_mulaw", "-f", "mulaw", "pipe:1"])
    except (FileNotFoundError, PermissionError) as exc:
        raise UploadAudioError("FFmpeg or FFprobe is unavailable on the local backend.") from exc
    except (OSError, subprocess.SubprocessError) as exc:
        audio = b""
        failure = exc
    else:
        failure = None
    if not audio:
        # Phone M4A files can have their audio index at the end. Browser decoding can seek
        # through the complete in-memory file before passing a PCM WAV to the same converter.
        raise UploadAudioError("Could not decode audio samples from this file.",
                               browser_decode_rate=rate if extension == "m4a" else None) from failure
    if len(audio) > TELEPHONY_SAMPLE_RATE * MAX_UPLOAD_SECONDS:
        raise UploadAudioError(f"Choose a recording no longer than {MAX_UPLOAD_SECONDS} seconds.")
    return rate, audio
