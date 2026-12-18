"""Local conversion for the existing Sana speech diagnostics."""

import io
import json
import shutil
import struct
import subprocess
import wave

import pytest
from pipecat.audio import g711

from tests.test_sana_microphone import headers, microphone_client  # noqa: F401

URL = "/api/voice-lab/sana/speech-audio"


def wav_fixture(rate=24000, seconds=1):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setparams((2, 2, rate, 0, "NONE", "not compressed"))
        period = (struct.pack("<hh", 5000, 2500) * 12 + struct.pack("<hh", -5000, -2500) * 12)
        writer.writeframes(period * (rate * seconds // 24))
    return buffer.getvalue()


def upload(client, app, fmt, content):
    return client.post(URL, params={"format": fmt}, content=content,
                       headers=headers(app) | {"Content-Type": "application/octet-stream", "X-AiraLexo-Request": "dashboard"})


@pytest.mark.parametrize(("extension", "encoding"), [
    ("mp3", ["-c:a", "libmp3lame"]), ("wav", []),
    ("m4a", ["-c:a", "aac", "-movflags", "+faststart"]),
    ("ogg", ["-c:a", "libvorbis"]), ("webm", ["-c:a", "libopus"]),
])
def test_upload_formats_produce_8khz_mulaw(microphone_client, tmp_path, extension, encoding):
    client, app = microphone_client
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg and FFprobe are required")
    content = wav_fixture()
    if encoding:
        target = tmp_path / f"synthetic.{extension}"
        subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-f", "wav", "-i", "pipe:0", *encoding, str(target)],
                       input=content, capture_output=True, check=True, timeout=10)
        content = target.read_bytes()
    result = upload(client, app, extension, content)
    assert result.status_code == 200, result.text
    assert result.headers["cache-control"] == "private, no-store"
    assert result.headers["x-sana-telephone-rate"] == "8000"
    assert result.headers["x-sana-original-rate"] == ("48000" if extension == "webm" else "24000")
    assert 7800 <= len(result.content) <= 9000  # Lossy containers can carry some codec padding.
    pcm = g711.ulaw_to_pcm(result.content)
    assert len(pcm) == 2 * len(result.content) and len(set(pcm)) > 10


def test_accepts_audio_longer_than_the_microphone_limit(microphone_client):
    client, app = microphone_client
    result = upload(client, app, "wav", wav_fixture(rate=8000, seconds=21))
    assert result.status_code == 200
    assert len(result.content) == 21 * 8000


def test_long_upload_is_rejected_instead_of_silently_cut_off(microphone_client):
    client, app = microphone_client
    result = upload(client, app, "wav", wav_fixture(rate=8000, seconds=121))
    assert result.status_code == 422
    assert "120 seconds" in result.json()["detail"]


def test_upload_requires_operator_and_rejects_bad_format_or_size(microphone_client, monkeypatch):
    from app.api import sana_microphone

    client, app = microphone_client
    assert client.post(URL, params={"format": "wav"}, content=b"a").status_code == 401
    assert upload(client, app, "pdf", b"a").status_code == 415
    assert upload(client, app, "wav", b"not audio").status_code == 422
    monkeypatch.setattr(sana_microphone, "MAX_UPLOAD_BYTES", 8)
    assert upload(client, app, "wav", b"x" * 9).status_code == 413


def test_phone_m4a_can_fall_back_to_browser_decoding(microphone_client, tmp_path, monkeypatch):
    client, app = microphone_client
    target = tmp_path / "mobile.m4a"
    content = wav_fixture()
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", "pipe:0", "-c:a", "aac", str(target)],
                   input=content, capture_output=True, check=True, timeout=10)
    original = target.read_bytes()
    assert original.index(b"mdat") < original.index(b"moov")
    real_run = subprocess.run

    def nonseekable_input(args, **kwargs):
        if args[0] == "ffmpeg" and kwargs.get("input") == original:
            raise subprocess.CalledProcessError(1, args)
        return real_run(args, **kwargs)

    # Small files often fit FFmpeg's read-ahead buffer. Simulate a container that requires seeking.
    monkeypatch.setattr(subprocess, "run", nonseekable_input)
    result = upload(client, app, "m4a", original)
    assert result.status_code == 422, result.status_code
    assert json.loads(result.content)["browser_decode_rate"] == 24000
    assert upload(client, app, "wav", content).status_code == 200
