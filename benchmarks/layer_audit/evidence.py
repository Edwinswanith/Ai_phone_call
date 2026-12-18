"""Verify the authorized historical evidence and pin the unchanged baseline."""

from __future__ import annotations

import json
import re
import subprocess
import wave
import zipfile
from datetime import datetime
from hashlib import sha256
from pathlib import Path

import numpy as np

from benchmarks.voice_baseline.simulator.planning import snapshot
from .local import IST, PROJECT, ROOT, write_json

CALL_ID = "96656f1e-54f6-4f52-9773-2ddbe61f8ecd"
CALL_DIR = PROJECT / "backend" / "recordings" / "2026-12-11" / (
    "Aira_2026-12-11_12-24-37_IST_" + CALL_ID
)
REPLAY_ZIP = ROOT / "Aira-Deepgram-Replay.zip"
LAB_RUN = "eb8eab3d74b34626ad23944046554a5e"
REPLAY_CHANNELS = ("caller_only.wav", "assistant_reference.wav")
HISTORICAL_NAMES = {"manifest.json", "README.txt", *REPLAY_CHANNELS}


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return sha256(handle.read()).hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_replay(settings, out: Path) -> tuple[dict, dict]:
    metadata = read_json(CALL_DIR / "metadata.json")
    transcript = read_json(CALL_DIR / "transcript.json")
    requested = datetime.fromisoformat(metadata["created_at"]).astimezone(IST)
    if (metadata["id"] != CALL_ID or transcript["internal_call_id"] != CALL_ID
            or requested.strftime("%Y-%m-%d %H:%M:%S") != "2026-12-11 12:24:37"
            or any(metadata[active] != transcript[saved] for active, saved in
                   (("call_uuid", "plivo_call_uuid"), ("started_at", "started_at"), ("ended_at", "ended_at")))):
        raise ValueError("Historical metadata and transcript do not match the authorized call.")
    if (metadata["recording_consent"] != "granted" or metadata.get("recording_withdrawn_at")
            or not metadata["consent_prompt_played"]):
        raise ValueError("The historical recording does not have current retained consent evidence.")
    out.mkdir()
    with zipfile.ZipFile(REPLAY_ZIP) as archive:
        if len(archive.infolist()) != len(HISTORICAL_NAMES) or set(archive.namelist()) != HISTORICAL_NAMES:
            raise ValueError("Unexpected entries in replay archive.")
        manifest = json.loads(archive.read("manifest.json"))
        for filename in REPLAY_CHANNELS:
            details = archive.getinfo(filename)
            if not 1 <= details.file_size <= 3_000_000:
                raise ValueError("Unexpected replay channel byte size.")
            payload = archive.read(filename)
            if sha256(payload).hexdigest() != manifest["files"][filename]:
                raise ValueError("Replay channel hash does not match the supplied manifest.")
            (out / filename).write_bytes(payload)
    reference = CALL_DIR / "Aira_2026-12-11_12-24-37_IST.mp3"
    if Path(manifest["source_filename"]).name != reference.name or digest(reference) != manifest["source_sha256"]:
        raise ValueError("Replay source MP3 hash does not match the historical call.")
    decoded = subprocess.check_output([settings.ffmpeg_path, "-nostdin", "-v", "error", "-i", str(reference),
                                       "-map", "0:a:0", "-c:a", "pcm_s16le", "-f", "s16le", "-"], timeout=30)
    stereo = np.frombuffer(decoded, dtype="<i2").reshape(-1, 2)
    audio_info = {}
    for i, channel in enumerate(REPLAY_CHANNELS):
        with wave.open(str(out / channel), "rb") as audio:
            if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (8000, 1, 2):
                raise ValueError("Caller replay requires mono PCM16 at 8 kHz.")
            if audio.getnframes() != manifest["decoded_samples_per_channel"]:
                raise ValueError("Replay sample count does not match the manifest.")
            pcm = np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2")
        if not np.array_equal(pcm, stereo[:, i]):
            raise ValueError("Independent MP3 decoding did not reproduce the stated channel.")
        audio_info[channel] = {
            "samples": len(pcm), "seconds": len(pcm) / 8000, "source_channel": ("left", "right")[i],
            "peak_pcm16": int(np.max(np.abs(pcm.astype(np.int32)))), "sha256": manifest["files"][channel],
        }

    runtime = PROJECT / "backend" / ".venv-phase2" / "preflight-tools" / "runtime"
    log_marks = []
    for log in sorted(runtime.glob("backend-*.log")):
        with log.open(encoding="utf-8", errors="replace") as handle:
            matching = [line for line in handle if CALL_ID in line]
        if matching:
            # Record the audit inventory without copying unrelated requests or raw addresses.
            log_marks.append({"file": log.name, "lines_with_call_id": len(matching),
                              "media_start": sum("WebSocket start confirmed" in line for line in matching),
                              "callback": sum("Authenticated Plivo" in line for line in matching)})

    media_start = datetime.fromisoformat(metadata["started_at"])
    authorized = datetime.fromisoformat(metadata["recording_authorized_at"])
    recording_start = (authorized - media_start).total_seconds()
    recording_end_if_linear = recording_start + audio_info["caller_only.wav"]["seconds"]
    turn_data = metadata["performance"]
    uncertain = {row["id"]: round(row["marks_ms"]["cancelled"] - row["marks_ms"]["gemini_started"], 2)
                 for row in turn_data["turns"] if "gemini_started" in row["marks_ms"]
                 and "cancelled" in row["marks_ms"] and "gemini_first_token" not in row["marks_ms"]}
    clear_ack = [row["marks_ms"]["clear_ack_observed"] - row["marks_ms"]["clear_written"]
                 for row in turn_data["barge_ins"] if {"clear_ack_observed", "clear_written"} <= row["marks_ms"].keys()]
    counts = metadata["diagnostics"]
    evidence = {
        "requested_at_ist": requested.isoformat(), "recording_authorized_after_media_seconds": recording_start,
        "recording_would_outlast_media_if_linear_seconds": round(recording_end_if_linear - metadata["duration_seconds"], 6),
        "media_session_seconds": metadata["duration_seconds"], "sha256": digest(reference),
        "audio": audio_info, "log_inventory": log_marks,
        "transcript_customer_segments": sum(row["speaker"] == "customer" for row in transcript["utterances"]),
        "transcript_played_replies": sum(row["speaker"] == "assistant" for row in transcript["utterances"]),
        "prompt": {"version": metadata["prompt_version"], "profile": metadata["prompt_profile"],
                   "fingerprint": metadata["prompt_fingerprint"], "served_model": None},
        "audio_endpoints": {"stt": metadata["stt"], "llm": metadata["llm"], "tts": metadata["tts"]},
        "recording_consent": metadata["recording_consent"], "recognition": metadata["recognition"],
        "performance": turn_data, "clear_to_provider_ack_ms": clear_ack,
        "cancelled_before_first_token_ms": uncertain, "diagnostics": counts,
        "provider_hangup_name": metadata["provider_hangup_name"], "raw_media_or_provider_deltas_available": False,
    }
    # The authorized export is useful evidence but is never used as WER ground truth.
    (out / "historical-transcript.txt").write_bytes((CALL_DIR / "transcript.txt").read_bytes())
    write_json(out / "historical-transcript.json", transcript, exclusive=True)
    return evidence, manifest


def baseline(settings, directory: Path) -> dict:
    """Pin source/configuration hashes and immutable historical evidence."""
    current = snapshot(settings, PROJECT)
    configured = current["gemini"]
    comparison = PROJECT / "benchmarks" / "voice_lab"
    old = read_json(comparison / "configuration_snapshots" / (LAB_RUN + ".json"))["config"]
    old_result = comparison / "results" / LAB_RUN / "status.json"
    old_status = read_json(old_result)
    checks = {name: value == old["source_sha256"].get(name) for name, value in current["source_sha256"].items()}
    previous = []
    for row in old_status["rows"]:
        if row["engine"] != "cascade" or row["id"] not in {"interrupt-800", "business-memory", "failure-interrupted"}:
            continue
        selected = []
        for request in row.get("gemini_requests", []):
            messages = request.get("messages", [])
            latest = next((message.get("text", "") for message in reversed(messages) if message.get("role") == "user"), "")
            if re.search(r"(what can you do|purpose of this call|can you help me with my business|real person)",
                         latest, flags=re.I):
                selected.append(request)
        previous.append({"scenario": row["id"], "matched_requests": selected, "previous_baseline": LAB_RUN})
    safe_current = {**current, "default_instruction_sha256": {
        lang: sha256(value.encode("utf-8")).hexdigest()[:16] for lang, value in current["default_system_instructions"].items()}}
    evidence, manifest = verify_replay(settings, directory / "historical")
    result = {"historical": evidence, "runtime": safe_current, "previous_benchmark_result_sha256": digest(old_result),
              "previous_benchmark_code_matches": checks, "previous_benchmark_config_matches": {
                  key: current[key] == old[key] for key in ("gemini", "stt", "tts", "prompt_version", "prompt_profile")
              }, "historical_replay_manifest": manifest,
              "current_model": configured["model"], "preserved_as": "unchanged cascade baseline"}
    write_json(directory / "evidence.json", result, exclusive=True)
    write_json(directory / "previous-synthetic-wire-evidence.json", previous, exclusive=True)
    return result
