"""Private, bounded filesystem storage for the single local worker."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import secrets
import subprocess
import unicodedata
import wave
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from uuid import UUID, uuid4

from app.config import BACKEND_DIR, Settings
from app.voice.session import Conversation

logger = logging.getLogger(__name__)
AUDIO_ARTIFACTS = {"conversation.mp3", "conversation.wav"}
WEB_CALL_AUDIT = "web-call-audit.json"
ARTIFACTS = AUDIO_ARTIFACTS | {"transcript.txt", "transcript.json", "metadata.json", WEB_CALL_AUDIT}
INTERVIEW_APPLICATION = "interview-application.json"
PERSONAL_TEST_TRACE = "personal-test-trace.json"
DAY = re.compile(r"^\d{4}-\d{2}-\d{2}$")
RECORDING_FOLDER = re.compile(r"(.{1,32}_\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_IST)_([0-9a-f-]{36})")
INDIA_TIME = timezone(timedelta(hours=5, minutes=30), "IST")


def write_json(target: Path, value: object) -> None:
    tmp = target.with_name(f".{uuid4().hex}.tmp")
    try:
        tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)


def valid_id(value: str) -> bool:
    try:
        return str(UUID(value)) == value
    except (ValueError, AttributeError, TypeError):
        return False


def folder_call_id(folder: Path) -> str:
    named = RECORDING_FOLDER.fullmatch(folder.name)
    return named[2] if named else folder.name


def audio_path(folder: Path, artifact: str) -> Path:
    named = RECORDING_FOLDER.fullmatch(folder.name)
    return folder / (named[1] + Path(artifact).suffix if named else artifact)


class ConversationStore:
    def __init__(self, settings: Settings):
        path = settings.recordings_dir
        self.root = (BACKEND_DIR / path if not path.is_absolute() else path).resolve()
        self.settings = settings
        self._suppressed: set[str] = set()
        self._reservation = self.root / ".active-conversation.json"

    def pending(self) -> dict | None:
        try:
            return json.loads(self._reservation.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None

    def save_pending(self, attempt: dict) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        write_json(self._reservation, attempt)

    def release_pending(self) -> None:
        self._reservation.unlink(missing_ok=True)

    def save_attempt(self, attempt: dict) -> None:
        folder = self._record_folder(attempt["id"], attempt["created_at"], attempt.get("agent_name") or "Aira")
        folder.mkdir(parents=True, exist_ok=True)
        write_json(folder / "metadata.json", attempt)

    def save_interview_application(self, call: Conversation) -> None:
        assert call.interview is not None
        folder = self._record_folder(call.id, call.created_at, call.request.agent_name)
        folder.mkdir(parents=True, exist_ok=True)
        write_json(folder / INTERVIEW_APPLICATION, {
            **call.interview.application.model_dump(), "organization": call.interview.spoken_organization,
            "practice": call.interview.personal_test or call.interview.local_microphone,
        })

    def attempt(self, call_id: str) -> dict | None:
        path = self.file(call_id, "metadata.json")
        if path:
            return json.loads(path.read_text(encoding="utf-8"))
        return None

    def _optouts(self) -> dict:
        file = self.root / ".opt-outs.json"
        if not file.exists():
            return {"salt": "", "recipients": []}
        return json.loads(file.read_text(encoding="utf-8"))

    def is_opted_out(self, number: str) -> bool:
        if number in self._suppressed:
            return True
        data = self._optouts()
        digest = hashlib.sha256((data["salt"] + number).encode()).hexdigest()
        return digest in data["recipients"]

    def opt_out(self, number: str) -> None:
        self._suppressed.add(number)
        data = self._optouts()
        data["salt"] = data["salt"] or secrets.token_hex(32)
        digest = hashlib.sha256((data["salt"] + number).encode()).hexdigest()
        if digest not in data["recipients"]:
            data["recipients"].append(digest)
            self.root.mkdir(parents=True, exist_ok=True)
            write_json(self.root / ".opt-outs.json", data)

    def _folders(self):
        if not self.root.is_dir():
            return
        for day in self.root.iterdir():
            if day.is_symlink() or not day.is_dir() or not DAY.fullmatch(day.name) or day.resolve().parent != self.root:
                continue
            for call in day.iterdir():
                if valid_id(folder_call_id(call)) and not call.is_symlink() and call.is_dir() and call.resolve().parent == day:
                    yield call

    def find(self, call_id: str) -> Path | None:
        if not valid_id(call_id):
            return None
        return next((folder for folder in self._folders() if folder_call_id(folder) == call_id), None)

    def _record_folder(self, call_id: str, created_at: str, agent_name: str) -> Path:
        name = unicodedata.normalize("NFC", agent_name)
        safe_name = "".join(char if char.isalnum() or unicodedata.category(char).startswith("M") else "-" for char in name)
        safe_name = re.sub(r"-+", "-", safe_name).strip("-")[:32].rstrip("-") or "Aira"
        started = datetime.fromisoformat(created_at).astimezone(INDIA_TIME)
        folder = self.root / f"{started:%Y-%m-%d}" / f"{safe_name}_{started:%Y-%m-%d_%H-%M-%S}_IST_{call_id}"
        if folder.is_dir() and not folder.is_symlink() and folder.resolve().parent == folder.parent:
            return folder
        if existing := self.find(call_id):
            return existing
        if folder.resolve() != folder:
            raise OSError("Unsafe recording folder")
        return folder

    def file(self, call_id: str, name: str) -> Path | None:
        if name not in ARTIFACTS or (folder := self.find(call_id)) is None:
            return None
        file = audio_path(folder, name) if name in AUDIO_ARTIFACTS else folder / name
        return file if file.is_file() and not file.is_symlink() and file.resolve().parent == folder else None

    def delete(self, call_id: str) -> None:
        folder = self.find(call_id)
        if folder is not None:
            self._delete_folder(folder)

    @staticmethod
    def _delete_folder(folder: Path) -> None:
        for name in ARTIFACTS | {INTERVIEW_APPLICATION, PERSONAL_TEST_TRACE}:
            path = audio_path(folder, name) if name in AUDIO_ARTIFACTS else folder / name
            path.unlink(missing_ok=True)
        try:
            folder.rmdir()
            folder.parent.rmdir()
        except OSError:
            pass

    def prune(self) -> None:
        utc_now = datetime.now(UTC)
        retention = timedelta(days=self.settings.recording_retention_days)
        cutoff_utc = utc_now.date() - retention
        cutoff_india = utc_now.astimezone(INDIA_TIME).date() - retention
        for folder in list(self._folders()):
            try:
                day = datetime.strptime(folder.parent.name, "%Y-%m-%d").date()
                cutoff = cutoff_india if RECORDING_FOLDER.fullmatch(folder.name) else cutoff_utc
                if day <= cutoff:
                    self._delete_folder(folder)
            except ValueError:
                continue

    def history(self) -> list[dict]:
        self.prune()
        entries = []
        for folder in self._folders():
            record = folder / "metadata.json"
            if record.is_symlink() or not record.is_file():
                continue
            try:
                item = json.loads(record.read_text(encoding="utf-8"))
                if item["recording_status"] == "mp3_ready" and not audio_path(folder, "conversation.mp3").is_file():
                    item["recording_status"] = "missing"
                entries.append(item)
            except (OSError, ValueError, KeyError):
                continue
        pending = self.pending()
        if pending and all(item["id"] != pending["call"]["id"] for item in entries):
            entries.append(pending["call"])
        return sorted(entries, key=lambda item: item.get("created_at", ""), reverse=True)

    def save(self, call: Conversation) -> Path:
        folder = self._record_folder(call.id, call.created_at, call.request.agent_name)
        folder.mkdir(parents=True, exist_ok=True)
        if call.consent == "granted" and call.record_audio and call.audio:
            self._save_audio(folder, call)
        elif call.record_audio:
            call.recording_status = {"granted": "no_audio", "withdrawn": "discarded"}.get(call.consent, "not_authorized")
        if call.can_retain_transcript and call.transcript:
            transcript = {
                "internal_call_id": call.id, "plivo_call_uuid": call.call_uuid,
                "started_at": call.started_at, "ended_at": call.ended_at, "utterances": call.transcript,
            }
            assistant_label = call.request.agent_name if call.interview else "AI"
            if call.interview:
                transcript["interviewer_name"] = assistant_label
                transcript["organization"] = call.interview.spoken_organization
                transcript["practice"] = call.interview.personal_test or call.interview.local_microphone
            write_json(folder / "transcript.json", transcript)
            with (folder / "transcript.txt").open("w", encoding="utf-8") as handle:
                for item in call.transcript:
                    seconds = int(item["seconds"])
                    stamp = f"{seconds // 3600:02}:{seconds // 60 % 60:02}:{seconds % 60:02}"
                    label = assistant_label if item["speaker"] == "assistant" else "Customer"
                    handle.write(f"[{stamp}] {label}: {item['text']}\n")
            call.transcript_status = "available"
        elif call.retain_transcript:
            call.transcript_status = {"granted": "no_transcript", "withdrawn": "discarded"}.get(call.consent, "not_authorized")
        self.save_metadata(folder, call)
        if call.interview and call.interview.personal_test and call.can_retain_transcript:
            write_json(folder / PERSONAL_TEST_TRACE, {
                "call_id": call.id, "authorized_at": call.recording_authorized_at,
                "events": call.personal_trace, "events_omitted": call.diagnostics.get("personal_trace_events_omitted", 0),
                "performance": call.performance.public(), "error": call.error, "error_component": call.error_component,
                "priority_jd_requirements": (call.interview_report or {}).get("priority_jd_requirements", []),
            })
        return folder

    def save_metadata(self, folder: Path, call: Conversation) -> None:
        write_json(folder / "metadata.json", {
            **call.public(), "telephony_provider": "plivo", "events": call.events,
            "stt": {"provider": "deepgram", "model": self.settings.deepgram_model},
            "llm": {"provider": "gemini", "model": self.settings.gemini_model},
            "tts": {
                "provider": "deepgram", "family": "flux",
                "english_model": (self.settings.sana_tts_english_model if call.interview
                                  else self.settings.deepgram_tts_english_model),
                "tamil_model": self.settings.deepgram_tts_tamil_model,
            },
            **({"voice_options": call.voice_options} if call.voice_options else {}),
            "turn_count": sum(item["speaker"] == "customer" for item in call.transcript),
            "interruptions": call.interruptions, "do_not_call": call.opted_out,
            "recording_source": "Synchronized incoming and transmitted audio. PSTN playback may differ.",
        })

    def _save_audio(self, folder: Path, call: Conversation) -> None:
        wav = audio_path(folder, "conversation.wav")
        mp3 = audio_path(folder, "conversation.mp3")
        partial = folder / ".encoding.mp3"
        if mp3.is_file():
            call.recording_status = "mp3_ready"
            return
        with wave.open(str(wav), "wb") as output:
            output.setparams((2, 2, 8000, 0, "NONE", "not compressed"))
            for chunk in call.audio:
                output.writeframes(chunk)
        call.recording_duration = round(sum(map(len, call.audio)) / 32000, 3)
        call.recording_status = "wav_fallback"
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            subprocess.run([
                self.settings.ffmpeg_path, "-nostdin", "-v", "error", "-y", "-i", str(wav),
                "-codec:a", "libmp3lame", "-b:a", "96k", str(partial),
            ], capture_output=True, check=True, timeout=60, creationflags=flags)
            validation = subprocess.run([
                self.settings.ffprobe_path, "-v", "error", "-select_streams", "a:0",
                "-show_entries", "stream=codec_name,channels:format=duration", "-of", "json", str(partial),
            ], capture_output=True, check=True, timeout=15, creationflags=flags)
            probe = json.loads(validation.stdout)
            stream = probe["streams"][0]
            if stream["codec_name"] != "mp3" or stream["channels"] != 2 or float(probe["format"]["duration"]) <= 0:
                raise ValueError("Invalid MP3 output")
            partial.replace(mp3)
            wav.unlink()
            call.recording_status = "mp3_ready"
        except (OSError, subprocess.SubprocessError, ValueError, KeyError, IndexError):
            logger.warning("MP3 conversion failed for %s. The original WAV was retained.", call.id)
        finally:
            partial.unlink(missing_ok=True)

    async def save_async(self, call: Conversation) -> Path:
        return await asyncio.to_thread(self.save, call)
