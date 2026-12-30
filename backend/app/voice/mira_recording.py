"""Private audio and conversation files for inbound Mira phone calls."""

import asyncio
import json
import logging
import re
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
from unicodedata import normalize

from app.config import Settings
from app.services.phone import mask_number
from app.voice.interview_recording import StereoRecording
from app.voice.recording_consent import stops_recording
from app.voice.storage import INDIA_TIME, ConversationStore, write_json

logger = logging.getLogger(__name__)
NOTICE = "This call is recorded."
STOPPED = "Okay, I've stopped recording and deleted it."
# Only connecting words may sit between the refusal and "record", so "I don't have my medical record" is not a refusal.
LINK = (r"(?:want|wish|like|agree|consent|allow|comfortable|happy|okay|ok|with|you|to|be|being|get|this|the|that|it|me|us"
        r"|my (?:voice|call)|call|audio|voice|conversation|please|any|a)")
REFUSAL = re.compile(
    rf"\b(?:dont|do not|didnt|not|never|cannot|cant|stop|quit|pause|end|turn off|switch off|no|without|delete|erase|disable)"
    rf" (?:{LINK} ){{0,7}}(?:recorded|recording|record)\b(?! (?:of|number|from|says|shows))"
    r"|\bturn (?:the |that |this )?recording off\b|\b(?:dont|do not) (?:save|keep) (?:this|the|my) (?:call|audio|voice|conversation)\b"
)
FILES_LOCK = Lock()
CALL_FOLDER = re.compile(r"\d{6}_[0-9a-f]{32}")
DELETE_CHECK_SECONDS = 6 * 3600
HANGUP_FIELDS = {"HangupCauseName": "hangup_cause", "HangupCauseCode": "hangup_cause_code",
                 "HangupSource": "hangup_source", "CallStatus": "call_status"}


def refuses_recording(text: str) -> bool:
    words = normalize("NFKC", text).casefold().replace("'", "").replace("’", "")
    return stops_recording(text) or REFUSAL.search(" ".join(re.sub(r"[^\w\s]", " ", words).split())) is not None


@dataclass
class PhoneRecording(StereoRecording):
    """Keeps the caller's voice in its real place when the network delivers a late packet and then the rest in a burst."""

    gaps: list[tuple[int, int]] = field(default_factory=list, repr=False)  # Silence that was only a guess: start and size in bytes.

    def add(self, audio: bytes, stamp_ns: int, *, outbound: bool, generation: int | None = None) -> None:
        if outbound:
            return super().add(audio, stamp_ns, outbound=True, generation=generation)
        ahead = len(self.inbound) - (self.sample_at(stamp_ns) * 2 - len(audio))
        while ahead > 0 and self.gaps:  # The audio for that silence has now arrived.
            start, size = self.gaps.pop()
            cut = min(size, ahead)
            del self.inbound[start:start + cut]
            ahead -= cut
            if size > cut:
                self.gaps.append((start, size - cut))
        before = len(self.inbound)
        super().add(audio, stamp_ns, outbound=False)
        if (size := len(self.inbound) - before - len(audio)) > 0 and before:
            self.gaps = [*self.gaps[-20:], (before, size)]
        return None


@dataclass
class CallRecorder:
    """Keep one call in memory. Nothing is kept until the caller has heard the whole notice."""

    now: Callable[[], int] = time.monotonic_ns
    audio: StereoRecording | None = field(default=None, repr=False)
    turns: list[dict] = field(default_factory=list, repr=False)
    trace: list[dict] = field(default_factory=list, repr=False)
    errors: list[str] = field(default_factory=list)
    notice_id: int | None = None
    started: bool = False
    refused: bool = False
    before_notice: int = 0
    speech_at: float | None = None
    partial: str = ""

    @property
    def needs_notice(self) -> bool:
        return not self.started and not self.refused

    def _seconds(self) -> float:
        return round((self.now() - self.audio.start_ns) / 1e9, 2)

    def speak(self, identifier: int, text: str) -> None:
        if self.refused:
            return
        if not self.started:
            if NOTICE not in text:
                return
            # The recording begins with the notice that the caller hears in full.
            self.notice_id = identifier
            self.audio, self.turns = PhoneRecording(self.now()), []
        self.turns.append({"seconds": self._seconds(), "speaker": "mira", "text": text,
                           "status": "not_played", "id": identifier})

    def _turn(self, identifier: int) -> dict | None:
        return next((turn for turn in reversed(self.turns) if turn.get("id") == identifier), None)

    def mira_audio(self, identifier: int, pcm: bytes) -> None:
        if self._turn(identifier):
            self.audio.add(pcm, self.now(), outbound=True, generation=identifier)

    def caller_audio(self, pcm: bytes) -> None:
        if self.started and not self.refused:
            self.audio.add(pcm, self.now(), outbound=False)

    def played(self, identifier: int) -> None:
        if turn := self._turn(identifier):
            turn["status"] = "played"
            if identifier == self.notice_id:
                self.started = True

    def interrupted(self, identifier: int) -> None:
        if turn := self._turn(identifier):
            turn["status"] = "interrupted"
            # Plivo discards queued audio here, so the caller did not hear the rest.
            del self.audio.outbound[max(0, self.audio.sample_at(self.now())) * 2:]

    def caller_started(self) -> None:
        if self.started and not self.refused and self.speech_at is None:
            self.speech_at = self._seconds()

    def hearing(self, text: str) -> None:
        if self.started and not self.refused:
            self.partial = text

    def caller(self, text: str, uncertain: bool) -> None:
        if self.refused:
            return
        began, self.speech_at, self.partial = self.speech_at, None, ""
        if not self.started:
            self.before_notice += 1
        else:
            self.turns.append({"seconds": self._seconds() if began is None else began, "speaker": "caller",
                               "text": text, "uncertain": uncertain})

    def trace_stage(self, stage: dict) -> None:
        if self.started and not self.refused:
            self.trace.append({"seconds": self._seconds()} | {k: v for k, v in stage.items() if k != "event"})

    def refuse(self) -> None:
        self.refused, self.started, self.audio, self.turns, self.trace, self.partial = True, False, None, [], [], ""

    def status(self) -> str:
        return "refused_and_deleted" if self.refused else "recorded" if self.started else "notice_not_heard"


@dataclass
class LiveCall:
    """The call that staff can follow while it happens. It lives in memory only."""

    call: dict = field(repr=False)
    recorder: CallRecorder = field(repr=False)
    name: Callable[[], str | None] = lambda: None
    appointment: dict | None = field(default=None, repr=False)
    ended_at: float | None = None

    def view(self) -> dict:
        recorder = self.recorder
        return {
            "id": self.call["id"], "started_at": self.call["opened_at"], "ended_at": self.ended_at,
            "caller": mask_number(self.call.get("caller_number") or "") or None, "name": self.name(),
            "refused": recorder.refused, "speaking": recorder.partial, "appointment": self.appointment,
            "turns": [{key: turn.get(key) for key in ("seconds", "speaker", "text", "status")}
                      for turn in recorder.turns],
        }


def call_folder(settings: Settings, call: dict) -> Path:
    opened = datetime.fromtimestamp(call["opened_at"], INDIA_TIME)
    root = ConversationStore(settings).root / "mira"
    return root / f"{opened:%Y-%m-%d}" / f"{opened:%H%M%S}_{call['id']}"


def delete_old_calls(settings: Settings, today: date | None = None) -> int:
    """Delete Mira's calls that are older than RECORDING_RETENTION_DAYS, and nothing else in the folder."""
    root = ConversationStore(settings).root / "mira"
    cutoff = (today or datetime.now(INDIA_TIME).date()) - timedelta(days=settings.recording_retention_days)
    deleted = 0
    if root.is_symlink() or not root.is_dir():
        return deleted
    with FILES_LOCK:
        for day in list(root.iterdir()):
            try:
                if day.is_symlink() or not day.is_dir() or datetime.strptime(day.name, "%Y-%m-%d").date() > cutoff:
                    continue
            except ValueError:
                continue
            for call in list(day.iterdir()):
                if CALL_FOLDER.fullmatch(call.name) and call.is_dir() and not call.is_symlink() and call.resolve().parent == day.resolve():
                    try:
                        shutil.rmtree(call)
                        deleted += 1
                    except OSError as error:
                        logger.error("An old Mira call was not deleted: %s", type(error).__name__)
            if not any(day.iterdir()):
                day.rmdir()
    return deleted


async def keep_deleting_old_calls(settings: Settings) -> None:
    """Check when the server starts and then every few hours, because a quiet line must also forget its calls."""
    while True:
        try:
            if deleted := await asyncio.to_thread(delete_old_calls, settings):
                logger.warning("Deleted %s Mira calls older than %s days.", deleted, settings.recording_retention_days)
        except OSError as error:
            logger.error("Old Mira calls were not checked: %s", type(error).__name__)
        await asyncio.sleep(DELETE_CHECK_SECONDS)


def _india(stamp: float | None) -> str | None:
    return datetime.fromtimestamp(stamp, INDIA_TIME).isoformat(timespec="seconds") if stamp else None


def _outcome(call: dict) -> str:
    if call.get("handoff_reason") == "emergency":
        return "emergency"
    if operations := call.get("operations"):
        return {"book": "booked", "cancel": "cancelled", "reschedule": "rescheduled",
                "confirm_existing": "confirmed"}.get(operations[-1], operations[-1])
    if call.get("handoff_reason"):
        return f"needs_help:{call['handoff_reason']}"
    return "no_change"


def _write_summary(folder: Path, call: dict, updates: dict) -> None:
    """Merge, because Plivo's hangup callback can arrive before or after the media files are written."""
    target = folder / "call.json"
    current = {}
    if target.is_file():
        try:
            current = json.loads(target.read_text(encoding="utf-8"))
        except ValueError:
            logger.warning("Replaced an unreadable call summary for %s.", call["id"])
    end = call.get("closed_at")
    write_json(target, {
        "hangup_cause": None, "recording": "no_media", "errors": [], **current,
        "call_id": call["id"], "provider_call_uuid": call["provider_call_uuid"],
        "started_at": _india(call["opened_at"]), "ended_at": _india(end),
        "duration_seconds": round(end - call["opened_at"], 1) if end else None,
        "caller_number": mask_number(call.get("caller_number") or "") or None,
        "patient_id": call.get("verified_patient") or call.get("booked_patient"),
        "appointment_ids": call.get("appointment_ids", []), "outcome": _outcome(call), **updates,
    })


def save_hangup(settings: Settings, call: dict, fields: dict[str, str]) -> None:
    updates = {name: fields[key][:120] for key, name in HANGUP_FIELDS.items() if fields.get(key)}
    if "hangup_cause" not in updates and fields.get("HangupCause"):
        updates["hangup_cause"] = fields["HangupCause"][:120]
    folder = call_folder(settings, call)
    with FILES_LOCK:
        folder.mkdir(parents=True, exist_ok=True)
        _write_summary(folder, call, updates)


def save_call(settings: Settings, call: dict, recorder: CallRecorder, end_ns: int) -> Path:
    folder = call_folder(settings, call)
    errors = list(recorder.errors)
    updates = {"recording": recorder.status(), "turns_before_notice": recorder.before_notice}
    with FILES_LOCK:
        folder.mkdir(parents=True, exist_ok=True)
        if recorder.started:
            turns = [{key: value for key, value in turn.items() if key != "id"} for turn in recorder.turns]
            write_json(folder / "conversation.json", {"call_id": call["id"], "turns": turns, "trace": recorder.trace})
            notes = {"interrupted": " (interrupted)", "not_played": " (not fully played)"}
            lines = []
            for turn in turns:
                seconds = int(turn["seconds"])
                name = "Mira" if turn["speaker"] == "mira" else "Caller"
                words = turn["text"] or "(not understood)"
                lines.append(f"[{seconds // 60:02}:{seconds % 60:02}] {name}: {words}{notes.get(turn.get('status'), '')}\n")
            (folder / "conversation.txt").write_text("".join(lines), encoding="utf-8")
            sound = SimpleNamespace(id=call["id"], audio=[recorder.audio.finish(end_ns)], recording_status="failed",
                                    recording_duration=0)
            try:
                ConversationStore(settings)._save_audio(folder, sound)
            except OSError as error:
                errors.append(f"audio_not_saved:{type(error).__name__}")
            if sound.recording_status == "wav_fallback":
                errors.append("mp3_encoding_failed_wav_kept")
            updates |= {"recording": sound.recording_status, "recording_seconds": sound.recording_duration}
        _write_summary(folder, call, updates | {"errors": errors})
    return folder
