"""Signed Plivo callbacks and media adapter for inbound Mira calls."""

import asyncio
import base64
import binascii
import json
import logging
import re
import time
from collections.abc import Callable
from contextlib import AsyncExitStack, suppress
from dataclasses import replace
from time import perf_counter
from urllib.parse import urlsplit
from xml.etree.ElementTree import Element, SubElement, tostring

from fastapi import APIRouter, Depends, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from pipecat.audio.g711 import pcm_to_ulaw, ulaw_to_pcm
from starlette.concurrency import run_in_threadpool
from starlette.requests import HTTPConnection

from app.config import Settings, get_settings
from app.services.mira_appointments import MiraError
from app.services.mira_gemini import MiraTurn
from app.services.mira_phone_store import CallRepository, MiraPhoneRepository
from app.services.mira_transfer_settings import INDIAN_PHONE
from app.services.phone import is_valid_e164
from app.voice.deepgram_speech import DeepgramSpeechError
from app.voice.mira_delivery import as_spoken
from app.voice.mira_expressive import ExpressiveSpeech
from app.voice.mira_gemini_speech import GeminiSpeech
from app.voice.mira_hearing import HEALTH_TERMS, from_word_list
from app.voice.mira_phone_identity import (
    CLOCK, EMERGENCY, EMERGENCY_GUIDANCE, INTRODUCTION, MISSED, NAME_GIVEN, NOT_CAUGHT, SHORT_INTRO, PhoneGemini, agrees, clean_reply, clock_time,
    introduced_name, plain_introduction, spoken_name, spoken_question,
)
from app.voice.mira_providers import (
    LiveGemini, LiveSpeech, MiraFlux, MiraProviderError, NovaStream, ProviderUsage, RecognitionResult, RecognitionWord, gemini_client, readiness,
)
from app.voice.mira_recording import NOTICE, CallRecorder, LiveCall, refuses_recording, save_call, save_hangup
from app.voice.mira_relisten import MAX_SECONDS, RATE, SecondHearing
from app.voice.mira_voice import FRAME_BYTES, YES_WORDS, MiraVoiceSession, Utterance, VoiceEvent
from app.voice.webhooks import callback_fields, signature_valid

CALLBACK = "/api/telephony/plivo/mira"
MEDIA = "/ws/telephony/plivo/mira"
SESSION_ID = re.compile(r"^[a-f0-9]{32}$")
PROVIDER_ID = re.compile(r"^[A-Za-z0-9-]{8,128}$")
FALLBACK = "I'm sorry, I'm having trouble with the appointment system. I'll connect you to hospital reception."
logger = logging.getLogger(__name__)
router = APIRouter()


def _public_origin(url: str, scheme: str) -> bool:
    try:
        parsed = urlsplit(url)
        return (parsed.scheme == scheme and bool(parsed.hostname) and parsed.hostname not in
                {"localhost", "127.0.0.1", "::1"} and not parsed.username and not parsed.password
                and parsed.path in ("", "/") and not parsed.query and not parsed.fragment)
    except ValueError:
        return False


def enabled(settings: Settings) -> bool:
    return bool(settings.mira_inbound_enabled and settings.mira_inbound_routing_approved
                and settings.plivo_auth_token and settings.deepgram_stt_configured() and readiness(settings)["gemini"]
                and _public_origin(_https(settings), "https") and _public_origin(_wss(settings), "wss")
                and INDIAN_PHONE.fullmatch(settings.mira_inbound_number))


def _https(settings: Settings) -> str:
    return (settings.mira_public_base_url or settings.public_base_url).rstrip("/")


def _wss(settings: Settings) -> str:
    return (settings.mira_public_ws_url or settings.public_ws_url).rstrip("/")


def _store(connection: HTTPConnection, settings: Settings) -> MiraPhoneRepository:
    if not enabled(settings):
        raise HTTPException(404)
    repo = connection.app.state.mira_phone_repository
    if repo is None:
        raise HTTPException(503, "The separate hospital telephone database is unavailable.")
    return repo


def _xml(root: Element) -> Response:
    return Response(tostring(root, encoding="utf-8", xml_declaration=True), media_type="application/xml",
                    headers={"Cache-Control": "no-store"})


def _speak(root: Element, message: str) -> None:
    SubElement(root, "Speak", {"language": "en-GB"}).text = message


def _end(message: str | None = None) -> Response:
    root = Element("Response")
    if message:
        _speak(root, message)
    SubElement(root, "Hangup")
    return _xml(root)


def _call_uuid(fields: dict[str, str], key: str = "CallUUID") -> str:
    value = fields.get(key, "")
    if not PROVIDER_ID.fullmatch(value):
        raise HTTPException(400, "Invalid provider call identifier.")
    return value


def _number(value: str) -> str:
    value = value.strip()
    if re.fullmatch(r"[1-9][0-9]{9}", value):
        value = "+91" + value
    elif re.fullmatch(r"(?:00)?[1-9][0-9]{10,14}", value):  # Also from abroad: "447700900123" is a UK number.
        value = "+" + value.removeprefix("00")
    return value if is_valid_e164(value) else ""


@router.post(CALLBACK + "/answer")
async def answer(request: Request, settings: Settings = Depends(get_settings)) -> Response:
    repo = _store(request, settings)
    fields = await callback_fields(request, settings, CALLBACK + "/answer", public_origin=_https(settings))
    if (_number(fields.get("To", "")) != settings.mira_inbound_number
            or fields.get("Direction", "inbound").lower() != "inbound"):
        raise HTTPException(403, "The destination is not configured for Mira.")
    call_uuid = _call_uuid(fields)
    try:
        call, created = await run_in_threadpool(repo.reserve, call_uuid, _number(fields.get("From", "")),
                                               settings.mira_inbound_seconds)
    except MiraError as error:
        if error.code == "database_busy":
            raise HTTPException(503, "The hospital line is busy.") from None
        return _end("The appointment service is unavailable. Please call hospital reception.")
    if call is None:
        return _end("Mira is helping another caller. Please try again shortly or call hospital reception.")
    if not created and (call.get("closed_at") is not None or call["stream_deadline"] < repo.clock()):
        return _end()
    identifier = call["id"]
    root = Element("Response")
    stream = SubElement(root, "Stream", {"bidirectional": "true", "keepCallAlive": "true",
                                         "streamTimeout": str(settings.mira_inbound_seconds + 5),
                                         "contentType": "audio/x-mulaw;rate=8000"})
    stream.text = _wss(settings) + MEDIA + "/" + identifier
    SubElement(root, "Redirect", {"method": "POST"}).text = (
        _https(settings) + CALLBACK + "/continue/" + identifier
    )
    return _xml(root)


@router.post(CALLBACK + "/hangup")
async def hangup(request: Request, settings: Settings = Depends(get_settings)) -> Response:
    repo = _store(request, settings)
    fields = await callback_fields(request, settings, CALLBACK + "/hangup", public_origin=_https(settings))
    call_uuid = _call_uuid(fields)
    await run_in_threadpool(repo.finish, call_uuid)
    if settings.mira_recording_enabled:
        await run_in_threadpool(_save_files, repo, call_uuid, lambda call: save_hangup(settings, call, fields))
    return Response(status_code=204)


@router.post(CALLBACK + "/{stage}/{identifier}")
async def after_stream(stage: str, identifier: str, request: Request,
                       settings: Settings = Depends(get_settings)) -> Response:
    if stage not in {"continue", "dial-result"} or not SESSION_ID.fullmatch(identifier):
        raise HTTPException(404)
    repo = _store(request, settings)
    fields = await callback_fields(request, settings, f"{CALLBACK}/{stage}/{identifier}",
                                   public_origin=_https(settings))
    if stage == "dial-result":
        call_uuid = _call_uuid(fields, "DialALegUUID")
        status = fields.get("DialStatus", "")
        if status not in {"completed", "busy", "failed", "cancel", "timeout", "no-answer"}:
            raise HTTPException(400, "Unknown provider dial result.")
        if status == "completed":
            await run_in_threadpool(repo.dial_result, identifier, call_uuid, "reception_connected", missed=False)
            return _end()
        recorded = await run_in_threadpool(repo.dial_result, identifier, call_uuid, f"reception_{status}", missed=True)
        message = ("Reception did not answer. I've requested a callback." if recorded else
                   "Reception is unavailable. Please call hospital reception later.")
        return _end(message)
    call_uuid = _call_uuid(fields)
    transfer_store = request.app.state.mira_transfer_settings

    def select_destination() -> str | None:
        if transfer_store is not None:
            with suppress(MiraError):
                return transfer_store.destination()
        return None

    call = await run_in_threadpool(repo.continue_call, identifier, call_uuid, select_destination)
    if not call:
        return _end()
    if call["handoff_reason"] == "emergency":
        return _end(EMERGENCY_GUIDANCE)
    if call["handoff_reason"] == "callback_requested":
        return _end("I've requested a callback from hospital reception. Thank you for calling.")
    if call.get("phone_booking_completed"):
        return _end(None if call.get("phone_booking_announced") else "Your appointment is confirmed. Thank you.")
    if not call.get("transfer_number"):
        return _end("I can't transfer this call. I've requested a callback from reception." if call.get("callback_requested")
                    else "I can't transfer this call. Please contact hospital reception directly.")
    root = Element("Response")
    _speak(root, FALLBACK if call["handoff_reason"] in {"provider_unavailable", "session_limit"}
           else "I'll connect you to hospital reception.")
    action = _https(settings) + CALLBACK + "/dial-result/" + identifier
    dial = SubElement(root, "Dial", {"action": action, "method": "POST", "timeout": "20",
                                    "timeLimit": "600", "callerId": settings.mira_inbound_number})
    SubElement(dial, "Number").text = call["transfer_number"]
    return _xml(root)


def _save_files(repo: MiraPhoneRepository, call_uuid: str, save: Callable[[dict], object]) -> None:
    """Call files must never change how a call behaves, and their contents must never reach the log."""
    try:
        if call := repo.call_record(call_uuid):
            save(call)
    except Exception as error:  # noqa: BLE001 - a failed copy must not fail a patient's call
        logger.error("Mira call files were not saved: %s", type(error).__name__)


MAX_LOST_CHUNKS = 50  # About a second of audio. More than this means that the line is broken.
PHONE_GEMINI_REQUESTS = 50  # An eight-minute call, with every sentence answered by the model.


# "So I want to reschedule that ..." The caller is only looking for the next word.
UNFINISHED = re.compile(r"\b(?:a|an|the|my|your|this|that|these|to|for|with|and|or|but|at|on|in|of|about|from|is|are|was|can|could|"
                        r"i|i'm|we|want|because|if|so|please book|dr|doctor)$", re.I)
# Recognition puts a full stop after a pause. "This is." on 28 December 2026 was "This is Kishore".
CUT_SHORT = re.compile(r"\b(?:this is|name is|name's|i am|i'm|my|the|an?|to|with|and|or|because|if|dr|doctor)[\s.,…]*$", re.I)
UNFINISHED_PAUSE = .6
# "Hello." and a breath, before they say why they called. "Hello?" still gets a quick answer.
ONLY_HELLO = re.compile(r"(?:(?:hello|hi|hey|namaste|good (?:morning|afternoon|evening)|mira|madam|sir)[\s,.!]*)+", re.I)
HELLO_PAUSE, OPENING_HELLO_PAUSE = .9, .4
SOFT_HELLO = frozenset({"hi", "hey", "namaste"})  # Not "hello", which can be Mira's own opening from a loudspeaker.
# In the calls of December 2026 "Hello, this is Mira from hospital reception." ended 2.5 to 3.3 seconds after the first sound.
# That was at a speed of 0.95. At 0.9 it takes up to 3.5 seconds.
INTRODUCED, SYNTHESIS = 3.6, .5
SURE_NAME, LIKELY_NAME = .8, .6  # Word confidence. "Isha" for "Kishore" had 0.62.
GUESSED = .3  # Word confidence. Below this recognition only guessed the word.
SHORTEST_SPEECH = .4  # Seconds. Anything shorter is a cough or a click.
# On 28 December 2026, 17:23, people talked near the phone. Each new voice cancelled the answer that Mira was preparing, so she
# said nothing for 23 seconds, and the caller hung up.
SAME_NOISE = 2.5  # Seconds of quiet after which a sound without words is forgotten.
LONGEST_WAIT = 10.0  # Seconds since the caller began. From then on, a second answer is not cancelled any more.
WORDLESS, SHORTEST_NOISE = 3.0, 5.0  # Seconds. The caller said something, and since then there is only noise: answer it.
NOISE_ONLY, JUMBLED, LONGEST_SPEECH = 8.0, 12.0, 20.0  # No words at all, words that nobody could be sure of, and one clear sentence.
LATE_WORDS = .5  # Seconds that live recognition still gets.
CLEAR_SPEECH = .8  # Confidence of the whole sentence.
# On 31 December 2026 "Like, I have a ... pain." lost its last word: recognition sent "pain" four seconds late, when Mira was
# already speaking. On 30 December a whole question was lost, because it was spoken while she prepared an answer.
LATE_SURE, LATE_SECONDS, LATE_LENGTH = .6, 30, 40  # Confidence, seconds until the words are too old, and words.
LATE_QUESTION = 3  # Words. That much is answered without waiting for the caller to speak again.
UNWRITTEN = .3  # Seconds of sound after the last written word, when the sentence is unfinished.
# On 31 December 2026 "I have a like, a severe headache" came out as "I have a like, a... Like," for 4.6 seconds of speech.
LONG_UNWRITTEN, LONG_SPEECH, FEWEST_WORDS = .8, 2.5, 1.7  # The same after any sentence, seconds of speech, and words in each second.
BETTER = .7  # Confidence of the second listening.
SMALL_WORDS = YES_WORDS | frozenset("hello hi hey so sorry no not um uh hmm and or but the a an i oh well like please thanks thank you".split())
NOISY = "Sorry, it's a bit noisy there."
ANNOUNCED = "Your appointment is confirmed."
ENDING = {"phone_handoff", "phone_emergency", "transfer_to_receptionist", "provider_recovery"}


def confidence(words: tuple[RecognitionWord, ...], name: str | None) -> float:
    parts = clean_reply(name or "").split()
    scores = {part: max((word.confidence for word in words if clean_reply(word.text) == part), default=0) for part in parts}
    return min(scores.values(), default=0)


class PhoneVoice(MiraVoiceSession):
    """Mira's voice session with the spoken recording notice."""

    recorder: CallRecorder | None = None
    plan_all_speech = ignore_faint = True
    quick_settle = .25
    quick_final_wait = 1.0
    silence_seconds = 9.0
    stt_reconnects = 2
    speech_attempts = 2
    database_retried = False
    silent_checks = 0
    silence_task: asyncio.Task | None = None
    last_turn: MiraTurn | None = None
    unheard = 0
    hello_said = False  # Mira has answered their "Hi" during the opening message.
    opening_id: int | None = None  # The playback of the opening message, until the caller has heard it to its end.
    sounds: tuple[int, str] = (0, "")  # The playback that carries a feeling, and that feeling.
    announcement: int | None = None  # The playback of "Your appointment is confirmed".
    said_goodbye = False  # Mira's farewell was spoken, and the caller has added nothing since.
    moment: int | None = None  # The playback of "One moment, please."
    moment_over: asyncio.Event | None = None
    second_hearing: SecondHearing | None = None
    noisy = 0  # How often Mira has asked again because of constant noise.
    unanswered_from: float | None = None  # Where in the audio the caller began, until Mira answers.
    cancelled = 0  # Answers that were being prepared when somebody spoke again.
    wordless = False  # Many seconds of sound without a word from live recognition.
    sound_ended = 0.0  # Where in the audio the last sound ended.
    late_words: dict[int, tuple[str, float]] | None = None  # Where they began, the words, and how sure recognition was.
    late_from: int | None = None  # Where the written words of the answered turn ended.
    late_until: int | None = None  # Where Mira's answer began.
    noise_goes_on = False  # Mira stopped waiting for a pause, and the sound has not paused since.

    def listen_twice(self, hearing: SecondHearing) -> None:
        self.second_hearing, self.empty_wait = hearing, 1.1
        self.call_audio = bytearray()  # The caller's sound, at the same positions as the timeline.
        self.sentence_from = 0
        self.name_from: int | None = None
        self.last_clip: tuple = ()

    async def audio(self, packet: bytes) -> None:
        if self.second_hearing and len(packet) == FRAME_BYTES:
            self.call_audio += packet
        if self.noise_goes_on and not (self.input or self.playback or self.answering or self.pending_task and not self.pending_task.done()):
            self.noise_goes_on = self.audio_speech = False  # Mira has finished speaking, so listen again although it never became quiet.
        await super().audio(packet)
        if self.input and self.input.ends_at is None and self.audio_speech and not self.playback:
            await self._notice_noise(self.input)

    async def _notice_noise(self, current: Utterance) -> None:
        """Mira answers after a pause. With people talking near the phone no pause may ever come."""
        now = self.timeline.cursor / RATE
        lasted = now - current.audio_onset / RATE
        if self.unanswered_from is not None and not self.unanswered and not current.spans and not current.interim_ends:
            lasted = now - self.unanswered_from  # Several sounds with short gaps, and not one word.
        if lasted < SHORTEST_NOISE:
            return
        last_word = max([*current.spans.values(), *current.interim_ends.values()], default=None)
        sure = [value[2] for value in current.finals.values()]
        clear = bool(sure) and sum(sure) / len(sure) >= CLEAR_SPEECH
        urgent = any(EMERGENCY.search(clean_reply(value[1])) for value in (*current.finals.values(), *current.expected.values()))
        if last_word is not None and (now - last_word >= WORDLESS or urgent or clear and lasted >= LONGEST_SPEECH):
            self.noise_goes_on = True
            current.audio_tail = now
            await self.speech_end()
            if self.stt:
                await self.stt.finalize()
        elif last_word is None and lasted >= NOISE_ONLY:
            # On 28 December 2026, 17:55, live recognition wrote nothing for twelve seconds of clear speech. So listen again before
            # calling it noise.
            self.noise_goes_on = self.wordless = True
            current.audio_tail, current.ends_at = now, perf_counter() - self.empty_wait + LATE_WORDS
            if self.unanswered_from is not None and not self.unanswered:
                self.sentence_from = min(current.audio_onset, round(self.unanswered_from * RATE))
            if self.stt:
                await self.stt.finalize()
            self._schedule()
        elif last_word is not None and lasted >= (LONGEST_SPEECH if clear else JUMBLED):
            await self._ask_through_noise(current)

    async def _ask_through_noise(self, current: Utterance) -> None:
        self.noise_goes_on = True
        self.input, self.unanswered = None, ""
        self.late_words = self.late_from = None
        self.audio_floor = max(self.audio_floor, self.timeline.cursor / RATE)
        self.turn_id += 1
        self.noisy += 1
        last, pending = self.last_turn, self.engine.snapshot()["pending"]
        if self.noisy > 2:
            turn = MiraTurn("I'm sorry, I can't hear you because of the noise, so I'll end the call here. Please call us again any time. Goodbye.", "phone_goodbye")
        elif pending:
            turn = self.engine.repeat(pending)
            turn = replace(turn, reply=f"{NOISY} {turn.reply.removeprefix(NOT_CAUGHT)}")
        else:
            said = last.reply if last else ""
            question = said if current.barged_in and self.engine.opening_cut is None else spoken_question(said).removeprefix("So, ")
            question = question or "How can I help you?"
            question = question[0].upper() + question[1:]
            turn = MiraTurn(f"{NOISY} {question}" if self.noisy == 1 else f"I still can't hear you clearly. Could you move to a quieter place? {question}", "constant_noise")
        await self._trace(current, "", "constant_noise", 0, turn, "")
        await self._speak(turn, perf_counter())
        if turn.intent == "constant_noise":
            self.last_turn, self.engine.last_reply = last, last.reply if last else ""

    def _booking_state(self) -> dict | None:
        return self.engine.preferences()

    async def _hear(self, start: int, current: Utterance, *, names: bool,
                    expected: tuple[str, ...] = ()) -> tuple[str, tuple[RecognitionWord, ...]] | None:
        end = round((current.audio_tail or self.timeline.cursor / RATE) * RATE) + RATE * 3 // 10
        start = max(start - RATE * 3 // 10, end - MAX_SECONDS * RATE, 0)
        if self.last_clip[:3] != (start, end, names):  # A late word restarts the turn, but not the listening.
            self.last_clip = start, end, names, await self.second_hearing(
                bytes(self.call_audio[start:end]), names=names, **({"expected": expected} if expected else {}))
        return self.last_clip[3]

    async def _listen_again(self, current: Utterance) -> tuple[str, tuple[RecognitionWord, ...]] | None:
        engine = self.engine
        engine.unsure_name = engine.part_missed = engine.badly_heard = False
        waiting = engine.awaiting == "name"
        if not waiting:
            self.name_from = None
        elif self.name_from is None:
            self.name_from = current.audio_onset  # Hearing "My name is Kishore" twice makes it clearer.
        if not self.unanswered and not self.wordless:
            self.sentence_from = current.audio_onset
        if not self.second_hearing:
            return None
        if current.finals:
            return await self._hear_name(current, waiting) or await self._hear_better(current, waiting)
        if current.appointment_pending or current.audio_tail - current.audio_onset / RATE < SHORTEST_SPEECH:
            return None  # Only the first listening may ever count as a "yes".
        # Recognition wrote nothing for real speech, so listen to it again with the sentence that it belongs to.
        heard = await self._hear(self.name_from if waiting else self.sentence_from, current, names=waiting)
        if heard and len(heard[0].split()) > len(self.unanswered.split()) and heard[1] and (
                sum(word.confidence for word in heard[1]) / len(heard[1]) >= LIKELY_NAME):
            self.unanswered = ""
            return heard
        engine.part_missed = bool(self.unanswered)
        return None

    def _closed(self, current: Utterance, again: bool) -> None:
        end = current.audio_tail if again else max(current.spans.values(), default=current.audio_onset / RATE)
        self.late_from, self.late_until = round(end * RATE), None

    def _keep_late(self, result: RecognitionResult, start: int) -> bool:
        text, spoken = result.text.strip(), clean_reply(result.text)
        words = spoken.split()
        if (not result.final or self.late_from is None or start < self.late_from - FRAME_BYTES
                or self.late_until is not None and start >= self.late_until):
            return False
        sure = sum(word.confidence for word in result.words) / len(result.words) if result.words else result.confidence
        if sure < LATE_SURE or len(words) > LATE_LENGTH or not set(words) - SMALL_WORDS:
            return False  # A guess, or a "yes" that belongs to a question from before.
        if set(words) <= {"one", "moment", "please"} or len(words) > 2 and spoken in clean_reply(self.speaking_text()):
            return False  # Mira's own voice, coming back from a loudspeaker.
        self.late_words = (self.late_words or {}) | {start: (text, sure)}
        return True

    def _take_late(self, text: str, pending: dict | None) -> str:
        if not self.late_words or self.engine.awaiting == "name" and not pending:
            return ""  # Only the name itself belongs into an answer to "May I have your name?".
        oldest, late = self.timeline.cursor - LATE_SECONDS * RATE, self.late_words
        self.late_words = None
        if pending:
            return ""  # Words from before a booking question never answer it.
        missed = " ".join(words for start, (words, _) in sorted(late.items()) if start >= oldest)
        return "" if f" {clean_reply(missed)} " in f" {clean_reply(f'{self.unanswered} {text}')} " else missed

    async def _answer_late(self) -> None:
        """The caller asked something while Mira prepared an answer, and now waits for her."""
        early, self.early = self.early, []
        for result in early:
            if not self._keep_late(result, round(result.start * RATE)):
                self.early.append(result)
        clear = [words for words, sure in (self.late_words or {}).values() if sure >= CLEAR_SPEECH]
        short = len(" ".join(clear).split()) < LATE_QUESTION and not EMERGENCY.search(clean_reply(" ".join(clear)))
        if (short or self.input or self.playback or self.audio_speech or self.noise_goes_on
                or self.said_goodbye or self.engine.awaiting == "name" or self.engine.snapshot()["pending"]
                or self.pending_task and not self.pending_task.done()):
            return
        self._stop_waiting()
        now = self.timeline.cursor
        self.capture_id += 1
        self.input = Utterance(self.capture_id, audio_start=now / RATE, audio_onset=now, confirmation_onset=now, audio_tail=now / RATE,
                               final_coverage=now / RATE, generation=self.playback_id, block_confirmation=True, ends_at=perf_counter())
        self._schedule()

    async def _hear_better(self, current: Utterance, waiting: bool) -> tuple[str, tuple[RecognitionWord, ...]] | None:
        """Listen again to words that recognition mostly guessed. "11 AM works" came out as "Hello, New Year" with 0.12."""
        words = tuple(word for _, span in sorted(current.words.items()) for word in span)
        times = tuple(clock_time(slot["starts_at"][11:16]).replace(":00", "") for slot in self.engine.state.slots) if (
            "?" in self.engine.last_reply and CLOCK.search(self.engine.last_reply)) else ()
        lowest = min((word.confidence for word in words), default=1)
        said = " ".join(value[1] for _, value in sorted(current.finals.items())).strip()
        lasted = current.audio_tail - current.audio_onset / RATE
        unwritten = current.audio_tail - max(current.spans.values(), default=current.audio_tail)
        if not waiting and not self.engine.unsure_name and not current.appointment_pending and words and (
                unwritten >= UNWRITTEN and (UNFINISHED.search(said) or CUT_SHORT.search(said)) or unwritten >= LONG_UNWRITTEN
                or lasted >= LONG_SPEECH and len(words) / lasted < FEWEST_WORDS):
            # More was spoken than recognition has written.
            heard = await self._hear(current.audio_onset, current, names=False, expected=times)
            if heard and len(heard[1]) > len(words) and sum(word.confidence for word in heard[1]) / len(heard[1]) >= BETTER:
                return heard
        if waiting or self.engine.unsure_name or current.appointment_pending or len(words) < 2 or lowest >= (LIKELY_NAME if times else GUESSED):
            return None
        text = " ".join(value[1] for _, value in sorted(current.finals.items()))
        if times and self.engine.sounds_like_offered(text):
            return None  # "The name name works" is 9 AM. Mira reads it back, so a second listening would only cost time.
        heard = await self._hear(current.audio_onset, current, names=False, expected=times)
        if heard and heard[1] and min(word.confidence for word in heard[1]) >= LIKELY_NAME and len(heard[1]) + 1 >= len(words):
            return heard
        self.engine.badly_heard = lowest < GUESSED
        return None

    async def _hear_name(self, current: Utterance, waiting: bool) -> tuple[str, tuple[RecognitionWord, ...]] | None:
        """Check a name that recognition left out, was unsure of, or may have taken from its list of doctors."""
        text = " ".join(value[1] for _, value in sorted(current.finals.items())).strip()
        words = tuple(word for _, span in sorted(current.words.items()) for word in span)
        introduced = NAME_GIVEN.search(text)
        if not waiting and not introduced and not current.appointment_pending and len(text.split()) <= 7:
            intro = INTRODUCTION.search(plain_introduction(text))
            given = introduced_name(intro) if intro else None
            lowest = min((word.confidence for word in words), default=min(value[2] for value in current.finals.values()))
            listed = bool(given and from_word_list(given, self.engine.doctor_names))
            if listed or lowest < SURE_NAME and (given or SHORT_INTRO.fullmatch(clean_reply(text))):
                # On 28 December 2026 "Hi. Edwin here." came out as "Hi. Here." and Kishore as Isha, a doctor on the word list.
                heard = await self._hear(current.audio_onset, current, names=True)
                again = INTRODUCTION.search(plain_introduction(heard[0])) if heard else None
                name = introduced_name(again) if again else None
                if name and confidence(heard[1], name) >= LIKELY_NAME:
                    return heard
                self.engine.unsure_name = bool(given) and (listed or confidence(words, given) < LIKELY_NAME)
            return None
        if not introduced and not (waiting and len(text.split()) <= 6):
            return None
        said = spoken_name(text, alone=waiting)
        trust = confidence(words, said) if words else min(value[2] for value in current.finals.values())
        listed = bool(said and from_word_list(said, self.engine.doctor_names))
        if said and trust >= SURE_NAME and not listed:
            return None
        heard = await self._hear(self.name_from if waiting else current.audio_onset, current, names=True)
        name = spoken_name(heard[0], alone=waiting) if heard else None
        same = bool(name and said and clean_reply(name) == clean_reply(said))
        # Alone, "My name is Kishore" came out as "Kishot" with 0.77. Said twice, it was Kishore with 1.0. So ask once before trusting that.
        enough = LIKELY_NAME if waiting and self.engine.asked_name_again else SURE_NAME
        if name and (same or confidence(heard[1], name) >= enough):
            if said:
                if same:
                    return None
                before, _, after = text.rpartition(said)
                text = f"{before}{name}{after}"
            else:
                text = f"{text.rstrip(' .,')} {name}." if introduced else f"{text} My name is {name}."
            return text, (*(word for word in words if clean_reply(word.text) not in clean_reply(said or "").split()),
                          *(word for word in heard[1] if clean_reply(word.text) in clean_reply(name).split()))
        self.engine.unsure_name = bool(name) or (bool(said) and (listed or trust < LIKELY_NAME))
        return None

    async def _unheard(self, current: Utterance, origin_at: float) -> None:
        if self.wordless:
            await self._ask_through_noise(current)
            return
        if not current.barged_in and self.levels.last < self.levels.voice and self.levels.last > -99:
            await self._waiting_for_caller()
            return  # Only a faint sound behind the caller, so there is nothing to say again.
        self.unheard += 1
        if not self.last_turn or self.unheard > 2:
            await self._waiting_for_caller()
            return  # Keep listening. Answering every noise would talk over the caller.
        reply = self.last_turn.reply
        if not current.barged_in:  # Mira had finished, so the caller may have said something.
            reply = f"Sorry, I didn't catch that. {reply}"
        last = self.last_turn
        await self._speak(replace(last, reply=reply, result=None, metrics={}, tool_calls=[]), origin_at)
        self.last_turn = last

    def soft_words(self) -> frozenset[str]:
        return SOFT_HELLO if self.playback and self.playback.id == self.opening_id else frozenset()

    def _pause(self, text: str) -> float:
        text = plain_introduction(text)  # "Hi, Meera." is "Hi, Mira.", and their name often follows after a breath.
        if self.engine.opening_cut is not None and ONLY_HELLO.fullmatch(text):
            return OPENING_HELLO_PAUSE  # They wait for an answer to their "Hi", because Mira stopped in the middle.
        return HELLO_PAUSE if ONLY_HELLO.fullmatch(text) else UNFINISHED_PAUSE if UNFINISHED.search(text) or CUT_SHORT.search(text) else 0

    def _agrees(self, text: str, pending: dict) -> bool:
        return agrees(text, pending, self.engine.repo.clock())

    async def on_playback(self, message: VoiceEvent) -> None:
        playback = self.playback
        await super().on_playback(message)
        if self.moment_over and self.playback is None and message.playback_id == self.moment:
            self.moment_over.set()
        if playback and self.completed_playback_id == playback.id:
            self.engine.played(playback.id)
            if playback.pending:
                self.engine.heard_readback = playback.pending["readback"]
            elif self.late_words or self.early:
                await self._answer_late()

    async def _waiting_for_caller(self) -> None:
        self._stop_waiting()
        self.silence_task = asyncio.create_task(self._notice_silence())

    def _stop_waiting(self) -> None:
        if self.silence_task and self.silence_task is not asyncio.current_task():
            self.silence_task.cancel()
        self.silence_task = None

    async def _notice_silence(self) -> None:
        """Check on a quiet caller twice, then say goodbye instead of holding an empty line."""
        await asyncio.sleep(self.silence_seconds)
        if self.input or self.playback or self.answering or (self.pending_task and not self.pending_task.done()):
            return
        if self.said_goodbye:
            await self._end_call()
            return
        last, self.silent_checks = self.last_turn, self.silent_checks + 1
        if self.silent_checks > 2:
            await self._speak(MiraTurn("I still can't hear you, so I'll end the call here. Please call us again any time. Goodbye.",
                                       "phone_goodbye"), perf_counter())
            return
        pending = self.engine.snapshot()["pending"]
        if pending:
            turn = self.engine.repeat(pending)
            turn = replace(turn, reply=f"Are you still there? {turn.reply}")
        else:
            turn = MiraTurn("Are you still there?" if self.silent_checks == 1
                            else "I can't hear you at the moment. Please speak when you're ready.", "silence")
        await self._speak(turn, perf_counter())
        if not pending:
            self.last_turn, self.engine.last_reply = last, last.reply if last else ""

    async def start(self, *greeting: str) -> None:
        self.engine.on_slow = self._one_moment
        await super().start(*greeting)

    async def speech_end(self) -> None:
        self.sound_ended = self.timeline.cursor / RATE
        await super().speech_end()

    async def _one_moment(self) -> None:
        """Fill a long silence while the model is slow. This isn't an answer, so Mira's last question stays the same."""
        if self.input or self.playback or self.answering:
            return
        self.moment, self.moment_over = self.playback_id + 1, asyncio.Event()
        await super()._speak(MiraTurn("One moment, please.", "one_moment"), perf_counter())

    async def speech_start(self) -> None:
        self._stop_waiting()
        now = self.timeline.cursor / RATE
        if self.unanswered_from is None or not self.unanswered and not self.input and now - self.sound_ended > SAME_NOISE:
            self.unanswered_from = now
        if not self.input and not self.answering and self.pending_task and not self.pending_task.done():
            if self.cancelled and now - self.unanswered_from >= LONGEST_WAIT and not (self.last_turn and self.last_turn.pending):
                self.noise_goes_on = True  # Let this answer be spoken. At a booking question a new word always counts.
                return
            self.cancelled += 1
        if self.playback is not None and self.playback.id == self.opening_id:
            spoken = perf_counter() - self.playback.sent_at - SYNTHESIS if self.playback.server_voiced else 0
            self.engine.opening_cut = self.engine.opening_cut or spoken >= INTRODUCED
        during_moment = self.playback is not None and self.playback.id == self.moment
        if self.playback is not None and self.playback.id == self.announcement:
            self.engine.unconfirmed = True
        if self.moment_over:
            self.moment_over.set()
        playing = self.playback.id if self.playback is not None else None
        await super().speech_start()
        if during_moment and self.input:
            self.input.barged_in = False  # They went on speaking. They did not interrupt an answer.
        elif playing is not None and self.input and self.input.barged_in:
            self.engine.interrupted(playing)

    async def stop(self) -> None:
        self._stop_waiting()
        await super().stop()

    def speaking_text(self) -> str:
        return self.last_turn.reply if self.last_turn else ""

    async def _trace(self, current: Utterance, heard: str, *args) -> None:
        if heard:
            self.levels.understood()
            self.unheard = self.silent_checks = self.noisy = 0
        await super()._trace(current, heard, *args)

    async def _end_call(self) -> None:
        self._stop_waiting()
        await self.emit({"event": "end_call"})

    async def _speak(self, result: MiraTurn, origin_at: float) -> None:
        self.unanswered_from, self.cancelled, self.wordless = None, 0, False
        self.late_until = self.timeline.cursor
        if self.said_goodbye and result.intent in {"phone_goodbye", "silence"}:
            await self._end_call()  # "Okay" after the farewell needs no second farewell.
            return
        if self.moment_over and self.playback and self.playback.id == self.moment:
            with suppress(TimeoutError):  # Don't cut "One moment, please" in half.
                await asyncio.wait_for(self.moment_over.wait(), 1.8)
        self.moment = self.moment_over = None
        if not any(map(str.isalnum, result.reply)):  # Marks alone are silence to the caller, in every voice.
            result = replace(result, reply=MISSED, feeling="")
        if result.intent == "database_busy" and not self.database_retried:
            # MongoDB rolled the change back, so nothing was saved and the caller can simply try again.
            self.database_retried = True
            result = replace(result, intent="database_retry",
                             reply="Sorry, that didn't go through, and nothing was changed. Could you say it once more?")
        said, result = result.reply, replace(result, reply=as_spoken(result.reply))
        self.last_turn = result
        self.engine.speaking(said, result.reply, self.playback_id + 1)
        cut, self.engine.opening_cut = self.engine.opening_cut, None
        opened = result.intent == "greeting" or cut is not None
        self.opening_id = self.playback_id + 1 if opened else None
        self.said_goodbye = self.engine.farewell = result.intent == "phone_goodbye"
        if cut is not None and NOTICE not in result.reply and result.intent not in ENDING | {"emergency_check", "phone_goodbye", "recording_stopped"}:
            result = replace(result, reply=self.engine.finish_opening(
                result.reply, introduced=cut, recorded=bool(self.recorder and self.recorder.needs_notice), again=self.hello_said))
            self.hello_said = True
        if (self.recorder and self.recorder.needs_notice and NOTICE not in result.reply
                and result.intent not in {"phone_handoff", "phone_emergency", "transfer_to_receptionist"}):
            # The caller talked over the notice, so say it again before anything is saved.
            result = replace(result, reply=f"{NOTICE} {result.reply}")
        booked = (result.result or {}).get("operation") == "book" or (self.engine.unconfirmed and result.intent not in ENDING)
        if booked:
            if not result.result and not result.reply.startswith(ANNOUNCED):
                result = replace(result, reply=ANNOUNCED + " " + result.reply.removeprefix("You're welcome. "))
            self.announcement, self.engine.unconfirmed = self.playback_id + 1, False
            await self.emit({"event": "announcement", "id": self.announcement})
        if not booked:
            self.announcement = None
        own_words = result.intent in {"reply", "phone_goodbye"} and not result.pending and not booked and NOTICE not in result.reply
        self.sounds = self.playback_id + 1, result.feeling if own_words else ""
        await super()._speak(result, origin_at)

    async def _stream(self, playback, text: str, attempt: int = 1) -> None:
        if isinstance(self.tts, (ExpressiveSpeech, GeminiSpeech)):  # A feeling belongs to one playback. "One moment, please" has none.
            self.tts.feeling = self.sounds[1] if self.sounds[0] == playback.id else ""
        await super()._stream(playback, text, attempt)


class PhoneMedia:
    def __init__(self, websocket: WebSocket, stream_id: str, recorder: CallRecorder | None = None):
        self.websocket, self.stream_id, self.recorder = websocket, stream_id, recorder
        self.live: LiveCall | None = None
        self.playback: int | None = None
        self.booking_playback: int | None = None
        self.booking_acknowledged = False
        self.goodbye_playback: int | None = None
        self.checkpoint: str | None = None
        self.stop_reason: str | None = None
        self.done = asyncio.Event()
        self.lock = asyncio.Lock()
        self.last_chunk: int | None = None
        self.remainder = b""

    async def send(self, event: str, **data) -> None:
        if event != "playAudio":
            data["streamId"] = self.stream_id
        await self.websocket.send_json({"event": event, **data})

    async def emit(self, message: dict) -> None:
        event = message["event"]
        async with self.lock:
            if event == "speak":
                self.playback, self.checkpoint = message["id"], None
                if self.recorder:
                    self.recorder.speak(message["id"], message.get("text", ""))
                if self.live and (change := message.get("result")):
                    self.live.appointment = {"operation": change["operation"]} | {
                        key: change["appointment"][key] for key in ("id", "doctor_id", "doctor", "starts_at")}
                if (message.get("result") or {}).get("operation") == "book":
                    self.booking_playback, self.booking_acknowledged = self.playback, False
                if message["intent"] == "phone_goodbye":
                    self.goodbye_playback = self.playback
                if message["intent"] in {"phone_handoff", "phone_emergency", "transfer_to_receptionist"}:
                    self.stop_reason = "handoff"
                elif message["intent"] in {"provider_recovery", "mira_database_unavailable", "database_busy"}:
                    self.stop_reason = "provider_unavailable"
            elif event == "audio" and message["id"] == self.playback and not self.stop_reason:
                pcm = base64.b64decode(message["pcm"], validate=True)
                audio = pcm_to_ulaw(pcm)
                await self.send("playAudio", media={"contentType": "audio/x-mulaw", "sampleRate": 8000,
                                                    "payload": base64.b64encode(audio).decode("ascii")})
                if self.recorder:
                    self.recorder.mira_audio(self.playback, pcm)
            elif event == "audio_end" and message["id"] == self.playback and not self.stop_reason:
                self.checkpoint = f"mira-{self.playback}"
                await self.send("checkpoint", name=self.checkpoint)
            elif event == "clear":
                if message["playback_id"] == self.playback:
                    self.playback, self.checkpoint = None, None
                    if self.recorder:
                        self.recorder.interrupted(message["playback_id"])
                    await self.send("clearAudio")
                    if message["playback_id"] == self.booking_playback:
                        self.booking_playback = None  # Mira says it again with her next words, or after the call.
                    if message["playback_id"] == self.goodbye_playback:
                        self.goodbye_playback = None
            elif event == "status" and message.get("utterance_id") and self.recorder:
                self.recorder.caller_started()
            elif event == "interim" and self.recorder:
                self.recorder.hearing(message["text"])
            elif event == "turn_trace":
                # Stages and timings only. The words stay in the private call files.
                logger.warning("Mira turn %s: words=%s model=%s intent=%s audio_note=%s reply_ms=%s model_ms=%s",
                               message["turn"], bool(message["heard"]), bool(message["sent_to_model"]), message["intent"],
                               message["audio_note"], message["speech_end_to_reply_ms"], message["model_ms"])
                if self.recorder:
                    self.recorder.trace_stage(message)
            elif event == "metrics" and (voice_ms := message["values"].get("tts_first_voiced_packet_ms")) is not None:
                # From asking the voice to its first sound. Add reply_ms for the caller's whole wait.
                logger.warning("Mira voice %s: first_sound_ms=%.0f", message["turn_id"], voice_ms)
                if self.recorder:
                    self.recorder.trace_stage({"turn": message["turn_id"], "voice_first_sound_ms": round(voice_ms)})
            elif event == "recognition_diagnostic" and message["decision"] in {"rejected", "kept"} and message["phase"] == "final":
                logger.warning("Mira speech result %s: %s", "dropped" if message["decision"] == "rejected" else "kept", message["reason"])
                if self.recorder:
                    self.recorder.trace_stage({key: message[key] for key in ("event", "reason", "text")})
            elif event == "status" and message["status"] == "stt_reconnecting":
                logger.warning("Mira speech recognition dropped and is reconnecting.")
            elif event == "final" and self.recorder:
                self.recorder.caller(message["text"], message["uncertain"])
            elif event == "status" and message["status"] in {
                "stt_unavailable", "tts_unavailable", "playback_timeout", "playback_failed",
            }:
                self.stop_reason = "provider_unavailable"
                if self.recorder:
                    self.recorder.errors.append(message["status"])
            elif event == "announcement":
                self.booking_playback, self.booking_acknowledged = message["id"], False
            elif event == "end_call" and not self.stop_reason:
                self.stop_reason = "goodbye"
            if self.stop_reason:
                self.done.set()

    async def receive(self, voice: MiraVoiceSession, message: dict) -> bool:
        if message.get("streamId") != self.stream_id:
            return True
        event = message.get("event")
        if event == "stop":
            return False
        if event == "playedStream":
            async with self.lock:
                if not self.checkpoint or message.get("name") != self.checkpoint:
                    return True
                identifier, self.checkpoint = self.playback, None
                if self.recorder:
                    self.recorder.played(identifier)
            for marker in ("playback_started", "playback_voiced", "playback_finished"):
                await voice.event(VoiceEvent(event=marker, playback_id=identifier, audio_kind="live_pcm"))
            if identifier == self.booking_playback and voice.completed_playback_id == identifier:
                self.booking_acknowledged = True
                self.booking_playback = None
            if identifier == self.goodbye_playback and voice.completed_playback_id == identifier:
                self.stop_reason = "goodbye"
                self.done.set()
        elif event == "media":
            media = message.get("media")
            if not isinstance(media, dict) or media.get("track", "inbound") != "inbound":
                return True
            chunk = media.get("chunk")
            if not isinstance(chunk, (str, int)) or not str(chunk).isdecimal() or len(str(chunk)) > 12:
                raise ValueError("Missing media chunk number")
            index = int(chunk)
            if self.last_chunk is not None:
                if index <= self.last_chunk:
                    return True
                if index > self.last_chunk + MAX_LOST_CHUNKS:
                    raise ValueError("Media chunk gap")
                if index != self.last_chunk + 1 and voice.input:
                    voice.input.block_confirmation = True
                    # A gap of over a tenth of a second could hide a word such as "don't".
                    voice.input.doubtful |= index > self.last_chunk + 5
            self.last_chunk = index
            payload = base64.b64decode(media.get("payload", ""), validate=True)
            if not payload or len(payload) > 3200:
                raise ValueError("Invalid media size")
            if self.recorder:
                self.recorder.caller_audio(ulaw_to_pcm(payload))
            data = self.remainder + payload
            length = len(data) // FRAME_BYTES * FRAME_BYTES
            self.remainder = data[length:]
            for offset in range(0, length, FRAME_BYTES):
                await voice.audio(data[offset:offset + FRAME_BYTES])
        return True


async def _read_event(websocket: WebSocket) -> dict:
    raw = await websocket.receive_text()
    if len(raw) > 8192:
        raise ValueError("Oversized stream event")
    message = json.loads(raw)
    if not isinstance(message, dict):
        raise ValueError("Invalid stream event")
    return message


def _stream_start(message: dict) -> tuple[str, str]:
    start = message.get("start")
    if message.get("event") != "start" or not isinstance(start, dict):
        raise ValueError("Missing stream start")
    stream, uuid = start.get("streamId"), start.get("callId")
    codec = start.get("mediaFormat")
    if (not isinstance(stream, str) or not PROVIDER_ID.fullmatch(stream)
            or not isinstance(uuid, str) or not PROVIDER_ID.fullmatch(uuid) or not isinstance(codec, dict)
            or codec.get("encoding") != "audio/x-mulaw" or str(codec.get("sampleRate")) != "8000"):
        raise ValueError("Invalid stream start")
    return stream, uuid


async def _listen(websocket: WebSocket, media: PhoneMedia, voice: MiraVoiceSession) -> None:
    while await media.receive(voice, await _read_event(websocket)):
        if media.done.is_set():
            break


@router.websocket(MEDIA + "/{identifier}")
async def media(websocket: WebSocket, identifier: str, settings: Settings = Depends(get_settings)) -> None:
    try:
        repo = _store(websocket, settings)
    except HTTPException:
        await websocket.close(1008)
        return
    if not SESSION_ID.fullmatch(identifier) or not signature_valid(
        websocket, settings, "GET", MEDIA + "/" + identifier, public_origin=_wss(settings),
    ):
        await websocket.close(1008)
        return
    await websocket.accept()
    call = session = adapter = live = engine = call_repo = speech = None
    recorder = CallRecorder() if settings.mira_recording_enabled else None
    reason = None
    try:
        async with asyncio.timeout(8):
            stream_id, call_uuid = _stream_start(await _read_event(websocket))
            call = await run_in_threadpool(repo.claim, identifier, call_uuid)
        if call is None:
            return
        async with AsyncExitStack() as resources:
            adapter = PhoneMedia(websocket, stream_id, recorder)
            usage = ProviderUsage()
            call_repo = CallRepository(repo)
            engine = PhoneGemini(call_repo, call)
            engine.hospital = settings.mira_hospital_name
            engine.ends_at = time.monotonic() + settings.mira_inbound_seconds
            await run_in_threadpool(engine.recognise)
            if recorder:
                live = adapter.live = LiveCall(call, recorder, lambda: engine.name or engine.known)
                websocket.app.state.mira_live_call = live
            client = await resources.enter_async_context(gemini_client(settings))
            engine.generate = LiveGemini(settings, usage, client.models, requests=PHONE_GEMINI_REQUESTS)
            engine.summarise = LiveGemini(settings, usage, client.models, requests=PHONE_GEMINI_REQUESTS)
            engine.ask_reason = engine.ask_when = engine.quick = True
            flux = await resources.enter_async_context(MiraFlux(settings))
            speech = LiveSpeech(flux, settings.mira_voice, usage)
            if settings.mira_voice_engine == "gemini":
                speech = GeminiSpeech(settings, usage, speech, client.models)
                resources.callback(asyncio.create_task(speech.prepare()).cancel)
            elif settings.mira_voice_engine == "elevenlabs" and settings.elevenlabs_api_key and settings.mira_elevenlabs_voice_id:
                speech = await resources.enter_async_context(ExpressiveSpeech(settings, usage, speech))
            directory = await run_in_threadpool(call_repo.directory)
            terms = [row["name"].removeprefix("Dr ") for row in directory] + sorted({row["department"] for row in directory})
            terms += HEALTH_TERMS

            def pre_turn(text: str, trusted: bool) -> MiraTurn | None:
                if recorder and not recorder.refused and refuses_recording(text):
                    recorder.refuse()
                    return engine.recording_stopped(text, trusted)
                return engine.identity_turn(text, trusted)

            session = PhoneVoice(engine, adapter.emit, stt=NovaStream(settings, terms, usage, seconds=settings.mira_inbound_seconds + 10),
                                 tts=speech, pre_turn=pre_turn)
            session.recorder = recorder
            session.listen_twice(await resources.enter_async_context(SecondHearing(settings, terms)))
            try:
                async with asyncio.timeout(settings.mira_inbound_seconds):
                    await session.start(engine.opening(recorded=bool(recorder)))
                    listener = asyncio.create_task(_listen(websocket, adapter, session))
                    stopping = asyncio.create_task(adapter.done.wait())
                    tasks = {listener, stopping}
                    try:
                        await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                        if listener.done():
                            listener.result()
                    finally:
                        for task in tasks:
                            task.cancel()
                        await asyncio.gather(*tasks, return_exceptions=True)
                reason = adapter.stop_reason
            finally:
                await session.stop()
                await engine.finish_note()
    except TimeoutError:
        reason = "session_limit"
    except WebSocketDisconnect:
        # Only a continuation or hangup callback can identify what happened to the caller leg.
        pass
    except (ValueError, TypeError, OSError, RuntimeError, MiraError, MiraProviderError, DeepgramSpeechError,
            binascii.Error):
        reason = "provider_unavailable"
    finally:
        ended = time.monotonic_ns()
        if live:
            live.ended_at = repo.clock()
        if call_repo:
            await run_in_threadpool(call_repo.flush, identifier)
        if call and engine and engine.contact:
            with suppress(MiraError):
                await run_in_threadpool(repo.save_contact, identifier, call["provider_call_uuid"], engine.contact)
        if call:
            with suppress(MiraError):
                if adapter and adapter.booking_acknowledged:
                    await run_in_threadpool(repo.booking_announced, identifier, call["provider_call_uuid"])
                if reason in {"provider_unavailable", "session_limit"}:
                    await run_in_threadpool(repo.mark_handoff, call["owner"], identifier, reason)
                elif reason != "handoff":
                    await run_in_threadpool(repo.end_media, identifier, call["provider_call_uuid"],
                                            goodbye=reason == "goodbye")
        with suppress(RuntimeError, WebSocketDisconnect):
            await websocket.close()
        if call and recorder:
            if reason in {"provider_unavailable", "session_limit"}:
                recorder.errors.append(reason)
            if getattr(speech, "failed", False):
                recorder.errors.append("voice_fallback")  # The chosen voice failed, so the usual one was used.
            await run_in_threadpool(_save_files, repo, call["provider_call_uuid"],
                                    lambda record: save_call(settings, record, recorder, ended))
