"""Audio-span and confidence evidence for Mira's live recognition path."""

import re
from array import array
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date

from app.services.mira_conversation import MiraConversation
from app.services.mira_gemini import calendar_dates, clean_reply, preferred_date, private_digits, safe_transcript
from app.voice.mira_providers import RecognitionWord

RATE = 8000
FRAME_SAMPLES = 160
CONFIDENCE = .85
# Evidence only. These bounds do not change the Silero speech/quiet thresholds.
LEAD_FRAMES = 32
MAX_GAP_FRAMES = 6
SPEECH_ENERGY = 300
PREFIX_ENERGY = SPEECH_ENERGY // 4
GLUE_WORDS = frozenset(
    "a an the any could can would will i me my please um uh ah erm you for about with is are of to at in on "
    "have has there some just check".split()
)
VERIFICATION = re.compile(r"\b(?:verify|verified|verification|patient id|patient code|pin|otp)\b")
WRITE_OR_CONFIRM = re.compile(r"\b(?:yes|yeah|yep|okay|sure|book|cancel|confirm|reschedule|move|proceed)\b")
AVAILABILITY = re.compile(r"\b(?:appointments?|available|availability|open(?:ings?)?|slots?|schedule|free)\b")
TIME_WORDS = re.compile(
    r"\b(?:today|tomorrow|yesterday|next|morning|evening|afternoon|noon|monday|tuesday|wednesday|"
    r"thursday|friday|saturday|sunday|january|february|march|april|may|june|july|august|september|"
    r"october|november|december|am|pm|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"thirty|forty|fifty|half|quarter|\d+)\b"
)
DEMO_PATIENT_REQUEST = re.compile(r"(?:please )?verify (?:patient )?p\d{3}(?: please)?")
SIMPLE_DATE = re.compile(
    r"\b(?:today|tomorrow|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", re.I,
)
DATE_REPLY_WORDS = {"on", "for", "please", "actually", "uh", "um", "make", "it"}
PUBLIC_LOOKUP_WORDS = GLUE_WORDS | frozenset(
    "ah okay list find show look see get tell when whether if could would like appointment appointments "
    "availability available open opening openings slot slots doctor dr does morning afternoon evening".split()
)


def _date_span(text: str) -> tuple[int, int] | None:
    spans = [span for span, _ in calendar_dates(text)]
    spans.extend(match.span() for match in SIMPLE_DATE.finditer(text))
    return spans[0] if len(spans) == 1 else None


def date_reply(text: str, today: date) -> str | None:
    span = _date_span(text)
    if span is None or set(clean_reply(text[:span[0]] + " " + text[span[1]:]).split()) - DATE_REPLY_WORDS:
        return None
    return preferred_date(text, clean_reply(text), today)


def _lookup_tokens(text: str) -> list[str]:
    return [word.removesuffix("'s") for word in MiraConversation._text(text).split()]


def doctor_for_date_clarification(text: str, words: tuple[RecognitionWord, ...],
                                  doctors: Callable[[], list[dict]]) -> dict | None:
    """Retain a uniquely heard doctor only when a date is the sole uncertain field."""
    span = _date_span(text)
    if span is None or not AVAILABILITY.search(clean_reply(text)):
        return None
    before = _lookup_tokens(text[:span[0]])
    date_tokens = _lookup_tokens(text[span[0]:span[1]])
    after = _lookup_tokens(text[span[1]:])
    tokens = before + date_tokens + after
    observed = [(token, word.confidence) for word in words for token in _lookup_tokens(word.text)]
    if [token for token, _ in observed] != tokens:
        return None
    low = {index for index, (_, confidence) in enumerate(observed) if confidence < CONFIDENCE}
    date_indices = range(len(before), len(before) + len(date_tokens))
    if not low or not low.issubset(date_indices):
        return None
    other = before + after
    matches = []
    for doctor in doctors():
        name = _lookup_tokens(doctor["name"])
        if name and name[0] in {"dr", "doctor"}:
            name = name[1:]
        for index in range(len(other) - len(name) + 1):
            if (name and other[index:index + len(name)] == name
                    and (index >= len(before) or index + len(name) <= len(before))):
                extra = other[:index] + other[index + len(name):]
                if set(extra).issubset(PUBLIC_LOOKUP_WORDS):
                    matches.append(doctor)
    return matches[0] if len(matches) == 1 else None


def sample(seconds: float) -> int:
    return round(seconds * RATE)


@dataclass
class AudioTimeline:
    cursor: int = 0
    frames: deque[tuple[int, float]] = field(default_factory=lambda: deque(maxlen=LEAD_FRAMES))

    def add(self, pcm: bytes) -> None:
        samples = array("h", pcm)
        energy = sum(value * value for value in samples) / len(samples)
        self.frames.append((self.cursor, energy))
        self.cursor += len(samples)

    def onset(self, lower_bound: int, fallback: int, *, recover_prefix: bool = False) -> int:
        frames = [(start, energy) for start, energy in self.frames if start >= lower_bound]
        levels = sorted(energy for _, energy in frames if energy < SPEECH_ENERGY**2)
        noise = levels[len(levels) // 5] if levels else 0
        prefix = max(PREFIX_ENERGY**2, 9 * noise)
        strong = False
        onset = None
        gap = 0
        for start, energy in reversed(frames):
            strong |= energy >= SPEECH_ENERGY**2
            if energy < SPEECH_ENERGY**2 and not (recover_prefix and strong and energy >= prefix):
                gap += 1
                if gap > MAX_GAP_FRAMES:
                    break
                continue
            onset, gap = start, 0
        return max(lower_bound, onset if onset is not None else fallback)


def classify_confidence(text: str, minimum: float, words: tuple[RecognitionWord, ...],
                        *, pending: bool, doctors: Callable[[], list[dict]] | None = None) -> tuple[str, str | None, bool]:
    """Return policy, clarification reason, and whether planning must be read-only."""
    normalized = clean_reply(text)
    verification = bool(VERIFICATION.search(normalized) or private_digits(text))
    strict = "appointment_authorization" if pending else "patient_verification" if verification else (
        "appointment_change" if WRITE_OR_CONFIRM.search(normalized) else None
    )
    if strict:
        return strict, f"low_confidence_{strict}" if minimum < CONFIDENCE else None, False
    policy = "availability_lookup" if AVAILABILITY.search(normalized) else "general_conversation"
    if minimum >= CONFIDENCE:
        return policy, None, False
    tokens = [clean_reply(word.text) for word in words]
    low_indices = [index for index, word in enumerate(words) if word.confidence < CONFIDENCE]
    low = [tokens[index] for index in low_indices]
    directory = doctors() if low and doctors and policy == "availability_lookup" else []
    names = [re.sub(r"^(?:dr|doctor) ", "", clean_reply(entry["name"])).split() for entry in directory]

    def noncritical(index: int) -> bool:
        if tokens[index] in GLUE_WORDS:
            return True
        if tokens[index] not in {"dr", "doctor"}:
            return False
        # An exact, unique directory name must follow the honorific in the recognized words.
        matches = [name for name in names if name and tokens[index + 1:index + 1 + len(name)] == name]
        return len(matches) == 1 and all(word.confidence >= CONFIDENCE
                                         for word in words[index + 1:index + 1 + len(matches[0])])

    if low and all(noncritical(index) for index in low_indices):
        if sum(word.confidence for word in words) / len(words) >= CONFIDENCE:
            return policy, None, True
    if any(TIME_WORDS.search(token) for token in low):
        return "appointment_date_time", "low_confidence_date_or_time", False
    # Unknown proper names, misleading transcriptions and any other low-confidence content
    # stay on the clarification path. No spelling correction or inferred doctor ID.
    if low and re.search(r"\b(?:dr|doctor)\b", normalized):
        return "doctor_identification", "low_confidence_doctor_or_detail", False
    specialties = {word for entry in directory for word in clean_reply(entry["specialization"]).split()}
    if specialties.intersection(low):
        return "appointment_specialty", "low_confidence_specialty", False
    return policy, "low_confidence_content", False


def diagnostic_text(text: str, verification_pending: bool = False) -> str:
    normalized = clean_reply(text)
    if DEMO_PATIENT_REQUEST.fullmatch(normalized):
        return text
    return safe_transcript(text, verification_pending=verification_pending or bool(VERIFICATION.search(normalized)))
