"""Resolve a recognition profile once per call and interpret provider language evidence."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from app.config import Settings

RecognitionProfile = Literal["indian_english", "tamil", "tanglish", "automatic"]
VocabularyGroup = Literal["none", "business", "salon", "geography"]
ConversationLanguage = Literal["en", "ta", "mixed"]

LANGUAGE_NAMES: dict[str, ConversationLanguage] = {
    "english": "en", "ஆங்கிலத்தில்": "en", "ஆங்கிலம்": "en", "இங்கிலீஷ்ல": "en",
    "tamil": "ta", "தமிழில்": "ta", "தமிழ்ல": "ta", "தமிழ்": "ta",
    "tanglish": "mixed", "டாங்லிஷில்": "mixed", "டாங்லிஷ்ல": "mixed", "டாங்லிஷ்": "mixed",
}
LANGUAGE_TARGET = "(?P<language>" + "|".join(sorted(LANGUAGE_NAMES, key=len, reverse=True)) + ")"
LANGUAGE_REQUEST_PREFIX = (
    r"^(?:(?:ok(?:ay)?|now|please|actually|from now on|going forward|can you|could you|would you|"
    r"let's|i want you to|சரி|இப்போ|இனிமேல்|தயவுசெய்து)[, ]+)*"
)
LANGUAGE_REQUESTS = (
    re.compile(LANGUAGE_REQUEST_PREFIX +
               r"(?:speak|talk|reply|answer|respond|continue|switch|tell|use|i prefer)"
               r"(?: (?:me|us|that|this|with me))?(?: (?:in|to))? " + LANGUAGE_TARGET +
               r"(?=$|,| (?:please|what|which|how|why|whether|when|where|about|instead|from now on|for the rest|going forward)\b)"),
    re.compile(LANGUAGE_REQUEST_PREFIX + LANGUAGE_TARGET +
               r"(?: (?:la|le))?[, ]+(?:(?:பதில்|reply) )?"
               r"(?:பேசுங்கள்|பேசுங்க|பேசு|சொல்லுங்கள்|சொல்லுங்க|சொல்லு|pesunga|pesu|sollunga|sollu|pannunga|please)"
               r"(?=$|[ ,])"),
)
ONE_REPLY = re.compile(r"\b(?:only|just) (?:for )?this (?:reply|answer|question)\b|\bfor this (?:reply|answer) only\b")
QUOTED_SPEECH = re.compile(r'"[^"\n]*"|“[^”\n]*”|(?<!\w)\x27[^\x27\n]+\x27(?!\w)')


def requested_language(text: str) -> ConversationLanguage | None:
    """Recognize an explicit persistent language request in a committed caller turn."""
    normalized = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    for clause in reversed(re.split(r"[.!?;]+", QUOTED_SPEECH.sub(" ", normalized))):
        clause = " ".join(clause.split()).strip(" ,")
        if ONE_REPLY.search(clause):
            continue
        for pattern in LANGUAGE_REQUESTS:
            if match := pattern.match(clause):
                return LANGUAGE_NAMES[match["language"]]
    return None

PROFILES: dict[RecognitionProfile, tuple[str, tuple[str, ...]]] = {
    "indian_english": ("en-IN", ()),
    "tamil": ("ta", ()),
    "tanglish": ("multi", ("en", "ta")),
    "automatic": ("multi", ()),
}
VOCABULARY: dict[VocabularyGroup, tuple[str, ...]] = {
    "none": (),
    "business": ("CRM", "ERP", "appointment", "customer", "billing", "inventory", "invoice",
                 "subscription", "follow-up", "payment"),
    "salon": ("salon", "beauty parlour", "beautician", "haircut", "facial", "spa", "membership"),
    "geography": ("Chennai", "OMR", "ECR", "Tambaram", "Sholinganallur", "Neelankarai", "Palavakkam", "Besant Nagar"),
}
INTERVIEW_KEYTERMS = re.compile(
    r"(?i)(?<!\w)(?:FastAPI|PostgreSQL|Postgres|Redis|SQLAlchemy|Pydantic|Celery|Django|Flask|"
    r"Kubernetes|Docker|Terraform|RabbitMQ|Kafka|MongoDB|DynamoDB|Elasticsearch|OpenTelemetry|"
    r"Prometheus|Grafana|OAuth2|JWT|gRPC|GraphQL|pytest|TypeScript|Next\.js|LangChain|LangGraph)(?!\w)",
)


def technical_keyterms(*references: str) -> tuple[str, ...]:
    """Select supported technology names in document order, with priority text first."""
    terms = {}
    for document in references:
        for match in INTERVIEW_KEYTERMS.finditer(document):
            term = match[0]
            key = term.casefold()
            if key == "postgres":
                key, term = "postgresql", "PostgreSQL"
            terms.setdefault(key, term)
    return tuple(terms.values())[:12]


@dataclass(frozen=True)
class Recognition:
    profile: RecognitionProfile
    vocabulary_group: VocabularyGroup

    def provider_options(self, settings: Settings, *, interview_terms: tuple[str, ...] = ()) -> dict:
        language, hints = PROFILES[self.profile]
        options = {
            "model": settings.deepgram_model,
            "language": language,
            "interim_results": True,
            "smart_format": True,
            "punctuate": True,
            "endpointing": settings.stt_endpointing_ms,
        }
        if hints:
            options["language_hint"] = list(hints)
        terms = VOCABULARY[self.vocabulary_group]
        if interview_terms and settings.deepgram_model.startswith("nova-3"):
            terms = tuple(dict.fromkeys((*interview_terms, *terms)))
        if terms:
            options["keyterm"] = list(terms)
        if settings.stt_utterance_end_ms:
            options["utterance_end_ms"] = settings.stt_utterance_end_ms
        return options

    def public(self, settings: Settings) -> dict:
        language, hints = PROFILES[self.profile]
        return {
            "model": settings.deepgram_model, "profile": self.profile, "language": language,
            "language_hints": list(hints), "vocabulary_group": self.vocabulary_group,
            "endpointing_ms": settings.stt_endpointing_ms,
            "utterance_end_ms": settings.stt_utterance_end_ms or None,
            "vad_stop_seconds": settings.stt_vad_stop_seconds,
            "turn_stop_seconds": settings.stt_turn_stop_seconds,
            "turn_timeout_seconds": settings.stt_turn_timeout_seconds,
        }


@dataclass
class DetectedLanguage:
    current: str | None = None
    candidate: str | None = None
    evidence: int = 0

    def observe(self, result) -> str | None:
        channel = getattr(result, "channel", None)
        alternatives = getattr(channel, "alternatives", ())
        if not alternatives:
            return self.current
        alternative = alternatives[0]
        counts = Counter(
            str(word.language).lower().split("-", 1)[0]
            for word in getattr(alternative, "words", ()) or ()
            if getattr(word, "language", None) and (getattr(word, "confidence", None) or 0) >= 0.65
        )
        if counts["en"] >= 2 and counts["ta"] >= 2:
            self.current, self.candidate, self.evidence = "mixed", None, 0
        elif counts:
            best, count = counts.most_common(1)[0]
            if best not in {"en", "ta"} or count < 2 or count * 4 < 3 * counts.total():
                return self.current
            self.evidence = self.evidence + count if best == self.candidate else count
            self.candidate = best
            if self.evidence >= 4:
                self.current = best
        return self.current
