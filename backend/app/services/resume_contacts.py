"""Extract contact options supported by the candidate's resume text."""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from typing import Literal

import httpx

from app.config import Settings
from app.services.phone import normalize_indian_mobile

ContactStatus = Literal["extracted", "ambiguous", "missing"]
ContactSource = Literal["labeled", "header", "contact_section"]
_SEPARATORS = str.maketrans({"–": "-", "—": "-", "‐": "-", "‑": "-", "−": "-"})
_MOBILE = re.compile(r"(?<![\w+])(?:(?:\+91|0091|91|0)[ \t()-]*)?[6-9](?:[ \t-]*[0-9]){9}(?![\w]|[ \t-]+[0-9])")
_DIAL_PREFIX = re.compile(r"(?:\+|00)[0-9]{1,3}(?:[ \t-]*\(0\))?[ \t()-]+$")
_EMAIL = re.compile(r"[\w.+%'-]+@[\w.-]+\.[\w-]+")
_PARTS = re.compile(r"[|;•]+|\s+/\s+|,\s*(?=(?:\+?\d|reference|ref\.?|office|employer|HR)\b)", re.I)
_NAME_LABEL = re.compile(r"^(?:(?:candidate|full|legal)\s+name|name)\s*[:\-]\s*(.+)$", re.I)
_CANDIDATE_PHONE = re.compile(r"\b(?:candidate(?:'s)?|personal|primary)\s+(?:mobile|phone|contact)(?:\s+number)?\b", re.I)
_PHONE_LABEL = re.compile(r"\b(?:mobile|phone|tel(?:ephone)?|contact|whats\s?app|cell)\b|^(?:m|ph|mob)\s*:", re.I)
_INLINE_MOBILE_LABEL = re.compile(r"\s+(?:(?:candidate|personal|primary)\s+)?(?:mobile|phone)"
                                  r"(?:\s+number)?\s*[:\-]\s*", re.I)
_OTHER_CONTACT = re.compile(
    r"\b(?:ref(?:erence|eree)?|supervisor|manager|hr|employer|office|company|recruiter|reception|work|"
    r"emergency|father|mother|spouse)\b.*\b(?:mobile|phone|tel|contact|cell|whatsapp|number|no)\b|"
    r"^(?:reference|ref|hr|office|recruiter|employer|manager|fax)\b|"
    r"\b(?:aadhaar|aadhar|employee id|student id|registration|registration no|invoice|order id|project id|"
    r"postal code|pin code|pincode|pan number|roll no|passport|gst|landline)\b", re.I,
)
_CONTACT_HEADING = re.compile(
    r"^(?:(?:personal|candidate) (?:details|information|profile|contact(?: details)?)|contact(?: information| details)?|"
    r"reach me)\s*[:.-]?\s*$", re.I,
)
_REFERENCE_HEADING = re.compile(r"^(?:professional\s+)?(?:references?|referees?)\b|^emergency contacts?\b", re.I)
_BODY_HEADING = re.compile(
    r"^(?:(?:professional|career|executive|personal)?\s*(?:summary|objective|profile)|"
    r"(?:work |professional |employment )?(?:experience|history)|employment|education|academic|"
    r"(?:technical |core |professional )?skills|(?:selected |personal |academic )?projects|"
    r"(?:professional )?certifications|achievements|publications|declaration|interests|languages)(?:\s*[:.\-]|\s*$)", re.I,
)
_NON_NAMES = frozenset(
    "resume cv vitae curriculum skills portfolio github linkedin engineer engineering developer development designer analyst "
    "manager architect consultant specialist lead senior junior intern professional experience frontend backend full stack "
    "tester student fresher recruiter graduate software computer data Chennai Bengaluru Bangalore Hyderabad Mumbai Delhi "
    "Pune Kolkata India contact details profile summary phone certification application mail email".casefold().split()
)


@dataclass(frozen=True)
class ContactOption:
    value: str
    source: ContactSource
    line: int


@dataclass(frozen=True)
class ContactField:
    status: ContactStatus
    value: str | None
    options: list[ContactOption]


@dataclass(frozen=True)
class ResumeContacts:
    name: ContactField
    mobile: ContactField


@dataclass(frozen=True)
class ContactSuggestions:
    name: str | None
    mobile: str | None


def normalize_resume_mobile(value: str) -> str | None:
    """Normalize interview contacts through the existing India mobile validator."""
    return normalize_indian_mobile(unicodedata.normalize("NFKC", value).translate(_SEPARATORS).replace("-", ""))


def _candidate_name(text: str, *, labeled: bool, header_email: str = "") -> str | None:
    text = " ".join(text.strip(" \t|•·").split())
    words = text.split()
    if not 1 <= len(words) <= 6 or len(text) > 100:
        return None
    if not all(word.replace(".", "").replace("'", "").replace("’", "").replace("-", "").isalpha() for word in words):
        return None
    if not labeled and (any(word.casefold().rstrip(".") in _NON_NAMES for word in words)
                        or any(word[0].islower() for word in words)):
        return None
    if len(words) == 1 and not labeled:
        name = words[0].casefold()
        if name != header_email and not (len(name) >= 5 and header_email.endswith(name)):
            return None
    return text.title() if text.isupper() else text


def _field(options: list[ContactOption]) -> ContactField:
    by_value = {}
    for option in options:
        by_value.setdefault(option.value.casefold(), option)
    options = list(by_value.values())[:8]
    if len(options) == 1:
        return ContactField("extracted", options[0].value, options)
    return ContactField("ambiguous" if options else "missing", None, options)


def extract_resume_contacts(text: str) -> ResumeContacts:
    """Safely abstain when the document does not support one clear candidate contact."""
    lines = [line.strip() for line in unicodedata.normalize("NFKC", text).translate(_SEPARATORS).splitlines() if line.strip()]
    email = _EMAIL.search("\n".join(lines[:3]))
    header_email = email[0].partition("@")[0].casefold().rstrip("0123456789") if email else ""
    names, header_names, mobiles = [], [], []
    scope = "header"
    for index, line in enumerate(lines[:220]):
        if _CONTACT_HEADING.fullmatch(line):
            scope = "contact"
            continue
        if _REFERENCE_HEADING.match(line):
            scope = "reference"
            continue
        if _BODY_HEADING.match(line) or (scope == "header" and index >= 12):
            scope = "body"
        if scope == "reference":
            continue
        for part in _PARTS.split(line):
            part = part.strip()
            if not part or _OTHER_CONTACT.search(part) or re.search(r"\b(?:https?://|www\.|github\.com|linkedin\.com)", part, re.I):
                continue
            explicitly_labeled = bool(_CANDIDATE_PHONE.search(part))
            if scope == "body" and not explicitly_labeled:
                continue
            name_text = part
            if scope == "header" and index < 3 and (inline := _INLINE_MOBILE_LABEL.search(part)):
                if _MOBILE.match(part, inline.end()):
                    name_text = part[:inline.start()]
            if (match := _NAME_LABEL.fullmatch(name_text)) and (name := _candidate_name(match[1], labeled=True)):
                names.append(ContactOption(name, "labeled", index + 1))
            elif scope == "header" and index < 3 and (name := _candidate_name(
                name_text, labeled=False, header_email=header_email if index == 0 else "",
            )):
                header_names.append(ContactOption(name, "header", index + 1))
            labeled = explicitly_labeled or bool(_PHONE_LABEL.search(part))
            phone_text = _EMAIL.sub(" ", part)
            for match in _MOBILE.finditer(phone_text):
                # Do not reinterpret the national part of a foreign number as Indian.
                if _DIAL_PREFIX.search(phone_text[:match.start()]):
                    continue
                if number := normalize_resume_mobile(match[0]):
                    source: ContactSource = "labeled" if labeled else "contact_section" if scope == "contact" else "header"
                    mobiles.append(ContactOption(number, source, index + 1))
    if names:
        # A confident labeled name may still conflict with the prominent cover name.
        prominent = [item for item in header_names if item.line == 1]
        names.extend(prominent)
    elif header_names:
        # Two plausible header names are surfaced for review rather than guessed.
        names = header_names
    return ResumeContacts(_field(names), _field(mobiles))


async def suggest_resume_contacts(contacts: ResumeContacts, settings: Settings,
                                  transport: httpx.AsyncBaseTransport | None) -> ContactSuggestions:
    """Rank ambiguous, source-backed options without sending personal contact values."""
    from app.voice.extraction import GEMINI_API

    options = {key: field.options for key, field in (("name", contacts.name), ("mobile", contacts.mobile))
               if field.status == "ambiguous"}
    if not options or not settings.gemini_api_key or not settings.gemini_model:
        return ContactSuggestions(None, None)
    evidence = {key: [{"index": index, "source": option.source, "line": option.line}
                      for index, option in enumerate(values)] for key, values in options.items()}
    level, source = settings.gemini_thinking()
    generation = {
        "responseMimeType": "application/json",
        "responseJsonSchema": {"type": "object", "properties": {
            key: {"type": ["integer", "null"]} for key in options
        }, "required": list(options)},
        "maxOutputTokens": 256,
    }
    if source == "configured":
        generation["thinkingConfig"] = {"thinkingLevel": level.upper()}
    payload = {
        "systemInstruction": {"parts": [{"text": (
            "Review the given resume contact options using only their positions and source labels. "
            "Return the listed index if one option is clearly better supported as the candidate contact, "
            "or null if the evidence is insufficient. Do not invent options or decide who should be called."
        )}]},
        "contents": [{"parts": [{"text": json.dumps(evidence)}]}],
        "generationConfig": generation,
    }
    try:
        async with httpx.AsyncClient(transport=transport, timeout=settings.provider_timeout_seconds) as client:
            response = await client.post(
                f"{GEMINI_API}/{settings.gemini_model}:generateContent",
                headers={"x-goog-api-key": settings.gemini_api_key.get_secret_value()}, json=payload,
            )
            response.raise_for_status()
        parts = response.json()["candidates"][0]["content"]["parts"]
        selected = json.loads("".join(part.get("text", "") for part in parts if not part.get("thought")))
    except (httpx.HTTPError, ValueError, TypeError, KeyError, IndexError, AttributeError):
        return ContactSuggestions(None, None)
    if not isinstance(selected, dict):
        return ContactSuggestions(None, None)

    def value(key: str) -> str | None:
        index = selected.get(key)
        values = options.get(key, [])
        return values[index].value if type(index) is int and 0 <= index < len(values) else None

    return ContactSuggestions(value("name"), value("mobile"))
