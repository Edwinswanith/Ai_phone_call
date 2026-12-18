"""Text evidence from a settled opening reply. Delivery and authorization live in the pipeline."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.voice.controls import caller_action


# Keep periods in initials and abbreviations with their clause. STT finals are
# deliberately not sentence boundaries.
SENTENCE_END = re.compile(r"(?:[!?;]+|(?<!\b\w)\.+)(?:\s+|$)")
QUESTION_START = re.compile(
    r"\b(?:who|what|which|why|how|where|when|hello|(?:can|could|would|are|do) you|am i|is this)\b", re.I,
)
QUESTION_LEAD = re.compile(
    r"^(?:who|what|which|why|how|where|when|(?:can|could|would|are|do) you|am i|is this)\b", re.I,
)
CONNECTOR = re.compile(r"(?:[, ]+\b(?:and|but|so|then))?[, ]+$", re.I)
QUALIFIED_PREFIX = re.compile(r"\b(?:if|unless|provided|suppose|whether|said|say|quoted)\b", re.I)
CONTROL_START = re.compile(r"(?:[, ]+\b(?:and|but)\s+|,\s*|\s+(?=please\b))", re.I)


@dataclass(frozen=True)
class OpeningEvidence:
    kind: str
    reason: str
    text: str = field(repr=False)


@dataclass(frozen=True)
class OpeningAssessment:
    decision: OpeningEvidence
    questions: tuple[OpeningEvidence, ...] = ()
    statements: tuple[OpeningEvidence, ...] = ()
    volunteered_availability: OpeningEvidence | None = None
    controls: tuple[OpeningEvidence, ...] = ()


def opening_sentences(text: str) -> tuple[str, ...]:
    clauses = []
    start = 0
    for match in SENTENCE_END.finditer(text):
        if clause := text[start:match.end()].strip():
            clauses.append(clause)
        start = match.end()
    if clause := text[start:].strip():
        clauses.append(clause)
    return tuple(clauses)


def opening_controls(text: str) -> tuple[OpeningEvidence, ...]:
    evidence = []
    for clause in opening_sentences(text):
        if action := caller_action(clause):
            evidence.append(OpeningEvidence(action, "direct_control", clause))
            continue
        for split in CONTROL_START.finditer(clause):
            if QUALIFIED_PREFIX.search(clause[:split.start()]):
                break
            tail = clause[split.end():]
            if action := caller_action(tail):
                evidence.append(OpeningEvidence(action, "independent_control_clause", tail))
                break
    return tuple(evidence)
