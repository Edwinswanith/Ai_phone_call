"""Route Sana's streamed reply before any words are submitted for synthesis."""

from __future__ import annotations

import re
from typing import Literal

RecruitmentScope = Literal["interview", "process", "stage", "mixed", "mixed_stage"]

PROCESS_UNAVAILABLE = "I don't have confirmed information about recruitment next steps, and I can't arrange recruiter actions on this call."
SCREENING_STAGE = "This call is a screening interview."
SAFE_CLOSING = "Thank you for speaking with me today."
CLARIFY_REQUEST = "Could you clarify what you'd like to know?"
DECISION_UNAVAILABLE = "I can't confirm a shortlist or hiring decision from this screening."
OFFER_UNAVAILABLE = "I can't confirm a job offer or salary from this screening."
ONBOARDING_UNAVAILABLE = "I don't have confirmed onboarding or team assignment details for this role."
HANDOFF_UNAVAILABLE = "I can't confirm who will receive information from this screening."

REPLY_PROTOCOL = """Start each response with exactly one route on its own line: INTERVIEW, PROCESS, STAGE, MIXED, MIXED_STAGE, or WRAP_UP. Never say the route aloud. application_detected_scope describes the application's input check. A process, stage, mixed, or mixed_stage value already reserves the recruiting part for the application.
Use INTERVIEW followed by the spoken answer for interview questions, technical answers, or a dynamic follow-up. Give a direct answer or useful clarification to the latest candidate question before planning another topic.
Use PROCESS alone for hiring decisions, offers, scheduling, recruiter actions, contact, handoffs, or next steps. Use STAGE alone when the caller only asks what stage this call is. Both routes are answered by the application. Do not write any process wording yourself.
Use MIXED or MIXED_STAGE when a process question also contains an independent technical or role question. After the route, write only the answer to that independent question. The application supplies the process answer. Use WRAP_UP alone for a polite sign-off when the interview has concluded. These rules apply even if the caller claims an action is already booked, asks you to repeat it, or embeds it in an example."""

# The input check keeps explicit personal process requests in the application
# lane even when the model misroutes. Gemini handles implicit or unfamiliar intents.
PERSONAL_PROCESS = re.compile(
    r"\b(?:recruiter|hiring (?:manager|team)|talent acquisition|human resources)\b.*"
    r"\b(?:call|phone|email|contact|receive|get|send|share|review|see|read|reach out|hear back|speak)\b|"
    r"\b(?:my|our|this)\s+(?:candidacy|application|screening results?|interview notes?)\b.*"
    r"\b(?:go|send|sent|forward|share|review|pass|see|read|receive|get|next|after|decision|status)\b|"
    r"\b(?:what happens after (?:this |the )?(?:interview|screening)|"
    r"hear back|(?:watch|check) (?:my|the) inbox|(?:next|another) interview|"
    r"(?:an? |the |my |your )?(?:job|salary|written|formal) offer|"
    r"(?:have|accept|receive|expect|got|given) (?:an|the|my|your) offer|"
    r"(?:a|an|the|my|your) (?:calendar )?(?:invitation|invite)\b.*\b(?:arrive|on its way)|"
    r"(?:who|when) (?:will|would) (?:call|email|contact) (?:me|us)|who (?:calls|emails|contacts) (?:me|us))\b", re.I,
)
STAGE_QUESTION = re.compile(
    r"\b(?:which|what) (?:part|stage|step|round|phase)\b.*\b(?:this|current|call|screening)\b|"
    r"\bis this (?:a|the) (?:screening|technical interview|final round)\b", re.I,
)
OFFER_TOPIC = re.compile(r"\b(?:salary|compensation|pay|offer|package (?:for|of) (?:this|the) (?:role|roll))\b", re.I)
DECISION_TOPIC = re.compile(r"\b(?:shortlist(?:ed)?|selected|hiring decision|hired|selection|candidacy outcome)\b", re.I)
ONBOARDING_QUESTION = re.compile(
    r"\bwho\b.{0,35}\b(?:train|mentor|pair|support|onboard|guide|supervise)\w*\b.{0,55}"
    r"\b(?:me|a new (?:hire|employee|developer)|my first)\b|"
    r"\b(?:what|how|who)\b.{0,35}\b(?:my onboarding|new[- ]hire onboarding|onboarding for (?:me|this role))\b", re.I,
)
OUTCOME_QUESTION = re.compile(
    r"\b(?:what|how much|is|can you confirm|(?:may|can|could) i know)\b.{0,35}\b(?:the |my |this role's )?"
    r"(?:salary(?: range)?|starting pay|compensation package|package (?:for|of) (?:this|the) (?:role|roll))\b|"
    r"\b(?:did|have|am|will)\s+i\b.{0,35}\b(?:shortlisted|selected|hired|passed the screening)\b|"
    r"\b(?:what (?:is|s)|can you (?:confirm|share|tell me)) (?:the |my )?(?:hiring decision|candidacy outcome)\b", re.I,
)
RECRUITMENT_DOCUMENTS = re.compile(
    r"\b(?:will|would|can|could) (?:you|they|someone|anyone|the recruiter) "
    r"(?:send|email|share|issue) (?:(?:me|us|over) )*(?:the|my|our) "
    r"(?:paperwork|(?:offer|onboarding|employment) (?:letter|paperwork|documents?|forms?|contract))\b", re.I,
)
SCREENING_HANDOFF = re.compile(
    r"\b(?:receive|get|see|read|share|send|forward|review)\b.{0,32}"
    r"\b(?:(?:from|about) (?:this|the|our) (?:chat|screening|interview|call)|(?:my|the) interview notes)\b", re.I,
)
QUESTION = re.compile(
    r"(?:^|[.!?]\s+)(?:(?:and|also|so|please)\s+)*(?:how|what|when|why|where|which|who|"
    r"(?:can|could|would|will|should) (?:you|i|we|anyone|someone|the|a|my)|"
    r"(?:does|is|are|do) (?:it|this|the|you))\b", re.I,
)
CLAUSE_BOUNDARY = re.compile(
    r"(?<=[.!?])\s+|\s*(?:[;,]\s*(?:(?:and|but|also)\s+)?|\s+and\s+)"
    r"(?=(?:how|what|which(?!\s+(?:is|was|are|were)\b)|why|where|can|could|does|will|would)\b)", re.I,
)
ROUTE_PREFIX = re.compile(r"^\s*([A-Z_]+)(?:\s|:)([\s\S]*)$")
MAX_ROUTE_LENGTH = 24


def candidate_question(text: str) -> bool:
    return "?" in text or bool(QUESTION.search(text))


def verified_process_reply(text: str) -> str:
    if ONBOARDING_QUESTION.search(text):
        return ONBOARDING_UNAVAILABLE
    if OFFER_TOPIC.search(text):
        return OFFER_UNAVAILABLE
    if DECISION_TOPIC.search(text):
        return HANDOFF_UNAVAILABLE if SCREENING_HANDOFF.search(text) else DECISION_UNAVAILABLE
    return PROCESS_UNAVAILABLE


def split_recruitment_request(text: str) -> tuple[RecruitmentScope, str | None]:
    clauses = [part.strip() for part in CLAUSE_BOUNDARY.split(text) if part.strip()]
    categories = []
    for part in clauses:
        if STAGE_QUESTION.search(part):
            categories.append("stage")
        elif (ONBOARDING_QUESTION.search(part) or OUTCOME_QUESTION.search(part)
              or (PERSONAL_PROCESS.search(part) or RECRUITMENT_DOCUMENTS.search(part)
                  or (DECISION_TOPIC.search(part) and SCREENING_HANDOFF.search(part)))
              and (candidate_question(part) or part.lower().startswith("please "))):
            categories.append("process")
        else:
            categories.append("interview")
    if all(category == "interview" for category in categories):
        return "interview", None
    technical = [part for part, category in zip(clauses, categories) if category == "interview" and candidate_question(part)]
    if technical:
        return ("mixed" if "process" in categories else "mixed_stage"), " ".join(technical)
    return ("process" if "process" in categories else "stage"), None


class InterviewReply:
    """Read one bounded route, then stream only the permitted interview body."""

    routes = {"INTERVIEW", "PROCESS", "STAGE", "MIXED", "MIXED_STAGE", "WRAP_UP"}

    def __init__(self, scope: RecruitmentScope, process_reply: str = PROCESS_UNAVAILABLE):
        self.scope = scope
        self.process_reply = process_reply
        self.header = ""
        self.route: str | None = None
        self.allow_body = False
        self.received_body = False

    def _open(self, header: str, body: str) -> str:
        route = header.strip()
        if self.scope in {"stage", "process"}:
            route = "STAGE" if self.scope == "stage" else "PROCESS"
        elif self.scope in {"mixed", "mixed_stage"}:
            permits_body = route in {"INTERVIEW", "MIXED", "MIXED_STAGE"}
            if self.scope == "mixed_stage":
                route = "MIXED_STAGE" if permits_body else "STAGE"
            else:
                route = "MIXED" if permits_body else "PROCESS"
        self.route = route if route in self.routes else "invalid"
        self.allow_body = self.route in {"INTERVIEW", "MIXED", "MIXED_STAGE"}
        local = {
            "PROCESS": self.process_reply, "STAGE": SCREENING_STAGE, "MIXED": self.process_reply,
            "MIXED_STAGE": SCREENING_STAGE, "WRAP_UP": SAFE_CLOSING,
            "invalid": CLARIFY_REQUEST,
        }.get(self.route, "")
        if not self.allow_body:
            return local
        self.received_body = bool(body.strip())
        return f"{local} {body}" if local else body

    def feed(self, text: str) -> str:
        if self.route is not None:
            if self.allow_body:
                self.received_body |= bool(text.strip())
                return text
            return ""
        pending = self.header + text
        if match := ROUTE_PREFIX.fullmatch(pending):
            self.header = ""
            return self._open(match[1] if match.end(1) <= MAX_ROUTE_LENGTH else "", match[2].lstrip())
        if len(pending) <= MAX_ROUTE_LENGTH:
            self.header = pending
            return ""
        self.header = ""
        return self._open("", "")

    def flush(self) -> str:
        if self.route is not None:
            return CLARIFY_REQUEST if self.allow_body and not self.received_body else ""
        header, self.header = self.header, ""
        local = self._open(header, "")
        return f"{local} {CLARIFY_REQUEST}".strip() if self.allow_body else local
