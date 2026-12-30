"""Narrow suppression of a repeated, already delivered application opening."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from app.voice.prompts import DEFAULT_AGENT_NAME, DEFAULT_COMPANY_NAME
from app.voice.recognition import requested_language

if TYPE_CHECKING:
    from app.voice.session import ConversationRequest


ORDINARY_QUESTION = re.compile(
    r"(?:what can you do(?: for (?:me|us))?|how can you (?:help|assist)(?: (?:me|us))?|"
    r"what can you (?:help|assist) (?:me|us) with|"
    r"what (?:kinds? of |types? of )?(?:questions|topics) can (?:i|we) (?:ask|discuss)|"
    r"why did you (?:call|contact|reach out to) (?:me|us)(?: today)?|"
    r"why are you (?:calling|contacting) (?:me|us)(?: today)?|"
    r"(?:what is|what['’]s) the (?:purpose|reason)(?: (?:of|for) (?:this|the|your) (?:call|conversation))?)"
    r"(?: (?:on|during) this call)?",
    re.IGNORECASE,
)
TAMIL_CAPABILITIES = re.compile(
    r"(?:(?:இந்த(?:க்)? (?:காலில்|கால்ல|அழைப்பில்)|இந்த callல) )?"
    r"(?:(?:உங்களால்|உங்களால|நீங்க|எனக்கு|எங்களுக்கு) )*"
    r"என்ன (?:உதவி (?:செய்ய|பண்ண)|help பண்ண) (?:முடியும்|முடியுமா)",
    re.IGNORECASE,
)
DIRECT_REQUEST = re.compile(
    r"(?:(?:what|why|when|where|which|how|who)\s+\S|"
    r"(?:can|could|would) you (?:explain|compare|describe|help|show|summari[sz]e|outline|tell)\b|"
    r"(?:please )?(?:explain|compare|describe|list|recap|summari[sz]e|outline|calculate|recommend|help me with)\s+\S)", re.I,
)
TAMIL_REQUEST = re.compile(r"(?:^|\s)(?:என்ன|எப்படி|எவ்வளவு|எத்தனை|எப்போது|முடியுமா|சொல்லுங்க)(?=$|[\s,])")
TANGLISH_REQUEST = re.compile(
    r"(?:(?:(?:neenga|ungalala|enakku|indha call-la) )*enna (?:help|udhavi)|"
    r"edhukku (?:call|phone)|(?:enakku )?[\w -]{1,80} help pann(?:unga|a mudiyuma))\b", re.I,
)
IDENTITY_REQUEST = re.compile(
    r"\b(?:your (?:name|company|identity|role|developer|creator|underlying model|model provider|model)|"
    r"(?:introduce|reintroduce) yourself|(?:your |self[- ])introduction|who (?:exactly )?(?:are you|you are)|"
    r"who(?: is|['’]s) (?:this|speaking|calling)|who called me|what (?:kind|type) of (?:assistant|bot|ai) are you|"
    r"what (?:exactly )?are you(?=$|\s*[,.!?])|(?:tell|share).*?about yourself|"
    r"who (?:built|created|developed) (?:you|this (?:ai |voice )?assistant)|"
    r"what (?:should|can|do) (?:i|we) call you|who (?:exactly )?am i (?:talking|speaking) (?:to|with)|(?:the|your) underlying (?:ai )?model|"
    r"say (?:it|that) again|repeat (?:that|the opening|your introduction)|are you (?:a real person|human|an? ai))\b|"
    r"(?:நீங்க(?:ள்)?|நீங்கள்|உங்களை|நீ)\s+(?:யார்|யாரு|யாருன்னு)|"
    r"(?:உங்க(?:ளுடைய|ளின்|ள்|ளோட)?|உனது)\s+(?:பெயர்|நிறுவனம்|அடையாளம்|மாடல்|name|company|role|model)|"
    r"அறிமுகப்படுத்த|யாருடன் பேசுகிறேன்|(?:யார்|யாரு) (?:பேசுறீங்க|பேசுகிறீர்கள்)|மீண்டும் சொல்ல|"
    r"\b(?:(?:neenga(?:l)?|nee) yaar(?:u|unnu)?|unga(?:l)? (?:peyar|peru|name|company|role|model)|"
    r"(?:ungala(?:i)? )?(?:thirumba )?introduce pann(?:unga|u|a mudiyuma))\b", re.I,
)
GREETING_WORDS = r"(?:hi(?: there)?|hello(?: there)?|hey(?: there)?|good (?:morning|afternoon|evening)|வணக்கம்|ஹலோ|ஹாய்|vanakkam)"
GREETING_BOUNDARY = r"[\s,.!?;:…।—–]"
LEADING_GREETINGS = re.compile(rf"^(?:{GREETING_WORDS}(?=$|{GREETING_BOUNDARY}){GREETING_BOUNDARY}*)+", re.I)
IDENTITY_SENTENCE_END = re.compile(r"[.!?।]+(?:\s+|$)")
TRAILING_PUNCTUATION = re.compile(r"[.!?।\s]*")
CONTINUATION = re.compile(r"(?:,?\s+(?:and|but)\s+|[,;—]\s*)(?=I(?:\s|['’])|உங்|இந்த|என்னால்|எனக்கு)", re.I)
INTERVIEW_INTRO_CONTINUATION = re.compile(r"^\s+calling (?:about|regarding|to discuss)\b", re.I)


def opening_guard_intent(text: str) -> Literal["greeting", "request"] | None:
    """Classify an ordinary turn without editing the caller's transcript."""
    if len(text) > 450:
        return None
    text = " ".join(text.split())
    if IDENTITY_REQUEST.search(text):
        return None
    if greeting := LEADING_GREETINGS.match(text):
        text = text[greeting.end():]
        if not text:
            return "greeting"
    clauses = [" ".join(part.split()) for part in re.split(r"[.!?।]+", text) if part.strip()]
    if clauses and all(ORDINARY_QUESTION.fullmatch(part) or TAMIL_CAPABILITIES.fullmatch(part)
                       or DIRECT_REQUEST.match(part) or TAMIL_REQUEST.search(part) or TANGLISH_REQUEST.match(part)
                       or requested_language(part)
                       for part in clauses):
        return "request"
    return None


def identity_prefix(request: ConversationRequest, *, interview: bool = False) -> re.Pattern | None:
    name = re.escape(request.agent_name.strip())
    company = re.escape(request.company_name.strip())
    if not name or not company:
        return None
    tamil_name = f"(?:{name}|ஐரா)" if request.agent_name == DEFAULT_AGENT_NAME else name
    tamil_company = f"(?:{company}|ஐராலெக்ஸோ|ஐராலெக்சோ)" if request.company_name == DEFAULT_COMPANY_NAME else company
    role = (r"(?:virtual[\s-]+recruiter|AI (?:(?:voice|interview|recruitment(?: screening)?) )?(?:assistant|interviewer|recruiter|caller))"
            if interview else r"AI (?:voice )?assistant")
    affiliation_verbs = r"from|with|developed by|at|(?:calling )?on behalf of|representing" if interview else r"from|with|developed by"
    affiliation = rf"(?:{affiliation_verbs})\s+{company}"
    role_identity = rf"(?:(?:an?|your)\s+)?{role}(?:\s+{affiliation})?"
    tamil_role = rf"(?:(?:AI|செயற்கை நுண்ணறிவு)\s+(?:குரல்\s+)?உதவியாளர்|{role})"
    tamil_affiliation = rf"{tamil_company}(?:\s+(?:உருவாக்கிய|நிறுவனத்தின்)|வோட)"
    interview_disclosure = (r"|(?:this|it) is (?:an? |your )?(?:automated|AI) (?:screening )?(?:call|interview)"
                            if interview else "")
    return re.compile(
        rf"^(?:"
        rf"(?P<preface>as\s+(?:an?|your)\s+{role}(?:\s+{affiliation})?[,;]\s*)|"
        rf"(?:(?:I am|I['’]m|my name is|this is)\s+{name}(?:,?\s+(?:{role_identity}|{company}['’]s\s+{role}))?|"
        rf"(?:I am|I['’]m)\s+{role_identity}|"
        rf"(?:நான்|என் பெயர்)\s+{tamil_name}(?:,?\s+(?:{tamil_affiliation}\s+)?{tamil_role})?|"
        rf"நான்\s+(?:ஒரு\s+)?(?:{tamil_affiliation}\s+)?{tamil_role}(?:,?\s+{tamil_name})?{interview_disclosure})"
        rf"(?=$|[\s,;—.!?।]))",
        re.IGNORECASE,
    )


@dataclass
class OpeningGuard:
    prefix: re.Pattern
    keep_greeting: bool = False
    interview: bool = False
    segments: int = 0
    admitted: bool = False
    removed: bool = False

    @property
    def needs_recovery(self) -> bool:
        return self.removed and not self.admitted

    def apply(self, text: str) -> str:
        """Remove verified identity clauses at the existing sentence boundary."""
        self.segments += 1
        candidate = text.strip()
        if (self.interview or self.segments <= 3) and len(candidate) <= 300:
            greeting = LEADING_GREETINGS.match(candidate) if self.segments == 1 else None
            after_greeting = candidate[greeting.end():] if greeting else candidate
            if greeting and not after_greeting and not self.keep_greeting:
                self.removed = True
                return ""
            if match := self.prefix.match(after_greeting):
                tail = after_greeting[match.end():]
                if self.interview and INTERVIEW_INTRO_CONTINUATION.match(tail):
                    end = IDENTITY_SENTENCE_END.search(tail)
                    tail = tail[end.start():] if end else ""
                if TRAILING_PUNCTUATION.fullmatch(tail):
                    self.removed = True
                    if greeting and self.keep_greeting:
                        self.admitted = True
                        return greeting.group().rstrip(" ,;:—–")
                    return ""
                if match.group("preface"):
                    self.admitted = self.removed = True
                    return tail
                if continuation := CONTINUATION.match(tail) or IDENTITY_SENTENCE_END.match(tail):
                    self.removed = True
                    self.admitted = True
                    return tail[continuation.end():]
        self.admitted |= bool(candidate)
        return text
