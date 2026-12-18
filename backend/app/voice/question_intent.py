"""Interpret repair requests against the question the interviewer is waiting on."""

import re
from typing import Literal


QuestionIntent = Literal["repeat", "clarify", "skip"]

_FILLER = re.compile(r"^(?:(?:uh+|um+|erm|sorry|pardon|well|actually|okay|ok|please|just|haan|ji)\b\s*)+")
_REQUEST = re.compile(
    r"^(?:(?:would|do) you mind |(?:can|could|would|will|may) (?:you|we|i) |"
    r"(?:i d|i would) (?:like|prefer) (?:you )?to |let s |kindly )"
)
_QUESTION = re.compile(
    r"\b(?:(?:the|that|this|your|last|previous|current|same) (?:\w+ ){0,2}"
    r"(?:question|part|bit|line|word|one)|what (?:you (?:said|asked|(?:are|re) asking)|(?:was|is) (?:the|your|that) question))\b"
)
_AGAIN = re.compile(r"\b(?:again|anew|(?:one|once|a single) (?:more|last) time|once more|more slowly|slower|louder|once please)\b")
_REPEAT = re.compile(r"^(?:repeat\w*|restate\w*|replay\w*|come again)\b")
_DELIVER = re.compile(r"^(?:say\w*|ask\w*|read\w*|hear\w*|go (?:over|through|back over)|run (?:through|that by)|tell me|give me)\b")
_LOSS = re.compile(r"^(?:i )?(?:(?:didn t|couldn t|did not|could not|can t) (?:hear|catch)|"
                   r"missed(?= (?:it|that|what|the (?:last|first|question|part|end))))\b")
_CLARIFY = re.compile(
    r"^(?:clarify\w*|simplif\w*|rephras\w*|explain\w*|elaborat\w*|be (?:more )?specific|"
    r"what (?:exactly )?(?:do you mean|does .+ mean|are you asking)|"
    r"(?:when you (?:say|said) .+ )?do you mean|"
    r"walk me through what you (?:mean|re asking|are asking))\b"
)
_SKIP = re.compile(r"^(?:skip(?:ping)?|pass on|move (?:on|to (?:the )?next)|come back to|take (?:the )?next)\b")
_DEICTIC = re.compile(r"\b(?:that|it|this|one|next|question)\b")
_CUT_OFF = re.compile(r"\b(?:got cut off|was cut off|broke up|dropped out|went quiet)\b")
_SPEECH_PART = re.compile(r"^(?:(?:the|that|your) )?(?:last|tail|first|end|start|middle)\b")
_REPORTED = re.compile(
    r"\b(?:if|unless|whether|told (?:me|us|them)|asked (?:me|us|them)|"
    r"(?:don t|do not|never) (?:ask|repeat|skip))\b"
)
_SCOPE_OPTION = re.compile(r"^do you mean (.{2,60}) or (.{2,60})$")


def question_intent(words: str, pending_question: str = "") -> QuestionIntent | None:
    words = re.sub(r"\s+(?:please|kindly|ji)$", "", _FILLER.sub("", words).strip())
    if not words or _REPORTED.search(words):
        return None
    request = _REQUEST.sub("", words, count=1)
    addressed = request != words
    target = bool(_QUESTION.search(request))
    refers_back = bool(_DEICTIC.search(request))
    short = len(request.split()) <= 6
    if _REPEAT.match(request) and (addressed or target or (pending_question and short)):
        return "repeat"
    if _DELIVER.match(request) and (_AGAIN.search(request) or (target and request.endswith(" once"))):
        if addressed or target or (pending_question and short):
            return "repeat"
    if pending_question:
        if (_AGAIN.fullmatch(request) or (target and (_AGAIN.search(request) or request.endswith(" once")))
                or _QUESTION.fullmatch(request)
                or (_LOSS.match(request) and (short or target or "what you " in request))
                or ((target or _SPEECH_PART.match(request)) and _CUT_OFF.search(request))):
            return "repeat"
        if request in {"skip", "pass", "next", "move on"} or (_SKIP.match(request) and (target or (short and refers_back))):
            return "skip"
        if _CLARIFY.match(request):
            # A technical cross-question can also begin with “could you explain”.
            # Require a reference back, or an overlap with the pending question.
            topic_words = {word for word in pending_question.split() if len(word) > 3}
            if (target or re.search(r"\b(?:this|that|it)(?: (?:a bit|further|more))?$", request)
                    or request.startswith(("what do you mean", "what exactly do you mean", "do you mean"))
                    or (short and (addressed or len(request.split()) <= 2))
                    or topic_words.intersection(request.split())):
                return "clarify"
    # Report reconstruction has no pending state for some historical rows.
    if request == "come again":
        return "repeat"
    return None


def clarification_reply(request: str, question: str) -> str:
    if _SCOPE_OPTION.fullmatch(request) and re.search(r"\btest\w*\b", question):
        if len(re.findall(r"\btests?\b", request)) >= 2:
            return "Either type of test is fine. Tell me which you used and what it checked."
    return "Which part of that question would you like me to explain?"
