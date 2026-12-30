"""What Mira asked last, and which times are on offer. Both are noted when she says them, for this call only.

Before this, the application read its own sentences to find out what it had asked. A new wording could then make it forget the
question, and "the later one" had nothing fixed to point at. None of this can save anything: it only says which time was meant,
and the readback still needs its own clear yes.
"""

import re
from dataclasses import dataclass, replace
from typing import Literal

Kind = Literal["reason", "how_long", "when", "other_doctor"]


@dataclass(frozen=True)
class Question:
    """The questions in Mira's last reply."""
    kinds: frozenset[Kind]
    reply: str  # As it is spoken.
    written: str  # As the application or the model wrote it.


@dataclass(frozen=True)
class Offer:
    """Real open times that wait for an answer, in the order in which they were said."""
    slots: tuple[dict, ...]
    operation: Literal["book", "reschedule"]
    for_other: bool  # For somebody else than the caller.
    playback_id: int | None = None  # None when no voice is attached.
    delivery: Literal["queued", "completed", "interrupted", "unknown"] = "queued"

    @property
    def ids(self) -> frozenset[str]:
        return frozenset(slot["id"] for slot in self.slots)


_PLACE = {"first": 0, "1st": 0, "one": 0, "second": 1, "2nd": 1, "two": 1, "third": 2, "3rd": 2, "three": 2, "last": -1}
_THING = r"(?:one|slot|option|timing)"
_NUMBERED = re.compile(rf"\b(first|second|third|last|1st|2nd|3rd) {_THING}\b|\bthe (first|second|third|last|2nd|3rd) time\b(?! (?:i|we|he|she|my)\b)|"
                       r"\b(?:number|option) (one|two|three)\b")
_BY_CLOCK = re.compile(rf"(?<!\ban )(?<!\ba )(?<!\bany )\b(earlier|later) one\b|\bthe (earlier|later|earliest|latest) (?:{_THING}|time)\b")
_ALONE = re.compile(r"(?:(?:yes|yeah|haan|okay|ok|so|um|the|please|maybe|i'll take|i want|take|book|choose|i prefer|make it|go with|give me|move it to|can you|could you|actually|instead|only|then) )*(first|second|third|last|earlier|later)(?: please)?")
ORDER = re.compile(r"\b(?:first|second|third|last|earlier|later)\b")
_NOT_THAT = re.compile(r"\b(?:no|not|neither|don't|can't|cannot|other than|except|instead of)\b")
_LEAD = r"^(?:(?:so|and|sorry|okay|ok|um|yes|yeah|ya|haan|ha|no|please|wait|actually|but) )*"  # "Okay, what was ..." agrees to nothing.
# They want to hear something again: "could you repeat the second slot", "I didn't hear the first one".
UNHEARD_IT = re.compile(r"\b(?:(?:didn't|did not|couldn't|could not) (?:\w+ )?(?:hear|catch|get)|(?:can't|cannot) (?:\w+ )?hear)\b")
HEAR_AGAIN = re.compile(rf"{_LEAD}(?:(?:can|could|would|will) you )?(?:please |just |kindly )*repeat\b|\brepeat (?:that|it|the|those|please)\b|\b(?:say|tell)\b.*\bagain\b|{UNHEARD_IT.pattern}|"
                        rf"{_LEAD}(?:what|which) (?:was|were) (?:that$|(?:the|those|these|that)(?: \w+)? (?:times?|slots?|options?|ones?|timings?)\b)")
ASKS_DETAIL = re.compile(rf"{_LEAD}(?:(?:can|could|would|will) you (?:please |just |kindly )*)?(?:what|when|which|who|whom|tell me|say|remind me|let me know|(?:may|can) i know|i (?:want|would like) to know)\b|\bagain\b|{HEAR_AGAIN.pattern}")
# An answer inside such a sentence: "what about the second one, that works for me". "Can you tell me if it is okay" has none.
CHOOSES = re.compile(r"\b(?:book|take|i'll|i will|i want(?! to (?:know|hear))|i prefer|suits me|works for me)\b|"
                     r"^(?!.*\b(?:if|whether)\b).*\b(?:it|that|one|slot|time) (?:works|(?:is|will be) (?:fine|good|okay|ok|perfect))\b")
# "Not the first one" turns that one down. "No, the first one" does not.
TURNS_DOWN = re.compile(rf"\b(?:not|don't (?:want|like|need)|except|other than) (?:the )?(?={ORDER.pattern})")


def spoken_order(reply: str, slots: list[dict]) -> list[dict]:
    """The slots whose time is in this reply, in the order in which it says them."""
    text, found = reply.casefold(), []
    for slot in slots:
        hour, minute = int(slot["starts_at"][11:13]), slot["starts_at"][14:16]
        clock = rf"\b{hour % 12 or 12}{':' + minute if minute != '00' else '(?::00)?'} ?{'ap'[hour >= 12]}\.?m"
        times = [match.start() for match in re.finditer(clock, text)]
        if not times:
            continue
        name = text.find(slot["doctor"].casefold())
        # Two doctors at the same time are told apart by their names, wherever the time is said.
        found.append(((next((at for at in times if at > name), name) if name >= 0 else times[0]), name, slot))
    shared = len({slot["starts_at"] for _, _, slot in found}) < len(found)
    return [slot for *_, slot in sorted(found, key=lambda row: (row[1], row[0]) if shared else row[0])]


def pointed_at(words: str, slots: tuple[dict, ...]) -> list[dict] | None:
    """The offered times behind "the second one" or "the later one". Several when that is not clear, and None when nothing was pointed at."""
    if _NOT_THAT.search(words) or len(set(ORDER.findall(words))) > 1:  # "The first or the second one?"
        return None
    alone = _ALONE.fullmatch(words)
    said = {next(filter(None, match.groups())) for pattern in (_NUMBERED, _BY_CLOCK) for match in pattern.finditer(words)} | ({alone[1]} if alone else set())
    if len(said) != 1:
        return None
    word = said.pop()
    if word in _PLACE:
        place = _PLACE[word]
        return [slots[place]] if place < len(slots) else list(slots)
    if len(slots) > 2 and word in {"earlier", "later"}:
        return list(slots)
    starts = [slot["starts_at"] for slot in slots]
    wanted = min(starts) if word.startswith("earl") else max(starts)
    return [slot for slot in slots if slot["starts_at"] == wanted]


# ------------------------------------------------------------ Whether they chose, asked, refused, or want to wait

@dataclass(frozen=True)
class Decision:
    """What one turn does with the times on offer. "Don't book the first one. Book the second." chooses, and "Don't book it, just repeat it" asks."""
    kind: Literal["choose", "ask", "refuse", "wait"] | None = None
    words: str = ""  # The part that points at a time: "book the second".
    clear: bool = False  # "Tell me the second time" is clear. "What about the second one?" may also be a choice.
    held: str = ""  # Where they said not to do it, or not yet.
    mixed: bool = False  # Other parts of the turn say something else, so only these words may point.

    @property
    def prepares_nothing(self) -> bool:
        return self.kind in {"refuse", "wait"} or self.kind == "ask" and self.clear


_POLITE = re.compile(r"\b(?:why (?:don't|do not|can't) you|why not|don't worry(?: about (?:it|that))?|(?:don't|do not) forget(?: to)?|(?:i )?(?:don't|do not) mind|no (?:problem|issue)s?)\b")
_BREAK = re.compile(r"[?!;,\n]+|\.(?!\d)")
_LINK = re.compile(r";|\b(?:but|and then|then|because|however)\b|\band (?=(?:just |please |only )*(?:repeat|tell|remind|say|book|take|confirm|give|let|don't|do not|dont|i'll|i will)\b)|"
                   r"(?=\b(?:before|until|till|unless|once|after) (?:i|we|you|my)\b)|(?=\bbefore (?:booking|confirming|taking)\b)|\bso\b(?= (?:the|i'll|i will|book|give|let)\b)|(?=\bif (?:my|he|she|they)\b)")
_RUN_ON = re.compile(r"\b(one|slot|time|option|that|it|first|second|third|last|earlier|later|works?|fine|okay|yet|now|anything) "
                     r"(?=(?:just |please |only )*(?:book|take|repeat|tell|remind|i'll|i will|i want|give|let me|what|was it|can you|could you|don't|do not|dont)\b)")
_FILLED = re.compile(r"^(?:(?:so|and|sorry|okay|ok|um|yes|yeah|ya|haan|no(?! need)|please|wait|actually|just|also|well|oh|madam|sir|ma'am|mira|first(?= (?:tell|repeat|say|remind|let|give))) )+")
_WHEN_READY = re.compile(r"^(?:before|until|till|unless|when) (?:i|we|you|my|booking|confirming|taking)\b")
_RIGHT = re.compile(r",? \b(?:right|correct|isn't it|is it) ?\?")  # "So the second one is 9:30, right?"
_KNOW = re.compile(r"\b(?:tell|remind) me\b|\blet me (?:know|hear)\b|\brepeat\b|\b(?:want|like|need|wanted) to (?:know|hear)\b|\b(?:may|can|could) i (?:know|hear)\b|"
                   r"\b(?:can|could|would|will) you (?:please |just )*say\b|^say (?:it|that|the|those)\b|\bgive me (?:the )?(?:times?|timings?|details)\b|"
                   r"\bmissed (?:it|that|the|what|your)\b|\bforgot (?:the|what|which)\b|" + UNHEARD_IT.pattern +
                   rf"|^(?:is|are) (?:the |that )?(?:{ORDER.pattern})|\bstill (?:free|available|open)\b" + r"|^(?:what(?! about)|which|when|who|whom|where|how(?! about)|why|did|was|were|have you|has)\b")
_LATER = re.compile(
    r"(?<!\byou )\bdecide\b|\blet you know\b|\bget back to you\b|\bcall (?:you )?back\b|\bthink (?:about|over|it over)\b|\b(?:book|confirm|tell|call|do it|inform|take it|choose)\b(?: \w+){0,3} (?:later|afterwards)$|"
    r"\b(?:let me|(?:i|we)(?:'ll| will| have to| need to| want to| must| should)|(?:once|after) (?:i|we)) (?:just |first |have |'ve )*(?:think|"
    r"(?:check|checked|see)(?= with\b| if\b| once\b| it\b| first\b| and\b| my (?:calendar|schedule|diary|work|office|leave)\b|$)|(?:ask|asked)(?! (?:the doctor|a doctor|dr|for|about|you)\b)|"
    r"(?:talk|speak|spoke|talked|discuss)(?: it| this)? (?:to|with|at) (?:my|home|family)|tell you|inform you)\b|"
    r"\bnot (?:yet|now|right now|decided|sure(?! (?:since|how|why|what|if)\b))\b|\b(?:haven't|have not|didn't|did not) (?:\w+ )?(?:decided?|finali[sz]ed?|made up)\b|^maybe later$|\bhold (?:on|off)\b|\b(?:has|have|needs?) to (?:agree|approve)\b|^(?:if|once|after) (?:he|she|they|(?:my|the) (?:husband|wife|son|daughter|mother|father|mom|dad|parents?|family|brother|sister|boss|office|manager))\b")
_OPTION = rf"(?:the |that )?(?:{ORDER.pattern})"
_NOT = r"(?:do not|don't|dont|never|no need to|need not|needn't|shouldn't|should not|not)"
_FILL = r"(?: (?:please|just|yet|want|you(?= to)|to|like|need|have|really|actually|even|now|go ahead and|going|think i|i))*"
_REFUSED = re.compile(
    rf"\b{_NOT}{_FILL} (?:book\w*|confirm|fix|reserve|schedule|go ahead|proceed|finali[sz]e|block|cancel|(?:move|shift|change|reschedule) (?:it|that|this|anything|to|yet|my (?:\w+ )?(?:appointment|visit|booking)|the (?:appointment|visit|booking)|{_OPTION})|"
    rf"(?:move|shift|change|reschedule)$)\b|\b(?:can't|cannot|won't|will not) (?:book|confirm|take {_OPTION}|do {_OPTION})\b|"
    rf"\b(?:don't|do not|dont) (?:really )?(?:want|need|like|prefer|take) (?:it|this|that|anything|{_OPTION})\b(?! to\b)|"
    rf"\b(?:{ORDER.pattern})(?: (?:one|slot|time|option))? (?:\w+ )?(?:doesn't|does not|won't|will not|isn't|is not|don't|is no) (?:\w+ )?(?:work|suit|fit|okay|ok|good|fine|possible|convenient)\b|"
    rf"\b(?:not|except|other than|instead of|leave|skip) {_OPTION}\b")
_NOT_YET = re.compile(r"\b(?:yet|now|today itself)$|\byet\b")
_CHOSEN = re.compile(r"\b(?:book|reserve|confirm|fix|schedule|block|take|pick|choose|select|i prefer|go with|go for|go ahead|cancel|make it|give me|i want|i need|i'd like|i would like|(?:move|shift|change) (?:it|my)|"
                     r"works|suits?|will (?:do|work)|sounds (?:good|fine|okay)|(?:is|are|be|also) (?:\w+ )?(?:fine|good|okay|ok|perfect|better|best|great))\b")
_WEAKLY = re.compile(rf"\b(?:{ORDER.pattern}) (?:one|slot|option|time|timing)\b|^{_OPTION}(?: please)?$|\b\d{{1,2}}(?::\d\d| ?[ap]\.?m| o'?clock)|\b(?:\w+day|tomorrow)\b|\bfor (?:my|me|him|her|myself)\b|"
                     r"^(?:that|this) (?:one|slot|time)$")
_TARGET = re.compile(rf"{ORDER.pattern}|\b\d{{1,2}}(?::\d\d)?\b")
_ASKS_IT = re.compile(r"\b(?:is|was) (?:it|that|this)\b|\b(?:it|that) (?:is|was)\b|\brepeat (?:it|that)\b|\bagain\b|\btell me$")


def _part(words: str, link: str, before: str | None) -> tuple[str | None, bool]:
    """What one part of a turn does, and whether that is clear."""
    if _WHEN_READY.match(words):
        return None, False  # "before I book" and "until I tell you" only say when.
    if _KNOW.search(words):
        return "ask", True
    if _LATER.search(words):
        return "wait", True
    if _REFUSED.search(words):
        return ("wait" if _NOT_YET.search(words) else "refuse"), True
    if before == "ask" and link in {"then", "and", "and then"} and re.match(r"(?:i'll|i will|i can|we'll|we will)\b", words):
        return None, False  # "Tell me the time, then I'll book it": first the answer.
    if re.match(r"(?:is|are|do|does)\b(?! it (?:possible|okay|ok|fine) (?:to|if|for))", words) or ASKS_DETAIL.search(words) and not CHOOSES.search(words):
        return "ask", False
    if _CHOSEN.search(words):
        return "choose", True
    return ("choose", False) if _WEAKLY.search(words) else (None, False)


def decide(text: str) -> Decision:
    """Whether a turn chooses, asks, refuses or waits. Its last clear part decides, as with people: "The second one? No, don't book yet." """
    plain = " ".join(_POLITE.sub(" ", " ".join(_RIGHT.sub("; tell me?", text[:600].lower().replace("’", "'")).split())).split())
    parts: list[tuple[str | None, bool, str]] = []
    for sentence in _BREAK.split(plain):
        sentence, place, link = _RUN_ON.sub(r"\1 ; ", " ".join(sentence.split())), 0, ""
        for match in [*_LINK.finditer(sentence), None]:
            words = sentence[place:match.start() if match else None].strip()
            if words := _FILLED.sub("", words):
                kind, clear = _part(words, link, next((part[0] for part in reversed(parts) if part[0]), None))
                parts.append((kind, clear, words))
            if match:
                place, link = match.end(), match[0].strip()
    found = Decision()
    for index, (kind, clear, words) in enumerate(parts):
        points = set(_TARGET.findall(words))
        elsewhere = bool(points and _TARGET.search(found.words) and points != set(_TARGET.findall(found.words)))
        if not kind:
            continue
        held = f"{found.held} {words}".strip() if kind in {"refuse", "wait"} else found.held
        if found.kind == "ask" and found.clear and kind in {"refuse", "wait"}:
            found = replace(found, held=held)  # "What time was it? Don't book it yet."
            continue
        if found.kind == "choose" and (
                kind == "refuse" and elsewhere
                or kind == "ask" and not elsewhere and not (not found.clear and _ASKS_IT.search(words) and not points)):
            continue  # "Book the second one, not the first." "Book it. What is the fee?"
        if kind == "ask" and not clear and found.kind in {"refuse", "wait"} and not points:
            continue
        if not points:  # "What was the second one again? Okay, book it."
            earlier = [part[2] for part in parts[:index] if ORDER.search(part[2]) and (kind != "choose" or part[0] != "refuse")]
            words = f"{earlier[-1]} {words}" if earlier and kind in {"ask", "choose"} else words
        found = Decision(kind, words, clear, held)
    return replace(found, mixed=len({part[0] for part in parts if part[0]}) > 1)
