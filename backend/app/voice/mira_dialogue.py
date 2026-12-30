"""What Mira asked last, and which times are on offer. Both are noted when she says them, for this call only.

Before this, the application read its own sentences to find out what it had asked. A new wording could then make it forget the
question, and "the later one" had nothing fixed to point at. None of this can save anything: it only says which time was meant,
and the readback still needs its own clear yes.
"""

import re
from dataclasses import dataclass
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
_ALONE = re.compile(r"(?:(?:yes|yeah|haan|okay|ok|so|um|the|please|maybe|i'll take|i want|take) )*(first|second|third|last|earlier|later)(?: please)?")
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
