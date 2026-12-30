"""Read the time and day a caller asks for, so that Mira can never offer or book a different one by mistake.

On 24 December 2026 a caller asked for 11:30 four times. It was free, but the model prepared 11:00 and that was booked.
The model still understands the conversation. This only reads plain times and days, and stays silent when they are unclear.
"""

import re
from dataclasses import dataclass
from datetime import date, timedelta

from app.voice.mira_availability import DAY_NAMES, MONTHS
from app.voice.mira_visit import DRUG

HOURS = dict(zip("one two three four five six seven eight nine ten eleven twelve".split(), range(1, 13)))
MINUTES = {"o'clock": 0, "oclock": 0, "fifteen": 15, "thirty": 30, "forty five": 45, "forty-five": 45}
_HOUR_WORD = "|".join(HOURS)
_UNIT = re.compile(r"\s*(?:%|days?|weeks?|months?|years?|hours?|hrs?|minutes?|mins?|times?|people|persons?|members?|children|kids|doctors?|tablets?|"
         r"degrees?|kilos?|kg|st\b|nd\b|rd\b|th\b|of\b|" + "|".join(MONTHS) + r")")
_TIME = re.compile(
    r"\b(?P<hour>1[0-2]|0?[1-9])(?:\s*[:.]\s*(?P<minute>[0-5]\d)|\s(?P<spaced>00|15|30|45)\b)?(?:\s*(?P<half>[ap])\.?\s?m\b\.?|\s*(?P<clock>o'?clock))?"
    r"(?:\s*(?:in the |at |this |tomorrow )?(?P<part>morning|afternoon|evening|night))?(?![\d:])")
_BARE_CUE = re.compile(r"\b(?:at|by|around|about|say|like|after|before|until|till|past|from|to|and|between|or|not|neither|nor|than|for|make it|want|prefer|book|only)\s+$")
# A time in one of these is not a wish: "it started at 9", "I have office till 5", "why did you say 11".
_NOT_A_WISH = re.compile(
    r"\b(?:since|called|started|starts|starting|began|happened|yesterday|last night|slept|woke|wake up|ate|fell|(?<!taken )(?<!take )(?<!took )(?<!have )(?<!on )leave|leaving|reach|train|bus|flight|"
    r"(?:my|a|have|having) (?:\w+ )?(?:office|meeting|class|school|lunch|shift|work)|you (?:\w+ ){0,3}(?:say|said|saying|told|repeat\w*|gave|booked|offered)|"
    r"(?:i|we) (?:already )?(?:booked|had)|i (?:already )?have (?:an?|my|one) (?:\w+ )?(?:appointment|booking|visit)|"
    r"my (?:\w+ )?(?:appointment|booking|visit|slot) (?:is|was|at|on)|booked (?:it|an?))\b")
# "I took my tablet at 12 AM", "my knee was hurting at 6": these times are history.
_HISTORY_AT = re.compile(r"\b(?:(?:took|taken|swallowed)(?: \w+){0,3} (?:" + DRUG + r"|dose|one|it|them)|hurt|hurts|hurting|paining|vomited|fainted|came) (?:at|around|about|by|after|before|till|until)\s*$")
_MIDNIGHT = re.compile(r"(?<!not )(?<!not at )\bmidnight\b")
_NOT_NOON = re.compile(r"\bmidnight\W+(?:and )?not (?:at )?12:00 pm|\bnot (?:at )?12:00 pm\W+(?:but |i mean )?(?:at )?midnight\b")
# "My back pain got worse at 12:30 AM", "from 1 AM to 3 AM my knee was hurting": what the body did, and when. In the part of a sentence that says so
# no time is a wish. Every time is written as #### while the parts are told apart.
_BODY = re.compile(
    r"\b(?:\w*pain\w*|\w*aches?|aching|hurt\w*|sore\w*|fever\w*|temperature|cold|cough\w*|vomit\w*|nausea\w*|dizz\w*|gidd\w*|faint\w*|breath\w*|swell\w*|swollen|bleed\w*|"
    r"burning|itch\w*|rash\w*|cramps?|numb\w*|weak\w*|migraine|injur\w*|accident|sick|unwell|sleep|asleep|awake|symptoms?|hospital|emergency|surgery|operat\w*|scan|severe|unbearable|worse|worst|bad|badly|" + DRUG + r")\b")
_WAS = re.compile(r"\b(?:got|gets|getting|became|become|becomes|turned|went|goes|developed|felt|feel|feels|noticed|was|were|had|took|taken|came|comes|increased|increases|began|begins|"
                  r"experienced|suffered|couldn't|could not|didn't|did not|worsened|kept|stayed|lasted|lasts|returned|spread|"
                  rf"(?:take|takes|taking|use|using)(?: \w+){{0,3}} {DRUG})\b|\b(?:hurts|aches|pains)(?: \w+){{0,3}} (?:at|around|about|from|after|between) #|"
                  r"\b(?:have|has|having|is|are)(?: \w+){0,5} (?:from|since) #")
_HAPPENED = re.compile(r"\b(?:started|starts|began|begins|happened|worsened|woke|vomited|fainted|collapsed|fell|threw up|saw me|(?:was|got) (?:admitted|operated|treated))\b")
_FITS = r"(?:is|are|will be|would be|should be|sounds|looks)(?: \w+)? (?:fine|okay|ok|good|great|better|best|possible|free|available|convenient|perfect)|works|(?:doesn't|don't|won't|will) work|work for|suits?"
_FOR_A_VISIT = re.compile(rf"\b(?:{_FITS}|come|visit|see (?:the|a|dr|doctor)|meet|appointments?|book\w*|slots?|free|available|availability|tomorrow|prefer|please|give|make it|instead|i (?:want|need|can)|"
                          r"(?:can|could|may|shall|should) (?:i|we|you)|i was (?:\w+ )?(?:hoping|thinking|planning|wondering)|(?:what|how) about)\b")
_AT = r"(?:(?:at|around|about|by|from|between|after|before|till|until) )?"
_NEW_PART = (rf"(?:and )?(?:(?:can|could|may|shall|should|will|would) (?:i|we|you)\b|i (?:want|need|can|will|would|prefer|am free)\b|i'(?:d|ll)\b|please\b|(?:day after )?tomorrow\b|"
             rf"(?:is|are) (?:there(?! (?:from|since) #)|it|{_AT}#)|{_AT}#+(?: (?:to|till|until|and|or) #+)? (?:{_FITS})\b)")
_PARTS = re.compile(rf"([.?!;,](?!\d)|\bbut\b|\bbecause\b|\bso\b(?= {_AT}#)|(?<=\s)(?={_NEW_PART})|(?<=# )(?=(?:my|the|his|her) (?:\w+ ){{0,2}}?{_BODY.pattern}))")
_ONLY_WHEN = re.compile(r"[ ,]*(?:(?:and|on|at|around|about|exactly|by|from|between|after|before|to|till|until|today|yesterday|last|this|night|early|morning|evening|maybe|like|almost|nearly|it was|\w+day|#+)(?:[ ,]+|$))+")
_AND_WHEN = re.compile(rf"\s*(?:and|then|again|also)(?: again| then)? {_AT}#+(?: (?:to|till|until|and) #+)?\s*")
_IT_WAS = re.compile(rf"\s*(?:and )?(?:it|that|this) (?:was|started|happened|came|lasted) (?:\w+ )?{_AT}#")
_NO = r"(?:neither|nor|not|no|don't|dont|doesn't|isn't|can't|cannot|won't|wouldn't|couldn't|never|without|except|instead of|other than|apart from)"
_YES_AGAIN = re.compile(r"\b(?:i (?:want|need|asked|said|prefer|would|told)|i'd|give|make it|book|instead|rather|but|only|is (?:fine|okay|ok|good))\b")
_NO_AFTER = re.compile(rf"^\W*(?:is |are |it's |its |also )?(?:{_NO}\b(?! (?:bad|a problem|an issue|problem|(?:at |on )?\d|{'|'.join(DAY_NAMES)}|tomorrow|today))|(?:(?:i am|i'm|we are) )?busy|(?:too|very|little|bit) (?:early|late)|difficult|impossible)")
_LATER = re.compile(r"\b(?:after|past|beyond|later than|from|not before|{no} (?:\w+ ){{0,3}}before|post)\s+$".format(no=_NO))
_EARLIER = re.compile(r"\b(?:before|until|till|by|earlier than|not after|{no} (?:\w+ ){{0,3}}after)\s+$".format(no=_NO))
_NOT_AFTER = re.compile(rf"\b(?:not|{_NO} (?:\w+ ){{0,3}})\s*after\s+$")
_CORRECTS = re.compile(r"\b(?:no|sorry|actually|i mean|rather|make it|not that|wait|instead)\b")
_CHANGE = re.compile(r"\b(?:mov\w*|chang\w*|shift\w*|reschedul\w*|postpone\w*|prepone\w*|push\w*)\b")
# "9 AM and 9:30, it's not work for me": the refusal comes after the comma.
_NONE_OF_THOSE = re.compile(rf"^\W*(?:(?:and|also|it|it's|its|they|they're|both|that|that's|those|these|is|are|will|also|times?|slots?)\W+)*{_NO}\s+(?:\w+\s+)?"
                            r"(?:work\w*|okay|ok|fine|good|possible|suit\w*|convenient|comfortable|free|available)\b")
# "After lunch", "only in the afternoon", "not in the morning". Lunch is taken as noon to 1 PM.
_PERIOD = re.compile(r"\b(?:(?P<side>after|post|before) lunch|(?P<part>morning|after ?noon|evening|night))s?\b")
_NOT_A_PERIOD = re.compile(r"\b(?:good|since|yesterday|last|every|when|whenever|get|gets|getting|started|pain\w*|\w*ache|fever|vomit\w*|cough\w*|from (?:the )?)\b")
_BUSY = re.compile(rf"\b(?:busy|occupied|{_NO} (?:\w+ ){{0,3}}?(?:come|available|free|possible|work))\b[^.?!,]*$")
# "Isn't the doctor available after 10?" asks for a time after 10. "I'm not available after 10" does not.
_DOCTOR_NOT_FREE = re.compile(rf"^(?!.*\b(?:i|i'm|we|we're|me)\b).*\b{_NO} (?:\w+ ){{0,3}}?(?:available|free|there|open|come|sit)(?: \w+)? (after|before)\s+$")
_JOINED = re.compile(r"\W*(?:and|or|to|till|until|also)?\W*")
# "Only 11:30? Is there any other time?" asks for more choices, and doesn't choose 11:30.
_MORE_CHOICES = re.compile(r"\b(?:alternat(?:e|ive)s?|(?:is|are) there (?:any|some|other|another)|do you have (?:any|some) other|any (?:other|more|another)|anything else|what else|other options?)\b")
# "Any alternative time?", "I'm looking for a new time": a time that was not offered yet.
ANOTHER_TIME = re.compile(r"\b(?:alternat(?:e|ive)s?|(?:any |some |an)?other (?:\w+ )?(?:times?|slots?|timings?|options?)|(?:different|new|more) (?:times?|slots?|timings?|options?))\b")
ANY_TIME = re.compile(r"\b(?:any ?time|any slot|whichever|whatever|you (?:choose|decide|pick)|first (?:one|slot|available)|earliest|soonest|no preference|"
                      r"up to you|(?:some |any |an)?other (?:times?|slots?|timings?)|(?:different|new) (?:times?|slots?|timings?)|alternat(?:e|ive)s?)\b")


_SPAN = re.compile(r"\b((?:1[0-2]|0?[1-9])(?::[0-5]\d)?\s*[ap]\.?\s?m\b\.?\s*(?:to|till|until|-)\s*(?:1[0-2]|0?[1-9])(?::[0-5]\d)?\s*[ap]\.?\s?m\b)")


@dataclass(frozen=True)
class Wish:
    times: tuple[int, ...] = ()  # Minutes after midnight. Any one of these suits the caller.
    refused_times: frozenset[int] = frozenset()
    after: int | None = None  # At this time or later.
    before: int | None = None
    days: frozenset[date] = frozenset()
    refused_days: frozenset[date] = frozenset()

    def accepts_time(self, minute: int) -> bool:
        return (minute not in self.refused_times and (not self.times or minute in self.times)
                and (self.after is None or minute >= self.after) and (self.before is None or minute <= self.before))

    def accepts_day(self, day: date) -> bool:
        return day not in self.refused_days and (not self.days or day in self.days)

    @property
    def names_time(self) -> bool:
        return bool(self.times) or self.after is not None or self.before is not None


def _plain(text: str) -> str:
    """Spoken times as digits: "half past eleven" and "eleven thirty" become 11:30."""
    text = " ".join(text.casefold().replace("’", "'").split())
    hour = lambda word: str(HOURS.get(word, word))  # noqa: E731
    clock = rf"({_HOUR_WORD}|1[0-2]|[1-9])"
    text = re.sub(rf"\bhalf (?:past )?{clock}\b", lambda m: f"{hour(m[1])}:30", text)
    text = re.sub(rf"\bquarter past {clock}\b", lambda m: f"{hour(m[1])}:15", text)
    text = re.sub(rf"\bquarter (?:to|before) {clock}\b", lambda m: f"{(int(hour(m[1])) - 2) % 12 + 1}:45", text)
    text = re.sub(rf"\b({_HOUR_WORD})[ -](o'?clock|fifteen|thirty|forty[ -]five)\b", lambda m: f"{HOURS[m[1]]}:{MINUTES[m[2]]:02d}", text)
    text = re.sub(rf"\b({_HOUR_WORD})(?=\s*(?:[ap]\.?\s?m\b|in the (?:morning|afternoon|evening)))", lambda m: str(HOURS[m[1]]), text)
    text = re.sub(rf"\b(at|by|around|about|after|before|till|until|say) ({_HOUR_WORD})\b", lambda m: f"{m[1]} {HOURS[m[2]]}", text)
    # "9 to 10 doesn't work": plain numbers are hours when the caller turns them down.
    text = re.sub(rf"\b{clock} (to|till|until) {clock}(?= (?:\w+ )?(?:is |are |it's |its )?(?:{_NO})\b)", lambda m: f"{hour(m[1])}:00 {m[2]} {hour(m[3])}:00", text)
    text = re.sub(rf"\b({_HOUR_WORD.removeprefix('one|')})(?= (?:to|till|until|and|or) \d{{1,2}}(?::\d\d| ?[ap]\.?m))", lambda m: f"{HOURS[m[1]]}:00", text)
    text = re.sub(r"\b(any(?:thing| ?time| ?day| slot)?) but\b", r"\1 except", text)
    text = re.sub(rf"\bday after(?! (?:tomorrow|that|the|my|your|{'|'.join(DAY_NAMES)}))\b", "day after tomorrow", text)
    return re.sub(r"\b(?:noon|midday)\b", "12:00 pm", text)


def _minutes(match: re.Match) -> int:
    hour, minute = int(match["hour"]) % 12, int(match["minute"] or match["spaced"] or 0)
    if match["half"]:
        # Nobody visits at 12:30 at night. They mean half past noon, unless they say midnight.
        late = match["half"] == "p" or hour == 0 and not _MIDNIGHT.search(match.string)
    elif match["part"]:
        late = match["part"] != "morning"
    else:  # A clinic is open from eight in the morning until seven in the evening.
        late = hour < 8
    return (hour + 12 * late) * 60 + minute


def _says_time(match: re.Match) -> bool:
    """Whether this number is a clock time, and not "3 days"."""
    if match["minute"] or match["spaced"] or match["half"] or match["clock"] or match["part"]:
        return True
    return bool(_BARE_CUE.search(match.string[:match.start()]) and not _UNIT.match(match.string[match.end():]))


def _without_history(plain: str) -> str:
    """The same text with the times of symptoms and medicines left blank. "At 2 AM my knee hurt. Can I come at 10 AM?" keeps only 10 AM."""
    if not (_BODY.search(plain) or _HAPPENED.search(plain)):
        return plain
    marked = _TIME.sub(lambda match: "#" * len(match[0]) if _says_time(match) else match[0], plain)
    if "#" not in marked:
        return plain
    parts = _PARTS.split(marked)  # Text and separator in turn. Joined, they are the whole text again.
    past = [bool((_HAPPENED.search(part) or _BODY.search(part) and _WAS.search(part)) and not _FOR_A_VISIT.search(part)) for part in parts]
    ill, kept, place = False, [], 0
    for index, part in enumerate(parts):
        end = place + len(part)
        history = False
        if index % 2 == 0 and "#" in part and not _FOR_A_VISIT.search(part):
            after = parts[index + 1:index + 3]  # "At 12:30 AM, my knee started hurting": the time comes first.
            history = (past[index] or index > 1 and past[index - 2] and parts[index - 1] in {"", ","} and bool(_AND_WHEN.fullmatch(part)) or ill and bool(_IT_WAS.match(part))
                       or len(after) == 2 and after[0] in {"", ","} and past[index + 2] and "#" not in after[1] and not re.search(r"\bsince\b", after[1])
                       and bool(_ONLY_WHEN.fullmatch(part)) and (after[0] == "" or not part.lstrip().startswith("#")))
        past[index] = past[index] or history
        ill = ill or bool(_BODY.search(part))
        kept.append(" " * len(part) if past[index] else plain[place:end])
        place = end
    return "".join(kept)


def about_visit(text: str) -> str:
    """What the caller said, without the times of symptoms and medicines. Only for reading times: their own words are kept elsewhere."""
    plain = _plain(text)
    wanted = _without_history(plain)
    return text if wanted == plain else wanted


def nights_for_visit(text: str) -> dict[int, str]:
    """Each "12:30 AM" that is about a visit, as the noon time that is meant: {750: "12:30"}."""
    plain, found, last = _without_history(_plain(text)), {}, 0
    for match in _TIME.finditer(plain):
        lead, last = plain[last:match.start()], match.end()
        if match["half"] == "a" and int(match["hour"]) == 12 and not _NOT_A_WISH.search(lead) and not _HISTORY_AT.search(lead):
            found[_minutes(match)] = match["hour"] + (f":{match['minute'] or match['spaced']}" if match["minute"] or match["spaced"] else "")
    return found


def read_days(text: str, today: date) -> list[tuple[int, int, date]]:
    """Every day a caller names, with its place in the text. A date that contradicts its weekday is left out."""
    found: list[tuple[int, int, date]] = []
    week = today + timedelta(days=7 - today.weekday())  # Monday of next week.
    for match in re.finditer(r"\b(day after tomorrow|today|tonight|tomorrow)\b", text):
        found.append((*match.span(), today + timedelta(days={"day after tomorrow": 2, "tomorrow": 1}.get(match[1], 0))))
    month = "|".join(MONTHS)
    exact = []
    for match in re.finditer(rf"\b(?:({month})\s+(\d{{1,2}})(?:st|nd|rd|th)?(?![\d:])|(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({month})|"
                             rf"(?:the )?(\d{{1,2}})(?:st|nd|rd|th))\b", text):
        number = int(match[2] or match[3] or match[5])
        name = match[1] or match[4]
        try:
            day = date(today.year, MONTHS.index(name) + 1 if name else today.month, number)
            if day < today:
                day = (day.replace(year=today.year + 1) if name else
                       date(today.year + today.month // 12, today.month % 12 + 1, number))
        except ValueError:
            continue
        exact.append((*match.span(), day))
    next_week = re.search(r"\bnext week\b", text)
    for match in re.finditer(rf"\b(next )?({'|'.join(DAY_NAMES)})s?\b", text):
        index = DAY_NAMES.index(match[2])
        if match[1] and today.weekday() < index:
            continue  # "Next Friday" on a Thursday can mean tomorrow or the week after.
        day = week + timedelta(days=index) if next_week else today + timedelta(days=(index - today.weekday()) % 7 or 7)
        if day == today + timedelta(days=7) and "today" in text:
            continue
        near = next((item for item in exact if abs(item[0] - match.end()) < 8 or abs(match.start() - item[1]) < 8), None)
        if near:
            if near[2].weekday() == index:
                continue
            exact.remove(near)
            if (near[2] - today).days < 60:
                continue  # "Friday 26 December" is not a Friday, so ask instead of guessing.
        found.append((*match.span(), day))
    return sorted(found + exact)


def _denied(clause: str, start: int, end: int) -> bool:
    lead = clause[:start]
    denial = list(re.finditer(rf"\b{_NO}\b", lead))
    if denial and not _YES_AGAIN.search(re.sub(r"^(?:\s*(?:i )?(?:want|need|like|prefer|book|to|the|say|said))+", " ", lead[denial[-1].end():])) \
            and not _TIME.search(lead[denial[-1].end():]):
        return True
    return bool(_NO_AFTER.search(clause[end:]))


def _read_period(plain: str) -> tuple[int | None, int | None, set[int]]:
    """The part of the day a caller wants, as (after, before, refused times)."""
    wanted: list[tuple[int | None, int | None]] = []
    refused: set[int] = set()
    for clause in re.split(r"[.?!,;]|\bbut\b|\bso\b|\bbecause\b", plain):
        for match in _PERIOD.finditer(clause):
            if _NOT_A_PERIOD.search(clause) or _NOT_A_WISH.search(clause[:match.start()]) or _TIME.search(clause):
                continue
            side, part = match["side"], (match["part"] or "").replace(" ", "")
            span = ((780, None) if side in {"after", "post"} else (None, 719) if side else
                    {"morning": (None, 719), "afternoon": (720, 1019)}.get(part, (1020, None)))
            if not side and _denied(clause, match.start(), match.end()):
                refused.update(range(span[0] or 0, (span[1] or 1439) + 1, 30))
            else:
                wanted.append(span)
    return (*(wanted[0] if len(set(wanted)) == 1 else (None, None)), refused)


def read_visit_time(text: str, today: date) -> tuple[frozenset[date], int | None]:
    """The day and time of a visit the caller already has: "today, 11:30 AM, I have an appointment". Unclear parts stay empty."""
    plain = _plain(text)
    named = [day for start, _, day in read_days(plain, today) if not re.search(r"\b(?:last|booked (?:it )?on)\s+$", plain[:start])]
    days = set(named)
    if today in days and re.search(r"\btoday\b", plain):
        days = {today}
    elif len(days) == 1 and today + timedelta(days=7) in days and not re.search(r"\d(?:st|nd|rd|th)|\bnext\b", plain):
        days.add(today)  # "Monday", said on a Monday, is this one or the next.
    elif len(days) > 1:
        days = set()
    times = {_minutes(match) for match in _TIME.finditer(plain)
             if match["minute"] or match["spaced"] or match["half"] or match["clock"] or match["part"]
             or re.match(r"\s*(?:or|and|to|till|until)\s+\d", plain[match.end():])
             or (_BARE_CUE.search(plain[:match.start()]) and not _UNIT.match(plain[match.end():]))}
    return frozenset(days), times.pop() if len(times) == 1 else None


def read_wish(text: str, today: date) -> Wish:
    """The times and days the caller asks for in one turn. Later words win over earlier ones."""
    plain = _without_history(_plain(text))
    times: list[int] = []
    refused: set[int] = {720, 750} if _NOT_NOON.search(plain) else set()  # They corrected it, so half past noon is wrong too.
    days: list[date] = []
    refused_days: set[date] = set()
    after = before = None
    if not re.search(r"\b(?:between|from) ", plain) and not _CHANGE.search(plain):  # "Any time slot, 3 PM to 6 PM?"
        plain = _SPAN.sub(r"between \1", plain, count=1)
    for match in re.finditer(r"\b(?:between|from) ", plain):
        pair = list(_TIME.finditer(plain, match.end()))[:2]
        if len(pair) == 2 and re.fullmatch(r"\s*(?:to|and|till|until|-)\s*", plain[pair[0].end():pair[1].start()]) and not (
                match[0] == "from " and _CHANGE.search(plain)):
            first, last_one = sorted((_minutes(pair[0]), _minutes(pair[1])))
            if _BUSY.search(plain[:match.start()]) or _NO_AFTER.search(plain[pair[1].end():]):
                refused.update(range(first, last_one + 1, 30))
            else:
                after, before = first, last_one
            plain = plain[:pair[0].start()] + " " * (pair[1].end() - pair[0].start()) + plain[pair[1].end():]
            break
    if _CHANGE.search(plain):  # "Move it from 9 to 9:30" asks only for 9:30.
        plain = re.sub(r"\bfrom [^,.?!]*? to ", " to ", plain)
    located = read_days(plain, today)
    position = spoken = 0
    for clause in re.split(r"([.?!,;](?!\d)|\bbut\b|\bso\b|\bbecause\b)", plain):
        begin, position = position, position + len(clause)
        for start, end, day in (item for item in located if begin <= item[0] < position):
            if _denied(clause, start - begin, end - begin):
                refused_days.add(day)
            elif not re.search(r"\b(?:since|yesterday|last)\b", clause) and not _NOT_A_WISH.search(clause[:start - begin]):
                if days and re.match(r"\s*(?:no|sorry|actually|i mean|rather)\b", clause):
                    days.clear()
                days.append(day)
        if times and not _TIME.search(clause) and _NONE_OF_THOSE.search(clause):
            refused.update(times)
            times = []
        last, last_refused, history = 0, None, False
        for match in _TIME.finditer(clause):
            lead = clause[last:match.start()]
            plain_number = not (match["minute"] or match["spaced"] or match["half"] or match["clock"] or match["part"])
            if plain_number and _UNIT.match(clause[match.end():]):
                continue
            if plain_number and not _BARE_CUE.search(
                    clause[:match.start()]) and not re.match(r"\s*(?:onwards?|(?:or|and) \d)", clause[match.end():]):
                continue
            minute = _minutes(match)
            history = bool(_NOT_A_WISH.search(lead) or _HISTORY_AT.search(lead) or history and lead.strip() and _JOINED.fullmatch(lead))
            if history:
                pass
            elif asks := _DOCTOR_NOT_FREE.search(clause[:match.start()]):
                after, before, times = (minute, None, []) if asks[1] == "after" else (None, minute, [])
            elif (_LATER.search(clause[:match.start()]) and not _NOT_AFTER.search(clause[:match.start()])) or re.match(r"\s*(?:onwards?|or later|and after)\b", clause[match.end():]):
                after, times = minute, []
            elif _EARLIER.search(clause[:match.start()]) and not clause[:match.start()].endswith(" by ") or re.match(r"\s*or (?:earlier|before)\b", clause[match.end():]):
                before, times = minute, []
            elif _denied(clause, match.start(), match.end()):
                refused.add(minute)
                last_refused = minute
                if times and last and _JOINED.fullmatch(lead):  # "9 and 9:30 don't work", "nine to ten doesn't work"
                    first = times.pop()
                    refused.update(range(first, minute, 30) if re.search(r"\b(?:to|till|until)\b", lead) else (first,))
            elif last and last_refused is not None and lead.strip() and _JOINED.fullmatch(lead) and not re.match(
                    r"\s*(?:is |are |will be |would be )?(?:fine|okay|ok|good|works?|better|possible)\b", clause[match.end():]):
                # "Neither 9:00 or 9:30", "I can't come at 9 or 9:30", "not 9 to 10"
                refused.update(range(last_refused, minute + 1, 30) if re.search(r"\b(?:to|till|until)\b", lead) else (minute,))
                last_refused = minute
                last = match.end()
                continue
            else:
                last_refused = None
                if times and _CORRECTS.search(plain[spoken:begin + match.start()]):
                    times = []
                times.append(minute)
                spoken = begin + match.end()
            last = match.end()
    if times and (more := _MORE_CHOICES.search(plain, spoken)) and not _TIME.search(plain, more.end()):
        times = []
    if times:
        after = before = None
    elif after is None and before is None:
        after, before, ruled_out = _read_period(plain)
        refused |= ruled_out
    kept = tuple(dict.fromkeys(time for time in times if time not in refused))
    return Wish(kept, frozenset(refused), after, before, frozenset(days) - refused_days, frozenset(refused_days))
