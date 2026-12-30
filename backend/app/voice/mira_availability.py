"""Check what Mira says about her calendar: "fully booked", "the latest time" and "only 9:00 AM".

An open time that Mira offers is checked elsewhere. These sentences offer nothing, so a wrong one used to pass:
"Tomorrow afternoon is fully booked" was said on 24 December 2026 while a doctor was free until 1:30 PM.
A sentence is called wrong only when an open slot proves it. When its day or doctor is unclear, it passes.
"""

import re
from collections.abc import Iterable
from datetime import date, datetime, timedelta

DAY_NAMES = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december")
TIME = re.compile(r"\b(1[0-2]|0?[1-9])(?::([0-5]\d))?\s*([ap])\.?\s?m\b", re.I)
BARE_TIME = re.compile(r"\b(1[0-2]|0?[1-9]):([0-5]\d)\b(?!\s*[ap]\.?\s?m\b)", re.I)
PERIODS = {"morning": (0, 720), "afternoon": (720, 1020), "evening": (1020, 1440), "night": (1020, 1440)}
THING = r"(?:slots?|times?|openings?|availability|appointments?|doctors?)"
ABSENT = re.compile(
    rf"\b(?:fully|completely|totally|all|already) (?:booked|taken|full)\b|\b(?:is|are|was|be) (?:\w+ )?(?:full|taken|unavailable|closed)\b"
    rf"|['’](?:s|re) (?:\w+ )?(?:full|taken|unavailable|closed)\b|\bno (?:\w+ ){{0,3}}?{THING}\b"
    r"|\bnothing (?:\w+ ){0,3}?(?:free|open|available|left|tomorrow|today|after|before|later|earlier|on|at|in)\b"
    rf"|(?:\bnot|n['’]t) (?:\w+ ){{0,4}}?(?:free|available|open|anything|{THING})\b", re.I)
LATEST = re.compile(r"\b(?:latest|last (?:available |open |free )?(?:time|slot|one|opening))\b", re.I)
EARLIEST = re.compile(r"\b(?:earliest|soonest|first (?:available|open|free))\b", re.I)
ONLY = re.compile(r"\bonly\b|\bexcept\b|\bapart from\b|\bother than\b", re.I)
# About the caller's own visit, or a question, and not about the calendar.
OTHERS = re.compile(r"\b(?:(?:an)?other|others|else|besides|more|alternat\w+)\b", re.I)  # Than the times already offered.
NOT_A_CLAIM = re.compile(r"\byour\b|\byou (?:do|have|are|had)(?:n[\'’]t)?\b|\byou['’]"
                         r"|^(?:is|are|do|does|did|can|could|shall|should|would|will|may|how|what|which|when)\b", re.I)
AFTER = re.compile(r"\b(?:after|past|beyond|later than|from)\s+(?=\d)", re.I)
BEFORE = re.compile(r"\b(?:before|earlier than|until|till)\s+(?=\d)", re.I)


def minutes(slot: dict) -> int:
    return int(slot["starts_at"][11:13]) * 60 + int(slot["starts_at"][14:16])


def spoken_times(text: str) -> list[int]:
    """Minutes after midnight for each clock time. A clinic time without AM or PM can only mean one of them."""
    text = BARE_TIME.sub(lambda match: f"{match[0]} {'AM' if 8 <= int(match[1]) <= 11 else 'PM'}", text)
    return [(int(hour) % 12 + (12 if half.lower() == "p" else 0)) * 60 + int(minute or 0) for hour, minute, half in TIME.findall(text)]


def spoken_dates(text: str, today: date) -> set[date] | None:
    """The days a text names, or None when one of them could mean more than one day."""
    text = text.casefold()
    if re.search(rf"\bnext (?:week|month|{'|'.join(DAY_NAMES)})\b", text):
        return None
    found = {today + timedelta(days=2)} if "day after tomorrow" in text else set()
    text = text.replace("day after tomorrow", " ")
    found |= {today + timedelta(days=ahead) for ahead, word in enumerate(("today", "tomorrow")) if re.search(rf"\b{word}\b", text)}
    month = "|".join(MONTHS)
    exact = re.findall(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?(?: of)? ({month})\b", text) + [
        (day, name) for name, day in re.findall(rf"\b({month}) (\d{{1,2}})(?!:|\d)", text)]
    for day, name in exact:
        try:
            value = date(today.year, MONTHS.index(name) + 1, int(day))
        except ValueError:
            return None
        found.add(value if value >= today else value.replace(year=today.year + 1))
    if not exact:  # "Friday 25 December" is one day.
        found |= {today + timedelta(days=(DAY_NAMES.index(name) - today.weekday()) % 7 or 7)  # Today is called "today".
                  for name in re.findall(rf"\b({'|'.join(DAY_NAMES)})\b", text)
                  if DAY_NAMES.index(name) != today.weekday() or today not in found}
    return found


def disproof(sentence: str, reply: str, caller: str, *, slots: Iterable[dict], doctors: list[dict], today: date,
             last_day: str, offered: list[dict] = (), only_doctor: str | None = None,
             known: Iterable[str] = ()) -> tuple[str, list[dict]] | None:
    """The kind of a wrong claim and the open slots that prove it wrong, or None.

    `slots` must hold every open time from today to `last_day`.
    """
    slots = sorted(slots, key=lambda slot: slot["starts_at"])

    def named(text: str) -> set[str]:
        said = set(re.findall(r"[a-z]+", text.casefold()))
        surnames = [set(re.findall(r"[a-z]+", row["name"].casefold())) - {"dr"} for row in doctors]
        if not re.search(r"\b(?:dr|doctor)\b", text, re.I):
            return set()
        return {row["id"] for row, name in zip(doctors, surnames, strict=True) if name & said}

    def department(text: str) -> set[str]:
        return {row["id"] for row in doctors if row.get("department") and row["department"].casefold() in text.casefold()}

    def colleagues(ids: set[str]) -> set[str]:
        departments = {row.get("department") for row in doctors if row["id"] in ids}
        return {row["id"] for row in doctors if row.get("department") in departments}

    context = named(reply) or {slot["doctor_id"] for slot in offered}

    def who(text: str) -> set[str] | None:
        """The doctors a sentence is about, nobody when "she" could be anyone, or None when no department was mentioned."""
        if only_doctor:
            return {only_doctor}
        if found := named(text):
            return found
        if re.search(r"\b(?:he|she|they)\b", text, re.I):
            return context if len(context) == 1 else set()
        if len(found := named(sentence.partition(text)[0])) == 1:  # "With Dr Kulkarni on Monday, the latest is 11:00" is about one doctor.
            return found
        return named(caller) or department(text) or department(caller) or colleagues(context) or None

    def when(text: str) -> set[str] | None:
        for source in (text, sentence, reply, caller):
            days = spoken_dates(source, today)
            if days is None or len(days) > 1 and source is not text:
                return None
            if days:
                return {day.isoformat() for day in days} if max(days).isoformat() <= last_day else None
        days = {slot["starts_at"][:10] for slot in offered}
        return days if len(days) == 1 else None

    def hours(text: str) -> tuple[int, int] | None:
        found = {word for word in PERIODS if re.search(rf"\b{word}s?\b", text, re.I)}
        if len(found) > 1:
            return None
        return PERIODS[found.pop()] if found else (0, 1440)

    for clause in re.split(r",\s+|;\s*|\s+but\s+|\s+so\s+|\s+because\s+", sentence):
        clause = clause.strip(" .?!")
        if not clause or NOT_A_CLAIM.search(clause):
            continue
        latest, earliest = LATEST.search(clause), EARLIEST.search(clause)
        absent, only = ABSENT.search(clause), ONLY.search(clause)
        times = spoken_times(clause)
        if not (absent or (times and (latest or earliest or only))) or re.search(r"\bbetween\b", clause, re.I):
            continue
        # "The latest tomorrow is 11:30 with Dr Dev" compares every doctor. "Dr Dev's latest is 11:30" compares one.
        subject = re.split(r"\s(?:is|are|would be)\s|['’]s\s+(?=\d|dr\b)", clause, maxsplit=1, flags=re.I)[0]
        ids = who(subject if latest or earliest else clause)
        days = when(clause)
        span = hours(clause)
        if span == (0, 1440) and not times:  # "Tomorrow afternoon, everything is taken."
            span = hours(sentence)
        if ids == set() or not days or not span:
            continue
        scope = [slot for slot in slots if (ids is None or slot["doctor_id"] in ids) and slot["starts_at"][:10] in days
                 and span[0] <= minutes(slot) < span[1]]
        if latest and times and not absent:
            kind, wrong = "latest", [slot for slot in scope if minutes(slot) > max(times)]
        elif earliest and times and not absent:
            kind, wrong = "earliest", [slot for slot in scope if minutes(slot) < min(times)]
        elif only:
            if not absent and not re.search(r"\b(?:free|open|available|left|has|have|slots?|times?)\b", clause, re.I):
                continue
            kind, wrong = "absent", [slot for slot in scope if minutes(slot) not in times]
        elif times and AFTER.search(clause):
            kind, wrong = "absent", [slot for slot in scope if minutes(slot) > max(times)]
        elif times and BEFORE.search(clause):
            kind, wrong = "absent", [slot for slot in scope if minutes(slot) < min(times)]
        else:
            kind, wrong = "absent", [slot for slot in scope if not times or minutes(slot) in times]
        if OTHERS.search(clause) and not re.search(r"\bother than\b", clause, re.I):
            wrong = [slot for slot in wrong if slot["id"] not in known]  # "The only other time is 12:30" after 10:30 and 12:00.
        if wrong:
            return kind if ids else "unclear", wrong
    return None


def best_slot(kind: str, wrong: list[dict], caller: str) -> tuple[dict, int | None]:
    """The open slot that answers the caller, and the time they asked for if they named one."""
    asked = spoken_times(caller)
    if asked:
        return min(wrong, key=lambda slot: (abs(minutes(slot) - asked[-1]), slot["starts_at"])), asked[-1]
    return (wrong[-1] if kind == "latest" else wrong[0]), None
