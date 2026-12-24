"""Local parsing for follow-ups to a public appointment search."""

import re
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Literal

from app.services.mira_gemini import calendar_dates, clean_reply, preferred_time

WEEKDAYS = "monday tuesday wednesday thursday friday saturday sunday".split()
HOURS = "twelve one two three four five six seven eight nine ten eleven".split()
PERIOD = re.compile(r"\b(morning|afternoon|evening)\b")
DAY = re.compile(r"\b(?:(this coming|this|coming|next) )?(" + "|".join(WEEKDAYS) + r")\b")
RELATIVE = re.compile(r"\b(day after tomorrow|tomorrow|today)\b")
WEEK = re.compile(r"\b(next|following) week\b")
TIME = re.compile(r"\b(?:(after) )?(\d{1,2} \d{2}(?: [ap] m| [ap]m)?|"
                  r"(?:\d{1,2}|" + "|".join(HOURS) + r")(?: thirty)?(?: [ap] m| [ap]m))\b")
AFTER_HOUR = re.compile(r"\bafter (\d{1,2}|" + "|".join(HOURS) + r")\b")
CONNECTIVES = frozenset(
    "a ah uh um erm please on at in for the this that actually no i meant mean make it would suit me "
    "any time is fine works instead look check available slots appointment appointments different another dr doctor or "
    "could can you if has does have with list show get about times open availability".split()
)


@dataclass(frozen=True)
class SearchUpdate:
    day: str | None = None
    last_day: str | None = None
    local_time: str | None = None
    period: Literal["morning", "afternoon", "evening"] | None = None
    after: bool = False
    hour: int | None = None
    doctor_id: str | None = None
    specialty: str | None = None
    alternatives: tuple[str, ...] = ()


def parse_search_update(text: str, anchor: date, prior_day: str | None, directory: list[dict]) -> SearchUpdate | None:
    """Consume recognized fields and conversational glue, leaving unrelated turns alone."""
    absolute = list(calendar_dates(text))
    remaining = text
    for (start, end), _ in sorted(absolute, reverse=True):
        remaining = remaining[:start] + " " + remaining[end:]
    words = clean_reply(remaining)
    if re.search(r"\b(?:not|never|unless|but)\b", words) or (
        re.search(r"\bno\b", words) and not re.search(r"\b(?:meant|actually|instead)\b", words)
    ):
        return None
    days = [value for _, value in absolute]
    last_day = None
    alternatives: tuple[str, ...] = ()

    relative = list(RELATIVE.finditer(words))
    days.extend(anchor + timedelta(days={"today": 0, "tomorrow": 1, "day after tomorrow": 2}[m[0]])
                for m in relative)
    words = RELATIVE.sub(" ", words)
    for match in DAY.finditer(words):
        offset = (WEEKDAYS.index(match[2]) - anchor.weekday()) % 7
        candidate = anchor + timedelta(days=offset)
        if match[1] == "next" or (match[1] in {"coming", "this coming"} and offset == 0):
            later = candidate + timedelta(days=7)
            alternatives = (candidate.isoformat(), later.isoformat())
        else:
            days.append(candidate)
    words = DAY.sub(" ", words)
    if match := WEEK.search(words):
        base = date.fromisoformat(prior_day) if match[1] == "following" and prior_day else anchor
        first = base + timedelta(days=7 - base.weekday())
        days.append(first)
        last_day = (first + timedelta(days=6)).isoformat()
        words = WEEK.sub(" ", words)
    if len(set(days)) > 1:
        alternatives = tuple(day.isoformat() for day in sorted(set(days))[:3])
    day = days[0].isoformat() if len(days) == 1 and not alternatives else None

    periods = set(PERIOD.findall(words))
    if len(periods) > 1:
        return None
    period = next(iter(periods), None)
    words = PERIOD.sub(" ", words)
    local_time, hour, after = None, None, False
    if match := TIME.search(words):
        time_words = re.sub(r"\b([ap]) m\b", r"\1m", match[2])
        raw = re.sub(r"^(\d{1,2}) (\d{2})", r"\1:\2", time_words)
        local_time = preferred_time(raw, time_words)
        if local_time is None:
            return None
        after = bool(match[1])
        words = TIME.sub(" ", words, count=1)
    elif match := AFTER_HOUR.search(words):
        hour = int(match[1]) if match[1].isdigit() else HOURS.index(match[1]) or 12
        if not 1 <= hour <= 12:
            return None
        after = True
        words = AFTER_HOUR.sub(" ", words, count=1)

    doctor_id = None
    for doctor in directory:
        name = clean_reply(doctor["name"]).removeprefix("dr ")
        pattern = r"\b" + re.escape(name) + r"\b"
        if re.search(pattern, words):
            if doctor_id:
                return None
            doctor_id = doctor["id"]
            words = re.sub(pattern, " ", words)
    specialty = None
    specialties = {clean_reply(value) for row in directory
                   for value in (row["department"], row.get("specialization")) if value}
    for department in sorted(specialties, key=len, reverse=True):
        aliases = [department]
        if department.endswith("ology"):
            aliases.append(department[:-1] + "ist")
        pattern = r"\b(?:" + "|".join(map(re.escape, aliases)) + r")\b"
        if re.search(pattern, words):
            if specialty:
                return None
            specialty = department
            words = re.sub(pattern, " ", words)
    if set(words.split()) - CONNECTIVES or not any((day, alternatives, period, local_time, hour, doctor_id, specialty)):
        return None
    return SearchUpdate(day, last_day, local_time, period, after, hour, doctor_id, specialty, alternatives)
