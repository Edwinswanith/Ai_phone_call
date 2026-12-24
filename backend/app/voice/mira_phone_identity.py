"""Demand-driven identity and appointment readbacks for the phone channel."""

import re
from dataclasses import replace
from datetime import datetime, timedelta
from time import monotonic
from typing import Literal
from unicodedata import normalize

from google.genai import types
from pydantic import Field

from app.services.mira_appointments import MiraError
from app.services.mira_conversation import CONFIRMATION, EMERGENCY, QUALIFICATION, RECEPTION, PrepareBooking, ProposalRef, ToolContract, ToolInput
from app.services.mira_dataset import KOLKATA
from app.services.mira_gemini import (
    CONNECTION, GEMINI_CONFIG, MODEL_TOOLS, NEGATION, REPEAT, MiraGemini, MiraTurn, clean_reply, confirms,
    preferred_date, private_digits, slot_time,
    withdraws_proposal,
)
from app.services.mira_mongodb import Document, phone_name_key
from app.services.mira_phone_store import MiraPhoneRepository
from app.services.mira_safety import EMERGENCY_CHECK, HAPPENING_NOW, POSSIBLE_EMERGENCY, REPLACEMENT, unsupported
from app.services.mira_transfer_settings import INDIAN_PHONE
from app.voice.mira_hearing import likely_doctors
from app.voice.mira_recording import NOTICE, STOPPED
from app.voice.mira_voice import YES_WORDS

GREETING = "Hello, you've reached hospital reception. This is Mira. How can I help?"
RECORDED_GREETING = GREETING.replace("How can", f"{NOTICE} How can")
EMERGENCY_GUIDANCE = (
    "If this may be a medical emergency, please call 1 1 2 now or go to the nearest emergency department."
)
DIGITS = dict(zip("zero one two three four five six seven eight nine".split(), "0123456789")) | {"oh": "0"}
SPOKEN_DIGITS = {digit: word for word, digit in DIGITS.items() if word != "oh"}
LEAD_IN = r"(?:(?:so|and|well|yes|yeah|yep|ok|okay|hi|hello|hey|actually|sir|madam|mira|uh|um|no|sorry)[\s,.]+)*"
NAME_PREFIX = r"(?:my (?:full )?name is|my name's|this is|i am|i'm)"
INTRODUCTION = re.compile(
    rf"(?:^|(?<=[,.!;?])\s*){LEAD_IN}{NAME_PREFIX}\s+([^,.!?;]+?)"
    r"(?=\s+(?:(?:and\s+)?(?:i\s+(?:need|want|would|have)|i['’]d\s+like)|and\s+(?:please|can|could))\b|[,.!?;]|$)",
    re.I,
)
CONTACT_PREFIX = r"(?:my (?:phone|callback|mobile) number is|it is)"
CONTACT = re.compile(r"\bmy (?:phone|callback|mobile) number is\s+([^,!?;]+)", re.I)
NOT_NAME = re.compile(
    r"\b(?:yes|no|okay|maybe|wait|stop|appointment|book|please|cancel|reschedule|help|want|need|would|sure|right)\b",
    re.I,
)
# "I'm looking for a doctor" and "this is about my visit" are not introductions.
NOT_A_PERSON = re.compile(
    r"\b(?:calling|looking|trying|hoping|wondering|having|feeling|asking|from|for|about|regarding|to|the|what|who|how|why|"
    r"different|another|other|time|slot|doctor|morning|afternoon|evening|tomorrow|today|later|earlier|actually|fever|pain|"
    r"you|your|my|it|is|not|just|still|here|interested|unable|sick|unwell|fine|good|urgent|know|mean|sorry|hello|thanks?)\b",
    re.I,
)
OTHER_PATIENT = re.compile(
    r"\b(?:someone else|another (?:patient|person)|(?:my|our) (?:\w+ )?(?:wife|husband|mother|father|mom|mum|dad|son|daughter|"
    r"partner|friend|colleague|coworker|co-worker|neighbou?r|boss|employee|cousin|child|kid|baby|brother|sister|parents?|grand\w+|uncle|aunt))\b"
)
HOLD = re.compile(r"(?:(?:okay|please|sorry|no|oh|uh|um) )*(?:wait|hold on|hang on|(?:just )?(?:a|one) (?:second|minute|moment|sec))"
                  r"(?: (?:a|one) (?:second|minute|moment|sec))?(?: please)?")
LISTENING = re.compile(r"(?:(?:okay|ok|yeah|yes|right|hmm|mm|mhm|uh huh|i see|got it|all right|alright|sure)\s*)+")
# Words that carry no new request on their own: "no wait", "actually", "sorry, not that".
FILLER = frozenset("no nope not wait stop actually sorry hold on one moment second hmm um uh oh ah okay ok yes yeah yep sure please "
                   "never mind it that this the a an i i'm i'd mean do don't cancel drop forget leave withdraw book booking confirm go "
                   "ahead proceed request proposal need to want so well and but just hello mira thanks thank you".split())
NEW_REQUEST = re.compile(r"\b(?:different|another|other|change|instead|actually|earlier|later|doctor|time|slot|fever|pain|"
                         r"today|tomorrow|morning|afternoon|evening|what|which|when|how|monday|tuesday|wednesday|thursday|"
                         r"friday|saturday|sunday)\b")
CORRECTED_TOOLS = {"find_appointments", "get_available_slots", "search_doctors", "get_doctor_details", "ask_clarification"}
GREETING_WORDS = re.compile(r"\b(?:yes|hi|hello|hey|mira|good (?:morning|afternoon|evening)|speaking|here)\b", re.I)
PRIVATE_TOOLS = {"get_patient_appointments", "get_appointment_history", "prepare_rescheduling",
                 "prepare_cancellation", "prepare_existing_confirmation"}
PRIVATE_LOOKUPS = {"get_patient_appointments", "get_appointment_history", "get_phone_profile",
                   "start_rescheduling", "start_cancellation"}
PERSONAL_VISITS = re.compile(
    r"\b(?:my (?:[a-z]+ ){0,2}(?:appointments?|bookings?|visits?|schedule|history)|"
    r"(?:appointment|booking|visit) (?:for me|i (?:have|booked)|history|status)|"
    r"do i have\b.*\b(?:appointments?|bookings?|visits?)|"
    r"(?:appointments?|bookings?|visits?) (?:do|did) i have|"
    r"(?:am i|when am i|what time am i) (?:booked|scheduled))\b"
)
PERSONAL_PROFILE = re.compile(
    r"\b(?:my (?:patient |contact |personal )?(?:records?|details|profile|information)|"
    r"(?:phone|mobile|callback) number (?:do you have|on file|is (?:saved|listed))|"
    r"(?:my name|my number) (?:on file|in (?:your|the) system))\b"
)
CLINICAL_RECORDS = re.compile(r"\b(?:medical records?|lab (?:reports?|results?)|test results?|prescriptions?)\b")
UNSUPPORTED_PROFILE = re.compile(r"\bmy (?:email(?: address)?|home address|date of birth|billing records?|payment history)\b")
THIRD_PARTY = re.compile(
    r"\b(?:someone else|another patient|my (?:wife|husband|mother|father|son|daughter|partner|friend))\b"
)
CANCEL_REQUEST = re.compile(r"^(?:and\s+)?(?:(?:please|can you|could you|i (?:want|need|would like) to)\s+)*cancel\b")
HISTORY_REQUEST = re.compile(r"\b(?:history|past|previous|last visit|last appointment|earlier visits|changes)\b")
PAST_CHANGE_QUESTION = re.compile(r"^(?:was|were|did|has|have|had|is)\b")
DATE_SCOPE = re.compile(
    r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|next week|last week|next month|last month|"
    r"january|february|march|april|may|june|july|august|september|october|november|december)\b"
)
READ_LOOKUPS = {"get_phone_profile", "get_patient_appointments", "get_appointment_history"}
EVENT_WORDING = {"book": "booked", "reschedule": "rescheduled", "cancel": "cancelled", "confirm_existing": "confirmed"}
RESCHEDULE = re.compile(r"\b(?:reschedul\w*|(?:move|change|shift|postpone)\s+(?:(?:my|the|an)\s+)?(?:appointment|visit))\b")
NEW_BOOKING = re.compile(r"\b(?:book|schedule|make)\s+(?:(?:me|a|another|one)\s+)*(?:new|fresh|another)\b")
NO_MATCH = ("I couldn't match that name and this number to a patient record. "
            "Could you say the full name used when booking, or tell me if you'd like to book a new appointment?")
IDENTITY_QUESTION = re.compile(
    r"\b(?:are you (?:an? )?(?:real person|human|ai|bot|robot|automated|receptionist)|"
    r"is this (?:an? )?(?:ai|bot|automated)|am i (?:speaking|talking) (?:to|with) (?:a )?(?:human|person|robot|ai)|"
    r"who (?:are you|am i (?:speaking|talking) (?:to|with)))\b"
)
CALLBACK_REQUEST = re.compile(
    r"\b(?:call me back|(?:request|arrange|need|want) (?:a )?callback|have (?:reception|someone) (?:call|ring) me)\b"
)
SERVICES_QUESTION = re.compile(r"\b(?:what (?:departments|specialties) (?:do you have|are available)|list (?:your |the )?departments)\b")
CAPABILITIES_QUESTION = re.compile(r"\bwhat (?:can (?:you do|you help (?:me )?with)|do you (?:do|help with))\b")
UNAVAILABLE_POLICY = re.compile(
    r"\b(?:walk ins?|accepted insurance|insurance (?:coverage|(?:do )?you accept)|refund policy|parking|hospital address)\b"
)
ACKNOWLEDGMENT = re.compile(
    r"(?:okay|of course|certainly|all right|I see|I can (?:help with that|check that)|"
    r"let['’]s (?:check|find a time)|thanks for (?:clarifying|letting me know))[.!]?", re.I,
)
ACKNOWLEDGED_TOOLS = {"search_doctors", "get_doctor_details", "get_available_slots"}
# "I need treatment for my knee" is a booking. Only a request for medical advice goes to a person.
MEDICAL_ADVICE = re.compile(
    r"\b(?:prescrib\w*|dosage|what (?:medicine|tablets?|medication)|which (?:medicine|tablets?|medication)|"
    r"(?:what|which) .*\bshould i take|diagnose me)\b"
)


class FindAppointments(ToolInput):
    department_id: Literal["cardiology", "dermatology", "ent", "general-medicine", "neurology", "ophthalmology",
                           "orthopaedics", "paediatrics"]
    caller_is_unwell: bool = False
    different_doctor: bool = False
    date: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    period: Literal["morning", "afternoon", "evening"] | None = None


class Reply(ToolInput):
    text: str = Field(min_length=1, max_length=400)
    offered_slot_ids: list[str] = Field(default_factory=list, max_length=3)


class PreparePhoneBooking(PrepareBooking):
    patient_name: str | None = Field(default=None, max_length=100)
    booking_for: Literal["caller", "someone_else"] | None = None


PHONE_TOOLS = {**MODEL_TOOLS, "find_appointments": ToolContract(
    FindAppointments, "public", "Open slots in one department on dates after the live schedule ends. For any date "
    "inside the live schedule, call reply and offer the times you can already see."), "prepare_booking": ToolContract(
    PreparePhoneBooking, "verified", "Read the chosen slot back for a spoken yes. Set patient_name only to a name the "
    "caller said for this booking, and booking_for to who will see the doctor."), "reply": ToolContract(
    Reply, "public", "Say this to the caller. List the slot IDs of every open time you offer, in the order you say them.")}
PHONE_CONFIG = GEMINI_CONFIG.model_copy(update={
    "system_instruction": GEMINI_CONFIG.system_instruction.replace("the fictional Mira Demo Hospital", "this hospital") + (
        "\nHow you talk: You are Mira, at the front desk of the hospital, on the phone. For almost every turn call reply and "
        "write the words yourself, as a kind, attentive receptionist would say them. Answer what the caller actually said "
        "first, then move one step forward. One or two short sentences, simple Indian English, no lists, no "
        "symbols. Use contractions (I'm, we've, that's). Do not begin with 'We have' or end every turn with 'Would one of "
        "those work for you?'. Good examples: 'Oh, a week is long for knee pain. Dr Meera Kulkarni can see you tomorrow at "
        "9 AM or 9:30 AM, which is easier?' 'Sure, after eleven there's 11:30 AM with her.' "
        "Answer side questions fully and directly. Afterwards do not read the same offer out again: they heard it. Either stop "
        "there, or add a few words like 'so, 11:30 with Dr Krishnan?'. If they ask you to choose, choose one and say so. "
        "If they also want an appointment for another person, finish the first one, then offer to book the other in this same call. "
        "Ask who the patient is if it is not clear. "
        "If they ask for the afternoon, offer only times from 12 PM. If two times are open and they say 'book that', ask which one. "
        "Do not praise or rank doctors. If the caller is hard of hearing, speak in one very short sentence. Never reuse a sentence you already said in this call: if you must ask again, ask it differently and "
        "acknowledge why. Vary your openings and do not start every reply with sorry, okay or I understand. Show concern once "
        "when someone is ill. Offer one or two times, never more than three, and write times in digits with AM or PM, like 9:30 AM. Say "
        "tomorrow or the weekday instead of the full date when it is clear. If a sentence seems misheard, say what you think "
        "they meant and check it. If the caller hesitates, reassure them briefly and wait. When they ask what doctors you "
        "have, tell them a few departments and ask what the problem is. If they ask which doctor to choose, suggest one from "
        "the right department and offer a time. If they want another doctor and there is none in that department, say so "
        "honestly and suggest general medicine or another day. "
        "\nFacts: Say only facts from the live schedule below, tool results or the caller. You do not know fees, insurance, "
        "the address, or anything else about the hospital; say so simply and carry on helping. Never give medical advice or "
        "name a medicine. Never say an appointment is booked, moved or cancelled, and never promise a transfer, callback or message; "
        "the application does those. If asked, you are an automated assistant. "
        "When the caller has chosen a time, call prepare_booking at once instead of reply. "
        "\nRole and delivery: Help the caller book or manage an appointment. Use warm, plain English "
        "and ask one short question at a time. Retain the caller's goal when they give a name or correct a detail. "
        "Continue from the latest correction or preference. Resolve references using prior verified results, "
        "including the appointment, doctor and dates already supplied. Do not ask for a detail you still have. "
        "Do not introduce yourself again. "
        "\nChoosing a doctor: Callers rarely know a doctor's name. When they describe a problem, choose the closest "
        "department yourself and offer its open times. Use general-medicine for fever, cold, weakness, stomach "
        "problems, or anything unclear, and paediatrics for a child. This is scheduling, not a diagnosis. Never ask "
        "which doctor or specialty after the caller described a problem. "
        "\nUnderstanding what they meant: You read a telephone transcript of Indian English speakers. Accents, mother tongue and "
        "line noise make recognition write similar-sounding wrong words, so read for meaning, not for exact words. When a word does "
        "not fit, think which word that sounds like it would fit: a doctor or department you just named, a symptom, a day, a time or a "
        "number. For example, after you offered Dr Dev Malhotra and Dr Nisha Krishnan, 'go with any suggestion' most likely means "
        "'go with Nisha Krishnan'; 'I have a favour' means fever, 'lose motion' means loose motion, 'my niece is paying' means knee "
        "is paining, 'skin rush' means rash. Ignore repeated words, fillers and grammar. "
        "If one meaning clearly fits best, act on it and say the understood word in your reply, so they can correct you. If two "
        "meanings fit about equally, or a doctor, day, time or name is unclear and decides what is booked, ask one short question "
        "that offers both, like 'Did you say Dr Nisha, or shall I choose for you?'. Never guess a person's name, and never "
        "invent a symptom that does not fit what was heard. If it may be an emergency, such as chest pain with trouble breathing, "
        "heavy bleeding or someone not waking up, even with misheard words, call transfer_to_receptionist with reason emergency. "
        "\nInterruptions and corrections: The caller's latest words always win. When they correct or change something, "
        "replace the old detail and continue the booking from there. Do not restart or repeat an outdated question. "
        "\nExisting appointments: Use these tools only when the caller asks about an existing visit, never because they gave a name. Look up the caller's appointments before planning an existing change. "
        "Use only the verified appointment choices the application supplies. If several match, clarify which visit. "
        "If one matches, keep it in context while asking for the preferred replacement time. "
        "Choose the appointment or history lookup for questions about stored visits, times, or status. "
        "Use public schedule tools for open slots and working hours. A public opening does not imply a booking. "
        "If a requested record or field is unavailable, say so. For details beyond appointments and contact details, "
        "explain that phone access is limited; never guess or request sensitive fields. "
        "If lookup fails, let the application offer a name retry or a separate new booking. Never infer the caller is new "
        "from an unmatched lookup and never convert a change into a new booking without their request. "
        "\nBooking and safeguards: Prepare only a slot the caller chose. "
        "The server collects contact details, verifies access, and handles spoken confirmation. "
        "Never request a verification code, date of birth, or redundant confirmation."
    ),
    "tools": [types.Tool(function_declarations=[
        tool for tool in GEMINI_CONFIG.tools[0].function_declarations
        if tool.name not in {"initiate_patient_verification", "get_verification_status", "ask_clarification", "search_doctors",
                             "get_doctor_details", "prepare_booking"}
    ] + [types.FunctionDeclaration(
        name="find_appointments", description=PHONE_TOOLS["find_appointments"].result,
        parameters_json_schema=FindAppointments.model_json_schema(),
    ), types.FunctionDeclaration(
        name="prepare_booking", description=PHONE_TOOLS["prepare_booking"].result,
        parameters_json_schema=PreparePhoneBooking.model_json_schema(),
    ), types.FunctionDeclaration(
        name="reply", description=PHONE_TOOLS["reply"].result,
        parameters_json_schema=Reply.model_json_schema(),
    )])],
    # Every reply is spoken from a tool result, and the caller is waiting for it.
    "tool_config": types.ToolConfig(function_calling_config=types.FunctionCallingConfig(mode="ANY")),
    "thinking_config": types.ThinkingConfig(thinking_level="MINIMAL"),
})


SCHEDULE_DAYS = 5  # Open times the model can see. Later dates use the schedule tools.
CLOCK = re.compile(r"\b(1[0-2]|0?[1-9])(?::([0-5]\d))?\s*([ap])\.?\s?m\b", re.I)
BARE_CLOCK = re.compile(r"\b(1[0-2]|0?[1-9]):([0-5]\d)\b(?!\s*[ap]\.?\s?m\b)", re.I)
LOOSE_CLOCK = re.compile(r"\b(?:\d{1,2} o'?clock|(?:one|two|three|four|five|six|seven|eight|nine|ten|"
                         r"eleven|twelve)(?: thirty| fifteen)? ?(?:[ap]\.?m\b|o'?clock))", re.I)
UNAVAILABLE = re.compile(r"\b(?:not|no|taken|full|unavailable|busy|gone|closed?|closes)\b|n['’]t\b", re.I)
# Things only the application may say, or that nobody may say on this line.
FORBIDDEN = re.compile(
    r"\b(?:appointment|visit|booking|you(?:['’]re| are)|i(?:['’]ve| have)|it(?:['’]s| is| has been))\b[^.?!]*"
    r"\b(?:booked|confirmed|cancell?ed|rescheduled|moved)\b|"
    r"\b(?:mg|paracetamol|ibuprofen|dolo|crocin|aspirin|antibiotics?|dosage)\b|₹|\brupees\b|\brs\.?\s*\d|"
    r"\b(?:transfer|connect) you\b|\bcall you back\b|\bsend you\b", re.I)
GOODBYE = re.compile(r"\b(?:bye|goodbye|good night|that's all|that is all|nothing else)\b")
BOOKING_WISH = re.compile(r"\b(?:book\w*|appointments?|doctors?|visit|check ?up|consult\w*)\b")
DOCTOR_NAME = re.compile(r"\b(?:[Dd]r\.?|[Dd]octor)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)")
DANGLING = re.compile(r"\b(?:one|ones|those|these|that|them|it|either)\b", re.I)
NAME_QUESTION = re.compile(r"\b(?:do you know|what is|what's|how do you know|tell me) my name\b")
MOVE_IT = re.compile(r"\b(?:shift|move|change|postpone|push) (?:it|that|this)\b")
CHANGE_WISH = re.compile(r"\b(?:shift|move|change|reschedul\w*|postpone|another (?:day|time)|instead|cancel)\b")
WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


def clock_time(value: str) -> str:
    """"09:00" as a person says it: "9:00 AM"."""
    hour, minute = map(int, value.split(":")[:2])
    return f"{hour % 12 or 12}:{minute:02d} {'PM' if hour >= 12 else 'AM'}"


def either(items: list[str]) -> str:
    return " or ".join(filter(None, [", ".join(items[:-1]), items[-1]]))


def spoken_days(weekdays: list[int]) -> str:
    if len(weekdays) > 2 and weekdays == list(range(weekdays[0], weekdays[-1] + 1)):
        return f"{WEEKDAYS[weekdays[0]]} to {WEEKDAYS[weekdays[-1]]}"
    return " and ".join(filter(None, [", ".join(WEEKDAYS[day] for day in weekdays[:-1]), WEEKDAYS[weekdays[-1]]]))


def speaking_order(slots: list[dict]) -> list[dict]:
    """Keep one doctor's times on a day together, so "the second one" means the second one spoken."""
    first: dict[tuple[str, str], str] = {}
    for slot in sorted(slots, key=lambda slot: slot["starts_at"]):
        first.setdefault((slot["starts_at"][:10], slot["doctor_id"]), slot["starts_at"])
    return sorted(slots, key=lambda slot: (first[slot["starts_at"][:10], slot["doctor_id"]], slot["doctor_id"], slot["starts_at"]))


def spoken_slots(slots: list[dict], now: float, *, doctors: bool) -> str:
    """Slots in speaking order, saying each day and each doctor only once."""
    today = datetime.fromtimestamp(now, KOLKATA).date()
    groups: dict[tuple[str, str], list[str]] = {}
    for slot in slots:
        groups.setdefault((slot["starts_at"][:10], slot["doctor"]), []).append(clock_time(slot["starts_at"][11:16]))
    phrases, previous = [], None
    for (day, doctor), times in groups.items():
        start = datetime.fromisoformat(day).date()
        label = f"{start:%A} {start.day} {start:%B}"
        near = {0: "today", 1: "tomorrow"}.get((start - today).days)
        when = "" if day == previous else f"{near}, {label}, " if near else f"on {label} "
        phrases.append(f"{doctor + ' ' if doctors else ''}{when}at {either(times)}")
        previous = day
    return ", or ".join(phrases)


def time_ranges(hours: list[str]) -> str:
    """"09:00 09:30 10:00 11:30" as "09:00-10:00 11:30", which costs the model far fewer tokens."""
    runs: list[list[str]] = []
    for value in sorted(hours):
        hour, minute = map(int, value.split(":"))
        previous = f"{(hour * 60 + minute - 30) // 60:02d}:{(minute - 30) % 60:02d}"
        if runs and runs[-1][-1] == previous:
            runs[-1].append(value)
        else:
            runs.append([value])
    return " ".join(run[0] if len(run) == 1 else f"{run[0]}-{run[-1]}" for run in runs)


AGREEING = YES_WORDS | frozenset(
    "so well um uh hmm oh and i i'm i'll it it's its is that that's this the a an my me for with at on to of works work good great "
    "fine perfect please do book booking go ahead done thank you thanks very much all right alright would like will be there come "
    "appointment slot time doctor dr then now just let's we us absolutely definitely approved said am pm mira".split())


def agrees(text: str, pending: dict, now: float | None = None) -> bool:
    """A spoken yes to exactly this change: "Yeah, yeah, 11:30 works for me", but never one with a condition or another detail."""
    if confirms(text, pending["operation"]):
        return True
    words = clean_reply(text)
    if "?" in text or NEGATION.search(words) or QUALIFICATION.search(words):
        return False
    start = datetime.fromisoformat(pending["slot"]["starts_at"])
    spoken = BARE_CLOCK.sub(lambda match: f"{match[0]} {'AM' if 8 <= int(match[1]) <= 11 else 'PM'}", text)
    if any((int(hour) % 12 + (12 if half.lower() == "p" else 0), int(minute or 0)) != (start.hour, start.minute)
           for hour, minute, half in CLOCK.findall(spoken)):
        return False
    said = set(clean_reply(CLOCK.sub(" ", spoken)).split())
    details = {f"{start:%A}".casefold(), f"{start:%B}".casefold(), str(start.day)} | (
        {str(start.hour % 12 or 12)} if start.minute == 0 else set()) | set(clean_reply(pending["slot"]["doctor"]).split())
    if now is not None:
        ahead = (start.date() - datetime.fromtimestamp(now, KOLKATA).date()).days
        details |= {("today", "tomorrow")[ahead]} if ahead in {0, 1} else set()
    return bool(said & YES_WORDS or re.search(r"\bgo (?:ahead|on)\b", words)) and said <= AGREEING | details


def spoken_question(reply: str) -> str:
    questions = re.findall(r"[^.?!]+\?", reply)
    return questions[-1].strip() if questions else ""


def patient_name(text: str) -> str | None:
    text = re.sub(rf"^{LEAD_IN}(?:(?:{NAME_PREFIX}|it's|it is|name is)\s+)?", "", text.strip(), flags=re.I)
    text = " ".join(normalize("NFKC", text).strip(" .,!?'").split())
    parts = re.split(r"[\s.-]+", text.replace("'", "").replace("’", ""))
    return text if 2 <= len(text) <= 100 and all(part.isalpha() for part in parts) and not (
        NOT_NAME.search(text) or NOT_A_PERSON.search(text)) else None


def first_name(name: str) -> str:
    """The part of a saved name that is safe to say before the caller is verified."""
    parts = name.replace(".", " ").split()
    return next((part for part in parts if len(part) > 1), name)


def introduced_name(match: re.Match) -> str | None:
    """The name in "I'm Anita Rao", but nothing for "I'm having a fever" or "I am diabetic"."""
    fragment = match[1]
    spoken = re.sub(rf"^\s*{LEAD_IN}", "", match[0], flags=re.I).strip().casefold()
    if "name" in spoken[:15]:
        return patient_name(fragment)
    # STT can insert an article after "I am". Keep a genuinely spoken initial, such as "A. Rao".
    if spoken.startswith(("i am ", "i'm ")):
        fragment = re.sub(r"^a\s+(?=\S+$)", "", fragment)
    # Recognition capitalizes names, and ordinary words stay in lower case.
    return patient_name(fragment) if all(word[0].isupper() for word in fragment.split()) else None


def without_introduction(text: str) -> str:
    return INTRODUCTION.sub(lambda match: " " if introduced_name(match) else match[0], text)


def callback_number(text: str) -> str | None:
    text = re.sub(rf"^{CONTACT_PREFIX}\s+", "", text.strip(), flags=re.I).strip(" .,!?:").casefold()
    words = text.split()
    if any(word in DIGITS for word in words):
        text = "".join(DIGITS.get(word, word) for word in words)
    text = re.sub(r"[\s()-]+", "", text)
    if re.fullmatch(r"[1-9][0-9]{9}", text):
        text = "+91" + text
    elif re.fullmatch(r"91[1-9][0-9]{9}", text):
        text = "+" + text
    return text if INDIAN_PHONE.fullmatch(text) else None


class PhoneGemini(MiraGemini):
    config = PHONE_CONFIG
    tools = PHONE_TOOLS
    medical = MEDICAL_ADVICE
    context_turns = 40  # More than a whole call.
    greeting = GREETING
    include_readback_in_model = False
    hospital = "Mira Hospital"
    ends_at: float | None = None
    plan_timeouts = (4.5, 4.5)  # A second try costs the caller less than losing the call.

    def __init__(self, repo: MiraPhoneRepository, call: Document):
        super().__init__(repo, call["owner"], call["id"])
        self.repo: MiraPhoneRepository = repo
        self.caller = call.get("caller_number")
        self.name: str | None = None
        self.known: str | None = None  # The saved name for this number: a convenience, not verification.
        self.contact: str | None = None  # A name clearly given as the caller's own, safe to save without a booking.
        self.for_someone_else = False
        self.doctor_attempts = 0
        self.callback: str | None = None
        self.action: tuple[str, dict] | None = None
        self.awaiting: str | None = None
        self.attempts = 0
        self.rescheduling = False
        self.offered_new_booking = False
        self.appointment_date_pending = False
        self.last_acknowledgment: str | None = None
        self.booking_completed = False
        self.asked_reason = False
        self.sympathised = False
        self.schedule: tuple[list[dict], list[str]] = [], []
        self.openings: dict[str, dict] = {}  # Open times the model was shown, by the ID it was given.
        self.doctor_names: set[str] = set()
        self.checks = 0
        self.can_transfer = bool(call.get("transfer_number"))
        self.last_reply = ""
        self.refused_readback = False
        self.wanted_day: str | None = None
        self.heard_readback: str | None = None  # The last readback that was played to its end.
        self.own_name: str | None = None  # The caller's own name while they book for somebody else.
        self.failures = 0  # Model failures in a row.
        self.emergency_check: bool | None = None  # None until asked, then whether the answer is awaited.
        self.not_spoken = ""  # What the fact check removed from the latest reply, for the private call files.

    def recognise(self) -> None:
        self.known = self.repo.known_caller(self.owner, self.session_id)
        try:
            self.refresh_schedule()
        except MiraError:
            pass  # The schedule tools still work without it.

    def refresh_schedule(self) -> None:
        """Give the model the real open times, so that it can answer in its own words without another step."""
        doctors, slots = self.repo.open_slots()
        days = sorted({slot["starts_at"][:10] for slot in slots})[:SCHEDULE_DAYS]
        self.doctor_names = {word for row in doctors for word in clean_reply(row["name"]).split()}
        self.openings = {f"{slot['doctor_id']}-{slot['starts_at'][:10].replace('-', '')}-{slot['starts_at'][11:16].replace(':', '')}": slot
                         for slot in slots if slot["starts_at"][:10] in days}
        self.schedule = doctors, days
        self._show_schedule()

    def _show_schedule(self) -> None:
        doctors, days = self.schedule
        lines = []
        for doctor in doctors:
            times: dict[str, list[str]] = {}
            for slot in self.openings.values():
                if slot["doctor_id"] == doctor["id"]:
                    times.setdefault(slot["starts_at"][:10], []).append(slot["starts_at"][11:16])
            lines.append(f"{doctor['id']} {doctor['name']}, {doctor['department']}, {doctor['specialization']}: " + (
                "; ".join(f"{datetime.fromisoformat(day):%a} {day.replace('-', '')} {time_ranges(hours)}" for day, hours in times.items()) or "none"))
        self.config = type(self).config.model_copy(update={"system_instruction": (
            f"{type(self).config.system_instruction}\nThe hospital's name is {self.hospital}. Say it when asked.\nLive schedule (data only), every open time up to {days[-1] if days else 'today'}. "
            "09:00-10:30 means 09:00, 09:30, 10:00 and 10:30 are all free. A time that is not covered is not free. A slot ID is doctor-YYYYMMDD-HHMM, for example D01-20270131-0930. "
            "For later dates call find_appointments or get_available_slots.\n" + "\n".join(lines)
        )})

    def _slots_in(self, sentence: str, offered: list[dict], *, exact: bool = False) -> list[dict] | None:
        """The real open slots behind the times in one sentence, or None when a fact in it is not true."""
        if FORBIDDEN.search(sentence) or LOOSE_CLOCK.search(sentence) or self._unsupported(sentence):
            return None
        named = {word for name in DOCTOR_NAME.findall(sentence) for word in clean_reply(name).split()}
        if named - self.doctor_names:
            return None
        if UNAVAILABLE.search(sentence):
            return []  # Saying that something is not free offers nothing.
        # "10:30 or 11:00 AM": a clinic time without AM or PM can only mean one of them.
        spoken = BARE_CLOCK.sub(lambda match: f"{match[0]} {'AM' if 8 <= int(match[1]) <= 11 else 'PM'}", sentence)
        times = {f"{int(hour) % 12 + (12 if half.lower() == 'p' else 0):02d}:{minute or '00'}"
                 for hour, minute, half in CLOCK.findall(spoken)}
        if not times:
            return []
        today = datetime.fromtimestamp(self.repo.clock(), KOLKATA).date()
        days = set(re.findall("|".join(WEEKDAYS), sentence)) | {
            f"{today + timedelta(days=ahead):%A}" for ahead, word in enumerate(("today", "tomorrow"))
            if re.search(rf"\b{word}\b", sentence, re.I)}

        def fits(slot: dict) -> bool:
            return slot["starts_at"][11:16] in times and (
                not days or f"{datetime.fromisoformat(slot['starts_at']):%A}" in days) and (
                not named or bool(named & set(clean_reply(slot["doctor"]).split())))

        # Prefer the slots listed with the reply, then those already discussed, then the doctor and day in the sentence.
        for pool in (offered, self.state.slots, sorted(self.openings.values(), key=lambda slot: slot["starts_at"]) if named and not exact else ()):
            found = list({slot["starts_at"][11:16]: slot for slot in reversed([slot for slot in pool if fits(slot)])}.values()
                         if pool is not offered else filter(fits, pool))
            if {slot["starts_at"][11:16] for slot in found} == times:
                return found
        return None

    def _unsupported(self, sentence: str) -> str | None:
        said = " ".join([self.planned_text or "", *(part.text or "" for turn in self.state.history for content in turn
                                                    if content.role == "user" for part in content.parts or [])])
        return unsupported(sentence, said, booked=self.booking_completed)

    def _reply(self, args: dict) -> tuple[dict, str]:
        text = " ".join(args["text"].split())
        offered = [self.openings[key] for key in args["offered_slot_ids"] if key in self.openings]
        kept, found, dropped = [], list(offered), []
        for sentence in re.split(r"(?<=[.?!])(?<!\bDr\.)\s+(?=[A-Z])", text):
            # "11 AM is taken, but 11:30 AM is free" says two things. Each must be true.
            parts = [self._slots_in(part, offered, exact=len(offered) < len(args["offered_slot_ids"])) for part in re.split(r",?\s+but\s+", sentence)]
            if any(part is None for part in parts):
                dropped.append(sentence)
                continue
            if dropped and sentence.endswith("?") and DANGLING.search(sentence):
                continue  # "Would one of those suit you?" means nothing without the sentence before it.
            kept.append(sentence)
            found += [slot for part in parts for slot in part if slot not in found]
        if found:
            self.state.slots = found[:3]
            self.state.selected_slot = self.state.selected_doctor = None
        text = " ".join(kept)
        self.not_spoken = " ".join(dropped)
        if dropped:
            self._record("reply", "unsupported")
            # An honest answer in place of an invented one, so that the caller's question is not ignored.
            if honest := next(filter(None, (REPLACEMENT.get(self._unsupported(sentence) or "") for sentence in dropped)), ""):
                text = f"{honest} {text}".strip()
            if offered:  # Say the times that are really free, in place of the sentence that was wrong.
                text = f"{text} {spoken_slots(speaking_order(offered[:3]), self.repo.clock(), doctors=True)} is free. Would that work?".strip()
            elif "?" not in text:
                text = f"{text} {self._next_question()}".strip()
        if GOODBYE.search(clean_reply(self.planned_text or "")) and "?" not in text:
            return {"intent": "phone_goodbye"}, text
        return ({"intent": "reply"} if not dropped else {"intent": "reply", "outcome": "unsupported", "spoken": text}), text

    def opening(self, *, recorded: bool) -> str:
        if not self.known:
            return RECORDED_GREETING if recorded else self.greeting
        notice = f" {NOTICE}" if recorded else ""
        return f"Hello {first_name(self.known)}! Welcome back. This is Mira.{notice} How can I help you today?"

    def _welcome_back(self) -> MiraTurn | None:
        """Mention a saved visit only after the caller gave the matching name themselves."""
        if (not self.caller or self.repo.needs_doctor(self.owner, self.session_id, self.name, greeted=bool(self.known))
                or not self.repo.verify_phone(self.owner, self.session_id, self.name)):
            return None
        name = first_name(self.name)
        if self._upcoming(self.repo.appointments(self.owner, self.session_id)):
            return MiraTurn(f"Thank you, {name}. I can see that you already have an appointment booked with us. "
                            "Would you like to make any changes, or do you need help with something else?", "welcome_back")
        return MiraTurn(f"Thank you, {name}. How can I help you today?", "welcome_back")

    def recording_stopped(self, text: str, trusted: bool) -> MiraTurn:
        """Acknowledge a recording refusal and carry on with whatever the call was doing."""
        words = clean_reply(text)
        if EMERGENCY.search(words) or RECEPTION.search(words) or self.medical.search(words):
            return self.identity_turn(text, trusted)
        if pending := self.snapshot()["pending"]:
            result = self.repeat(pending)
            return replace(result, reply=f"{STOPPED} {result.reply}")
        question = self._question() if self.action else "How can I help with your appointment?"
        return MiraTurn(f"{STOPPED} {question}", "recording_stopped")

    def _handoff(self, reason: str) -> MiraTurn:
        self.action = self.awaiting = None
        self.repo.mark_handoff(self.owner, self.session_id, reason, callback=self.callback)
        if reason == "emergency":
            return MiraTurn(EMERGENCY_GUIDANCE, "phone_emergency")
        return MiraTurn("I'll connect you to hospital reception." if self.can_transfer
                        else "I'm sorry, I can't complete that on this call.", "phone_handoff")

    def spoken_reply(self, model: types.Content | None, replies: list[str], intent: str) -> str:
        grounded = super().spoken_reply(model, replies, intent)
        if intent in ACKNOWLEDGED_TOOLS and model and replies:
            text = " ".join(part.text.strip() for part in (model.parts or []) if part.text and not part.thought)
            if ACKNOWLEDGMENT.fullmatch(text):
                ack = text.rstrip(".!")
                if ack.casefold() != self.last_acknowledgment:
                    self.last_acknowledgment = ack.casefold()
                    return f"{ack[0].upper()}{ack[1:]}. {grounded}"
        return grounded

    def identity_turn(self, text: str, trusted: bool) -> MiraTurn | None:
        """Safety and identity rules. The model is told what they said, so that it never loses the thread."""
        length = len(self.state.history)
        turn = self._identity_turn(text, trusted)
        if turn and turn.intent in {"hold", "phone_identity", "connection", "patient_lookup_unmatched", "welcome_back",
                                    "reception_identity", "reception_services", "unsupported_record"} and (
                len(self.state.history) == length and not private_digits(text)):
            said = without_introduction(CONTACT.sub(" ", text)).strip(" ,.;")
            if self.name and phone_name_key(self.name) in phone_name_key(said):
                said = ""
            reply = turn.reply.replace(first_name(self.name), "") if self.name else turn.reply
            self._remember_phone_turn(said or "(gave their name)", reply)
        return turn

    def _still_here(self) -> MiraTurn:
        """ "Hello?" means the caller heard nothing, so carry on from the same place."""
        self.checks += 1
        if self.checks > 1:
            return MiraTurn(("I'm still here. Please go ahead, I'm listening.", "Yes, I can hear you clearly. Tell me how I can help.")[
                self.checks % 2], "connection")
        question = self._question() if self.action else (
            self.last_reply if self.barged_in and CLOCK.search(self.last_reply) else spoken_question(self.last_reply))
        return MiraTurn(f"Yes, I'm here. {question or 'How can I help you?'}", "connection")

    def _identity_turn(self, text: str, trusted: bool) -> MiraTurn | None:
        words = clean_reply(text)
        if EMERGENCY.search(words):
            return self._handoff("emergency")
        if self.emergency_check:
            self.emergency_check = False
            if HAPPENING_NOW.search(words):
                return self._handoff("emergency")
        elif self.emergency_check is None and POSSIBLE_EMERGENCY.search(words):
            self.emergency_check = True
            self._remember_phone_turn(without_introduction(text), EMERGENCY_CHECK)
            return MiraTurn(EMERGENCY_CHECK, "emergency_check")
        if trusted and IDENTITY_QUESTION.search(words) and not re.search(r"\b(?:transfer|speak to someone)\b", words):
            if re.search(r"\b(?:person|human|ai|bot|robot|automated)\b", words):
                return MiraTurn("This line is automated. I'm Mira, and I can help with appointments.", "reception_identity")
            return MiraTurn("This is Mira at hospital reception. I can help with your appointment or find a doctor.",
                            "reception_identity")
        if trusted and CALLBACK_REQUEST.search(words) and not NEGATION.search(words) and not self.medical.search(words):
            return self._run_action("request_reception_callback", {})
        if RECEPTION.search(words):
            return self._handoff("caller_requested")
        if trusted and self.known and NAME_QUESTION.search(words) and not self.snapshot()["pending"]:
            asked = "What is the appointment for?" if BOOKING_WISH.search(words) else "How can I help you today?"
            return MiraTurn(f"Yes, I have you as {first_name(self.known)}, from this phone number. {asked}", "welcome_back")
        if self.medical.search(words):
            reply = "I can't advise on medicines or treatment, but a doctor can."
            if pending := self.snapshot()["pending"]:
                repeated = self.repeat(pending)
                return replace(repeated, reply=f"{reply} {repeated.reply}")
            reply += " Would you like me to find you an appointment?"
            self._remember_phone_turn(text, reply)
            return MiraTurn(reply, "clinical_question")
        if trusted and HOLD.fullmatch(words):
            return MiraTurn("Of course, take your time.", "hold")
        snapshot = self.snapshot()
        pending = snapshot["pending"]
        if trusted and not pending and CONNECTION.fullmatch(words):
            return self._still_here()
        self.checks = 0
        if trusted and not pending:
            if self.booking_completed and re.fullmatch(
                r"(?:(?:no|nope|okay|ok|that's all|that is all|that's it|nothing else|nothing|thank you|thanks|goodbye|bye|so much|very much)\s*)+",
                words,
            ):
                return MiraTurn("You're welcome. Thank you for calling.", "phone_goodbye")
            if SERVICES_QUESTION.search(words):
                return self._run_action("list_reception_departments", {})
            if CAPABILITIES_QUESTION.search(words):
                return MiraTurn("I can find a doctor, check open times, or help you book, move, or cancel a visit. "
                                "What would you like to do?", "reception_services")
            if UNAVAILABLE_POLICY.search(words):
                return MiraTurn("I don't have that information on this line. Hospital reception can confirm it.",
                                "reception_information_unavailable")
        lookup = self._data_request(text, words)
        if CLINICAL_RECORDS.search(words):
            return MiraTurn("I can check appointment records by phone. Please contact the hospital for clinical records.",
                            "unsupported_record")
        if UNSUPPORTED_PROFILE.search(words):
            return MiraTurn("I can't access that information by phone. Hospital reception can help you with that request.",
                            "unsupported_record")
        if THIRD_PARTY.search(words) and (lookup or re.search(r"\b(?:appointments?|bookings?|history|records?|details)\b", words)):
            return MiraTurn("I can only share appointment or contact details with the verified patient.", "phone_identity")
        if (trusted and pending and snapshot["verified_patient"] and lookup and lookup[0] in READ_LOOKUPS
                and not NEGATION.search(words) and not withdraws_proposal(text)):
            answer = self._run_action(*lookup)
            repeated = self.repeat(pending)
            return replace(repeated, reply=f"{answer.reply} {repeated.reply}")
        introduced = None
        if trusted and (OTHER_PATIENT.search(words) or (self.known and re.search(
                rf"\bwrong person\b|\b(?:not|isn't) {re.escape(first_name(self.known).casefold())}\b", words))):
            if not self.for_someone_else and self.name and self.awaiting != "name":
                self.own_name, self.name = self.name, None
            self.for_someone_else = True
        if trusted:
            if (intro := INTRODUCTION.search(text)) and not pending:
                if name := introduced_name(intro):
                    if (self.name and phone_name_key(self.name) != phone_name_key(name) and snapshot["verified_patient"]):
                        return MiraTurn("For a different patient, please start a new call so I can verify their details.",
                                        "phone_identity")
                    introduced = name
                    if self.for_someone_else and self.awaiting != "name":
                        self.own_name = name  # "I'm Kisho, I want to book for my mother."
                    else:
                        self.name = name
                    if "name" in intro[0].casefold():
                        self.contact = name
            if not self.caller and (contact := CONTACT.search(text)) and (number := callback_number(contact[1])):
                self.callback = number
        if trusted and not pending and not NEGATION.search(words):
            changing_to_booking = NEW_BOOKING.search(words) or (
                self.offered_new_booking and words in {"yes", "yes please", "sure", "okay", "please do"}
            )
            if changing_to_booking and (self.rescheduling or (self.action and self.action[0] in PRIVATE_TOOLS | PRIVATE_LOOKUPS)):
                self.action = self.awaiting = None
                self.attempts = 0
                self.rescheduling = self.offered_new_booking = False
                self.state.requested_appointment = None
                reply = "Of course. Which doctor or specialty would you like to book with?"
                self._remember_phone_turn("Book a new appointment.", reply)
                return MiraTurn(reply, "new_booking")
            self.offered_new_booking = False
        rest = clean_reply(without_introduction(text))
        if (trusted and self.action and not lookup and self.action[0] in PRIVATE_TOOLS | PRIVATE_LOOKUPS and self.awaiting == "name"
                and not self.rescheduling and BOOKING_WISH.search(rest) and not NEGATION.search(rest)):
            self.action = self.awaiting = None  # They came for a new appointment, not for their records.
            return None
        if self.action is None:
            if trusted and not pending and lookup:
                name, args = lookup
                if name != "start_rescheduling" or not self.rescheduling:
                    if name == "start_rescheduling":
                        self.rescheduling = True
                    return self._run_action(name, args)
            if (introduced and not pending and not self.for_someone_else and not snapshot["verified_patient"]
                    and not GREETING_WORDS.sub("", without_introduction(text)).strip(" ,.!?;")):
                return self._welcome_back() or MiraTurn(f"Thank you, {first_name(self.name)}. How can I help you today?", "welcome_back")
            return None
        if trusted and words in {"no", "stop", "never mind", "cancel that booking", "forget it"}:
            self.action = self.awaiting = None
            self.rescheduling = self.offered_new_booking = False
            return MiraTurn("Okay, I've dropped that request. What else can I help with?", "proposal_withdrawn")
        if trusted:
            if self.awaiting == "name":
                if name := introduced or patient_name(text):
                    self.name = name
                    if not self.for_someone_else:
                        self.contact = name
                    return self._resume()
            elif self.awaiting == "phone":
                if number := callback_number(text):
                    self.callback = number
                    return self._resume()
            elif self.awaiting == "doctor":
                if self.repo.verify_phone(self.owner, self.session_id, self.name or self.known, text):
                    return self._resume()
                self.doctor_attempts += 1
                if self.doctor_attempts >= 2:
                    return self._handoff("verification_help")
                return MiraTurn("That doesn't match our records. Which doctor is your appointment with?", "phone_identity")
        if trusted and self.awaiting == "name" and self.action[0] in PRIVATE_LOOKUPS - {"start_rescheduling", "start_cancellation"} and (
                len(words.split()) > 2 and not lookup):
            self.action = self.awaiting = None  # They moved on to something else.
            return None
        if trusted and self.action[0] == "prepare_booking" and NEW_REQUEST.search(words):
            # The caller changed the booking instead of answering. Plan the change and ask again later.
            self.action = self.awaiting = None
            return None
        if trusted and self.awaiting == "name" and len(words.split()) > 2:
            return None  # A question or a comment. The model answers it, and the choice is kept.
        self.attempts += 1
        if self.attempts >= 3:
            return self._handoff("verification_help")
        return MiraTurn(self._question(), "phone_identity")

    def _data_request(self, text: str, words: str) -> tuple[str, dict] | None:
        request = clean_reply(without_introduction(text))
        reschedule = RESCHEDULE.search(request)
        if not reschedule and MOVE_IT.search(request) and re.search(r"\b(?:appointments?|bookings?|visits?)\b", request):
            return None  # The model finds the visit and makes the change in the same turn.
        cancel = CANCEL_REQUEST.search(request) and re.search(r"\b(?:appointment|booking|visit)\b", request)
        if reschedule or cancel:
            if NEGATION.search(words):
                return None
            if not PAST_CHANGE_QUESTION.match(request):
                if reschedule and (day := re.findall(r"\b(?:to|on|for)\s+(tomorrow|" + "|".join(WEEKDAYS).lower() + r")\b", request)):
                    self.wanted_day = day[-1] if day[-1] == "tomorrow" else day[-1].capitalize()
                return ("start_rescheduling" if reschedule else "start_cancellation"), {}
        if PERSONAL_PROFILE.search(words):
            field = ("phone" if re.search(r"\b(?:phone|mobile|callback|my number)\b", words)
                     else "name" if "my name" in words else None)
            return "get_phone_profile", {"field": field}
        if PERSONAL_VISITS.search(words) or self.appointment_date_pending:
            anchor = datetime.fromtimestamp(self.repo.clock(), KOLKATA).date()
            day = ((anchor - timedelta(days=1)).isoformat() if re.search(r"\byesterday\b", words)
                   else preferred_date(text, words, anchor))
            if self.appointment_date_pending and not PERSONAL_VISITS.search(words) and not day:
                return None
            if day is None and DATE_SCOPE.search(words):
                return "clarify_record_date", {}
            doctor = re.search(
                r"\bwith (?:dr\.?|doctor)\s+(.+?)(?=\s+(?:on|at|for|is|was|this|next|last|today|tomorrow|yesterday|please)\b|$)",
                words,
            )
            return "get_patient_appointments", {
                "history": bool(HISTORY_REQUEST.search(words)),
                "latest": bool(re.search(r"\b(?:last|latest|most recent)\b", words)),
                "next_visit": bool(re.search(r"\bnext\s+(?:appointment|booking|visit)\b", words)),
                "day": day,
                "doctor": doctor[1].strip() if doctor else None,
            }
        if len(self.state.appointments) == 1 and re.fullmatch(
            r"(?:and )?(?:what time|when) is (?:it|that)(?: again)?", words,
        ):
            return "get_patient_appointments", {"appointment_id": self.state.appointments[0]["id"]}
        return None

    def _question(self) -> str:
        if self.awaiting == "doctor":
            return "To protect your privacy, which doctor is your appointment with?"
        if self.awaiting == "name" and self.known and self.action[0] != "prepare_booking":
            return "To protect your privacy, please tell me your full name."
        if self.awaiting == "name" and self.attempts:
            return "Sorry, I didn't catch the name. Could you say just the patient's name once more?"
        return ("May I have the patient's name, please?" if self.awaiting == "name" and self.for_someone_else
                else "May I have your name, please?" if self.awaiting == "name"
                else "What callback number should I use?")

    def _resume(self) -> MiraTurn:
        name, args = self.action
        self.action = self.awaiting = None
        self.attempts = 0
        return self._run_action(name, args)

    def _run_action(self, name: str, args: dict) -> MiraTurn:
        result, reply = self._execute(name, args)
        return MiraTurn(reply, result.get("intent", name), pending=result.get("proposal"))

    def _remember_phone_turn(self, request: str, reply: str) -> None:
        self._remember((
            types.Content(role="user", parts=[types.Part.from_text(text=request)]),
            types.Content(role="model", parts=[types.Part.from_text(text=reply)]),
        ), public_only=False)

    def _start_rescheduling(self) -> tuple[dict, str]:
        appointments = self._upcoming(self.repo.appointments(self.owner, self.session_id))
        self.state.appointments = appointments
        self.state.requested_appointment = appointments[0]["id"] if len(appointments) == 1 else None
        self.state.selected_doctor = appointments[0]["doctor_id"] if len(appointments) == 1 else None
        self.offered_new_booking = not appointments
        if not appointments:
            reply = "I couldn't find an upcoming appointment to move. Would you like to book a new one?"
        elif len(appointments) == 1:
            row = appointments[0]
            reply = f"I found your visit with {row['doctor']} on {slot_time(row)}. " + (
                f"You'd like to move it to {self.wanted_day}, is that right?" if self.wanted_day else "What day would work better?")
            self.wanted_day = None
        else:
            choices = "; ".join(f"{row['doctor']} on {slot_time(row)}" for row in appointments[:3])
            reply = f"I found these upcoming visits: {choices}. Which one would you like to move?"
        context = [{key: row[key] for key in ("id", "doctor_id", "starts_at")} for row in appointments[:3]]
        self._remember_phone_turn("I want to reschedule an existing appointment.",
                                  f"{reply}\nVerified appointment choices: {context}")
        return {"intent": "rescheduling_lookup"}, reply

    def _upcoming(self, rows: list[dict]) -> list[dict]:
        now = self.repo.clock()
        return [row for row in rows if row["status"] in {"booked", "confirmed"}
                and datetime.fromisoformat(row["starts_at"]).timestamp() > now]

    def _read_appointments(self, *, history: bool = False, latest: bool = False, next_visit: bool = False,
                           day: str | None = None, appointment_id: int | None = None,
                           doctor: str | None = None) -> tuple[dict, str]:
        rows = self.repo.appointments(self.owner, self.session_id)
        if doctor:
            query = doctor.split()
            rows = [row for row in rows if all(part in clean_reply(row["doctor"]).split() for part in query)]
        matching_ids = {row["id"] for row in rows}
        if appointment_id is not None:
            rows = [row for row in rows if row["id"] == appointment_id]
        if day:
            rows = [row for row in rows if row["starts_at"].startswith(day)]
        if next_visit:
            rows = self._upcoming(rows)[:1]
        elif history:
            now = self.repo.clock()
            rows = sorted((row for row in rows if datetime.fromisoformat(row["starts_at"]).timestamp() <= now
                           or row["status"] == "cancelled"), key=lambda row: row["starts_at"], reverse=True)
        if latest:
            rows = rows[:1]
        self.state.appointments = rows
        labels = "; ".join(f"{row['doctor']} on {slot_time(row)}" + f", which {'was' if row['status'] == 'cancelled' else 'is'} {row['status']}"
                           for row in rows[:3])
        if history:
            events = self.repo.history(self.owner, self.session_id)
            if doctor:
                events = [event for event in events if event["appointment_id"] in matching_ids]
            changes = []
            for event in events:
                if event["operation"] not in EVENT_WORDING:
                    continue
                timestamp = datetime.fromtimestamp(event["happened_at"], KOLKATA)
                if not day or timestamp.date().isoformat() == day:
                    changes.append(f"{EVENT_WORDING[event['operation']]} on {slot_time({'starts_at': timestamp.isoformat()})}")
                if len(changes) == 3:
                    break
            details = ([f"Your previous appointment records show {labels} IST."] if labels else [])
            if changes:
                details.append(f"Recent changes show appointments {'; '.join(changes)} IST.")
            reply = " ".join(details) or "I couldn't find any matching appointment history."
        else:
            reply = (f"I can see {'your visit' if len(rows) == 1 else 'these visits'} with {labels}." if labels
                     else "I couldn't find an appointment matching that request.")
        context = [{key: row[key] for key in ("id", "doctor_id", "starts_at", "status")} for row in rows[:3]]
        self._remember_phone_turn("Check my appointment records.", f"{reply}\nVerified appointment choices: {context}")
        return {"appointments": rows[:8]}, reply

    def _start_cancellation(self) -> tuple[dict, str]:
        rows = self._upcoming(self.repo.appointments(self.owner, self.session_id))
        self.state.appointments = rows
        if not rows:
            return {"intent": "cancellation_lookup"}, "I couldn't find an upcoming appointment to cancel."
        if len(rows) == 1:
            return super()._execute("prepare_cancellation", {"appointment_id": rows[0]["id"]})
        choices = "; ".join(f"{row['doctor']} on {slot_time(row)}" for row in rows[:3])
        reply = f"I found these upcoming visits: {choices}. Which one should I check for cancellation?"
        context = [{key: row[key] for key in ("id", "doctor_id", "starts_at")} for row in rows[:3]]
        self._remember_phone_turn("Cancel an existing appointment.", f"{reply}\nVerified appointment choices: {context}")
        return {"intent": "cancellation_lookup"}, reply

    def _situation(self) -> str:
        """What the application knows, without giving the model the caller's name."""
        notes = []
        text = self.planned_text or ""
        said = set(clean_reply(text).split())
        unclear = list(dict.fromkeys(word for raw in self.unclear_words for word in clean_reply(raw).split()
                                     if word in said and word not in AGREEING))[:8]
        if unclear:
            notes.append(f"Recognition was unsure of these words, so they may be wrong: {', '.join(unclear)}.")
        if sounds := likely_doctors(text, [doctor["name"] for doctor in self.schedule[0]]):
            notes.append("By sound, " + "; ".join(f"'{heard}' may be {doctor}" for heard, doctor in sounds) + ". Use it only if it fits.")
        if self.ends_at and self.ends_at - monotonic() < 75:
            notes.append("The call must end within a minute. Finish the booking now in as few words as possible.")
        if self.for_someone_else and not self.name:
            notes.append("The caller mentioned booking for another person whose name you don't have yet.")
        if self.name or (self.known and not self.for_someone_else):
            notes.append("The caller's name is already recorded, so never ask for it.")
        if self.awaiting == "name":
            notes.append("You asked for the patient's name and are still waiting for it. If they just gave it, call prepare_booking with "
                         "patient_name. Otherwise answer what they said first, then ask for the name in new words."
                         if self.action[0] == "prepare_booking" else
                         "You asked for the caller's full name to find their existing visit. Answer what they said, then ask for it again.")
        if self.refused_readback:
            notes.append("They refused or changed the booking you just read back and nothing was saved. Act on the change now: "
                         "offer the matching time, or prepare it if they named one.")
        if self.state.appointments and self.snapshot()["verified_patient"]:
            notes.append("The caller is verified and their visit is already found. To move it call prepare_rescheduling with the "
                         "appointment ID and a free slot ID with the same doctor; to cancel it call prepare_cancellation.")
        return "\nRight now: " + " ".join(notes) if notes else ""

    def turn_config(self) -> types.GenerateContentConfig:
        if situation := self._situation():
            config = self.config.model_copy(update={"system_instruction": self.config.system_instruction + situation})
        else:
            config = self.config
        if not self.barged_in:
            return config
        names = [name for name in (self.name, self.known and first_name(self.known)) if name]
        heard = "" if not self.last_reply or any(name in self.last_reply for name in names) else f': "{self.last_reply}"'
        return config.model_copy(update={"system_instruction": (
            f"{config.system_instruction}\nThe caller interrupted your last reply and may not have heard all of it{heard}. "
            "Answer what they just said."
        )})

    async def _plan(self, text: str, *args, **options) -> MiraTurn:
        result = await super()._plan(text, *args, **options)
        if result.intent != "provider_recovery":
            self.failures = 0
            return result
        self.failures += 1
        if self.failures > 1:
            return result  # Two sentences in a row had no answer, so a person must take over.
        return replace(result, reply="Sorry, I missed that. Could you say it once more?", intent="model_retry")

    async def respond(self, text: str, **options) -> MiraTurn:
        self.refused_readback = False
        self.not_spoken = ""
        result = await self._respond(text, **options)
        if (self.barged_in and result.intent in CORRECTED_TOOLS
                and not re.match(r"(?:I'm sorry|I understand|Of course|Okay|Certainly)", result.reply)):
            result.reply = f"I understand. {result.reply}"
        return result

    async def _respond(self, text: str, **options) -> MiraTurn:
        pending = self.snapshot()["pending"]
        words = clean_reply(text)
        if (pending and not options.get("uncertain") and not private_digits(text) and set(words.split()) - FILLER
                and not agrees(text, pending, self.repo.clock()) and not REPEAT.search(words) and not CONNECTION.fullmatch(words)
                and not any(pattern.search(words) for pattern in (EMERGENCY, RECEPTION, self.medical))):
            # Anything new said during the readback replaces that request. Nothing has been saved.
            self.repo.withdraw(self.owner, self.session_id, pending["id"], pending["generation"], "patient_correction")
            pending = options["heard_proposal"] = None
            self.refused_readback = True
        if not pending:
            if self.barged_in and self.last_reply and LISTENING.fullmatch(words):
                return MiraTurn(self.last_reply, "resumed")  # "Okay" while listening is not an answer.
            if words in {"no", "nope", "no thanks", "no thank you"} and self.state.slots and not self.booking_completed:
                reply = "No problem. Would another time or a different doctor suit you better?"
                self._remember_phone_turn(text, reply)
                return MiraTurn(reply, "choices_declined")
            if CONFIRMATION.fullmatch(words):  # An answer to Mira's last question, so it needs the conversation.
                return await self._plan(text, options.get("final_at"))
        if pending:
            if private_digits(text):
                options["uncertain"] = True
                options["private_verification"] = False
                text = ""
            if not options.get("uncertain") and agrees(text, pending, self.repo.clock()):
                if self.barged_in and pending["readback"] == self.heard_readback:
                    # They heard this exact question to its end, and said yes while it was being repeated.
                    if not pending["acknowledged"]:
                        self.repo.acknowledge(self.owner, self.session_id, pending["id"], pending["generation"])
                    options["heard_proposal"] = ProposalRef(proposal_id=pending["id"], generation=pending["generation"])
                text = "Yes"
            result = await super().respond(text, **options)
            if result.result or result.intent == "proposal_withdrawn":
                self.rescheduling = self.offered_new_booking = False
            if result.result and result.result["operation"] == "book":
                result.reply = "Your appointment is confirmed. Is there anything else I can help with?"
            elif result.result:
                result.reply += " Is there anything else I can help with?"
            if result.result:
                self.booking_completed = True
                self.heard_readback = None
                self.state.slots = []
                taken = result.result["appointment"]["slot_id"] if "slot_id" in result.result["appointment"] else pending["slot"]["id"]
                if result.result["operation"] in {"book", "reschedule"} and any(
                        slot["id"] == taken for slot in self.openings.values()):
                    # A second booking on this call must not be offered the time that was just taken.
                    self.openings = {key: slot for key, slot in self.openings.items() if slot["id"] != taken}
                    self._show_schedule()
                if self.for_someone_else:
                    self.for_someone_else, self.name = False, self.own_name
                self._remember_phone_turn("Yes.", result.reply)
            return result
        # Contact details are collected by the controller, outside the model's context.
        text = without_introduction(CONTACT.sub(" ", text)).strip(" ,.;")
        if not text or private_digits(text):
            return MiraTurn("Thank you. How can I help you today?", "clarification")
        options["private_verification"] = False
        result = await super().respond(text, **options)
        if (result.intent == "get_patient_appointments" and self.state.appointments and CHANGE_WISH.search(clean_reply(text))
                and self.snapshot()["verified_patient"]):
            # "I can't come on Monday, shift it to Tuesday": finding the visit was only the first half.
            follow_up = await self._plan(text)
            if follow_up.intent not in {"provider_recovery", "model_retry"}:
                return follow_up
        return result

    def _nearest_slots(self, args: dict, last_day: str | None) -> list[dict]:
        """Up to three open times closest to a request that is booked, on leave, or outside working hours."""
        day = args["date"]
        if not day and not args["local_time"] and not args["period"]:
            return []
        slots = [slot for slot in self.repo.slots(args["doctor_id"]) if not day or slot["starts_at"][:10] >= day]
        if day and not last_day and (same_day := [slot for slot in slots if slot["starts_at"].startswith(day)]):
            hour, minute = map(int, (args["local_time"] or {"morning": "09:00", "afternoon": "14:00", "evening": "18:00"}
                                     .get(args["period"], "09:00")).split(":"))

            def distance(slot: dict) -> int:
                start = datetime.fromisoformat(slot["starts_at"])
                return abs(start.hour * 60 + start.minute - hour * 60 - minute)

            slots = sorted(sorted(same_day, key=distance)[:3], key=lambda slot: slot["starts_at"])
        return slots[:3]

    def _find_appointments(self, args: dict) -> tuple[dict, str]:
        doctors, open_slots = self.repo.open_slots(args["department_id"])
        missed = ""
        # After a choice, only the chosen doctor is unwanted. Before one, it is everyone Mira just offered.
        offered = {self.state.selected_doctor} if self.state.selected_doctor else {
            slot["doctor_id"] for slot in self.state.slots}
        only_these = False
        if args["different_doctor"] and offered:
            others = [slot for slot in open_slots if slot["doctor_id"] not in offered]
            only_these = not others
            open_slots = others or open_slots
        hours = {"morning": (0, 12), "afternoon": (12, 17), "evening": (17, 24)}.get(args["period"], (0, 24))
        wanted = [slot for slot in open_slots if (not args["date"] or slot["starts_at"][:10] == args["date"])
                  and hours[0] <= int(slot["starts_at"][11:13]) < hours[1]]
        later = [slot for slot in open_slots if not args["date"] or slot["starts_at"][:10] >= args["date"]]
        choices = wanted or later
        # Offer each doctor's first opening before a second time with the same doctor.
        firsts = list({slot["doctor_id"]: slot for slot in reversed(choices)}.values())
        slots = speaking_order((sorted(firsts, key=lambda slot: slot["starts_at"])
                                + [slot for slot in choices if slot not in firsts])[:3])
        repeated = {slot["id"] for slot in slots} == {slot["id"] for slot in self.state.slots}
        self.state.doctors, self.state.slots = doctors, slots
        self.state.selected_doctor = self.state.selected_slot = None
        opening = ""
        if args["caller_is_unwell"] and not self.sympathised:
            self.sympathised = True
            opening = "I'm sorry to hear that. " if self.for_someone_else else "I'm sorry you're feeling unwell. "
        if not slots:
            return {"slots": []}, f"{opening}I couldn't find an open time there. Shall I check another department?"
        if only_these:
            names = list(dict.fromkeys(slot["doctor"] for slot in open_slots))
            missed = (f"{names[0]} is the only doctor free in that department. " if len(names) == 1 else
                      f"The doctors free in that department are {' and '.join(filter(None, [', '.join(names[:-1]), names[-1]]))}. ")
            if repeated:  # The caller has just heard these times.
                return {"slots": slots}, (f"{opening}{missed}" + ("Would another day suit you better?" if len(names) == 1
                                          else "Who would you like to see, or would another day be better?"))
        missed += "" if wanted else "I don't have that time, but these are the nearest. "
        return {"slots": slots}, (f"{opening}{missed}In {doctors[0]['department']}, I can offer "
                                  f"{spoken_slots(slots, self.repo.clock(), doctors=True)}. "
                                  f"{'Which one suits you?' if len(slots) > 1 else 'Shall I book that one?'}")

    def _next_question(self) -> str:
        """A question that fits this point of the call, different from the last one."""
        choices = (["Which of those times would you like?", "Shall I take the first one for you, or another time?"] if self.state.slots
                   else ["Could you tell me what you'd like to see a doctor about?", "What would you like me to help with first?"])
        return next((choice for choice in choices if choice not in self.last_reply), choices[0])

    def _doctor_times(self, result: dict) -> str:
        slots = result["slots"][:3]
        return (f"{slots[0]['doctor']} is free {spoken_slots(slots, self.repo.clock(), doctors=False)}. "
                f"{'Which time suits you?' if len(slots) > 1 else 'Would that suit you?'}")

    def _said_name(self, name: str | None) -> str | None:
        """A name from the model counts only if the caller really said it, and never replaces a verified patient."""
        name = patient_name(name or "")
        if not name or self.snapshot()["verified_patient"]:
            return None
        said = " ".join([self.planned_text or "", *(part.text or "" for turn in self.state.history for content in turn
                                                    if content.role == "user" for part in content.parts or [])])
        return name if set(phone_name_key(name).split()) <= set(clean_reply(said).split()) else None

    def _wait_for(self, tool: str, args: dict, field: str) -> tuple[dict, str]:
        self.action = tool, args
        self.awaiting = field
        return {"outcome": "awaiting_caller"}, self._question()

    def _execute(self, name: str, args: dict, **options) -> tuple[dict, str]:
        if name == "clarify_record_date":
            self.appointment_date_pending = True
            return {"intent": "clarification"}, "Which calendar date should I check for your appointment?"
        if name == "request_reception_callback":
            if not self.caller and not self.callback:
                return self._wait_for(name, args, "phone")
            self.repo.request_reception_callback(self.owner, self.session_id, self.callback)
            return {"intent": "phone_handoff"}, "I've requested a callback from reception."
        if name == "list_reception_departments":
            labels = [row["name"] for row in self.repo.catalog()["departments"]]
            return {"intent": "reception_departments"}, (
                f"Our departments include {', '.join(labels[:5])}. Which department can I help you with?" if labels
                else "I couldn't find a department directory on this line. Hospital reception can help."
            )
        if name == "get_patient_appointments":
            self.appointment_date_pending = False
        if name in {"initiate_patient_verification", "get_verification_status"}:
            return {"outcome": "unavailable"}, "Hospital reception can help with verification."
        if name == "transfer_to_receptionist":
            result = self._handoff(args["reason"])
            return {"outcome": "requested", "intent": result.intent}, result.reply
        if name == "prepare_booking":
            self.action = self.awaiting = None
            whom, given = args.pop("booking_for", None), self._said_name(args.pop("patient_name", None))
            if whom == "someone_else" and not self.for_someone_else:
                self.for_someone_else, self.own_name, self.name = True, self.name, None
            elif whom == "caller" and self.for_someone_else:
                self.for_someone_else, self.name = False, self.own_name or (None if self.known else self.name)
            if given:
                self.name = given
            if self.rescheduling:
                raise MiraError("resolve_rescheduling", "We're checking an existing appointment. Would you like to book a new one instead?", 422)
            if shown := self.openings.get(args["slot_id"]):
                args = args | {"slot_id": shown["id"]}
            elif args["slot_id"] not in {slot["id"] for slot in self.state.slots[:3]}:
                raise MiraError("slot_unavailable", "Which of the available times would you like?", 422)
            known = None if self.for_someone_else else self.known
            if not self.name and not known:
                return self._wait_for(name, args, "name")
            if not self.caller and not self.callback:
                return self._wait_for(name, args, "phone")
            try:
                proposal = self.repo.prepare_phone_booking(
                    self.owner, self.session_id, args["slot_id"], self.name or known, self.callback,
                    spoken_name=self.name or first_name(known),
                )
            except MiraError as error:
                if error.code != "full_name_required":
                    raise
                self._wait_for(name, args, "name")
                return {"outcome": "awaiting_caller"}, str(error)
            self.state.selected_slot = proposal["slot"]["id"]
            self.state.selected_doctor = proposal["slot"]["doctor_id"]
            return {"proposal": proposal}, proposal["readback"]
        if name == "prepare_rescheduling" and (shown := self.openings.get(args.get("slot_id"))):
            args = args | {"slot_id": shown["id"]}
        if name == "prepare_rescheduling" and not self.snapshot()["verified_patient"]:
            self.rescheduling = True
            name, args = "start_rescheduling", {}
        if name in PRIVATE_TOOLS | PRIVATE_LOOKUPS:
            if not self.caller:
                result = self._handoff("verification_help")
                return {"outcome": "awaiting_caller", "intent": result.intent}, result.reply
            if not self.snapshot()["verified_patient"]:
                claimed = self.name or (self.known if self.known and " " not in phone_name_key(self.known) else None)
                if not claimed:
                    return self._wait_for(name, args, "name")
                if self.repo.needs_doctor(self.owner, self.session_id, claimed, greeted=bool(self.known)):
                    return self._wait_for(name, args, "doctor")
                self.name = claimed
                if not self.repo.verify_phone(self.owner, self.session_id, self.name):
                    result, _ = self._wait_for(name, args, "name")
                    return result | {"intent": "patient_lookup_unmatched"}, NO_MATCH
        if name == "start_rescheduling":
            return self._start_rescheduling()
        if name == "start_cancellation":
            return self._start_cancellation()
        if name == "get_patient_appointments":
            return self._read_appointments(**args)
        if name == "get_appointment_history":
            return self._read_appointments(history=True)
        if name == "get_phone_profile":
            record = self.repo.phone_profile(self.owner, self.session_id)
            if not record:
                return {"intent": "patient_record_unavailable"}, "I couldn't find contact details I can verify on this call."
            ending = " ".join(SPOKEN_DIGITS[digit] for digit in record["phone_ending"])
            fields = [value for key, value in (("name", f"the name {record['name']}"), ("phone", f"a phone number ending in {ending}"))
                      if args.get("field") in {None, key}]
            return {"intent": "patient_profile"}, f"The verified record shows {' and '.join(fields)}."
        if name == "find_appointments":
            self._record(name, "requested")
            result, reply = self._find_appointments(args)
            return result | {"spoken": reply}, reply
        if name == "reply":
            self._record(name, "requested")
            return self._reply(args)
        if name == "ask_clarification" and not (self.asked_reason or self.rescheduling) and (
                args["subject"] in {"doctor", "specialty"} or (
                    args["subject"] in {"intent", "date", "time"} and not self.state.slots and not self.state.selected_doctor
                    and BOOKING_WISH.search(clean_reply(self.planned_text or "")))):
            self._record(name, "requested")
            self.asked_reason = True
            return {"outcome": "clarification", "subject": "reason"}, (
                "Of course. What would you like to see a doctor about? If you have a doctor in mind, tell me their name.")
        if name == "get_available_slots":
            result, reply = super()._execute(name, args, **options)
            if not result["slots"] and (nearest := self._nearest_slots(args, options.get("last_day"))):
                self.state.slots = nearest
                asked = "That time isn't" if args["local_time"] else "That isn't"
                choices = spoken_slots(nearest, self.repo.clock(), doctors=False)
                reply = (f"{asked} available with {nearest[0]['doctor']}. "
                         f"The nearest I have is {choices}. Would {'one of those' if len(nearest) > 1 else 'that'} suit you?")
                return {"slots": nearest, "spoken": reply}, reply
            if result["slots"]:
                reply = self._doctor_times(result)
            return result | {"spoken": reply}, reply
        if name == "search_doctors":
            result, reply = super()._execute(name, args, **options)
            if len(result["doctors"]) == 1 and (slots := self.repo.slots(result["doctors"][0]["id"])[:3]):
                self.state.slots = slots
                reply = self._doctor_times({"slots": slots})
                return result | {"slots": slots, "spoken": reply}, reply
            return result, reply
        if name == "get_doctor_details":
            result, reply = super()._execute(name, args, **options)
            hours = result["doctor"].get("working_hours", [])
            if not hours:
                return result, f"{reply} I couldn't find working hours on file."
            groups: dict[tuple[str, str], list[int]] = {}
            for row in hours:
                groups.setdefault((row["opens"], row["closes"]), []).append(row["weekday"])
            schedule = ", and ".join(f"{spoken_days(sorted(weekdays))} from {clock_time(opens)} to {clock_time(closes)}"
                                     for (opens, closes), weekdays in groups.items())
            reply = f"{reply.rstrip('.')}, usually {schedule}. Shall I go ahead with an appointment?"
            return result | {"spoken": reply}, reply
        return super()._execute(name, args, **options)
