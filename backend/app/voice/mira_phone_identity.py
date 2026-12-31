"""Demand-driven identity and appointment readbacks for the phone channel."""

import asyncio
import logging
import re
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import replace
from datetime import date, datetime, timedelta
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
from app.services.mira_safety import (
    BLEEDING_BAD, BLEEDING_CHECK, BLEEDING_FINE, EMERGENCY_CHECK, HAPPENING_NOW, HEADACHE, HEADACHE_CHECK, HEADACHE_SIGN, MINOR_BLEEDING, NO_SIGNS, NOT_MINOR,
    POSSIBLE_EMERGENCY, REPLACEMENT, SEVERE_HEADACHE, VOMITING, claims_booking, unsupported,
)
from app.services.mira_transfer_settings import INDIAN_PHONE
from app.voice.mira_availability import DAY_NAMES, MONTHS, best_slot, disproof, minutes, spoken_dates
from app.voice.mira_dialogue import (
    ASKS_DETAIL, CHOOSES, HEAR_AGAIN, ORDER, TURNS_DOWN, UNHEARD_IT, Decision, Offer, Question, decide, pointed_at, spoken_order,
)
from app.voice.mira_hearing import likely_doctors, likely_name, likely_time
from app.voice.mira_expressive import feeling_note, split_notes
from app.voice.mira_prompt import PHONE_PROMPT
from app.voice.mira_recording import NOTICE, STOPPED
from app.voice.mira_topics import relevant
from app.voice.mira_visit import ASKS_REASON, DRUG, HOW_LONG, NOTE_CONFIG, checked_note, concerns, duration, note_request, rule_note, since_a_day, told_reason
from app.voice.mira_voice import YES_WORDS
from app.voice.mira_wishes import ANOTHER_TIME, ANY_TIME, Wish, about_visit, nights_for_visit, read_visit_time, read_wish

logger = logging.getLogger(__name__)

GREETING = "Hello, this is Mira from hospital reception. How can I help you today?"
RECORDED_GREETING = GREETING.replace("How can", f"{NOTICE} How can")
EMERGENCY_GUIDANCE = (
    "If this may be a medical emergency, please call 1 1 2 now or go to the nearest emergency department."
)
DIGITS = dict(zip("zero one two three four five six seven eight nine".split(), "0123456789")) | {"oh": "0"}
SPOKEN_DIGITS = {digit: word for word, digit in DIGITS.items() if word != "oh"}
LEAD_IN = r"(?:(?:good (?:morning|afternoon|evening)|namaste|so|and|well|yes|yeah|yep|ok|okay|hi|hello|hey|actually|sir|madam|mira|uh|um|no|sorry)[\s,.]+)*"
NAME_PREFIX = r"(?:my (?:full )?name is|my name's|this is|i am|i'm)"
INTRODUCTION = re.compile(
    rf"(?:^|(?<=[,.!;?])\s*){LEAD_IN}{NAME_PREFIX}\s+([^,.!?;]+?)"
    r"(?=\s+(?:(?:and\s+)?(?:i\s+(?:need|want|would|have)|i['’]d\s+like)|and\s+(?:please|can|could))\b|[,.!?;]|$)",
    re.I,
)
NAME_GIVEN = re.compile(r"\bmy (?:full |good )?name(?:'s| is)\b", re.I)
_NAME_END = r"\s+([^,.!?;]+?)(?=\s+(?:not|and|but|so|you|i|is)\b|[,.!?;]|$)"
NAME_SAID = re.compile(rf"\b(?:my (?:full |good )?name(?:'s| is)){_NAME_END}", re.I)
NAME_CORRECTED = re.compile(rf"\b(?:my (?:full |good )?name(?:'s| is)|it's|it is|i am|i'm|this is){_NAME_END}", re.I)
NAME_LEFT_OUT = re.compile(r"(?:(?:yeah|yes|yep|okay|ok|hello|so|and|well|sure|hi) )*my (?:full |good )?name(?: is|'s)?")
# "I said my name is Kishore, not Isha. You take it as a wrong." asks for nothing except the right name.
ABOUT_THE_NAME = frozenset("so i said told say you your my full good name name's is isn't it it's its that that's this not no sorry take took taken taking "
                           "as a the wrong wrongly incorrect mistake heard hear got get please actually was and but okay yeah yes mira correct "
                           "change am i'm mean".split())
CONTACT_PREFIX = r"(?:my (?:phone|callback|mobile) number is|it is)"
CONTACT = re.compile(r"\bmy (?:phone|callback|mobile) number is\s+([^,!?;]+)", re.I)
NOT_NAME = re.compile(
    r"\b(?:yes|no|okay|maybe|wait|stop|appointment|book|please|cancel|reschedule|help|want|need|would|sure|right|"
    r"bookings?|appointments|reschedul\w+|cancel\w+|consult\w*|check ?ups?|visits?|schedules?|change|move|shift|"
    r"hospital|clinic|department|medicine|treatment|patient|yeah|yep|nothing|bye|goodbye|wrong|incorrect|correct|spelt|spelled)\b",
    re.I,
)
# "I'm looking for a doctor" and "this is about my visit" are not introductions.
NOT_A_PERSON = re.compile(
    r"\b(?:calling|looking|trying|hoping|wondering|having|feeling|asking|from|for|about|regarding|to|the|what|who|how|why|"
    r"different|another|other|time|slot|doctor|morning|afternoon|evening|tomorrow|today|later|earlier|actually|fever|pain|"
    r"you|your|my|it|is|not|just|still|here|interested|unable|sick|unwell|fine|good|urgent|know|mean|sorry|hello|thanks?)\b",
    re.I,
)
# Everyday words that are never part of a name. Without them "Will I get an SMS" was booked as a patient's name.
NEVER_IN_A_NAME = re.compile(
    r"\b(?:we|they|he|she|me|am|are|was|were|be|been|can|could|do|does|did|have|has|had|get|got|gets|shall|should|if|or|but|and|as|in|on|at|of|with|"
    r"this|that|there|then|than|online|sms|email|pay|fees?|cost|only|early|possible|soon|next|week|month|after|before|days?|monday|tuesday|wednesday|"
    r"thursday|friday|saturday|sunday|lunch|dinner|noon|night|hmm+|mm+|mhm|um+|uh+|ah+|oh|shut|up|speak|slow|slowly|loud|louder|hear|same|names?|private|personal|"
    r"secret|remember|forgot|forget|driving|busy|waste|late|come|coming|go|going|call|calling|back|tell|say|said|told|think|let|give|take|"
    r"leave|keep|already|again|complaint|certificate|test|number|hindi|tamil|telugu|kannada|malayalam|english|baat|karo|mein|nahi|kya|enakku|"
    r"thalai|headache|\w+ache|paining|hurts?|very|much|too|also|sir|madam|decide|any|anything|something|none|no one|nobody)\b", re.I)
# "Let me ask my wife" and "I'll come with my son" are still about the caller.
OTHER_PATIENT = re.compile(
    r"\b(?<!ask )(?<!asking )(?<!tell )(?<!with )(?<!to )(?<!bring )(?<!and )(?<!told )(?:someone else|another (?:patient|person)|(?:my|our) (?:\w+ )?(?:wife|husband|mother|father|mom|mum|dad|son|daughter|"
    r"partner|friend|colleague|coworker|co-worker|neighbou?r|boss|employee|cousin|child|kid|baby|brother|sister|parents?|grand\w+|uncle|aunt))\b"
)
# The caller heard nothing, or not enough. The answer is the same sentence again.
UNHEARD = re.compile(
    r"(?:(?:sorry|hello|okay|no|please|madam|sir|mira|um|uh|one) )*(?:pardon(?: me)?|sorry|what|what did you say|come again|once (?:more|again)|(?:one more|another) time|"
    r"(?:say|tell(?: me)?|repeat)(?: (?:it|that|this))?(?: (?:again|once more|once again|one more time|slowly))|(?:speak |say it )?(?:slowly|louder)|speak up|"
    r"(?:i )?(?:didn't|did not|couldn't|could not|can't|cannot|don't|not) (?:\w+ )?(?:hear|get|catch|understand|understood|hearing)(?: (?:you|that|it|what you said|properly|clearly))*|"
    r"(?:your |the )?(?:voice|line|sound) (?:is )?(?:not clear|breaking|cutting|low|very low)(?: up)?)(?: (?:please|sorry|madam|sir|mira|again))*")
DETAILS = re.compile(r"(?:(?:sorry|okay|and|so) )*(?:which|what|whose|who is the) (?:doctor|time|day|date|name)(?: (?:is|was|did you say|you said|for)?(?: (?:it|that|this|the appointment|the booking))?)?")
STILL_THERE = re.compile(r"(?:(?:hello|mira|sorry|hi) )*(?:hello|are you (?:still )?there|can you hear me|am i audible|is anyone there|anybody there)(?: (?:hello|mira|now|please))*")
KEEPS_PRIVATE = re.compile(  # The reason, never the visit: it needs a word such as "say" or "share".
    r"(?:(?:no|sorry|actually|well|um|uh) )*(?:(?:i(?:'d| would|'m| am)? )?(?:don't|do not|can't|cannot|won't|prefer not|rather not|not comfortable)"
    r"(?: (?:really|want|wish|like|to|prefer))* (?:say|saying|tell|telling|share|sharing|discuss|discussing|disclose|talk|talking)"
    r"(?: (?:you|it|that|this|the|my|reason|problem|now|here|about|on|over|phone|please|with))*|(?:(?:it|that)(?: is|'s) )?(?:private|personal|confidential))")
DROP = re.compile(r"(?:(?:no|please|okay|sorry|just|actually) )*(?:cancel (?:it|this|that|the booking|booking)?|i want to cancel(?: (?:it|this|that))?|drop it|not needed|i don't want (?:it|this|that|to book))(?: please)?")
HOLD = re.compile(r"(?:(?:okay|please|sorry|no|oh|uh|um) )*(?:wait|hold on|hang on|(?:just )?(?:a|one) (?:second|minute|moment|sec))"
                  r"(?: (?:a|one) (?:second|minute|moment|sec))?(?: please)?")
LISTENING = re.compile(r"(?:(?:okay|ok|yeah|yes|yep|yup|ya|haan|ji|right|hmm|mm|mhm|uh huh|i see|got it|all right|alright|sure)\s*)+")
# Words that carry no new request on their own: "no wait", "actually", "sorry, not that".
FILLER = frozenset("no nope not wait stop actually sorry hold on one moment second hmm um uh oh ah okay ok yes yeah yep sure please "
                   "never mind it that this the a an i i'm i'd mean do don't cancel drop forget leave withdraw book booking confirm go "
                   "ahead proceed request proposal need to want so well and but just hello mira thanks thank you".split())
NEW_REQUEST = re.compile(r"\b(?:different|another|other|change|instead|actually|earlier|later|doctor|time|slot|fever|pain|"
                         r"today|tomorrow|morning|afternoon|evening|what|which|when|how|monday|tuesday|wednesday|thursday|"
                         r"friday|saturday|sunday)\b")
NOT_A_CHOICE = re.compile(r"\b(?:another|other|different|both|someone|wife|husband|mother|father|son|daughter|friend|fees?|cost|cancel|"
                          r"which|what|who|why|how|when|is there|are there|or)\b")
ASKS_WHEN = re.compile(r"\b(?:which|what) (?:day|date|time|appointment time)\b[^.?!]*\?|\bwhen (?:would|do|can|shall|will|are) (?:you|he|she|they)\b[^.?!]*\?", re.I)
# "What times do you have?", "the earliest please", "it's urgent": they want to hear the free times, not a question.
ASKS_TIMES = re.compile(r"\b(?:(?:what|which)(?: \w+){0,2} (?:times?|slots?|timings?|days?)|when (?:is|are|can|will|does|do)|slots?|timings?|availability|earliest|soon\w*|"
                        r"urgent\w*|quick\w*|immediate\w*|right now|come now|as early)\b")
# The answer to "What time?" is often a bare number: "Tomorrow ten".
BARE_HOUR = re.compile(rf"(^|\b(?:today|tomorrow|morning|afternoon|evening|{'|'.join(DAY_NAMES)}|maybe|okay|yes|um|uh)[, ]+)"
                       r"(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|1[0-2]|[1-9])(?=\s*(?:$|[.,!?]|please\b))", re.I)
NOT_CAUGHT = "Sorry, I didn't catch that. "
RIGHT = re.compile(r"[,.]? *\b(?:right|correct|isn't it|is it|no) *\?", re.I)  # "Dr Dev Malhotra. Right?"
WHICH_TIME = re.compile(r"\b(?:which|what) (?:one|time)\b|\bwhich\b.*\b(?:suits?|works?|prefer|easier|better|like)\b", re.I)
WHICH_ONE = re.compile(r"\b(?:first|second|third|last|other|earlier|later) one\b")
SIDE_QUESTION = re.compile(r"^(?:(?:and|so|okay|but|also|yes|yeah) )*(?:is|are|do|does|did|can|could|will|would|how|what|where|which|when|who|why)\b")
COMPLAINT = re.compile(r"\b(?:wrong|instead|different|another|change it|not (?:that|this) (?:one|time|day)|"
                       r"i (?:asked|told|said) (?!you to |to |please |can you )(?:\w+ ){0,4}(?:for|on|at|not))\b")
GREETING_WORDS = re.compile(r"\b(?:yes|hi|hello|hey|mira|good (?:morning|afternoon|evening)|speaking|here)\b", re.I)
PRIVATE_TOOLS = {"get_patient_appointments", "get_appointment_history", "prepare_rescheduling",
                 "prepare_cancellation", "prepare_existing_confirmation"}
PRIVATE_LOOKUPS = {"get_patient_appointments", "get_appointment_history", "get_phone_profile",
                   "start_rescheduling", "start_cancellation"}
VISIT_CLOSED = ("Sorry, I can't open that appointment without the day and time, or the doctor's name. "
                "Would you like to book a new appointment?")
VISIT_HINT = ("I can check it for you. I just need the day and time you booked, or the doctor's name. "
              "Do you remember any of those?")
SECOND_GREETING = re.compile(r"^(?:(?:hello|hi|namaste|good (?:morning|afternoon|evening))\b[^.!?]{0,20}[.!,]\s*)?(?:and )?welcome (?:back|to [^.!?]{0,40}hospital)\s*[.!]\s*(?=\S)", re.I)
PERSONAL_VISITS = re.compile(
    r"\b(?:my (?:[a-z]+ ){0,2}(?:appointments?|bookings?|visits?|schedule|history)|"
    r"(?:appointment|booking|visit) (?:for me|i (?:have|booked)|history|status)|"
    r"do i have\b.*\b(?:appointments?|bookings?|visits?)|"
    r"(?:appointments?|bookings?|visits?) (?:do|did) i have|"
    r"(?:am i|when am i|what time am i) (?:booked|scheduled))\b"
)
# People ask for one thing in a hundred ways. Only a plain question about their visit is answered without the model. "I need to postpone
# my doctor visit", "remove my booking" and "can we do my appointment some other day?" mean something else, and the model works out what.
ASKS_ABOUT_VISIT = re.compile(r"\b(?:when|what|which|who|where|do i|did i|have i|am i|is|are|was|were|tell|check|know|see|show|find|look|confirm\w*|details?|status|"
                              r"history|read|remind|give|about|forgot|forgotten|remember)\b")
WANTS_MORE = re.compile(r"\b(?:postpone\w*|prepone\w*|resched\w*|shift\w*|mov\w*|chang\w*|cancel\w*|remov\w*|drop\w*|delet\w*|skip\w*|adjust\w*|push\w*|swap\w*|"
                        r"extend\w*|delay\w*|later|earlier|sooner|late|another|other|different|instead|make|put|keep|fix|busy|stuck|(?:can't|cannot|won't|not|unable) (?:\w+ ){0,3}?(?:come|"
                        r"make|attend|reach|need|want)|don't (?:want|need))\b")
PERSONAL_PROFILE = re.compile(
    r"\b(?:my (?:patient |contact |personal )?(?:records?|details|profile|information)|"
    r"(?:phone|mobile|callback) number (?:do you have|on file|is (?:saved|listed))|"
    r"(?:my name|my number) (?:on file|in (?:your|the) system))\b"
)
THIRD_PARTY = re.compile(
    r"\b(?:someone else|another patient|my (?:wife|husband|mother|father|son|daughter|partner|friend))\b"
)
_FAMILY = r"my (?:\w+ )?(?:wife|husband|mother|father|son|daughter|partner|friend|mom|mum|dad|brother|sister|child|kid|baby)"
# "I want an appointment for my mother" is a new booking. "When is my wife's appointment?" is a question about her records.
BOOKS_FOR_FAMILY = re.compile(
    rf"\b(?:book|make|get|schedule|fix|arrange|give|needs?|wants?|would like|looking for|same|one more)\b.*\b(?:appointments?|bookings?)\b"
    rf"|\b(?:appointments?|booking) for (?:(?:me|myself) and )?{_FAMILY}\b")
ABOUT_THEIR_VISIT = re.compile(
    r"\b(?:wife|husband|mother|father|son|daughter|partner|friend|mom|mum|dad|brother|sister|child|kid|baby)(?:'s|s|s') (?:\w+ )?(?:appointments?|bookings?|visits?)\b"
    r"|\b(?:appointments?|bookings?|visits?) (?:of|that) my (?:\w+ )?(?:wife|husband|mother|father|son|daughter|partner|friend)\b"
    rf"|\b{_FAMILY} (?:has |had |have |already |also )*(?:booked|got|has|had|made|fixed) (?:an? |the |one )?(?:appointments?|bookings?|visits?)\b")
YES_AND_FAMILY = re.compile(rf"(?:(?:yes|yeah|yep|okay|ok|sure|please|book it)\s+)+(?:(?:and|also|then)\s+)*(?={_FAMILY} (?:also |too )?(?:needs?|wants?)\b"
                            rf"|(?:i|we) (?:also )?(?:need|want) (?:another|one more) (?:appointment|booking) for {_FAMILY}\b)")
# "Wait, let me ask my wife." They come back to the same question, so the booking that waits for a yes must stay.
ASIDE = re.compile(r"(?:(?:okay|please|sorry|no|oh|uh|um|wait|hold on|one (?:minute|second|moment)|just|yes) )*"
                   r"(?:let me|i(?:'ll| will| have to| need to| want to)|i'm (?:just )?going to) (?:just )?(?:ask|check|think|see|confirm|talk)\b(?: \w+){0,6}")
NOT_AN_ASIDE = re.compile(r"\b(?:another|other|different|change|cancel|call|later|doctors?|times?|slots?|book\w*|appointments?|availab\w*)\b")
# "Myself Ravi" and "Ravi here" are the everyday ways to give a name on the phone in India.
NOT_A_WORD_FOR_ONE = re.compile(r"\b(?:i|you|we|they|he|she|it|that|there|what|who|let)['’](?:m|ve|ll|d|s|re)\b|^(?:im|ive|id|ill|i|its|thats)$", re.I)
INDIAN_INTRO = re.compile(rf"^({LEAD_IN}(?:(?:i'm|i am|it's|this is)[\s.,…]+)?)(?:myself ([a-z]+(?: [a-z]+)?)|(?!(?:i|am|is|we|he|she|still|right|over|come|from|out|not|any\w*|some\w*|nobody|everyone|"
                          r"english|hindi|tamil|telugu|kannada|malayalam|doctor|mira|only|alone)\b)([a-z]+) (?:here|speaking|this side))(?=[,.!?]|$)", re.I)
HELP_QUESTION = re.compile(r"\s*[^.?!]*\b(?:anything else|(?:how|what)(?: else)? can i (?:help|do))\b[^.?!]*\?\s*$", re.I)
_HELLO = r"(?:(?:hi|hello|hey|yes|yeah|namaste|mira|good (?:morning|afternoon|evening)) )*"
# "Hi. Here." is "Hi, Edwin here" without the name, and "I'm admin" was "I'm Edwin".
NAME_LOST = re.compile(rf"{_HELLO}(?:here|speaking|(?:i'm|i am|this is|myself|my name is))")
SHORT_INTRO = re.compile(rf"{_HELLO}(?:here|speaking|\w+ (?:here|speaking)|(?:i'm|i am|this is|myself)(?: \w+)?)")
FROM_SOMEWHERE = re.compile(r"(?:(?:i'm|i am|and|calling|speaking) )*from (?!.*\b(?:yesterday|today|last|morning|night|days?|weeks?|months?|years?|\w+day)\b)\w+(?: \w+){0,3}")
LATER_HELLO = re.compile(r"^(?:hello|hi|hey|namaste)\b(?: \w+)?\s*[,!.]\s*(?P<who>(?:this is|i'm mira|i am mira|you've reached)\b[^.!?]*[.!?]\s*)?(?=\S)", re.I)
MACHINE_SENTENCE = re.compile(r"[^.!?]*\b(?:automated|virtual|ai)\b[^.!?]*[.!?]\s*", re.I)
ASKS_WHO = re.compile(r"\b(?:who|ai|bot|robot|human|real|person|machine|computer|automated|recording|recorded)\b")
ASKS_PLACE = re.compile(r"\b(?:hospital|apollo|clinic|which place|where)\b")
HOW_CAN_I_HELP = re.compile(r"\bhow (?:can|may) i (?:help|assist)(?: you)?(?: today)?\?", re.I)
NOT_HEARING_ME = re.compile(r"\b(?:you are|you're|are you) not (?:listening|understanding|hearing|getting)\b")
DROPS_IT = re.compile(r"(?:(?:no|please|okay|ok|sorry|just|actually|then|yes) )*(?:cancel(?: (?:it|this|that))?|(?:i )?(?:want|need) to cancel(?: (?:it|this|that))?|"
                      r"leave it|forget (?:it|about it)|never ?mind|(?:i )?(?:don't|do not) want (?:it|this|that|to book|(?:an |the )?appointment)|"
                      r"i (?:will not|won't) come)(?: (?:please|then|now))?")
JUST_A_TIME = frozenset("no yes okay ok actually sorry please at on to for the i want need make it move change book take give me a am pm o'clock oclock morning "
                        "afternoon evening today tomorrow day after next this monday tuesday wednesday thursday friday saturday sunday half past thirty "
                        "one two three four five six seven eight nine ten eleven twelve instead not".split())
NO_IDEA = re.compile(r"\b(?:(?:don't|do not|can't|cannot) (?:remember|know|recall)|forgot|forgotten|no idea|not sure)\b")
ASKS_WHY = re.compile(r"^(?:(?:but|and|so|okay) )*why\b")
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
MORE_QUESTION = re.compile(r"\s*(?:\b(?:so|and),? )?\b(?:is there |do you need |do you want |can i (?:help|do) |would you like )?(?:you )?(?:(?:to )?(?:know|check|ask|add|change|do|discuss|book) )?(?:with |about )?anything else\b[^.?!]*\?\s*$", re.I)
KEEPS_THREAD = {"said_again", "connection", "announcement", "resumed", "hold", "silence"}  # These say the last reply again.
ONLY_HOSPITAL = ("I can only help with hospital appointments.", "Sorry, I can only help you with this hospital and its appointments.")
NEW_BOOKING = re.compile(r"\b(?:book|schedule|make)\s+(?:(?:me|a|another|one)\s+)*(?:new|fresh|another)\b")
NO_MATCH = ("I couldn't match that name and this number to a patient record. "
            "Could you say the full name used when booking, or tell me if you'd like to book a new appointment?")
NO_SAVED_VISIT = ("I don't see an appointment under this phone number. If you booked with another phone, please call from that one. "
                  "Or would you like to book a new visit?")
PROBLEM = re.compile(r"\b(?:\w*pain\w*|\w*aches?|aching|fever|cold|cough\w*|vomit\w*|swell\w*|swollen|injur\w*|fracture\w*|rash\w*|itch\w*|"
                     r"giddiness|dizz\w*|loose motions?|infection|bleeding|allerg\w*|breath\w*|weakness)\b")
IDENTITY_QUESTION = re.compile(
    r"\b(?:are you (?:an? )?(?:real person|real|human|ai|bot|robot|automated|machine|computer|recording|receptionist)|"
    r"is this (?:an? )?(?:ai|bot|robot|automated|machine|computer|real person|human)|am i (?:speaking|talking) (?:to|with) (?:a )?(?:human|person|real person|robot|machine|computer|ai)|"
    r"who (?:are you|am i (?:speaking|talking) (?:to|with)))\b"
)
ACKNOWLEDGMENT = re.compile(
    r"(?:okay|of course|certainly|all right|I see|I can (?:help with that|check that)|"
    r"let['’]s (?:check|find a time)|thanks for (?:clarifying|letting me know))[.!]?", re.I,
)
ACKNOWLEDGED_TOOLS = {"search_doctors", "get_doctor_details", "get_available_slots"}
# Only a whole, generic opening can be omitted. Never cut a detail about the patient or a question.
_HARD = r"(?:hard|tough|rough|painful|uncomfortable|difficult|worrying|tiring|exhausting|miserable|draining|frustrating|unpleasant)"
CARE_OPENING = re.compile(
    r"^(?:oh(?: no| dear)?[, ]+)?(?:(?:i'm |i am )?(?:so |very |really )?sorry (?:to hear that|you're feeling unwell)|"
    rf"(?:that|this) (?:sounds|must be) (?:\w+ )?{_HARD}|(?:oh )?you poor thing|poor you)[.!]\s+", re.I)
CARE_WORDS = re.compile(
    rf"\bsorry (?:to hear|you|he|she|they|your)|\bthat must hurt\b|\b(?:sounds?|must be|that's|can be|can make|makes?|feels?) (?:\w+ ){{0,4}}{_HARD}\b"
    r"|\b(?:understand|can see) (?:why )?(?:you're |you are |your )?(?:worried|scared|concerned|concern|worry)\b", re.I)
# Heavy sadness never suits a receptionist. A light note stays for the caller's own joke, but never beside words of care.
HEAVY_DELIVERY = re.compile(r"\b(?:sob\w*|cry\w*|cries|weep\w*|tear(?:s|y|ful\w*)|devastat\w*|heart ?broken|distraught|griev\w*|wail\w*|moan\w*|sad\w*|theatrical\w*|dramatic\w*)\b")
LIGHT_DELIVERY = re.compile(r"\b(?:laugh\w*|giggl\w*|chuckl\w*|amused|playful\w*|excited\w*|cheer\w*|joy\w*|thrilled|bubbly|sigh\w*|gasp\w*)\b")
ROUTINE_REASONS = {"Health check-up", "Follow-up visit", "Sugar check", "Blood pressure"}
WORRIED = re.compile(r"\b(?:i'm|i am|we're|we are) (?:really |very |so )?(?:worried|scared|anxious|concerned)\b")
# "No relief from my back pain" is no denial, and "since last year" is not over.
NOT_A_DISCLOSURE = re.compile(
    r"\b(?:no(?! (?:relief|sleep|improvement|change|better|use|rest|matter)\b)|without|(?:do|does|did)(?:n't| not) have|never had|(?<!since )(?<!from )last year|"
    r"(?<!not )used to|(?:is|has|was) gone|went away|cured|recovered|better now|fine now)\b")
# "Do you have a headache specialist?" asks about the hospital. "Do you have time for my headache?" is about the caller.
ASKS_ABOUT_DOCTORS = re.compile(r"^(?:(?:so|and|okay|hello|hi|please) )*(?:do|can|would|does|is there|are there|which|who)\b(?!.*\b(?:my|i have|i've|i'm|i am|we have)\b)")
# "I need treatment for my knee" is a booking. Only a request for medical advice goes to a person.
MEDICAL_ADVICE = re.compile(
    # "My doctor prescribed drops" only tells her something. "Can you prescribe something?" asks.
    r"\b(?:(?:can|could|will|would|please|you) (?:[\w']+ ){0,3}prescribe|prescribe (?:me|some\w*|any\w*|a)|dosage|"
    r"(?:what|which) (?:medicines?|tablets?|medication)|(?:what|which) .*\bshould i take|diagnose me|"
    rf"(?:can|could|may|shall|should|must|(?:is it|will it be) (?:okay|ok|safe|fine|good|all right|alright)(?: to| if)?|do (?:i|we|he|she) (?:need|have) to) "
    rf"(?:(?!come|visit|book|after|before)[\w']+ ){{0,4}}(?:take|taking|use|using|stop|stopping|continue|skip|give|start|apply|increase|reduce) (?:(?!appointment|booking|slot|general|visit)[\w']+ ){{0,4}}{DRUG}|"
    rf"is (?:(?!general)[\w']+ ){{0,2}}{DRUG} (?:okay|ok|good|safe|enough|fine|all right)|"
    # "I take a paracetamol. Is that okay?" An hour in between makes it a question about the time.
    rf"{DRUG}[a-z' ]{{0,25}} is (?:that|it|this) (?:okay|ok|safe|fine|good|all right)(?! (?:with|for) (?:you|the doctor|me)))\b"
)


class FindAppointments(ToolInput):
    department_id: Literal["cardiology", "dermatology", "ent", "general-medicine", "neurology", "ophthalmology",
                           "orthopaedics", "paediatrics"]
    caller_is_unwell: bool = Field(default=False, description=(
        "The caller just described current discomfort or illness in themselves or another patient. False for a routine visit or a timing update."))
    different_doctor: bool = False
    date: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    period: Literal["morning", "afternoon", "evening"] | None = None


class FindVisit(ToolInput):
    purpose: Literal["check", "move", "cancel"] = Field(default="check", description=(
        "What the caller wants with their visit, in whatever words. check: hear when it is or with whom. move: any other day or time, "
        "or they can't come then. cancel: they don't want it any more."))
    patient_name: str | None = Field(default=None, max_length=100, description=(
        "The caller's own name, as soon as they have said it anywhere on this call, in whatever words. If they corrected it, the corrected one. "
        "Take the name they said as a word: letters they spell out are often heard wrongly. Never a doctor's name."))


class NoDetails(ToolInput):
    pass


class Reply(ToolInput):
    feeling: str = Field(default="", description=(
        "Before you choose the words: how a caring receptionist would sound saying this to this caller right now, in one to three English words of "
        "your own. For pain or worry, sound warm and steady. No laughs, sighs or dramatic sadness there. "
        "Empty for a plain practical answer. Never spoken, and never written in text."))
    text: str = Field(min_length=1, max_length=400, description="Only the words the caller hears.")
    offered_slot_ids: list[str] = Field(default_factory=list, max_length=3)
    unrelated: bool = Field(default=False, description="True only if the caller asked about something that is not health, this hospital or a visit.")


class PreparePhoneBooking(PrepareBooking):
    patient_name: str | None = Field(default=None, max_length=100)
    booking_for: Literal["caller", "someone_else"] | None = None


PHONE_TOOLS = {**MODEL_TOOLS, "find_appointments": ToolContract(
    FindAppointments, "public", "Open slots in one department on dates after the live schedule ends. For any date "
    "inside the live schedule, call reply and offer the times you can already see."), "get_patient_appointments": ToolContract(
    FindVisit, "verified", "Find the visit that the caller already has, to check, move or cancel it. The application asks who they are."), "tell_saved_name": ToolContract(
    NoDetails, "public", "Only if the caller asks which name you have for them. The application says it."), "request_reception_callback": ToolContract(
    NoDetails, "public", "Only if the caller asks that a person from the hospital rings them back."), "prepare_booking": ToolContract(
    PreparePhoneBooking, "verified", "Read the chosen slot back for a spoken yes. Set patient_name only to a name the "
    "caller said for this booking, and booking_for to who will see the doctor."), "reply": ToolContract(
    Reply, "public", "Say this to the caller. List the slot IDs of every open time you offer, in the order you say them.")}
PHONE_CONFIG = GEMINI_CONFIG.model_copy(update={
    "system_instruction": PHONE_PROMPT,
    "tools": [types.Tool(function_declarations=[
        tool for tool in GEMINI_CONFIG.tools[0].function_declarations
        if tool.name not in {"initiate_patient_verification", "get_verification_status", "ask_clarification", "search_doctors",
                             "get_doctor_details", "prepare_booking", "get_patient_appointments"}
    ] + [types.FunctionDeclaration(
        name="find_appointments", description=PHONE_TOOLS["find_appointments"].result,
        parameters_json_schema=FindAppointments.model_json_schema(),
    ), types.FunctionDeclaration(
        name="get_patient_appointments", description=PHONE_TOOLS["get_patient_appointments"].result,
        parameters_json_schema=FindVisit.model_json_schema() | {"required": ["purpose"]},
    ), types.FunctionDeclaration(
        name="tell_saved_name", description=PHONE_TOOLS["tell_saved_name"].result,
        parameters_json_schema=NoDetails.model_json_schema(),
    ), types.FunctionDeclaration(
        name="request_reception_callback", description=PHONE_TOOLS["request_reception_callback"].result,
        parameters_json_schema=NoDetails.model_json_schema(),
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
BOUNDARY = re.compile(r"\b(?:after|before|until|till|past)\s+(1[0-2]|0?[1-9])(?::([0-5]\d))?\s*([ap])\.?\s?m\b", re.I)
NEAREST = re.compile(r"\b(?:closest|nearest|latest|earliest|instead)\b", re.I)
UNAVAILABLE = re.compile(r"\b(?:not|no|taken|full|unavailable|busy|gone|closed?|closes)\b|n['’]t\b", re.I)
# Things only the application may say, or that nobody may say on this line.
FORBIDDEN = re.compile(
    r"\b(?:appointment|visit|booking|you(?:['’]re| are)|i(?:['’]ve| have)|it(?:['’]s| is| has been))\b[^.?!]*"
    r"\b(?:booked|confirmed|cancell?ed|rescheduled|moved)\b|"
    r"\b(?:mg|paracetamol|ibuprofen|dolo|crocin|aspirin|antibiotics?|dosage)\b|₹|\brupees\b|\brs\.?\s*\d|"
    r"\b(?:transfer|connect) you\b|\bcall you back\b|\bsend you\b", re.I)
GOODBYE = re.compile(r"\b(?:bye|goodbye|good night|that's all|that is all|nothing else|see you (?:later|soon|then|again)|(?:talk|speak) to you later|"
                     r"(?:i'm|i am) (?:finished|done)(?! with)|take care(?! of)|hang(?:ing)? up|cut the call)\b")
BOOKING_WISH = re.compile(r"\b(?:book\w*|appointments?|doctors?|visit|check ?up|consult\w*)\b")
DOCTOR_NAME = re.compile(r"\b(?:[Dd]r\.?|[Dd]octor)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)")
REFUSES = re.compile(r"\b(?:no|not|never|without|except|instead of|(?:do|does|did|ca|wo|would|could|is)n't|cannot|dont|cant)\b")  # "But" alone refuses nothing.
ANY_DOCTOR = re.compile(r"\b(?:any|whichever|whoever|some) (?:\w+ )?(?:doctors?|dr|one is (?:fine|okay|ok))\b")
# "Neither works for me", "those are not okay": the times that Mira has just offered.
ASKS_IF_FREE = re.compile(r"\b(?:if|whether)\b.*\b(?:book|take|get|have|come|free|available|open|possible)\b|\b(?:still|is|are) (?:\w+ ){0,3}(?:free|available|open)\b")
ASKS_WHO = re.compile(r"\b(?:who|whom|doctor|dr)\b")
ASKS_WHICH_TIME = re.compile(r"\b(?:what|which|the|that) (?:\w+ )?(?:times?|timings?|slots?|options?)\b|^when (?:is|was) (?:it|that)\b|\b(?:was|is) (?:it|that)\b|\btell me$")
NOT_THE_OFFER = re.compile(r"\b(?:hospital|clinic|open|opens|close|closes|other|another|else|different|more|fees?|cost|parking)\b")
REJECTS_OFFER = re.compile(r"\b(?:neither|none)\b|\b(?:both|those|these|they|it|it's|that|that's|this|times?|slots?)\b(?: \w+){0,4}? (?:not|don't|doesn't|didn't|isn't|aren't|won't|can't|cannot|no)\b"
                           r"(?: \w+){0,2}? (?:works?|working|suits?|suitable|okay|ok|fine|good|possible|convenient|comfortable)\b|"
                           r"\b(?:can't|cannot|don't want to|won't) (?:come|make it|do it)(?: (?:at|on|in))? (?:that|those|these|then)\b")
_LEAD = r"(?:(?:so|hi|hello|yes|yeah|okay|ok|and|well|mira|actually|please|like|sure) )*"
# Nothing but the wish for an appointment. With a problem, a day, a doctor or a person in it, the model answers.
ONLY_BOOKING = re.compile(rf"{_LEAD}(?:i (?:would like|want|need|wanted|wish)|i'd like|can i|could i|i am looking|i'm looking)(?: (?:to|for))?"
                          r"(?: (?:book|make|take|fix|get|have|schedule))?(?: (?:an?|one|my))?(?: doctor'?s?)? (?:appointment|booking)"
                          r"(?: (?:in|at|with) (?:your|the|this) hospital| here)?(?: please)?")
ONLY_DAY = frozenset("so i i'd i'll would like want need prefer can will to visit come see meet her him them the doctor on for in it okay ok yes yeah like please "
                     "maybe and well sure then is fine good works me have make book schedule appointment an tomorrow today day after coming next this only monday tuesday "
                     "wednesday thursday friday saturday sunday".split())
# The hospital is closed at 12:30 AM, so for a visit it is half past noon. When a pain began, it is the middle of the night.
MIDNIGHT = re.compile(r"\b(12(?::[0-5]\d)?)\s*a\.?\s?m\b\.?", re.I)
YES_BOOK = re.compile(r"((?:yes|yeah|yep|ok|okay|sure)[\s,.!]+)+(?:look|hook|brook|boogie|bookie|books|booked)[\s,.!]*", re.I)  # "Yes, book."
# "Okay. Can I book this?" on 28 December 2026 was a yes. Mira asked again, and the caller hung up without a visit.
ASKS_TO_BOOK = re.compile(r"(?:(?:(?:yes|yeah|yep|ok|okay|sure|so|please|then) )*(?:yes|yeah|yep|ok|okay|sure) (?:(?:so|please|then) )?(?:can|could|shall|will) (?:i|you|we)|"
                          r"(?:can|could|will) you) (?:please )?(?:book|confirm)(?: (?:it|this|that|this one|that one|the appointment|this appointment))?(?: for me)?(?: please)?")
# The question with every detail follows, and only that one asks to book. The same question twice sounds like a mistake.
BOOK_THAT = re.compile(r"\b(?:shall|should|can|may) i (?:go ahead and )?book (?:that|it|this)(?: (?:one|time|slot))?(?: for you)?\?\s*$", re.I)
SAYS_IT_SUITS = re.compile(r"\b(?:works?|okay|ok|fine|good|yes|yeah|take|book|suits?|comfortable|convenient|perfect)\b")
ONLY_A_HELLO = re.compile(r"(?:(?:hi|hello|hey|hai|yes|yeah|namaste|mira|madam|ma'am|sir|there|good (?:morning|afternoon|evening)) ?)+")
OR_NOT = re.compile(r"\bor not\b")  # "Is she good or not" asks, and refuses nobody.
MISSED = "Sorry, I missed that. Could you say it once more?"
CLAIMS_NOTE = re.compile(r"\b(?:note|write|pass|let the doctor know|tell the doctor)\b.{0,12}\b(?:that|it|this|down|on)\b|\bnoted\b", re.I)
RANGE_QUESTION = ("Would that work, or is another time better?", "Would one of those work, or is another time better?")
OR_ANOTHER_TIME = re.compile(r"Would that work, or (?:is another time better|what time suits you better)\?$")  # A yes still answers it.
WHICH_SUITS = "Which one suits you?"
# How a question is recognised in the model's own words. The application's own questions are noted where they are asked.
ASKED = {"reason": ASKS_REASON, "how_long": HOW_LONG, "when": re.compile(rf"{ASKS_WHEN.pattern}|or is another time better\?", re.I), "other_doctor": re.compile(r"\binstead\?$")}
# "Hi, Neel Shah. Edwin here.": a name after a greeting speaks to Mira. It doesn't choose that doctor.
GREETED_NAME = re.compile(r"\b(?:hi|hello|hey|thank you|thanks)\W+(?:dr\.? )?\w+(?: \w+)?(?=\s*(?:[.,!?]|$))", re.I)
OTHER_DOCTOR = re.compile(r"\b(?:(?:an)?other|additional|extra|second|alternat(?:e|ive)s?|different|new|change (?:the|my)) "
                          r"(?:(?!times?|slots?|days?|dates?|timings?|appointments?|bookings?|visits?|with|for|from|by|of|the|this|that|my|your|and|or)\w+ ){0,2}"
                          r"(?:doctors?|dr|specialists?|surgeons?|\w+ologists?|p(?:a)?ediatricians?)\b|\b(?:doctors?|someone|anyone|anybody) else\b")
GO_ON = re.compile(r"(?:(?:yes|yeah|yep|okay|ok|sure|no|so|and) )*but")  # "Yes. But": they have more to say.
COMMON_ILLNESS = re.compile(r"\b(?:head ?aches?|head (?:is )?(?:paining|aching|hurting)|fever|feverish|cold|cough\w*|flu|viral|sneez\w*|body (?:pain|ache)|weakness)\b")
# A child, an injury or one part of the body: here the model's choice of department stands.
SPECIALIST = re.compile(r"\b(?:ears?|nose|sinus\w*|throat|tonsils?|skin|rash\w*|itch\w*|heart|chest|breath\w*|eyes?|vision|knees?|back|bones?|joints?|shoulder|legs?|"
                        r"hands?|neck|fits?|seizures?|migraine|numb\w*|paralys\w*|specialists?|ent|cardio\w*|derma\w*|neuro\w*|ortho\w*|ophthal\w*|"
                        r"p(?:a)?ediatr\w*|child\w*|kids?|baby|son|daughter|infant|year old|years old)\b")
DANGLING = re.compile(r"\b(?:one|ones|those|these|that|them|it|either)\b", re.I)
MOVE_IT = re.compile(r"\b(?:shift|move|change|postpone|push) (?:it|that|this)\b")
CHANGE_WISH = re.compile(r"\b(?:shift|move|change|reschedul\w*|postpone|another (?:day|time)|instead|cancel)\b")
WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


DEPARTMENTS = ("cardiology|dermatology|ent|general medicine|general-medicine|neurology|ophthalmology|orthop(?:a)?edics|p(?:a)?ediatrics")
# What a doctor of each department is called. On 30 December 2026 the model called a general doctor "our child doctor".
TITLES = {department: re.compile(rf"(?:{who})", re.I) for department, who in {
    "paediatrics": r"p(?:a)?ediatrician|(?:p(?:a)?ediatrics?|(?:child(?:ren)?|kid|baby)(?:'?s'?)?) (?:doctor|specialist|consultant|physician)",
    "cardiology": r"cardiologist|(?:heart|cardiac|cardiology) (?:doctor|specialist)", "dermatology": r"dermatologist|(?:skin|dermatology) (?:doctor|specialist)",
    "ent": r"ent (?:doctor|specialist)|ear,? nose,? and throat (?:doctor|specialist)", "neurology": r"neurologist|(?:brain|nerve|headache|neurology) (?:doctor|specialist)",
    "ophthalmology": r"ophthalmologist|eye (?:doctor|specialist)", "orthopaedics": r"orthop(?:a)?edic (?:doctor|specialist|surgeon)|bone (?:doctor|specialist)",
    "general medicine": r"general (?:medicine )?(?:doctor|physician|specialist)|family doctor"}.items()}
TITLE = "|".join(rule.pattern for rule in TITLES.values())
# Any English reply of some length has a few of these. A reply in Tamil or Hindi has none, and Mira's voice can't speak it.
ENGLISH = frozenset("a an the i i'm i'll i've you you're your is are was can can't could will would do does don't did have has it it's that that's this to for from "
                    "of on at in with and or but not no yes what when which who how there here please sorry sure okay be me my we our so if".split())


def care_context(text: str) -> tuple[set[str], bool]:
    """Reuse the visit vocabulary for wording only. A denial applies locally, as in 'no fever, but my ear hurts'."""
    current, routine = set(), False
    for clause in re.split(r"[.,?!;]|\b(?:and|but)\b", text, flags=re.I):
        words = re.sub(r"^no (?=(?:my|his|her|it|the|i)\b)", "", clean_reply(clause))  # "No my knee is paining" corrects her.
        if WORRIED.search(words):
            current.add("Worry")
        reported = set(concerns(words))
        if NOT_A_DISCLOSURE.search(words) or ASKS_ABOUT_DOCTORS.search(words):
            routine |= bool(reported)
            continue
        if re.search(r"\b(?:unwell|not feeling well|feel sick|in pain|not well|discomfort)\b", words):
            current.add("Discomfort")
        routine |= bool(reported & ROUTINE_REASONS)
        current |= reported - ROUTINE_REASONS
    return current, routine and not current


def clock_time(value: str) -> str:
    """"09:00" as a person says it: "9:00 AM"."""
    hour, minute = map(int, value.split(":")[:2])
    return f"{hour % 12 or 12}:{minute:02d} {'PM' if hour >= 12 else 'AM'}"


def clock_of(minute: int | None) -> str | None:
    return None if minute is None else f"{minute // 60:02d}:{minute % 60:02d}"


CHOOSES_DAY = re.compile(r"\b(?:book\w*|appointments?|come|visit|instead|change|make it|prefer|can i|could i|available|free|works?|suits?|better)\b")


def wants_other_doctor(words: str) -> bool:
    """ "Any alternate doctor? I don't like this one" asks for another. "I don't want another doctor" does not."""
    return any(not REFUSES.search(re.split(r"\b(?:doctor|dr)\b", " ".join(words[:match.start()].split()[-6:]))[-1]) for match in OTHER_DOCTOR.finditer(words))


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
        when = "" if day == previous else f"{near} " if near else f"on {label} "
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
    "so well um uh hmm mm oh ah and i i'm i'll i'd it it's its is that that's this the a an my me for with at on to of works work "
    "please do book booking go ahead thank you thanks very much all would like want will be am there come can could "
    "appointment slot time doctor dr then now just let's we us said say told tell pm mira sounds course why o'clock "
    # Indian English and simple Hindi: "yes madam", "haan ji", "theek hai, book karo".
    "madam ma'am maam mam ma sir sister brother ha haa hai theek thik teek tik karo kar kardo do dijiye na".split())
POINTING = AGREEING | {"one", "only", "same", "also", "haan", "give", "take", "fix", "confirm", "slot", "timing", "wala", "vaala"}  # Nothing that tells two offered times apart.
# Answers without a single word that means yes.
YES_PHRASE = re.compile(r"\b(?:go (?:ahead|on)|of course|why not|(?:that|it) works|works for me|ha ji|(?:theek|thik|teek|tik) hai|"
                        r"(?:book|do) (?:it|that|this|the|karo|kar)|please (?:do|book)|you can book)\b")
OFFER_QUESTION = re.compile(r"\b(?:book|reserve|confirm|take|go ahead|works?|suits?|okay|ok|fine|like|good)\b")
NOT_AN_OFFER = re.compile(r"\b(?:or|who|which|what|when|how|name|anything else|someone|another|different|appointment for you)\b")
NO_PROBLEM = re.compile(r"\bno (?:problems?|issues?|worries)\b(?! with)")
# "Is it fine", "I'm good, thanks" and "right now" use the same words, but they don't answer the question.
NOT_AN_ANSWER = re.compile(r"^(?:is|are|am|will|would|can|could|should|shall|does|did|have|has|what|which|when|where|who|how)\b"
                           r"|^(?:i'm|i am) (?:\w+ )?(?:fine|good|okay|ok|all right|alright|done)(?: thanks| thank you)?$|\bright now\b")


def agrees(text: str, pending: dict, now: float | None = None) -> bool:
    """A spoken yes to exactly this change: "Yeah, yeah, 11:30 works for me", but never one with a condition or another detail."""
    if confirms(text, pending["operation"]) or pending["operation"] == "book" and (
            YES_BOOK.fullmatch(text.strip()) or ASKS_TO_BOOK.fullmatch(clean_reply(text))):
        return True
    text = re.sub(r"\bwhy not\b", "of course", text, flags=re.I)
    words = " ".join(NO_PROBLEM.sub(" ", clean_reply(text)).split())
    if "?" in text or NEGATION.search(words) or QUALIFICATION.search(words) or NOT_AN_ANSWER.search(words):
        return False
    start = datetime.fromisoformat(pending["slot"]["starts_at"])
    text = MIDNIGHT.sub(r"\1 PM", text)
    spoken = BARE_CLOCK.sub(lambda match: f"{match[0]} {'AM' if 8 <= int(match[1]) <= 11 else 'PM'}", text)
    if any((int(hour) % 12 + (12 if half.lower() == "p" else 0), int(minute or 0)) != (start.hour, start.minute)
           for hour, minute, half in CLOCK.findall(spoken)):
        return False
    said = set(NO_PROBLEM.sub(" ", clean_reply(CLOCK.sub(" ", spoken))).split())
    if pending["operation"] == "cancel" and said & {"book", "booking", "come", "there"}:
        return False  # "Yes, I will come" doesn't agree to a cancellation.
    said -= {"cancel": {"cancel"}, "reschedule": {"move", "shift", "reschedule"}}.get(pending["operation"], set())
    details = {f"{start:%A}".casefold(), f"{start:%B}".casefold(), str(start.day)} | (
        {str(start.hour % 12 or 12)} if start.minute == 0 else set()) | set(clean_reply(pending["slot"]["doctor"]).split())
    if now is not None:
        ahead = (start.date() - datetime.fromtimestamp(now, KOLKATA).date()).days
        details |= {("today", "tomorrow")[ahead]} if ahead in {0, 1} else set()
    return bool(said & YES_WORDS or YES_PHRASE.search(words)) and said <= AGREEING | details


CLOSING = re.compile(r"\b(?:no|nope|nothing|that's all|that is all|that's it|thank you|thanks|goodbye|bye|okay|ok)\b")


def declines_more(words: str) -> bool:
    """ "No. No. Yeah. Nothing." after "Anything else?", but never "yes" alone, which means they want something."""
    words = re.sub(r"^(?:(?:so|um|uh|hmm|oh|well) )+(?=no\b|nope\b|nothing\b|that's\b|thank)", "", words)  # "So no. No. No."
    return bool(CLOSING.search(words) and re.fullmatch(
        r"(?:(?:no|nope|yeah|yes|okay|ok|fine|great|good|that's all|that is all|that's it|nothing else|nothing(?: more)?|"
        r"thank you|thanks|goodbye|bye|so much|very much|have a (?:good|nice) day)\s*)+", words)
        and not re.fullmatch(r"(?:(?:yeah|yes|okay|ok|fine|great|good)\s*)*(?:yeah|yes)(?:\s+(?:yeah|yes|okay|ok|fine|great|good))*", words))


def spoken_question(reply: str) -> str:
    questions = re.findall(r"[^.?!]+\?", reply)
    return questions[-1].strip() if questions else ""


def patient_name(text: str) -> str | None:
    text = re.sub(rf"^{LEAD_IN}(?:(?:{NAME_PREFIX}|it's|it is|name is)\s+)?", "", text.strip(), flags=re.I)
    text = " ".join(normalize("NFKC", text).strip(" .,!?'").split())
    parts = re.split(r"[\s.-]+", text.replace("'", "").replace("’", ""))
    if NOT_A_WORD_FOR_ONE.search(text):
        return None  # On 28 December 2026 Mira said "Hi I'm!".
    if len(parts) >= 3 and all(len(part) == 1 and part.isalpha() for part in parts):
        return "".join(parts).capitalize()  # "M E E N A"
    return text if 2 <= len(text) <= 100 and len(parts) <= 6 and all(part.isalpha() for part in parts) and not (
        NOT_NAME.search(text) or NOT_A_PERSON.search(text) or NEVER_IN_A_NAME.search(text) or PROBLEM.search(text.casefold())
        or re.match(r"I [a-z]{2,}", text)) else None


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


def spoken_name(text: str, *, alone: bool = False) -> str | None:
    """The last name in "My name is Isha. Sorry, my name is Kishore." With `alone`, also a name without an introduction."""
    if found := [name for match in NAME_SAID.finditer(text) if (name := patient_name(match[1]))]:
        return found[-1]
    parts = [part.strip() for part in re.split(r"[.!?;,]+(?:\s+|$)", text) if alone and part.strip()]
    return next((name for part in reversed(parts) if len(part.split()) <= 3 and (name := patient_name(part))), None)


def corrected_name(text: str, wrong: str | None) -> str | None:
    """The right name in "My name is Kishore, not Isha", when the caller asks for nothing else."""
    old = clean_reply(wrong or "").split()
    about_name = bool(NAME_GIVEN.search(text) or set(old) & set(clean_reply(text).split()))
    found = [name for match in NAME_CORRECTED.finditer(text) if (name := patient_name(match[1])) and (
        NAME_GIVEN.match(match[0]) or (about_name and name[0].isupper()))]  # "I'm busy" is not a name.
    if old and (plain := re.match(rf"\s*{LEAD_IN}([^,.!?;]+?),?\s+not {re.escape(first_name(wrong))}\b", text, re.I)):
        found += filter(None, [patient_name(plain[1])])
    found = [name for name in found if clean_reply(name).split() != old]
    if not found or "?" in text or set(clean_reply(text).split()) - ABOUT_THE_NAME - set(old) - set(clean_reply(found[-1]).split()):
        return None
    return found[-1]


def agrees_simply(words: str) -> bool:
    return bool(re.fullmatch(r"(?:(?:yes|yeah|yep|yup|haan|ha|ok|okay|right|correct|that's|that is|it's|it is|it|is|please|exactly) ?)+", words))


# "Hi Mira" is written "Hi, Meera", like Dr Meera Kulkarni. "Hi, Meera here" can be a caller's own name.
SAID_MIRA = re.compile(r"^((?:(?:hi|hello|hey|namaste|yes|yeah|ok|okay|so|thanks|thank you|good (?:morning|afternoon|evening))[\s,.!]+)+)"
                       r"(?:meera|meira|mirra|meara|myra|mera|mirror)\b(?!\s+(?:here|speaking|this side|kulkarni|from|and i|is)\b)", re.I)

# "Yeah. You can, Meera." is a yes to Mira, and no new name for the booking. "My name is, Meera" and "for Meera" stay names.
YES_MIRA = re.compile(r"^((?:(?:yes|yeah|yep|yup|ya|haan|ji|sure|okay|ok|please|you|can|go|ahead|do|book|confirm|it|that|that's|is|fine|good|right|correct|"
                      r"no|nothing|thanks|thank|so|much)[\s,.!]+)+)(?:meera|meira|mirra|meara|myra|mera|mirror)(?=[\s.!]*$)", re.I)


def plain_introduction(text: str) -> str:
    text = SAID_MIRA.sub(r"\1Mira", text or "", count=1)
    if (called := YES_MIRA.match(text)) and not re.search(r"\bis[\s,.]*$", called[1], re.I):  # "Yeah, it is Meera" answers "Who is it for?"
        text = f"{called[1]}Mira{text[called.end():]}"
    return INDIAN_INTRO.sub(lambda match: re.sub(
        r"(?:i'm|i am|it's|this is)[\s.,…]+$", "", match[1], flags=re.I) + f"This is {match[2] or match[3]}", text or "", count=1)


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
    hospital = "Apollo Hospital"
    ends_at: float | None = None
    plan_timeouts = (2.5, 6.5)  # A second request costs the caller less than a long silence.
    slow_after = 3.5
    on_slow: Callable[[], Awaitable[None]] | None = None  # Says "One moment, please."

    def __init__(self, repo: MiraPhoneRepository, call: Document):
        super().__init__(repo, call["owner"], call["id"])
        self.repo: MiraPhoneRepository = repo
        self.caller = call.get("caller_number")
        self.name: str | None = None
        self.known: str | None = None  # The saved name for this number: a convenience, not verification.
        self.contact: str | None = None  # A name clearly given as the caller's own, safe to save without a booking.
        self.for_someone_else = False
        self.doctor_attempts = 0  # Wrong doctors, days or times given for a visit. Two close it for this call.
        self.visit_days: frozenset[date] = frozenset()  # The day and time of the visit they say they have.
        self.visit_time: int | None = None
        self.proved_day: str | None = None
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
        self.calendar: list[dict] = []  # Every open time, also on days the model was not shown.
        self.openings: dict[str, dict] = {}  # Open times the model was shown, by the ID it was given.
        self.doctor_names: set[str] = set()
        self.checks = 0
        self.can_transfer = bool(call.get("transfer_number"))
        self.last_reply = ""
        self.side_question = False  # They asked something at the readback, but refused nothing.
        self.booked_visit: str | None = None  # What was booked on this call. The caller has just heard it.
        self.visit: dict | None = None  # The same visit, as a slot.
        self.asked_more = False  # "Anything else?" was asked, and nothing was booked or changed since.
        self.off_topic = 0  # Unrelated questions in a row.
        self.question: Question | None = None  # What the last reply asked.
        self.offer: Offer | None = None  # The times that wait for an answer.
        self.said_id = self.heard_id = 0  # The last reply that was spoken, and the last one that was played to its end.
        self.asked_which = False
        self.open_offer = ""  # The offer that still waits for an answer, after a reply that did not ask again.
        self.farewell = False  # Mira's last words were a goodbye.
        self.unconfirmed = False  # The caller talked over "Your appointment is confirmed".
        self.wish = Wish()  # The time and day in the latest turn.
        self.asked = Wish()  # The same for the whole call, until something is booked.
        self.refused_slots: set[str] = set()  # Times the caller turned down by name: "I don't want 11 AM".
        self.planning = False  # The model is choosing. The application's own steps were already checked.
        self.said_slots: set[str] = set()  # Every time that Mira offered on this call.
        self.refused_dates: set[date] = set()
        self.talk_doctor: str | None = None  # The doctor they are discussing. Another one needs the caller's agreement.
        self.wants_colleague = False  # They asked for another doctor, and no other doctor was offered yet.
        self.heard_replies: set[str] = set()  # What Mira already said on this call. The same offer is not said again and again.
        self.cut_replies: set[str] = set()
        self.heard_before = False  # The last reply was a repetition, so talking over it still answers it.
        self.any_doctor = False  # They asked for another doctor, or said that any doctor is fine.
        self.rejected_now = False  # This turn turned down what was offered, without naming a better time.
        self.dropped_slot: str | None = None  # A plain "no" at the readback, which may also be about the name.
        self.visit_words: list[tuple[str, bool]] = []  # What the caller said since the last booking, for the doctor's note.
        self.visit_reason: str | None = None  # The reason saved with the booking they just made.
        self.refused_readback = False
        self.wanted_day: str | None = None
        self.wanted = Wish()  # The new time named with "change my appointment", until the visit is found.
        self.said_readback: str | None = None  # The last readback that she began to say.
        self.heard_readback: str | None = None  # The last readback that was played to its end.
        self.own_name: str | None = None  # The caller's own name while they book for somebody else.
        self.failures = 0  # Model failures in a row.
        self.emergency_check: bool | None = None  # None until asked, then whether the answer is awaited.
        self.bleeding_check: bool | None = None  # The same, for "a little bleeding".
        self.headache_check: bool | None = None  # The same, for a severe headache.
        self.feeling = ""  # How the latest reply sounds, in the model's own words. Only an expressive voice uses it.
        self.suggested: frozenset[str] = frozenset()  # The open times that the model chose this turn.
        self.not_spoken = ""  # What the fact check removed from the latest reply, for the private call files.

    asked_to_repeat = False
    ask_reason = False  # Ask once what the visit is about, if nobody said it before the booking. The telephone line does.
    reason_asked = False
    held_slot: str | None = None  # The time they chose before they answered something else than the reason.
    ask_when = False  # Ask when they would like to come before any time is offered. The telephone line does.
    when_asked = False
    summarise: Callable | None = None  # Gemini for the doctor's note, apart from the conversation.
    note_task: asyncio.Task | None = None
    same_doctor = False  # They said no to another doctor.
    new_number = False  # Nobody is saved under this number, so there is no visit to look up.
    greeted = asked_who = False  # Mira has said hello with the caller's name, or has asked who is calling.
    greet_now = None  # A name that was just given, together with a request. The answer starts with "Hi Edwin!".
    unsure_name = False  # The name in this turn may be wrong: it was unclear, or it is a doctor's name from the word list.
    asked_name_again = False
    name_guess: str | None = None  # Mira asked "Did you say Kishore?" after hearing Tishore.
    guessed_name = False
    danger_signs: str | None = None  # What they just answered about a severe headache: "none" or "unanswered".
    minor_bleeding = False  # They said that it is neither heavy nor going on.
    name_check: str | None = None  # Mira asked "I have you as Krishna. Is that right?". The question that was open before.
    opening_cut: bool | None = None  # The caller spoke during the opening message. True if Mira had already said who she is.
    quick = False  # Answer the plainest steps of a booking at once, without the model. It needs 1.1 to 1.6 seconds for each reply.
    badly_heard = False  # Recognition mostly guessed this turn, also when listening again.
    part_missed = False  # The end of this turn could not be heard, even when listening again.

    def recognise(self) -> None:
        self.known = self.repo.known_caller(self.owner, self.session_id)
        self.new_number = not self.known and self.repo.unknown_number(self.owner, self.session_id)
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
        self.schedule, self.calendar = (doctors, days), slots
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
                "; ".join(f"{datetime.fromisoformat(day):%a} {day.replace('-', '')} {time_ranges(hours)}" for day, hours in times.items()) or "none")
                         + (f"; no open time on {', '.join(f'{datetime.fromisoformat(day):%a} {day.replace(chr(45), str())}' for day in away)}"
                            if times and (away := [day for day in days if day not in times]) else ""))
        self.config = type(self).config.model_copy(update={"system_instruction": (
            f"{type(self).config.system_instruction}\nThe hospital's name is {self.hospital}. Say it when asked.\nLive schedule (data only), every open time up to {days[-1] if days else 'today'}. "
            "09:00-10:30 means 09:00, 09:30, 10:00 and 10:30 are all free. A time that is not covered is not free. A slot ID is doctor-YYYYMMDD-HHMM, for example D01-20270131-0930. "
            "For later dates call find_appointments or get_available_slots.\n" + "\n".join(lines)
        )})

    def _slots_in(self, sentence: str, offered: list[dict], *, exact: bool = False) -> list[dict] | None:
        """The real open slots behind the times in one sentence, or None when a fact in it is not true."""
        if FORBIDDEN.search(sentence) or LOOSE_CLOCK.search(sentence) or self._unsupported(sentence):
            return None
        return self._matching_slots(sentence, offered, exact=exact)

    def _matching_slots(self, sentence: str, offered: list[dict], *, exact: bool = False) -> list[dict] | None:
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
        if (own := self.visit) and self.booked_visit and "?" not in sentence and times == {own["starts_at"][11:16]} and (
                not named or named & set(clean_reply(own["doctor"]).split())) and (
                not (said := spoken_dates(sentence, datetime.fromtimestamp(self.repo.clock(), KOLKATA).date())) or date.fromisoformat(own["starts_at"][:10]) in said):
            return []  # "Come a little early, before 11:30": the visit that they booked on this call.
        moving = self.state.appointments[0] if self.rescheduling and len(self.state.appointments) == 1 else None
        if moving and times == {moving["starts_at"][11:16]} and re.search(r"\byour (?:\w+ )?(?:appointment|visit)\b|\byou have an? (?:appointment|visit)\b", sentence, re.I) and (
                not named or named & set(clean_reply(moving["doctor"]).split())):
            return []  # The visit that they are moving. This offers nothing.
        today = datetime.fromtimestamp(self.repo.clock(), KOLKATA).date()
        days = set(re.findall("|".join(WEEKDAYS), sentence)) | {
            f"{today + timedelta(days=ahead):%A}" for ahead, word in enumerate(("today", "tomorrow"))
            if re.search(rf"\b{word}\b", sentence, re.I)}

        dates = spoken_dates(sentence, today) or set()
        exact_day = bool(dates and re.search(rf"\b(?:{'|'.join(MONTHS)})\b", sentence, re.I))  # "Monday 4 January", not just "Monday".

        def fits(slot: dict) -> bool:
            if exact_day and date.fromisoformat(slot["starts_at"][:10]) not in dates:
                return False
            return slot["starts_at"][11:16] in times and (
                not days or f"{datetime.fromisoformat(slot['starts_at']):%A}" in days) and (
                not named or bool(named & set(clean_reply(slot["doctor"]).split())))

        # Only a clear day can point outside the days the model was shown.
        later = [slot for slot in self.calendar if date.fromisoformat(slot["starts_at"][:10]) in dates]
        # Prefer the slots listed with the reply, then those already discussed, then the doctor and day in the sentence.
        own = [slot for slot in self.openings.values() if moving and not named and slot["doctor_id"] == moving["doctor_id"]]
        for pool in (offered, self.state.slots, *((own,) if own and days else ()), *(
                (sorted(self.openings.values(), key=lambda slot: slot["starts_at"]), later) if named and not exact else ())):
            found = list({slot["starts_at"][11:16]: slot for slot in reversed([slot for slot in pool if fits(slot)])}.values()
                         if pool is not offered else filter(fits, pool))
            if {slot["starts_at"][11:16] for slot in found} == times:
                return found
        return None

    def _said(self) -> str:
        """Everything the caller said on this call."""
        return " ".join([self.planned_text or "", *(part.text or "" for turn in self.state.history for content in turn
                                                    if content.role == "user" for part in content.parts or [])])

    def _unsupported(self, sentence: str) -> str | None:
        return unsupported(sentence, self._said(), booked=self.booking_completed or bool(self.state.appointments))

    def _claimed_slot(self, dropped: list[str], found: list[dict]) -> dict | None:
        """The one open time that Mira was about to call booked, although nothing is saved."""
        if self.rescheduling or self.state.appointments:
            return None
        for sentence in filter(claims_booking, dropped):
            slots = self._matching_slots(sentence, found)
            if slots == [] and not UNAVAILABLE.search(sentence):
                slots = found or self.state.slots  # "You're all set" names no time.
            if slots and len(slots) == 1:
                return slots[0]
        return None

    def _right_names(self, text: str) -> str:
        """"Dr Nisha Malhotra" is two doctors in one name. The first name says who was meant, if only one doctor has it."""
        def right(match: re.Match) -> str:
            said = clean_reply(match[1]).split()
            names = [clean_reply(row["name"]).split() for row in self.schedule[0]]
            if len(said) < 2 or not set(said) <= self.doctor_names or any(set(said) <= set(name) for name in names):
                return match[0]
            meant = [row["name"] for row, name in zip(self.schedule[0], names, strict=True) if said[0] in name]
            return meant[0] if len(meant) == 1 else match[0]
        return DOCTOR_NAME.sub(right, text)

    def _keep_her_words(self, words: str, result: dict, reply: str) -> tuple[dict, str, bool]:
        """The application changed her reply. Keep her honest "I don't know", and say whether any of her own words are left."""
        own = [sentence for sentence in re.split(r"(?<=[.?!])(?<!\bDr\.)\s+(?=[A-Z])", words) if len(sentence.split()) > 2]
        if self._caller_asked() and result.get("outcome") != "off_topic" and not re.search(r"\b(?:don't|do not) (?:have|know)\b|\bnot sure\b", reply, re.I):
            honest = next((sentence for sentence in own if re.search(r"\b(?:don't|do not) (?:have|know)\b|\bnot sure\b", sentence, re.I)
                           and "?" not in sentence and not CLOCK.search(sentence) and not DOCTOR_NAME.search(sentence) and not self._unsupported(sentence)), None)
            if honest:
                reply = f"{honest} {reply}"
                result = result | {"spoken": reply}
        return result, reply, any(sentence in reply for sentence in own)

    def _reply(self, args: dict) -> tuple[dict, str]:
        text = " ".join(args["text"].split())
        text = SECOND_GREETING.sub("", text) or text  # She already said hello when she picked up.
        text = self._right_names(self._natural(text))
        self.suggested = frozenset(args["offered_slot_ids"])
        if self.badly_heard and CLAIMS_NOTE.search(text):
            self.not_spoken = text  # "no stain also" on 31 December 2026: "I'll note that down for the doctor."
            return {"intent": "reply", "outcome": "not_understood", "spoken": MISSED}, MISSED
        if args.get("unrelated") and not relevant(asked := clean_reply(self.planned_text or "")) and not (
                self.wish.names_time or self.wish.days and not SIDE_QUESTION.search(asked) and len(asked.split()) <= 3):
            self.not_spoken = text
            waiting = self.refused_readback and self.side_question and len(self.state.slots) == 1 and not self.rescheduling and self.off_topic < 2
            turn = self._only_hospital()
            if waiting:
                result, _ = self._execute("prepare_booking", {"slot_id": self.state.slots[0]["id"]})
                if proposal := result.get("proposal"):
                    again = self.repeat(proposal)
                    return {"intent": "prepare_booking"} | result | {"proposal": again.pending}, f"{ONLY_HOSPITAL[self.off_topic - 1]} {again.reply.removeprefix(NOT_CAUGHT)}"
            return {"intent": turn.intent, "outcome": "off_topic", "spoken": turn.reply}, turn.reply
        later = {slot["id"]: slot for slot in self.calendar}  # Days after the ones the model was shown.
        offered = [slot for key in args["offered_slot_ids"] if (slot := self.openings.get(key) or later.get(key))]
        kept, found, dropped, reasons, plain = [], list(offered), [], [], []
        for sentence in re.split(r"(?<=[.?!])(?<!\bDr\.)\s+(?=[A-Z])", text):
            if wrong := self._wrong_availability(sentence, text, offered):
                if not wrong[1]:
                    self.not_spoken = text
                    return self._say_offer(*self._other_times())
                if self.planning and self._switches_doctor(wrong[1]):
                    self.not_spoken = text
                    return self._say_offer(*self._other_times())  # Another doctor needs their yes first.
                return self._corrected(*wrong, plain, text)
            # "11 AM is taken, but 11:30 AM is free" says two things. Each must be true.
            said = re.split(r",?\s+but\s+", sentence)
            parts = [self._slots_in(part, found, exact=len(offered) < len(args["offered_slot_ids"])) for part in said]
            if any(part is None for part in parts):
                dropped.append(sentence)
                reasons += map(self._unsupported, said)
                if len(said) > 1 and parts[0] == [] and "?" not in said[0] and "comfort" in reasons:
                    kept.append(f"{said[0].rstrip(' ,')}.")  # "I understand you're scared, but fever is common": the kind half stays.
                    plain.append(kept[-1])
                continue
            if dropped and sentence.endswith("?") and DANGLING.search(sentence):
                continue  # "Would one of those suit you?" means nothing without the sentence before it.
            kept.append(sentence)
            if not any(parts) and "?" not in sentence and not CLOCK.search(sentence):
                plain.append(sentence)
            found += [slot for part in parts for slot in part if slot not in found]
        # "After 10:00 AM, at 10:30" offers 10:30 only: a limit is not an offer.
        limits = {f"{int(hour) % 12 + 12 * (half.lower() == 'p'):02d}:{minute or '00'}" for hour, minute, half in BOUNDARY.findall(text)}
        if offered and limits:
            found = [slot for slot in found if slot in offered or slot["starts_at"][11:16] not in limits]
        if len({slot["doctor_id"] for slot in found}) > 1 and (named := self._named_doctors(text)):
            # The model listed a skin doctor's 9:30 beside "Dr Dev Malhotra has 9:30 AM". Nobody heard that name, so it is no offer.
            aloud = {slot["starts_at"] for slot in found if slot["doctor_id"] in named}
            found = [slot for slot in found if slot["doctor_id"] in named or slot["starts_at"] not in aloud]
            offered = [slot for slot in offered if slot in found]
        if slot := self._claimed_slot(dropped, found):
            # The model thinks the caller has chosen. Nothing is saved yet, so ask the real booking question instead.
            self._record("reply", "unsupported")
            self.not_spoken = " ".join(dropped)
            self.state.slots = [slot]
            result, reply = self._execute("prepare_booking", {"slot_id": slot["id"]})
            return {"intent": "prepare_booking"} | result, reply
        if dropped and not found and not offered and self.planning and (real := self._real_times(" ".join(dropped))):
            self._record("reply", "unsupported")
            self.not_spoken = text
            return self._say_offer(*real)
        if not found and ASKS_WHEN.search(text) and (known := self._already_said()):
            self.not_spoken = text
            return known
        if self._must_ask_when(found):
            self.not_spoken = text
            return self._ask_when(found, plain, text)
        if (not found and self.planning and not self.talk_doctor and ASKS_WHEN.search(text) and len(named := self._named_doctors(text)) == 1
                and self._doctor(next(iter(named))).get("department") not in {"General Medicine", "Paediatrics"} and self._needs_family_doctor()
                and (slot := next((slot for slot in self.calendar if slot["doctor_id"] in named), None))):
            self.not_spoken = text  # "Dr Aditi Narang in neurology can see you. When would you like to come?" for a plain headache.
            return self._ask_when([slot], plain, text)
        if (found and self.planning and self.wants_colleague and not self.rescheduling and {slot["doctor_id"] for slot in found} == {self.talk_doctor}
                and (colleague := self._colleague_times()) and colleague[1] not in self.heard_replies):
            self.not_spoken = text  # They asked for another doctor, and these are the same doctor's times again.
            return self._say_offer(*colleague)
        told_latest = any("The latest is with" in reply for reply in self.heard_replies)
        if self.planning and (not found or (self.wish.times or told_latest and self.wish.after is not None) and not any(self.wish.accepts_time(minutes(slot)) for slot in found)) and (latest := self._never_that_late()):
            self.not_spoken = text
            return self._say_offer(*latest)
        if found and self.planning and (better := self._family_doctor_first(found, text) or self._another_time(found) or self._chosen_doctor(text, found)
                                            or self._against_preferences(" ".join(kept), found)):
            self.not_spoken = text
            return self._say_offer(*better)
        if found and self.planning and not self._model_heard_a_refusal(found) and (
                self.wish.names_time or self.wish.days or self.wish.refused_days) and not any(
                self._fits(slot, self.wish) for slot in found):
            instead = self._asked_instead(found[0], offered=True)
            if instead and (any(self._fits(slot, self.wish) for slot in instead[0]["slots"]) or not any(
                    UNAVAILABLE.search(sentence) or NEAREST.search(sentence) for sentence in kept)):
                self.not_spoken = text  # The time they asked for comes first, or an honest word that it isn't free.
                return self._say_offer(*instead)
        if found and self.planning and not self.rescheduling and not self._model_heard_a_refusal(found):
            exact = [slot for slot in found if minutes(slot) in self.wish.times and self._fits(slot, self._whole_wish())]
            if len(self.wish.times) == 1 and len(exact) == 1 and len(found) > 1 and self._whole_wish().days and not self.state.appointments:
                self.not_spoken = text
                return self._say_offer({"slots": exact}, self._offer(exact))  # They already chose: ask the final question.
            if " ".join(kept) in self.heard_replies and not set(clean_reply(self.planned_text or "").split()) & YES_WORDS:
                self.not_spoken = text  # They heard exactly this, and it was no answer for them.
                return self._say_offer(*self._other_times())
        if found:
            self.state.slots = found[:3]
            self.state.selected_slot = self.state.selected_doctor = None
        text = " ".join(kept)
        if not found and not self.talk_doctor and ASKS_WHEN.search(text) and len(named := self._named_doctors(text)) == 1:
            self.talk_doctor = next(iter(named))  # "Dr Tara Sen can see you. When would you like to come?"
        self.not_spoken = " ".join(dropped)
        if dropped:
            self._record("reply", "unsupported")
            # An honest answer in place of an invented one, so that the caller's question is not ignored.
            about_times = offered and (self.wish.names_time or self.wish.days or self.wish.after is not None or self.wish.before is not None
                                       or REFUSES.search(clean_reply(self.planned_text or "")))
            honest = next(filter(None, (REPLACEMENT.get(reason or "") for reason in reasons)), "")
            if not about_times and honest and not (
                    "don't have" in honest and re.search(r"\b(?:don't|do not) (?:have|know)\b|\bcan't\b", text)):
                text = f"{honest} {text}".strip()
            if offered:  # Say the times that are really free, in place of the sentence that was wrong.
                text = f"{text} I can offer {spoken_slots(speaking_order(offered[:3]), self.repo.clock(), doctors=True)}. Would that work?".strip()
            elif self.booked_visit and not self.talk_doctor and not self.action:
                text = f"{text} Your visit is with {self.booked_visit}.".strip()
            elif "?" not in text and not (honest and self._caller_asked()) and not (self.refused_readback and self.side_question and len(self.state.slots) == 1):
                text = f"{text} {self._next_question()}".strip()
        if not dropped:
            if all(slot["id"] in self.said_slots for slot in found):  # Another day is a new offer, also at the same hour.
                text = self._asked_already(text)
            text = self._ask_for_hours(text, found)
            if found and self.offer and "?" not in text and self._caller_asked() and {slot["id"] for slot in found} < self.offer.ids:
                self.state.slots = list(self.offer.slots)  # "What was the second time?" is answered, and both times stay on offer.
        if (GOODBYE.search(said := clean_reply(self.planned_text or "")) or re.search(r"\b(?:good)?bye\b|\bhave a (?:good|nice|great|lovely) (?:day|evening)\b", text, re.I) or (
                self.booking_completed and declines_more(said))) and "?" not in text:
            return {"intent": "phone_goodbye"}, text
        same = len(self.state.slots) == 1 and all(slot["id"] == self.state.slots[0]["id"] for slot in found)
        if self.refused_readback and self.side_question and self.planning and same:
            text = HELP_QUESTION.sub("", text).strip() or text  # The open question is the booking, not "anything else?".
        if (self.refused_readback and self.side_question and self.planning and same and text and "?" not in text and not self.action
                and not self.rescheduling and len(self.state.slots) == 1 and not re.search(r"\b(?:later|call back|cancel)\b", said)):
            # The answer to a side question. The booking they were about to confirm is still waiting for a yes or no.
            result, reply = self._execute("prepare_booking", {"slot_id": self.state.slots[0]["id"]})
            if waiting := result.get("proposal"):
                again = self.repeat(waiting)
                if not SIDE_QUESTION.search(said):
                    again.reply = again.pending["readback"]  # It was no question, so say the name, the doctor and the time once more.
                return {"intent": "prepare_booking"} | result | {"proposal": again.pending}, f"{text} {again.reply.removeprefix(NOT_CAUGHT)}"
        if len(self.state.slots) == 1 and not self.rescheduling and not self.refused_readback:
            text = BOOK_THAT.sub("Is that time okay?", text)
        return ({"intent": "reply"} if not dropped else {"intent": "reply", "outcome": "unsupported", "spoken": text}), text

    def _with_care(self, text: str, *, unwell: bool = False) -> str:
        """Keep the model's own acknowledgement. Fill a bare question only for a newly reported concern."""
        opening, rest = "", text
        while match := CARE_OPENING.match(rest.replace("’", "'")):  # One kind sentence is enough. "That sounds tiring" fits better than "sorry".
            if not opening or re.search(r"\b(?:sounds|must be)\b", match[0], re.I):
                opening = match[0]
            rest = rest[match.end():]
        if CARE_WORDS.search(rest.replace("’", "'")):  # Her words about this patient say more than a generic one.
            self.sympathised = True
            return rest
        text = opening + rest
        bare = (HOW_LONG.fullmatch(text) or ASKS_WHEN.match(text) or ASKS_REASON.match(text)
                or text.startswith("Dr ") or CLOCK.match(text) and UNAVAILABLE.search(text)
                or re.match(r"^(?:are you experiencing|do you have|any) (?:any )?other\b", text, re.I))
        if not (opening or unwell or bare):
            return text

        said = self.planned_text or ""
        told, routine = care_context(said)
        if not unwell and not told - {"Worry"} and not told_reason(self.visit_words):
            told = set()  # "I'm worried I will be late" is no illness.
        new = set(told)
        if self.sympathised:
            for previous, _ in self.visit_words[:-1]:
                new -= care_context(previous)[0]
        if routine:
            self.feeling = "" if opening else self.feeling
            return rest
        if self.sympathised and not new and not self.barged_in:
            # The same problem again, how long it has lasted, or a time. For anything else, like a loss, her words stay.
            answers = told or self._asked("how_long") and duration(said, asked=True) or len(said.split()) <= 8 and (self.wish.names_time or self.wish.days)
            return rest if answers else text
        if opening and not (new and any(clean_reply(opening) in clean_reply(old) for old in self.heard_replies)):
            self.sympathised = True
            return text
        if not new and not unwell:
            return text
        if "Worry" in new:
            lead = "I can see why you're worried."
        elif self.sympathised:  # A different concern deserves its own words, even if the model repeats the same apology.
            repeated = any("sounds uncomfortable" in old.lower() for old in self.heard_replies)
            lead = "Thanks for telling me." if repeated else "That sounds uncomfortable."
        else:
            lead = "I'm sorry you're feeling unwell." if unwell and not self.for_someone_else else "I'm sorry to hear that."
        self.sympathised = True
        return f"{lead} {rest}"

    # ------------------------------------------------------------ What the caller asked for

    def _natural(self, text: str) -> str:
        """A person at the desk says hello once, does not introduce herself again, and does not talk about being a machine unless asked."""
        said = clean_reply(self.planned_text or "")
        if not ASKS_WHO.search(said):
            text = MACHINE_SENTENCE.sub("", text).strip() or "How can I help you?"
        if (hello := LATER_HELLO.match(text)) and not (hello["who"] and ASKS_PLACE.search(said)):
            rest = text[hello.end():]
            first = len(self.state.history) == 0 and GREETING_WORDS.search(said) and not self.greet_now
            text = f"{'Hi! ' if first else ''}{rest[:1].upper()}{rest[1:]}"
        for row in self.schedule[0]:  # A doctor is only ever in their own department.
            text = re.sub(rf"({re.escape(row['name'])},? (?:is |who is |also )*(?:in|from) (?:our |the )?)({DEPARTMENTS})\b",
                          lambda match, own=row["department"]: match[0] if own.casefold() == match[2].casefold().replace("-", " ")
                          else match[1] + own.casefold(), text, flags=re.I)
            own = row["department"].casefold()
            fits = lambda title, own=own: own not in TITLES or TITLES[own].fullmatch(title)
            text = re.sub(rf"({re.escape(row['name'])}(?:,| is| who is|, who is)) (?:(?:a|an|our|the) )?({TITLE})(?: (?:in|from) (?:our |the )?(?:{DEPARTMENTS}))?\b",
                          lambda match: match[0] if fits(match[2]) else f"{match[1]} in {own}", text, flags=re.I)
            text = re.sub(rf"\b(?:a|an|our|the) ({TITLE}),? ({re.escape(row['name'])})\b",
                          lambda match: match[0] if fits(match[1]) else match[2], text, flags=re.I)
        if len(words := clean_reply(text).split()) >= 5 and sum(word in ENGLISH for word in words) * 10 < len(words):
            self._record("reply", "not_english")
            text = self._next_question()
        if HOW_CAN_I_HELP.search(text) and HOW_CAN_I_HELP.search(self.last_reply) and "recorded" not in self.last_reply:
            text = HOW_CAN_I_HELP.sub("What can I do for you?", text)
        return text

    def _say_hello(self, name: str) -> str:
        """ "Hi Edwin!" the first time. If they were already greeted by name, or were asked for it, a thank you."""
        name = first_name(name)
        known = self.greeted or self.known and phone_name_key(first_name(self.known)) == phone_name_key(name)
        self.greeted = True
        return f"Thank you, {name}." if known else f"Hi {name}!"

    def _hear_visit_time(self, text: str) -> None:
        """Keep the day and time they give for a visit they already have. It can prove who they are, like the doctor's name."""
        words = clean_reply(text)
        if self.awaiting != "doctor" and (not re.search(r"\b(?:appointments?|bookings?|visits?)\b", words) or RESCHEDULE.search(words)
                                          or MOVE_IT.search(words) or NEW_BOOKING.search(words)):
            return  # "Move it to Friday at 10" names the new time, and not the one they have.
        if self.awaiting == "doctor":
            text = BARE_HOUR.sub(r"\1at \2", text.strip())
        days, time = read_visit_time(text, datetime.fromtimestamp(self.repo.clock(), KOLKATA).date())
        self.visit_days = days or self.visit_days
        self.visit_time = self.visit_time if time is None else time

    def _knows_visit_time(self) -> bool:
        """The day and time together must be those of one of their visits. A wrong pair counts as a wrong guess."""
        if not self.visit_days or self.visit_time is None:
            return False
        clock = f"{self.visit_time // 60:02d}:{self.visit_time % 60:02d}"
        moments = {f"{day}T{clock}" for day in self.visit_days}
        proved = self.repo.verify_phone(self.owner, self.session_id, self.name or self.known, moments=moments)
        if proved:
            visits = self.repo.appointments(self.owner, self.session_id)
            self.proved_day = next(row["starts_at"][:10] for row in visits if row["starts_at"][:16] in moments)
            self.asked = Wish()  # It was the time of the old visit, and not a wish for a new one.
        else:
            self.doctor_attempts += 1
        self.visit_days, self.visit_time = frozenset(), None
        return proved

    def _second_proof(self, text: str, words: str) -> MiraTurn:
        """The doctor's name, or the day and time of the visit. Never says which part was wrong, and never repeats one question."""
        if set(words.split()) & (self.doctor_names - {"dr"}):
            if self.repo.verify_phone(self.owner, self.session_id, self.name or self.known, text):
                return self._resume()
            self.doctor_attempts += 1
            self.visit_days, self.visit_time = frozenset(), None
        elif self.visit_days and self.visit_time is not None:
            if self._knows_visit_time():
                return self._resume()
        else:
            self.attempts += 1
            if self.attempts >= 3:
                return self._visit_stays_closed()
            if self.visit_days:
                return MiraTurn("And what time is your appointment?", "phone_identity")
            if self.visit_time is not None:
                return MiraTurn("And which day is your appointment?", "phone_identity")
            if self.attempts == 2:
                return MiraTurn(VISIT_HINT, "phone_identity")
            return MiraTurn("Sorry, I didn't catch that. What day and time is your appointment? "
                            "You can also tell me the doctor's name.", "phone_identity")
        if self.doctor_attempts >= 2:
            return self._visit_stays_closed()
        return MiraTurn("Sorry, that doesn't match our records. Could you check the day and time, or the doctor's name, and tell me again?",
                        "phone_identity")

    def _visit_stays_closed(self) -> MiraTurn:
        """Without the second proof the visit stays private, but the call goes on."""
        self.action = self.awaiting = None
        self.attempts = 0
        self.rescheduling, self.offered_new_booking = False, True
        return MiraTurn(VISIT_CLOSED, "phone_identity")

    def _hear_wish(self, text: str) -> None:
        if self.awaiting == "doctor" and not set(clean_reply(text).split()) & (self.doctor_names - {"dr"}):
            self.wish = Wish()  # They are telling the time of the visit they have.
            return
        if self._asked("when"):
            text = BARE_HOUR.sub(r"\1at \2", text.strip())
        self.wish = wish = read_wish(text, datetime.fromtimestamp(self.repo.clock(), KOLKATA).date())
        only_a_time = bool(wish.names_time) and all(word in JUST_A_TIME or re.fullmatch(r"[\d:.]+(?:am|pm)?", word) for word in clean_reply(text).split())
        if ((self._asked("how_long") or self.awaiting == "reason" or since_a_day(text)) and not CHOOSES_DAY.search(clean_reply(text))
                and not (self.awaiting == "reason" and only_a_time)):
            self.wish = wish = self._wish_after_duration(text)  # "From Monday", "Saturday I fell down": since when it hurts, and not which day they want.
        if wish.names_time and not self._only_repeats(text, wish):
            self.asked = replace(self.asked, times=wish.times, after=wish.after, before=wish.before)
        elif ANY_TIME.search(clean_reply(text)):
            self.when_asked = True  # They have no preference, so offering is right.
            self.asked = replace(self.asked, times=(), after=None, before=None)
        if wish.days:
            self.asked = replace(self.asked, days=wish.days)
        elif wish.refused_days & self.asked.days:
            self.asked = replace(self.asked, days=self.asked.days - wish.refused_days)
        if wish.refused_times:  # "9 and 9:30 don't work" stays true for the rest of the booking, with every doctor and on every day.
            self.refused_slots |= {slot["id"] for slot in self.calendar if minutes(slot) in wish.refused_times}
            self.asked = replace(self.asked, times=tuple(time for time in self.asked.times if time not in wish.refused_times))

    def _only_repeats(self, text: str, wish: Wish) -> bool:
        """ "Was it 9:30 for the second one?" asks about an offered time. It is no new wish."""
        return bool(self.offer and wish.times and {*wish.times} <= {minutes(slot) for slot in self.offer.slots} and decide(text).prepares_nothing)

    def _wish_after_duration(self, text: str) -> Wish:
        """ "For three days. Tomorrow after five.": the second half is a wish. A pain never began tomorrow."""
        said = re.split(r"(?<=[.!?])\s+", text.strip())
        wanted = next((" ".join(said[place:]) for place, sentence in enumerate(said) if place and duration(said[place - 1], asked=True)
                       and not re.search(r"\b(?:since|from|started|began|fell)\b", sentence, re.I)), "")
        if not wanted and (ahead := re.search(r"\b(?:day after )?tomorrow\b.*", text, re.I | re.S)):
            wanted = ahead[0]
        return read_wish(wanted, datetime.fromtimestamp(self.repo.clock(), KOLKATA).date()) if wanted else Wish()

    def _remember_preferences(self, text: str) -> None:
        """What this turn changes: a doctor, a refused offer, a refused day. The model does not have to remember any of it."""
        words, wish = clean_reply(text), self.wish
        offered = {slot["doctor_id"] for slot in self.state.slots}
        # "My name is Isha" chooses no doctor, and neither does "Vikram Kumar." after "Please tell me your full name."
        named = set() if self.awaiting == "name" else self._named_doctors(without_introduction(text))
        other, wants_other = OTHER_DOCTOR.search(words), wants_other_doctor(words)
        if named or other and not wants_other or self.talk_doctor and any(slot["doctor_id"] != self.talk_doctor for slot in self.state.slots):
            self.wants_colleague = False
        if wants_other or (OTHER_DOCTOR.search(clean_reply(spoken_question(self.last_reply))) and set(words.split()) & YES_WORDS and not REFUSES.search(words)):
            self.wants_colleague = True  # Also "Would you like to see another doctor?" "Yes please."
        self.any_doctor = bool(self.wants_colleague or ANY_DOCTOR.search(words))
        if self.any_doctor or len(named) == 1:
            self.same_doctor = False
        elif other:
            self.same_doctor = True  # "No, I don't want another doctor" holds until they ask for one.
        if len(named) == 1 and (not REFUSES.search(OR_NOT.sub("", words)) or offered and not named & offered and re.search(  # "No no, with Dr Vikram"
                r"\b(?:with|see|want|prefer|meet|give me|i said|i meant) (?:dr |doctor )", words) and not re.search(
                r"\b(?:not|don't|except|instead of|other than)\b(?: \w+){0,3} (?:dr|doctor)\b", words)):
            self.talk_doctor = next(iter(named))
        elif self.talk_doctor and self._asked("other_doctor") and not wish.times and (
                not set(words.split()) & YES_WORDS or REFUSES.search(NO_PROBLEM.sub(" ", words))):  # "I'm not quite good with that" is no yes.
            pass  # "Would you like to see Dr Vikram Balan instead?" has no yes yet, so the first doctor stays.
        elif len(offered) == 1:
            self.talk_doctor = next(iter(offered))
        elif offered and self.talk_doctor not in offered:
            self.talk_doctor = None
        self.refused_dates = (self.refused_dates | wish.refused_days) - wish.days
        self.refused_slots -= {slot["id"] for slot in self.calendar if minutes(slot) in wish.times}  # They want it after all.
        better = wish.names_time or wish.days
        pending = self.snapshot()["pending"]
        refused = [pending["slot"]] if pending and pending["operation"] == "book" else self.state.slots
        general = bool(refused and not better and not wish.refused_times and not wish.refused_days
                       and "doctor" not in words and REJECTS_OFFER.search(words))
        if general:
            self._refuse_times(refused)
        self.rejected_now = general or bool(wish.refused_times and not better)
        if self.dropped_slot and (NAME_GIVEN.search(text) or self.wish.times or set(words.split()) & YES_WORDS):
            self.refused_slots.discard(self.dropped_slot)
            self.dropped_slot = None

    def _refuse_times(self, slots: list[dict]) -> None:
        """9:00 AM that doesn't suit them doesn't suit them with another doctor or on another day either, until they ask for it."""
        refused = {minutes(slot) for slot in slots}
        self.refused_slots |= {slot["id"] for slot in [*self.calendar, *slots] if minutes(slot) in refused}

    def _refused(self, slot: dict) -> bool:
        return slot["id"] in self.refused_slots or date.fromisoformat(slot["starts_at"][:10]) in self.refused_dates

    def _not_agreed(self, slot: dict) -> bool:
        """The model wants to read back a time that was refused, is outside their hours, or is with a doctor they didn't agree to."""
        if self.wish.names_time or self.wish.days and self._refused(slot):
            return False  # Their own words decide, just below.
        start = slot["starts_at"][11:16]
        just_offered = slot["id"] in {row["id"] for row in self.state.slots} and clock_time(start) in self.last_reply
        return self._refused(slot) or not just_offered and (not self._allowed(slot) or self._switches_doctor([slot]))

    def _allowed(self, slot: dict) -> bool:
        """Nothing the caller turned down, and inside the hours they gave at any point of this booking."""
        return not self._refused(slot) and replace(self.asked, times=(), days=frozenset()).accepts_time(minutes(slot))

    def _doctor(self, identifier: str | None) -> dict:
        return next((row for row in self.schedule[0] if row["id"] == identifier), {})

    def preferences(self) -> dict:
        """The state of this booking. It is checked in code, shown to the model and kept with the private call files."""
        slots = {slot["id"]: slot for slot in self.calendar}
        label = lambda identifiers: sorted(  # noqa: E731
            f"{slots[key]['doctor']} {slots[key]['starts_at'][:16].replace('T', ' ')}" for key in identifiers if key in slots)
        pending = self.snapshot()["pending"]
        doctor = self._doctor(self.talk_doctor)
        offered = self.said_slots | {slot["id"] for slot in self.state.slots}
        return {"patient_name": self.name or (None if self.for_someone_else else self.known),
                "patient": "new" if self.new_number else "existing" if self.known else "unknown",
                "specialty": doctor.get("department"), "doctor": doctor.get("name"),
                "days": sorted(day.isoformat() for day in self.asked.days), "refused_days": sorted(day.isoformat() for day in self.refused_dates),
                "after": clock_of(self.asked.after), "before": clock_of(self.asked.before), "times": [clock_of(time) for time in self.asked.times],
                "refused_times": sorted({slots[key]["starts_at"][11:16] for key in self.refused_slots if key in slots}),
                "offered": label(offered), "accepted": pending["slot"]["id"] if pending else self.visit["id"] if self.visit else None,
                "status": "waiting_for_yes" if pending else "booked" if self.booking_completed else "choosing"}

    def _hours_label(self) -> str:
        after, before = self.asked.after, self.asked.before
        if (after, before) in {(720, 1019), (1020, None), (None, 719)}:
            return {720: " in the afternoon", 1020: " in the evening", None: " in the morning"}[after]
        return (f" between {clock_time(clock_of(after))} and {clock_time(clock_of(before))}" if after is not None and before is not None else
                f" after {clock_time(clock_of(after))}" if after is not None else f" before {clock_time(clock_of(before))}" if before is not None else "")

    def _other_times(self, *, opening: str = "") -> tuple[dict, str]:
        """An offer that respects everything the caller said: this doctor first, then a colleague if they agree, then another day."""
        doctor = self.state.appointments[0]["doctor_id"] if self.rescheduling and self.state.appointments else self.talk_doctor
        row = self._doctor(doctor)
        if self.wants_colleague and (colleague := self._colleague_times()) and colleague[1] not in self.heard_replies:
            return colleague
        days = (self.wish.days or self.asked.days or {date.fromisoformat(slot["starts_at"][:10]) for slot in self.state.slots}) - self.refused_dates
        on_day = [slot for slot in self.calendar if not days or date.fromisoformat(slot["starts_at"][:10]) in days]
        own = [slot for slot in on_day if slot["doctor_id"] == doctor and self._allowed(slot)]
        own.sort(key=lambda slot: (slot["starts_at"][:10], slot["id"] in self.said_slots, slot["starts_at"]))
        if own and not self.same_doctor and self.asked.after is not None and all(minutes(slot) == self.asked.after for slot in own) and (
                colleague := self._colleague_times()):  # "After 12:30" and her last time is 12:30: that alone is no answer.
            return colleague if colleague[1] not in self.heard_replies else self._nothing_new(own)
        if exact := [slot for slot in own if minutes(slot) in self.wish.times]:
            return {"slots": exact[:1]}, self._offer(exact[:1])  # They named this very time.
        if own:
            slots = sorted([slot for slot in own if slot["starts_at"][:10] == own[0]["starts_at"][:10]][:2], key=lambda slot: slot["starts_at"])
            reply = f"{opening}{row['name']} is free {spoken_slots(slots, self.repo.clock(), doctors=False)}. {RANGE_QUESTION[len(slots) > 1]}"
            if reply not in self.heard_replies:
                return {"slots": slots}, reply
            # They heard this and it did not help. Bring something new, or ask.
            fresh = [slot for slot in own if slot["id"] not in self.said_slots and slot["starts_at"][:10] == own[0]["starts_at"][:10]][:2]
            if fresh:
                return {"slots": fresh}, f"{row['name']} is also free {spoken_slots(fresh, self.repo.clock(), doctors=False)}. {RANGE_QUESTION[len(fresh) > 1]}"
            if not self.same_doctor and (colleague := self._colleague_times()) and colleague[1] not in self.heard_replies:
                return colleague
            return self._nothing_new(slots)
        when = ""
        if len(days) == 1:
            day = next(iter(days))
            when = f" on {day:%A}"
        none_left = f"{opening}{row['name']} has no other open time{self._hours_label()}{when}." if row else f"{opening}I don't have another open time{self._hours_label()}{when}."
        team = {other["id"] for other in self.schedule[0] if other.get("department") == row.get("department")} if row and not self.rescheduling else set()
        if not self.same_doctor and (others := [slot for slot in on_day if slot["doctor_id"] in team and self._allowed(slot)]):
            slot = next((slot for slot in others if slot["id"] in self.suggested), others[0])  # "The latest on Saturday": the model knows which.
            reply = (f"{none_left} {slot['doctor']}, also in {row['department']}, is free "
                     f"{spoken_slots([slot], self.repo.clock(), doctors=False)}. Would you like to see {slot['doctor']} instead?")
            if reply not in self.heard_replies:
                return {"slots": [slot]}, reply
        later = [slot for slot in self.calendar if slot["doctor_id"] == doctor and self._allowed(slot) and slot["starts_at"][:10] > max(days).isoformat()] if days else []
        if later:
            slots = [slot for slot in later if slot["starts_at"][:10] == later[0]["starts_at"][:10]][:2]
            reply = f"{none_left} The next I have with {row['name']} is {spoken_slots(slots, self.repo.clock(), doctors=False)}. {RANGE_QUESTION[len(slots) > 1]}"
            return ({"slots": slots}, reply) if reply not in self.heard_replies else self._nothing_new(slots)
        reply = f"{none_left} Which other day or time would suit you?"
        return ({"slots": []}, reply) if reply not in self.heard_replies else self._nothing_new([])

    def sounds_like_offered(self, text: str) -> dict | None:
        """The offered time behind a garbled answer, when only one of them sounds like it. The readback still asks for a yes."""
        words = clean_reply(text)
        if (self.wish.names_time or read_wish(text, datetime.fromtimestamp(self.repo.clock(), KOLKATA).date()).names_time
                or not 2 <= len(self.state.slots) <= 3 or self.action or self.rescheduling or self.state.appointments or "?" in text or HEAR_AGAIN.search(words)
                or not CLOCK.search(self.last_reply) or not SAYS_IT_SUITS.search(words) or NEGATION.search(words) or NOT_A_CHOICE.search(words)
                or NAME_GIVEN.search(text) or PROBLEM.search(words) or SIDE_QUESTION.search(words) or OTHER_DOCTOR.search(words) or len(words.split()) > 14
                or len({slot["starts_at"][:10] for slot in self.state.slots}) > 1 or len({slot["doctor_id"] for slot in self.state.slots}) > 1
                or decide(text).prepares_nothing or self._cut_off()):
            return None
        time = likely_time(words, [minutes(slot) for slot in self.state.slots])
        return next((slot for slot in self.state.slots if minutes(slot) == time), None)

    def _quick_step(self, text: str) -> MiraTurn | None:
        """The two plainest steps of a new booking, from the same schedule that the model reads. Anything more than that is for the model."""
        words = clean_reply(text)
        if (not self.quick or "?" in text or self.action or self.rescheduling or self.state.appointments or self.state.slots or self.for_someone_else
                or self.refused_readback or self.booking_completed or self.unclear_words and self.badly_heard or self.refused_slots or self.refused_dates):
            return None
        if ONLY_BOOKING.fullmatch(words) and not self.talk_doctor and not self.reason_asked and not PROBLEM.search(clean_reply(self._said())):
            reply = "What health problem are you having?"
        elif (self.talk_doctor and (self._asked("when") and len(self.wish.days) == 1
                                    or ONLY_BOOKING.fullmatch(words) and len(self.asked.days) == 1) and not self.wish.names_time
                and self.wish.after is None and self.wish.before is None and not self.wish.refused_days and set(words.split()) <= ONLY_DAY
                and self.asked.after is None and self.asked.before is None and not self.asked.times):
            day = next(iter(self.wish.days or self.asked.days))  # "I would like to book" again: they named the day before.
            slots = sorted((slot for slot in self.calendar if slot["doctor_id"] == self.talk_doctor and self._allowed(slot)
                            and slot["starts_at"][:10] == day.isoformat()), key=lambda slot: slot["starts_at"])[:2]
            if len(slots) < 2:
                return None
            gap = (day - datetime.fromtimestamp(self.repo.clock(), KOLKATA).date()).days
            when = {0: "Today", 1: "Tomorrow"}.get(gap) or f"On {day:%A}" + ("" if gap < 7 else f", {day.day} {day:%B}")
            first, second = (clock_time(slot["starts_at"][11:16]) for slot in slots)
            reply = f"{when}, {slots[0]['doctor']} is free at {first} and {second}. Which one suits you?"
            self.state.slots, self.state.selected_slot, self.state.selected_doctor = slots, None, None
        else:
            return None
        self._remember_phone_turn(text, reply)
        return MiraTurn(reply, "quick_step")

    def _unclear_choice(self, text: str) -> MiraTurn | None:
        """Times were offered and the answer was only guessed. A yes or no is easier to hear on a bad line, so ask about one time."""
        words = clean_reply(text)
        if (not self.badly_heard or not self.state.slots or not CLOCK.search(self.last_reply) or self.wish.names_time or self.wish.days
                or self.action or self.rescheduling or "?" in text or ASKS_DETAIL.search(words) or NEGATION.search(words) or PROBLEM.search(words) or self._named_doctors(text)
                or SIDE_QUESTION.search(words) or OTHER_DOCTOR.search(words) or GOODBYE.search(words)):
            return None
        for slot in sorted(self.state.slots, key=lambda slot: slot["starts_at"]):
            reply = (f"Sorry, the line isn't clear. Is {clock_time(slot['starts_at'][11:16])} okay?" if len(self.state.slots) > 1 else
                     f"Sorry, I couldn't hear that. Is {clock_time(slot['starts_at'][11:16])} okay, yes or no?")
            if reply not in self.heard_replies and reply != self.last_reply:
                self.state.slots = [slot]
                self._remember_phone_turn("(the answer could not be heard)", reply)
                return MiraTurn(reply, "unclear_choice")
        return None

    def _never_that_late(self) -> tuple[dict, str] | None:
        """ "Only in the evening", when nobody in this department ever works so late. Say so at once, and say what the latest is."""
        row = self._doctor(self.talk_doctor)
        after = self.wish.after if self.wish.after is not None else min(self.wish.times, default=None)
        if after is None or not row or self.rescheduling:
            return None
        team = {other["id"] for other in self.schedule[0] if other.get("department") == row.get("department")}
        times = [slot for slot in self.calendar if slot["doctor_id"] in team and not self._refused(slot)]
        if not times or any(minutes(slot) >= after for slot in times):
            return None
        latest = max(minutes(slot) for slot in times)
        slot = min((slot for slot in times if minutes(slot) == latest), key=lambda slot: slot["starts_at"])
        self.asked = replace(self.asked, after=None, before=None, times=())
        said = f"The latest is with {slot['doctor']}, {spoken_slots([slot], self.repo.clock(), doctors=False)}."
        if any(said in reply for reply in self.heard_replies):  # "After 3 PM?" once more. Answer that, and not with a list of morning times.
            return {"slots": [slot]}, (f"Sorry, {row['department']} has nothing after {clock_time(slot['starts_at'][11:16])}, on any day. "
                                       f"Is {clock_time(slot['starts_at'][11:16])} okay, or is the morning better for you?")
        return {"slots": [slot]}, (f"Sorry, nobody in {row['department']} has a time that late. The latest is with {slot['doctor']}, "
                                   f"{spoken_slots([slot], self.repo.clock(), doctors=False)}. "
                                   + ("Would that work?" if slot["doctor_id"] == row["id"] else f"Would you like to see {slot['doctor']} instead?"))

    def _nothing_new(self, slots: list[dict]) -> tuple[dict, str]:
        """Everything was offered already. Say it shortly and ask, in other words each time."""
        spoken = spoken_slots(slots, self.repo.clock(), doctors=True)
        choices = (f"I have {spoken}. {'Shall I book it' if len(slots) == 1 and not self.rescheduling else 'Is one of those okay'}, or would you like another day?",
                   f"Sorry, I have nothing else{self._hours_label()} then. Which other day would suit you?",
                   "Tell me any other day, and I'll check it for you.")
        reply = next((choice for choice in choices[not slots:] if choice not in self.heard_replies), choices[1])
        return {"slots": slots if reply == choices[0] else []}, reply

    def _colleague_times(self) -> tuple[dict, str] | None:
        """Another doctor in the same department, on their day if possible. If not, the next day, next to what this doctor still has."""
        row = self._doctor(self.talk_doctor)
        if not row or self.rescheduling:
            return None
        team = {other["id"] for other in self.schedule[0] if other.get("department") == row.get("department")} - {row["id"]}
        days = (self.wish.days or self.asked.days or {date.fromisoformat(slot["starts_at"][:10]) for slot in self.state.slots}) - self.refused_dates
        inside = lambda slot: date.fromisoformat(slot["starts_at"][:10]) in days  # noqa: E731
        strictly = lambda slot: self.asked.after is None or minutes(slot) > self.asked.after  # noqa: E731
        if not team:
            own = [slot for slot in self.calendar if slot["doctor_id"] == row["id"] and self._allowed(slot) and (not days or inside(slot))][:2]
            only = f"{row['name']} is the only doctor I have in {row['department']}."
            return ({"slots": own}, f"{only} {row['name']} is free {spoken_slots(own, self.repo.clock(), doctors=False)}. {RANGE_QUESTION[len(own) > 1]}") if own else (
                {"slots": []}, f"{only} Which other day or time would suit you?")
        free = [slot for slot in self.calendar if slot["doctor_id"] in team and self._allowed(slot)]
        first = min(days, default=date.min).isoformat()
        free = ([slot for slot in free if days and inside(slot)] or [slot for slot in free if slot["starts_at"][:10] >= first])
        if not free:
            return None
        free.sort(key=lambda slot: (slot["starts_at"][:10], not strictly(slot), slot["starts_at"]))
        slots = [slot for slot in free if (slot["doctor_id"], slot["starts_at"][:10]) == (free[0]["doctor_id"], free[0]["starts_at"][:10])
                 and strictly(slot) == strictly(free[0])][:2]
        name, spoken = slots[0]["doctor"], spoken_slots(slots, self.repo.clock(), doctors=False)
        if not days or inside(slots[0]):
            return {"slots": slots}, (f"{name}, also in {row['department']}, is free {spoken}. "
                                      + ("Which one suits you?" if len(slots) > 1 else f"Would you like to see {name} instead?"))
        gap = (min(days) - datetime.fromtimestamp(self.repo.clock(), KOLKATA).date()).days
        when = ({0: " today", 1: " tomorrow"}.get(gap) or f" on {min(days):%A}") if len(days) == 1 else " on those days"
        own = [slot for slot in self.calendar if slot["doctor_id"] == row["id"] and self._allowed(slot) and inside(slot)][:1]
        return {"slots": slots + own}, (
            f"{name}, also in {row['department']}, has no open time{self._hours_label()}{when}. The next is {spoken}. "
            + (f"Or {row['name']} is free {spoken_slots(own, self.repo.clock(), doctors=False)}. Which would you like?" if own else RANGE_QUESTION[len(slots) > 1]))

    def _real_times(self, invented: str) -> tuple[dict, str] | None:
        """The model named a doctor and a time that isn't open. Say what is really open there, and not just "Which time suits you?"."""
        named = self._named_doctors(invented)
        if self.rescheduling or not named or not CLOCK.search(invented):
            return None
        if self.talk_doctor:
            return self._other_times()
        department = self._doctor(next(iter(named))).get("department")
        team = {row["id"] for row in self.schedule[0] if row.get("department") == department}
        wish = self._whole_wish()
        free = sorted((slot for slot in self.calendar if slot["doctor_id"] in team and self._allowed(slot)),
                      key=lambda slot: (not self._fits(slot, wish), slot["starts_at"][:10], slot["doctor_id"] not in named, slot["starts_at"]))
        if not free:
            return None
        first = free[0]
        slots = [slot for slot in free if (slot["doctor_id"], slot["starts_at"][:10]) == (first["doctor_id"], first["starts_at"][:10])
                 and self._fits(slot, wish) == self._fits(first, wish)][:2]
        opening = "" if self._fits(first, wish) else f"I don't have an open time like that in {department}. The closest is this. "
        return {"slots": slots}, (f"{opening}{first['doctor']} in {department} is free {spoken_slots(slots, self.repo.clock(), doctors=False)}. "
                                  f"{'Which one suits you?' if len(slots) > 1 else 'Would that suit you?'}")

    def _against_preferences(self, reply: str, found: list[dict]) -> tuple[dict, str] | None:
        """The last check of every offer: nothing refused, inside the caller's hours, and no silent change of doctor."""
        honest = bool(UNAVAILABLE.search(reply) or NEAREST.search(reply))
        if (self.wish.names_time or self.wish.days) and any(self._refused(slot) for slot in found):
            return self._asked_instead(found[0], offered=True) or self._other_times()
        if any(self._refused(slot) for slot in found) or (not honest and not self.wish.names_time and any(not self._allowed(slot) for slot in found)):
            return self._other_times()
        return self._other_times() if self._switches_doctor(found) and not (
            honest and self._named_doctors(reply) >= {self.talk_doctor} and not self._own_times()) else None

    def _own_times(self) -> list[dict]:
        days = self.wish.days or self.asked.days
        return [slot for slot in self.calendar if slot["doctor_id"] == self.talk_doctor and self._allowed(slot) and self._fits(slot, self._whole_wish())
                and (not days or date.fromisoformat(slot["starts_at"][:10]) in days)]

    def _switches_doctor(self, found: list[dict]) -> bool:
        """Only a colleague in the same department counts. A new problem needs another department, and that is no surprise."""
        doctor = self._doctor(self.talk_doctor)
        return bool(found and doctor and not self.any_doctor and not self.rescheduling
                    and all(slot["doctor_id"] != self.talk_doctor and self._doctor(slot["doctor_id"]).get("department") == doctor.get("department")
                            for slot in found))

    def _ask_for_hours(self, text: str, found: list[dict]) -> str:
        """After a refusal, ask which hours suit them, instead of guessing one time after another."""
        if not self.rejected_now or self.asked.after is not None or self.asked.before is not None or "?" not in text or re.search(
                r"\bwhat (?:other )?(?:time|day)\b|\bwhen\b", text, re.I):
            return text
        body = text[:-len(spoken_question(text))].strip()
        return f"{body} {RANGE_QUESTION[len(found) > 1]}" if found and body and any(CLOCK.search(part) for part in [body]) else f"{text[:-1]}, or is another time better?"

    def _fits(self, slot: dict, wish: Wish) -> bool:
        return wish.accepts_time(minutes(slot)) and wish.accepts_day(date.fromisoformat(slot["starts_at"][:10])) and (
            slot["id"] not in self.refused_slots or minutes(slot) in self.wish.times)

    def _whole_wish(self) -> Wish:
        """This turn's words, completed with what they said before: "11:30" and then "Wednesday is fine"."""
        time = self.wish if self.wish.names_time else self.asked
        return Wish(time.times, self.wish.refused_times, time.after, time.before, self.wish.days or self.asked.days, self.wish.refused_days)

    def _colleague_slots(self, slot: dict) -> list[dict]:
        """Open times in the same department, this doctor first. A visit that moves stays with its own doctor."""
        doctors = self.schedule[0]
        if self.same_doctor and self.talk_doctor and not self.rescheduling:
            return [row for row in self.calendar or self.repo.open_slots()[1] if row["doctor_id"] == self.talk_doctor]
        department = next((row.get("department") for row in doctors if row["id"] == slot["doctor_id"]), None)
        team = {slot["doctor_id"]} if self.rescheduling else {slot["doctor_id"]} | {
            row["id"] for row in doctors if row.get("department") == department}
        pool = self.calendar or self.repo.open_slots()[1]
        return sorted((row for row in pool if row["doctor_id"] in team), key=lambda row: (row["doctor_id"] != slot["doctor_id"], row["starts_at"]))

    def _asked_instead(self, slot: dict, *, offered: bool) -> tuple[dict, str] | None:
        """An answer about the time they asked for, when the model picked another one. None when its choice is fine."""
        wish = self.wish
        if self._fits(slot, wish) and (wish.names_time or offered or self._fits(slot, self._whole_wish())):
            return None
        wish = self._whole_wish()
        if not wish.days:
            wish = replace(wish, days=frozenset({date.fromisoformat(slot["starts_at"][:10])}) - wish.refused_days)
        team = self._colleague_slots(slot)
        if found := [row for row in team if self._fits(row, wish)]:
            if not self.any_doctor and not self.rescheduling:  # The doctor they are talking about comes first.
                found = [row for row in found if row["doctor_id"] == self.talk_doctor] or found
            by_day = list({row["starts_at"][:10]: row for row in reversed(found)}.values())
            choices = sorted(by_day, key=lambda row: row["starts_at"])[:3] if len(wish.days) > 1 else found[:1]
            return {"slots": choices}, self._offer(choices)
        near = [row for row in team if row["id"] not in self.refused_slots and wish.accepts_day(date.fromisoformat(row["starts_at"][:10]))
                and minutes(row) not in wish.refused_times]
        near = near or [row for row in team if row["id"] not in self.refused_slots
                        and date.fromisoformat(row["starts_at"][:10]) not in wish.refused_days
                        and date.fromisoformat(row["starts_at"][:10]) >= min(wish.days, default=date.min)]
        if not near:
            return {"slots": []}, "I couldn't find an open time like that. Would another day suit you?"
        target = wish.times[0] if wish.times else wish.after if wish.after is not None else wish.before
        first_day = min(row["starts_at"][:10] for row in near)
        best = min((row for row in near if row["starts_at"][:10] == first_day),
                   key=lambda row: abs(minutes(row) - target) if target is not None else minutes(row))
        asked = f"{clock_time(f'{wish.times[0] // 60}:{wish.times[0] % 60:02d}')} isn't free" if len(wish.times) == 1 else "That isn't free"
        if self._switches_doctor([best]):
            row = self._doctor(self.talk_doctor)
            asked = asked if wish.times else f"{row['name']} has no open time{self._hours_label()}"
            return {"slots": [best]}, (f"{asked}. The closest I have is {best['doctor']}, also in {row['department']}, "
                                       f"{spoken_slots([best], self.repo.clock(), doctors=False)}. Would you like to see {best['doctor']} instead?")
        return {"slots": [best]}, f"{asked}. The closest I have is {spoken_slots([best], self.repo.clock(), doctors=True)}. Would that work?"

    def _model_heard_a_refusal(self, found: list[dict]) -> bool:
        """The caller said "not" and a time that this code read as their choice, while the model avoided exactly that time.

        On 24 December 2026 "9AM and 09:30, and it's not work for me" was read as a choice, and a right answer was replaced.
        """
        return bool(self.wish.times and not self.wish.refused_times and not self.wish.refused_days
                    and REFUSES.search(clean_reply(self.planned_text or "")) and not any(minutes(slot) in self.wish.times for slot in found))

    def _named_doctors(self, text: str) -> set[str]:
        """The doctors in the caller's words. A name shared by two doctors means both."""
        said = set(clean_reply(GREETED_NAME.sub(" ", text)).split())
        return {row["id"] for row in self.schedule[0] if said & (set(clean_reply(row["name"]).split()) - {"dr"})}

    def _fresh_times(self) -> list[dict]:
        """Times with the same doctor that were not offered yet, for "is there any alternative time?"."""
        text = self.planned_text or ""
        words = clean_reply(text)
        refuses_times = bool(self.wish.refused_times and not self.wish.names_time)
        if not (ANOTHER_TIME.search(words) or refuses_times) or self.rescheduling or (
                wants_other_doctor(words)):
            return []
        doctors = self._named_doctors(text) or {slot["doctor_id"] for slot in self.state.slots}
        days = self.wish.days or self.asked.days or {date.fromisoformat(slot["starts_at"][:10]) for slot in self.state.slots}
        if len(doctors) != 1 or not days:
            return []
        return [slot for slot in self.calendar if slot["doctor_id"] in doctors and slot["id"] not in self.said_slots
                and date.fromisoformat(slot["starts_at"][:10]) in days and self._fits(slot, self.wish) and self._allowed(slot)]

    def _another_time(self, found: list[dict]) -> tuple[dict, str] | None:
        """ "Any alternative time?" gets a new time with the same doctor, and not the old one or another doctor."""
        fresh = self._fresh_times()
        if not fresh or any(slot["doctor_id"] == fresh[0]["doctor_id"] and slot["id"] not in self.said_slots for slot in found):
            return None
        slots = [slot for slot in fresh if slot["starts_at"][:10] == fresh[0]["starts_at"][:10]][:2]
        spoken = spoken_slots(slots, self.repo.clock(), doctors=False)
        return {"slots": slots}, (f"{slots[0]['doctor']} is also free {spoken}. "
                                  f"{'Which one suits you?' if len(slots) > 1 else 'Would that suit you?'}")

    def _chosen_doctor(self, reply: str, found: list[dict]) -> tuple[dict, str] | None:
        """ "I prefer Dr Isha Bhat" gets that doctor's times at once, without a speech about other doctors."""
        said = self.planned_text or ""
        words = clean_reply(said)
        named = self._named_doctors(said)
        if (len(named) != 1 or "?" in said or self.rescheduling or self.state.appointments or self.wish.names_time or REFUSES.search(words)
                or OTHER_DOCTOR.search(words) or SIDE_QUESTION.search(words)):
            return None
        wish = self._whole_wish()
        free = [slot for slot in self.calendar if slot["doctor_id"] in named and self._fits(slot, wish)]
        if not free:
            return None  # The model explains it and offers something else.
        offered = [slot for slot in found if slot["doctor_id"] in named]
        day = (offered or free)[0]["starts_at"][:10]
        slots = [slot for slot in free if slot["starts_at"][:10] == day][:2]
        others = self._named_doctors(" ".join(DOCTOR_NAME.findall(reply))) - named
        if not others and (len(offered) >= min(2, len(slots)) or offered and {slot["doctor_id"] for slot in self.state.slots} == named):
            return None  # This doctor's time is on offer already, so they are talking about the doctor and not choosing one.
        department = next((row.get("department") for row in self.schedule[0] if row["id"] in named), None)
        return {"slots": slots}, (f"Sure. {slots[0]['doctor']}{f', in {department},' if department else ''} is free "
                                  f"{spoken_slots(slots, self.repo.clock(), doctors=False)}. "
                                  f"{'Which one suits you?' if len(slots) > 1 else 'Would that suit you?'}")

    def _needs_family_doctor(self) -> bool:
        """Fever, cold or a cough, with nothing that belongs to a specialist and no doctor chosen by the caller."""
        text = self.planned_text or ""
        if not self.talk_doctor:  # "Severe headache", a question about danger signs, "No, I want to visit": the headache still counts.
            text = " ".join([*(said for said, _ in self.visit_words), text])
        named, text = self._named_doctors(text), clean_reply(text)
        return bool(COMMON_ILLNESS.search(text) and not SPECIALIST.search(text) and not self.rescheduling and not self.state.appointments
                    and not named)

    def _family_doctor_first(self, found: list[dict], reply: str = "") -> tuple[dict, str] | None:
        """On 24 December 2026 a caller with fever, headache and a cold was sent to neurology."""
        departments = {row["id"]: row.get("department") for row in self.schedule[0]}
        if any(departments.get(slot["doctor_id"]) in {"General Medicine", "Paediatrics"} for slot in found) or not self._needs_family_doctor():
            return None
        wish = self._whole_wish()
        first = found[0]["starts_at"][:10]
        free = [slot for slot in self.calendar if departments.get(slot["doctor_id"]) == "General Medicine" and self._fits(slot, wish)
                and (wish.days or slot["starts_at"][:10] >= first)]
        impossible = not free and wish.names_time  # "Tomorrow at 11 PM": the right doctor still comes first, at a time that exists.
        if impossible:
            free = [slot for slot in self.calendar if departments.get(slot["doctor_id"]) == "General Medicine" and not self._refused(slot)
                    and wish.accepts_day(date.fromisoformat(slot["starts_at"][:10])) and (wish.days or slot["starts_at"][:10] >= first)]
        if not free:
            return None
        slots = [slot for slot in free if (slot["doctor_id"], slot["starts_at"][:10]) == (free[0]["doctor_id"], free[0]["starts_at"][:10])][:2]
        own = re.split(r"(?<=[.!])(?<!\bDr\.)\s+(?=[A-Z0-9])", reply)[0] if reply else ""
        if not own or len(own.split()) > 12 or not own.endswith((".", "!")) or re.search(r"\d", own) or DOCTOR_NAME.search(own) or (
                self._unsupported(own) or UNAVAILABLE.search(own) or any((row["department"] or "").casefold() in own.casefold() for row in self.schedule[0])):
            own = ""
        lead = f"{own} " if own else ""
        if impossible:
            lead += f"{clock_time(f'{wish.times[0] // 60}:{wish.times[0] % 60:02d}') if len(wish.times) == 1 else 'That time'} isn't possible, but "
        return {"slots": slots}, (f"{lead}{slots[0]['doctor']} in General Medicine can see you {spoken_slots(slots, self.repo.clock(), doctors=False)}. "
                                  f"{'Which one suits you?' if len(slots) > 1 else 'Would that suit you?'}")

    def _must_ask_when(self, slots: list[dict]) -> bool:
        """The caller's own time comes first. Mira offers times only if they have none, ask for them, or their day has nothing free."""
        wish = self._whole_wish()
        return bool(self.ask_when and not self.when_asked and self.planning and slots and not self.rescheduling and not self.state.slots
                    and not wish.names_time and not self.refused_slots and not ASKS_TIMES.search(clean_reply(self.planned_text or ""))
                    and (not wish.days or any(date.fromisoformat(slot["starts_at"][:10]) in wish.days for slot in slots))
                    and not (self.ends_at and self.ends_at - monotonic() < 75))

    def _ask_when(self, slots: list[dict], said: list[str] = (), reply: str = "") -> tuple[dict, str]:
        """Name the doctor who suits, then ask when they would like to come. Nothing is offered yet."""
        self.when_asked = True
        if better := self._family_doctor_first(slots) or reply and self._chosen_doctor(reply, slots):
            slots = better[0]["slots"]
        doctor = self._doctor(slots[0]["doctor_id"])
        self.talk_doctor = doctor["id"]
        departments = {row["department"].casefold() for row in self.schedule[0]}
        lead = [sentence for sentence in said if "?" not in sentence and self._named_doctors(sentence) <= {doctor["id"]} and not (
            better and any(name in sentence.casefold() for name in departments))]
        if not any(self._named_doctors(sentence) for sentence in lead):
            known = any(doctor["department"].casefold() in sentence.casefold() for sentence in lead)
            lead.append(f"{doctor['name']} can see you." if known else f"{doctor['name']}, in {doctor['department']}, can see you.")
        text = " ".join(lead)
        days = self._whole_wish().days
        gap = (min(days) - datetime.fromtimestamp(self.repo.clock(), KOLKATA).date()).days if len(days) == 1 else None
        day = {0: "today", 1: "tomorrow"}.get(gap) or (f"on {min(days):%A}" if gap and gap < 7 else "that day")
        text += f" What time would suit you {day}?" if len(days) == 1 else " Which day and time would suit you?" if days else " What day and time would you like to come?"
        self._record("reply", "asked_when")
        self.state.slots, self.state.selected_slot, self.state.selected_doctor = [], None, None
        return {"intent": "reply", "outcome": "asked_when", "spoken": text}, text

    def _booked_words(self, slot: dict) -> str:
        """Said once, only after the booking is saved: "Done, Edwin. You're booked with Dr Meera Kulkarni tomorrow at 10:00 AM." """
        start = datetime.fromisoformat(slot["starts_at"])
        gap = (start.date() - datetime.fromtimestamp(self.repo.clock(), KOLKATA).date()).days
        day = {0: "today", 1: "tomorrow"}.get(gap) or f"on {start:%A}" + ("" if gap < 7 else f", {start.day} {start:%B},")
        name = first_name(self.name or (None if self.for_someone_else else self.known) or "")
        who = f"Done. {name} is" if name and self.for_someone_else else f"Done, {name}. You're" if name else "Done. You're"
        return f"{who} booked with {slot['doctor']} {day} at {clock_time(slot['starts_at'][11:16])}."

    def _offer(self, slots: list[dict]) -> str:
        if len(slots) == 1 and self._switches_doctor(slots):
            return (f"{self._doctor(self.talk_doctor)['name']} isn't free then. {slots[0]['doctor']}, also in {self._doctor(self.talk_doctor)['department']}, "
                    f"is free {spoken_slots(slots, self.repo.clock(), doctors=False)}. Would you like to see {slots[0]['doctor']} instead?")
        spoken = spoken_slots(slots, self.repo.clock(), doctors=True)
        return f"{spoken[0].upper()}{spoken[1:]} is free. " + ("Is that time okay?" if len(slots) == 1 and not self.rescheduling else
                                                                "Shall I move it there?" if len(slots) == 1 else "Which one suits you?")

    def _say_offer(self, result: dict, reply: str) -> tuple[dict, str]:
        if self._must_ask_when(result["slots"]):
            return self._ask_when(result["slots"])
        waits = decide(self.planned_text or "").prepares_nothing  # Then the times are only said, and nothing is made ready.
        if reply in self.heard_replies and result["slots"] and not self.rescheduling and not waits:
            words = clean_reply(self.planned_text or "")
            if len(result["slots"]) == 1 and set(words.split()) & (YES_WORDS | {"book"}) and not REFUSES.search(words) and "?" not in (self.planned_text or ""):
                self.state.slots = result["slots"]  # They answered. The final question comes next, and still needs its own yes.
                prepared, question = self._execute("prepare_booking", {"slot_id": result["slots"][0]["id"]})
                return {"intent": "prepare_booking"} | prepared, question
            result, reply = self._other_times()
        self._record("reply", "asked_time_first")
        self.state.slots, self.state.selected_slot = result["slots"], None
        if not self.rescheduling:
            self.state.selected_doctor = None
        if self.wish.times and not waits and len(slots := result["slots"]) == 1 and not self._switches_doctor(slots) and self._fits(slots[0], self._whole_wish()):
            # They named this time, so one final question is enough: "For Kisho, shall I book ... at 11:30 AM?"
            visits = self.state.appointments
            if not self.rescheduling:
                prepared, question = self._execute("prepare_booking", {"slot_id": slots[0]["id"]})
                if "proposal" not in prepared:
                    question = f"{reply.split(' Shall I ')[0]} {question}"
                return {"intent": "prepare_booking"} | prepared, question
            if len(visits) == 1 and self.snapshot()["verified_patient"] and visits[0]["doctor_id"] == slots[0]["doctor_id"]:
                prepared, question = super()._execute("prepare_rescheduling", {"appointment_id": visits[0]["id"], "slot_id": slots[0]["id"]})
                return {"intent": "prepare_rescheduling"} | prepared, question
        return result | {"intent": "reply", "outcome": "asked_time_first", "spoken": reply}, reply

    def _already_said(self) -> tuple[dict, str] | None:
        """The time they named in this turn, when the model asks for it again."""
        wish = self._whole_wish()
        about = next(iter([*self.state.slots, *(slot for slot in self.calendar if slot["doctor_id"] == self.state.selected_doctor)]), None)
        if not (self.planning and about and wish.times and wish.days and (self.wish.names_time or self.wish.days)):
            return None
        days = {date.fromisoformat(slot["starts_at"][:10]) for slot in self.calendar}
        about = next((slot for slot in self._colleague_slots(about) if self._fits(slot, wish)), None) if wish.days & days else None
        return self._say_offer({"slots": [about]}, self._offer([about])) if about else None

    def _picked_slot(self, text: str) -> dict | None:
        """The offered time that a short answer names: "11:30 works for me", "I'll take the Wednesday one, 9 AM"."""
        words = clean_reply(text)
        if (not self.wish.times or self.rescheduling or self.state.appointments or self.action or "?" in text or len(words.split()) > 14
                or HEAR_AGAIN.search(words) or NEGATION.search(words) or NOT_A_CHOICE.search(words) or decide(text).prepares_nothing):
            return None
        named = {word for name in DOCTOR_NAME.findall(text) for word in clean_reply(name).split()} & self.doctor_names
        picked = [slot for slot in self.state.slots[:3] if self._fits(slot, self.wish)
                  and (not named or named & set(clean_reply(slot["doctor"]).split()))]
        return picked[0] if len(picked) == 1 else None

    def _new_time(self, wish: Wish) -> dict | None:
        """The free time they named for the one visit they are moving: "11 AM doesn't work, change it to 11:30"."""
        visits = self.state.appointments
        if not self.rescheduling or len(visits) != 1 or not self.snapshot()["verified_patient"]:
            return None
        visit = visits[0]
        times = set(wish.times) - {minutes(visit)}
        days = wish.days or {date.fromisoformat(visit["starts_at"][:10])} - wish.refused_days
        free = [slot for slot in self.calendar if slot["doctor_id"] == visit["doctor_id"] and minutes(slot) in times
                and date.fromisoformat(slot["starts_at"][:10]) in days]
        return free[0] if len(times) == len(free) == 1 else None

    def _wrong_availability(self, sentence: str, reply: str, offered: list[dict]) -> tuple[str, list[dict]] | None:
        """The open times that prove "tomorrow is fully booked" or "the latest is 11:30" wrong."""
        doctors, days = self.schedule
        if not days or claims_booking(sentence):
            return None
        proof = disproof(sentence, reply, self.planned_text or "", slots=self.calendar, doctors=doctors,
                        today=datetime.fromtimestamp(self.repo.clock(), KOLKATA).date(), last_day=self.calendar[-1]["starts_at"][:10],
                        offered=offered or self.state.slots, known=self.said_slots,
                        only_doctor=self.state.selected_doctor if self.rescheduling else None)
        open_times = [slot for slot in proof[1] if not self._refused(slot)] if proof else []
        if proof and not open_times and any(slot["id"] not in self.refused_slots for slot in proof[1]):
            return proof[0], []  # "Saturday is fully booked" is untrue, also when the caller doesn't want Saturday.
        return (proof[0], open_times) if open_times else None  # A refused time is no better answer.

    def _corrected(self, kind: str, wrong: list[dict], plain: list[str], text: str) -> tuple[dict, str]:
        """Say the open time that the model missed, in place of its wrong answer."""
        self._record("reply", "unsupported")
        self.not_spoken = text
        if kind == "unclear":  # Something is free, but not necessarily with the right kind of doctor.
            spoken = " ".join([*plain, "I do have open times then. What would you like to see the doctor about?"])
            return {"intent": "reply", "outcome": "unsupported", "spoken": spoken}, spoken
        slot, asked = best_slot(kind, wrong, about_visit(self.planned_text or ""))
        self.state.slots, self.state.selected_slot = [slot], None
        if not self.rescheduling:
            self.state.selected_doctor = None
        time = spoken_slots([slot], self.repo.clock(), doctors=True)
        if asked is not None and slot["starts_at"][11:16] != f"{asked // 60:02d}:{asked % 60:02d}":
            answer = f"{clock_time(f'{asked // 60}:{asked % 60:02d}')} isn't free. The closest I have is {time}."
        elif asked is not None or kind == "absent":
            answer = f"{time[0].upper()}{time[1:]} is free."
        else:
            answer = f"The {kind} I have is {time}."
        spoken = " ".join([*plain, answer, "Would that work?"])
        return {"intent": "reply", "outcome": "unsupported", "spoken": spoken}, spoken

    def opening(self, *, recorded: bool) -> str:
        if not self.known:
            return RECORDED_GREETING if recorded else self.greeting
        notice = f" {NOTICE}" if recorded else ""
        return f"Hello {first_name(self.known)}, welcome back! This is Mira.{notice} So, how can I help you today?"

    def _hello_back(self, words: str) -> MiraTurn | None:
        """ "Hi" in the middle of the opening message gets a "Hi", as from a person. The rest of the message follows."""
        if not ONLY_A_HELLO.fullmatch(words):
            return None
        if self.opening_cut is None:
            if (not self.quick or not re.search(r"\b(?:hi|hey|hai|namaste|good)\b", words) or self.action or self.state.slots or self.booking_completed
                    or self.snapshot()["pending"]):
                return None
            self.checks += 1  # They heard the opening message and say "Hi" again.
            question = spoken_question(self.last_reply) or "How can I help you today?"
            return MiraTurn(f"Yes, I'm listening. {question}" if self.checks == 1 else "Yes, I can hear you. Please go ahead.", "hello_back")
        time = re.search(r"good (?:morning|afternoon|evening)", words)
        hello = time[0].capitalize() if time else "Namaste" if "namaste" in words else "Hi"
        hello += f" {first_name(self.known)}, welcome back!" if self.known else "!"
        return MiraTurn(f"{hello} How can I help you today?", "hello_back")

    def finish_opening(self, reply: str, *, introduced: bool, recorded: bool, again: bool = False) -> str:
        """Answer first, then only the part of the opening message that they have not heard: who this is, and the recording."""
        hello, rest = "" if again else "Hi!", reply
        if greeted := re.match(r"(?P<hello>(?:hi|hello|namaste|good (?:morning|afternoon|evening))\b[^.!?]*[.!]|thank you, (?P<name>[^.!?]+)\.)\s*", reply, re.I):
            hello, rest = f"Hi {greeted['name']}!" if greeted["name"] else greeted["hello"], reply[greeted.end():]
        who = "" if introduced or re.search(r"\bMira\b", reply) else "This is Mira from hospital reception."
        return " ".join(filter(None, (hello, who, NOTICE if recorded else "", rest)))

    def _welcome_back(self) -> MiraTurn | None:
        """Mention a saved visit only after the caller gave the matching name themselves."""
        if (not self.caller or self.repo.needs_doctor(self.owner, self.session_id, self.name, greeted=bool(self.known))
                or not self.repo.verify_phone(self.owner, self.session_id, self.name)):
            return None
        hello = self._say_hello(self.name)
        if self._upcoming(self.repo.appointments(self.owner, self.session_id)):
            return MiraTurn(f"{hello} I can see that you already have an appointment booked with us. "
                            "Would you like to make any changes, or do you need help with something else?", "welcome_back")
        return MiraTurn(f"{hello} How can I help you today?", "welcome_back")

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
        replies = [reply for reply in replies if reply != MISSED] or replies
        if sum("?" in reply for reply in replies) > 1:
            replies = replies[-1:]  # Two tools at once would ask two questions. The last one belongs to what was prepared.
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
        text = plain_introduction(text)
        self.greet_now = None
        self.danger_signs = None
        if self.headache_check and (answer := clean_reply(text)) and not UNHEARD.fullmatch(answer):
            self.headache_check = False
            if HAPPENING_NOW.search(answer) or HEADACHE_SIGN.search(answer):
                return self._handoff("emergency")
            self.danger_signs = "none" if NO_SIGNS.search(answer) else "unanswered"
            text = self._after_danger_signs(text)
        if self.asked_who and len(text.split()) <= 3 and not INTRODUCTION.search(text) and (name := patient_name(text)):
            text = f"This is {name}."  # The answer to "Who is calling, please?"
        if (question := self.name_check) and trusted:
            self.name_check, words = None, clean_reply(text)
            guess, self.name_guess = self.name_guess, None
            if guess and agrees_simply(words):
                self.name, text = None, f"My name is {guess}."
            if words in {"no", "nope", "wrong", "no wrong", "no it's not", "no that's wrong", "that's wrong", "not right", "no not right"}:
                self.name_check = question
                turn = MiraTurn("Sorry about that. What is your name, please?", "name_check")
                self._remember_phone_turn("(said that the name is wrong)", turn.reply)
                return turn
            if not guess and agrees_simply(words):
                self._remember_phone_turn("(said that the name is right)", question)
                return MiraTurn(f"Thank you. {question}", "name_check")
            self.last_reply = question  # The question that was open before the name is open again.
            alone = re.sub(rf"^\s*{LEAD_IN}(?:it's |it is )?", "", text, flags=re.I)
            letters = len(alone.split()) > 2 and all(len(part.strip(".,-")) == 1 for part in alone.split())
            if letters:
                alone = " ".join(part.strip(".,-") for part in alone.split())
            if (letters or len(alone.split()) <= 3) and not INTRODUCTION.search(text) and (name := patient_name(alone)):
                text = f"My name is {name}."
        if trusted and (hello := self._hello_back(clean_reply(text))):
            self._remember_phone_turn("Hi.", hello.reply.replace(first_name(self.known), "").replace(" ,", ",") if self.known else hello.reply)
            return hello
        length = len(self.state.history)
        self.heard_before = self.last_reply in self.heard_replies
        if self.last_reply and (not self.barged_in or self.last_reply in self.cut_replies):
            self.heard_replies |= {self.last_reply, self.question.written} if self.question and self.question.reply == self.last_reply else {self.last_reply}
        if self._offer_reached_them():
            self.said_slots |= {slot["id"] for slot in self.state.slots}
        self.cut_replies.add(self.last_reply)
        self.reason_asked |= self._asked("reason")
        self.when_asked |= self._asked("when")
        if text and not private_digits(text):
            self.visit_words = [*self.visit_words, (CONTACT.sub(" ", text), self._asked("how_long"))][-40:]
        self._hear_visit_time(text)
        self._hear_wish(text)
        self._remember_preferences(text)
        turn = self._identity_turn(text, trusted)
        if turn:
            self._finish_reply(turn)
        if turn and turn.intent in {"hold", "phone_identity", "connection", "patient_lookup_unmatched", "welcome_back",
                                    "reception_identity", "reception_services", "unsupported_record"} and (
                len(self.state.history) == length and not private_digits(text)):
            said = without_introduction(CONTACT.sub(" ", text)).strip(" ,.;")
            if self.name and phone_name_key(self.name) in phone_name_key(said):
                said = ""
            reply = turn.reply.replace(first_name(self.name), "") if self.name else turn.reply
            self._remember_phone_turn(said or "(gave their name)", reply)
        return turn

    def _after_danger_signs(self, text: str) -> str:
        """The "no" to the question about danger signs is no answer to an offered time or doctor."""
        if self.danger_signs != "none":
            return text
        rest = re.sub(r"^(?:[\s,.]*\b(?:oh|okay|ok|um|uh|so|well|no|nope|nahi|nothing|none|not at all)\b)+[\s,.]*", "", text, flags=re.I)
        words = clean_reply(rest)
        about_it = HEADACHE_SIGN.pattern.search(words) or NO_SIGNS.search(words) or len(words.split()) <= 2 and not re.search(r"\d", rest)
        return "Just the headache." if about_it else rest  # "No, can I get 9:30?" goes on with the 9:30.

    def _finish_reply(self, turn: MiraTurn) -> None:
        """ "Anything else?" once after each booking is polite. After every answer it is a machine."""
        self.said_readback = turn.pending["readback"] if turn.pending else None
        if turn.intent in KEEPS_THREAD:
            return
        if turn.result:
            self.asked_more = False
        if turn.intent not in {"off_topic", "phone_goodbye"}:
            self.off_topic = 0
        if MORE_QUESTION.search(turn.reply):
            if self.asked_more and (rest := MORE_QUESTION.sub("", turn.reply).strip()):
                turn.reply = rest
            self.asked_more = True
        if "?" in turn.reply and turn.intent != "off_topic":
            self.open_offer = ""
        self._note(turn)

    # ------------------------------------------------------------ What Mira asked, and what is on offer

    def _note(self, turn: MiraTurn) -> None:
        """Remember the question and the offer in this reply, before the voice changes any words."""
        written = turn.reply
        if written.endswith(WHICH_SUITS):  # The second list of times needs no second "Which one suits you?".
            if self.asked_which:
                turn.reply = written.removesuffix(WHICH_SUITS) + f"Would {'either' if len(self.state.slots) == 2 else 'any'} of those work?"
            self.asked_which = True
        self.question = Question(frozenset(kind for kind, pattern in ASKED.items() if pattern.search(written)), turn.reply, written)
        slots = self.state.slots[:3]
        operation = "reschedule" if self.rescheduling else "book"
        if turn.pending or turn.result or not slots or self.action or self.held_slot:
            self.offer = None  # They chose, or there is nothing to choose from.
        elif said := spoken_order(written, slots):
            if not (self.offer and self.offer.ids > {slot["id"] for slot in said} and self.offer.ids == {slot["id"] for slot in slots}):
                self.offer = Offer(tuple(said), operation, self.for_someone_else)
        elif self.offer and (self.offer.ids != {slot["id"] for slot in slots} or self._changed_the_offer(self.offer)):
            self.offer = None

    def _changed_the_offer(self, offer: Offer) -> bool:
        """This turn asked for another day or doctor, so the old times no longer wait for an answer."""
        named = self._named_doctors(self.planned_text or "")
        return bool(self.wish.days and not any(self.wish.accepts_day(date.fromisoformat(slot["starts_at"][:10])) for slot in offer.slots)
                    or named and not named & {slot["doctor_id"] for slot in offer.slots})

    def _caller_asked(self) -> bool:
        """This turn is a question. An answer to it can simply end."""
        said = clean_reply(self.planned_text or "")
        return "?" in (self.planned_text or "") or bool(ASKS_DETAIL.search(said) or SIDE_QUESTION.search(said))

    def _asked(self, kind: str) -> bool:
        """Whether Mira's last reply asked this. Her words are read only when the question was not noted."""
        if self.question and self.question.reply == self.last_reply:
            return kind in self.question.kinds
        return bool(ASKED[kind].search(self.last_reply))

    def speaking(self, said: str, spoken: str, playback_id: int) -> None:
        """The voice starts on this reply, in these words."""
        if self.question and self.question.reply and self.question.reply in said:
            self.question = replace(self.question, reply=spoken)
        self.last_reply, self.said_id = spoken, playback_id
        if self.offer and self.offer.delivery != "completed" and len(spoken_order(spoken, list(self.offer.slots))) == len(self.offer.slots):
            self.offer = replace(self.offer, playback_id=playback_id, delivery="queued")

    def played(self, playback_id: int) -> None:
        """The telephone company confirmed that this reply was played to its end. A late message about an older reply changes nothing."""
        self.heard_id = playback_id
        if self.offer and self.offer.playback_id == playback_id and self.offer.delivery == "queued":
            self.offer = replace(self.offer, delivery="completed")

    def interrupted(self, playback_id: int) -> None:
        """The caller spoke while this reply was playing. A late "played" about it changes nothing any more."""
        if self.offer and self.offer.playback_id == playback_id and self.offer.delivery == "queued":
            self.offer = replace(self.offer, delivery="interrupted")

    def _offer_reached_them(self) -> bool:
        """Whether they heard the times on offer. After an interruption nobody knows how many of them."""
        if self.offer and self.offer.playback_id is not None:
            if self.offer.delivery == "queued":
                self.offer = replace(self.offer, delivery="interrupted" if self.barged_in else "unknown")
            return self.offer.delivery == "completed"
        return not self.barged_in or self.last_reply in self.cut_replies or not self.offer or not spoken_order(self.last_reply, list(self.offer.slots))

    def _meant(self, slot_id: str) -> tuple[str, tuple[dict, str] | None]:
        """The time they pointed at: "the later one", "haan, that one". The model proposes, and the order in which the times were said decides.

        Returns the slot to prepare, or the short question to ask when two times still fit.
        """
        offer, text = self.offer, self.planned_text or ""
        if not self.planning:
            return slot_id, None
        decision = decide(text)
        current = self._offer_waits()
        if current and self._chose_by_name(text, slot_id):
            return slot_id, None
        if current and (answer := self._about_the_offer(decision, slot_id)):
            return slot_id, answer
        if held := self._held_back(decision):
            return slot_id, held
        if not current or self.wish.names_time or self._changed_the_offer(offer):
            return slot_id, None
        words = clean_reply(decision.words if decision.kind == "choose" and ORDER.search(decision.words) else text)
        found = pointed_at(words, offer.slots)
        if self._cut_off() and (found or not ANY_TIME.search(words)):  # Nobody knows which times they heard, so "the second one" may be another one for them.
            said_again = 0 < self.heard_id == self.said_id != offer.playback_id and not self.barged_in  # "That's 9:30 AM." was heard to its end.
            sure = found and len(found) == 1 and said_again and spoken_order(self.last_reply, found)
            if not sure:
                found = found or list(offer.slots)
                return self._which_one(found, slot_id, f"Which one, {self._told_apart(found, found)}?" if len(found) > 1 else "")
        if len(offer.slots) < 2 or not all(self.wish.accepts_day(date.fromisoformat(slot["starts_at"][:10])) for slot in offer.slots) or self._named_doctors(text):
            return slot_id, None
        if (refusal := TURNS_DOWN.search(words)) and slot_id in {slot["id"] for slot in pointed_at(words[refusal.end():], offer.slots) or []}:
            return self._which_one([slot for slot in offer.slots if slot["id"] != slot_id][:1], slot_id)
        if found is None:
            if not set(words.split()) <= POINTING:
                return slot_id, None  # Something else tells which one, and the model understood it.
            found = spoken_order(self.last_reply, list(offer.slots))
            if len(found) != 1:
                found = [slot for slot in offer.slots if not self._refused(slot)] or list(offer.slots)
        if len(found) == 1:
            return found[0]["id"], None
        reply = f"Which one, {self._told_apart(found, found)}?"
        if reply == self.last_reply or reply in self.heard_replies:  # A yes or no is easier than the same question again.
            return self._which_one(found[:1], slot_id)
        return self._which_one(found, slot_id, reply)

    def _chose_by_name(self, text: str, slot_id: str) -> bool:
        """ "Doctor Dev Malhotra. Right?" after two doctors. The name is an answer, also when they spoke before Mira had finished."""
        named = self._named_doctors(text)
        among = {slot["doctor_id"] for slot in self.offer.slots}
        mine = [slot["id"] for slot in self.offer.slots if slot["doctor_id"] in named]
        return (len(named) == 1 and len(among) > 1 and mine == [slot_id] and not self._changed_the_offer(self.offer) and not self.wish.names_time
                and not decide(RIGHT.sub(" ", text)).prepares_nothing and not NEGATION.search(clean_reply(RIGHT.sub(" ", text))))

    def _which_one(self, found: list[dict], slot_id: str, reply: str = "") -> tuple[str, tuple[dict, str]]:
        """Ask before anything is prepared."""
        reply = reply or f"Is {self._told_apart(found, self.offer.slots)} okay?"
        self.state.slots = list(found)
        self._record("prepare_booking", "unclear_choice")
        return slot_id, ({"intent": "reply", "outcome": "unclear_choice", "spoken": reply}, reply)

    def _offer_waits(self) -> bool:
        """The times on offer are for this very request, and still wait for an answer."""
        offer = self.offer
        return bool(self.planning and offer and not self.held_slot and not self.refused_readback
                    and (offer.operation, offer.for_other) == ("reschedule" if self.rescheduling else "book", self.for_someone_else))

    def _cut_off(self) -> bool:
        """The times on offer were spoken, and nobody confirmed that they were played to the end. A late message about them doesn't count."""
        return bool(self.offer and self.offer.playback_id is not None and not self._offer_reached_them())

    def _held_back(self, decision: Decision, action: str = "") -> tuple[dict, str] | None:
        """ "Don't book it yet", "I'll decide later": whatever the model prepares, nothing is made ready. The times stay on offer."""
        if decision.kind not in {"refuse", "wait"} and not (decision.kind == "ask" and decision.held):
            return None
        action = action or ("move it" if self.rescheduling else "book anything")
        if ("cancel" in decision.held) != (action == "cancel it"):
            return None  # "Don't cancel it" is about the visit, and not about a new time.
        waiting = "Of course, take your time. Nothing is changed yet." if action != "book anything" else "Of course, take your time. Nothing is booked yet."
        replies = [f"Okay, I won't {action}{'' if action == 'cancel it' else ' yet'}.", waiting]
        reply = next((reply for reply in (replies if decision.kind != "wait" else replies[::-1]) if reply != self.last_reply), replies[0])
        self._record("prepare", "held_back")
        return {"intent": "reply", "outcome": "held_back", "spoken": reply}, reply

    def _about_the_offer(self, decision: Decision, slot_id: str) -> tuple[dict, str] | None:
        """The answer when they only ask about the offered times or turn one down. Asking never chooses, whatever the model prepares."""
        offer = self.offer
        if self._changed_the_offer(offer):
            return None
        if decision.kind == "refuse" and "cancel" not in decision.words:
            refused = {slot["id"] for slot in pointed_at(" ".join(ORDER.findall(decision.words)), offer.slots) or []}
            left = [slot for slot in offer.slots if slot["id"] not in refused and not self._refused(slot)]
            if len(refused) != 1 or not left:
                return None
            return self._which_one(left, slot_id, f"Which one, {self._told_apart(left, left)}?" if len(left) > 1 else "")[1]
        asked = self._asked_about_offer(clean_reply(self.planned_text or ""), decision)
        if not asked:
            if decision.kind == "ask" and decision.clear and not decision.held and not self.wish.names_time and slot_id in offer.ids:
                return self._which_one(list(offer.slots), slot_id, "" if len(offer.slots) == 1 else f"Which one, {self._told_apart(offer.slots, offer.slots)}?")[1]
            return None
        times = self._told_apart(asked, offer.slots)
        reply = ("That's " if len(asked) == 1 else "I have ") + f"{times}."
        if len(asked) == 1 and ASKS_WHO.search(decision.words):
            reply = f"That's {times}, with {asked[0]['doctor']}."
        if len(asked) == 1 and ASKS_IF_FREE.search(decision.words):
            if asked[0]["id"] not in {slot["id"] for slot in self.repo.open_slots()[1]}:
                return self._just_taken(asked[0]["id"])
            reply = f"Yes, {times} is free."
        return {"intent": "reply", "outcome": "said_the_time", "spoken": reply}, reply

    def _asked_about_offer(self, words: str, decision: Decision | None = None) -> list[dict]:
        """The offered times that they only want to hear: "okay, what was the second one?"."""
        offer, decision = self.offer, decision or decide(words)
        if not self._offer_waits() or self._changed_the_offer(offer):
            return []
        if decision.kind == "ask" and decision.clear:
            words = clean_reply(decision.words)
        elif decision.prepares_nothing or decision.mixed and decision.kind == "choose" or not ASKS_DETAIL.search(words) or CHOOSES.search(words):
            return []
        about_it = decision.clear and ASKS_WHICH_TIME.search(words) and not NOT_THE_OFFER.search(words)
        again = HEAR_AGAIN.search(words) or about_it
        words = UNHEARD_IT.sub(" ", words)
        found = pointed_at(words, offer.slots) or pointed_at(" ".join(ORDER.findall(words)), offer.slots)  # "Which one was the second?"
        if self.wish.names_time and not (found and decision.clear):
            return [slot for slot in offer.slots if self.wish.accepts_time(minutes(slot))] if again or decision.clear else []
        return found or (spoken_order(self.last_reply, list(offer.slots)) or list(offer.slots) if again else [])

    def _told_apart(self, slots: list[dict], among) -> str:
        """The offered times, with the doctor or the day only where they differ."""
        doctors, days = ({slot[key][:size] for slot in among} for key, size in (("doctor", None), ("starts_at", 10)))
        clocks = [clock_time(slot["starts_at"][11:16]) for slot in slots]
        if len(days) > 1:
            return spoken_slots(slots, self.repo.clock(), doctors=len(doctors) > 1).removeprefix("at ")
        if len(doctors) > 1:
            return " or ".join(f"{slot['doctor']} at {clock}" for slot, clock in zip(slots, clocks))
        return either(clocks)

    def _only_hospital(self, pending: dict | None = None) -> MiraTurn:
        """A short, polite no. The question that is still open follows once, and a third unrelated question ends the call."""
        self.off_topic += 1
        if self.off_topic >= 3:
            return MiraTurn("I can only help with hospital appointments, so I'll end the call here. Please call again when you need one. Goodbye.",
                            "phone_goodbye")
        reply = ONLY_HOSPITAL[self.off_topic - 1]
        if pending:
            repeated = self.repeat(pending)
            return replace(repeated, reply=f"{reply} {repeated.reply.removeprefix(NOT_CAUGHT)}")
        if self.state.slots and "?" in self.last_reply:
            self.open_offer = self.open_offer or self.last_reply
        if self.off_topic > 1:
            return MiraTurn(reply, "off_topic")
        asked = spoken_question(self.last_reply)
        question = (self._question() if self.action else asked if asked and (self.state.slots or self.rescheduling) and not MORE_QUESTION.search(asked)
                    else "" if self.booking_completed else "What do you need help with?")
        return MiraTurn(f"{reply} {question}".strip(), "off_topic")

    def _asked_already(self, text: str) -> str:
        """The answer to a side question, without the "Is 11:30 okay?" that is already waiting for its own answer."""
        offer, said = self.open_offer or self.last_reply, self.planned_text or ""
        body, _, question = text.rpartition(" " + (asked := spoken_question(text)))
        if (not asked or not body.strip() or question or not self.state.slots or self.action or self.refused_readback or "?" not in offer
                or not CLOCK.search(offer) or not ("?" in said or SIDE_QUESTION.search(clean_reply(said)))
                or not (CLOCK.search(asked) or OFFER_QUESTION.search(asked) or WHICH_TIME.search(asked)) or MORE_QUESTION.search(asked)):
            return text
        if {match[0].upper() for match in CLOCK.finditer(text)} - {match[0].upper() for match in CLOCK.finditer(offer)}:
            return text  # Another time is a new offer.
        if OTHER_DOCTOR.search(clean_reply(spoken_question(offer))) and not OTHER_DOCTOR.search(clean_reply(asked)):
            return text  # "Another doctor, or another day?" was a different question from "Would 12:30 work?".
        self.open_offer = offer
        return body.strip()

    def _saved_name(self) -> tuple[dict, str]:
        """The model never sees the name, so the application says it."""
        asked = spoken_question(self.last_reply) or "How can I help you today?"
        if self.name and not self.for_someone_else:
            self.name_check = asked
            return {"intent": "name_check"}, f"I have you as {first_name(self.name)}. Is that right?"
        if self.known:
            return {"intent": "welcome_back"}, f"Yes, I have you as {first_name(self.known)}, from this phone number. {asked}"
        self.asked_who = True
        return {"intent": "ask_who"}, "I don't have your name yet. Who is calling, please?"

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
        if self.bleeding_check:
            self.bleeding_check = False
            if BLEEDING_BAD.search(words):
                return self._handoff("emergency")
            self.minor_bleeding = bool(BLEEDING_FINE.search(words))
        elif self.bleeding_check is None and MINOR_BLEEDING.search(words) and not NOT_MINOR.search(words) and not self.snapshot()["pending"]:
            self.bleeding_check = True
            self._remember_phone_turn(without_introduction(text), BLEEDING_CHECK)
            return MiraTurn(BLEEDING_CHECK, "emergency_check")
        headache = SEVERE_HEADACHE.search(words) or VOMITING.search(words) and HEADACHE.search(
            clean_reply(" ".join([*(said for said, _ in self.visit_words), text])))
        if self.headache_check is None and headache and not EMERGENCY.search(words) and not POSSIBLE_EMERGENCY.search(words) and (
                not self.snapshot()["pending"]):
            self.headache_check = self.sympathised = True
            self._remember_phone_turn(without_introduction(text), HEADACHE_CHECK)
            return MiraTurn(HEADACHE_CHECK, "emergency_check")
        if self.emergency_check:
            self.emergency_check = False
            if HAPPENING_NOW.search(words):
                return self._handoff("emergency")
        elif self.emergency_check is None and POSSIBLE_EMERGENCY.search(words):
            self.emergency_check = True
            self._remember_phone_turn(without_introduction(text), EMERGENCY_CHECK)
            return MiraTurn(EMERGENCY_CHECK, "emergency_check")
        if trusted and IDENTITY_QUESTION.search(words) and not re.search(r"\b(?:transfer|speak to someone)\b", words):
            if re.search(r"\b(?:person|real|human|ai|bot|robot|automated|machine|computer|recording)\b", words):
                return MiraTurn(f"I'm Mira, the digital receptionist at {self.hospital}. I'm not a person, but I can book your visit for you.", "reception_identity")
            return MiraTurn(f"I'm Mira, the receptionist at {self.hospital}. How can I help you?",
                            "reception_identity")
        if RECEPTION.search(words):
            return self._handoff("caller_requested")
        if self.medical.search(words):
            reply = "I can't advise on medicines or treatment, but a doctor can."
            if pending := self.snapshot()["pending"]:
                repeated = self.repeat(pending)
                return replace(repeated, reply=f"{reply} {repeated.reply.removeprefix(NOT_CAUGHT)}")
            if self.booking_completed or self.booked_visit:
                reply += " Please ask at your visit."
            elif self.action:
                reply += f" {self._question()}"
            elif self.state.slots:
                reply += " Which of those times would you like?"
            elif self.when_asked:
                reply += " What day and time would you like to come?"
            else:
                reply += " Would you like me to find you an appointment?"
            self._remember_phone_turn(text, reply)
            return MiraTurn(reply, "clinical_question")
        if trusted and (HOLD.fullmatch(words) or self.last_reply and ASIDE.fullmatch(words) and not NOT_AN_ASIDE.search(words)
                        and not (self.wish.names_time or self.wish.days)):
            return MiraTurn("Of course, take your time.", "hold")
        if trusted and self.last_reply and GO_ON.fullmatch(words) and not self.snapshot()["pending"]:
            self.open_offer = self._waiting_offer()
            return MiraTurn("Yes, please go on.", "hold")
        snapshot = self.snapshot()
        pending = snapshot["pending"]
        if trusted and not pending and (CONNECTION.fullmatch(words) or STILL_THERE.fullmatch(words)):
            return self._still_here()
        if trusted and not pending and not self.action and self.last_reply and UNHEARD.fullmatch(words):
            return MiraTurn(self.last_reply.removeprefix("Sure. "), "said_again")
        self.checks = 0
        if trusted and not pending:
            if self.unconfirmed and LISTENING.fullmatch(words):
                return MiraTurn(self.last_reply, "announcement")  # "Okay" while she was confirming. Say it in full.
            if (self.booking_completed or self.farewell) and declines_more(words):
                return MiraTurn("You're welcome. Thank you for calling.", "phone_goodbye")
        lookup = self._data_request(text, words)
        if THIRD_PARTY.search(words) and not (BOOKS_FOR_FAMILY.search(words) and not ABOUT_THEIR_VISIT.search(words)) and (lookup or ABOUT_THEIR_VISIT.search(words)):
            return MiraTurn("I can only share appointment or contact details with the verified patient.", "phone_identity")
        if (trusted and pending and snapshot["verified_patient"] and lookup and lookup[0] in READ_LOOKUPS
                and not NEGATION.search(words) and not withdraws_proposal(text)):
            answer = self._run_action(*lookup)
            repeated = self.repeat(pending)
            return replace(repeated, reply=f"{answer.reply} {repeated.reply.removeprefix(NOT_CAUGHT)}")
        introduced, replaced, corrects = None, False, False
        if trusted and not (pending and YES_AND_FAMILY.match(words)) and (OTHER_PATIENT.search(words) or (self.known and re.search(
                rf"\bwrong person\b|\b(?:not|isn't) {re.escape(first_name(self.known).casefold())}\b", words))):
            if not self.for_someone_else and self.name and self.awaiting != "name":
                self.own_name, self.name = self.name, None
            self.for_someone_else = True
        if trusted:
            corrects = bool(self.name and not self.for_someone_else and NAME_GIVEN.search(text))  # Saying it again corrects it.
            if (intro := INTRODUCTION.search(text)) and not pending and not (self.unsure_name and not self.asked_name_again and not corrects):
                if name := introduced_name(intro):
                    replaced = corrects and phone_name_key(self.name) != phone_name_key(name)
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
                self.offered_new_booking and agrees_simply(words)
            )
            if changing_to_booking and (self.rescheduling or (self.action and self.action[0] in PRIVATE_TOOLS | PRIVATE_LOOKUPS)):
                self.action = self.awaiting = None
                self.attempts = 0
                self.rescheduling = self.offered_new_booking = False
                self.state.requested_appointment = None
                if PROBLEM.search(f"{words} {clean_reply(self._said())}"):
                    return None  # They already said what is wrong, so the model can offer a doctor at once.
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
            if (trusted and not pending and not lookup and not self.name and not self.known and not self.asked_who and not self.state.slots
                    and not self.booking_completed and (NAME_LOST.fullmatch(words) or self.unsure_name and len(re.sub(r"^(?:(?:hi|hello|hey|yes|yeah|so|mira) )+", "", words).split()) <= 5
                                                        and (intro := INTRODUCTION.search(text)) and introduced_name(intro))):
                self.asked_who = True
                return MiraTurn("Hi! Sorry, I didn't catch your name. Who is calling, please?", "ask_who")
            if trusted and not pending and lookup:
                name, args = lookup
                if name != "start_rescheduling" or not self.rescheduling:
                    if name == "start_rescheduling":
                        self.rescheduling = True
                    return self._run_action(name, args)
            if introduced and corrects and not replaced and self.greeted and not self.known and not pending and not self.state.slots and (
                    not without_introduction(text).strip(" ,.!?;")):
                # Nobody repeats a name that was right. On 28 December 2026 a muffled "Kishore" was heard as Krishna twice.
                reply = f"I'm hearing {first_name(self.name)}. Is that right? If not, please spell it for me."
                if reply not in self.heard_replies and reply != self.last_reply:
                    self.name_check = spoken_question(self.last_reply) or "How can I help you today?"
                    return MiraTurn(reply, "name_check")
            if (introduced and not pending and not self.for_someone_else and not snapshot["verified_patient"]
                    and (not (rest_said := GREETING_WORDS.sub("", without_introduction(text)).strip(" ,.!?;"))
                         or FROM_SOMEWHERE.fullmatch(clean_reply(rest_said)))):
                if self._offered_slot():  # "Shall I book 9 AM?" "My name is Vikram Kumar."
                    return self._book_offer(text)
                if (question := spoken_question(self.last_reply)) and (self.state.slots or not self.booking_completed and not re.search(
                        r"\b(?:help|name|calling|anything else)\b", question, re.I)):
                    self.greeted = True
                    return MiraTurn(f"{'Sorry about that' if replaced else 'Thank you'}, {first_name(self.name)}. {question}", "welcome_back")
                self.asked_who = False
                if not self.guessed_name and not self.known and not replaced and (guess := likely_name(self.name)):
                    self.guessed_name, self.name_guess, self.name_check = True, guess, "How can I help you today?"
                    return MiraTurn(f"Hi! Did you say {guess}?", "name_check")
                if replaced and self.new_number:
                    return MiraTurn(f"Sorry about that, {first_name(self.name)}. How can I help you today?", "welcome_back")
                return self._welcome_back() or MiraTurn(f"{self._say_hello(self.name)} How can I help you today?", "welcome_back")
            if introduced and trusted and not pending and not self.for_someone_else and not self.greeted and not self.known:
                self.greet_now = introduced
            return None
        if self.danger_signs == "none" and words == "just the headache":
            return MiraTurn(f"Okay. {self._question()}", "phone_identity")
        if trusted and self.awaiting != "reason" and words in {"no", "stop", "never mind", "cancel that booking", "forget it"}:
            self.action = self.awaiting = None
            self.rescheduling = self.offered_new_booking = False
            return MiraTurn("Okay, I've dropped that request. What else can I help with?", "proposal_withdrawn")
        if trusted and self.last_reply and UNHEARD.fullmatch(words):
            return MiraTurn(self.last_reply.removeprefix("Sure. "), "said_again")
        if trusted and DROPS_IT.fullmatch(words) and not lookup:
            self.action = self.awaiting = None
            self.rescheduling = self.offered_new_booking = False
            self.state.slots = []
            return MiraTurn("Okay, I've dropped that request. What else can I help with?", "proposal_withdrawn")
        if trusted and self.awaiting in {"name", "doctor"} and re.search(r"\b(?:bye|goodbye|call (?:you )?(?:back|later))\b", words):
            return None  # They are leaving. The model says goodbye.
        if trusted:
            if self.awaiting == "name":
                if (self.unsure_name or NAME_LEFT_OUT.fullmatch(words)) and not self.asked_name_again:
                    self.asked_name_again = True  # Once only. After that the readback says the name, so they can correct it.
                    return MiraTurn(f"Sorry, I didn't catch {'the' if self.for_someone_else else 'your'} name clearly. "
                                    "Could you say it once more, please?", "phone_identity")
                if name := introduced or (None if "?" in text and len(words.split()) > 2 or re.match(r"(?:dr|doctor)\b", words) and set(
                        words.split()) & (self.doctor_names - {"dr"}) else patient_name(text)):
                    self.name = name
                    if not self.for_someone_else:
                        self.contact = name
                    return self._resume()
            elif self.awaiting == "reason":
                if "?" in text or SIDE_QUESTION.search(words) or self.wish.names_time or self.wish.days or decide(text).prepares_nothing and not NO_IDEA.search(words) or not (
                        PROBLEM.search(words) or told_reason([(text, False)]) or KEEPS_PRIVATE.fullmatch(words) or len(words.split()) <= 3):
                    self.held_slot = self.action[1].get("slot_id")
                    self.action = self.awaiting = None
                    return None  # The model answers it. The reason is not asked again.
                self._remember_phone_turn(text, "(The application noted it and is completing the booking.)")
                return self._resume()  # Whatever they said is enough, also "I'd rather not say".
            elif self.awaiting == "phone":
                if number := callback_number(text):
                    self.callback = number
                    return self._resume()
            elif self.awaiting == "doctor":
                if lookup and lookup[0] in {"start_rescheduling", "start_cancellation"} and lookup[0] != self.action[0]:
                    self.action, self.rescheduling = lookup, lookup[0] == "start_rescheduling"
                    question = self._question().removeprefix("To protect your privacy, ")
                    return MiraTurn(f"Sure, I can {'move' if self.rescheduling else 'cancel'} it for you. First, {question}", "phone_identity")
                nothing = not (self.visit_days or self.visit_time is not None or set(words.split()) & (self.doctor_names - {"dr"}))
                if nothing and ASKS_WHY.search(words):
                    question = self._question().removeprefix("To protect your privacy, ")
                    return MiraTurn(f"I ask so that nobody else can hear about your appointment. So, {question}", "phone_identity")
                if nothing and NO_IDEA.search(words):
                    if self.attempts >= 2:
                        return self._visit_stays_closed()
                    self.attempts = 2
                    return MiraTurn(VISIT_HINT, "phone_identity")
                if nothing and not lookup and ("?" in text or SIDE_QUESTION.search(words) or len(words.split()) > 4):
                    if "?" not in text and self.attempts < 2:
                        self.attempts += 1  # Something else, or an answer that nobody can read. It still counts as a try.
                    return None  # Another question. The model answers it, and the visit stays closed.
                return self._second_proof(text, words)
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
            if NEGATION.search(words) or self.new_number and self.talk_doctor and not self.booking_completed:
                return None  # Nobody can move a visit that they are still booking, so the model works out what they mean.
            if not PAST_CHANGE_QUESTION.match(request):
                if reschedule and (day := re.findall(r"\b(?:to|on|for)\s+(tomorrow|" + "|".join(WEEKDAYS).lower() + r")\b", request)):
                    self.wanted_day = day[-1] if day[-1] == "tomorrow" else day[-1].capitalize()
                if reschedule:
                    self.wanted = self.wish  # "Change it to 11:30" is remembered while Mira checks who is calling.
                return ("start_rescheduling" if reschedule else "start_cancellation"), {}
        if PERSONAL_PROFILE.search(words):
            field = ("phone" if re.search(r"\b(?:phone|mobile|callback|my number)\b", words)
                     else "name" if "my name" in words else None)
            return "get_phone_profile", {"field": field}
        if (PERSONAL_VISITS.search(words) and not self.appointment_date_pending and not HISTORY_REQUEST.search(words)
                and (not ASKS_ABOUT_VISIT.search(words) or WANTS_MORE.search(words))):
            return None
        if self.booked_visit and not self.appointment_date_pending and not HISTORY_REQUEST.search(words):
            return None  # The model knows the visit of this call: its time, its doctor and what it is for.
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
        if self.awaiting == "reason":
            return ("Sure. What does the patient need to see the doctor about?" if self.for_someone_else
                    else "Sure. And what would you like to see the doctor about?")
        if self.awaiting == "doctor":
            when = ("what time is your appointment" if self.visit_days else "which day is your appointment" if self.visit_time is not None
                    else "what day and time is your appointment")
            return f"To protect your privacy, {when}? Or which doctor is it with?"
        if self.awaiting == "name" and self.known and self.action[0] != "prepare_booking":
            return "To protect your privacy, please tell me your full name."
        if self.awaiting == "name" and self.attempts:
            return "Sorry, I didn't catch the name. Could you say just the patient's name once more?"
        return ("May I have the patient's name, please?" if self.awaiting == "name" and self.for_someone_else
                else "May I have your name, please?" if self.awaiting == "name"
                else "What callback number should I use?")

    def _waiting_offer(self) -> str:
        return self.open_offer or self.last_reply

    def _offered_slot(self) -> dict | None:
        """The one open time in Mira's last question, if that question was "Shall I book it?" in any form."""
        offer = self._waiting_offer()
        offer = OR_ANOTHER_TIME.sub("Would that work?", offer)
        offer = offer.replace("Shall I book it, or would you like another day?", "Shall I book it?").replace(", yes or no?", "?")
        if (self.rescheduling or self.state.appointments or self.action or self.barged_in and not self.heard_before or len(self.state.slots) != 1
                or not OFFER_QUESTION.search(question := clean_reply(spoken_question(offer)))
                or NOT_AN_OFFER.search(question)):
            return None
        slot = self.state.slots[0]
        start = datetime.fromisoformat(slot["starts_at"])
        return slot if re.search(rf"\b{start.hour % 12 or 12}(?::{start.minute:02d}{'| ?[AP]M' if not start.minute else ''})", offer) else None

    def _book_offer(self, text: str) -> MiraTurn:
        """Go straight to the final question. Nothing is saved until the caller says yes to that."""
        turn = self._run_action("prepare_booking", {"slot_id": self.state.slots[0]["id"]})
        self._remember_phone_turn(without_introduction(text) or "Yes.", "(The application is completing the booking of that time.)")
        return turn

    def _resume(self) -> MiraTurn:
        name, args = self.action
        self.action = self.awaiting = None
        self.attempts = 0
        self.asked_name_again = False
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
            reply = self._just_started() or "I couldn't find an upcoming appointment to move. Would you like to book a new one?"
        elif slot := self._new_time(self.wanted):
            self.wanted_day, self.wanted = None, Wish()
            result, reply = super()._execute("prepare_rescheduling", {"appointment_id": appointments[0]["id"], "slot_id": slot["id"]})
            self._remember_phone_turn("I want to reschedule an existing appointment.", "(The application is asking about the new time.)")
            return {"intent": "prepare_rescheduling"} | result, reply
        elif len(appointments) == 1:
            row = appointments[0]
            self.talk_doctor = row["doctor_id"]
            if self.wanted.names_time and (offer := self._nearest_for_change(row)):
                self.wanted_day, self.wanted = None, Wish()
                self._remember_phone_turn("I want to reschedule an existing appointment.", offer)
                return {"intent": "rescheduling_lookup"}, offer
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

    def _nearest_for_change(self, row: dict) -> str:
        """ "Move it to between 3 and 6 PM": the open times then, or an honest no with the nearest one."""
        wish = self.wanted
        days = wish.days or {date.fromisoformat(row["starts_at"][:10])}
        free = sorted((slot for slot in self.calendar if slot["doctor_id"] == row["doctor_id"] and slot["starts_at"] != row["starts_at"]
                       and date.fromisoformat(slot["starts_at"][:10]) in days and not self._refused(slot)), key=lambda slot: slot["starts_at"])
        if not free:
            return ""
        found = f"You have {row['doctor']} on {slot_time(row)}. "
        if fits := [slot for slot in free if wish.accepts_time(minutes(slot))][:2]:
            self.state.slots = fits
            return f"{found}I can move it to {spoken_slots(fits, self.repo.clock(), doctors=False)}. {'Which one suits you?' if len(fits) > 1 else 'Is that time okay?'}"
        aim = wish.after if wish.after is not None else wish.before if wish.before is not None else min(wish.times)
        near = min(free, key=lambda slot: (abs(minutes(slot) - aim), slot["starts_at"]))
        self.state.slots = [near]
        return (f"{found}Sorry, {row['doctor']} has nothing at that time. The closest is {spoken_slots([near], self.repo.clock(), doctors=False)}. "
                "Is that time okay?")

    def _just_started(self) -> str:
        """A visit that began in the last half hour can't be changed any more, but it must not sound as if it never existed."""
        rows = self.repo.appointments(self.owner, self.session_id)
        late = [row for row in self._upcoming(rows, grace=1800) if row not in self._upcoming(rows)]
        return (f"Your appointment with {late[0]['doctor']} was today at {clock_time(late[0]['starts_at'][11:16])}, so I can't change it now. "
                "Would you like to book a new one?") if late else ""

    def _upcoming(self, rows: list[dict], *, grace: int = 0) -> list[dict]:
        now = self.repo.clock() - grace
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
            rows = self._upcoming(rows, grace=1800)[:1]
        elif history:
            now = self.repo.clock()
            rows = sorted((row for row in rows if datetime.fromisoformat(row["starts_at"]).timestamp() <= now
                           or row["status"] == "cancelled"), key=lambda row: row["starts_at"], reverse=True)
        elif not (day or appointment_id is not None or doctor):
            rows = self._upcoming(rows, grace=1800) or rows  # This morning's visit is over, so don't read it out.
        if latest:
            rows = rows[:1]
        self.state.appointments = rows
        labels = "; ".join(f"{row['doctor']} on {slot_time(row)}" + ("" if not history and len(rows) > 1 and row["status"] in {"booked", "confirmed"} else f", which {'was' if row['status'] == 'cancelled' else 'is'} {row['status']}")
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
            return {"intent": "cancellation_lookup"}, self._just_started() or "I couldn't find an upcoming appointment to cancel."
        if len(rows) == 1:
            return super()._execute("prepare_cancellation", {"appointment_id": rows[0]["id"]})
        choices = "; ".join(f"{row['doctor']} on {slot_time(row)}" for row in rows[:3])
        reply = f"I found these upcoming visits: {choices}. Which one should I check for cancellation?"
        context = [{key: row[key] for key in ("id", "doctor_id", "starts_at")} for row in rows[:3]]
        self._remember_phone_turn("Cancel an existing appointment.", f"{reply}\nVerified appointment choices: {context}")
        return {"intent": "cancellation_lookup"}, reply

    def _choosing_now(self) -> bool:
        """The last reply offered times for this very request, and they heard it to its end. Without a voice there is nothing to wait for."""
        offer = self.offer
        if not self.state.slots or self.wish.names_time or not CLOCK.search(self.last_reply):
            return False
        if not offer:  # Not noted, so her own words decide.
            return len(spoken_order(self.last_reply, self.state.slots[:3])) == len(self.state.slots[:3])
        return ((offer.operation, offer.for_other) == ("reschedule" if self.rescheduling else "book", self.for_someone_else)
                and (offer.playback_id is None or offer.delivery == "completed"))

    def _situation(self) -> str:
        """What the application knows, without giving the model the caller's name."""
        notes = []
        text = self.planned_text or ""
        said = set(clean_reply(text).split())
        unclear = list(dict.fromkeys(word for raw in self.unclear_words for word in clean_reply(raw).split()
                                     if word in said and word not in AGREEING))[:8]
        if unclear:
            notes.append(f"Recognition was unsure of these words, so they may be wrong: {', '.join(unclear)}."
                         + (" If what they said makes no sense, don't guess and don't say that you noted it: say that you didn't catch it, "
                            "and ask them to say it once more." if self.badly_heard else ""))
        if sounds := likely_doctors(text, [doctor["name"] for doctor in self.schedule[0]]):
            notes.append("By sound, " + "; ".join(f"'{heard}' may be {doctor}" for heard, doctor in sounds) + ". Use it only if it fits.")
        if self.wish.names_time and MIDNIGHT.search(text) and (night := next((clock for minute, clock in nights_for_visit(text).items() if minute in (
                *self.wish.times, self.wish.after, self.wish.before)), "")):
            notes.append(f"For the visit, {night} AM means {night} PM.")
        if self._choosing_now():
            notes.append(f"You just offered {either([clock_time(slot['starts_at'][11:16]) for slot in self.state.slots[:3]])}. If a word in their answer makes no "
                         f"sense but sounds like only one of these times, they probably chose it: call {'prepare_rescheduling' if self.rescheduling else 'prepare_booking'}, which asks them.")
        if self.held_slot and not self.rescheduling and (held := next((slot for slot in [*self.calendar, *self.state.slots] if slot["id"] == self.held_slot), None)):
            notes.append(f"They already chose {held['doctor']} on {held['starts_at'][:10]} at {held['starts_at'][11:16]}. You asked what the visit is about, so don't "
                         "ask again. If what they said is a reason, or they'd rather not say, call prepare_booking for that time now. If it is something else, answer it.")
        if self.booked_visit and self.visit:
            department = next((row["department"] for row in self.schedule[0] if row["id"] == self.visit["doctor_id"]), "")
            notes.append(f"On this call their visit was saved: {self.booked_visit}{f', {department}' if department else ''}. "
                         + (f"They said it is about: {self.visit_reason.lower()}. " if self.visit_reason else "They gave no reason. ")
                         + "Answer questions about it from this, as \"your visit is with\". If they ask when to arrive, say a little early, without a number of minutes.")
        if fresh := self._fresh_times():
            notes.append(f"They want another time with {fresh[0]['doctor']}, not another doctor. Free and not offered yet: " + ", ".join(
                f"{slot['starts_at'][:10]} {slot['starts_at'][11:16]}" for slot in fresh[:4]) + ".")
        if self.ends_at and self.ends_at - monotonic() < 75:
            notes.append("The call must end within a minute. Finish the booking now in as few words as possible.")
        if self.new_number and not self.booking_completed:
            notes.append("This phone number has no saved patient and no visit, so there is nothing to look up. \"I've got an appointment for my "
                         "pain\" means that they want to book one: offer a doctor. If they clearly ask to move or cancel a visit, call get_patient_appointments all the same.")
        if (self.known and not self.state.appointments and not self.talk_doctor and not self.state.slots and not self.action
                and not self.booking_completed and not self.for_someone_else):
            notes.append("This number belongs to a saved patient, who may already have a visit. If they can't come then or ask for another "
                         "time, they mean that visit: call get_patient_appointments with purpose move. Being busy or late alone doesn't move it. Don't say that a visit exists.")
        if self.danger_signs == "none":
            notes.append("You asked about danger signs with their headache, and they have none. Now answer what they said before your question.")
        elif self.danger_signs:
            notes.append("You asked about danger signs with their severe headache: fainting, confusion, weakness on one side, or trouble seeing or speaking. "
                         "They haven't clearly answered. Answer them briefly, then ask that once more.")
        if self.minor_bleeding:
            notes.append("They were asked, and said that the bleeding is small and not going on. That is no emergency now, so carry on with the booking. "
                         "If they say that it is worse, or anything else dangerous, it is one.")
        if self.for_someone_else and not self.name:
            notes.append("The caller mentioned booking for another person whose name you don't have yet.")
        if self.name or (self.known and not self.for_someone_else):
            notes.append("The caller's name is already recorded, so never ask for it.")
        if self.awaiting == "name":
            notes.append("You asked for the patient's name and are still waiting for it. If they just gave it, call prepare_booking with "
                         "patient_name. Otherwise answer what they said first, then ask for the name again."
                         if self.action[0] == "prepare_booking" and not self.rescheduling else
                         "You asked for the caller's name to find their existing visit"
                         f"{' and move it' if self.action[0] == 'start_rescheduling' else ' and cancel it' if self.action[0] == 'start_cancellation' else ''}. "
                         "If they have said their name, now or earlier, call get_patient_appointments with patient_name and that purpose. Don't ask them to "
                         "spell it or say it again. Only if they haven't, answer what they said, then ask for it.")
        if self.awaiting == "doctor":
            notes.append("You asked for the day and time of their existing visit, or its doctor, and can't see that visit yet. Answer what they "
                         "said, then ask for it again.")
        if self.asked.times and not self.wish.names_time and not self.state.selected_slot:
            notes.append(f"Earlier they asked for {either([clock_time(f'{time // 60}:{time % 60:02d}') for time in self.asked.times])}. Offer that first if it is free.")
        state = self.preferences()
        if state["refused_times"] or state["refused_days"] or state["after"] or state["before"]:
            notes.append("This booking so far, which stays true: " + "; ".join(f"{label} {value}" for label, value in (
                ("doctor", state["doctor"]), ("day", ", ".join(state["days"])), ("only after", state["after"]), ("only before", state["before"]),
                ("NEVER offer these refused times:", ", ".join(state["refused_times"])), ("nor these days:", ", ".join(state["refused_days"]))) if value)
                + ". Ask before you offer another doctor.")
        if self.refused_readback:
            notes.append("They said something before answering your booking question, and refused nothing. Answer it, then ask "
                         "whether to book that same time." if self.side_question else
                         "They refused or changed the booking you just read back and nothing was saved. Act on the change now: "
                         "offer the matching time, or prepare it if they named one.")
        if self.state.appointments and self.snapshot()["verified_patient"]:
            notes.append("The caller is verified and their visit is already found. To move it call prepare_rescheduling with the "
                         "appointment ID and a free slot ID with the same doctor; to cancel it call prepare_cancellation.")
            if self.rescheduling and len(self.state.appointments) == 1:
                visit = self.state.appointments[0]
                if free := [slot["starts_at"][11:16] for slot in self.calendar if slot["doctor_id"] == visit["doctor_id"]
                            and slot["starts_at"][:10] == visit["starts_at"][:10]]:
                    notes.append(f"Also free with that doctor on the day of the visit, {visit['starts_at'][:10]}: {', '.join(free)}.")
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

    def usable(self, response: types.GenerateContentResponse) -> bool:
        """Whether Gemini chose a tool. On the phone it must, and a reply without a word to say is no answer either."""
        candidate = response.candidates[0] if response.candidates else None
        if (not candidate or not candidate.content or response.prompt_feedback and response.prompt_feedback.block_reason
                or candidate.finish_reason not in {None, types.FinishReason.STOP}):
            return False
        calls = [part.function_call for part in candidate.content.parts or [] if part.function_call and part.function_call.name]
        return any(call.name != "reply" or split_notes(str((call.args or {}).get("text", "")))[0] for call in calls)

    async def _plan(self, text: str, *args, **options) -> MiraTurn:
        waiting = asyncio.create_task(self._fill_silence())
        self._hear_wish(text)
        self.planning = True
        try:
            result = await super()._plan(text, *args, **options)
        finally:
            self.planning = False
            waiting.cancel()
        if result.intent != "provider_recovery":
            self.failures = 0
            return result
        self.failures += 1
        if self.failures > 1:
            return result  # Two sentences in a row had no answer, so a person must take over.
        return replace(result, reply=MISSED, intent="model_retry")

    async def _fill_silence(self) -> None:
        await asyncio.sleep(self.slow_after)
        if self.on_slow:
            await asyncio.shield(self.on_slow())

    def repeat(self, pending: dict) -> MiraTurn:
        turn = super().repeat(pending)
        if turn.pending and pending["readback"] == self.heard_readback and not self.asked_to_repeat:
            # They know the details already, so ask only for the answer.
            action = {"book": "book it", "reschedule": "move it", "cancel": "cancel it"}.get(pending["operation"], "confirm it")
            turn.reply = f"{NOT_CAUGHT}Shall I {action}, yes or no?"
        elif (turn.pending and self.barged_in and not self.asked_to_repeat and not self.for_someone_else and pending["operation"] in {"book", "reschedule"}
              and pending["readback"] == self.said_readback):
            # They spoke during the long question. The same facts in few words, so that they can hear them to the end. Only then a yes counts.
            slot = pending["slot"]
            turn.reply = (f"That's {slot['doctor']}, {spoken_slots([slot], self.repo.clock(), doctors=False)}. "
                          f"Shall I {'book' if pending['operation'] == 'book' else 'move'} it?")
        return turn

    async def respond(self, text: str, **options) -> MiraTurn:
        self.not_spoken = self.feeling = ""
        self.suggested = frozenset()
        text = self._after_danger_signs(plain_introduction(text))
        pending = self.snapshot()["pending"]
        if (pending and pending["readback"] == self.heard_readback and not options.get("uncertain")
                and (family := YES_AND_FAMILY.match(words := clean_reply(text))) and not NEGATION.search(words)):
            # "Yes, and also my wife needs an appointment" is a yes to this booking, and then a new one.
            self._hear_wish("")
            result = await self._respond("Yes", **options)
            if result.result:
                relative = re.search(_FAMILY, words)[0].split()[-1]
                result.reply = (f"{result.reply.removesuffix(' Is there anything else I can help with?')} "
                                f"Now, for your {relative}: what do they need to see the doctor about?")
                self.for_someone_else, self.own_name, self.name = True, self.name or self.own_name, None
                self.booking_completed = False
                self._remember_phone_turn(words[family.end():], result.reply)
        else:
            result = await self._respond(text, **options)
        if NOT_HEARING_ME.search(clean_reply(text)) and "sorry" not in result.reply.casefold():
            result.reply = f"Sorry about that. {result.reply}"
        if self.greet_now and not result.pending and result.intent not in {"phone_goodbye", "phone_handoff", "model_retry", "provider_recovery"}:
            if first_name(self.greet_now) not in result.reply:
                result.reply = f"{self._say_hello(self.greet_now)} {result.reply}"
        self.greet_now = None
        self._finish_reply(result)
        result.feeling = self.feeling
        self.refused_readback = False  # Kept until now, in case the caller went on speaking before Mira could answer.
        return result

    def _corrects(self, words: str, pending: dict) -> bool:
        """ "Why couldn't you repeat it? I asked for 11:30" has the word repeat, but it is a correction."""
        start = pending["slot"]["starts_at"]
        return (not self.wish.accepts_time(minutes(pending["slot"])) or not self.wish.accepts_day(date.fromisoformat(start[:10]))
                or bool(COMPLAINT.search(words)))

    async def _respond(self, text: str, **options) -> MiraTurn:
        self._hear_wish(text)
        pending = self.snapshot()["pending"]
        words = clean_reply(text)
        self.asked_to_repeat = bool(REPEAT.search(words) or UNHEARD.fullmatch(words) or DETAILS.fullmatch(words)) and not (
            pending and self._corrects(words, pending))
        if pending and not options.get("uncertain"):
            if self.asked_to_repeat:
                return self.repeat(pending)
            if KEEPS_PRIVATE.fullmatch(words):
                # They refuse the reason, not the visit. The same yes is still waiting.
                turn = self.repeat(pending)
                return replace(turn, reply=f"That's completely fine. {turn.reply.removeprefix(NOT_CAUGHT).replace(', yes or no?', '?')}")
            name = set(clean_reply(pending["slot"]["doctor"]).split()) - {"dr"}
            if pending["operation"] == "book" and set(words.split()) & name and set(words.split()) <= name | set("dr doctor right correct yes yeah so and with is it that that's ok okay for".split()) and (
                    not agrees(text, pending, self.repo.clock())):
                turn = self.repeat(pending)  # "Doctor Dev Malhotra, right?" checks the name. The same yes is still waiting.
                return replace(turn, reply=f"Yes, {pending['slot']['doctor']}, {spoken_slots([pending['slot']], self.repo.clock(), doctors=False)}. Shall I book it?")
            if DROP.fullmatch(words) and pending["operation"] != "cancel":
                text = "No"
                words = "no"
            elif GOODBYE.search(words) and not NEGATION.search(words) and not agrees(text, pending, self.repo.clock()):
                turn = self.repeat(pending)
                return replace(turn, reply=turn.reply.replace(f"{NOT_CAUGHT}Shall", "Before you go, shall"))
            elif pending["operation"] == "book" and ((name := corrected_name(text, self.name)) or (
                    (intro := INTRODUCTION.search(text)) and (name := introduced_name(intro)) and not without_introduction(text).strip(" ,.!?;"))):
                # "My name is Suresh" at the readback corrects the name and keeps the time.
                self.repo.withdraw(self.owner, self.session_id, pending["id"], pending["generation"], "patient_correction")
                self.name = name
                if not self.for_someone_else:
                    self.contact = name
                return self._run_action("prepare_booking", {"slot_id": pending["slot"]["id"]})
        if (pending and not options.get("uncertain") and not private_digits(text) and (set(words.split()) - FILLER or WHICH_ONE.search(words))
                and not agrees(text, pending, self.repo.clock()) and not CONNECTION.fullmatch(words) and not STILL_THERE.fullmatch(words)
                and not any(pattern.search(words) for pattern in (EMERGENCY, RECEPTION, self.medical))):
            # Anything new said during the readback replaces that request. Nothing has been saved.
            self.repo.withdraw(self.owner, self.session_id, pending["id"], pending["generation"], "patient_correction")
            if pending["operation"] != "cancel" and (not self.wish.accepts_time(minutes(pending["slot"]))
                                                     or not self.wish.accepts_day(date.fromisoformat(pending["slot"]["starts_at"][:10]))):
                self.refused_slots.add(pending["slot"]["id"])
            unsure = re.sub(r"^(?:(?:yes|yeah|yep|okay|ok|sure) )+but ", "", words)  # "Yes, but can I come a little late?"
            self.side_question = (unsure != words and bool(SIDE_QUESTION.search(unsure)) and not NEGATION.search(unsure)
                                  and not self._corrects(words, pending)) or bool(NOT_HEARING_ME.search(words)) or not self._corrects(words, pending) and not NEGATION.search(words) and not self.wish.days and (
                bool(SIDE_QUESTION.search(words)) or not NEW_REQUEST.search(words) and not OTHER_PATIENT.search(words))
            if self.side_question and pending["operation"] == "book" and not self.state.slots:
                self.state.slots = [pending["slot"]]  # The same time is asked about again after the answer.
            pending = options["heard_proposal"] = None
            self.refused_readback = True
        if not pending:
            if not options.get("uncertain") and (slot := self.sounds_like_offered(text)):
                self.state.slots = [slot]
                self.asked = replace(self.asked, times=(minutes(slot),), after=None, before=None)
                return self._book_offer(text)
            if unclear := self._unclear_choice(text):
                return unclear
            if not options.get("uncertain") and (step := self._quick_step(text)):
                return step
            if (self.part_missed and not self.action and not self.rescheduling and not (self.wish.names_time or self.wish.days)
                    and len(named := self._named_doctors(text)) == 1):
                # "But I prefer Dr Isha Bhat ..." and then nothing that could be understood.
                doctor = next(row for row in self.schedule[0] if row["id"] in named)
                self.state.slots, self.state.selected_slot, self.state.selected_doctor = [], None, doctor["id"]
                reply = f"Sure, {doctor['name']}. Sorry, I missed the last part. Which day and time would you like?"
                self._remember_phone_turn(text, reply)
                return MiraTurn(reply, "part_missed")
            if self.barged_in and self.last_reply and not (self.heard_before and self._offered_slot()) and LISTENING.fullmatch(words):
                return MiraTurn(self.last_reply, "resumed")  # "Okay" while listening is not an answer.
            if words in {"no", "nope", "no thanks", "no thank you"} and self.talk_doctor and self._asked("other_doctor"):
                self.same_doctor = True  # A no to the other doctor, and not to the time.
                found, reply = self._other_times()
                self.state.slots = found["slots"]
                self._remember_phone_turn(text, reply)
                return MiraTurn(reply, "choices_declined")
            if words in {"no", "nope", "no thanks", "no thank you"} and self.state.slots and not self.booking_completed:
                self._refuse_times(self.state.slots)
                self.state.slots = []
                reply = "No problem, I'll leave those times out. What time would suit you, or would you like a different doctor?"
                self._remember_phone_turn(text, reply)
                return MiraTurn(reply, "choices_declined")
            if (not options.get("uncertain") and (slot := self._offered_slot())
                    and agrees(text, {"operation": "book", "slot": slot}, self.repo.clock())):
                return self._book_offer(text)
            if not options.get("uncertain") and (slot := self._picked_slot(text)):
                self.state.slots = [slot]
                return self._book_offer(text)
            if (not options.get("uncertain") and not self.action and not NOT_A_CHOICE.search(words) and not HEAR_AGAIN.search(words)
                    and (slot := self._new_time(self.wish)) and not decide(text).prepares_nothing):
                self._remember_phone_turn(text, "(The application is asking about the new time.)")
                return self._run_action("prepare_rescheduling", {"appointment_id": self.state.appointments[0]["id"], "slot_id": slot["id"]})
            if CONFIRMATION.fullmatch(words):  # An answer to Mira's last question, so it needs the conversation.
                return await self._plan(text, options.get("final_at"))
        if pending:
            if private_digits(text):
                options["uncertain"] = True
                options["private_verification"] = False
                text = ""
            if not options.get("uncertain") and agrees(text, pending, self.repo.clock()):
                if pending["readback"] == self.heard_readback and not self.doubtful:
                    # They heard this exact question to its end, so a clear yes counts. Recognition can place the start of a word
                    # slightly before its sound, and on 2026-12-24 that made Mira ignore "yes" twice.
                    if not pending["acknowledged"]:
                        self.repo.acknowledge(self.owner, self.session_id, pending["id"], pending["generation"])
                    options["heard_proposal"] = ProposalRef(proposal_id=pending["id"], generation=pending["generation"])
                text = "Yes"
            result = await super().respond(text, **options)
            if result.intent == "slot_unavailable" and pending["operation"] == "book":
                _, reply = self._just_taken(pending["slot"]["id"])
                return MiraTurn(reply, "slot_unavailable")
            if result.intent == "proposal_withdrawn" and pending["operation"] == "book":
                self.dropped_slot = pending["slot"]["id"]
                self.refused_slots.add(self.dropped_slot)
                result.reply = "Okay, I've dropped that request. What time would suit you better?"
            if result.result:
                self.same_doctor = False
            if result.result or result.intent == "proposal_withdrawn":
                self.rescheduling = self.offered_new_booking = False
            if result.result and result.result["operation"] == "book":
                result.reply = f"{self._booked_words(pending['slot'])} Is there anything else I can help with?"
            elif result.result:
                result.reply += " Is there anything else I can help with?"
            if result.result:
                self.booking_completed = True
                if result.result["operation"] == "book":
                    note = self._visit_note(pending["slot"])
                    self.visit_reason = note["concern"]
                    if self.summarise and self.visit_words:
                        self.note_task = asyncio.create_task(self._improve_note(result.result["appointment"]["id"], self.visit_words, note))
                    self.visit_words, self.reason_asked = [], False
                self.asked, self.refused_slots, self.refused_dates = Wish(), set(), set()
                self.talk_doctor = self.dropped_slot = None
                self.when_asked = False
                self.visit = pending["slot"] if result.result["operation"] in {"book", "reschedule"} else None
                self.booked_visit = (f"{pending['slot']['doctor']} on {slot_time(pending['slot'])}"
                                     if result.result["operation"] in {"book", "reschedule"} else None)
                self.heard_readback = None
                self.state.slots = []
                taken = result.result["appointment"]["slot_id"] if "slot_id" in result.result["appointment"] else pending["slot"]["id"]
                self.calendar = [slot for slot in self.calendar if slot["id"] != taken]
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
            question = spoken_question(self.last_reply)  # "Would one of those work for you?" "My name is Joseph." The offer is still open.
            still_open = bool(question and self.state.slots) and not re.search(r"\b(?:help|name|calling|right|anything else)\b", question, re.I)
            return MiraTurn(f"Thank you. {question if still_open else 'How can I help you today?'}", "clarification")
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
        slots = [slot for slot in self.repo.slots(args["doctor_id"]) if (not day or slot["starts_at"][:10] >= day) and not self._refused(slot)]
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
        open_slots = [slot for slot in open_slots if not self._refused(slot)]
        if not args["date"] and len(days := self._whole_wish().days) == 1:
            args = args | {"date": next(iter(days)).isoformat()}  # The search left out the day they named.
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
        wish = self._whole_wish()
        if wish.names_time and choices and not only_these:
            # The search only knows the day, so look for the time they asked for here.
            if args["date"] and date.fromisoformat(args["date"]) not in wish.days:
                wish = replace(wish, days=frozenset({date.fromisoformat(args["date"])}))
            fitting = [slot for slot in open_slots if self._fits(slot, wish)]
            known = {slot["doctor_id"] for slot in self.state.slots}
            if self._named_doctors(self.planned_text or "") == {self.talk_doctor}:
                known = {self.talk_doctor}  # "No no, with Dr Vikram"
            fitting.sort(key=lambda slot: (slot["starts_at"][:10], slot["doctor_id"] not in known, slot["starts_at"]))
            if fitting:
                by_day = list({slot["starts_at"][:10]: slot for slot in reversed(fitting)}.values())[::-1]
                slots = by_day[:3] if len(wish.days) > 1 else fitting[:1]
                self.state.doctors = doctors
                return self._say_offer({"slots": slots}, self._offer(slots))
            self.state.doctors = doctors
            return self._say_offer(*self._asked_instead(choices[0], offered=True) or ({"slots": slots}, self._offer(slots)))
        if self._must_ask_when(slots):
            return self._ask_when(slots)
        repeated = {slot["id"] for slot in slots} == {slot["id"] for slot in self.state.slots}
        self.state.doctors, self.state.slots = doctors, slots
        self.state.selected_doctor = self.state.selected_slot = None
        nobody_free = "Nobody" if args["caller_is_unwell"] else "Sorry, nobody"
        if not slots and open_slots and args["date"]:
            return {"slots": []}, (f"{nobody_free} in {doctors[0]['department']} is free on {date.fromisoformat(args['date']):%A}. "
                                   "Which other day would suit you?")
        if not slots:
            return {"slots": []}, "I couldn't find an open time there. Shall I check another department?"
        if only_these:
            names = list(dict.fromkeys(slot["doctor"] for slot in open_slots))
            missed = (f"{names[0]} is the only doctor free in that department. " if len(names) == 1 else
                      f"The doctors free in that department are {' and '.join(filter(None, [', '.join(names[:-1]), names[-1]]))}. ")
            if repeated:  # The caller has just heard these times.
                return {"slots": slots}, (missed + ("Would another day suit you better?" if len(names) == 1
                                          else "Who would you like to see, or would another day be better?"))
        if not wanted:
            days = self.wish.days or self.asked.days
            nobody = len(days) == 1 and not any(slot["doctor_id"] in {row["id"] for row in doctors} and slot["starts_at"][:10] == next(
                iter(days)).isoformat() for slot in self.calendar)
            missed += (f"{nobody_free} in {doctors[0]['department']} is free on {next(iter(days)):%A}. The nearest I have is this. " if nobody
                       else "I don't have that time, but these are the nearest. ")
        return {"slots": slots}, (f"{missed}In {doctors[0]['department']}, I can offer "
                                  f"{spoken_slots(slots, self.repo.clock(), doctors=True)}. "
                                  f"{'Which one suits you?' if len(slots) > 1 else 'Shall I book that one?'}")

    def _just_taken(self, taken: str) -> tuple[dict, str]:
        """Somebody else booked this time a moment ago. Nothing was saved, so say that and offer what is free now."""
        slot = next((row for row in self.calendar if row["id"] == taken), None)
        self.talk_doctor = slot["doctor_id"] if slot else self.talk_doctor
        with suppress(MiraError):
            self.refresh_schedule()
        self.refused_slots.add(taken)
        self.asked = replace(self.asked, times=(), days=frozenset({date.fromisoformat(slot["starts_at"][:10])}) if slot else self.asked.days)
        self.wish = Wish()
        found, reply = self._other_times(opening="Sorry, that time was just taken, so nothing is booked. ")
        self.state.slots, self.state.selected_slot = found["slots"], None
        self._remember_phone_turn("(That time was taken by someone else.)", reply)
        return {"intent": "slot_unavailable", "slots": found["slots"]}, reply

    def _next_question(self) -> str:
        """A question that fits this point of the call, different from the last one."""
        if self.rescheduling and not self.state.slots:
            choices = ["What other day or time would suit you?", "Which day would be better for you?"]
            return next((choice for choice in choices if choice not in self.last_reply), choices[0])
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
        said = clean_reply(said)
        spelled = {letters.replace(" ", "") for letters in re.findall(r"\b\w(?: \w\b){2,}", said)}  # "k i s h o r e"
        return name if set(phone_name_key(name).split()) <= {*said.split(), *spelled} else None

    def _visit_note(self, slot: dict | None) -> dict:
        department = self._doctor(slot["doctor_id"]).get("department") if slot else None
        return rule_note(self.visit_words) | {"recommended_department": department}

    async def _improve_note(self, appointment: int, turns: list[tuple[str, bool]], note: dict) -> None:
        """A clearer note than the caller's own words. If this fails, those stay."""
        try:
            async with asyncio.timeout(8):
                response = await self.summarise(note_request(turns), NOTE_CONFIG)
            text = "".join(part.text or "" for part in response.candidates[0].content.parts or [])
            better = checked_note(text, turns)
            if better | {"recommended_department": note["recommended_department"]} != note:
                await asyncio.to_thread(self.repo.save_visit_note, self.owner, self.session_id, appointment, note | better)
                self.visit_reason = better["concern"] or self.visit_reason
        except (TimeoutError, RuntimeError, OSError, ValueError, IndexError, AttributeError, MiraError) as error:
            logger.warning("Mira kept the caller's own words as the visit note: %s", type(error).__name__)

    async def finish_note(self) -> None:
        """The call is over. Give a note that is still being written a moment."""
        if self.note_task and not self.note_task.done():
            await asyncio.wait({self.note_task}, timeout=3)

    def _wait_for(self, tool: str, args: dict, field: str) -> tuple[dict, str]:
        self.action = tool, args
        self.awaiting = field
        return {"outcome": "awaiting_caller"}, self._question()

    def _execute(self, name: str, args: dict, **options) -> tuple[dict, str]:
        if name == "request_reception_callback":
            if not self.caller and not self.callback:
                return self._wait_for(name, args, "phone")
            self.repo.request_reception_callback(self.owner, self.session_id, self.callback)
            return {"intent": "phone_handoff"}, "I've requested a callback from reception."
        if name == "tell_saved_name":
            return self._saved_name()
        if name == "clarify_record_date":
            self.appointment_date_pending = True
            return {"intent": "clarification"}, "Which calendar date should I check for your appointment?"
        if name == "get_patient_appointments":
            self.appointment_date_pending = False
            purpose = (args := dict(args)).pop("purpose", "check")
            given = self._said_name(args.pop("patient_name", None))
            if given and (not self.name or self.awaiting == "name"):
                # The model understood "That's not right. The Kishore, k i s h o r e." On 30 December 2026 it could not pass that on.
                self.name, self.action, self.awaiting, self.attempts = given, None, None, 0
                if not self.for_someone_else:
                    self.contact = given
            if purpose == "check" and self.booked_visit and not any(args.values()):
                return {"intent": "booked_visit"}, f"Your visit is with {self.booked_visit}. Is there anything else I can help with?"
            if purpose == "move":
                self.rescheduling, self.wanted = True, self.wish  # "Make it eleven" is kept while Mira checks who is calling.
                name, args = "start_rescheduling", {}
            elif purpose == "cancel":
                name, args = "start_cancellation", {}
        if name in {"start_cancellation", "prepare_cancellation"} and self.planning and (held := self._held_back(decide(self.planned_text or ""), "cancel it")):
            return held
        if name in {"initiate_patient_verification", "get_verification_status"}:
            return {"outcome": "unavailable"}, "Hospital reception can help with verification."
        if (name == "transfer_to_receptionist" and args["reason"] == "emergency" and self.planning and self.headache_check is None and not self.for_someone_else
                and HEADACHE.search(clean_reply(" ".join([*(said for said, _ in self.visit_words), self.planned_text or ""])))
                and not any(rule.search(clean_reply(self.planned_text or "")) for rule in (EMERGENCY, POSSIBLE_EMERGENCY, HEADACHE_SIGN))):
            # "Headache for two days, and now vomiting" ended the call at once. Say 112 and ask, before anyone is sent away.
            self.headache_check = self.sympathised = True
            return {"outcome": "asked_danger_signs", "intent": "emergency_check", "spoken": HEADACHE_CHECK}, HEADACHE_CHECK
        if name == "transfer_to_receptionist":
            result = self._handoff(args["reason"])
            return {"outcome": "requested", "intent": result.intent}, result.reply
        if name == "prepare_booking":
            meant, unclear = (args["slot_id"], self.planning and self._held_back(decide(self.planned_text or ""))) if self.awaiting else self._meant(args["slot_id"])
            if unclear:
                return unclear
            args = dict(args) | {"slot_id": meant}
            self.action = self.awaiting = None
            whom, given = args.pop("booking_for", None), self._said_name(args.pop("patient_name", None))
            if whom == "someone_else" and not self.for_someone_else:
                self.for_someone_else, self.own_name, self.name = True, self.name, None
            elif whom == "caller" and self.for_someone_else:
                self.for_someone_else, self.name = False, self.own_name or (None if self.known else self.name)
            if given:
                self.name = given
            if self.rescheduling and not self.state.appointments:
                self.rescheduling = self.offered_new_booking = False  # There is no visit to move, so they want a new one.
            if self.rescheduling:
                raise MiraError("resolve_rescheduling", "We're checking an existing appointment. Would you like to book a new one instead?", 422)
            if shown := self.openings.get(args["slot_id"]):
                args = args | {"slot_id": shown["id"]}
            elif self.planning and len(self.state.slots) == 1 and not self.wants_colleague and agrees(
                    self.planned_text or "", {"operation": "book", "slot": self.state.slots[0]}, self.repo.clock()):
                args = args | {"slot_id": self.state.slots[0]["id"]}  # A yes to the only offer. The model's own time doesn't exist.
            elif args["slot_id"] not in {slot["id"] for slot in self.state.slots[:3]}:
                if known := self._already_said():
                    return known
                own = next((slot for slot in self.calendar if slot["doctor_id"] == self.talk_doctor), None)
                if self.planning and own and (self._whole_wish().names_time or self._whole_wish().days):
                    # The time they named is taken: say so, with the closest one that is free.
                    return self._say_offer(*self._asked_instead(own, offered=False) or self._other_times())
                raise MiraError("slot_unavailable", self._next_question(), 422)
            chosen = next((slot for slot in [*self.calendar, *self.state.slots] if slot["id"] == args["slot_id"]), None)
            if chosen and self._must_ask_when([chosen]):
                return self._ask_when([chosen])
            if self.planning and chosen and self._not_agreed(chosen):
                self.talk_doctor = self.talk_doctor or chosen["doctor_id"]
                self._record(name, "refused_time")
                return self._say_offer(*self._other_times())
            if self.planning and chosen and (instead := self._asked_instead(
                    chosen, offered=chosen["id"] in {slot["id"] for slot in self.state.slots})):
                found, reply = instead
                if not (len(found["slots"]) == 1 and found["slots"][0]["doctor_id"] == chosen["doctor_id"]
                        and self._fits(found["slots"][0], self._whole_wish())):
                    return self._say_offer(found, reply)
                self._record(name, "asked_time_first")
                args = args | {"slot_id": found["slots"][0]["id"]}
            if self.ask_reason and not self.reason_asked and not told_reason(self.visit_words):
                self.reason_asked = True
                return self._wait_for(name, args, "reason")
            known = None if self.for_someone_else else self.known
            if not self.name and not known:
                return self._wait_for(name, args, "name")
            if not self.caller and not self.callback:
                return self._wait_for(name, args, "phone")
            try:
                proposal = self.repo.prepare_phone_booking(
                    self.owner, self.session_id, args["slot_id"], self.name or known, self.callback,
                    spoken_name=self.name or first_name(known), for_other=self.for_someone_else, visit=self._visit_note(chosen),
                )
            except MiraError as error:
                if error.code == "slot_unavailable":
                    return self._just_taken(args["slot_id"])
                if error.code != "full_name_required":
                    raise
                self._wait_for(name, args, "name")
                return {"outcome": "awaiting_caller"}, str(error)
            self.state.selected_slot = proposal["slot"]["id"]
            self.state.selected_doctor = proposal["slot"]["doctor_id"]
            return {"proposal": proposal}, proposal["readback"]
        if name == "prepare_rescheduling" and self.snapshot()["verified_patient"]:
            meant, unclear = self._meant(args["slot_id"])
            if unclear:
                return unclear
            args = args | {"slot_id": meant}
        if name == "prepare_rescheduling" and (shown := self.openings.get(args.get("slot_id"))):
            args = args | {"slot_id": shown["id"]}
        if name == "prepare_rescheduling" and self.planning and self.snapshot()["verified_patient"]:
            chosen = next((slot for slot in [*self.calendar, *self.state.slots] if slot["id"] == args["slot_id"]), None)
            visit = next((row for row in self.state.appointments if row["id"] == args["appointment_id"]), None)
            if chosen and self._not_agreed(chosen):
                self.rescheduling = True
                return self._say_offer(*self._other_times())
            if chosen and visit and chosen["doctor_id"] == visit["doctor_id"]:
                moving, self.rescheduling = self.rescheduling, True
                instead = self._asked_instead(chosen, offered=chosen["id"] in {slot["id"] for slot in self.state.slots})
                if instead and not (len(instead[0]["slots"]) == 1 and self._fits(instead[0]["slots"][0], self._whole_wish())):
                    return self._say_offer(*instead)
                self.rescheduling = moving
                if instead:
                    self._record(name, "asked_time_first")
                    args = args | {"slot_id": instead[0]["slots"][0]["id"]}
        if name == "prepare_rescheduling" and not self.snapshot()["verified_patient"]:
            self.rescheduling, self.wanted = True, self.wish
            name, args = "start_rescheduling", {}
        if name in PRIVATE_TOOLS | PRIVATE_LOOKUPS:
            if not self.caller:
                result = self._handoff("verification_help")
                return {"outcome": "awaiting_caller", "intent": result.intent}, result.reply
            if self.new_number and not self.booking_completed and not self.snapshot()["verified_patient"]:
                self.offered_new_booking, self.rescheduling = True, False
                return {"intent": "no_saved_visit"}, NO_SAVED_VISIT
            if not self.snapshot()["verified_patient"]:
                claimed = self.name or (self.known if self.known and " " not in phone_name_key(self.known) else None)
                if not claimed:
                    if self.planning and self.awaiting == "name":  # Still no name, so never the same question again and again.
                        self.attempts += 1
                        if self.attempts >= 3:
                            turn = self._visit_stays_closed()
                            return {"intent": turn.intent}, turn.reply.replace("the day and time, or the doctor's name", "a name")
                    return self._wait_for(name, args, "name")
                if self.repo.needs_doctor(self.owner, self.session_id, claimed, greeted=bool(self.known)):
                    if self.doctor_attempts >= 2 or (not self._knows_visit_time() and self.doctor_attempts >= 2):
                        turn = self._visit_stays_closed()
                        return {"intent": turn.intent}, turn.reply
                    if not self.snapshot()["verified_patient"]:
                        return self._wait_for(name, args, "doctor")
                self.name = claimed
                if not self.snapshot()["verified_patient"] and not self.repo.verify_phone(self.owner, self.session_id, self.name):
                    result, _ = self._wait_for(name, args, "name")
                    return result | {"intent": "patient_lookup_unmatched"}, NO_MATCH
        if name == "start_rescheduling":
            return self._start_rescheduling()
        if name == "start_cancellation":
            return self._start_cancellation()
        if name == "get_patient_appointments":
            day, self.proved_day = self.proved_day, None
            if day and not any(args.get(key) for key in ("day", "history", "latest", "appointment_id")):
                result, reply = self._read_appointments(**args | {"day": day, "next_visit": False})
                return result, f"Yes, {reply}" if result["appointments"] else reply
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
            if self.planning and args["department_id"] not in {"general-medicine", "paediatrics"} and self._needs_family_doctor():
                args = args | {"department_id": "general-medicine"}
            result, reply = self._find_appointments(args)
            if args["caller_is_unwell"] and result.get("intent", "reply") == "reply" and "proposal" not in result:
                reply = self._with_care(reply, unwell=True)
            return result | {"spoken": reply}, reply
        if name == "reply":
            self._record(name, "requested")
            words, note = split_notes(args["text"])
            if not words:  # Only a note, beside another tool. It must not be spoken.
                self.feeling = ""
                return {"intent": "reply", "outcome": "no_words", "spoken": MISSED}, MISSED
            result, reply = self._reply(args | {"text": words})
            if "outcome" not in result and "proposal" not in result:  # Only for her own words, never for the application's.
                if reply != args["text"]:
                    result = result | {"spoken": reply}  # So the next turn builds on what was said, and not on what was cut.
                self.feeling = feeling_note(args.get("feeling")) or note
            elif "proposal" not in result:
                result, reply, hers = self._keep_her_words(self._natural(words), result, reply)
                self.feeling = (feeling_note(args.get("feeling")) or note) if hers else ""
            if result.get("intent") == "reply" and "proposal" not in result:
                spoken = self._with_care(reply)
                cares = CARE_WORDS.search(spoken.replace("’", "'"))
                if HEAVY_DELIVERY.search(self.feeling) or cares and LIGHT_DELIVERY.search(self.feeling):
                    self.feeling = "gentle concern" if cares else ""
                if spoken != reply:
                    result, reply = result | {"spoken": spoken}, spoken
            return result, reply
        if name == "ask_clarification" and not (self.asked_reason or self.rescheduling) and (
                args["subject"] in {"doctor", "specialty"} or (
                    args["subject"] in {"intent", "date", "time"} and not self.state.slots and not self.state.selected_doctor
                    and BOOKING_WISH.search(clean_reply(self.planned_text or "")))):
            self._record(name, "requested")
            self.asked_reason = True
            return {"outcome": "clarification", "subject": "reason"}, (
                "Of course. What would you like to see a doctor about? If you have a doctor in mind, tell me their name.")
        if name == "ask_clarification" and args["subject"] in {"date", "time"} and (known := self._already_said()):
            return known
        if name == "get_available_slots":
            if self.planning and not args["local_time"] and len(self.wish.times) == 1:
                args = args | {"local_time": f"{self.wish.times[0] // 60:02d}:{self.wish.times[0] % 60:02d}"}
            result, reply = super()._execute(name, args, **options)
            result = result | {"slots": [slot for slot in result["slots"] if not self._refused(slot)]}
            self.state.slots = [slot for slot in self.state.slots if not self._refused(slot)]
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
            if len(result["doctors"]) == 1 and (slots := [
                    slot for slot in self.repo.slots(result["doctors"][0]["id"]) if self._allowed(slot)][:3]):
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
