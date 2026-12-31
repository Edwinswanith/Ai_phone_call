"""What Mira must notice (emergencies) and must never say (facts, advice and promises that nobody gave her).

The model is told the same things, but a caller's safety must not depend on the model alone.
"""

import re

# ---------------------------------------------------------------- Emergencies

_PILLS = r"(?:tablets?|pills?|capsules?|medicines?|syrups?|painkillers?|sleeping pills?)"
_SWALLOWED = r"(?:took|taken|taking|swallowed|ate|eaten|drank|had)"
_TOO_MANY = (r"(?:[4-9]|[1-9]\d+|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|thirty|all|many|several|lots? of|(?:whole|full|entire)(?: \w+){0,2})")
_MISTAKE = r"(?:by mistake|mistakenly|accidentally|at once|at a time|together|in one go|at the same time)"
# A reaction to a medicine, food or sting that reaches the face or the throat can close the airway.
_REACTION = r"(?:tablets?|medicines?|medication|pills?|capsules?|syrup|injections?|antibiotics?|vaccine|drops|allerg\w+|stung|sting|bee|wasp|eating|ate)"
_AIRWAY = (r"(?<!no )(?<!not )(?:(?:face|tongue|lips?|throat|mouth)(?: (?:is|are|has|have|got|getting|become|became|also|suddenly|all|very|badly))* (?:swell\w*|swollen)"
           r"|swell\w*(?: (?:in|on|of|my|the|his|her))* (?:face|tongue|lips?|throat|mouth))")
_DANGER = re.compile(
    r"\b(?:(?:can't|cannot|can not|couldn't|unable to|not able to|not) (?:\w+ )?(?:breathe|breath|breathing)"
    r"|(?:stopped|struggling|gasping) (?:to |for )?(?:breathe|breathing|breath|air)|chok(?:ing|ed)"
    r"|(?:not|isn't|won't|doesn't|can't|cannot|never|stopped) (?:be )?(?:waking|wake|woken|respond\w*|gain\w* consciousness)"
    r"|unconscious|unresponsive|lost consciousness|no pulse"
    r"|heart attack|cardiac arrest|(?:severe|bad|terrible|crushing|heavy|unbearable|extreme|too much|very) (?:\w+ )?chest pain"
    r"|chest pain (?:is )?(?:and|with) (?:\w+ ){0,3}(?:sweat\w*|breath\w*|vomit\w*|left (?:arm|hand|shoulder))"
    r"|(?:heavy|severe|too much|lot of|non ?stop|profuse|uncontrolled) (?:\w+ )?bleeding|bleeding (?:heavily|badly|a lot|(?:is )?(?:won't stop|not stopping|non ?stop))"
    r"|(?:face|mouth) (?:is |has )?(?:droop\w*|twisted)|(?:having|getting|got) (?:a )?(?:fits?|seizures?|convulsions?)|convulsing"
    r"|(?:snake|scorpion) ?bit(?:e|ten)|bitten by a (?:snake|scorpion)|electric shock|electrocuted|drown(?:ed|ing)"
    r"|(?:took|taken|swallowed|ate|drank|had) (?:\w+ ){0,3}(?:too many|overdose|poison|acid|bleach|phenyl|kerosene|whole strip)"
    r"|overdosed?|poison(?:ed|ing)"
    rf"|{_SWALLOWED} (?:\w+ ){{0,2}}{_TOO_MANY} (?:\w+ ){{0,3}}{_PILLS}(?: \w+){{0,3}} {_MISTAKE}"
    rf"|{_MISTAKE} (?:\w+ ){{0,3}}{_SWALLOWED} (?:\w+ ){{0,2}}{_TOO_MANY} (?:\w+ ){{0,3}}{_PILLS}"
    rf"|{_REACTION}\b.{{0,80}}\b{_AIRWAY}|{_AIRWAY}\b.{{0,80}}\b{_REACTION}"
    r"|kill (?:myself|himself|herself|themselves)|suicid\w*|end my life|(?:want|going) to die|don't want to live|hurt myself|harm myself"
    r"|labou?r pains?|water (?:has )?broke"
    r"|(?:need|send|call|want|get) (?:\w+ ){0,3}ambulance|(?:an|is|medical|its|it's|have) emergency"
    r"|saans nahi|behosh|dil ka daura|khoon (?:beh|bah))\b"
)
# These are often old news or a routine visit, so Mira asks before she sends anyone to 112.
_POSSIBLE = re.compile(
    r"\b(?:stroke|collapsed|fainted|passed out|chest pain|chest is (?:paining|hurting)|"
    r"(?:breathing|breath) (?:problem|difficulty|trouble|issue)s?|(?:difficulty|trouble|problem) (?:in |with )?breathing|breathless\w*|"
    r"short(?:ness)? of breath|paraly[sz]\w*|(?:road |bike |car )?accident|head injury|vomiting blood|blood vomit\w*|"
    rf"{_SWALLOWED} (?:\w+ ){{0,5}}{_PILLS}(?: \w+){{0,2}} (?:by mistake|mistakenly|accidentally)|(?:by mistake|mistakenly|accidentally) (?:\w+ ){{0,3}}{_SWALLOWED} (?:\w+ ){{0,4}}{_PILLS}|"
    r"(?:tongue|lips?) (?:is |are )?(?:swell\w*|swollen))\b"
)
_NOT_THIS = re.compile(r"\b(?:no(?: \w+)?|(?:not|isn't|don't have|doesn't have|didn't have|without|never had|nothing like)(?: \w+){0,2}) $")
_OLD_NEWS = re.compile(
    r"\b(?:last (?:year|month|week)|(?:years?|months?|weeks?|days) (?:ago|back)|previously|in the past|history of|long back|"
    r"follow ?up|used to|recovered|after (?:his|her|my|the|a) (?:heart attack|stroke)|(?:19|20)\d\d)\b"
)
_NOW = re.compile(r"\b(?:now|right now|just now|currently|again|today|at the moment|this minute)\b")
_PLACE = re.compile(r"\bemergency (?:department|ward|room|number|contact|section|unit|services?|entrance|block|facility|doctor)\b"
                    r"|\b(?:do you have|is there|are there) (?:an? |any )?(?:\w+ )?(?:emergency|ambulance)\b")


class _Rule:
    """Has the same ``search`` as a compiled pattern, but also understands "no", "last year" and "is there a"."""

    def __init__(self, pattern: re.Pattern):
        self.pattern = pattern

    def search(self, words: str) -> bool:
        words = _PLACE.sub(" ", " ".join(words.casefold().replace("’", "'").replace(",", " ").split()))
        if _OLD_NEWS.search(words) and not _NOW.search(words):
            return False
        # "Not breathing" and "isn't waking up" carry their own "not", so look only at the words before the match.
        return any(not _NOT_THIS.search(words[:match.start()]) for match in self.pattern.finditer(words))


EMERGENCY = _Rule(_DANGER)
POSSIBLE_EMERGENCY = _Rule(_POSSIBLE)
EMERGENCY_CHECK = "If this is happening right now, please call 1 1 2 straight away. Is it happening now?"
# "A little bleeding in my hand" ended a booking on 28 December 2026. Ask how bad it is first, and say 112 in the same breath.
_SMALL = r"(?:little|small|slight|slightly|minor|bit|tiny|mild|few drops)"
MINOR_BLEEDING = re.compile(rf"\b{_SMALL}\b(?: \w+){{0,3}} (?:bleeding|blood)\b|\b(?:bleeding|blood)\b(?: \w+){{0,2}} {_SMALL}\b|\b{_SMALL} (?:cut|wound)\b.*\b(?:bleeding|blood)\b")
NOT_MINOR = re.compile(r"\b(?:head|eyes?|vomit\w*|cough\w*|stool|motion|urine|pregnan\w*|neck|chest|stomach|baby|deep|accident|knife|glass|faint\w*|dizz\w*|giddi\w*)\b")
BLEEDING_CHECK = "If the bleeding is heavy or not stopping, please call 1 1 2 straight away. Is it heavy, or not stopping?"
BLEEDING_BAD = re.compile(r"^(?:(?:oh|please|madam|sir|so|um|uh) )*(?:yes|yeah|yep|ya|haan)\b|\b(?:not|isn't|won't|doesn't|didn't|hasn't|can't|never) (?:\w+ )?stop\w*|"
                          r"\bstill (?:bleeding|coming|flowing)|\b(?:a lot|too much|worse|more and more)\b|(?<!not )(?<!not that )(?<!not so )(?<!not very )(?<!no )(?<!isn't )\bheavy\b")
BLEEDING_FINE = re.compile(r"\b(?:no|nope|nahi|not (?:that |so |very )?(?:heavy|much|serious)|stopped|little|small|minor|slight)\b")
# On 30 December 2026 a caller said twice that a headache was very severe, and nobody asked about danger signs.
_ACHE = r"(?:head ?aches?|head pain|head (?:is |was )?(?:paining|hurting|aching)|migraines?)"
_SEVERE = r"(?:severe\w*|unbearable|worst|terrible|horrible|extreme\w*|intense|excruciating|sudden|suddenly|(?:very|too|so|really) (?:bad|badly|much|strong|heavy)|killing me)"
_SIGN = (r"(?:faint\w*|passed out|black ?outs?|unconscious|confus\w*|numb\w*|paraly\w*|weak\w*|stiff neck|neck (?:is )?stiff\w*|fits?|seizures?|slurr\w*|"
         r"(?:can't|cannot|not able to|unable to|trouble|difficulty|problem) (?:\w+ )?(?:see\w*|speak\w*|talk\w*|walk\w*)|"
         r"(?:blur\w*|double|loss of|losing) ?(?:\w+ )?(?:vision|sight|eyesight)|vision (?:is )?(?:blur\w*|gone|problem)|blurr\w*)")
HEADACHE = re.compile(rf"\b{_ACHE}\b")
SEVERE_HEADACHE = _Rule(re.compile(
    rf"\b{_SEVERE} (?:\w+ ){{0,2}}{_ACHE}\b|\b{_ACHE} (?:\w+ ){{0,3}}(?<!not )(?<!not so )(?<!not that ){_SEVERE}\b"))
VOMITING = _Rule(re.compile(r"\b(?:vomit\w*|throwing up|threw up)\b"))
HEADACHE_CHECK = ("That sounds really painful. If you also have fainting, confusion, weakness on one side, or trouble seeing or speaking, please call 1 1 2 straight away. "
                  "Do you have any of these now?")
HEADACHE_SIGN = _Rule(re.compile(rf"\b{_SIGN}\b"))
NO_SIGNS = re.compile(r"^(?:(?:oh|okay|ok|um|uh|so|well) )*(?:no|nope|nahi|nothing|none|not at all|not (?:now|really|any)|i don't(?: have)?|only (?:the |a |my )?(?:head|pain))\b")
HAPPENING_NOW = re.compile(r"^(?:(?:oh|please|madam|sir|so|um|uh) )*(?:yes|yeah|yep|ya|haan|now|right now|just now|(?:it is|it's)(?= (?:happening|now)|$))\b")

# ---------------------------------------------------------------- Things Mira may not say

_QUESTION = re.compile(
    r"^(?:(?:and|so|or|okay|sure|then|now|also|just to check|\w+ [a-z]+)[, ]+)?(?:do|does|did|are|is|was|were|would|will|shall|should|could|can|may|have|has|"
    r"which|what|when|where|who|how)\b[^?]*\?$")
_DOES_NOT_KNOW = re.compile(
    r"\b(?:(?:don't|do not) (?:know|have (?:\w+ ){0,5}(?:information|details?|idea|access|prices?|fees?|list|answer)|handle|deal)|"
    r"(?:can't|cannot|couldn't|not able to|unable to|not allowed to) (?:\w+ )?(?:say|tell|confirm|check|see|give|help|advise|answer|share|quote|suggest|look|find|provide|promise)|"
    r"not sure|no information|(?:isn't|aren't|is not|not) something (?:i|we)|(?:reception|front desk|billing|hospital|staff) (?:\w+ )?(?:can|will|would|could|may)|"
    r"(?:doctor|dr \w+|dr \w+ \w+|they|he|she) (?:can|will|would|could|may|should) (?:\w+ )?(?:advise|check|tell|decide|explain|help|guide|examine|look|see|answer|suggest))\b")
_HOSPITAL = re.compile(
    r"\b(?:fees?|costs?|charg(?:e|es|ed)|prices?|payments?|rupees?|discounts?|free of (?:cost|charge)|upi|"
    r"insurance|insured|cashless|mediclaim|pay(?:ing)? (?:\w+ )?(?:at|by|in|on|online|with|through|after|before|when|there|here)|"
    r"(?:main|front|side|back|hospital) (?:gate|entrance|door)|address|located|landmark|street|road|floor|near the|opposite|parking|"
    r"24 hours|24x7|24/7|round the clock|visiting hours|(?:we're|we are|hospital is|always) open|open (?:all|every|on|from|till|until)|"
    r"pharmacy|canteen|wheelchairs?|ambulances?|x ?rays?|mri|ct scans?|scan(?:ning)? facility|walk ?ins?|"
    r"(?!reception|front|help|enquiry|information|hospital|the|this|that|your|our|my|a)\w+ (?:desk|counter))\b")
# Nobody told Mira how many minutes before a visit people should come.
_ARRIVE_EARLY = re.compile(r"\b(?:arrive|reach|come|be (?:here|there)|get here)\b(?!.*\d:\d\d).*\b(?:\d+|five|ten|fifteen|twenty|thirty|half an) (?:to \w+ )?(?:minutes?|mins|hour)\b.*\b(?:before|early|earlier|prior|ahead)\b")
_MEDICINE = (r"(?:medicines?|medications?|tablets?|pills?|syrups?|drops|ointment|painkillers?|antibiotics?|injections?|insulin|ors|steam|gargl\w*|"
             r"water|fluids?|rest|food|exercise|ice|compress|dose|dosage|treatment)")
_ADVICE = re.compile(
    rf"\b(?:you|he|she|they|patient) (?:should|must|need to|can|could|may|have to|has to|ought to|might want to) (?:\w+ ){{0,3}}"
    rf"(?:stop|avoid|drink|eat|rest|apply|skip|continue|increase|reduce|gargle|(?:take|use|start|try|keep) (?:\w+ ){{0,4}}{_MEDICINE})\b"
    rf"|^(?:please |just |try to |meanwhile |for now |until then )*(?:drink|avoid|eat|apply|gargle|stay hydrated|(?:take|stop|use|try|keep|skip|get|continue) (?:\w+ ){{0,4}}{_MEDICINE})\b"
    # "Try to keep her off that leg" is advice too, however kindly it is meant.
    r"|\bkeep (?:\w+ ){0,3}off (?:\w+ ){1,2}(?:leg|foot|knee|ankle|arm|hand|shoulder|back)\b|\b(?:don't|do not|not to|never|avoid) (?:\w+ ){0,3}(?:put\w* (?:\w+ ){0,2}weight|walk\w*|bend\w*|lift\w*|massag\w*)\b"
    r"|\b(?:keep|make|let) (?:him|her|them|your \w+) (?:\w+ )?(?:rest\w*|warm|hydrated|lying|lie|sleep\w*)\b"
    r"|\b(?:nothing (?:serious|to worry)|not (?:serious|dangerous)|(?:you|he|she|they)(?:'ll| will) be (?:fine|alright|all right|okay|cured)|will cure)\b")
# "Get some good rest today, Arun" is how people say goodbye. It names no treatment.
_KIND_WISH = re.compile(r"^(?:(?:please|just|now|so|and|go and|try to) )*(?:get|have) (?:some |a )?(?:(?:good|nice|little|proper|bit of) ){0,2}rest(?: (?:now|today|tonight|okay|and stay warm|[a-z]+)){0,3}$")
_ILLNESS = re.compile(
    r"\b(?:viral|infection|infected|flu|influenza|dengue|malaria|typhoid|covid|migraine|arthritis|ulcers?|gastritis|acidity|diabetes|fractured?|"
    r"sprain|allerg\w+|asthma|cancer|pneumonia|bronchitis|sinusitis|tonsillitis|eczema|psoriasis|anaemia|anemia|hypertension|vertigo|"
    r"appendicitis|kidney stones?|jaundice|depression|slipped disc|cataract)\b")
_DIAGNOSING = re.compile(r"\b(?:probably|likely|might be|may be|could be|must be|sounds like|looks like|seems|it's|it is|that's|that is|this is|you have|you've got)\b")
_DONE = r"(?:reserved|booked|scheduled|arranged|fixed|blocked|held|saved|cancell?ed|moved|confirmed|rescheduled|changed|registered|updated|completed|finalised|finalized|set)"
_CLAIM = re.compile(
    rf"\b(?:i|we)(?:'ve| have| just)? (?:\w+ )?(?!can\b){_DONE}\b|\bhave you (?:\w+ )?(?:down|booked|scheduled|confirmed)\b"
    # "Your appointment with Dr Dev Malhotra for tomorrow at 9:00 AM is all set" has many words in between.
    rf"|\b(?:appointment|visit|slot|booking|time|change)(?: (?!is\b|was\b|if\b|once\b|when\b)\S+){{0,16}}(?:'s| is| has been| was) (?:\w+ ){{0,2}}{_DONE}\b|\b(?:it's|it is|that's|that is|you're|you are|everything is) (?:\w+ )?{_DONE}\b"
    r"|^(?:\w+ )?all (?:done|set)\b|^(?:great |okay |perfect )?done\b")
# "Your booking is with Dr Dev tomorrow" is a claim too, until there is a booking.
_HAS_BOOKING = re.compile(r"\byour (?:appointment|booking|visit)(?: (?!is\b)\S+){0,10}(?:'s| is) (?:with|on|at|for|today|tomorrow)\b")
_OTHER_CHANGE = re.compile(r"\b(?:cancell?ed|moved|rescheduled|changed|updated|registered)\b")
_FAREWELL = re.compile(r"^(?:(?:\w+ ){0,2}(?:we'll|we will|i'll) )?(?:\w+ )?see you\b")
_PROMISE = re.compile(
    r"\b(?:i|we|someone|somebody|reception|they|the doctor|the hospital)(?:'ll| will| can) (?:\w+ )?(?:call you|message|text you|sms|email|whatsapp|"
    r"send|notify|remind|contact you|inform|let the doctor|tell the doctor|transfer|connect you)\b"
    r"|\byou(?:'ll| will) (?:\w+ )?(?:get|receive) (?:\w+ ){0,2}(?:sms|message|text|call|email|confirmation|reminder|link)\b")
_PRAISE = re.compile(
    r"\b(?:best doctor|(?:very|highly|most|well) (?:experienced|qualified|skilled|respected|known)|experienced|renowned|expert|"
    r"years of experience|(?:excellent|great|wonderful|very good|good|top) (?:doctor|specialist|choice of doctor))\b")
# "Our staff will help when you arrive" sounds kind, but nobody was told to wait there.
_WAITING = re.compile(r"\b(?:staff|nurses?|someone|somebody|team|attendants?|we|i)(?:'ll| will) (?:\w+ ){0,2}(?:help|assist|meet|receive|wait|waiting|be there|be ready|ready)\b.{0,30}\b(?:arrive|reach|get here|come in|entrance|gate|door)\b")
# "Fever is very common in kids" is meant kindly, but it is a medical opinion.
_COMFORT = re.compile(r"\b(?:is|are|it's|that's) (?:(?:very|quite|so|pretty|really|just|usually|totally) )?(?:common|normal)\b(?! (?:hours?|times?|timings?))")
REPLACEMENT = {"hospital": "I don't have that information on this line.", "medical": "A doctor can advise you on that.",
               "arrival": "Please come a little early."}


def _plain(sentence: str) -> str:
    return " ".join(re.sub(r"[,!;:\"]", " ", sentence.casefold().replace("’", "'").replace("dr.", "dr").replace("-", " ")).split())


def claims_booking(sentence: str) -> bool:
    """Whether Mira is about to say that a new appointment already exists."""
    words = _plain(sentence)
    return not _QUESTION.search(words) and not _OTHER_CHANGE.search(words) and bool(
        _CLAIM.search(words.rstrip(".?")) or _HAS_BOOKING.search(words))


def unsupported(sentence: str, said: str = "", *, booked: bool = False) -> str | None:
    """Why Mira may not say this sentence, or None. ``said`` is what the caller has said on this call."""
    words = _plain(sentence)
    asking = bool(_QUESTION.search(words))
    words = words.rstrip(".?")
    if _ADVICE.search(words) and not _KIND_WISH.search(words):
        return "medical"
    if not asking and _CLAIM.search(words) or not booked and (
            _FAREWELL.search(words) or not asking and _HAS_BOOKING.search(words)):
        return "claim"
    if not asking and _COMFORT.search(words):
        return "comfort"
    if not asking and _ARRIVE_EARLY.search(words):
        return "arrival"
    if not asking and _WAITING.search(words):
        return "hospital"
    if asking or _DOES_NOT_KNOW.search(words):
        # "I'm not sure, the fee is five hundred" still states a price.
        return "hospital" if not asking and re.search(r"\b(?:fees?|costs?|charges?|price) (?:is|are|will be|would be) (?!not\b|something)", words) else None
    if _HOSPITAL.search(words):
        return "hospital"
    if _DIAGNOSING.search(words) and any(match[0] not in said.casefold() for match in _ILLNESS.finditer(words)):
        return "medical"
    return "claim" if _PROMISE.search(words) or _PRAISE.search(words) else None
