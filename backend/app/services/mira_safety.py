"""What Mira must notice (emergencies) and must never say (facts, advice and promises that nobody gave her).

The model is told the same things, but a caller's safety must not depend on the model alone.
"""

import re

# ---------------------------------------------------------------- Emergencies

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
    r"|kill (?:myself|himself|herself|themselves)|suicid\w*|end my life|(?:want|going) to die|don't want to live|hurt myself|harm myself"
    r"|labou?r pains?|water (?:has )?broke"
    r"|(?:need|send|call|want|get) (?:\w+ ){0,3}ambulance|(?:an|is|medical|its|it's|have) emergency"
    r"|saans nahi|behosh|dil ka daura|khoon (?:beh|bah))\b"
)
# These are often old news or a routine visit, so Mira asks before she sends anyone to 112.
_POSSIBLE = re.compile(
    r"\b(?:stroke|collapsed|fainted|passed out|chest pain|chest is (?:paining|hurting)|"
    r"(?:breathing|breath) (?:problem|difficulty|trouble|issue)s?|(?:difficulty|trouble|problem) (?:in |with )?breathing|breathless\w*|"
    r"short(?:ness)? of breath|paraly[sz]\w*|(?:road |bike |car )?accident|head injury|vomiting blood|blood vomit\w*)\b"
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
    r"insurance|insured|cashless|mediclaim|"
    r"address|located|landmark|street|road|floor|near the|opposite|parking|"
    r"24 hours|24x7|24/7|round the clock|visiting hours|(?:we're|we are|hospital is|always) open|open (?:all|every|on|from|till|until)|"
    r"pharmacy|canteen|wheelchairs?|ambulances?|x ?rays?|mri|ct scans?|scan(?:ning)? facility|walk ?ins?)\b")
_MEDICINE = (r"(?:medicines?|medications?|tablets?|pills?|syrups?|drops|ointment|painkillers?|antibiotics?|injections?|insulin|ors|steam|gargl\w*|"
             r"water|fluids?|rest|food|exercise|ice|compress|dose|dosage|treatment)")
_ADVICE = re.compile(
    rf"\b(?:you|he|she|they|patient) (?:should|must|need to|can|could|may|have to|has to|ought to|might want to) (?:\w+ ){{0,3}}"
    rf"(?:stop|avoid|drink|eat|rest|apply|skip|continue|increase|reduce|gargle|(?:take|use|start|try|keep) (?:\w+ ){{0,4}}{_MEDICINE})\b"
    rf"|^(?:please |just |try to |meanwhile |for now |until then )*(?:drink|avoid|eat|apply|gargle|stay hydrated|(?:take|stop|use|try|keep|skip|get|continue) (?:\w+ ){{0,4}}{_MEDICINE})\b"
    r"|\b(?:nothing (?:serious|to worry)|not (?:serious|dangerous)|(?:you|he|she|they)(?:'ll| will) be (?:fine|alright|all right|okay|cured)|will cure)\b")
_ILLNESS = re.compile(
    r"\b(?:viral|infection|infected|flu|influenza|dengue|malaria|typhoid|covid|migraine|arthritis|ulcers?|gastritis|acidity|diabetes|fractured?|"
    r"sprain|allerg\w+|asthma|cancer|pneumonia|bronchitis|sinusitis|tonsillitis|eczema|psoriasis|anaemia|anemia|hypertension|vertigo|"
    r"appendicitis|kidney stones?|jaundice|depression|slipped disc|cataract)\b")
_DIAGNOSING = re.compile(r"\b(?:probably|likely|might be|may be|could be|must be|sounds like|looks like|seems|it's|it is|that's|that is|this is|you have|you've got)\b")
_DONE = r"(?:reserved|booked|scheduled|arranged|fixed|blocked|held|saved|cancell?ed|moved|confirmed|rescheduled|changed|registered|updated|completed|finalised|finalized|set)"
_CLAIM = re.compile(
    rf"\b(?:i|we)(?:'ve| have| just)? (?:\w+ )?(?!can\b){_DONE}\b|\bhave you (?:\w+ )?(?:down|booked|scheduled|confirmed)\b"
    rf"|\b(?:appointment|visit|slot|booking|time|change)(?:'s| is| has been| was) (?:\w+ )?{_DONE}\b|\b(?:it's|it is|that's|that is|you're|you are|everything is) (?:\w+ )?{_DONE}\b"
    r"|^(?:\w+ )?all (?:done|set)\b|^(?:great |okay |perfect )?done\b")
_FAREWELL = re.compile(r"^(?:(?:\w+ ){0,2}(?:we'll|we will|i'll) )?(?:\w+ )?see you\b")
_PROMISE = re.compile(
    r"\b(?:i|we|someone|somebody|reception|they|the doctor|the hospital)(?:'ll| will| can) (?:\w+ )?(?:call you|message|text you|sms|email|whatsapp|"
    r"send|notify|remind|contact you|inform|let the doctor|tell the doctor|transfer|connect you)\b"
    r"|\byou(?:'ll| will) (?:\w+ )?(?:get|receive) (?:\w+ ){0,2}(?:sms|message|text|call|email|confirmation|reminder|link)\b")
_PRAISE = re.compile(
    r"\b(?:best doctor|(?:very|highly|most|well) (?:experienced|qualified|skilled|respected|known)|experienced|renowned|expert|"
    r"years of experience|(?:excellent|great|wonderful|very good|good|top) (?:doctor|specialist|choice of doctor))\b")
REPLACEMENT = {"hospital": "I don't have that information on this line.", "medical": "A doctor can advise you on that."}


def unsupported(sentence: str, said: str = "", *, booked: bool = False) -> str | None:
    """Why Mira may not say this sentence, or None. ``said`` is what the caller has said on this call."""
    words = " ".join(re.sub(r"[,!;:\"]", " ", sentence.casefold().replace("’", "'").replace("dr.", "dr").replace("-", " ")).split())
    asking = bool(_QUESTION.search(words))
    words = words.rstrip(".?")
    if _ADVICE.search(words):
        return "medical"
    if not asking and _CLAIM.search(words) or (_FAREWELL.search(words) and not booked):
        return "claim"
    if asking or _DOES_NOT_KNOW.search(words):
        # "I'm not sure, the fee is five hundred" still states a price.
        return "hospital" if not asking and re.search(r"\b(?:fees?|costs?|charges?|price) (?:is|are|will be|would be) (?!not\b|something)", words) else None
    if _HOSPITAL.search(words):
        return "hospital"
    if _DIAGNOSING.search(words) and any(match[0] not in said.casefold() for match in _ILLNESS.finditer(words)):
        return "medical"
    return "claim" if _PROMISE.search(words) or _PRAISE.search(words) else None
