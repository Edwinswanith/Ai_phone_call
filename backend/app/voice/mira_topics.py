"""Words that show a need for the hospital. The model decides what is unrelated, but with one of these words nobody is refused."""

import re

_RELEVANT = re.compile(
    r"\b(?:appointments?|booking|visits?|doctors?|dr|hospitals?|clinic|reception|patients?|nurse|slots?|available|free|come|coming|reach|"
    r"departments?|speciali\w+|p(?:a)?ediatr\w*|consult\w*|check ?ups?|treat\w*|medic\w+|tablets?|surgery|operation|scan|x ?ray|blood|test|tests|report|reports|"
    r"pain\w*|ach\w+|headaches?|fever\w*|cold|cough\w*|vomit\w*|sick|ill|illness|unwell|weak\w*|dizz\w*|giddi\w*|hurt\w*|injur\w*|fell|fallen|wound|bleed\w*|"
    r"swell\w*|swollen|rash|itch\w*|skin|allerg\w*|infect\w*|breath\w*|chest|heart|knee|back|bones?|eyes?|ears?|nose|throat|teeth|tooth|stomach|"
    r"sugar|diabet\w*|bp|pressure|pregnan\w*|cancel|reschedul\w*|insurance|fees?|parking|emergency|ambulance|health|symptoms?|depress\w*|"
    r"stress\w*|anxi\w*|sleep|die|dying|suicid\w*|kill)\b")
_OTHER_BOOKING = re.compile(
    r"\b(?:book|order|reserve|get) (?:(?:me|a|an|the|some|my|one|two) )*(?:taxi|cab|uber|ola|auto|flight|train|bus|hotel|movie|cinema|pizza|biryani|food|lunch|dinner)\b")


def relevant(words: str) -> bool:
    return bool(_RELEVANT.search(_OTHER_BOOKING.sub(" ", words)))
