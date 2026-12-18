"""Deterministic controls evaluated on recognized caller speech."""

from __future__ import annotations

import re
import unicodedata

OPT_OUT = re.compile(
    r"(?:do not|don't(?: ever)?|never|stop) (?:call(?:ing)?|contact(?:ing)?)(?: me| us| this number)?(?: again| anymore)?"
    r"|(?:take|remove) me (?:off|from) (?:your|the) (?:call(?:ing)? )?list"
    r"|i (?:do not|don't) want (?:you to (?:call|contact) me(?: again| anymore)?|(?:any )?(?:more|future) calls)"
    r"|(?:i want to )?opt out|(?:ini|inime|inimel|marubadiyum) (?:enna |enakku )?call (?:pannadhe|pannadhinga|panna vendam)"
    r"|(?:இனிமேல் )?(?:என்னை |எனக்கு )?(?:அழைக்காதே|அழைக்க வேண்டாம்|அழைக்காதீர்கள்|போன் செய்யாதீர்கள்)",
)
END = re.compile(
    r"(?:end|stop|disconnect) (?:the |this )?call|hang up|(?:thanks )?goodbye|bye|that's all(?: thank you)?"
    r"|call (?:cut pannunga|mudichidunga(?: pannunga)?)|(?:அழைப்பை|காலை) முடிக்க(?:வும்)?|போனை வையுங்கள்",
)
PAUSE = re.compile(
    r"stop (?:talking|speaking)|pause|pause (?:for a moment|for a second|the playback)|hold on|give me a moment"
    r"|stop[, ]+(?:i'm talking|let me speak)"
    r"|பேசுவதை நிறுத்துங்கள்|கொஞ்சம் காத்திருங்கள்|konjam wait pannunga|pesuratha niruthunga",
)


def caller_action(text: str) -> str | None:
    text = " ".join(unicodedata.normalize("NFKC", text).replace("’", "'").split()).casefold()
    text = re.sub(r"^(?:(?:okay|ok|thanks|thank you|i'm finished now|that's all|சரி|நன்றி)[,.! ]+)+(?=\S)", "", text)
    text = re.sub(r"^(?:(?:can|could|would) you (?:please )?|please[, ]+|தயவுசெய்து )", "", text)
    text = re.sub(r"(?:[, ]+please)?[.!?]*$", "", text).strip()
    if OPT_OUT.fullmatch(text):
        return "opt_out"
    if END.fullmatch(text):
        return "end_call"
    if PAUSE.fullmatch(text):
        return "pause_playback"
    return None
