"""Conservative, deterministic voice consent for the disclosed recording scope."""

from __future__ import annotations

import re
import unicodedata
from typing import Literal

from app.voice.prompts import spoken_opening
from app.voice.session import DEFAULT_GREETINGS, Conversation

AFFIRMATIVE = re.compile(
    r"yes(?: please| i (?:agree|consent)| you (?:can|may) (?:record(?: (?:it|the call|this call))?"
    r"|save (?:it|the audio and transcript)))?|i (?:agree|consent) to (?:recording|the recording)"
    r"|you (?:can|may) record(?: it| this call| the call)?"
    r"|(?:ஆம்|ஆமாம்|சம்மதம்|எனக்கு சம்மதம்|சேமிக்கலாம்|பதிவு செய்யலாம்|பதிவு செய்யுங்கள்)"
    r"|(?:ஆம்|ஆமாம்|சரி) (?:பதிவு செய்யலாம்|சேமிக்கலாம்|ரெக்கார்ட் பண்ணுங்க|record பண்ணுங்க)"
    r"|(?:aam|aama|ama|aamam|aamanga|sammadham|sammatham)"
    r"|(?:(?:aama|ama|seri|yes) )?record (?:pannunga|panunga|pannalam|panlaam|seiyalaam)"
)
NEGATIVE = re.compile(
    r"no(?: thanks| thank you| please)?|i (?:don t|do not) (?:agree|consent)"
    r"|இல்லை(?: வேண்டாம்)?|வேண்டாம்|சம்மதம் இல்லை|சம்மதமில்லை|அனுமதி இல்லை"
    r"|illa|illai|vendam|venam|vendaam"
)
WITHDRAWAL = re.compile(
    r"(?:(?:can you|could you|would you) )?(?:please )?(?:(?:stop|pause|end) (?:the |this )?recording"
    r"|(?:don t|do not) (?:record(?: me| this| the call| this call)?(?: any more| anymore)?"
    r"|save (?:this call|the recording|the audio|the transcript))"
    r"|(?:stop|quit) recording (?:me|this call)|turn off (?:the )?recording"
    r"|i (?:withdraw|revoke) (?:my )?(?:recording )?consent)(?: please| now)?"
    r"|(?:தயவுசெய்து )?(?:பதிவு செய்யாதீர்கள்|பதிவு செய்யாதே|பதிவு செய்ய வேண்டாம்"
    r"|பதிவை நிறுத்துங்கள்|பதிவை நிறுத்துங்க|பதிவு நிறுத்துங்க|சேமிக்க வேண்டாம்"
    r"|ரெக்கார்டிங் நிறுத்துங்க|ரெக்கார்ட் பண்ணாதீங்க|ரெக்கார்ட் பண்ணாதீர்கள்)"
    r"|(?:please )?(?:record (?:pannadhe|pannadhinga|pannatheenga|pannathe|panna vendam|panna venam|panna vendaam"
    r"|பண்ணாதீங்க|பண்ணாதீர்கள்|பண்ணாதே|பண்ண வேண்டாம்)|recording (?:stop pannunga|stop panunga|niruthunga|நிறுத்துங்க))"
)


def _normalized(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join("".join(" " if unicodedata.category(char).startswith("P") else char for char in text).split())


def stops_recording(text: str) -> bool:
    normalized = _normalized(text)
    normalized = re.sub(r"^(?:no|இல்லை|illa|illai) ", "", normalized)
    return WITHDRAWAL.fullmatch(normalized) is not None


def spoken_decision(text: str) -> Literal["granted", "declined", "unclear"]:
    normalized = _normalized(text)
    if NEGATIVE.fullmatch(normalized) or stops_recording(text):
        return "declined"
    if AFFIRMATIVE.fullmatch(normalized):
        return "granted"
    return "unclear"


def disclosure(call: Conversation) -> str:
    tamil = call.request.language in {"ta", "mixed"}
    opening = spoken_opening(call.request)
    if call.record_audio and call.retain_transcript:
        data = "audio and transcript"
    else:
        data = "audio" if call.record_audio else "transcript"
    if call.interview:
        if call.interview.local_microphone:
            return ("May I show the interview transcript in your browser during this microphone test? "
                    "You can continue if you decline.")
        if call.interview.personal_test:
            return ("For this private test, you can decline recording or ask me to stop at any time. "
                    "May I record and save this interview's audio, transcript, and technical logs?")
        if call.recording_mode == "prior_consent":
            return (f"As agreed, I'll save the {data} of this interview for recruitment review. "
                    "Say 'stop recording' at any time.")
        return f"Separately, may I save this interview's {data}? You can continue with the interview if you decline."
    if call.recording_mode == "prior_consent":
        use_default = call.request.welcome_message.strip() in DEFAULT_GREETINGS
        if tamil:
            data_ta = {"audio and transcript": "குரலும் எழுத்து வடிவமும்", "audio": "குரல் பதிவு", "transcript": "எழுத்து வடிவம்"}
            notice = (f"{opening} நீங்க சம்மதிச்சபடி, இந்த அழைப்பின் {data_ta[data]} சேமிக்கப்படும். "
                      "எப்போ வேணாலும் பதிவை நிறுத்தச் சொல்லலாம்.")
            return f"{notice} என்ன கேட்க விரும்புறீங்க?" if use_default else notice
        notice = (f"{opening} As agreed, we'll save this call's {data}. "
                  "You can ask me to stop recording anytime.")
        return f"{notice} What would you like to ask me?" if use_default else notice
    if tamil:
        data_ta = {"audio and transcript": "குரலையும் எழுத்து வடிவத்தையும்", "audio": "குரல் பதிவை", "transcript": "எழுத்து வடிவத்தை"}
        return f"{opening} இந்த அழைப்பின் {data_ta[data]} சேமிக்கலாமா?"
    return f"{opening} May I save the {data} of this call?"


def consent_reply(call: Conversation) -> str:
    if call.request.language in {"ta", "mixed"}:
        if call.consent == "granted":
            return "நன்றி. எப்போது வேண்டுமானாலும் பதிவை நிறுத்தச் சொல்லலாம். நான் எப்படி உதவலாம்?"
        if call.consent == "withdrawn":
            return "பதிவை நிறுத்திவிட்டேன். இந்த அழைப்பைச் சேமிக்காமல் தொடர்வோம்."
        return "இந்த உரையாடலைச் சேமிக்காமல் தொடர்வோம். நான் எப்படி உதவலாம்?"
    if call.consent == "granted":
        return "Thanks. You can ask me to stop recording at any time. How can I help?"
    if call.consent == "withdrawn":
        return "I've stopped recording. We'll continue without saving this call."
    return "We'll continue without saving this conversation. How can I help?"
