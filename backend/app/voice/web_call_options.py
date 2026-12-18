"""Speech, language and voice choices an operator may compare in a web test call.

Telephone calls keep the configured Deepgram pipeline. These choices apply to browser test calls only.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.config import Settings

DEEPGRAM_STT = "deepgram"
GEMINI_STT_PREFIX = "gemini:"
ELEVENLABS_STT_PREFIX = "elevenlabs:"


@dataclass(frozen=True)
class Choice:
    id: str
    label: str
    provider: str
    note: str = ""


SPEECH_TO_TEXT = (
    Choice(DEEPGRAM_STT, "Deepgram Nova-3 (en-IN)", "Deepgram", "Current phone pipeline. Words appear while you speak."),
    Choice(f"{GEMINI_STT_PREFIX}gemini-transcribe-live-1", "Gemini Transcribe Live 1", "Gemini",
           "Text arrives after you stop speaking."),
    Choice(f"{GEMINI_STT_PREFIX}gemini-3.5-transcribe-live", "Gemini 3.5 Transcribe Live", "Gemini",
           "Text arrives after you stop speaking."),
    Choice(f"{ELEVENLABS_STT_PREFIX}scribe_v2_realtime", "ElevenLabs Scribe v2 Realtime", "ElevenLabs",
           "Words appear while you speak."),
)
LANGUAGE_MODELS = (
    Choice("gemini-3.8-flash", "Gemini 3.8 Flash", "Gemini"),
    Choice("gemini-3.5-flash", "Gemini 3.5 Flash", "Gemini"),
    Choice("gemini-3.5-flash-lite", "Gemini 3.5 Flash-Lite", "Gemini", "Smallest and usually quickest."),
)
VOICES = (
    Choice("flux-deepak-en", "Deepak (Indian English, male)", "Deepgram"),
    Choice("flux-naveen-en", "Naveen (Indian English, male)", "Deepgram"),
    Choice("flux-meena-en", "Meena (Indian English, female)", "Deepgram"),
    Choice("flux-priya-en", "Priya (Indian English, female)", "Deepgram"),
)


def provider_ready(settings: Settings, provider: str) -> bool:
    return bool({"Deepgram": settings.deepgram_api_key, "Gemini": settings.gemini_api_key,
                 "ElevenLabs": settings.elevenlabs_api_key}.get(provider))


def defaults(settings: Settings) -> dict[str, str]:
    return {"stt": DEEPGRAM_STT, "llm_model": settings.gemini_model, "voice": settings.sana_tts_english_model}


def catalog(settings: Settings) -> dict:
    """Describe the choices for the dashboard, marking any whose API key is missing."""
    chosen = defaults(settings)

    def listed(choices: tuple[Choice, ...], current: str) -> list[dict]:
        rows = [{"id": choice.id, "label": choice.label, "provider": choice.provider, "note": choice.note,
                 "available": provider_ready(settings, choice.provider)} for choice in choices]
        if all(row["id"] != current for row in rows):
            rows.insert(0, {"id": current, "label": f"{current} (configured)", "provider": "Configured", "note": "",
                            "available": True})
        return rows

    return {"defaults": chosen, "stt": listed(SPEECH_TO_TEXT, chosen["stt"]),
            "llm_model": listed(LANGUAGE_MODELS, chosen["llm_model"]), "voice": listed(VOICES, chosen["voice"])}


def resolve(settings: Settings, requested: object) -> dict[str, str]:
    """Validate an operator's selection. Raise ValueError with a readable message when it cannot be used."""
    if requested is None:
        return defaults(settings)
    if not isinstance(requested, dict) or any(not isinstance(value, str) for value in requested.values()):
        raise ValueError("The voice options are not valid.")
    available = catalog(settings)
    chosen = defaults(settings)
    for key, name in (("stt", "speech-to-text"), ("llm_model", "language model"), ("voice", "voice")):
        if key not in requested:
            continue
        row = next((row for row in available[key] if row["id"] == requested[key]), None)
        if row is None:
            raise ValueError(f"Choose a listed {name} option.")
        if not row["available"]:
            raise ValueError(f"The {row['provider']} API key is not configured for that {name} option.")
        chosen[key] = row["id"]
    return chosen
