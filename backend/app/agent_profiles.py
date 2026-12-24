"""Server-owned agent profiles. Existing Arjun entry points keep their own wiring."""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Callable

from app.config import Settings


@dataclass(frozen=True)
class AgentProfile:
    agent_id: str
    name: str
    system_prompt: str
    business_instructions: str
    state_type: type
    tools: tuple[str, ...]
    authorization_policy: str
    recording_policy: str
    language: str
    stt_model: str
    tts_voice: str


def arjun_profile(settings: Settings) -> AgentProfile:
    from app.voice.interview import InterviewState, SANA_SYSTEM_PROMPT
    from app.voice.recognition import Recognition

    language = Recognition(settings.stt_default_profile, settings.stt_default_vocabulary).public(settings)["language"]
    return AgentProfile(
        "arjun", "Arjun", SANA_SYSTEM_PROMPT, "Conduct a recruitment screening.",
        InterviewState, (), "interview_identity_and_participation",
        "existing_interview_recording_policy", language, settings.deepgram_model,
        settings.sana_tts_english_model,
    )


def mira_profile(_: Settings) -> AgentProfile:
    from app.services.mira_conversation import MIRA_INSTRUCTIONS, MIRA_PROMPT, MiraState, TOOL_CONTRACTS

    return AgentProfile(
        "mira", "Mira", MIRA_PROMPT, MIRA_INSTRUCTIONS, MiraState, tuple(TOOL_CONTRACTS),
        "verified_patient_and_exact_proposal", "disabled", "en-IN", "nova-3", "flux-deepak-en",
    )


AGENTS = MappingProxyType({"arjun": arjun_profile, "mira": mira_profile})


def agent_profile(agent_id: str, settings: Settings) -> AgentProfile:
    factory: Callable[[Settings], AgentProfile] = AGENTS[agent_id]
    return factory(settings)
