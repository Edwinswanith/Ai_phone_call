"""Application settings loaded from environment variables / backend/.env.

Secrets are held as ``SecretStr`` so they never appear in reprs, logs or
API responses by accident.
"""

from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.services.phone import is_indian_mobile
from app.voice.interview import ROLE_TOPICS
from app.voice.recognition import RecognitionProfile, VocabularyGroup

BACKEND_DIR = Path(__file__).resolve().parent.parent

# Official Plivo sample answer XML used by Plivo's outbound-call quickstart.
# It returns: <Response><Speak>Congratulations! You've made your first
# outbound call!</Speak></Response>
PLIVO_SAMPLE_ANSWER_URL = "https://s3.amazonaws.com/static.plivo.com/answer.xml"
PLIVO_SAMPLE_GREETING_TEXT = "Congratulations! You've made your first outbound call!"
DEEPGRAM_INDIA_WS = "wss://api.in.deepgram.com"
TELEPHONY_SAMPLE_RATE = 8000
# Override with a comma-separated DASHBOARD_ORIGINS when the dashboard runs on another local port.
DASHBOARD_ORIGINS = tuple(
    origin.strip() for origin in
    os.environ.get("DASHBOARD_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
    if origin.strip()
)
GEMINI_FLASH_THINKING_LEVELS = {"gemini-3.5-flash": "minimal", "gemini-3.8-flash": "low"}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BACKEND_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = "development"

    # Calling safety
    live_calls_enabled: bool = False
    test_call_allowlist: str = ""
    authorized_recipients_db: Path = BACKEND_DIR / ".authorized-recipients" / "recipients.sqlite3"

    # Plivo
    plivo_auth_id: SecretStr | None = None
    plivo_auth_token: SecretStr | None = None
    plivo_from_number: str = ""

    # Conversation providers
    deepgram_api_key: SecretStr | None = None
    gemini_api_key: SecretStr | None = None
    elevenlabs_api_key: SecretStr | None = None

    ai_conversation_enabled: bool = False
    media_routing_approved: bool = False
    public_base_url: str = ""
    public_ws_url: str = ""
    conversation_operator_token: SecretStr | None = None
    conversation_session_days: int = Field(default=7, ge=1, le=30)
    conversation_session_db: Path = BACKEND_DIR / ".operator-sessions" / "sessions.sqlite3"
    deepgram_model: str = "nova-3"
    deepgram_ws_url: str = f"{DEEPGRAM_INDIA_WS}/v1/listen"
    deepgram_tts_english_model: str = "flux-meena-en"
    mira_live_providers_enabled: bool = False
    mira_inbound_enabled: bool = False
    mira_inbound_routing_approved: bool = False
    mira_inbound_number: str = ""
    mira_public_base_url: str = ""
    mira_public_ws_url: str = ""
    mira_reception_number: str = ""
    mira_inbound_database: str = ""
    mira_inbound_mongodb_uri: SecretStr | None = None
    mira_inbound_seconds: int = Field(default=480, ge=30, le=600)
    mira_hospital_name: str = Field(default="Apollo Hospital", max_length=80)
    mira_voice: Literal["flux-priya-en", "flux-meena-en"] = "flux-priya-en"
    mira_voice_expressivity: int = Field(default=1, ge=-2, le=2)  # Deepgram Flux beta. 0 is its normal delivery. The user chose 1 by ear.
    mira_voice_speed: float = Field(default=.9, ge=.85, le=1.15)  # In steps of 0.05. The user found .95 a little fast.
    # "gemini" and "elevenlabs" perform the feeling the model chose for each reply. mira_voice takes over if they fail.
    # "elevenlabs" needs a voice ID and a paid plan for Indian voices. "gemini" uses gemini_api_key.
    mira_voice_engine: Literal["deepgram", "elevenlabs", "gemini"] = "deepgram"
    mira_elevenlabs_voice_id: str = Field(default="", pattern=r"^[A-Za-z0-9]{0,40}$")
    # How she always talks. The feeling is not here: the model chooses that for each reply. The user chose this by ear.
    mira_elevenlabs_style: str = Field(default="Indian accent, normal phone call", pattern=r"^[A-Za-z ,-]{0,80}$")
    # The user chose the 3.1 model and this voice by ear. Google stops 3.1 on 30 January 2027. Only models with a tested request format are listed.
    mira_gemini_tts_model: Literal["gemini-3.1-flash-tts-preview", "gemini-3.8-flash-tts", "gemini-3.8-flash-lite-tts"] = "gemini-3.1-flash-tts-preview"
    mira_gemini_tts_voice: str = Field(default="Callirrhoe", pattern=r"^[A-Za-z]{1,40}$")
    mira_gemini_tts_language: str = Field(default="en-IN", pattern=r"^(?:[a-z]{2}-[A-Z]{2})?$")  # Empty lets the model detect it.
    mira_gemini_tts_accent: str = Field(default="subtle Chennai accent", pattern=r"^[A-Za-z ,-]{1,80}$")
    mira_gemini_tts_first_audio_seconds: float = Field(default=2.5, ge=.5, le=8)  # After this, the usual voice speaks.
    mira_recording_enabled: bool = False
    deepgram_tts_tamil_model: str = "flux-kavya-ta"
    stt_default_profile: RecognitionProfile = "tanglish"
    stt_default_vocabulary: VocabularyGroup = "none"
    stt_endpointing_ms: int = Field(default=600, ge=200, le=1000)
    stt_utterance_end_ms: int = Field(default=0, ge=0, le=5000)
    stt_vad_stop_seconds: float = Field(default=0.65, ge=0.2, le=1.2)
    stt_turn_stop_seconds: float = Field(default=1.45, ge=0.5, le=3)
    stt_turn_timeout_seconds: float = Field(default=4.0, ge=3.1, le=8)
    stt_audio_diagnostics_enabled: bool = True
    gemini_model: str = ""
    gemini_temperature: float = Field(default=0.4, ge=0, le=2)
    gemini_max_output_tokens: int = Field(default=512, ge=64, le=2048)
    gemini_thinking_level: Literal["minimal", "low", "medium", "high", "provider_default"] | None = None
    cascade_opening_context_enabled: bool = False
    max_call_duration_seconds: int = Field(default=180, ge=30, le=900)
    sana_live_enabled: bool = False
    sana_personal_test_number: str = Field(default="", pattern=r"^(?:\+91[6-9][0-9]{9})?$")
    sana_fast_playback_interruption: bool = True
    sana_performance_trace_enabled: bool = False
    sana_technical_keyterms: bool = False
    sana_name_keyterm: bool = False
    sana_identity_review: bool = False
    sana_identity_review_model: str = Field(default="gemini-3.5-flash-lite", pattern=r"^gemini-[a-z0-9.-]{1,60}$")
    sana_organization: str = Field(default="", max_length=80)
    sana_simulation_organization: str = Field(default="Wipro", min_length=1, max_length=80)
    sana_tts_english_model: str = Field(default="flux-deepak-en", pattern=r"^flux-[a-z0-9-]+-en$")
    sana_target_duration_seconds: int = Field(default=600, ge=120, le=870)
    sana_hard_duration_seconds: int = Field(default=720, ge=150, le=900)
    sana_roles: dict[str, list[str]] = Field(default_factory=lambda: {role: topics.copy() for role, topics in ROLE_TOPICS.items()})
    silence_check_seconds: int = Field(default=10, ge=2, le=60)
    silence_hangup_seconds: int = Field(default=25, ge=3, le=120)
    recording_enabled: bool = False
    transcript_retention_enabled: bool = False
    recordings_dir: Path = BACKEND_DIR / "recordings"
    mira_mongodb_uri: SecretStr | None = None
    mira_mongodb_database: str = Field(default="mira_hospital_demo", min_length=1)
    recording_retention_days: int = Field(default=7, ge=1, le=365)
    ffmpeg_path: str = "ffmpeg"
    ffprobe_path: str = "ffprobe"

    # Safety tuning (defaults are deliberately conservative; not in .env.example)
    call_rate_limit_max: int = Field(default=3, ge=1)
    call_rate_limit_window_seconds: int = Field(default=600, ge=1)
    recipient_cooldown_seconds: int = Field(default=60, ge=0)
    provider_timeout_seconds: float = Field(default=10.0, gt=0)

    @field_validator("sana_roles")
    @classmethod
    def validate_sana_roles(cls, roles: dict[str, list[str]]) -> dict[str, list[str]]:
        if not 1 <= len(roles) <= 20 or any(
            not role.strip() or len(role) > 100 or not 1 <= len(topics) <= 16 or
            any(not topic.strip() or len(topic) > 65 for topic in topics) for role, topics in roles.items()
        ):
            raise ValueError("Configure 1–20 interview roles with 1–16 short topics each.")
        return roles

    @field_validator(
        "plivo_auth_id",
        "plivo_auth_token",
        "deepgram_api_key",
        "gemini_api_key",
        "mira_inbound_mongodb_uri",
        "elevenlabs_api_key",
        "conversation_operator_token",
        mode="before",
    )
    @classmethod
    def _blank_secret_is_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        if isinstance(value, str):
            return value.strip()
        return value

    @field_validator("plivo_from_number", "test_call_allowlist", mode="before")
    @classmethod
    def _strip(cls, value: object) -> object:
        return value.strip() if isinstance(value, str) else value

    @field_validator("stt_utterance_end_ms")
    @classmethod
    def _utterance_end(cls, value: int) -> int:
        if 0 < value < 1000:
            raise ValueError("Use 0 to omit utterance end or at least 1000 ms to enable it.")
        return value

    @model_validator(mode="after")
    def _turn_timings(self) -> Settings:
        if self.stt_vad_stop_seconds >= self.stt_turn_stop_seconds:
            raise ValueError("Keep the VAD stop delay shorter than the Smart Turn silence fallback.")
        return self

    @model_validator(mode="after")
    def _gemini_thinking(self) -> Settings:
        if self.gemini_model == "gemini-3.8-flash" and self.gemini_thinking_level == "minimal":
            raise ValueError("Gemini 3.8 Flash accepts low, medium, high, or provider_default.")
        return self

    def gemini_thinking(self) -> tuple[str | None, str]:
        """Return the level sent on the wire and its configuration source."""
        if self.gemini_thinking_level == "provider_default":
            return None, "provider_default"
        if self.gemini_model in GEMINI_FLASH_THINKING_LEVELS:
            if self.gemini_thinking_level:
                return self.gemini_thinking_level, "configured"
            # The installed Pipecat service supplies these levels when thinking is omitted.
            return GEMINI_FLASH_THINKING_LEVELS[self.gemini_model], "pipecat_default"
        return None, "pipecat_default"

    # ---- derived helpers -------------------------------------------------

    def interview_organization(self, *, practice: bool) -> str | None:
        selected = self.sana_simulation_organization if practice else self.sana_organization
        return selected.strip() or None

    def allowlist_entries(self) -> list[str]:
        return [n.strip() for n in self.test_call_allowlist.split(",") if n.strip()]

    def valid_allowlist(self) -> set[str]:
        """Return explicit Indian E.164 entries for the initial database import."""
        return {n for n in self.allowlist_entries() if is_indian_mobile(n)}

    def invalid_allowlist_entries(self) -> list[str]:
        return [n for n in self.allowlist_entries() if not is_indian_mobile(n)]

    def deepgram_stt_configured(self) -> bool:
        return bool(self.deepgram_api_key and self.deepgram_ws_url == f"{DEEPGRAM_INDIA_WS}/v1/listen"
                    and self.deepgram_model in {"nova-3", "nova-3-general"})

    def deepgram_tts_models_configured(self) -> bool:
        return bool(re.fullmatch(r"flux-[a-z0-9-]+-en", self.deepgram_tts_english_model)
                    and re.fullmatch(r"flux-[a-z0-9-]+-ta", self.deepgram_tts_tamil_model))

    def conversation_blockers(self) -> list[str]:
        blockers = []
        if not self.ai_conversation_enabled:
            blockers.append("AI conversation mode is disabled.")
        if not self.media_routing_approved:
            blockers.append("Approval for the deployed media and data routes is required.")
        for name, value, scheme in (
            ("PUBLIC_BASE_URL", self.public_base_url, "https"),
            ("PUBLIC_WS_URL", self.public_ws_url, "wss"),
        ):
            try:
                url = urlsplit(value)
                valid = (
                    url.scheme == scheme and url.hostname not in (None, "localhost", "127.0.0.1", "::1")
                    and not url.username and not url.password and not url.query and not url.fragment
                    and url.path in ("", "/")
                )
            except ValueError:
                valid = False
            if not valid:
                blockers.append(f"Set {name} to the approved public origin.")
        if not self.conversation_operator_token or len(self.conversation_operator_token.get_secret_value()) < 32:
            blockers.append("Set a conversation operator token of at least 32 characters.")
        if not self.deepgram_api_key or not self.gemini_api_key:
            blockers.append("Configure the Deepgram and Gemini API keys.")
        if not self.deepgram_stt_configured():
            blockers.append("Configure Nova-3 multilingual on the Deepgram India endpoint.")
        if not self.deepgram_tts_models_configured():
            blockers.append("Configure separate Deepgram Flux English and Tamil voices.")
        if not re.fullmatch(r"gemini-[a-z0-9.-]*flash[a-z0-9.-]*", self.gemini_model):
            blockers.append("Set GEMINI_MODEL to a Flash model available to your account.")
        if self.silence_check_seconds >= self.silence_hangup_seconds:
            blockers.append("The silence check must occur before the silence hangup.")
        return blockers


@lru_cache
def get_settings() -> Settings:
    return Settings()
