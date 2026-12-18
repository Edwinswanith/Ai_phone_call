"""Dashboard status from read-only checks and authenticated conversation preflight."""

from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime

import httpx

from app.config import Settings
from app.services.phone import is_valid_e164, mask_identifier, mask_number
from app.telephony import build_telephony_provider, plivo_missing_settings
from app.telephony.base import ConnectionCheck, VerificationState


@dataclass
class ProviderStatus:
    id: str
    name: str
    role: str
    phase: str
    configured: bool
    missing: list[str]
    verification: str
    detail: str
    checked_at: str | None = None
    info: dict[str, str] = field(default_factory=dict)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


async def _http_check(
    url: str,
    headers: dict[str, str],
    label: str,
    timeout: float,
    transport: httpx.AsyncBaseTransport | None,
) -> ConnectionCheck:
    try:
        async with httpx.AsyncClient(timeout=timeout, transport=transport) as client:
            resp = await client.get(url, headers=headers)
    except httpx.TimeoutException:
        return ConnectionCheck(VerificationState.UNREACHABLE, f"Timed out contacting {label}.")
    except httpx.HTTPError as exc:
        return ConnectionCheck(
            VerificationState.UNREACHABLE, f"Could not reach {label} ({type(exc).__name__})."
        )
    if resp.status_code == 200:
        return ConnectionCheck(VerificationState.VERIFIED, f"{label} credentials verified.")
    if resp.status_code in (401, 403):
        return ConnectionCheck(
            VerificationState.AUTH_FAILED,
            f"{label} rejected the key (HTTP {resp.status_code}). The key is invalid or lacks "
            "permission for this read-only check.",
        )
    return ConnectionCheck(
        VerificationState.ERROR, f"Unexpected {label} response (HTTP {resp.status_code})."
    )


async def collect_provider_statuses(
    settings: Settings,
    *,
    verify: bool,
    plivo_only: bool = False,
    transport: httpx.AsyncBaseTransport | None = None,
    voice_checks: dict[str, ConnectionCheck] | None = None,
) -> list[ProviderStatus]:
    timeout = settings.provider_timeout_seconds

    # ---- Plivo (live in Phase 1) ------------------------------------------
    plivo_missing = plivo_missing_settings(settings)
    plivo_info: dict[str, str] = {}
    if settings.plivo_auth_id is not None:
        plivo_info["auth_id"] = mask_identifier(settings.plivo_auth_id.get_secret_value())
    if settings.plivo_from_number:
        plivo_info["from_number"] = mask_number(settings.plivo_from_number)
    plivo_detail = "Credentials present. Not verified yet." if not plivo_missing else (
        f"Missing: {', '.join(plivo_missing)}"
    )
    if settings.plivo_from_number and not is_valid_e164(settings.plivo_from_number):
        plivo_detail = "PLIVO_FROM_NUMBER is not valid E.164."
    plivo = ProviderStatus(
        id="plivo",
        name="Plivo",
        role="Telephony",
        phase="Phase 1 · active",
        configured=not plivo_missing and is_valid_e164(settings.plivo_from_number),
        missing=plivo_missing,
        verification=VerificationState.NOT_CHECKED.value,
        detail=plivo_detail,
        info=plivo_info,
    )

    dg_missing = [] if settings.deepgram_api_key else ["DEEPGRAM_API_KEY"]
    stt_missing = list(dg_missing)
    if not settings.deepgram_stt_configured() and not stt_missing:
        stt_missing.extend(["DEEPGRAM_MODEL", "DEEPGRAM_WS_URL"])
    tts_missing = list(dg_missing)
    if not settings.deepgram_tts_models_configured():
        tts_missing.extend(["DEEPGRAM_TTS_ENGLISH_MODEL", "DEEPGRAM_TTS_TAMIL_MODEL"])
    gm_missing = [] if settings.gemini_api_key else ["GEMINI_API_KEY"]

    def voice(pid: str, name: str, role: str, missing: list[str]) -> ProviderStatus:
        check = (voice_checks or {}).get(pid)
        return ProviderStatus(
            id=pid,
            name=name,
            role=role,
            phase="AI Conversation",
            configured=not missing,
            missing=missing,
            verification=check.state.value if check else VerificationState.NOT_CHECKED.value,
            detail=(check.detail if check else "Run provider tests in AI Conversation.") if not missing
            else f"Configure {', '.join(missing)}.",
        )

    stt = voice("deepgram_stt", "Deepgram STT", "Speech recognition", stt_missing)
    tts = voice("deepgram_tts", "Deepgram TTS", "Voice synthesis", tts_missing)
    gemini = voice("gemini", "Google Gemini", "Language model", gm_missing)
    statuses = [plivo, stt, gemini, tts]

    if not verify:
        return statuses

    async def run(status: ProviderStatus, coro) -> None:  # type: ignore[no-untyped-def]
        check: ConnectionCheck = await coro
        status.verification = check.state.value
        status.detail = check.detail
        status.info.update(check.info)
        status.checked_at = _now()

    tasks = []
    provider = build_telephony_provider(settings, transport=transport)
    if provider is not None:
        tasks.append(run(plivo, provider.check_connection()))
    if not plivo_only and settings.gemini_api_key and "gemini" not in (voice_checks or {}):
        tasks.append(
            run(
                gemini,
                _http_check(
                    "https://generativelanguage.googleapis.com/v1beta/models",
                    {"x-goog-api-key": settings.gemini_api_key.get_secret_value()},
                    "Gemini",
                    timeout,
                    transport,
                ),
            )
        )
    await asyncio.gather(*tasks)
    return statuses


def status_to_dict(status: ProviderStatus) -> dict:
    return asdict(status)
