"""Benchmark configuration, stage selection and an estimated-spend guard."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from decimal import Decimal
from importlib.metadata import version
from pathlib import Path

from .fixtures import digest


PRICES = {
    "stt_minute": "0.0092",
    "tts_character": "0.000045",
    "gemini_input_token": "0.0000015",
    "gemini_output_token": "0.000009",
}
SOURCES = {"deepgram": "https://deepgram.com/pricing", "gemini": "https://ai.google.dev/gemini-api/docs/pricing"}
INPUT_LIMIT = 24_000
TTS_CHARS_PER_REQUEST_ALLOWANCE = 1500
PRICED_GEMINI_MODEL = "gemini-3.5-flash"


def snapshot(settings, project: Path) -> dict:
    from app.config import DEEPGRAM_INDIA_WS
    from app.voice.prompts import DEFAULT_PROMPT_VERSION, system_instruction
    from app.voice.recognition import Recognition
    from app.voice.session import ConversationRequest

    level, source = settings.gemini_thinking()
    source_names = ("pipeline", "session", "history", "playback", "performance", "recognition", "recording_consent",
                    "prompts", "deepgram_speech", "storage")
    files = [f"backend/app/voice/{name}.py" for name in source_names]
    files += ["backend/app/voice/prompt_versions/optimized-v1.txt", "backend/app/config.py",
              "backend/app/api/conversations.py"]
    harness = project / "benchmarks" / "voice_baseline"
    prompt = {lang: system_instruction(ConversationRequest(to="+919000000001", language=lang))
              for lang in ("en", "ta", "mixed")}
    return {
        "pipeline": "Plivo, FastAPI, Pipecat, Deepgram STT, bounded per-call context, Gemini, Deepgram Flux, Plivo",
        "dependencies": {name: version(name) for name in ("fastapi", "pipecat-ai", "deepgram-sdk", "google-genai",
                                                         "websockets", "plivo")},
        "stt_endpoint": settings.deepgram_ws_url,
        "stt": Recognition(settings.stt_default_profile, settings.stt_default_vocabulary).public(settings),
        "tts": {"endpoint": DEEPGRAM_INDIA_WS + "/v2/speak", "en": settings.deepgram_tts_english_model,
                "ta": settings.deepgram_tts_tamil_model, "sample_rate": 8000, "encoding": "linear16"},
        "gemini": {"endpoint": "generativelanguage.googleapis.com", "model": settings.gemini_model,
                   "thinking": level, "thinking_source": source, "temperature": settings.gemini_temperature,
                   "max_output_tokens": settings.gemini_max_output_tokens},
        "prompt_version": DEFAULT_PROMPT_VERSION, "prompt_profile": "general", "default_system_instructions": prompt,
        "vad_start_s": .16, "codec": "G.711 µ-law 8000 Hz mono", "provider_timeout_s": settings.provider_timeout_seconds,
        "silence_check_s": settings.silence_check_seconds, "silence_hangup_s": settings.silence_hangup_seconds,
        "maximum_call_s": settings.max_call_duration_seconds,
        "recording_enabled": settings.recording_enabled, "legacy_transcript_only_enabled": settings.transcript_retention_enabled,
        "retention_days": settings.recording_retention_days,
        "credentials_present": {"deepgram": bool(settings.deepgram_api_key), "gemini": bool(settings.gemini_api_key)},
        "source_sha256": {name: digest((project / name).read_bytes()) for name in files},
        "simulator_sha256": {file.relative_to(harness).as_posix(): digest(file.read_bytes())
                             for file in sorted((harness / "simulator").glob("*.py"))}
        | {"run.py": digest((harness / "run.py").read_bytes())},
    }


def select(scenarios: list[dict], stage: str) -> list[tuple[dict, str]]:
    if stage == "smoke":
        return [(case, "normal") for case in scenarios if case.get("smoke")]
    if stage == "core":
        return [(case, "normal") for case in scenarios if case["core"]]
    if stage == "extended":
        return [(case, "normal") for case in scenarios if not case["core"]]
    if stage == "repeat":
        return [(case, profile) for case in scenarios if case.get("repeat")
                for profile in case.get("profiles", ["normal", "jitter"]) for _ in range(2)]
    raise ValueError("Unknown stage")


def cost(usage: dict) -> Decimal:
    return sum((Decimal(str(usage.get(key, 0))) * Decimal(price) for key, price in PRICES.items()), Decimal(0))


def plan(settings: dict, cases: list[tuple[dict, str]], fixture_manifest: dict, rubric: dict, stage: str) -> dict:
    if settings["gemini"]["model"] != PRICED_GEMINI_MODEL:
        raise ValueError("The configured Gemini model requires an updated price schedule.")
    scenarios = []
    output_limit = 2 * settings["gemini"]["max_output_tokens"]
    for case, profile in cases:
        requests = len(case["turns"]) + 2
        seconds = min(case["limit_seconds"], settings["maximum_call_s"])
        usage = {"stt_minute": (seconds + 15) / 60, "gemini_input_token": requests * INPUT_LIMIT,
                 "gemini_output_token": requests * output_limit,
                 "tts_character": requests * TTS_CHARS_PER_REQUEST_ALLOWANCE + 1000}
        scenarios.append({"id": case["id"], "network": profile, "max_seconds": seconds, "request_limit": requests,
                          "limits": usage, "cost_usd": str(cost(usage))})
    total = sum((Decimal(row["cost_usd"]) for row in scenarios), Decimal(0))
    signature = json.dumps([stage, settings, cases, fixture_manifest, rubric, PRICES], sort_keys=True, ensure_ascii=False)
    return {"stage": stage, "id": digest(signature.encode("utf-8"))[:16],
            "estimated_upper_cost_usd": str(total.quantize(Decimal(".01"), rounding="ROUND_UP")),
            "rates_usd": PRICES, "rate_sources": SOURCES, "cases": scenarios}


class LimitReached(RuntimeError):
    """A local benchmark execution limit was reached."""


@dataclass
class Budget:
    cap: Decimal
    reserved: Decimal = Decimal(0)
    stopped: bool = False

    def reserve(self, amount: Decimal) -> None:
        if self.stopped or self.reserved + amount > self.cap:
            self.stopped = True
            raise LimitReached("Estimated provider budget reached")
        self.reserved += amount


@dataclass
class Meter:
    budget: Budget
    limits: dict
    request_limit: int
    output_limit: int
    requests: int = 0
    usage: dict = field(default_factory=dict)
    reservations: dict = field(default_factory=dict)

    def charge(self, **usage) -> None:
        for key, value in usage.items():
            if self.reservations.get(key, 0) + value > self.limits[key] + 1e-9:
                self.budget.stopped = True
                raise LimitReached(f"Per-scenario {key} limit reached")
        self.budget.reserve(cost(usage))
        for key, value in usage.items():
            self.reservations[key] = self.reservations.get(key, 0) + value

    def gemini(self, byte_bound: int) -> None:
        if self.requests >= self.request_limit or byte_bound > INPUT_LIMIT:
            self.budget.stopped = True
            raise LimitReached("Gemini request or per-request input limit reached")
        self.charge(gemini_input_token=byte_bound, gemini_output_token=self.output_limit)
        self.requests += 1
