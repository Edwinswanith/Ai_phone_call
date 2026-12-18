"""Scope, immutable fixture identity and estimated spend limits for one approved baseline."""

from __future__ import annotations

import json
from decimal import Decimal, ROUND_UP
from hashlib import sha256

from benchmarks.voice_baseline.simulator.planning import PRICES, SOURCES, cost, snapshot
from benchmarks.voice_lab.corpus import FIXTURES
from benchmarks.voice_lab.lab import read_catalog
from benchmarks.voice_lab.simulator import case_seconds
from .evidence import CALL_ID, digest, read_json
from .local import PRIVATE, ROOT, read_run

CASES = ("failure-interrupted", "business-memory", "tamil-tanglish")
PROMPT_CASES = {
    "capabilities": "What can you do? What questions can I ask?",
    "purpose": "Why did you call me? What is the purpose?",
    "business": "Can you help me with my business problems?",
    "identity": "Are you human? What's your name? Who developed you?",
    "explicit_repeat": "Can I call you Aira? Please introduce yourself again.",
    "unseen_capabilities": "What sorts of things could we talk through on this call?",
}
CONDITIONS = ("first_request_after_app_opening", "after_confirmed_reply", "after_interrupted_reply")
REPEATED = ("capabilities", "purpose", "business")
TTS_SENTENCE = "Reduce the invoice by eight hundred rupees after checking the two returned items."
TTS_MARKER = "Opening marker. The first item is a blue notebook."
STT_CASE = "business-memory"
MAX_EXECUTION_SECONDS = 1400


def text_cases():
    return [(key, state, 1) for key in PROMPT_CASES for state in CONDITIONS] + [
        (key, "after_interrupted_reply", 2) for key in REPEATED
    ]


def estimate(settings):
    base = read_run(read_json(PRIVATE / "BASELINE.json")["run"])
    evidence = read_json(base / "evidence.json")
    if settings.gemini_model != evidence["current_model"] or not settings.recording_enabled:
        raise ValueError("The audit baseline settings changed or authorized recording is disabled.")
    lab = {row["id"]: row for row in read_catalog()}
    manifest = read_json(FIXTURES / "manifest.json")
    counts = {"failure-interrupted": 10, "business-memory": 9, "tamil-tanglish": 7}
    scenarios = [
        {"kind": "conversation", "id": key, "seconds": case_seconds(lab[key], manifest["entries"]),
         "request_limit": cap, "tts_limit": 8000}
        for key, cap in counts.items()
    ]
    scenarios.extend([
        {"kind": "historical", "id": "authorized-caller-timed-replay", "seconds": 235,
         "request_limit": 18, "tts_limit": 9500},
        {"kind": "llm", "id": "text-and-context-controls", "seconds": 285,
         "request_limit": len(text_cases()), "tts_limit": 0},
        {"kind": "stt", "id": "english-recognition-profile-control", "seconds": 120,
         "request_limit": 0, "tts_limit": 0},
        {"kind": "tts", "id": "cold-warm-cancel-direct-and-adapter", "seconds": 110,
         "request_limit": 0, "tts_limit": 900},
    ])
    max_output_tokens = 2 * settings.gemini_max_output_tokens
    for row in scenarios:
        kind = row["kind"]
        stt = (row["seconds"] + 15) / 60 if kind in {"conversation", "historical", "stt"} else 0
        row["limits"] = {"stt_minute": stt, "tts_character": row["tts_limit"],
                         "gemini_input_token": row["request_limit"] * (12000 if kind != "llm" else 8500),
                         "gemini_output_token": row["request_limit"] * max_output_tokens}
        row["estimate_usd"] = str(cost(row["limits"]))
    totals = {key: sum(Decimal(str(row["limits"][key])) for row in scenarios) for key in PRICES}
    detail = [{"usage": key, "maximum": float(value), "rate_usd": PRICES[key],
               "estimate_usd": str(value * Decimal(PRICES[key]))} for key, value in totals.items()]
    total = sum(Decimal(row["estimate_usd"]) for row in scenarios)
    fixture_identity = {key: value["sha256"] for key, value in manifest["entries"].items()
                        if any(key.startswith(name + "-") for name in CASES)}
    fixture_identity["authorized-caller-only"] = evidence["historical"]["audio"]["caller_only.wav"]["sha256"]
    plan = {"settings": evidence["runtime"]["source_sha256"], "baseline": base.name, "model": settings.gemini_model,
            "model_parameters": evidence["runtime"]["gemini"],
            "phases": scenarios, "input_fixtures": fixture_identity, "pricing": detail, "rate_sources": SOURCES,
            "estimated_upper_usd": str(total.quantize(Decimal(".01"), rounding=ROUND_UP)),
            "maximum_runtime_seconds": MAX_EXECUTION_SECONDS, "automatic_retries": 0, "pstn_calls": 0,
            "human_audio_authorization": f"Only {CALL_ID}'s consented caller track, replayed once to existing Deepgram STT. "
                                        "Gemini receives text. The old assistant track stays local.",
            "text_cases": PROMPT_CASES, "text_conditions": text_cases(), "tts_test_texts": [TTS_SENTENCE, TTS_MARKER]}
    plan["id"] = sha256(json.dumps(plan, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]
    return plan


def candidate_estimate(settings, before):
    completed = read_json(before / "status.json")
    original = read_json(before / "plan.json")
    if (completed["status"] not in {"finished", "finished_with_failures"}
            or completed["plan"] != original["id"] or not original.get("human_audio_authorization")):
        raise ValueError("A completed unchanged baseline is required for a paired comparison.")
    phases = [row for row in original["phases"] if row["kind"] in {"conversation", "llm"}]
    usable = {row["id"] for row in completed["phases"] if row["error"] is None}
    if any(row["id"] not in usable for row in phases):
        raise ValueError("A baseline result is missing for one of the paired cases.")
    if settings.cascade_opening_context_enabled:
        raise ValueError("Use the local audit flag only. The existing application setting must remain disabled.")
    current = snapshot(settings, ROOT.parents[1])
    previous = read_json(before / "configuration.json")
    if any(current[key] != previous[key] for key in current if key != "source_sha256"):
        raise ValueError("Runtime settings or the shared simulator changed since the baseline.")
    permitted_changes = {"backend/app/config.py"} | {
        f"backend/app/voice/{name}.py" for name in ("pipeline", "playback", "prompts", "session")
    }
    altered = {key for key, value in current["source_sha256"].items()
               if value != previous["source_sha256"].get(key)}
    if not altered or not altered.issubset(permitted_changes):
        raise ValueError("The production source changes are outside the opening-context fix.")
    totals = {key: sum(Decimal(str(row["limits"][key])) for row in phases) for key in PRICES}
    pricing = [{"usage": key, "maximum": float(value), "rate_usd": PRICES[key],
                "estimate_usd": str(value * Decimal(PRICES[key]))} for key, value in totals.items()]
    total = sum(Decimal(item["estimate_usd"]) for item in pricing)
    proposal = {
        **{key: value for key, value in original.items()
           if key not in {"id", "human_audio_authorization", "tts_test_texts"}},
        "settings": current["source_sha256"], "phases": phases, "pricing": pricing,
        "input_fixtures": {key: value for key, value in original["input_fixtures"].items()
                           if key != "authorized-caller-only"},
        "compares_to": before.name, "before_plan": original["id"], "cascade_opening_context_enabled": True,
        "estimated_upper_usd": str(total.quantize(Decimal(".01"), rounding=ROUND_UP)),
        "maximum_runtime_seconds": 1050,
    }
    proposal["id"] = sha256(json.dumps(proposal, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]
    return proposal


def check_approval(plan, approval: str, maximum: str, *, historical: bool):
    permits_historical = not plan.get("compares_to")
    if approval != plan["id"] or historical != permits_historical:
        raise ValueError("The approval must match the plan ID and its caller-replay scope.")
    try:
        cap = Decimal(maximum)
    except ArithmeticError as exc:
        raise ValueError("Invalid spending limit.") from exc
    if not cap.is_finite() or cap < Decimal(plan["estimated_upper_usd"]):
        raise ValueError("The approved maximum must cover the complete plan.")
    # The approved plan's own lower ceiling still applies.
    return Decimal(plan["estimated_upper_usd"])
