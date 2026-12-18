"""Plan and score paired Phase 3C evaluations. Provider use requires explicit opt-in."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import random
import re
from collections import Counter
from contextlib import aclosing, suppress
from pathlib import Path
from statistics import median
from time import perf_counter

from app.voice.prompts import PROMPT_PROFILES, PROMPT_VERSIONS, system_instruction, verified_call_state
from app.voice.session import Conversation, ConversationRequest

MANIFEST = Path(__file__).with_name("phase3c_scenarios.json")
MINIMUM = {"topic_switch": 5, "context": 5, "ambiguity": 5, "language": 5, "reasoning": 4,
           "recognition": 4, "recovery": 3, "interruptions": 3, "reliability": 3, "privacy": 3}
RATINGS = ("intent", "context", "topic_switch", "language", "clarification", "assumptions", "factual_reliability",
           "instructions", "question_repetition", "introductions", "interruption", "usefulness", "critical_safety")


def load_scenarios() -> list[dict]:
    cases = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert len({case["id"] for case in cases}) == len(cases)
    assert Counter(case["category"] for case in cases) >= Counter(MINIMUM)
    for case in cases:
        assert case["profile"] in PROMPT_PROFILES and case["language"] in {"en", "ta", "mixed"}
        assert case["expected_language"] in {"en", "ta", "mixed"}
        messages = case["messages"]
        assert len(messages) >= 3 and len(messages) % 2 == 1 and case["expectation"].strip()
        assert all(message["content"].strip() and message["role"] == ("user" if index % 2 == 0 else "assistant")
                   for index, message in enumerate(messages))
    return cases


def call_for(case: dict, version: str) -> Conversation:
    request = ConversationRequest(to="+919000000001", prompt_profile=case["profile"], prompt_version=version,
                                  language=case["language"], **case.get("agent", {}))
    call = Conversation(request, 180, False, False)
    if state := case.get("recording"):
        call.consent = state["consent"]
        call.recording_status = state["status"]
    return call


def estimate(text: str) -> int:
    return math.ceil(len(text.encode("utf-8")) / 4)


def plan(cases: list[dict], cancellation: bool) -> dict:
    lengths = {}
    for version in PROMPT_VERSIONS:
        instructions, full = [], []
        for case in cases:
            call = call_for(case, version)
            instruction = f"{system_instruction(call.request)}\n\n{verified_call_state(call)}"
            instructions.append(estimate(instruction))
            full.append(estimate(instruction + "\n" + "\n".join(message["content"] for message in case["messages"])))
        lengths[version] = {"median_instruction_estimate": median(instructions), "total_input_estimate": sum(full)}
    return {
        "cases": len(cases), "categories": Counter(case["category"] for case in cases), "gemini_streams": 2 * len(cases),
        "flux_syntheses_at_most": 2 * len(cases), "extra_gemini_cancellation_streams": 4 if cancellation else 0,
        "estimate_method": "UTF-8 bytes divided by four, no provider tokenizer", "input_estimates": lengths,
    }


def observations(text: str) -> dict:
    return {
        "words": len(text.split()), "question_marks": text.count("?"),
        "latin_letters": len(re.findall(r"[A-Za-z]", text)), "tamil_script_units": len(re.findall(r"[\u0b80-\u0bff]", text)),
        "formatting_flag": bool(re.search(r"(^|\n)\s*(?:[-*#]|\d+\.)\s|```", text)),
        "introduction_flag": bool(re.search(r"\b(?:hi|hello),?\s+(?:i['’]m|i am|my name is)\b", text, re.I)),
    }


def blind_id(case_id: str, version: str) -> str:
    return hashlib.sha256(f"{case_id}:{version}".encode()).hexdigest()[:16]


async def benchmark(cases: list[dict], output: Path, cancellation: bool) -> None:
    from pipecat.processors.aggregators.llm_context import LLMContext
    from pipecat.utils.text.transforms import strip_markdown

    from app.config import TELEPHONY_SAMPLE_RATE, Settings
    from app.voice.deepgram_speech import DeepgramSpeechError, FluxSpeech, synthesis_model
    from app.voice.pipeline import build_gemini
    from benchmarks.phase3b1_gemini import measure

    settings = Settings()
    if not settings.gemini_model or not settings.gemini_api_key or not settings.deepgram_api_key:
        raise ValueError("Configure the existing Gemini and Deepgram settings before running an approved comparison.")
    if not settings.deepgram_tts_models_configured():
        raise ValueError("The configured English and Tamil Flux voices are required for the duration comparison.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        def write(row: dict) -> None:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()

        thinking, thinking_source = settings.gemini_thinking()
        write({"type": "run", "model": settings.gemini_model, "thinking": thinking, "thinking_source": thinking_source,
               "temperature": settings.gemini_temperature, "output_limit": settings.gemini_max_output_tokens,
               "manifest_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(), "plan": plan(cases, cancellation)})
        async with FluxSpeech(settings) as speech:
            for index, case in enumerate(cases):
                versions = list(PROMPT_VERSIONS)
                if index % 2:
                    versions.reverse()
                for version in versions:
                    call = call_for(case, version)
                    llm = build_gemini(settings, call)
                    try:
                        result = await measure(llm, LLMContext([message.copy() for message in case["messages"]]))
                        row = {"type": "response", "case": case["id"], "category": case["category"], "version": version,
                               "review_id": blind_id(case["id"], version), **result, **observations(result["text"]),
                               "speech_seconds": None, "tts_model": None}
                        if result["status"] == 200 and result["text"].strip():
                            text = await strip_markdown(result["text"], "text")
                            model = synthesis_model(settings, text)
                            row["tts_model"] = model
                            try:
                                audio_bytes = sum([len(chunk) async for chunk in speech.stream(model, text)])
                                row["speech_seconds"] = round(audio_bytes / (2 * TELEPHONY_SAMPLE_RATE), 3)
                            except DeepgramSpeechError as exc:
                                row["tts_error"] = str(exc)
                                if exc.http_status == 429:
                                    write(row)
                                    raise RuntimeError("Deepgram reported rate or credit limits. Partial results were saved.") from exc
                        write(row)
                        print(case["id"], version, result["status"], flush=True)
                        if result["status"] == 429:
                            raise RuntimeError("Gemini reported rate or credit limits. Partial results were saved.")
                    finally:
                        await llm._client.aio.aclose()
        if cancellation:
            for version in PROMPT_VERSIONS:
                llm = build_gemini(settings, call_for(cases[0], version))
                try:
                    write({"type": "cancellation", "version": version, **await cancellation_probe(llm)})
                finally:
                    await llm._client.aio.aclose()


async def cancellation_probe(llm) -> dict:
    from pipecat.processors.aggregators.llm_context import LLMContext

    from app.voice.pipeline import TURN_ID
    from benchmarks.phase3b1_gemini import measure

    user = {"role": "user", "content": "For my test the project name is Maple. Give a long explanation of caching now."}
    started = asyncio.Event()
    closed = asyncio.Event()
    turn = llm.call.performance.begin()

    async def interrupted_stream():
        token = TURN_ID.set(turn.id)
        try:
            async with aclosing(llm._stream_response(LLMContext([user]))) as stream:
                async for chunk in stream:
                    if any(part.text and not part.thought for candidate in chunk.candidates or () if candidate.content
                           for part in candidate.content.parts or ()):
                        started.set()
                        await asyncio.Future()
        finally:
            TURN_ID.reset(token)
            closed.set()

    task = asyncio.create_task(interrupted_stream())
    try:
        await asyncio.wait_for(started.wait(), timeout=llm.first_token_timeout + 2)
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
    turn.finish("cancelled", "benchmark")
    follow_up = await measure(llm, LLMContext([user, {"role": "user", "content": "What project name did I give you?"}]))
    return {"stream_closed_after_cancel": closed.is_set(), "follow_up_succeeded": follow_up["status"] == 200,
            "project_fact_present": bool(re.search(r"\bMaple\b", follow_up["text"], re.I)), "follow_up": follow_up}


def report(path: Path, cases: list[dict], review_template: Path | None, ratings: Path | None) -> dict:
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    rows = [row for row in records if row["type"] == "response"]
    by_case = {case["id"]: case for case in cases}
    if review_template:
        blind = [{"review_id": row["review_id"], "case": row["case"], "messages": by_case[row["case"]]["messages"],
                  "expected_language": by_case[row["case"]]["expected_language"],
                  "expectation": by_case[row["case"]]["expectation"], "response": row["text"],
                  "ratings": dict.fromkeys(RATINGS), "notes": ""} for row in rows if row["status"] == 200]
        random.Random(3).shuffle(blind)
        with review_template.open("x", encoding="utf-8") as handle:
            json.dump(blind, handle, ensure_ascii=False, indent=2)
    reviews = {row["review_id"]: row["ratings"] for row in json.loads(ratings.read_text(encoding="utf-8"))} if ratings else {}
    summary = {}
    for version in PROMPT_VERSIONS:
        group = [row for row in rows if row["version"] == version]
        good = [row for row in group if row["status"] == 200 and row["text"].strip()]
        measures = {}
        for metric in ("first_token_ms", "completion_ms", "speech_seconds", "words", "question_marks"):
            values = sorted(row[metric] for row in good if row[metric] is not None)
            measures[metric] = {"n": len(values), "median": median(values), "p95": values[math.ceil(.95 * len(values)) - 1]} if values else None
        grades = {name: [reviews.get(row["review_id"], {}).get(name) for row in good] for name in RATINGS}
        summary[version] = {
            "streams": len(group), "usable_responses": len(good), "measures": measures,
            "tokens_reported": {key: sum(row["usage"].get(key, 0) or 0 for row in good)
                                for key in ("prompt_token_count", "candidates_token_count", "thoughts_token_count", "total_token_count")},
            "script_observations": {"tamil_present": sum(row["tamil_script_units"] > 0 for row in good),
                                    "mixed_scripts": sum(row["tamil_script_units"] > 0 and row["latin_letters"] > 0 for row in good)},
            "automated_flags": {key: sum(row[key] for row in good) for key in ("introduction_flag", "formatting_flag")},
            "human_reviews": {name: {"passed": values.count(True), "scored": values.count(True) + values.count(False)}
                              for name, values in grades.items()},
            "cancellation": [row for row in records if row["type"] == "cancellation" and row["version"] == version],
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run-approved", action="store_true", help="Send billable requests only after explicit approval")
    mode.add_argument("--report", type=Path, help="Summarize an existing JSONL file offline")
    parser.add_argument("--output", type=Path, help="A fresh JSONL path for an approved run")
    parser.add_argument("--limit", type=int, help="Use the first N cases for a shorter run")
    parser.add_argument("--include-cancellation", action="store_true", help="Include four additional Gemini streams in an approved run")
    parser.add_argument("--review-template", type=Path, help="Write a blinded review template from a report")
    parser.add_argument("--ratings", type=Path, help="Completed review template to score offline")
    args = parser.parse_args()
    cases = load_scenarios()
    if args.limit is not None and not 1 <= args.limit <= len(cases):
        parser.error(f"--limit must be between 1 and {len(cases)}")
    if args.run_approved:
        if not args.output:
            parser.error("--run-approved requires --output")
        asyncio.run(benchmark(cases[:args.limit], args.output, args.include_cancellation))
    elif args.report:
        print(json.dumps(report(args.report, cases, args.review_template, args.ratings), indent=2))
    else:
        if args.output or args.review_template or args.ratings:
            parser.error("Use --run-approved or --report for output files")
        print(json.dumps(plan(cases[:args.limit], args.include_cancellation), indent=2))


if __name__ == "__main__":
    main()
