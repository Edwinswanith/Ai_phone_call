"""Compare three Gemini settings on identical, scripted Pipecat conversation snapshots."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
from contextlib import aclosing
from pathlib import Path
from time import perf_counter

import httpx
from google.genai.errors import APIError
from pipecat.processors.aggregators.llm_context import LLMContext

from app.config import Settings
from app.voice.deepgram_speech import FluxSpeech
from app.voice.pipeline import TURN_ID, build_services
from app.voice.session import Conversation, ConversationRequest
from benchmarks.phase3b import words

ROOT = Path(__file__).parent
CONFIGS = {
    "3.5-existing": ("gemini-3.5-flash", None),
    "3.8-low": ("gemini-3.8-flash", "low"),
    "3.8-default": ("gemini-3.8-flash", "provider_default"),
}


def rubric(text: str, fixture: dict) -> dict:
    normalized = " " + " ".join(words(text)) + " "

    def contains(needle: str) -> bool:
        value = " ".join(words(needle))
        # Tamil fact stems allow case endings and nearby suffixes.
        return value in normalized if re.search(r"[\u0b80-\u0bff]", value) else f" {value} " in normalized

    tamil = len(re.findall(r"[\u0b80-\u0bff]", text))
    latin = len(re.findall(r"[A-Za-z]", text))
    language_ok = {
        "latin": latin >= 2 and tamil == 0, "tamil": tamil >= 3, "mixed": tamil >= 3 and latin >= 3,
    }[fixture["script"]]
    missing = [group[0] for group in fixture["facts"] if not any(contains(alias) for alias in group)]
    forbidden = [phrase for phrase in fixture.get("forbid", []) if contains(phrase)]
    concise = len(words(text)) <= fixture.get("max_words", 45) and not re.search(r"(^|\n)\s*(?:[-*#]|\d+\.)\s", text)
    return {"facts_pass": not missing, "instructions_pass": language_ok and concise and not forbidden,
            "language_pass": language_ok, "concise_pass": concise, "missing": missing, "forbidden": forbidden}


def service(base: Settings, model: str, thinking: str | None, language: str):
    settings = base.model_copy(update={"gemini_model": model, "gemini_thinking_level": thinking})
    call = Conversation(ConversationRequest(to="+919000000001", language=language), 180, False, False)
    _, llm, _ = build_services(settings, call, FluxSpeech(settings))
    return llm


async def measure(llm, context: LLMContext) -> dict:
    turn = llm.call.performance.begin()
    token = TURN_ID.set(turn.id)
    start = perf_counter()
    first = last = None
    parts = []
    versions = set()
    usage = {}
    finish = None
    status: str | int = 200
    try:
        async with asyncio.timeout(25):
            async with aclosing(llm._stream_response(context)) as stream:
                async for chunk in stream:
                    if chunk.model_version:
                        versions.add(chunk.model_version)
                    if chunk.usage_metadata:
                        usage = chunk.usage_metadata.model_dump(exclude_none=True)
                    for candidate in chunk.candidates or ():
                        if candidate.finish_reason:
                            finish = str(candidate.finish_reason.value)
                        content_parts = candidate.content.parts if candidate.content else None
                        for part in content_parts or ():
                            if part.text and not part.thought:
                                last = perf_counter()
                                if first is None and part.text.strip():
                                    first = last
                                    turn.mark("gemini_first_token")
                                parts.append(part.text)
    except APIError as exc:
        status = exc.code
    except (TimeoutError, OSError, httpx.HTTPError):
        status = "stream_timeout_or_network_error"
    finally:
        TURN_ID.reset(token)
    return {
        "status": status, "text": "".join(parts), "stream_versions": sorted(versions),
        "first_token_ms": round((first - start) * 1000, 1) if first is not None else None,
        "completion_ms": round((last - start) * 1000, 1) if last is not None else None,
        "stream_closed_ms": round((perf_counter() - start) * 1000, 1),
        "finish_reason": finish, "usage": usage,
    }


async def run(output: Path):
    base = Settings()
    scenarios = json.loads((ROOT / "phase3b1_turns.json").read_text(encoding="utf-8"))
    output.parent.mkdir(exist_ok=True, parents=True)
    prior = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()] if output.exists() else []
    completed = {(row["configuration"], row["case"], row["turn"]) for row in prior if row["status"] == 200}
    llms = {(name, language): service(base, model, thinking, language)
            for name, (model, thinking) in CONFIGS.items() for language in ("en", "ta", "mixed")}
    config_order = list(CONFIGS)
    request_count = 0
    consecutive_quota_failures = 0
    try:
        with output.open("a", encoding="utf-8") as results:
            for scene, scenario in enumerate(scenarios):
                case = scenario["id"]
                language = scenario["language"]
                history = []
                for i, fixture in enumerate(scenario["turns"], 1):
                    history.append({"role": "user", "content": fixture["input"]})
                    offset = (i + scene) % len(config_order)
                    for name in config_order[offset:] + config_order[:offset]:
                        if (name, case, i) in completed:
                            continue
                        if request_count >= 90:
                            return
                        request_count += 1
                        row = await measure(llms[name, language], LLMContext(messages=list(history)))
                        row.update(rubric(row["text"], fixture), configuration=name, case=case, turn=i,
                                   language=language, uses_context=i > 1)
                        results.write(json.dumps(row, ensure_ascii=False) + "\n")
                        results.flush()
                        print(name, case, i, row["status"], row["stream_versions"], row["first_token_ms"], flush=True)
                        consecutive_quota_failures = consecutive_quota_failures + 1 if row["status"] in (403, 429) else 0
                        if consecutive_quota_failures >= 3:
                            print("Stopped on consecutive account or quota errors.", flush=True)
                            return
                    history.append({"role": "assistant", "content": fixture["reply"]})
    finally:
        await asyncio.gather(*(llm._close_client() for llm in llms.values()))


async def interrupt_probe(output: Path):
    llm = service(Settings(), "gemini-3.8-flash", "low", "mixed")
    history = [
        {"role": "user", "content": "This is an example. My demo appointment is on Thursday."},
        {"role": "assistant", "content": "I understand. Thursday."},
    ]
    started = asyncio.Event()

    async def stream_until_cancelled():
        turn = llm.call.performance.begin()
        token = TURN_ID.set(turn.id)
        try:
            current = LLMContext(messages=history + [
                {"role": "user", "content": "Explain in English how I could reschedule an appointment in a few steps."},
            ])
            async with aclosing(llm._stream_response(current)) as stream:
                started.set()
                async for chunk in stream:
                    if chunk.text:
                        turn.mark("gemini_first_token")
        finally:
            TURN_ID.reset(token)

    try:
        task = asyncio.create_task(stream_until_cancelled())
        await started.wait()
        await asyncio.sleep(.2)
        task.cancel()
        try:
            await task
            cancelled = False
        except asyncio.CancelledError:
            cancelled = True
        assert cancelled, "The first request finished before it could be interrupted"
        result = await measure(llm, LLMContext(messages=history + [
            {"role": "user", "content": "Which day did I say? Say the day in English only."},
        ]))
        retained = "thursday" in words(result["text"])
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps({"cancelled": cancelled, "retained": retained, "followup": result}, indent=2),
                          encoding="utf-8")
        assert result["status"] == 200 and result["finish_reason"] == "STOP" and retained
        print("Real Gemini 3.8 low stream cancelled; follow-up preserved Thursday on the same service.", flush=True)
    finally:
        await llm._close_client()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--interrupt-probe", action="store_true")
    args = parser.parse_args()
    if args.interrupt_probe:
        asyncio.run(interrupt_probe(args.output or ROOT / ".runs" / "phase3b1-interrupt.json"))
    else:
        asyncio.run(run(args.output or ROOT / ".runs" / "phase3b1-gemini.jsonl"))


if __name__ == "__main__":
    main()
