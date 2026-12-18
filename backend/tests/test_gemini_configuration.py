"""Check the effective Gemini settings, streaming adapter and cancellation."""

import asyncio
import json
from contextlib import aclosing

import httpx
import pytest
from fastapi.testclient import TestClient
from google.genai.models import AsyncModels
from google.genai.types import GenerateContentResponse
from pipecat.frames.frames import LLMContextFrame, LLMFullResponseEndFrame, LLMFullResponseStartFrame, LLMTextFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.google.llm import GoogleLLMService
from pydantic import ValidationError

from app.main import create_app
from app.voice.deepgram_speech import FluxSpeech
from app.voice.pipeline import TURN_ID, ConversationGemini, build_services
from app.voice.preflight import verify_gemini
from app.voice.prompts import LIVE_BASELINE_PROMPT
from app.voice.session import Conversation, ConversationRequest
from conftest import ALLOWED, make_settings


def configuration(model: str, thinking: str | None):
    return make_settings(gemini_model=model, gemini_thinking_level=thinking, gemini_api_key="fake-gemini",
                         deepgram_api_key="fake-deepgram")


def gemini_service(settings):
    call = Conversation(ConversationRequest(to=ALLOWED, language="mixed"), 180, False, False)
    _, llm, _ = build_services(settings, call, FluxSpeech(settings))
    return llm


@pytest.mark.parametrize(("model", "thinking", "wire_level", "display_level", "source"), [
    ("gemini-3.5-flash", None, "minimal", "minimal", "pipecat_default"),
    ("gemini-3.8-flash", "low", "low", "low", "configured"),
    ("gemini-3.8-flash", "provider_default", None, "medium", "provider_default"),
])
def test_generation_preflight_and_dashboard_match(model, thinking, wire_level, display_level, source, provider):
    settings = configuration(model, thinking)
    llm = gemini_service(settings)
    params = llm._build_generation_params()
    assert params.get("thinking_config", {}).get("thinking_level") == wire_level
    assert params["temperature"] == 0.4 and params["max_output_tokens"] == 512
    assert LIVE_BASELINE_PROMPT in llm._settings.system_instruction

    def respond(request):
        details = json.loads(request.content)["generationConfig"]
        assert request.url.path.endswith(f"/{model}:generateContent")
        assert details.get("thinkingConfig", {}).get("thinkingLevel") == (wire_level.upper() if wire_level else None)
        return httpx.Response(200, json={"modelVersion": "gemini-test-version",
                                        "candidates": [{"content": {"parts": [{"text": "ready"}]}}]})

    provider.handler = respond
    check = asyncio.run(verify_gemini(settings, provider.transport()))
    assert check.state.value == "verified" and check.info["model_version"] == "gemini-test-version"
    with TestClient(create_app(settings, provider.transport())) as client:
        result = client.get("/api/conversations/config").json()
    assert result["llm_model"] == model
    assert result["llm_thinking_level"] == display_level
    assert result["llm_thinking_source"] == source


def test_gemini_38_rejects_unsupported_minimal():
    with pytest.raises(ValidationError, match="Gemini 3.8 Flash accepts"):
        configuration("gemini-3.8-flash", "minimal")


def test_gemini_38_cancellation_closes_stream_and_next_turn_keeps_context(monkeypatch):
    settings = configuration("gemini-3.8-flash", "low")
    sent = []

    async def check():
        closed = asyncio.Event()
        paused = asyncio.Event()
        llm = gemini_service(settings)

        async def generate(_, *, model, contents, config):
            assert model == "gemini-3.8-flash"
            assert config.thinking_config.thinking_level.value.lower() == "low"
            sent.append([part.text for message in contents for part in message.parts])
            is_first = len(sent) == 1

            async def stream():
                try:
                    yield GenerateContentResponse.model_validate({
                        "modelVersion": "gemini-3.8-flash",
                        "candidates": [{"content": {"role": "model", "parts": [
                            {"text": "A draft" if is_first else "Thursday."}
                        ]}}],
                    })
                    if is_first:
                        paused.set()
                        await asyncio.Event().wait()
                finally:
                    if is_first:
                        closed.set()

            return stream()

        monkeypatch.setattr(AsyncModels, "generate_content_stream", generate)
        turn = llm.call.performance.begin()
        token = TURN_ID.set(turn.id)
        try:
            context = LLMContext(messages=[{"role": "user", "content": "Our meeting is Thursday."}])
            async with aclosing(llm._stream_response(context)) as interrupted:
                assert (await anext(interrupted)).text == "A draft"
                turn.mark("gemini_first_token")
                task = asyncio.create_task(anext(interrupted))
                await asyncio.wait_for(paused.wait(), 1)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            assert closed.is_set()
        finally:
            TURN_ID.reset(token)
        turn.finish("cancelled", "interrupted")
        turn = llm.call.performance.begin()
        token = TURN_ID.set(turn.id)
        try:
            next_context = LLMContext(messages=[
                {"role": "user", "content": "Our meeting is Thursday."},
                {"role": "user", "content": "What day was the meeting?"},
            ])
            chunks = [chunk async for chunk in llm._stream_response(next_context)]
            assert [chunk.text for chunk in chunks] == ["Thursday."]
            assert "gemini_completed" in turn.marks
            assert "Our meeting is Thursday." in sent[1] and "What day was the meeting?" in sent[1]
        finally:
            TURN_ID.reset(token)
            await llm._close_client()

    asyncio.run(check())


@pytest.mark.parametrize("failure", ("first_only", "both", "after_text", "cancelled"))
def test_sana_retries_once_before_content_and_closes_each_stream(monkeypatch, failure):
    async def check():
        llm = gemini_service(configuration("gemini-3.5-flash", None))
        llm.call.interview = object()
        llm.first_token_timeout = .015
        opened, closed = [], []
        turn = llm.call.performance.begin()

        async def stream(_service, _context):
            attempt = len(opened) + 1
            opened.append(attempt)
            try:
                if failure == "after_text":
                    yield "Partial answer."
                    raise TimeoutError
                if attempt == 1 or failure == "both":
                    if failure == "cancelled":
                        turn.finish("cancelled", "interrupted")
                    await asyncio.sleep(1)
                yield "Only one spoken answer."
            finally:
                closed.append(attempt)

        monkeypatch.setattr(GoogleLLMService, "_stream_response", stream)
        token = TURN_ID.set(turn.id)
        chunks = []
        context = LLMContext([{"role": "user", "content": "Explain a technical decision."}])
        try:
            async def observe():
                async for part in llm._stream_response(context):
                    chunks.append(part)
                    turn.mark("gemini_first_token")

            if failure == "first_only":
                await observe()
                assert chunks == ["Only one spoken answer."]
                assert "gemini_completed" in turn.marks
            else:
                with pytest.raises(TimeoutError):
                    await observe()
                assert chunks == (["Partial answer."] if failure == "after_text" else [])
            assert opened == closed == ([1, 2] if failure in {"first_only", "both"} else [1])
        finally:
            TURN_ID.reset(token)
            await llm._close_client()

    asyncio.run(check())


def test_sana_process_only_turn_bypasses_provider_and_keeps_playback_turn_id(monkeypatch):
    async def check():
        llm = gemini_service(configuration("gemini-3.5-flash", None))
        llm.call.interview = object()
        turn = llm.call.performance.begin()
        turn.recruitment_scope = "process"
        forwarded = []

        async def capture(_service, frame, _direction):
            forwarded.append(frame)

        async def unexpected_provider(*_args, **_kwargs):
            raise AssertionError("A verified process-only response does not require Gemini")

        monkeypatch.setattr(GoogleLLMService, "push_frame", capture)
        monkeypatch.setattr(GoogleLLMService, "process_frame", unexpected_provider)
        frame = LLMContextFrame(LLMContext())
        frame.metadata["turn_id"] = turn.id
        try:
            await ConversationGemini.process_frame(llm, frame, FrameDirection.DOWNSTREAM)
            assert [type(item) for item in forwarded] == [LLMFullResponseStartFrame, LLMTextFrame, LLMFullResponseEndFrame]
            assert all(item.metadata["turn_id"] == turn.id for item in forwarded)
            assert forwarded[1].text == "PROCESS\n" and turn.response_source == "application"
            assert "gemini_started" not in turn.marks and "gemini_first_token" not in turn.marks
        finally:
            await llm._close_client()

    asyncio.run(check())
