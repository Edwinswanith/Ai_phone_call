import asyncio
import json
from time import monotonic
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.config import Settings
from app.voice.pipeline import CONSENT_PROMPT, PLAYBACK_ACK_SECONDS, InputMonitor, TrackedPlivoSerializer, build_gemini
from app.voice.playback import PlivoWrites
from app.voice.prompts import OPENING_CONTEXT_POLICY, system_instruction
from app.voice.session import Conversation, ConversationRequest


def conversation(mode="disabled"):
    recording = mode != "disabled"
    return Conversation(ConversationRequest(to="+919000000001"), 60, recording, recording,
                        stream_id="stream-local", recording_mode=mode, consent="pending" if recording else "not_requested")


def checkpoint(serializer, name, source, generation=0, **fields):
    serializer.pending[name] = {"_fixed_source": source, "_generation": generation,
                                "_sent_at": monotonic(), **fields}


async def acknowledge(serializer, name, stream="stream-local"):
    await serializer.deserialize(json.dumps({"event": "playedStream", "streamId": stream, "name": name}))


@pytest.mark.parametrize("mode", ["disabled", "prior_consent", "verbal_consent"])
def test_initial_opening_is_queued_once_and_requires_its_own_playback_ack(mode):
    async def exercise():
        call = conversation(mode)
        serializer = TrackedPlivoSerializer(call)
        PlivoWrites(SimpleNamespace(), serializer)
        manager = SimpleNamespace(recipients=SimpleNamespace(prior_recording_consent=lambda _: "acknowledged"))
        call.prior_consent_at = "acknowledged" if mode == "prior_consent" else None
        monitor = InputMonitor(call, serializer, manager, None)
        monitor.worker = SimpleNamespace(queue_frame=AsyncMock())
        serializer.on_disclosure_played = AsyncMock()

        await monitor.play_welcome()
        await monitor.play_welcome()
        monitor.worker.queue_frame.assert_awaited_once()
        expected = "opening" if mode == "disabled" else CONSENT_PROMPT
        assert monitor.worker.queue_frame.await_args.args[0].text_type == expected
        assert call.opening_playback == "queued" and call.recording_mode == mode

        checkpoint(serializer, "recovery", "recovery")
        await acknowledge(serializer, "recovery")
        checkpoint(serializer, "opening", expected, _disclosure=mode != "disabled")
        await acknowledge(serializer, "opening", "different-stream")
        assert call.opening_playback == "queued" and call.consent_prompt_played is False

        await acknowledge(serializer, "opening")
        await acknowledge(serializer, "opening")
        assert call.opening_playback == "confirmed"
        assert call.consent_prompt_played is (mode != "disabled")
        assert call.consent == ("not_requested" if mode == "disabled" else "pending")
        assert serializer.on_disclosure_played.await_count == int(mode != "disabled")
        if mode != "disabled":
            serializer.writer.output_pending = True
            assert not serializer.writer.interrupt()
            call.consent = "granted"
        for _ in range(7):
            serializer.writer.output_pending = True
            assert serializer.writer.interrupt()
        assert call.opening_playback == "confirmed"
        assert conversation().opening_playback == "not_started"

    asyncio.run(exercise())


@pytest.mark.parametrize("termination", ["interrupt", "timeout", "end"])
def test_uncertain_opening_does_not_become_confirmed_on_late_ack(termination):
    async def exercise():
        call = conversation()
        serializer = TrackedPlivoSerializer(call)
        writer = PlivoWrites(SimpleNamespace(), serializer)
        call.opening_playback = "queued"
        checkpoint(serializer, "beginning", "opening")
        if termination == "interrupt":
            writer.output_pending = True
            assert writer.interrupt()
            checkpoint(serializer, "beginning", "opening", generation=0)
        elif termination == "timeout":
            serializer.expire_playback(monotonic() + PLAYBACK_ACK_SECONDS + 1)
        else:
            call.end("media_disconnected")
        await acknowledge(serializer, "beginning")
        assert call.opening_playback == ("interrupted" if termination == "interrupt" else "unconfirmed")
        assert not call.consent_prompt_played

    asyncio.run(exercise())


def test_cascade_includes_runtime_state_only_with_candidate_setting():
    async def exercise():
        settings = Settings(_env_file=None, gemini_api_key="unit-test-key", gemini_model="gemini-3.5-flash")
        call = conversation("prior_consent")
        original = build_gemini(settings, call)
        original_fingerprint = call.prompt_fingerprint
        candidate = build_gemini(settings.model_copy(update={"cascade_opening_context_enabled": True}), call)
        try:
            for state in ("queued", "confirmed", "interrupted"):
                call.opening_playback = state
                former, changed = (service._build_generation_params(service._settings.system_instruction)["system_instruction"]
                                   for service in (original, candidate))
                assert "opening_playback" not in former
                assert OPENING_CONTEXT_POLICY in changed
                trusted = json.loads(changed.split("Verified application state for this turn (JSON): ")[1])
                assert trusted["opening_playback"] == state and trusted["recording_consent"] == "pending"
            assert original._settings.system_instruction == system_instruction(call.request)
            assert call.prompt_fingerprint != original_fingerprint
        finally:
            await original._client.aio.aclose()
            await candidate._client.aio.aclose()

    asyncio.run(exercise())
