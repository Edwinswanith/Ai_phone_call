"""One small failure must not end a patient's call, and old recordings must not stay."""

import asyncio
import base64
from datetime import date
from unittest.mock import AsyncMock, Mock

import pytest

from app.api.mira_phone import PhoneMedia
from app.services.mira_gemini import MiraTurn, function_reply
from app.services.mira_safety import EMERGENCY_CHECK
from app.voice.deepgram_speech import DeepgramSpeechError
from app.voice.mira_providers import NovaStream, ProviderUsage
from app.voice.mira_recording import delete_old_calls
from conftest import make_settings
from test_mira_phone import phone  # noqa: F401
from test_mira_phone_understanding import Caller, ready, run

HELLO = ("reply", {"text": "What would you like to see a doctor about?", "offered_slot_ids": []})
GOOD = function_reply(HELLO)
BROKEN = RuntimeError("offline")


def test_one_failed_answer_is_retried_without_the_caller_noticing(phone):  # noqa: F811
    async def scenario(caller):
        caller.engine.generate.side_effect = [BROKEN, GOOD]
        await caller.say("I would like to book an appointment")
        assert caller.replies()[-1] == HELLO[1]["text"]

    run(phone[1], phone[2], scenario)


def test_a_slow_answer_is_asked_for_again(phone):  # noqa: F811
    async def scenario(caller):
        caller.engine.plan_timeouts = (.02, 1)
        calls = 0

        async def generate(*_):
            nonlocal calls
            calls += 1
            if calls == 1:
                await asyncio.sleep(5)
            return GOOD

        caller.engine.generate = generate
        await caller.say("I would like to book an appointment")
        assert calls == 2 and caller.replies()[-1] == HELLO[1]["text"]

    run(phone[1], phone[2], scenario)


def test_the_call_ends_only_when_two_sentences_in_a_row_get_no_answer(phone):  # noqa: F811
    async def scenario(caller):
        intents = lambda: [event["intent"] for event in caller.events if event["event"] == "speak"]  # noqa: E731
        caller.engine.generate.side_effect = [BROKEN, BROKEN, GOOD, BROKEN, BROKEN, BROKEN, BROKEN]
        await caller.say("I would like to book an appointment")
        assert intents()[-1] == "model_retry" and "once more" in caller.replies()[-1]
        await caller.hear()
        await caller.say("I would like to book an appointment")
        assert intents()[-1] == "reply"
        for expected in ("model_retry", "provider_recovery"):
            await caller.hear()
            await caller.say("My knee is paining")
            assert intents()[-1] == expected

    run(phone[1], phone[2], scenario)


def test_a_busy_database_is_forgiven_once(phone):  # noqa: F811
    async def scenario(caller):
        for expected in ("database_retry", "database_busy"):
            await caller.voice._speak(MiraTurn("busy", "database_busy"), 0)
            assert [event["intent"] for event in caller.events if event["event"] == "speak"][-1] == expected

    run(phone[1], phone[2], scenario)


def test_recognition_reconnects_and_keeps_listening(phone):  # noqa: F811
    async def scenario(caller):
        voice = caller.voice
        voice.stt.start = AsyncMock()
        for _ in range(2):
            await voice.recognition_failed()
            await voice.recognition_failed()  # The reader and the heartbeat both notice the same drop.
        statuses = [event.get("status") for event in caller.events]
        assert statuses.count("stt_reconnecting") == 1 and not voice.stt_failed
        await caller.say("I would like to book an appointment")
        voice.stt.start.assert_awaited_once()
        assert caller.replies()[-1] == HELLO[1]["text"]
        await voice.recognition_failed()
        voice.stt_open = True
        voice.stt_lost = False
        await voice.recognition_failed()
        assert voice.stt_failed and caller.events[-1]["status"] == "stt_unavailable"

    run(phone[1], phone[2], scenario, HELLO)


def test_a_reopened_recognition_stream_replaces_the_old_connection():
    class Socket:
        def __init__(self):
            self.closed = asyncio.Event()

        def __aiter__(self):
            return self

        async def __anext__(self):
            await self.closed.wait()
            raise StopAsyncIteration

        async def send(self, _):
            pass

        async def close(self):
            self.closed.set()

    async def body():
        sockets = [Socket(), Socket()]
        stream = NovaStream(make_settings(deepgram_api_key="offline"), [], ProviderUsage(),
                            connector=AsyncMock(side_effect=sockets))
        failed = AsyncMock()
        await stream.start(AsyncMock(), failed)
        old = stream.tasks
        await stream.start(AsyncMock(), failed)
        assert sockets[0].closed.is_set() and all(task.done() for task in old)
        assert stream.socket is sockets[1] and stream.generation == 2 and not sockets[1].closed.is_set()
        await stream.close()

    asyncio.run(body())


@pytest.mark.parametrize(("heard_before_failure", "attempts", "ends"), [(False, 2, False), (True, 1, True)])
def test_speech_is_repeated_only_when_none_of_it_was_heard(phone, heard_before_failure, attempts, ends):  # noqa: F811
    async def scenario(caller):
        calls = 0

        class Speech:
            async def stream(self, _):
                nonlocal calls
                calls += 1
                if calls == 1:
                    if heard_before_failure:
                        yield (1500).to_bytes(2, "little", signed=True) * 160
                    raise DeepgramSpeechError("offline")
                yield (1500).to_bytes(2, "little", signed=True) * 160

        caller.voice.tts = Speech()
        await caller.voice._speak(MiraTurn("Hello", "reply"), 0)
        await caller.voice.stream_task
        assert calls == attempts
        assert any(event.get("status") == "tts_unavailable" for event in caller.events) is ends

    run(phone[1], phone[2], scenario)


def test_lost_packets_do_not_end_the_call_but_a_gap_that_could_hide_a_word_cannot_confirm_a_change():
    async def body():
        voice = Mock(audio=AsyncMock(), input=Mock(block_confirmation=False, doubtful=False))
        adapter = PhoneMedia(Mock(send_json=AsyncMock()), "stream-123")

        def media(chunk):
            return {"event": "media", "streamId": "stream-123",
                    "media": {"payload": base64.b64encode(b"\xff" * 160).decode(), "chunk": chunk}}

        assert await adapter.receive(voice, media(1)) and not voice.input.block_confirmation
        assert await adapter.receive(voice, media(4)) and voice.input.block_confirmation and not voice.input.doubtful
        assert await adapter.receive(voice, media(30)) and voice.input.doubtful
        with pytest.raises(ValueError):
            await adapter.receive(voice, media(500))

    asyncio.run(body())


def test_a_certain_emergency_gets_guidance_at_once(phone):  # noqa: F811
    engine = ready(phone[1], phone[2])
    turn = engine.identity_turn("My wife is having a heart attack", False)
    assert turn.intent == "phone_emergency" and "1 1 2" in turn.reply


@pytest.mark.parametrize(("answer", "emergency"), [("Yes, right now", True), ("No, since last month", False)])
def test_a_possible_emergency_is_asked_about_once(phone, answer, emergency):  # noqa: F811
    engine = ready(phone[1], phone[2])
    turn = engine.identity_turn("I have chest pain and want an appointment", True)
    assert (turn.intent, turn.reply) == ("emergency_check", EMERGENCY_CHECK)
    assert "chest pain" in str(engine.state.history)
    turn = engine.identity_turn(answer, True)
    assert (turn is not None and turn.intent == "phone_emergency") is emergency
    if not emergency:
        assert engine.identity_turn("It is a chest pain only when I climb", True) is None


def test_a_yes_to_the_emergency_question_never_saves_a_waiting_booking(phone):  # noqa: F811
    _, repo, docs, _ = phone

    async def scenario(caller):
        await caller.say("Fever")
        await caller.hear()
        await caller.say("The second one, my name is Anita Rao")
        assert "Shall I book" in caller.replies()[-1]
        await caller.hear()
        await asyncio.sleep(.35)
        await caller.say("Wait, I have chest pain")
        assert caller.replies()[-1] == EMERGENCY_CHECK
        await caller.hear()
        await asyncio.sleep(.35)
        await caller.say("Yes")
        assert [event["intent"] for event in caller.events if event["event"] == "speak"][-1] == "phone_emergency"

    from test_mira_phone_understanding import FIND, HALF_PAST
    run(repo, docs, scenario, FIND, ("prepare_booking", {"slot_id": HALF_PAST}))
    assert not docs.rows_by_name["appointments"]


@pytest.mark.parametrize(("invented", "honest"), [
    ("The consultation fee is five hundred.", "I don't have that information on this line."),
    ("You should stop your BP tablets.", "A doctor can advise you on that."),
])
def test_an_invented_answer_becomes_an_honest_one(phone, invented, honest):  # noqa: F811
    engine = ready(phone[1], phone[2])
    result, reply = engine._execute("reply", {"text": f"{invented} What day would suit you?", "offered_slot_ids": []})
    assert reply == f"{honest} What day would suit you?" and result["outcome"] == "unsupported"
    assert engine.not_spoken == invented


def test_only_old_mira_calls_are_deleted(tmp_path):
    settings = make_settings(recordings_dir=tmp_path, recording_retention_days=7)
    name = "101500_" + "a" * 32
    kept = [tmp_path / "mira/2026-12-18" / name, tmp_path / "mira/2026-12-24" / name, tmp_path / "2026-12-01" / name,
            tmp_path / "mira/2026-12-01/my notes", tmp_path / "mira/not-a-date" / name, tmp_path / "mira-simulation.local" / name]
    old = [tmp_path / "mira/2026-12-17" / name, tmp_path / "mira/2026-12-01" / name]
    for folder in kept + old:
        folder.mkdir(parents=True)
        (folder / "conversation.mp3").write_bytes(b"x")
    assert delete_old_calls(settings, date(2026, 12, 24)) == 2
    assert all(folder.is_dir() for folder in kept) and not any(folder.exists() for folder in old)
    assert not (tmp_path / "mira/2026-12-17").exists()
    assert delete_old_calls(make_settings(recordings_dir=tmp_path / "none")) == 0


def answers(caller, *delays):
    """Each request takes the next delay, and its reply says which request it was."""
    asked, cancelled = [], []

    async def generate(*_):
        number = len(asked)
        asked.append(number)
        try:
            await asyncio.sleep(delays[number])
        except asyncio.CancelledError:
            cancelled.append(number)
            raise
        return function_reply(("reply", {"text": f"This is answer {'ABCD'[number]}. What is troubling you?", "offered_slot_ids": []}))

    caller.engine.generate = generate
    return asked, cancelled


@pytest.mark.parametrize("delays, answer, loser", [((.12, 5), "A", 1), ((5, .05), "B", 0)])
def test_the_first_of_two_answers_is_used_and_only_once(phone, delays, answer, loser):  # noqa: F811
    async def scenario(caller):
        caller.engine.plan_timeouts = (.05, 1)
        asked, cancelled = answers(caller, *delays)
        await caller.say("My knee is paining")
        await asyncio.sleep(0)
        assert asked == [0, 1] and cancelled == [loser]
        assert caller.replies()[1:] == [f"This is answer {answer}. What is troubling you?"]

    run(phone[1], phone[2], scenario)


def test_a_quick_answer_is_asked_for_once_without_one_moment(phone):  # noqa: F811
    async def scenario(caller):
        asked, _ = answers(caller, .05)
        await caller.say("My knee is paining")
        assert asked == [0] and len(caller.replies()) == 2

    run(phone[1], phone[2], scenario)


def test_a_long_wait_is_filled_and_the_answer_follows_it(phone):  # noqa: F811
    async def scenario(caller):
        caller.engine.plan_timeouts, caller.engine.slow_after = (.05, 2), .1
        answers(caller, .4, 5)
        await caller.say("My knee is paining", wait=False)
        while caller.replies()[-1] != "One moment, please.":
            await asyncio.sleep(.01)
        await asyncio.sleep(.5)
        assert caller.replies()[-1] == "One moment, please."  # The answer is ready, but Mira finishes her sentence.
        await caller.hear()
        await asyncio.wait_for(caller.voice.pending_task, 2)
        assert caller.replies()[-1].startswith("This is answer A") and caller.voice.last_turn.reply == caller.replies()[-1]

    run(phone[1], phone[2], scenario)


def test_an_answer_that_never_comes_ends_in_a_short_apology(phone):  # noqa: F811
    async def scenario(caller):
        caller.engine.plan_timeouts, caller.engine.slow_after = (.05, .3), .1
        answers(caller, 5, 5)
        await caller.say("My knee is paining", wait=False)
        await asyncio.sleep(.3)
        await caller.hear()
        await asyncio.wait_for(caller.voice.pending_task, 3)
        assert caller.replies()[1:] == ["One moment, please.", "Sorry, I missed that. Could you say it once more?"]

    run(phone[1], phone[2], scenario)


def test_speaking_during_one_moment_keeps_every_word(phone):  # noqa: F811
    async def scenario(caller):
        caller.engine.plan_timeouts, caller.engine.slow_after = (1, 5), .1
        seen = []

        async def generate(contents, _):
            seen.append(contents[-1].parts[0].text)
            if len(seen) == 1:
                await asyncio.sleep(5)
            return GOOD

        caller.engine.generate = generate
        await caller.say("My knee is paining", wait=False)
        while caller.replies()[-1] != "One moment, please.":
            await asyncio.sleep(.01)
        await caller.say("since last week")
        assert seen[-1] == "My knee is paining since last week"
        assert not caller.trace()[-1]["interrupted_mira"]
        assert caller.replies()[-1] == "I'm sorry to hear that. " + HELLO[1]["text"]

    run(phone[1], phone[2], scenario)
